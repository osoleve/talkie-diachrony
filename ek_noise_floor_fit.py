"""E-K: Split-half vintage lens fits for the spectral noise floor.

Two independent lens fits of talkie-1930-13b-base on disjoint halves of the
233-prompt bridge corpus, exact bridge fit config (layers 27-34 -> 39,
dim_batch 64, max_seq_len 128). Their residual spectrum against each other is
the same-model noise floor for the E-I cross-century spectrum.

Decision rule (pre-registered in FINDINGS.md): same-model tail conservation
~0.9 => the 61%-of-drift-in-the-tail headline is real; same-model tail ~0.1
=> tail non-conservation is estimation noise and the claim retreats.

Modes:
  smoke  — 2 prompts, separate output dir, prints per-prompt timing
  both   — half A then half B in one process (one model load), resumable
           via jlens fit checkpoints
"""

import json
import sys
import time
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

import jlens  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from talkie_lens_ui.runtime import load_talkie_memory_efficient  # noqa: E402

BRIDGE = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
OUT_DIR = BASE / "diachrony/artifacts/ek_noise_floor_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_SEED = 1930
SOURCE_LAYERS = list(range(27, 35))
TARGET_LAYER = 39
DIM_BATCH = 64
MAX_SEQ_LEN = 128


class TalkieLensModel:
    """talkie_adapter.py, rebuilt around the memory-efficient loader."""

    def __init__(self, talkie) -> None:
        self._model = talkie.model
        self.tokenizer = talkie.tokenizer
        self.layers = self._model.blocks
        self.n_layers = self._model.config.n_layer
        self.d_model = self._model.config.n_embd
        self._model.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

    @property
    def input_device(self) -> torch.device:
        return self._model.embed.weight.device

    def encode(self, text: str, *, max_length: int = 512) -> torch.Tensor:
        ids = self.tokenizer.encode(text, allowed_special="all")[:max_length]
        return torch.tensor([ids], dtype=torch.long, device=self.input_device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        cos_sin = self._model.cos[:, :seq_len], self._model.sin[:, :seq_len]
        residual = self._model.embed(input_ids)
        residual = F.rms_norm(residual, (residual.shape[-1],))
        embedding_residual = residual
        for block in self.layers:
            residual = block(embedding_residual, residual, cos_sin)
        return residual

    def unembed(self, residual: torch.Tensor) -> torch.Tensor:
        residual = F.rms_norm(residual, (residual.shape[-1],))
        weight = self._model.lm_head_gain(self._model.lm_head)
        return F.linear(residual.to(weight.dtype), weight).float()


def load_halves() -> tuple[list[str], list[str], dict]:
    meta = json.loads((BRIDGE / "prompts.json").read_text())
    prompts = meta["prompts"]
    assert len(prompts) == 233
    perm = torch.randperm(len(prompts),
                          generator=torch.Generator().manual_seed(SPLIT_SEED))
    half_a = [prompts[int(i)] for i in perm[:117]]
    half_b = [prompts[int(i)] for i in perm[117:]]
    split_info = {"split_seed": SPLIT_SEED,
                  "half_a_indices": perm[:117].tolist(),
                  "half_b_indices": perm[117:].tolist()}
    return half_a, half_b, split_info


def fit_one(model, prompts, name: str, out_dir: Path) -> None:
    start = time.time()
    lens = jlens.fit(
        model, prompts,
        source_layers=SOURCE_LAYERS, target_layer=TARGET_LAYER,
        dim_batch=DIM_BATCH, max_seq_len=MAX_SEQ_LEN,
        checkpoint_path=str(out_dir / f"checkpoint_{name}.pt"),
        checkpoint_every=8,
    )
    elapsed = time.time() - start
    lens.save(str(out_dir / f"jacobian_lens_{name}.pt"))
    (out_dir / f"metadata_{name}.json").write_text(json.dumps({
        "model_name": "talkie-1930-13b-base",
        "half": name, "n_prompts": len(prompts),
        "source_layers": SOURCE_LAYERS, "target_layer": TARGET_LAYER,
        "dim_batch": DIM_BATCH, "max_seq_len": MAX_SEQ_LEN,
        "elapsed_seconds": round(elapsed, 1),
        "dtype_note": "model bf16 via memory-efficient loader (GB10); "
                      "original bridge fit hardware/dtype differ — floor is "
                      "conservative (>= original fit noise)",
        "torch": torch.__version__,
    }, indent=2))
    print(f"[{name}] done in {elapsed/60:.1f} min -> "
          f"jacobian_lens_{name}.pt", flush=True)


def main() -> None:
    mode = sys.argv[1]
    half_a, half_b, split_info = load_halves()
    (OUT_DIR / "split.json").write_text(json.dumps(split_info))

    print("loading talkie-1930-13b-base (memory-efficient)...", flush=True)
    talkie = load_talkie_memory_efficient("talkie-1930-13b-base")
    model = TalkieLensModel(talkie)
    assert model.n_layers == 40 and model.d_model == 5120

    if mode == "smoke":
        smoke_dir = OUT_DIR / "smoke"
        smoke_dir.mkdir(exist_ok=True)
        t0 = time.time()
        fit_one(model, half_a[:2], "smoke", smoke_dir)
        per_prompt = (time.time() - t0) / 2
        print(f"~{per_prompt:.0f}s/prompt -> est. "
              f"{per_prompt * 117 / 3600:.1f} h per half, "
              f"{per_prompt * 233 / 3600:.1f} h total", flush=True)
    elif mode == "both":
        fit_one(model, half_a, "half_a", OUT_DIR)
        fit_one(model, half_b, "half_b", OUT_DIR)
        print("both halves complete", flush=True)
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
