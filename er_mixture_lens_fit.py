"""E-R: complementary 50/50 bridge/WikiText Jacobian-lens fits.

The production bridge and retained WikiText lenses are each arithmetic means
over 233 per-prompt Jacobians.  Their full 466-prompt 50/50 mixture is therefore
known exactly without fitting: ``J_mid = (J_bridge + J_wikitext) / 2``.

E-R spends new fits on the useful uncertainty control.  Each source corpus is
seeded-shuffled and split into complementary parts, then cross-combined:

* mix_a = 116 bridge + 117 WikiText prompts
* mix_b = 117 bridge + 116 WikiText prompts

Both mixtures contain 233 prompts, are disjoint, and together exhaust the 466
endpoint prompts exactly once.  Fitting both Talkie models on both mixtures
produces four lenses.  Their within-mixture transforms measure sampling
variation around the algebraic midpoint; averaging mix_a and mix_b also gives a
strict end-to-end check against the endpoint midpoint (up to numerical/hardware
differences).

Modes:
  prepare                         write and validate the frozen split manifest
  smoke --model ... --mixture ... fit two prompts in a separate directory
  run   --model ... --mixture ... fit one complete 233-prompt lens, resumably
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DIA_DIR = Path(__file__).resolve().parent
BASE = DIA_DIR.parent
BRIDGE_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
FOIL_DIR = BASE / "artifacts/talkie_jlens_20260709"
OUT_DIR = DIA_DIR / "artifacts/er_mixture_lenses_20260715"
SPLIT_PATH = OUT_DIR / "split.json"

SPLIT_SEED = 1930
SOURCE_LAYERS = list(range(27, 35))
TARGET_LAYER = 39
DIM_BATCH = 64
MAX_SEQ_LEN = 128
CHECKPOINT_EVERY = 8

MODEL_NAMES = {
    "vintage": "talkie-1930-13b-base",
    "web": "talkie-web-13b-base",
}
SOURCE_PATHS = {
    "bridge": BRIDGE_DIR / "prompts.json",
    "wikitext_foil": FOIL_DIR / "prompts.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_list_sha256(prompts: list[str]) -> str:
    payload = json.dumps(
        prompts, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=DIA_DIR, text=True
        ).strip()

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status": status.splitlines(),
        "script_sha256": sha256(Path(__file__)),
    }


def load_sources() -> tuple[dict[str, list[str]], dict[str, Any]]:
    sources: dict[str, list[str]] = {}
    source_meta: dict[str, Any] = {}
    for name, path in SOURCE_PATHS.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        prompts = payload["prompts"]
        if len(prompts) != 233:
            raise ValueError(f"{name}: expected 233 prompts, found {len(prompts)}")
        sources[name] = prompts
        source_meta[name] = {
            "path": str(path.relative_to(BASE)).replace("\\", "/"),
            "file_sha256": sha256(path),
            "declared_sha256": payload.get("sha256"),
            "count": len(prompts),
            "ordered_text_sha256": text_list_sha256(prompts),
        }
    return sources, source_meta


def shuffled_indices(n: int, seed: int) -> list[int]:
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    return indices


def build_split() -> tuple[dict[str, list[str]], dict[str, Any]]:
    sources, source_meta = load_sources()
    bridge_indices = shuffled_indices(233, SPLIT_SEED)
    foil_indices = shuffled_indices(233, SPLIT_SEED + 1)

    entries = {
        "mix_a": [
            *({"source": "bridge", "index": idx} for idx in bridge_indices[:116]),
            *(
                {"source": "wikitext_foil", "index": idx}
                for idx in foil_indices[:117]
            ),
        ],
        "mix_b": [
            *({"source": "bridge", "index": idx} for idx in bridge_indices[116:]),
            *(
                {"source": "wikitext_foil", "index": idx}
                for idx in foil_indices[117:]
            ),
        ],
    }
    for offset, mixture in enumerate(("mix_a", "mix_b")):
        random.Random(SPLIT_SEED + 10 + offset).shuffle(entries[mixture])

    mixtures: dict[str, list[str]] = {}
    mixture_meta: dict[str, Any] = {}
    for name, rows in entries.items():
        prompts = [sources[row["source"]][row["index"]] for row in rows]
        mixtures[name] = prompts
        counts = {
            source: sum(row["source"] == source for row in rows)
            for source in sources
        }
        mixture_meta[name] = {
            "count": len(prompts),
            "source_counts": counts,
            "ordered_text_sha256": text_list_sha256(prompts),
            "entries": rows,
        }

    keys = {
        name: {(row["source"], row["index"]) for row in rows}
        for name, rows in entries.items()
    }
    endpoint_text_overlap = set(sources["bridge"]) & set(sources["wikitext_foil"])
    checks = {
        "mix_counts": {name: len(rows) for name, rows in entries.items()},
        "mixture_overlap_count": len(keys["mix_a"] & keys["mix_b"]),
        "mixture_union_count": len(keys["mix_a"] | keys["mix_b"]),
        "endpoint_exact_text_overlap_count": len(endpoint_text_overlap),
        "all_source_indices_used_once": (
            len(keys["mix_a"] & keys["mix_b"]) == 0
            and len(keys["mix_a"] | keys["mix_b"]) == 466
        ),
    }
    if checks["mix_counts"] != {"mix_a": 233, "mix_b": 233}:
        raise AssertionError(checks)
    if not checks["all_source_indices_used_once"]:
        raise AssertionError(checks)
    if mixture_meta["mix_a"]["source_counts"] != {
        "bridge": 116,
        "wikitext_foil": 117,
    }:
        raise AssertionError(mixture_meta["mix_a"])
    if mixture_meta["mix_b"]["source_counts"] != {
        "bridge": 117,
        "wikitext_foil": 116,
    }:
        raise AssertionError(mixture_meta["mix_b"])

    manifest = {
        "experiment": "E-R complementary corpus mixtures",
        "split_seed": SPLIT_SEED,
        "sources": source_meta,
        "mixtures": mixture_meta,
        "checks": checks,
        "fit_config": {
            "source_layers": SOURCE_LAYERS,
            "target_layer": TARGET_LAYER,
            "dim_batch": DIM_BATCH,
            "max_seq_len": MAX_SEQ_LEN,
            "checkpoint_every": CHECKPOINT_EVERY,
        },
    }
    return mixtures, manifest


def write_split() -> dict[str, Any]:
    _, manifest = build_split()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {SPLIT_PATH}")
    print(json.dumps(manifest["checks"], indent=2))
    return manifest


def make_adapter(talkie, torch, functional):
    class TalkieLensModel:
        def __init__(self, loaded_talkie) -> None:
            self._model = loaded_talkie.model
            self.tokenizer = loaded_talkie.tokenizer
            self.layers = self._model.blocks
            self.n_layers = self._model.config.n_layer
            self.d_model = self._model.config.n_embd
            self._model.eval()
            for parameter in self._model.parameters():
                parameter.requires_grad_(False)

        @property
        def input_device(self):
            return self._model.embed.weight.device

        def encode(self, text: str, *, max_length: int = 512):
            ids = self.tokenizer.encode(text, allowed_special="all")[:max_length]
            return torch.tensor(
                [ids], dtype=torch.long, device=self.input_device
            )

        def forward(self, input_ids):
            _, seq_len = input_ids.shape
            cos_sin = (
                self._model.cos[:, :seq_len],
                self._model.sin[:, :seq_len],
            )
            residual = self._model.embed(input_ids)
            residual = functional.rms_norm(residual, (residual.shape[-1],))
            embedding_residual = residual
            for block in self.layers:
                residual = block(embedding_residual, residual, cos_sin)
            return residual

        def unembed(self, residual):
            residual = functional.rms_norm(residual, (residual.shape[-1],))
            weight = self._model.lm_head_gain(self._model.lm_head)
            return functional.linear(residual.to(weight.dtype), weight).float()

    return TalkieLensModel(talkie)


def run_fit(model_key: str, mixture: str, *, smoke: bool) -> None:
    import torch
    import torch.nn.functional as functional

    sys.path.insert(0, str(BASE))
    import jlens
    from talkie_lens_ui.runtime import load_talkie_memory_efficient

    mixtures, split_manifest = build_split()
    run_git_state = git_state()
    prompts = mixtures[mixture][:2] if smoke else mixtures[mixture]
    model_name = MODEL_NAMES[model_key]
    run_dir = OUT_DIR / ("smoke" if smoke else mixture) / model_key
    run_dir.mkdir(parents=True, exist_ok=True)
    lens_path = run_dir / "jacobian_lens.pt"
    if lens_path.exists():
        print(f"already complete: {lens_path}")
        return

    print(f"loading {model_name} in bf16 on cuda", flush=True)
    talkie = load_talkie_memory_efficient(model_name)
    model = make_adapter(talkie, torch, functional)
    if model.n_layers != 40 or model.d_model != 5120:
        raise AssertionError((model.n_layers, model.d_model))

    started = time.time()
    lens = jlens.fit(
        model,
        prompts,
        source_layers=SOURCE_LAYERS,
        target_layer=TARGET_LAYER,
        dim_batch=DIM_BATCH,
        max_seq_len=MAX_SEQ_LEN,
        checkpoint_path=str(run_dir / "checkpoint.pt"),
        checkpoint_every=1 if smoke else CHECKPOINT_EVERY,
    )
    if lens.n_prompts != len(prompts):
        raise RuntimeError(
            f"fit skipped prompts: expected {len(prompts)}, got {lens.n_prompts}"
        )
    lens.save(str(lens_path))
    elapsed = time.time() - started
    metadata = {
        "experiment": "E-R complementary corpus mixtures",
        "model_key": model_key,
        "model_name": model_name,
        "mixture": mixture,
        "smoke": smoke,
        "n_prompts": len(prompts),
        "mixture_ordered_text_sha256": text_list_sha256(prompts),
        "source_counts": (
            split_manifest["mixtures"][mixture]["source_counts"]
            if not smoke
            else None
        ),
        "split_manifest_sha256": sha256(SPLIT_PATH)
        if SPLIT_PATH.exists()
        else None,
        "fit_config": split_manifest["fit_config"],
        "elapsed_seconds": elapsed,
        "git": run_git_state,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "model_dtype": "bfloat16",
        },
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"complete: {model_name}/{mixture} in {elapsed / 60:.1f} min -> "
        f"{lens_path}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    for command in ("smoke", "run"):
        child = subparsers.add_parser(command)
        child.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
        child.add_argument(
            "--mixture", choices=("mix_a", "mix_b"), required=True
        )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        write_split()
    else:
        write_split()
        run_fit(args.model, args.mixture, smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
