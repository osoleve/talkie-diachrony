"""E-A: Diachronic J-space dictionary geometry, vintage vs. web Talkie.

Builds per-layer steering dictionaries V_l = U_shared @ J_l for both models
over the intersection of their BPE vocabularies, then measures:

  1. Participation ratio (effective dictionary dimensionality) per layer.
  2. Linear CKA between the two models' dictionaries at matched layers,
     with a shuffled-token noise floor and a within-model cross-layer ceiling.
  3. Orthogonal Procrustes fit on a token split, held-out retrieval@1,
     and a per-token post-rotation alignment score whose low end is the
     candidate set for diachronic workspace drift.

No model forward passes: only the fitted lens Jacobians and the two
unembedding matrices. Dictionary entries follow the linearized readout
(unembedding applied to the transported residual); the final rms_norm is a
per-example rescaling and drops out of the cosine/CKA geometry reported here.
"""

import json
from pathlib import Path

import torch
from tiktoken.load import load_tiktoken_bpe

DEVICE = "cuda"
SEED = 1930
FIT_FRACTION = 0.75

HUB = Path.home() / ".cache/huggingface/hub"
VINTAGE_SNAP = (
    HUB / "models--talkie-lm--talkie-1930-13b-base/snapshots/"
    "b7c97680791f7fca4262c3c80b36ff7d666faab0"
)
WEB_SNAP = (
    HUB / "models--talkie-lm--talkie-web-13b-base/snapshots/"
    "1e5b771c9d38d44f54d35e722c5c0d73da418dd8"
)
LENS_DIR = (
    Path.home() / "mechinterp-play/artifacts/talkie_jlens_pre1931_bridge_20260709"
)
OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_word_tokens(vocab_path: Path) -> dict[bytes, int]:
    """Leading-space, all-alphabetic ASCII tokens of length >= 3."""
    ranks = load_tiktoken_bpe(str(vocab_path))
    out = {}
    for token, rank in ranks.items():
        if rank >= 65535 or not token.startswith(b" "):
            continue
        body = token[1:]
        if len(body) >= 3 and body.isascii() and body.isalpha():
            out[token] = rank
    return out


def load_unembedding(ckpt_path: Path) -> torch.Tensor:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    return state["lm_head"].float()


def load_jacobians(lens_path: Path) -> dict[int, torch.Tensor]:
    payload = torch.load(lens_path, map_location="cpu", weights_only=False)
    return {int(k): v.float() for k, v in payload["J"].items()}


def participation_ratio(v: torch.Tensor) -> float:
    rows = torch.nn.functional.normalize(v, dim=1)
    rows = rows - rows.mean(0, keepdim=True)
    cov = rows.T @ rows / rows.shape[0]
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    return float(eig.sum().square() / eig.square().sum())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = x - x.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    hsic = (xc.T @ yc).square().sum()
    nx = (xc.T @ xc).square().sum().sqrt()
    ny = (yc.T @ yc).square().sum().sqrt()
    return float(hsic / (nx * ny))


def procrustes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Orthogonal R minimizing ||x @ R - y||_F."""
    u, _, vt = torch.linalg.svd(x.T @ y)
    return u @ vt


def main() -> None:
    vintage_vocab = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    web_vocab = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vintage_vocab) & set(web_vocab))
    print(
        f"clean word tokens: vintage={len(vintage_vocab)} web={len(web_vocab)} "
        f"shared={len(shared)}"
    )

    vintage_ids = torch.tensor([vintage_vocab[t] for t in shared])
    web_ids = torch.tensor([web_vocab[t] for t in shared])
    words = [t.decode("utf-8", "replace").strip() for t in shared]

    u_vintage = (
        load_unembedding(VINTAGE_SNAP / "final.ckpt")
        .index_select(0, vintage_ids)
        .to(DEVICE)
    )
    u_web = (
        load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, web_ids).to(DEVICE)
    )
    j_vintage = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_web = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    layers = sorted(j_vintage)
    print(f"layers: {layers}")

    n = len(shared)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n, generator=gen)
    n_fit = int(n * FIT_FRACTION)
    fit_idx, test_idx = perm[:n_fit].to(DEVICE), perm[n_fit:].to(DEVICE)
    shuffle = torch.randperm(n, generator=gen).to(DEVICE)

    results = {"n_shared": n, "n_fit": n_fit, "n_test": n - n_fit, "layers": {}}
    drift_all = torch.zeros(len(layers), n)

    for li, layer in enumerate(layers):
        jv = j_vintage[layer].to(DEVICE)
        jw = j_web[layer].to(DEVICE)
        v_vintage = u_vintage @ jv
        v_web = u_web @ jw

        vn = torch.nn.functional.normalize(v_vintage, dim=1)
        wn = torch.nn.functional.normalize(v_web, dim=1)

        row = {
            "pr_vintage": participation_ratio(v_vintage),
            "pr_web": participation_ratio(v_web),
            "cka": linear_cka(vn, wn),
            "cka_shuffled": linear_cka(vn, wn[shuffle]),
        }

        r = procrustes(vn[fit_idx], wn[fit_idx])
        rotated = vn[test_idx] @ r
        target = wn[test_idx]
        sim = torch.nn.functional.normalize(rotated, dim=1) @ target.T
        row["retrieval_at_1"] = float(
            (sim.argmax(1) == torch.arange(len(test_idx), device=DEVICE))
            .float()
            .mean()
        )
        row["retrieval_chance"] = 1.0 / len(test_idx)
        row["mean_test_cosine"] = float(sim.diagonal().mean())

        # Baseline: identity map (no rotation) on the same held-out split.
        sim0 = vn[test_idx] @ target.T
        row["retrieval_at_1_identity"] = float(
            (sim0.argmax(1) == torch.arange(len(test_idx), device=DEVICE))
            .float()
            .mean()
        )

        # Per-token drift score over ALL tokens under the fit rotation.
        drift_all[li] = (
            torch.nn.functional.normalize(vn @ r, dim=1) * wn
        ).sum(1).cpu()

        results["layers"][layer] = row
        print(f"L{layer}: {json.dumps(row)}")
        del jv, jw, v_vintage, v_web, vn, wn

    # Within-model cross-layer CKA ceiling at the band edges (vintage model).
    jv_lo = j_vintage[layers[0]].to(DEVICE)
    jv_hi = j_vintage[layers[-1]].to(DEVICE)
    v_lo = torch.nn.functional.normalize(u_vintage @ jv_lo, dim=1)
    v_hi = torch.nn.functional.normalize(u_vintage @ jv_hi, dim=1)
    results["cka_within_vintage_L{}_L{}".format(layers[0], layers[-1])] = linear_cka(
        v_lo, v_hi
    )

    mean_drift = drift_all.mean(0)
    order = mean_drift.argsort()
    fit_mask = torch.zeros(n, dtype=torch.bool)
    fit_mask[perm[:n_fit]] = True

    def describe(idx: int) -> dict:
        return {
            "word": words[idx],
            "mean_cosine": round(float(mean_drift[idx]), 4),
            "vintage_bpe_rank": int(vintage_ids[idx]),
            "web_bpe_rank": int(web_ids[idx]),
            "in_fit_split": bool(fit_mask[idx]),
        }

    results["most_drifted"] = [describe(int(i)) for i in order[:60]]
    results["least_drifted"] = [describe(int(i)) for i in order[-30:]]

    # Frequency confound check: BPE rank (merge order ~ frequency proxy)
    # versus drift score, Spearman via rank correlation.
    def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
        ar = a.argsort().argsort().float()
        br = b.argsort().argsort().float()
        ar = (ar - ar.mean()) / ar.std()
        br = (br - br.mean()) / br.std()
        return float((ar * br).mean())

    results["spearman_drift_vs_vintage_rank"] = spearman(
        mean_drift, vintage_ids.float()
    )
    results["spearman_drift_vs_web_rank"] = spearman(mean_drift, web_ids.float())

    torch.save(
        {"words": words, "mean_drift": mean_drift, "per_layer_drift": drift_all,
         "vintage_ids": vintage_ids, "web_ids": web_ids},
        OUT_DIR / "drift_scores.pt",
    )
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {OUT_DIR}/results.json")
    print("\nWithin-vintage cross-layer CKA (ceiling-ish):",
          results[f"cka_within_vintage_L{layers[0]}_L{layers[-1]}"])
    print("\nMost drifted:", [d["word"] for d in results["most_drifted"][:40]])
    print("\nLeast drifted:", [d["word"] for d in results["least_drifted"][-15:]])


if __name__ == "__main__":
    main()
