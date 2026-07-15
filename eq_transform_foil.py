"""E-Q: characterize the vintage-to-web map under clean and contaminated lenses.

The same two Talkie checkpoints were fitted with Jacobian lenses on two corpora:

* a shared pre-1931 bridge corpus (the clean comparison used by E-A--E-O), and
* modern WikiText, retained as a known-contaminated foil.

For each corpus and layer this experiment constructs token-aligned, row-normalized
readout dictionaries V = U @ J and fits the vintage-to-web map on one shared token
split.  The all-layer screen compares origin-preserving orthogonal maps.  At the
middle layer it tests a nested family: origin rotation, affine rotation, affine
similarity, and ridge-linear affine map.  Cross-corpus application asks whether a
map learned through one lens corpus works through the other.

Raw transform distance is secondary because weakly supported tail directions can
rotate freely.  The primary distance is disagreement in the maps' action on held-
out dictionary rows.  Split-half fits provide an internal stability reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ea_dictionary_geometry import (
    VINTAGE_SNAP,
    WEB_SNAP,
    clean_word_tokens,
    load_jacobians,
    load_unembedding,
    procrustes,
)


DEVICE = "cuda"
SEED = 1930
LAYERS = list(range(27, 35))
MID_LAYER = 31
TRAIN_FRACTION = 0.65
VALIDATION_FRACTION = 0.10
RIDGE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
RETRIEVAL_BATCH = 512

ROOT = Path.home() / "mechinterp-play"
DIA_DIR = ROOT / "diachrony"
OUT_DIR = DIA_DIR / "artifacts/eq_transform_foil_20260715"
BRIDGE_DIR = ROOT / "artifacts/talkie_jlens_pre1931_bridge_20260709"
FOIL_DIR = ROOT / "artifacts/talkie_jlens_20260709"

LENS_PATHS = {
    "bridge": {
        "vintage": BRIDGE_DIR / "talkie-1930-13b-base/jacobian_lens.pt",
        "web": BRIDGE_DIR / "talkie-web-13b-base/jacobian_lens.pt",
    },
    "wikitext_foil": {
        "vintage": FOIL_DIR / "talkie-1930-13b-base/jacobian_lens.pt",
        "web": FOIL_DIR / "talkie-web-13b-base/jacobian_lens.pt",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def fit_rotation(
    x: torch.Tensor,
    y: torch.Tensor,
    idx: torch.Tensor,
    *,
    affine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = x.shape[1]
    if affine:
        mu_x = x[idx].mean(0, keepdim=True)
        mu_y = y[idx].mean(0, keepdim=True)
    else:
        mu_x = torch.zeros((1, d), device=x.device, dtype=x.dtype)
        mu_y = torch.zeros((1, d), device=y.device, dtype=y.dtype)
    rotation = procrustes(x[idx] - mu_x, y[idx] - mu_y)
    return rotation, mu_x, mu_y


def fit_similarity_scale(
    x: torch.Tensor,
    y: torch.Tensor,
    idx: torch.Tensor,
    rotation: torch.Tensor,
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
) -> float:
    xr = (x[idx] - mu_x) @ rotation
    yc = y[idx] - mu_y
    return float((xr * yc).sum() / xr.square().sum().clamp_min(1e-12))


def predict(
    x: torch.Tensor,
    mapping: torch.Tensor,
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    return ((x - mu_x) @ mapping) * scale + mu_y


def evaluate_prediction(
    pred: torch.Tensor,
    target: torch.Tensor,
    mu_y: torch.Tensor,
    *,
    retrieval: bool,
) -> dict[str, float]:
    pred_n = F.normalize(pred, dim=1)
    target_n = F.normalize(target, dim=1)
    paired_cosine = float((pred_n * target_n).sum(1).mean())
    error = pred - target
    centered_target = target - mu_y
    relative_error = float(
        error.norm() / centered_target.norm().clamp_min(1e-12)
    )
    r2 = 1.0 - float(
        error.square().sum() / centered_target.square().sum().clamp_min(1e-12)
    )
    out = {
        "paired_cosine": paired_cosine,
        "relative_error": relative_error,
        "centered_r2": r2,
        "predicted_norm_mean": float(pred.norm(dim=1).mean()),
        "target_norm_mean": float(target.norm(dim=1).mean()),
    }
    if retrieval:
        correct = 0
        for start in range(0, len(pred_n), RETRIEVAL_BATCH):
            stop = min(start + RETRIEVAL_BATCH, len(pred_n))
            similarities = pred_n[start:stop] @ target_n.T
            expected = torch.arange(start, stop, device=pred.device)
            correct += int((similarities.argmax(1) == expected).sum())
        out["retrieval_at_1"] = correct / len(pred_n)
        out["retrieval_chance"] = 1.0 / len(pred_n)
    return out


def evaluate_map(
    x: torch.Tensor,
    y: torch.Tensor,
    idx: torch.Tensor,
    mapping: torch.Tensor,
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
    *,
    scale: float = 1.0,
    retrieval: bool = True,
) -> dict[str, float]:
    return evaluate_prediction(
        predict(x[idx], mapping, mu_x, mu_y, scale),
        y[idx],
        mu_y,
        retrieval=retrieval,
    )


def fit_ridge_linear(
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    validation_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    mu_x = x[train_idx].mean(0, keepdim=True)
    mu_y = y[train_idx].mean(0, keepdim=True)
    x_train = x[train_idx] - mu_x
    y_train = y[train_idx] - mu_y
    n = len(train_idx)
    gram = x_train.T @ x_train / n
    cross = x_train.T @ y_train / n
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0)
    projected_cross = eigenvectors.T @ cross
    base = float(eigenvalues.mean())

    candidates = []
    best: tuple[float, torch.Tensor] | None = None
    for alpha in RIDGE_ALPHAS:
        ridge = alpha * base
        mapping = eigenvectors @ (
            projected_cross / (eigenvalues[:, None] + ridge)
        )
        metrics = evaluate_map(
            x,
            y,
            validation_idx,
            mapping,
            mu_x,
            mu_y,
            retrieval=False,
        )
        candidates.append({"alpha": alpha, "ridge": ridge, **metrics})
        score = metrics["relative_error"]
        if best is None or score < best[0]:
            best = (score, mapping)

    assert best is not None
    selected = min(candidates, key=lambda row: row["relative_error"])
    return best[1], mu_x, mu_y, {
        "base_mean_eigenvalue": base,
        "selected_alpha": selected["alpha"],
        "selected_ridge": selected["ridge"],
        "validation": candidates,
    }


def singular_summary(mapping: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    u, singular_values, vh = torch.linalg.svd(mapping, full_matrices=False)
    polar_rotation = u @ vh
    positive = singular_values.clamp_min(1e-12)
    geometric_mean = positive.log().mean().exp()
    normalized = positive / geometric_mean
    quantiles = torch.quantile(
        positive,
        torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0], device=mapping.device),
    )
    scaled_polar_error = float(
        (singular_values - singular_values.mean()).norm()
        / singular_values.norm().clamp_min(1e-12)
    )
    return polar_rotation, {
        "minimum": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "maximum": float(quantiles[6]),
        "geometric_mean": float(geometric_mean),
        "log_singular_sd": float(normalized.log().std()),
        "fraction_within_10pct_of_geomean": float(
            ((normalized >= 0.9) & (normalized <= 1.1)).float().mean()
        ),
        "scaled_polar_error_fraction": scaled_polar_error,
    }


def rotation_distance(
    left: torch.Tensor,
    right: torch.Tensor,
    probes: dict[str, torch.Tensor],
) -> dict[str, Any]:
    d = left.shape[0]
    out: dict[str, Any] = {
        "frobenius_over_sqrt_d": float((left - right).norm() / math.sqrt(d)),
        "frobenius_cosine": float((left * right).sum() / d),
        "action": {},
    }
    for label, probe in probes.items():
        left_action = probe @ left
        right_action = probe @ right
        out["action"][label] = {
            "relative_disagreement": float(
                (left_action - right_action).norm()
                / probe.norm().clamp_min(1e-12)
            ),
            "mean_action_cosine": float(
                (F.normalize(left_action, dim=1) * F.normalize(right_action, dim=1))
                .sum(1)
                .mean()
            ),
        }
    return out


def general_map_distance(
    left: torch.Tensor,
    right: torch.Tensor,
    probes: dict[str, torch.Tensor],
) -> dict[str, Any]:
    midpoint = (left.norm() + right.norm()) / 2
    out: dict[str, Any] = {
        "relative_frobenius": float((left - right).norm() / midpoint.clamp_min(1e-12)),
        "frobenius_cosine": float(
            F.cosine_similarity(left.flatten(), right.flatten(), dim=0)
        ),
        "action": {},
    }
    for label, probe in probes.items():
        left_action = probe @ left
        right_action = probe @ right
        scale = (left_action.norm() + right_action.norm()) / 2
        out["action"][label] = {
            "relative_disagreement": float(
                (left_action - right_action).norm() / scale.clamp_min(1e-12)
            ),
            "mean_action_cosine": float(
                (F.normalize(left_action, dim=1) * F.normalize(right_action, dim=1))
                .sum(1)
                .mean()
            ),
        }
    return out


def family_screen(
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    validation_idx: torch.Tensor,
    test_idx: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    d = x.shape[1]
    zero = torch.zeros((1, d), device=x.device, dtype=x.dtype)
    rotation_origin, _, _ = fit_rotation(x, y, train_idx, affine=False)
    rotation_affine, mu_x, mu_y = fit_rotation(x, y, train_idx, affine=True)
    similarity_scale = fit_similarity_scale(
        x, y, train_idx, rotation_affine, mu_x, mu_y
    )
    linear, linear_mu_x, linear_mu_y, ridge = fit_ridge_linear(
        x, y, train_idx, validation_idx
    )
    polar_rotation, singular = singular_summary(linear)

    families = {
        "identity_origin": evaluate_map(
            x, y, test_idx, torch.eye(d, device=x.device), zero, zero
        ),
        "orthogonal_origin": evaluate_map(
            x, y, test_idx, rotation_origin, zero, zero
        ),
        "orthogonal_affine": evaluate_map(
            x, y, test_idx, rotation_affine, mu_x, mu_y
        ),
        "similarity_affine": {
            "scale": similarity_scale,
            **evaluate_map(
                x,
                y,
                test_idx,
                rotation_affine,
                mu_x,
                mu_y,
                scale=similarity_scale,
            ),
        },
        "ridge_linear_affine": {
            **evaluate_map(
                x, y, test_idx, linear, linear_mu_x, linear_mu_y
            ),
            "ridge": ridge,
            "singular_values": singular,
        },
        "linear_polar_rotation_affine": evaluate_map(
            x, y, test_idx, polar_rotation, linear_mu_x, linear_mu_y
        ),
    }
    maps = {
        "rotation_origin": rotation_origin,
        "rotation_affine": rotation_affine,
        "linear": linear,
        "linear_polar_rotation": polar_rotation,
        "mu_x": mu_x,
        "mu_y": mu_y,
        "linear_mu_x": linear_mu_x,
        "linear_mu_y": linear_mu_y,
    }
    return families, maps


def synthetic_smoke() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, d = 900, 32
    x = F.normalize(torch.randn(n, d, device=device), dim=1)
    q, _ = torch.linalg.qr(torch.randn(d, d, device=device))
    y_rotation = x @ q + 0.003 * torch.randn_like(x)
    perm = torch.randperm(n, device=device)
    train, validation, test = perm[:600], perm[600:750], perm[750:]
    families_rotation, _ = family_screen(
        x, y_rotation, train, validation, test
    )
    assert families_rotation["orthogonal_origin"]["paired_cosine"] > 0.999

    stretch = torch.linspace(0.4, 1.8, d, device=device)
    y_stretch = x @ (q @ torch.diag(stretch))
    families_stretch, _ = family_screen(x, y_stretch, train, validation, test)
    assert (
        families_stretch["ridge_linear_affine"]["relative_error"]
        < families_stretch["orthogonal_affine"]["relative_error"] * 0.25
    )
    print(json.dumps({
        "rotation": families_rotation,
        "stretch": families_stretch,
        "pass": True,
    }, indent=2))


def load_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, dict[str, dict[int, torch.Tensor]]],
    dict[str, Any],
]:
    vintage_vocab = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    web_vocab = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vintage_vocab) & set(web_vocab))
    vintage_ids = torch.tensor([vintage_vocab[token] for token in shared])
    web_ids = torch.tensor([web_vocab[token] for token in shared])

    vintage_unembedding = load_unembedding(VINTAGE_SNAP / "final.ckpt")
    u_vintage = vintage_unembedding.index_select(0, vintage_ids).to(DEVICE)
    del vintage_unembedding
    web_unembedding = load_unembedding(WEB_SNAP / "base.ckpt")
    u_web = web_unembedding.index_select(0, web_ids).to(DEVICE)
    del web_unembedding

    lenses: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    hashes: dict[str, dict[str, str]] = {}
    for corpus, paths in LENS_PATHS.items():
        lenses[corpus] = {}
        hashes[corpus] = {}
        for model, path in paths.items():
            print(f"loading {corpus}/{model}: {path}", flush=True)
            lenses[corpus][model] = load_jacobians(path)
            hashes[corpus][model] = sha256(path)

    return u_vintage, u_web, lenses, {
        "n_shared": len(shared),
        "lens_sha256": hashes,
    }


def run() -> None:
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    u_vintage, u_web, lenses, input_meta = load_inputs()
    n = u_vintage.shape[0]
    generator = torch.Generator().manual_seed(SEED)
    permutation = torch.randperm(n, generator=generator)
    n_train = int(n * TRAIN_FRACTION)
    n_validation = int(n * VALIDATION_FRACTION)
    train_idx = permutation[:n_train].to(DEVICE)
    validation_idx = permutation[n_train:n_train + n_validation].to(DEVICE)
    fit_idx = permutation[:n_train + n_validation].to(DEVICE)
    test_idx = permutation[n_train + n_validation:].to(DEVICE)

    result: dict[str, Any] = {
        "experiment": "E-Q transform-family foil",
        "question": "Does the vintage-to-web map persist across lens-fitting corpora?",
        "inputs": input_meta,
        "split": {
            "seed": SEED,
            "train": len(train_idx),
            "validation": len(validation_idx),
            "fit_for_layer_screen": len(fit_idx),
            "test": len(test_idx),
        },
        "layers": {},
        "mid_layer": MID_LAYER,
        "git": git_state(),
    }
    saved_maps: dict[str, torch.Tensor] = {}

    for layer in LAYERS:
        print(f"\nL{layer}: constructing four dictionaries", flush=True)
        dictionaries: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for corpus in ("bridge", "wikitext_foil"):
            x = F.normalize(
                u_vintage @ lenses[corpus]["vintage"][layer].to(DEVICE), dim=1
            )
            y = F.normalize(
                u_web @ lenses[corpus]["web"][layer].to(DEVICE), dim=1
            )
            dictionaries[corpus] = (x, y)

        layer_maps: dict[str, torch.Tensor] = {}
        own: dict[str, Any] = {}
        zero = torch.zeros((1, u_vintage.shape[1]), device=DEVICE)
        for corpus, (x, y) in dictionaries.items():
            rotation, _, _ = fit_rotation(x, y, fit_idx, affine=False)
            layer_maps[corpus] = rotation
            own[corpus] = evaluate_map(
                x, y, test_idx, rotation, zero, zero, retrieval=True
            )

        bridge_r = layer_maps["bridge"]
        foil_r = layer_maps["wikitext_foil"]
        probes = {
            corpus: pair[0][test_idx]
            for corpus, pair in dictionaries.items()
        }
        comparison = rotation_distance(bridge_r, foil_r, probes)
        cross_application = {
            "bridge_map_on_wikitext": evaluate_map(
                dictionaries["wikitext_foil"][0],
                dictionaries["wikitext_foil"][1],
                test_idx,
                bridge_r,
                zero,
                zero,
            ),
            "wikitext_map_on_bridge": evaluate_map(
                dictionaries["bridge"][0],
                dictionaries["bridge"][1],
                test_idx,
                foil_r,
                zero,
                zero,
            ),
        }
        result["layers"][str(layer)] = {
            "own_map": own,
            "rotation_distance": comparison,
            "cross_application": cross_application,
        }
        print(
            f"L{layer}: trace-cos={comparison['frobenius_cosine']:.4f} "
            f"action bridge={comparison['action']['bridge']['relative_disagreement']:.4f} "
            f"foil={comparison['action']['wikitext_foil']['relative_disagreement']:.4f}",
            flush=True,
        )

        if layer == MID_LAYER:
            families: dict[str, Any] = {}
            family_maps: dict[str, dict[str, torch.Tensor]] = {}
            for corpus, (x, y) in dictionaries.items():
                print(f"L{layer}: family screen for {corpus}", flush=True)
                families[corpus], family_maps[corpus] = family_screen(
                    x, y, train_idx, validation_idx, test_idx
                )

            half_a = fit_idx[::2]
            half_b = fit_idx[1::2]
            half_maps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for corpus, (x, y) in dictionaries.items():
                ra, _, _ = fit_rotation(x, y, half_a, affine=False)
                rb, _, _ = fit_rotation(x, y, half_b, affine=False)
                half_maps[corpus] = (ra, rb)

            stability = {
                corpus: rotation_distance(ra, rb, {corpus: probes[corpus]})
                for corpus, (ra, rb) in half_maps.items()
            }
            stability["cross_corpus_half_a"] = rotation_distance(
                half_maps["bridge"][0],
                half_maps["wikitext_foil"][0],
                probes,
            )
            stability["cross_corpus_half_b"] = rotation_distance(
                half_maps["bridge"][1],
                half_maps["wikitext_foil"][1],
                probes,
            )

            family_cross_application: dict[str, Any] = {}
            for source, target in (
                ("bridge", "wikitext_foil"),
                ("wikitext_foil", "bridge"),
            ):
                source_maps = family_maps[source]
                target_x, target_y = dictionaries[target]
                family_cross_application[f"{source}_map_on_{target}"] = {
                    "orthogonal_origin": evaluate_map(
                        target_x,
                        target_y,
                        test_idx,
                        source_maps["rotation_origin"],
                        zero,
                        zero,
                    ),
                    "orthogonal_affine": evaluate_map(
                        target_x,
                        target_y,
                        test_idx,
                        source_maps["rotation_affine"],
                        source_maps["mu_x"],
                        source_maps["mu_y"],
                    ),
                    "similarity_affine": evaluate_map(
                        target_x,
                        target_y,
                        test_idx,
                        source_maps["rotation_affine"],
                        source_maps["mu_x"],
                        source_maps["mu_y"],
                        scale=families[source]["similarity_affine"]["scale"],
                    ),
                    "ridge_linear_affine": evaluate_map(
                        target_x,
                        target_y,
                        test_idx,
                        source_maps["linear"],
                        source_maps["linear_mu_x"],
                        source_maps["linear_mu_y"],
                    ),
                }

            result["family_screen"] = families
            result["mid_layer_family_cross_application"] = (
                family_cross_application
            )
            result["mid_layer_map_comparison"] = {
                "origin_rotations": rotation_distance(
                    family_maps["bridge"]["rotation_origin"],
                    family_maps["wikitext_foil"]["rotation_origin"],
                    probes,
                ),
                "affine_rotations": rotation_distance(
                    family_maps["bridge"]["rotation_affine"],
                    family_maps["wikitext_foil"]["rotation_affine"],
                    probes,
                ),
                "ridge_linear_maps": general_map_distance(
                    family_maps["bridge"]["linear"],
                    family_maps["wikitext_foil"]["linear"],
                    probes,
                ),
                "split_half_stability": stability,
            }
            for corpus, maps in family_maps.items():
                for name, tensor in maps.items():
                    saved_maps[f"{corpus}_{name}"] = tensor.detach().cpu()

        del dictionaries, layer_maps
        torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.time() - started
    torch.save(saved_maps, OUT_DIR / "mid_layer_maps.pt")
    (OUT_DIR / "transform_foil.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {OUT_DIR / 'transform_foil.json'}", flush=True)
    print(f"elapsed {result['elapsed_seconds'] / 60:.1f} minutes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run"))
    args = parser.parse_args()
    if args.mode == "smoke":
        synthetic_smoke()
    else:
        run()


if __name__ == "__main__":
    main()
