"""E-R: does the exact 50/50 lens midpoint induce a midpoint transform?

The Jacobian-lens fitter is a per-prompt arithmetic mean. Because the bridge
and WikiText endpoint lenses each contain 233 prompts with identical fit
settings, their 466-prompt balanced mixture is exactly
``J_mid = (J_bridge + J_wikitext) / 2`` for each model and layer.

Raw ``U @ J`` dictionaries therefore inherit an algebraic midpoint. Row
normalization and Procrustes fitting are nonlinear, so the induced
vintage-to-web rotation need not. This script measures its path coordinate
between the endpoint rotations and, separately, its residual off that path.
The primary measurement is how the maps act on a fixed held-out probe bank;
whole-matrix coordinates are secondary after E-Q's stability control.
"""

from __future__ import annotations

import json
import hashlib
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from eq_transform_foil import (
    DEVICE,
    LAYERS,
    SEED,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
    evaluate_map,
    fit_rotation,
    load_inputs,
)


DIA_DIR = Path(__file__).resolve().parent
OUT_DIR = DIA_DIR / "artifacts/er_midpoint_path_20260715"
PROBE_COUNT = 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state() -> dict[str, Any]:
    def command(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=DIA_DIR, text=True
        ).strip()

    status = command("status", "--porcelain")
    return {
        "commit": command("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status": status.splitlines(),
        "script_sha256": sha256(Path(__file__)),
    }


def path_stats(left: torch.Tensor, middle: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    endpoint = right - left
    middle_delta = middle - left
    endpoint_sq = endpoint.double().square().sum().clamp_min(1e-30)
    dot = (middle_delta.double() * endpoint.double()).sum()
    coordinate = dot / endpoint_sq
    residual = middle_delta.double() - coordinate * endpoint.double()
    midpoint_residual = middle_delta.double() - 0.5 * endpoint.double()
    endpoint_norm = endpoint_sq.sqrt()
    middle_norm = middle_delta.double().square().sum().sqrt()
    right_norm = (right - middle).double().square().sum().sqrt()
    return {
        "coordinate_t": float(coordinate),
        "off_path_over_endpoint": float(residual.norm() / endpoint_norm),
        "midpoint_error_over_endpoint": float(
            midpoint_residual.norm() / endpoint_norm
        ),
        "left_distance_over_endpoint": float(middle_norm / endpoint_norm),
        "right_distance_over_endpoint": float(right_norm / endpoint_norm),
    }


def action_path_stats(
    left: torch.Tensor,
    middle: torch.Tensor,
    right: torch.Tensor,
    probes: dict[str, torch.Tensor],
) -> dict[str, Any]:
    by_probe: dict[str, Any] = {}
    totals = {
        "endpoint_sq": torch.zeros((), dtype=torch.float64, device=left.device),
        "dot": torch.zeros((), dtype=torch.float64, device=left.device),
        "middle_sq": torch.zeros((), dtype=torch.float64, device=left.device),
        "right_sq": torch.zeros((), dtype=torch.float64, device=left.device),
    }
    cached: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, probe in probes.items():
        endpoint = probe @ (right - left)
        middle_delta = probe @ (middle - left)
        cached[name] = (endpoint, middle_delta)
        endpoint_d = endpoint.double()
        middle_d = middle_delta.double()
        endpoint_sq = endpoint_d.square().sum().clamp_min(1e-30)
        dot = (endpoint_d * middle_d).sum()
        coordinate = dot / endpoint_sq
        residual = middle_d - coordinate * endpoint_d
        midpoint_residual = middle_d - 0.5 * endpoint_d
        by_probe[name] = {
            "coordinate_t": float(coordinate),
            "off_path_over_endpoint": float(residual.norm() / endpoint_sq.sqrt()),
            "midpoint_error_over_endpoint": float(
                midpoint_residual.norm() / endpoint_sq.sqrt()
            ),
            "left_distance_over_endpoint": float(
                middle_d.norm() / endpoint_sq.sqrt()
            ),
            "right_distance_over_endpoint": float(
                (endpoint_d - middle_d).norm() / endpoint_sq.sqrt()
            ),
        }
        totals["endpoint_sq"] += endpoint_sq
        totals["dot"] += dot
        totals["middle_sq"] += middle_d.square().sum()
        totals["right_sq"] += (endpoint_d - middle_d).square().sum()

    coordinate = totals["dot"] / totals["endpoint_sq"]
    residual_sq = torch.zeros((), dtype=torch.float64, device=left.device)
    midpoint_residual_sq = torch.zeros(
        (), dtype=torch.float64, device=left.device
    )
    for endpoint, middle_delta in cached.values():
        endpoint_d = endpoint.double()
        middle_d = middle_delta.double()
        residual_sq += (middle_d - coordinate * endpoint_d).square().sum()
        midpoint_residual_sq += (middle_d - 0.5 * endpoint_d).square().sum()

    endpoint_norm = totals["endpoint_sq"].sqrt()
    pooled = {
        "coordinate_t": float(coordinate),
        "off_path_over_endpoint": float(residual_sq.sqrt() / endpoint_norm),
        "midpoint_error_over_endpoint": float(
            midpoint_residual_sq.sqrt() / endpoint_norm
        ),
        "left_distance_over_endpoint": float(
            totals["middle_sq"].sqrt() / endpoint_norm
        ),
        "right_distance_over_endpoint": float(
            totals["right_sq"].sqrt() / endpoint_norm
        ),
    }
    return {"pooled": pooled, "by_probe": by_probe}


def action_disagreement(
    left: torch.Tensor,
    right: torch.Tensor,
    probes: dict[str, torch.Tensor],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, probe in probes.items():
        left_action = probe @ left
        right_action = probe @ right
        out[name] = {
            "relative_disagreement": float(
                (left_action - right_action).norm()
                / left_action.norm().clamp_min(1e-12)
            ),
            "mean_action_cosine": float(
                (
                    F.normalize(left_action, dim=1)
                    * F.normalize(right_action, dim=1)
                )
                .sum(1)
                .mean()
            ),
        }
    return out


def polar_midpoint(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    u, _, vh = torch.linalg.svd(left + right, full_matrices=False)
    return u @ vh


def run() -> None:
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    u_vintage, u_web, lenses, input_meta = load_inputs()
    n = u_vintage.shape[0]
    permutation = torch.randperm(
        n, generator=torch.Generator().manual_seed(SEED)
    )
    n_train = int(n * TRAIN_FRACTION)
    n_validation = int(n * VALIDATION_FRACTION)
    fit_idx = permutation[: n_train + n_validation].to(DEVICE)
    test_idx = permutation[n_train + n_validation :].to(DEVICE)
    probe_idx = test_idx[:PROBE_COUNT]

    result: dict[str, Any] = {
        "experiment": "E-R exact midpoint path",
        "question": (
            "Does the algebraic 50/50 lens midpoint induce a midpoint "
            "vintage-to-web transform after normalization and Procrustes?"
        ),
        "inputs": input_meta,
        "midpoint_definition": "J_mid = (J_bridge + J_wikitext_foil) / 2",
        "split": {
            "seed": SEED,
            "fit": len(fit_idx),
            "test": len(test_idx),
            "action_probe_count_per_corpus": PROBE_COUNT,
        },
        "git": git_state(),
        "layers": {},
    }

    for layer in LAYERS:
        print(f"L{layer}: constructing endpoint and exact-midpoint dictionaries", flush=True)
        raw: dict[str, dict[str, torch.Tensor]] = {
            "bridge": {},
            "midpoint": {},
            "wikitext_foil": {},
        }
        for model, unembedding in (
            ("vintage", u_vintage),
            ("web", u_web),
        ):
            bridge_j = lenses["bridge"][model][layer].to(DEVICE)
            foil_j = lenses["wikitext_foil"][model][layer].to(DEVICE)
            midpoint_j = (bridge_j + foil_j) * 0.5
            raw["bridge"][model] = unembedding @ bridge_j
            raw["wikitext_foil"][model] = unembedding @ foil_j
            raw["midpoint"][model] = unembedding @ midpoint_j

        normalized = {
            corpus: {
                model: F.normalize(matrix, dim=1)
                for model, matrix in pair.items()
            }
            for corpus, pair in raw.items()
        }

        dictionary_path: dict[str, Any] = {}
        raw_midpoint_error: dict[str, float] = {}
        for model in ("vintage", "web"):
            raw_expected = (
                raw["bridge"][model] + raw["wikitext_foil"][model]
            ) * 0.5
            raw_midpoint_error[model] = float(
                (raw["midpoint"][model] - raw_expected).norm()
                / raw_expected.norm().clamp_min(1e-12)
            )
            dictionary_path[model] = path_stats(
                normalized["bridge"][model][test_idx],
                normalized["midpoint"][model][test_idx],
                normalized["wikitext_foil"][model][test_idx],
            )

        rotations: dict[str, torch.Tensor] = {}
        own_map: dict[str, Any] = {}
        d = normalized["bridge"]["vintage"].shape[1]
        zero = torch.zeros((1, d), dtype=u_vintage.dtype, device=DEVICE)
        for corpus in ("bridge", "midpoint", "wikitext_foil"):
            x = normalized[corpus]["vintage"]
            y = normalized[corpus]["web"]
            rotation, _, _ = fit_rotation(x, y, fit_idx, affine=False)
            rotations[corpus] = rotation
            own_map[corpus] = evaluate_map(
                x,
                y,
                test_idx,
                rotation,
                zero,
                zero,
                retrieval=False,
            )

        probes = {
            corpus: normalized[corpus]["vintage"][probe_idx]
            for corpus in ("bridge", "midpoint", "wikitext_foil")
        }
        action_path = action_path_stats(
            rotations["bridge"],
            rotations["midpoint"],
            rotations["wikitext_foil"],
            probes,
        )
        matrix_path = path_stats(
            rotations["bridge"],
            rotations["midpoint"],
            rotations["wikitext_foil"],
        )
        expected_rotation = polar_midpoint(
            rotations["bridge"], rotations["wikitext_foil"]
        )
        polar_comparison = action_disagreement(
            rotations["midpoint"], expected_rotation, probes
        )

        result["layers"][str(layer)] = {
            "raw_dictionary_midpoint_relative_error": raw_midpoint_error,
            "normalized_dictionary_path": dictionary_path,
            "own_map": own_map,
            "rotation_action_path": action_path,
            "rotation_matrix_path_secondary": matrix_path,
            "midpoint_vs_endpoint_polar_midpoint": polar_comparison,
        }
        pooled = action_path["pooled"]
        print(
            f"L{layer}: action t={pooled['coordinate_t']:.4f} "
            f"off-path={pooled['off_path_over_endpoint']:.4f} "
            f"midpoint-error={pooled['midpoint_error_over_endpoint']:.4f}",
            flush=True,
        )

        del raw, normalized, rotations, expected_rotation
        torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.time() - started
    out_path = OUT_DIR / "midpoint_path.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"elapsed {result['elapsed_seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    run()
