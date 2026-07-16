"""E-R cloud control: where do complementary mixture transforms land?

The two cloud corpora are disjoint balanced samples whose union is exactly the
bridge and WikiText endpoint corpora.  This analysis measures each induced
vintage-to-web rotation relative to the endpoint rotations, then asks whether
their average action recovers the endpoint midpoint.  It also separates the
sampling half-span from displacement of the sampling center.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ea_dictionary_geometry import load_jacobians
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
from er_midpoint_path import action_path_stats, path_stats


DIA_DIR = Path(__file__).resolve().parent
CLOUD_DIR = DIA_DIR / "artifacts/er_mixture_lenses_20260715_cloud"
EXACT_PATH = DIA_DIR / "artifacts/er_midpoint_path_20260715/midpoint_path.json"
OUT_DIR = DIA_DIR / "artifacts/er_cloud_mixture_analysis_20260716"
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
        "execution_commit": command("rev-parse", "HEAD"),
        "analysis_source_commit": os.environ.get("ER_ANALYSIS_SOURCE_COMMIT"),
        "dirty": bool(status),
        "status": status.splitlines(),
        "script_sha256": sha256(Path(__file__)),
    }


def load_cloud_inputs() -> tuple[
    dict[str, dict[str, dict[int, torch.Tensor]]], dict[str, Any]
]:
    lenses: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    metadata: dict[str, Any] = {}
    for mixture in ("mix_a", "mix_b"):
        lenses[mixture] = {}
        metadata[mixture] = {}
        for model in ("vintage", "web"):
            run_dir = CLOUD_DIR / mixture / model
            lens_path = run_dir / "jacobian_lens.pt"
            metadata_path = run_dir / "metadata.json"
            print(f"loading {mixture}/{model}: {lens_path}", flush=True)
            lenses[mixture][model] = load_jacobians(lens_path)
            run_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if run_meta["n_prompts"] != 233 or run_meta["smoke"]:
                raise ValueError(run_meta)
            metadata[mixture][model] = {
                "lens_sha256": sha256(lens_path),
                "metadata_sha256": sha256(metadata_path),
                "run": run_meta,
            }

    split_path = CLOUD_DIR / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    checks = split["checks"]
    if checks["mix_counts"] != {"mix_a": 233, "mix_b": 233}:
        raise ValueError(checks)
    if checks["mixture_overlap_count"] != 0:
        raise ValueError(checks)
    if checks["mixture_union_count"] != 466:
        raise ValueError(checks)
    if not checks["all_source_indices_used_once"]:
        raise ValueError(checks)

    return lenses, {
        "runs": metadata,
        "split_sha256": sha256(split_path),
        "split_checks": checks,
    }


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(
        (left.double() * right.double()).sum()
        / (
            left.double().norm().clamp_min(1e-30)
            * right.double().norm().clamp_min(1e-30)
        )
    )


def sampling_span(
    left: torch.Tensor,
    mix_a: torch.Tensor,
    mix_b: torch.Tensor,
    right: torch.Tensor,
    probes: dict[str, torch.Tensor],
) -> dict[str, Any]:
    by_probe: dict[str, Any] = {}
    total_span_sq = torch.zeros((), dtype=torch.float64, device=left.device)
    total_endpoint_sq = torch.zeros((), dtype=torch.float64, device=left.device)
    for name, probe in probes.items():
        span = probe @ (mix_a - mix_b) * 0.5
        endpoint = probe @ (right - left)
        span_sq = span.double().square().sum()
        endpoint_sq = endpoint.double().square().sum().clamp_min(1e-30)
        by_probe[name] = {
            "sampling_half_span_over_endpoint": float(
                span_sq.sqrt() / endpoint_sq.sqrt()
            ),
            "mix_action_cosine": float(
                (
                    F.normalize(probe @ mix_a, dim=1)
                    * F.normalize(probe @ mix_b, dim=1)
                )
                .sum(1)
                .mean()
            ),
        }
        total_span_sq += span_sq
        total_endpoint_sq += endpoint_sq
    by_probe["pooled"] = {
        "sampling_half_span_over_endpoint": float(
            total_span_sq.sqrt() / total_endpoint_sq.sqrt().clamp_min(1e-30)
        )
    }
    return by_probe


def run() -> None:
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    u_vintage, u_web, endpoints, endpoint_meta = load_inputs()
    cloud, cloud_meta = load_cloud_inputs()

    exact_reference = json.loads(EXACT_PATH.read_text(encoding="utf-8"))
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
        "experiment": "E-R complementary cloud sampling control",
        "question": (
            "Do two complementary balanced corpus fits straddle the exact "
            "endpoint midpoint, and how large is their sampling half-span?"
        ),
        "endpoint_inputs": endpoint_meta,
        "cloud_inputs": cloud_meta,
        "exact_midpoint_reference": {
            "path": str(EXACT_PATH.relative_to(DIA_DIR)),
            "sha256": sha256(EXACT_PATH),
            "experiment": exact_reference["experiment"],
        },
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
        print(f"L{layer}: constructing endpoint and cloud dictionaries", flush=True)
        raw: dict[str, dict[str, torch.Tensor]] = {}
        lens_center: dict[str, Any] = {}
        for corpus in ("bridge", "wikitext_foil", "mix_a", "mix_b"):
            raw[corpus] = {}
            source = endpoints if corpus in endpoints else cloud
            for model, unembedding in (
                ("vintage", u_vintage),
                ("web", u_web),
            ):
                raw[corpus][model] = (
                    unembedding @ source[corpus][model][layer].to(DEVICE)
                )

        normalized = {
            corpus: {
                model: F.normalize(matrix, dim=1)
                for model, matrix in pair.items()
            }
            for corpus, pair in raw.items()
        }

        dictionary_paths: dict[str, Any] = {}
        for model in ("vintage", "web"):
            endpoint_center_j = (
                endpoints["bridge"][model][layer]
                + endpoints["wikitext_foil"][model][layer]
            ) * 0.5
            cloud_center_j = (
                cloud["mix_a"][model][layer]
                + cloud["mix_b"][model][layer]
            ) * 0.5
            lens_center[model] = {
                "relative_error": float(
                    (cloud_center_j - endpoint_center_j).double().norm()
                    / endpoint_center_j.double().norm().clamp_min(1e-30)
                ),
                "cosine": cosine(cloud_center_j, endpoint_center_j),
            }
            left = normalized["bridge"][model][test_idx]
            right = normalized["wikitext_foil"][model][test_idx]
            mix_a = normalized["mix_a"][model][test_idx]
            mix_b = normalized["mix_b"][model][test_idx]
            dictionary_paths[model] = {
                "mix_a": path_stats(left, mix_a, right),
                "mix_b": path_stats(left, mix_b, right),
                "sampling_center": path_stats(
                    left, (mix_a + mix_b) * 0.5, right
                ),
            }

        rotations: dict[str, torch.Tensor] = {}
        own_map: dict[str, Any] = {}
        d = normalized["bridge"]["vintage"].shape[1]
        zero = torch.zeros((1, d), dtype=u_vintage.dtype, device=DEVICE)
        for corpus in ("bridge", "wikitext_foil", "mix_a", "mix_b"):
            x = normalized[corpus]["vintage"]
            y = normalized[corpus]["web"]
            rotation, _, _ = fit_rotation(x, y, fit_idx, affine=False)
            rotations[corpus] = rotation
            own_map[corpus] = evaluate_map(
                x, y, test_idx, rotation, zero, zero, retrieval=False
            )

        probes = {
            corpus: normalized[corpus]["vintage"][probe_idx]
            for corpus in ("bridge", "wikitext_foil", "mix_a", "mix_b")
        }
        center_rotation = (rotations["mix_a"] + rotations["mix_b"]) * 0.5
        action_paths = {
            mixture: action_path_stats(
                rotations["bridge"],
                rotations[mixture],
                rotations["wikitext_foil"],
                probes,
            )
            for mixture in ("mix_a", "mix_b")
        }
        action_paths["sampling_center"] = action_path_stats(
            rotations["bridge"],
            center_rotation,
            rotations["wikitext_foil"],
            probes,
        )
        span = sampling_span(
            rotations["bridge"],
            rotations["mix_a"],
            rotations["mix_b"],
            rotations["wikitext_foil"],
            probes,
        )

        result["layers"][str(layer)] = {
            "lens_sampling_center_vs_endpoint_midpoint": lens_center,
            "normalized_dictionary_paths": dictionary_paths,
            "own_map": own_map,
            "rotation_action_paths": action_paths,
            "rotation_sampling_span": span,
            "exact_midpoint_action_reference": exact_reference["layers"][
                str(layer)
            ]["rotation_action_path"]["pooled"],
        }
        pooled_a = action_paths["mix_a"]["pooled"]
        pooled_b = action_paths["mix_b"]["pooled"]
        pooled_center = action_paths["sampling_center"]["pooled"]
        pooled_span = span["pooled"]["sampling_half_span_over_endpoint"]
        print(
            f"L{layer}: t_a={pooled_a['coordinate_t']:.4f} "
            f"t_b={pooled_b['coordinate_t']:.4f} "
            f"center={pooled_center['coordinate_t']:.4f} "
            f"center_off={pooled_center['off_path_over_endpoint']:.4f} "
            f"half_span={pooled_span:.4f}",
            flush=True,
        )

        del raw, normalized, rotations, center_rotation
        torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.time() - started
    out_path = OUT_DIR / "mixture_sampling.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"elapsed {result['elapsed_seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    run()
