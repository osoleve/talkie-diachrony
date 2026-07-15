"""Provenance manifest for the diachrony experiments (Codex review P2).

Records everything needed to audit "corpus era is the only intervention":
model repos + HF snapshot hashes, checkpoint file identities, lens artifact
sha256s + fit metadata, bridge-corpus hash + dataset revisions, environment
versions, per-experiment code commits + artifact sha256s (re-review P2), and
the manifest-generation commit. Writes manifest.json (tracked).

Model checkpoints (26 GB) are identified by HF snapshot hash + file size
rather than re-hashed; lens .pt files (400 MB) get full sha256.
"""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ea_dictionary_geometry import LENS_DIR, VINTAGE_SNAP, WEB_SNAP  # noqa: E402

OUT = BASE / "diachrony/manifest.json"

# Experiment run provenance (re-review P2). code_commit is the commit whose
# code produced the artifact — established from git history (code files
# unchanged between commit and run) — NOT the commit containing the artifact.
# Dirty-worktree state was not recorded at the original E-L run; runs from
# em_ref_robustness.py onward stamp git state into their own artifacts.
EL_DIR = BASE / "diachrony/artifacts/el_matched_20260713"
EL_RUNS = {
    "matched_results.json": "adb544f",
    "invert_controls_fill.json": "adb544f",
    "invert_controls_analysis.json": "adb544f",
    # regenerated post-review by analyze() with token-level fluency metrics
    "matched_analysis.json": "post-adb544f (fluency-upgrade commit)",
}
EM_DIR = BASE / "diachrony/artifacts/em_ref_robustness_20260713"
EM_ARTIFACTS = ("ref_robustness.json", "ref_robustness_analysis.json",
                "match_audit_enriched.json")
EO_DIR = BASE / "diachrony/artifacts/eo_register_strip_20260713"
EO_WORDS = ("fart", "plug", "trick", "cheek", "sake", "clock", "cups",
            "corporate", "segment", "such", "remote", "background",
            "opposing", "rose", "reaches", "answered", "entrance",
            "promise")
EO_ARTIFACTS = ("fillers.json", "eo_senses_vintage.json",
                "eo_senses_web.json", "partition.json",
                "eo_analysis.json", "penumbra_pilot.json",
                *(f"results_eo/{w}.json" for w in EO_WORDS))
EQ_DIR = BASE / "diachrony/artifacts/eq_transform_foil_20260715"
EQ_ARTIFACTS = ("transform_foil.json",)
ER_MIDPOINT_DIR = BASE / "diachrony/artifacts/er_midpoint_path_20260715"
ER_MIDPOINT_ARTIFACTS = ("midpoint_path.json",)
EN_DIR = BASE / "diachrony/artifacts/en_panel_20260713"
EN_ARTIFACTS = ("candidates.json", "fragcheck_vintage.json",
                "fragcheck_web.json", "panel.json", "senses_vintage.json",
                "senses_web.json", "sense_sets.json",
                "merge_inventory.json", "run_timing.json",
                "validator_report.json", "validator_stdout.txt",
                "analysis_stdout.txt", "panel_analysis.json",
                "run_a.log", "run_b.log",
                *(f"results/{w}.json" for w in (
                    "fart", "plug", "trick", "cheek", "sake", "clock",
                    "cups", "corporate", "segment", "such", "remote",
                    "background", "opposing", "rose", "reaches",
                    "answered", "entrance", "promise")))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def file_id(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size}


def model_entry(repo: str, snap: Path, ckpt_name: str) -> dict:
    ckpt = snap / ckpt_name
    return {
        "hf_repo": repo,
        "snapshot": snap.name,          # HF content-addressed snapshot hash
        "checkpoint": file_id(ckpt),
        "vocab": {**file_id(snap / "vocab.txt"),
                  "sha256": sha256(snap / "vocab.txt")},
        "note": "checkpoint identified by HF snapshot hash + size; "
                "not re-hashed (26 GB)",
    }


def lens_entry(name: str) -> dict:
    d = LENS_DIR / name
    return {
        "file": {**file_id(d / "jacobian_lens.pt"),
                 "sha256": sha256(d / "jacobian_lens.pt")},
        "fit_metadata": json.loads((d / "metadata.json").read_text()),
    }


def git_out(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(BASE / "diachrony"), *args],
        capture_output=True, text=True).stdout.strip()


def main() -> None:
    bridge_meta = json.loads((LENS_DIR / "prompts.json").read_text())
    manifest = {
        "purpose": "audit trail for the diachrony (E-A..E-R) experiments",
        "models": {
            "vintage": model_entry("talkie-lm/talkie-1930-13b-base",
                                   VINTAGE_SNAP, "final.ckpt"),
            "web": model_entry("talkie-lm/talkie-web-13b-base",
                               WEB_SNAP, "base.ckpt"),
        },
        "corpus_era_caveat": (
            "Upstream talkie-lm model cards describe the two models as "
            "same-architecture 13B runs differing in training corpus era; "
            "training configs and exact dataset manifests are not published "
            "with the checkpoints, so 'corpus era is the only intervention' "
            "is inherited from upstream documentation, not independently "
            "verified here."),
        "lenses": {
            "dir": str(LENS_DIR),
            "bridge_corpus": {
                "sha256": bridge_meta["sha256"],
                "count": bridge_meta["count"],
                "seed": bridge_meta["seed"],
                "year_range": bridge_meta["year_range"],
                "dataset_revisions": bridge_meta["dataset_revisions"],
            },
            "vintage": lens_entry("talkie-1930-13b-base"),
            "web": lens_entry("talkie-web-13b-base"),
            "published": [
                "osoleve/talkie-1930-13b-base-jlens-pre1931-bridge",
                "osoleve/talkie-web-13b-base-jlens-pre1931-bridge",
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "NVIDIA DGX Spark (GB10, 128 GB unified)",
            "venv": "diachrony/.venv via setup_venv.sh",
        },
        "experiments": {
            "el_matched_dose": {
                "experiment_code_commit": git_out(
                    "rev-parse", "adb544f"),
                "code_commit_basis": (
                    "el_matched_dose.py and el_invert_controls.py were "
                    "introduced in adb544f and unchanged through the results "
                    "commit 36453b5 (empty diff), so the run used "
                    "adb544f-identical code"),
                "worktree_dirty_at_run": (
                    "not recorded at run time; unrecoverable. Runs from "
                    "em_ref_robustness.py onward stamp git state into their "
                    "artifacts."),
                "artifacts": {
                    name: {**file_id(EL_DIR / name),
                           "sha256": sha256(EL_DIR / name),
                           "code_commit": commit}
                    for name, commit in EL_RUNS.items()
                },
            },
            "em_ref_robustness": {
                "experiment_code_commit": (
                    "run from a dirty worktree at bb292a5 (git state stamped "
                    "inside ref_robustness.json); the executed script is "
                    "byte-identical to em_ref_robustness.py as committed in "
                    "bcfc740. ref_robustness_analysis.json and "
                    "match_audit_enriched.json were regenerated post-review "
                    "(interval renaming, set-size audit, audit enrichment) "
                    "by the round-3 corrections commit. Runs from that "
                    "commit onward embed script_sha256 in the git stamp."),
                "artifacts": {
                    name: {**file_id(EM_DIR / name),
                           "sha256": sha256(EM_DIR / name)}
                    for name in EM_ARTIFACTS
                },
            },
            "en_panel": {
                "status": "READOUT FINAL 2026-07-13: H1 fail (p=0.294), "
                          "H2 pass, low-arm tripwire fired; transplant "
                          "claim suspended per frozen commitments. Prereg "
                          "frozen at b43a3ca, Amendments 1-2 pre-analysis; "
                          "per-word stamps verified b43a3ca-lineage by "
                          "en_validate.py",
                "note": "each json embeds its own git commit, dirty flag, "
                        "and script sha256 at generation time",
                "artifacts": {
                    name: {**file_id(EN_DIR / name),
                           "sha256": sha256(EN_DIR / name)}
                    for name in EN_ARTIFACTS
                },
            },
            "eo_register_strip": {
                "status": "EXPLORATORY diagnosis of the E-N failure: "
                          "register channel refuted (0/14 positive), "
                          "neighborhood dominates where present (6/6), "
                          "core reproduces E-N margins arm-nonspecifically",
                "note": "frozen E-N target ids relabeled, never altered; "
                        "register pool = uncapped strict difference, K>=3 "
                        "of 20 fillers (capped first pass degenerated to 8 "
                        "tokens, fixed before any model scoring); each json "
                        "embeds git commit, dirty flag, script sha256",
                "artifacts": {
                    name: {**file_id(EO_DIR / name),
                           "sha256": sha256(EO_DIR / name)}
                    for name in EO_ARTIFACTS
                },
            },
            "eq_transform_foil": {
                "status": "EXPLORATORY transform-family comparison: clean "
                          "bridge vs known-contaminated WikiText foil; "
                          "corpus-robust, approximately rotational with "
                          "replicated regularized directional correction",
                "note": "artifact embeds clean run commit, dirty flag, "
                        "script sha256, all four lens sha256s, shared split, "
                        "held-out family metrics, transfer, and stability "
                        "controls",
                "artifacts": {
                    name: {**file_id(EQ_DIR / name),
                           "sha256": sha256(EQ_DIR / name)}
                    for name in EQ_ARTIFACTS
                },
            },
            "er_midpoint_path": {
                "status": "EXPLORATORY exact 50/50 corpus midpoint: induced "
                          "rotation-action coordinate 0.506-0.515 across "
                          "L27-L34; off-path residual falls 13.8% to 7.9%",
                "note": "endpoint lens arithmetic makes raw J midpoint "
                        "exact; artifact measures nonlinear row-normalization "
                        "and Procrustes path, embeds clean run commit, lens "
                        "hashes, split, dirty flag, and script sha256; "
                        "complementary cloud-fit sampling control pending",
                "artifacts": {
                    name: {**file_id(ER_MIDPOINT_DIR / name),
                           "sha256": sha256(ER_MIDPOINT_DIR / name)}
                    for name in ER_MIDPOINT_ARTIFACTS
                },
            },
        },
        "manifest_generated_at_commit": git_out("rev-parse", "HEAD"),
        "manifest_worktree_dirty": bool(git_out("status", "--porcelain")),
        "results_commit_note": (
            "the commit containing an artifact is identifiable from git "
            "history (git log --follow on the artifact path); the manifest "
            "does not attempt to self-reference its containing commit"),
    }
    OUT.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
