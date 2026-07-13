"""Provenance manifest for the diachrony experiments (Codex review P2).

Records everything needed to audit "corpus era is the only intervention":
model repos + HF snapshot hashes, checkpoint file identities, lens artifact
sha256s + fit metadata, bridge-corpus hash + dataset revisions, environment
versions, and the git commit. Writes manifest.json (tracked).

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


def main() -> None:
    bridge_meta = json.loads((LENS_DIR / "prompts.json").read_text())
    git = subprocess.run(
        ["git", "-C", str(BASE / "diachrony"), "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()
    manifest = {
        "purpose": "audit trail for the diachrony (E-A..E-L) experiments",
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
        "git_commit": git,
    }
    OUT.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
