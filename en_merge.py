"""E-N two-node result merge (PRE_ANALYSIS_CHECKLIST section 2).

Pulls node-b result files from elsie-2 with a no-clobber guarantee,
verifies transfer hashes against source hashes computed remotely, checks
the deterministic a/b split, and writes a tracked merge inventory.

Run only after BOTH run processes have exited. Aborts on any duplicate
filename, hash mismatch, split violation, or zero-byte file.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE / "diachrony"))

from en_validate import OUT_DIR, RES_DIR, _git_state  # noqa: E402

REMOTE = "192.168.100.11"
REMOTE_RES = "mechinterp-play/diachrony/artifacts/en_panel_20260713/results"
REMOTE_LOG = "mechinterp-play/diachrony/artifacts/en_panel_20260713/run_b.log"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    panel = ss["arms"]["high"] + ss["arms"]["low"]
    split = {"a": panel[0::2], "b": panel[1::2]}

    remote = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", REMOTE,
         f"cd {REMOTE_RES} && for f in *.json; do "
         f"printf '%s %s %s\\n' \"$f\" $(stat -c%s \"$f\") "
         f"$(sha256sum \"$f\" | cut -d' ' -f1); done"],
        capture_output=True, text=True, check=True).stdout.strip()
    inventory = {"git": _git_state(), "node_b_source": REMOTE,
                 "files": []}
    remote_files = {}
    for line in remote.splitlines():
        name, size, digest = line.split()
        remote_files[name] = {"bytes": int(size), "sha256": digest}

    errors = []
    if sorted(remote_files) != sorted(f"{w}.json" for w in split["b"]):
        errors.append(f"node-b files {sorted(remote_files)} != split b "
                      f"{sorted(w + '.json' for w in split['b'])}")
    local_before = {f.name for f in RES_DIR.glob("*.json")}
    if sorted(local_before) != sorted(f"{w}.json" for w in split["a"]):
        errors.append(f"node-a files {sorted(local_before)} != split a")
    clobber = local_before & set(remote_files)
    if clobber:
        errors.append(f"duplicate filenames, refusing to merge: {clobber}")
    for name, meta in remote_files.items():
        if meta["bytes"] == 0:
            errors.append(f"zero-byte remote file {name}")
    if errors:
        for e in errors:
            print("ABORT:", e)
        return 1

    subprocess.run(
        ["rsync", "-a", "--ignore-existing",
         *(f"{REMOTE}:{REMOTE_RES}/{n}" for n in sorted(remote_files)),
         str(RES_DIR) + "/"], check=True)
    subprocess.run(
        ["rsync", "-a", f"{REMOTE}:{REMOTE_LOG}",
         str(OUT_DIR / "run_b.log")], check=True)

    for name, meta in sorted(remote_files.items()):
        local = RES_DIR / name
        digest = sha256(local)
        ok = digest == meta["sha256"] and local.stat().st_size == meta["bytes"]
        inventory["files"].append(
            {"file": name, "source": "elsie-2", **meta,
             "post_transfer_sha256": digest, "verified": ok})
        if not ok:
            errors.append(f"hash mismatch after transfer: {name}")
    for w in split["a"]:
        local = RES_DIR / f"{w}.json"
        inventory["files"].append(
            {"file": local.name, "source": "elsie-1",
             "bytes": local.stat().st_size, "sha256": sha256(local),
             "post_transfer_sha256": None, "verified": True})

    final = sorted(f.stem for f in RES_DIR.glob("*.json"))
    if final != sorted(panel):
        errors.append(f"final set {final} != frozen panel")
    inventory["complete"] = not errors
    (OUT_DIR / "merge_inventory.json").write_text(
        json.dumps(inventory, indent=1))
    for e in errors:
        print("ERROR:", e)
    print(f"{len(inventory['files'])} files inventoried; "
          f"complete={inventory['complete']}")
    print(f"wrote {OUT_DIR / 'merge_inventory.json'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
