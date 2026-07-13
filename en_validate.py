"""E-N outcome-blind structural validator (PRE_ANALYSIS_CHECKLIST 3+4).

Refuses analysis unless every check passes. Computes NO semantic margins,
word passes, or endpoint statistics — only structure, provenance, matching
audits, and KL dose bookkeeping, all permitted before unblinding.

Modes:
  python en_validate.py            # full: requires all 18 words complete
  python en_validate.py --partial  # machinery smoke on whatever exists
                                   # (skips completeness; still no outcomes)

Writes validator_report.json (git-stamped) and exits nonzero on failure.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "diachrony"))

OUT_DIR = BASE / "diachrony/artifacts/en_panel_20260713"
RES_DIR = OUT_DIR / "results"

FREEZE_COMMIT = "b43a3cae253df862dd9d460de1b2006870cef31c"
FROZEN_SCRIPT_SHA = (
    "70b551ac2edfc02c6f62c4cfeb24e31150c8efe12e9fc759dba230740a063a6a")
K_DRAWS = 200
N_FRAMES = 8
LOO_DOSES = ("0.05", "0.08", "0.15", "0.3")
CONTROLS = ("sham_residual", "raw_residual", "randA", "randB")
SAMPLE_SEEDS = [101, 102, 103]
MIN_CANDS = 20
MAX_BAND = 0.75 * 1.5 ** 3 + 1e-9
MAX_WIN = 8192 * 2 ** 3
KL_TOL = 0.10


def _git(*a):
    return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                          capture_output=True, text=True).stdout.strip()


def _walk_finite(obj, path, errors):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            errors.append(f"non-finite value at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_finite(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_finite(v, f"{path}[{i}]", errors)


def _rc(*a) -> int:
    return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                          capture_output=True).returncode


def _commit_ok(commit, cache={}):
    """Freeze commit or a descendant whose en_panel.py diff is empty."""
    if commit in cache:
        return cache[commit]
    ok = bool(commit) and (
        commit == FREEZE_COMMIT
        or (_rc("cat-file", "-e", commit) == 0
            and _rc("merge-base", "--is-ancestor", FREEZE_COMMIT,
                    commit) == 0
            and _git("diff", FREEZE_COMMIT, commit, "--",
                     "en_panel.py") == ""))
    cache[commit] = ok
    return ok


def _git_state() -> dict:
    import hashlib
    return {"commit": _git("rev-parse", "HEAD"),
            "worktree_dirty": bool(_git("status", "--porcelain")),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}


def validate_file(word, data, sense_rec, arm, same_family, tok_decode,
                  errors, notes):
    e0 = len(errors)
    if data.get("word") != word:
        errors.append(f"{word}: word field mismatch")
    if data.get("arm") != arm:
        errors.append(f"{word}: arm {data.get('arm')} != frozen {arm}")
    frozen_ids = sorted(int(t) for t in sense_rec["target_ids"])
    if data.get("target_ids") != frozen_ids:
        errors.append(f"{word}: target_ids differ from frozen sense_sets")
    git = data.get("git", {})
    if git.get("script_sha256") != FROZEN_SCRIPT_SHA:
        errors.append(f"{word}: script sha {git.get('script_sha256')!r} "
                      f"!= frozen")
    if not _commit_ok(git.get("commit", "")):
        errors.append(f"{word}: commit {git.get('commit')} not freeze or "
                      f"clean descendant")
    frames = data.get("frames", {})
    if sorted(map(int, frames)) != list(range(N_FRAMES)):
        errors.append(f"{word}: frames {sorted(frames)} != 0..7")
    sense_words = sense_rec["sense_words"]
    for fi, fb in frames.items():
        p = f"{word}/f{fi}"
        if "none" not in fb:
            errors.append(f"{p}: missing base episode")
        if sorted(fb.get("loo", {})) != sorted(LOO_DOSES):
            errors.append(f"{p}: LOO doses {sorted(fb.get('loo', {}))}")
        if sorted(fb.get("controls", {})) != sorted(CONTROLS):
            errors.append(f"{p}: controls {sorted(fb.get('controls', {}))}")
        sets = fb.get("ref_sets", [])
        if len(sets) != K_DRAWS:
            errors.append(f"{p}: {len(sets)} narrow draws != {K_DRAWS}")
        n_t = len(frozen_ids)
        tset = set(frozen_ids)
        bad_size = sum(len(s) != n_t for s in sets)
        if bad_size:
            errors.append(f"{p}: {bad_size} narrow sets != one partner "
                          f"per target id ({n_t})")
        if any(tset & set(s) for s in sets):
            errors.append(f"{p}: reference draw contains a target id")
        ref_ids = {i for s in sets for i in s}
        fam_bad = [i for i in ref_ids
                   if same_family(tok_decode(i), word)
                   or any(same_family(tok_decode(i), sw)
                          for sw in sense_words)]
        if fam_bad:
            errors.append(f"{p}: {len(fam_bad)} reference ids inside "
                          f"excluded families, e.g. "
                          f"{[tok_decode(i) for i in fam_bad[:3]]}")
        wide = fb.get("ref_sets_wide", [])
        if len(wide) != K_DRAWS:
            errors.append(f"{p}: {len(wide)} wide draws != {K_DRAWS}")
        under = [len(s) for s in wide if len(s) < 4 * n_t]
        if under:
            notes.append(f"{p}: wide sets under intended {4 * n_t}: "
                         f"min {min(under)} (recorded, not a failure)")
        for a in fb.get("match_audit", []):
            if a["n_cands"] < MIN_CANDS:
                errors.append(f"{p}: audit id {a['target_id']} n_cands "
                              f"{a['n_cands']} < {MIN_CANDS}")
            if a["lp_band"] > MAX_BAND or a["rank_win"] > MAX_WIN:
                errors.append(f"{p}: audit id {a['target_id']} outside "
                              f"widening cap")
        # generations
        for cond, rec in ([("none", fb.get("none", {}))]
                          + [(f"loo@{d}", fb["loo"][d]) for d in LOO_DOSES
                             if d in fb.get("loo", {})]
                          + list(fb.get("controls", {}).items())):
            if not isinstance(rec.get("gen_ids"), list):
                errors.append(f"{p}/{cond}: missing greedy gen_ids")
        for cond, rec in ([("loo@0.15", fb.get("loo", {}).get("0.15", {}))]
                          + list(fb.get("controls", {}).items())):
            seeds = [s.get("seed") for s in rec.get("samples", [])]
            if seeds != SAMPLE_SEEDS:
                errors.append(f"{p}/{cond}: sample seeds {seeds} != "
                              f"{SAMPLE_SEEDS}")
        # dose bookkeeping (no outcomes)
        tkl = fb.get("target_kl")
        for cname, rec in fb.get("controls", {}).items():
            st = rec.get("match_status")
            if st == "matched":
                rel = abs(rec["probe_kl"] - tkl) / tkl
                if rel > KL_TOL + 1e-6:
                    errors.append(f"{p}/{cname}: matched but rel KL err "
                                  f"{rel:.3f} > {KL_TOL}")
            else:
                notes.append(f"{p}/{cname}: match_status={st} "
                             f"ratio={rec.get('ratio')}")
            if "kl_vs_base" in rec and rec.get("probe_kl") is not None:
                d = abs(rec["kl_vs_base"] - rec["probe_kl"]) / max(
                    1e-9, rec["probe_kl"])
                if d > 1e-3:
                    errors.append(f"{p}/{cname}: probe KL "
                                  f"{rec['probe_kl']:.4f} != episode KL "
                                  f"{rec['kl_vs_base']:.4f}")
    _walk_finite(data, word, errors)
    return len(errors) == e0


def main(partial=False):
    from ea_dictionary_geometry import WEB_SNAP
    from em_ref_robustness import same_family
    from talkie.tokenizer import build_tokenizer
    from talkie_lens_ui.runtime import TalkieTokenizerAdapter

    tok = TalkieTokenizerAdapter(
        build_tokenizer(WEB_SNAP / "vocab.txt", style="base"))

    def tok_decode(i, cache={}):
        if i not in cache:
            cache[i] = tok.decode([i]).strip().lower()
        return cache[i]

    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    panel = ss["arms"]["high"] + ss["arms"]["low"]
    errors, notes, checked = [], [], []
    for w in panel:
        p = RES_DIR / f"{w}.json"
        if not p.exists():
            if not partial:
                errors.append(f"{w}: result file missing")
            continue
        try:
            data = json.loads(p.read_text())
        except Exception as ex:
            errors.append(f"{w}: json parse failure: {ex}")
            continue
        arm = "high" if w in ss["arms"]["high"] else "low"
        validate_file(w, data, ss["words"][w], arm, same_family,
                      tok_decode, errors, notes)
        checked.append(w)
    extra = sorted(f.stem for f in RES_DIR.glob("*.json")
                   if f.stem not in panel)
    if extra:
        errors.append(f"extra result files not in frozen panel: {extra}")
    zero = [f.name for f in RES_DIR.glob("*.json") if f.stat().st_size == 0]
    if zero:
        errors.append(f"zero-byte files: {zero}")

    report = {"git": _git_state(), "partial": partial,
              "checked": checked, "n_errors": len(errors),
              "errors": errors, "notes": notes,
              "pass": not errors and (partial or len(checked) == len(panel))}
    (OUT_DIR / "validator_report.json").write_text(
        json.dumps(report, indent=1))
    for e in errors:
        print("ERROR:", e)
    for n in notes[:20]:
        print("note:", n)
    print(f"checked {len(checked)}/{len(panel)} words; "
          f"{len(errors)} errors, {len(notes)} notes; "
          f"pass={report['pass']}")
    print(f"wrote {OUT_DIR / 'validator_report.json'}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(partial="--partial" in sys.argv))
