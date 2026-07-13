"""Tests for the E-N amended analysis + validator (checklist item 5).

Run: .venv/bin/python en_stats_tests.py   (plain asserts, no pytest)
Covers: even/odd median, bootstrap-uses-same-median, Fisher tail values,
incomplete-result refusal, malformed provenance/structure detection, KL
tolerance, tol_miss and saturation exclusion + flagging.
"""

import json
import sys
import tempfile
from pathlib import Path

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "diachrony"))

import en_analysis  # noqa: E402
import en_validate  # noqa: E402
from en_analysis import fisher_one_sided, median, word_report  # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"ok: {name}")


# ---- median ----------------------------------------------------------
check("median odd", median([3, 1, 2]) == 2)
check("median even averages middles", median([1, 2, 3, 10]) == 2.5)
check("median even n=2", median([4, 8]) == 6.0)
try:
    median([])
    check("median empty raises", False)
except ValueError:
    check("median empty raises", True)

# bootstrap statistic and resample statistic are literally the same
# function: verify by symbol identity in en_analysis.main's closure —
# main() calls median() for both. Guard against regression by ensuring
# no other median-like helper exists in the module.
check("single median implementation",
      not [n for n in dir(en_analysis)
           if "median" in n.lower() and n != "median"])

# ---- fisher ----------------------------------------------------------
check("fisher 3/3 vs 0/3 = 0.05", abs(fisher_one_sided(3, 3, 0, 3) - 0.05) < 1e-12)
check("fisher 2/3 vs 1/3 = 0.5", abs(fisher_one_sided(2, 3, 1, 3) - 0.5) < 1e-12)
check("fisher 0 passes = 1.0", fisher_one_sided(0, 3, 0, 3) == 1.0)
check("fisher monotone", fisher_one_sided(6, 6, 0, 6)
      < fisher_one_sided(5, 6, 1, 6))

# ---- synthetic word records ------------------------------------------


def frame(ctrl_status=("matched",) * 4, loo_dspec=2.0, ctrl_dspec=0.5,
          tol_ctrl_dspec=50.0):
    """One synthetic frame, 2 draws. Non-matched controls get a HUGE
    dspec so silent inclusion would flip the margin sign."""
    k = 2

    def rec(dm, status=None):
        r = {"target_mass": dm, "next_target": dm,
             "ref_mass": [0.0] * k, "next_ref": [0.0] * k,
             "readout": [], "ratio": 0.1,
             "gen_ids": [1, 2, 3], "text": "a b c",
             "samples": [{"seed": s, "gen_ids": [1], "text": "x"}
                         for s in (101, 102, 103)]}
        if status:
            r["match_status"] = status
        return r

    ctrls = {}
    for name, st in zip(("sham_residual", "raw_residual", "randA", "randB"),
                        ctrl_status):
        ctrls[name] = rec(
            ctrl_dspec if st == "matched" else tol_ctrl_dspec, st)
    return {"target_kl": 1.0, "none": rec(0.0),
            "ref_sets": [[9], [9]], "ref_sets_wide": [[9], [9]],
            "match_audit": [],
            "loo": {d: rec(loo_dspec) for d in ("0.05", "0.08", "0.15", "0.3")},
            "controls": ctrls}


def fluency_stub(rec):
    return {"tok_distinct1": 1.0, "tok_distinct2": 1.0, "tok_distinct3": 1.0,
            "tok_rep_rate": 0.0, "tok_max_run": 1, "gen_tokens": 3,
            "hit_eos": False}


SENSE = {"sense_words": ["zzz"], "target_ids": {"7": "space_lower"}}

# tol_miss exclusion: the tol_miss control has dspec 50; if included the
# margin would be 2-50 = -48. Excluded -> margin 2-0.5 = +1.5.
wr = {"arm": "high", "frames": {"0": frame(
    ("matched", "tol_miss", "matched", "matched"))}}
rep = word_report(wr, SENSE, fluency_stub)
check("tol_miss cell excluded from margin",
      abs(rep["margin"]["mean"] - 1.5) < 1e-9)
check("tol_miss recorded",
      rep["excluded_cells_by_family"]["raw_residual"][0][1] == "tol_miss")

# saturated exclusion, same mechanism
wr = {"arm": "high", "frames": {"0": frame(
    ("saturated", "matched", "matched", "matched"))}}
rep = word_report(wr, SENSE, fluency_stub)
check("saturated cell excluded", abs(rep["margin"]["mean"] - 1.5) < 1e-9)

# flag rule: >2 frames excluded in one family
wr = {"arm": "high", "frames": {
    str(i): frame(("tol_miss", "matched", "matched", "matched"))
    for i in range(3)}}
rep = word_report(wr, SENSE, fluency_stub)
check("word flagged at 3 excluded frames in a family",
      rep["flagged_dose_exclusions"])
wr = {"arm": "high", "frames": {
    str(i): frame(("tol_miss", "matched", "matched", "matched"))
    for i in range(2)}}
check("not flagged at 2 frames",
      not word_report(wr, SENSE, fluency_stub)["flagged_dose_exclusions"])

# all controls excluded -> frame dropped entirely
wr = {"arm": "high", "frames": {"0": frame(("saturated",) * 4),
                                "1": frame()}}
rep = word_report(wr, SENSE, fluency_stub)
check("fully-excluded frame dropped", rep["excluded_frames"] == [0])
check("margin from remaining frame", abs(rep["margin"]["mean"] - 1.5) < 1e-9)

# multi-seed battery present for loo and every ok control
rep = word_report({"arm": "high", "frames": {"0": frame()}},
                  SENSE, fluency_stub)
row = rep["frames"][0]
check("sample battery for loo", row["samples_loo"]["sense_hit_frac"] == 0.0)

# Amendment 2: punctuation must not defeat sense-hit detection
from en_analysis import sample_battery  # noqa: E402
hit_rec = {"samples": [{"seed": 101, "gen_ids": [1],
                        "text": "He saw the Molecule, then left."}]}
check("sense hit through punctuation/case",
      sample_battery(hit_rec, ["molecule"], fluency_stub)
      ["sense_hit_frac"] == 1.0)
miss_rec = {"samples": [{"seed": 101, "gen_ids": [1],
                         "text": "molecular biology"}]}
check("no false hit on substring",
      sample_battery(miss_rec, ["molecule"], fluency_stub)
      ["sense_hit_frac"] == 0.0)
check("sample battery for all controls",
      sorted(row["samples_ctrl"]) == ["randA", "randB", "raw_residual",
                                      "sham_residual"])

# ---- validator: provenance + structure + KL ---------------------------
errors, notes = [], []


def fake_decode(i):
    return f"tok{i}"


def no_family(a, b):
    return False


def good_file():
    frames = {}
    for fi in range(8):
        f = frame()
        f["ref_sets"] = [[9]] * en_validate.K_DRAWS
        f["ref_sets_wide"] = [[9, 10, 11, 12]] * en_validate.K_DRAWS
        f["match_audit"] = [{"target_id": 7, "form": "space_lower",
                             "n_cands": 25, "lp_band": 0.75,
                             "rank_win": 8192}]
        for c in f["controls"].values():
            c["probe_kl"] = 1.0
            c["kl_vs_base"] = 1.0
        for d in f["loo"].values():
            d["kl_vs_base"] = 1.0
        frames[str(fi)] = f
    return {"word": "w", "arm": "high", "target_ids": [7],
            "git": {"commit": en_validate.FREEZE_COMMIT,
                    "script_sha256": en_validate.FROZEN_SCRIPT_SHA},
            "frames": frames}


ok = en_validate.validate_file("w", good_file(), SENSE, "high",
                               no_family, fake_decode, errors, notes)
check("well-formed file validates", ok and not errors)

bad = good_file()
bad["git"]["script_sha256"] = "deadbeef"
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("script hash mismatch detected", any("script sha" in e for e in errors))

bad = good_file()
bad["git"]["commit"] = "0" * 40
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("unknown commit detected", any("commit" in e for e in errors))

bad = good_file()
del bad["frames"]["7"]
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("missing frame detected", any("frames" in e for e in errors))

bad = good_file()
bad["frames"]["0"]["controls"]["randA"]["probe_kl"] = 1.2  # 20% off
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("KL tolerance violation detected",
      any("rel KL err" in e for e in errors))

bad = good_file()
bad["frames"]["0"]["none"]["target_mass"] = float("nan")
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("NaN detected", any("non-finite" in e for e in errors))

bad = good_file()
bad["frames"]["0"]["match_audit"][0]["n_cands"] = 5
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("matching floor violation detected",
      any("n_cands" in e for e in errors))

bad = good_file()
bad["frames"]["0"]["ref_sets_wide"] = bad["frames"]["0"]["ref_sets_wide"][:150]
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("wide draw count enforced", any("wide draws" in e for e in errors))

bad = good_file()
bad["frames"]["0"]["controls"]["randA"]["samples"] = []
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("missing samples detected", any("sample seeds" in e for e in errors))

bad = good_file()
bad["target_ids"] = [8]
errors = []
en_validate.validate_file("w", bad, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("target id drift detected", any("target_ids" in e for e in errors))

# tol_miss is a note, not silently ignored
good = good_file()
good["frames"]["0"]["controls"]["randA"]["match_status"] = "tol_miss"
errors, notes = [], []
en_validate.validate_file("w", good, SENSE, "high", no_family,
                          fake_decode, errors, notes)
check("tol_miss surfaced as note",
      any("tol_miss" in n for n in notes) and not errors)

# ---- refusal on incomplete results ------------------------------------
with tempfile.TemporaryDirectory() as td:
    old = en_analysis.RES_DIR, en_analysis.OUT_DIR
    try:
        en_analysis.OUT_DIR = Path(td)
        en_analysis.RES_DIR = Path(td) / "results"
        en_analysis.RES_DIR.mkdir()
        (Path(td) / "sense_sets.json").write_text(json.dumps(
            {"arms": {"high": ["w1"], "low": []}, "attrition": {},
             "low_arm_status": "ok", "words": {"w1": SENSE}}))
        try:
            en_analysis.main(force_validator=False)
            check("refuses incomplete results", False)
        except SystemExit as e:
            check("refuses incomplete results", "missing" in str(e))
    finally:
        en_analysis.RES_DIR, en_analysis.OUT_DIR = old

print(f"\nall {PASS} checks passed")
