"""E-N amended confirmatory analysis (prereg Amendment 1).

Supersedes en_panel.py analyze() BEFORE its first execution, per
PRE_ANALYSIS_CHECKLIST item 5. en_panel.py itself stays byte-frozen
(sha 70b551ac...); collection provenance is untouched. Changes relative
to the frozen analyze(), none of which alter collected data, targets,
reference draws, conditions, or primary endpoints:

  1. Conventional median for H2 (even n: mean of the two middle values),
     used identically for the observed statistic and every bootstrap
     resample. The frozen code took the upper-middle value.
  2. tol_miss control cells are excluded from matched-dose margins
     (alongside saturated), counted, and flagged at word level by the
     same >2-frames-per-family rule as saturation. The frozen code would
     have silently included tol_miss as matched.
  3. Hard completeness guard: refuses to run unless en_validate passes
     complete (all 18 frozen words, all frames/conditions, provenance).
  4. Full multi-seed secondary battery for LOO@0.15 and every control:
     token distinct-1/2/3, repetition rate, max run, generated length,
     EOS rate, and fraction of samples containing a derived sense word.

Endpoints, hypotheses, alpha, margin definition, minimum-panel rule:
unchanged from the frozen prereg.
"""

import json
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "diachrony"))

from en_validate import OUT_DIR, RES_DIR, _git_state as _validator_git  # noqa: E402

BOOT_SEED = 99
BOOT_N = 10_000
EXCLUDED_STATUSES = ("saturated", "tol_miss")


def median(xs):
    """Conventional median: even n averages the two middle values."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of empty sequence")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def fisher_one_sided(pass_hi, n_hi, pass_lo, n_lo):
    """P(X >= pass_hi), hypergeometric with n_hi+n_lo words and
    pass_hi+pass_lo total passes drawn into an arm of size n_hi."""
    from math import comb

    N, K = n_hi + n_lo, pass_hi + pass_lo
    return sum(comb(K, x) * comb(N - K, n_hi - x)
               for x in range(pass_hi, min(n_hi, K) + 1)) / comb(N, n_hi)


def quantiles(xs):
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"mean": round(sum(xs) / len(xs), 3),
            "draw_lo95": round(q(0.025), 3),
            "draw_hi95": round(q(0.975), 3)}


def sample_battery(rec, sense_words, fluency):
    """Multi-seed secondary metrics for one condition's samples."""
    import re

    outs = []
    for s in rec.get("samples", []):
        f = fluency(s)
        # word-regex extraction: 'molecule,' must match sense word
        # 'molecule' (Amendment 2 — whitespace split missed punctuation)
        text_words = set(re.findall(r"[a-z]+", s["text"].lower()))
        f["sense_hit"] = bool(text_words & set(sense_words))
        outs.append(f)
    if not outs:
        return None
    agg = {}
    for k in ("tok_distinct1", "tok_distinct2", "tok_distinct3",
              "tok_rep_rate", "tok_max_run", "gen_tokens"):
        vals = [o[k] for o in outs if o[k] is not None]
        agg[k] = round(sum(vals) / len(vals), 3) if vals else None
    agg["eos_rate"] = round(sum(o["hit_eos"] for o in outs) / len(outs), 3)
    agg["sense_hit_frac"] = round(
        sum(o["sense_hit"] for o in outs) / len(outs), 3)
    return agg


def word_report(wr, sense_rec, fluency):
    """Margins, flags, and secondary metrics for one word. Pure given the
    stored records — unit-testable."""
    margins, dnext_margins, excluded_frames = [], [], []
    excl_by_family = {}
    rows = []
    sense_words = sense_rec["sense_words"]
    for fi, fb in sorted(wr["frames"].items(), key=lambda x: int(x[0])):
        base = fb["none"]

        def dspec(rec):
            dm = rec["target_mass"] - base["target_mass"]
            return [dm - (r - b) for r, b in
                    zip(rec["ref_mass"], base["ref_mass"])]

        def dnext(rec):
            dt = rec["next_target"] - base["next_target"]
            return [dt - (r - b) for r, b in
                    zip(rec["next_ref"], base["next_ref"])]

        ok_ctrls = {c: rec for c, rec in fb["controls"].items()
                    if rec["match_status"] not in EXCLUDED_STATUSES}
        for c, rec in fb["controls"].items():
            if rec["match_status"] in EXCLUDED_STATUSES:
                excl_by_family.setdefault(c, []).append(
                    (int(fi), rec["match_status"]))
        if not ok_ctrls:
            excluded_frames.append(int(fi))
            continue
        loo = fb["loo"]["0.15"]
        ctrl_specs = [dspec(rec) for rec in ok_ctrls.values()]
        margins.append(
            [l - max(cs) for l, *cs in zip(dspec(loo), *ctrl_specs)])
        ctrl_next = [dnext(rec) for rec in ok_ctrls.values()]
        dnext_margins.append(
            [l - max(cs) for l, *cs in zip(dnext(loo), *ctrl_next)])
        base_set = set(base["readout"])
        rows.append({
            "frame": int(fi), "target_kl": fb["target_kl"],
            "loo_hits": len((set(loo["readout"]) - base_set)
                            & set(sense_words)),
            "best_ctrl_hits": max(
                len((set(r["readout"]) - base_set) & set(sense_words))
                for r in ok_ctrls.values()),
            "ctrl_ratios": {c: round(r["ratio"], 3)
                            for c, r in ok_ctrls.items()},
            "fluency_loo": fluency(loo),
            "samples_loo": sample_battery(loo, sense_words, fluency),
            "samples_ctrl": {c: sample_battery(r, sense_words, fluency)
                             for c, r in ok_ctrls.items()},
        })
    k = len(margins[0]) if margins else 0
    nf = len(margins)
    word_margin = [sum(m[j] for m in margins) / nf
                   for j in range(k)] if nf else []
    wq = quantiles(word_margin) if word_margin else None
    flagged = any(len(v) > 2 for v in excl_by_family.values())
    return {
        "arm": wr["arm"],
        "margin": wq,
        "pass": bool(wq and wq["draw_lo95"] > 0),
        "dnext_margin": quantiles(
            [sum(m[j] for m in dnext_margins) / nf for j in range(k)])
        if nf else None,
        "excluded_frames": excluded_frames,
        "excluded_cells_by_family": {
            c: v for c, v in sorted(excl_by_family.items())},
        "flagged_dose_exclusions": flagged,
        "frames": rows,
    }


def main(force_validator=True):
    from el_matched_dose import _fluency

    if force_validator:
        import en_validate
        if en_validate.main(partial=False) != 0:
            raise SystemExit(
                "REFUSED: structural validator failed; see "
                "validator_report.json")

    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    arms = ss["arms"]
    panel = arms["high"] + arms["low"]
    missing = [w for w in panel
               if not (RES_DIR / f"{w}.json").exists()]
    if missing:
        raise SystemExit(f"REFUSED: missing results for {missing}")

    report = {"git": _validator_git(),
              "amendment": "en_analysis.py (Amendment 1); frozen "
                           "en_panel.py analyze() superseded before "
                           "first execution",
              "interval_note": (
                  "per-word intervals are central 95% reference-draw "
                  "sensitivity intervals; H2's bootstrap interval is a "
                  "sampling CI over words"),
              "words": {}, "flags": {}}
    for w in panel:
        wr = json.loads((RES_DIR / f"{w}.json").read_text())
        rep = word_report(wr, ss["words"][w], _fluency)
        report["words"][w] = rep
        if rep["flagged_dose_exclusions"]:
            report["flags"][w] = ("saturated/tol_miss >2 frames in a "
                                  "control family")

    usable = {a: [w for w in arms[a]
                  if not report["words"][w]["flagged_dose_exclusions"]]
              for a in ("high", "low")}
    passes = {a: sum(report["words"][w]["pass"] for w in usable[a])
              for a in ("high", "low")}
    report["arms"] = {"usable": usable, "passes": passes,
                      "attrition": ss["attrition"],
                      "low_arm_status": ss["low_arm_status"]}
    if len(usable["high"]) >= 9 and len(usable["low"]) >= 5:
        p = fisher_one_sided(passes["high"], len(usable["high"]),
                             passes["low"], len(usable["low"]))
        report["h1"] = {"fisher_p_one_sided": round(p, 5), "pass": p < 0.05}
    else:
        report["h1"] = {"status": "untestable: minimum usable panel not "
                                  "met (prereg fallback)"}
    hi_means = [report["words"][w]["margin"]["mean"] for w in usable["high"]
                if report["words"][w]["margin"]]
    if hi_means:
        gen = torch.Generator().manual_seed(BOOT_SEED)
        n = len(hi_means)
        meds = sorted(
            median([hi_means[int(i)]
                    for i in torch.randint(n, (n,), generator=gen)])
            for _ in range(BOOT_N))
        report["h2"] = {"median_margin": round(median(hi_means), 3),
                        "boot_lo95": round(meds[int(0.025 * BOOT_N)], 3),
                        "boot_hi95": round(meds[int(0.975 * BOOT_N)], 3)}
        report["h2"]["pass"] = report["h2"]["boot_lo95"] > 0
    (OUT_DIR / "panel_analysis.json").write_text(
        json.dumps(report, indent=1))
    for w in panel:
        r = report["words"][w]
        if r["margin"]:
            print(f"{w:12s} {r['arm']:4s} margin {r['margin']['mean']:+.2f} "
                  f"[{r['margin']['draw_lo95']:+.2f}, "
                  f"{r['margin']['draw_hi95']:+.2f}] pass={r['pass']}"
                  + ("  FLAGGED" if r["flagged_dose_exclusions"] else ""))
    print("passes:", passes, "| h1:", report.get("h1"),
          "| h2:", report.get("h2"))
    print(f"wrote {OUT_DIR / 'panel_analysis.json'}")


if __name__ == "__main__":
    main()
