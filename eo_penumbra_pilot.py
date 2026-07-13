"""E-O follow-up (EXPLORATORY pilot for a future confirmatory prereg):
can the sense_core margin be predicted from the word's vintage topical
penumbra, measured independently of both drift rank and the injections?

E-O's working diagnosis is that the LOO residual injects word-associated
era vocabulary — a penumbra that exists for drifted and undrifted words
alike. If true, penumbra properties computed at derivation time (from the
E-N senses readouts, before any injection ran) should order the E-O core
margins, and drift rank should not. This script tests that on the 18 E-N
panel words using ONLY existing artifacts (no model load). n=18 with
post-hoc predictor choice: nothing here is confirmatory; a real test
needs a fresh panel and its own prereg (post-E-N discipline).

Predictors, per word, from artifacts/en_panel_20260713/senses_*.json
(uncapped strict-difference vintage-specific vocabulary, dictionary- and
family-filtered exactly as E-O's register pool was):
  pen_n       — penumbra size (count of vintage-specific readout words)
  pen_mean_lg — mean vintage logit over those words (association strength)
  pen_top10   — mean of the top-10 logits (peak association)
  core_ids    — the word's usable core target-id count (E-O partition)
and from panel_vectors.pt (derivation-time geometry, regenerable):
  resid_norm  — mean over layers of ||LOO residual|| (era content carried;
                degenerate: vectors are stored unit-norm, kept for the record)
  loo_sham_cos— mean over layers of cos(LOO residual, sham residual)
                (high = rotation artifact, low = word-specific content)
and the mechanistic first-order predictor (web unembedding + web lens
jacobians, no model forward):
  fo_align    — mean over layers of [mean readout-direction alignment of
                the LOO residual over core target ids  −  the same over
                the word's actual E-O sense_core reference-draw ids].
                This is the linearization of the measured margin; if even
                it fails to order the margins, their provenance is
                nonlinear and a penumbra-property prereg is premature.
Outcome: E-O sense_core margin mean. Reference contrast: E-A drift rank
(the panel arms) should NOT order core margins if the diagnosis is right.

Stats: Spearman rho with exact-ish permutation p (100k shuffles, fixed
seed). -> artifacts/eo_register_strip_20260713/penumbra_pilot.json
"""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from em_ref_robustness import DICT_PATH, same_family  # noqa: E402

EN_DIR = BASE / "diachrony/artifacts/en_panel_20260713"
OUT_DIR = BASE / "diachrony/artifacts/eo_register_strip_20260713"
N_PERM = 100_000
SEED = 2026


def _git_state() -> dict:
    def g(*a):
        return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                              capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"),
            "dirty": bool(g("status", "--porcelain")),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx)
           * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def perm_p(xs: list[float], ys: list[float], rho: float,
           rng: random.Random) -> float:
    ys = list(ys)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(ys)
        if abs(spearman(xs, ys)) >= abs(rho) - 1e-12:
            hits += 1
    return (hits + 1) / (N_PERM + 1)


def _geometry() -> dict:
    import torch
    import torch.nn.functional as F
    p = torch.load(EN_DIR / "panel_vectors.pt", weights_only=False)
    out = {}
    for w, per_layer in p["vectors"].items():
        norms, coss = [], []
        for layer in p["layers"]:
            loo = per_layer[layer]["loo_residual"]
            sham = per_layer[layer]["sham_residual"]
            norms.append(float(loo.norm()))
            coss.append(float(F.cosine_similarity(loo, sham, dim=0)))
        out[w] = {"resid_norm": round(sum(norms) / len(norms), 3),
                  "loo_sham_cos": round(sum(coss) / len(coss), 4)}
    return out


def _fo_align() -> dict:
    import torch
    from ea_dictionary_geometry import (WEB_SNAP, load_jacobians,
                                        load_unembedding)
    from en_panel import LENS_DIR
    p = torch.load(EN_DIR / "panel_vectors.pt", weights_only=False)
    U = load_unembedding(WEB_SNAP / "base.ckpt").float()
    J = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    part = json.loads((OUT_DIR / "partition.json").read_text())["words"]
    out = {}
    for w, rec in part.items():
        core = torch.tensor(sorted(int(t) for t in rec["ids"]["sense_core"]))
        wr = json.loads(
            (OUT_DIR / "results_eo" / f"{w}.json").read_text())
        refs = sorted({i for fb in wr["frames"].values()
                       for s in fb["draws"].get("sense_core", [])
                       for i in s})
        refs = torch.tensor(refs)
        vals = []
        for layer in p["layers"]:
            r = p["vectors"][w][layer]["loo_residual"].float()
            proj = U @ (J[layer].float() @ r)      # [vocab] first-order shift
            vals.append(float(proj[core].mean() - proj[refs].mean()))
        out[w] = round(sum(vals) / len(vals), 4)
    return out


def main() -> None:
    sv = json.loads((EN_DIR / "senses_vintage.json").read_text())["readouts"]
    sw = json.loads((EN_DIR / "senses_web.json").read_text())["readouts"]
    part = json.loads((OUT_DIR / "partition.json").read_text())["words"]
    eo = json.loads((OUT_DIR / "eo_analysis.json").read_text())["words"]
    dictionary = {
        w for line in DICT_PATH.read_text().splitlines()
        if (w := line.strip()).isascii() and w.isalpha() and w.islower()
    }

    geom = _geometry()
    fo = _fo_align()
    words = sorted(eo, key=lambda w: (eo[w]["arm"] != "high", w))
    rows = {}
    for w in words:
        spec = {t: lg for t, lg in sv[w].items()
                if t not in sw[w] and t in dictionary
                and not same_family(t, w)}
        lgs = sorted(spec.values(), reverse=True)
        rows[w] = {
            "arm": eo[w]["arm"],
            "core_margin": eo[w]["channels"]["sense_core"]["mean"],
            "pen_n": len(spec),
            "pen_mean_lg": round(sum(lgs) / len(lgs), 3) if lgs else 0.0,
            "pen_top10": round(sum(lgs[:10]) / min(10, len(lgs)), 3)
                         if lgs else 0.0,
            "core_ids": part[w]["n_ids"]["sense_core"],
            **geom[w],
            "fo_align": fo[w],
        }

    y = [rows[w]["core_margin"] for w in words]
    rng = random.Random(SEED)
    tests = {}
    for pred in ("pen_n", "pen_mean_lg", "pen_top10", "core_ids",
                 "resid_norm", "loo_sham_cos", "fo_align"):
        x = [rows[w][pred] for w in words]
        rho = spearman(x, y)
        tests[pred] = {"rho": round(rho, 3),
                       "perm_p_two_sided": round(perm_p(x, y, rho, rng), 5)}
    # reference contrast: arm (drift) as a binary predictor
    x = [1.0 if rows[w]["arm"] == "high" else 0.0 for w in words]
    rho = spearman(x, y)
    tests["arm_high"] = {"rho": round(rho, 3),
                         "perm_p_two_sided": round(
                             perm_p(x, y, rho, rng), 5)}

    out = {"git": _git_state(), "n_words": len(words), "n_perm": N_PERM,
           "note": "EXPLORATORY pilot; post-hoc predictors on the E-N "
                   "panel — motivates, does not test, the penumbra "
                   "hypothesis. Confirmatory version needs a fresh panel "
                   "and its own prereg.",
           "words": rows, "spearman_vs_core_margin": tests}
    (OUT_DIR / "penumbra_pilot.json").write_text(json.dumps(out, indent=1))

    print(f"{'word':<12} {'arm':<5} {'core':>6} {'pen_n':>6} "
          f"{'mean_lg':>8} {'top10':>7} {'core_ids':>8} "
          f"{'rnorm':>7} {'ls_cos':>7} {'fo_align':>9}")
    for w in words:
        r = rows[w]
        print(f"{w:<12} {r['arm']:<5} {r['core_margin']:>+6.2f} "
              f"{r['pen_n']:>6} {r['pen_mean_lg']:>8.2f} "
              f"{r['pen_top10']:>7.2f} {r['core_ids']:>8} "
              f"{r['resid_norm']:>7.2f} {r['loo_sham_cos']:>7.3f} "
              f"{r['fo_align']:>+9.4f}")
    print()
    for k, v in tests.items():
        print(f"rho({k:<11s}, core margin) = {v['rho']:+.3f}   "
              f"perm p = {v['perm_p_two_sided']}")
    print(f"wrote {OUT_DIR / 'penumbra_pilot.json'}")


if __name__ == "__main__":
    main()
