"""E-K analysis: same-model spectral noise floor vs the E-I cross-century spectrum.

Builds dictionaries from the two independent split-half vintage lenses (same
model, same unembedding, disjoint prompt halves) and runs the exact E-I
measurement between them: Procrustes fit outside the pool (same estimator, so
the floor includes estimator noise), pattern-r conservation per pool
eigencomponent, and residual energy per component.

Noise bookkeeping: each half is fit on ~116 prompts vs the production 233, so
the half-vs-half residual energy overestimates the noise contribution to the
cross-model comparison by ~2x (2*sigma^2/116 vs 2*sigma^2/233). The floor is
therefore conservative; report both raw and /2-scaled.

Decision rule (pre-registered): same-model tail (2000+) pattern-r ~0.9 =>
the 61%-of-drift-in-the-tail headline is real; ~0.1 => tail non-conservation
is estimation noise.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ea_dictionary_geometry import (
    LENS_DIR, VINTAGE_SNAP, WEB_SNAP, clean_word_tokens, load_jacobians,
    load_unembedding, procrustes,
)

DEV = "cuda"
SEED = 1930
FIT_FRACTION = 0.75
RANK_LO, RANK_HI = 2000, 25000
MID = 31

EK_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/ek_noise_floor_20260712"
DRIFT_PT = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712/drift_scores.pt"
BINS = [(0, 10), (10, 50), (50, 100), (100, 250), (250, 500), (500, 1000),
        (1000, 2000), (2000, 3500), (3500, 5120)]


def load_half(name: str) -> dict[int, torch.Tensor]:
    payload = torch.load(EK_DIR / f"jacobian_lens_{name}.pt",
                         map_location="cpu", weights_only=True)
    return {int(k): v.float() for k, v in payload["J"].items()}


def main() -> None:
    drift = torch.load(DRIFT_PT, weights_only=False)
    words = drift["words"]
    vid, wid = drift["vintage_ids"], drift["web_ids"]
    dictionary = {w.strip().lower() for w in open("/usr/share/dict/words")}
    pool = [i for i, w in enumerate(words)
            if w.islower() and len(w) >= 4 and w in dictionary
            and RANK_LO <= vid[i] <= RANK_HI and RANK_LO <= wid[i] <= RANK_HI]
    pool_t = torch.tensor(pool)

    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(DEV)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(DEV)
    j_a = load_half("half_a")
    j_b = load_half("half_b")
    j_bridge = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_web = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")

    exclude = set(pool)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(words), generator=gen)
    fit = [int(i) for i in perm[: int(len(words) * FIT_FRACTION)]
           if int(i) not in exclude]
    fit_t = torch.tensor(fit, device=DEV)

    def dictionary_for(unemb, jac):
        return F.normalize(unemb @ jac[MID].to(DEV), dim=1)

    pairs = {
        "same_model_floor": (dictionary_for(u_v, j_a), dictionary_for(u_v, j_b)),
        "cross_century": (dictionary_for(u_v, j_bridge),
                          dictionary_for(u_w, j_web)),
    }

    # shared eigenbasis for binning: vintage-bridge pool PCA (as E-I)
    vb = pairs["cross_century"][0][pool_t.to(DEV)]
    vb_c = vb - vb.mean(0, keepdim=True)
    lam_p, u_p = torch.linalg.eigh(vb_c.T @ vb_c / vb_c.shape[0])
    lam_p, u_p = lam_p.flip(0).clamp_min(0), u_p.flip(1)

    out = {}
    for name, (x_all, y_all) in pairs.items():
        r = procrustes(x_all[fit_t], y_all[fit_t])
        x = x_all[pool_t.to(DEV)]
        y = y_all[pool_t.to(DEV)]
        x = x - x.mean(0, keepdim=True)
        y = y - y.mean(0, keepdim=True)
        p = x @ u_p
        q = y @ (u_p.T @ r).T
        pc = p - p.mean(0, keepdim=True)
        qc = q - q.mean(0, keepdim=True)
        pattern_r = (pc * qc).sum(0) / (
            (pc.norm(dim=0) + 1e-9) * (qc.norm(dim=0) + 1e-9))
        delta = x @ r - y
        resid = (delta @ u_p).pow(2).sum(0)
        signal = p.pow(2).sum(0)
        out[name] = {"pattern_r": pattern_r.cpu(), "resid": resid.cpu(),
                     "signal": signal.cpu()}

    print(f"{'rank bin':>12s} {'floor r':>8s} {'cross r':>8s} "
          f"{'floor res/sig':>13s} {'cross res/sig':>13s}")
    rows = []
    for lo, hi in BINS:
        sl = slice(lo, hi)
        row = {"bin": [lo, hi]}
        for key, label in (("same_model_floor", "floor"),
                           ("cross_century", "cross")):
            d = out[key]
            row[f"{label}_r"] = round(float(d["pattern_r"][sl].mean()), 3)
            row[f"{label}_rs"] = round(
                float(d["resid"][sl].sum() / (d["signal"][sl].sum() + 1e-9)), 3)
        rows.append(row)
        print(f"{lo:5d}-{hi:5d} {row['floor_r']:8.3f} {row['cross_r']:8.3f} "
              f"{row['floor_rs']:13.3f} {row['cross_rs']:13.3f}")

    head, tail = slice(0, 100), slice(2000, 5120)
    fl, cr = out["same_model_floor"], out["cross_century"]
    verdict = {
        "floor_head_r": round(float(fl["pattern_r"][head].mean()), 3),
        "floor_tail_r": round(float(fl["pattern_r"][tail].mean()), 3),
        "cross_head_r": round(float(cr["pattern_r"][head].mean()), 3),
        "cross_tail_r": round(float(cr["pattern_r"][tail].mean()), 3),
        "floor_tail_resid_energy_pct": round(
            float(fl["resid"][tail].sum() / fl["resid"].sum()) * 100, 1),
        "cross_tail_resid_energy_pct": round(
            float(cr["resid"][tail].sum() / cr["resid"].sum()) * 100, 1),
        "floor_total_resid_over_cross": round(
            float(fl["resid"].sum() / cr["resid"].sum()), 3),
        "note": "floor overestimates cross-comparison noise ~2x "
                "(116-prompt halves vs 233-prompt production fits)",
    }
    print("\nverdict inputs:", json.dumps(verdict, indent=1))
    print("\nDecision rule: floor_tail_r ~0.9 => headline ships; "
          "~0.1 => tail claim deflates to estimation noise.")
    (EK_DIR / "noise_floor_analysis.json").write_text(
        json.dumps({"bins": rows, "verdict": verdict}, indent=1))
    print(f"wrote {EK_DIR}/noise_floor_analysis.json")


if __name__ == "__main__":
    main()
