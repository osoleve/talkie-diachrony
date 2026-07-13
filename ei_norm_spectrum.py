"""E-I: Norm-spectrum conservation map — the E-H mechanism tested wholesale.

Spectral decomposition of the vintage dictionary over the mid-frequency pool
(centered unit rows, mid layer). For each vintage eigencomponent u_j:

  rotation agreement  cos_j = cos(u_j @ R, e_j)   where e_j = argmin
                      ||W e - V u_j|| is the web direction best reproducing
                      the component's loading pattern
  expressibility      r_j = corr(W e_j, V u_j)    can the web dictionary
                      express the pattern at all?

Prediction: both decline down the spectrum; high-variance components
transport, tail components don't.

Residual test: Δ = V @ R - W (per-word misalignment). Energy of Δ per
eigencomponent vs energy of V per component: drift should be
overrepresented in the low-variance tail.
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

OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/ei_spectrum_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIFT_PT = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712/drift_scores.pt"

BINS = [(0, 10), (10, 50), (50, 100), (100, 250), (250, 500), (500, 1000),
        (1000, 2000), (2000, 3500), (3500, 5120)]
CUM_CHECKPOINTS = [10, 50, 100, 250, 500, 1000, 2000, 3500, 5120]


def main() -> None:
    drift = torch.load(DRIFT_PT, weights_only=False)
    words, mean_drift = drift["words"], drift["mean_drift"]
    vid, wid = drift["vintage_ids"], drift["web_ids"]
    dictionary = {w.strip().lower() for w in open("/usr/share/dict/words")}
    pool = [i for i, w in enumerate(words)
            if w.islower() and len(w) >= 4 and w in dictionary
            and RANK_LO <= vid[i] <= RANK_HI and RANK_LO <= wid[i] <= RANK_HI]
    pool_t = torch.tensor(pool)
    print(f"pool: {len(pool)}")

    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(DEV)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(DEV)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")

    exclude = set(pool)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(words), generator=gen)
    fit = [int(i) for i in perm[: int(len(words) * FIT_FRACTION)]
           if int(i) not in exclude]
    fit_t = torch.tensor(fit, device=DEV)

    v_all = F.normalize(u_v @ j_v[MID].to(DEV), dim=1)
    w_all = F.normalize(u_w @ j_w[MID].to(DEV), dim=1)
    r_rot = procrustes(v_all[fit_t], w_all[fit_t])

    v = v_all[pool_t.to(DEV)]
    w = w_all[pool_t.to(DEV)]
    v = v - v.mean(0, keepdim=True)
    w = w - w.mean(0, keepdim=True)
    n = v.shape[0]

    cov = v.T @ v / n
    eigval, eigvec = torch.linalg.eigh(cov)          # ascending
    eigval = eigval.flip(0).clamp_min(0)             # descending
    eigvec = eigvec.flip(1)
    total_var = float(eigval.sum())
    pr = float(eigval.sum() ** 2 / (eigval ** 2).sum())
    print(f"vintage pool dictionary PR: {pr:.0f}, total var {total_var:.4f}")

    # Web-side best-reproducing directions for ALL components at once:
    # minimize ||W E - V U||  =>  E = (W^T W)^-1 W^T V U
    p = v @ eigvec                                   # n x d loading patterns
    gram = w.T @ w + 1e-4 * torch.eye(w.shape[1], device=DEV)
    e = torch.linalg.solve(gram, w.T @ p)            # d x d
    recon = w @ e                                    # n x d
    # expressibility r_j: correlation over words between recon and pattern
    pc = p - p.mean(0, keepdim=True)
    rc = recon - recon.mean(0, keepdim=True)
    r_expr = (pc * rc).sum(0) / (pc.norm(dim=0) * rc.norm(dim=0) + 1e-9)
    # rotation agreement cos_j
    transported = (eigvec.T @ r_rot).T               # d x d, column j = u_j @ R
    cos_rot = F.cosine_similarity(transported, F.normalize(e, dim=0), dim=0)

    # residual energy spectrum
    delta = v @ r_rot - w
    resid_energy = (delta @ eigvec).pow(2).sum(0)    # per component
    signal_energy = p.pow(2).sum(0)
    resid_total = float(resid_energy.sum())

    print(f"\n{'rank bin':>12s} {'var share':>9s} {'cos_rot':>8s} "
          f"{'expressib.':>10s} {'resid/signal':>12s}")
    bins_out = []
    for lo, hi in BINS:
        sl = slice(lo, hi)
        var_share = float(eigval[sl].sum()) / total_var
        row = {
            "bin": [lo, hi],
            "var_share": round(var_share, 4),
            "cos_rot": round(float(cos_rot[sl].mean()), 3),
            "expressibility": round(float(r_expr[sl].mean()), 3),
            "resid_over_signal": round(
                float(resid_energy[sl].sum() / (signal_energy[sl].sum() + 1e-9)),
                3),
        }
        bins_out.append(row)
        print(f"{lo:5d}-{hi:5d} {row['var_share']:9.4f} {row['cos_rot']:8.3f} "
              f"{row['expressibility']:10.3f} {row['resid_over_signal']:12.3f}")

    print(f"\ncumulative shares by component rank "
          f"(signal vs residual concentration):")
    print(f"{'top-k':>6s} {'signal var %':>12s} {'resid energy %':>14s}")
    cum_out = []
    for k in CUM_CHECKPOINTS:
        s = float(signal_energy[:k].sum() / signal_energy.sum()) * 100
        r_ = float(resid_energy[:k].sum() / resid_total) * 100
        cum_out.append({"top_k": k, "signal_pct": round(s, 1),
                        "resid_pct": round(r_, 1)})
        print(f"{k:6d} {s:12.1f} {r_:14.1f}")

    # correlation between log-eigenvalue and rotation agreement
    valid = eigval > 1e-8
    lv = eigval[valid].log()
    cr = cos_rot[valid]
    lvz = (lv - lv.mean()) / lv.std()
    crz = (cr - cr.mean()) / cr.std()
    corr = float((lvz * crz).mean())
    print(f"\ncorr(log eigenvalue, rotation cos) = {corr:.3f}")

    (OUT_DIR / "spectrum.json").write_text(json.dumps({
        "pool": len(pool), "pr": pr, "bins": bins_out,
        "cumulative": cum_out, "corr_logvar_cos": corr,
    }, indent=1))
    print(f"wrote {OUT_DIR}/spectrum.json")


if __name__ == "__main__":
    main()
