"""E-J: Whitened-rotation control for the E-I conservation spectrum.

Procrustes on raw vectors allocates fit capacity in proportion to variance,
so "conservation is monotone in eigenvalue" (E-I) could be estimator bias on
uniformly conserved geometry. Control: whiten each dictionary in its own
FIT-SET eigenbasis (variance-equalized influence, condition number capped),
fit R_wh on whitened vectors, evaluate the SAME pool eigencomponents with the
SAME loading-pattern metric in ORIGINAL coordinates via the composite map
  t_j = u_j · Phi_v · R_wh · Psi_w,   Phi_v = E_v L_v^-1/2, Psi_w = L_w^1/2 E_w^T.

Both curves (raw-fit and whitened-fit) are computed in one pipeline so the
estimator is the only difference. If the gradient survives, the low-pass is
geometry (pretraining conserves high-variance structure preferentially); if
it flattens, it was the estimator.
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
COND_CAP = 1e-4  # eigenvalue floor = lambda_max * COND_CAP (100x amp cap)

OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/ej_whitened_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIFT_PT = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712/drift_scores.pt"

BINS = [(0, 10), (10, 50), (50, 100), (100, 250), (250, 500), (500, 1000),
        (1000, 2000), (2000, 3500), (3500, 5120)]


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

    # consistent centering: fit-set means everywhere
    mu_v = v_all[fit_t].mean(0, keepdim=True)
    mu_w = w_all[fit_t].mean(0, keepdim=True)
    v_fit, w_fit = v_all[fit_t] - mu_v, w_all[fit_t] - mu_w
    v_pool = v_all[pool_t.to(DEV)] - mu_v
    w_pool = w_all[pool_t.to(DEV)] - mu_w
    n_fit = v_fit.shape[0]

    # raw estimator (E-I baseline, same pipeline)
    r_raw = procrustes(v_fit, w_fit)

    # whitening maps from fit-set covariances, condition-capped
    def whitener(x):
        lam, e = torch.linalg.eigh(x.T @ x / n_fit)
        lam = lam.clamp_min(float(lam.max()) * COND_CAP)
        return e, lam

    e_v, lam_v = whitener(v_fit)
    e_w, lam_w = whitener(w_fit)
    phi_v = e_v @ torch.diag(lam_v.rsqrt()) @ e_v.T      # whiten vintage
    psi_w_inv = e_w @ torch.diag(lam_w.rsqrt()) @ e_w.T  # whiten web
    psi_w = e_w @ torch.diag(lam_w.sqrt()) @ e_w.T       # unwhiten web

    r_wh = procrustes(v_fit @ phi_v, w_fit @ psi_w_inv)
    composite = phi_v @ r_wh @ psi_w                     # original coords

    # pool eigencomponents (identical to E-I: pool-centered PCA)
    vp_c = v_pool - v_pool.mean(0, keepdim=True)
    lam_p, u_p = torch.linalg.eigh(vp_c.T @ vp_c / vp_c.shape[0])
    lam_p, u_p = lam_p.flip(0).clamp_min(0), u_p.flip(1)

    p = vp_c @ u_p
    pc = p - p.mean(0, keepdim=True)
    pn = pc.norm(dim=0) + 1e-9

    def spectrum(mapping):
        q = w_pool @ (u_p.T @ mapping).T
        qc = q - q.mean(0, keepdim=True)
        return (pc * qc).sum(0) / (pn * (qc.norm(dim=0) + 1e-9))

    curves = {"raw_fit": spectrum(r_raw), "whitened_fit": spectrum(composite)}

    print(f"{'rank bin':>12s} {'var share':>9s} {'raw-fit r':>10s} "
          f"{'whitened-fit r':>14s}")
    out_bins = []
    total = float(lam_p.sum())
    for lo, hi in BINS:
        row = {
            "bin": [lo, hi],
            "var_share": round(float(lam_p[lo:hi].sum()) / total, 4),
            "raw": round(float(curves["raw_fit"][lo:hi].mean()), 3),
            "whitened": round(float(curves["whitened_fit"][lo:hi].mean()), 3),
        }
        out_bins.append(row)
        print(f"{lo:5d}-{hi:5d} {row['var_share']:9.4f} {row['raw']:10.3f} "
              f"{row['whitened']:14.3f}")

    valid = lam_p > 1e-8
    lv = lam_p[valid].log()

    def corr_with_logvar(c):
        cc = c[valid]
        a = (lv - lv.mean()) / lv.std()
        b = (cc - cc.mean()) / cc.std()
        return round(float((a * b).mean()), 3)

    stats = {name: corr_with_logvar(c) for name, c in curves.items()}
    print(f"\ncorr(log eigenvalue, pattern r): raw={stats['raw_fit']} "
          f"whitened={stats['whitened_fit']}")
    head = slice(0, 100)
    tail = slice(2000, 5120)
    for name, c in curves.items():
        print(f"{name:13s} head(0-100)={float(c[head].mean()):.3f} "
              f"tail(2000+)={float(c[tail].mean()):.3f} "
              f"gradient={float(c[head].mean() - c[tail].mean()):.3f}")

    (OUT_DIR / "whitened_control.json").write_text(json.dumps({
        "cond_cap": COND_CAP, "bins": out_bins,
        "corr_logvar": stats,
        "head_tail": {name: [round(float(c[head].mean()), 3),
                             round(float(c[tail].mean()), 3)]
                      for name, c in curves.items()},
    }, indent=1))
    print(f"wrote {OUT_DIR}/whitened_control.json")


if __name__ == "__main__":
    main()
