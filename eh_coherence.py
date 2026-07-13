"""E-H: Coherence bonus characterization.

Coherent 8-anchor sets = seed + 7 nearest pool neighbors in VINTAGE
dictionary space (the construction side). k-swap variants replace k members
with drift-matched random pool words, giving a coherence dose-response at
held drift. 60 seeds stratified across drift deciles x k in {0,2,4,6,8}.

Per set: mean anchor drift, mean log-rank, coherence (mean pairwise anchor
cos, vintage and web), pre-normalization axis norm, and transported-vs-native
axis cos (LOO rotation fit outside the pool, as E-G). Analysis: joint
regression + partial correlations; dose-response by k.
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
N_SEEDS_PER_DECILE = 6
SET_SIZE = 8
SWAPS = (0, 2, 4, 6, 8)
MID = 31

OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/eh_coherence_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIFT_PT = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712/drift_scores.pt"

NEUTRAL_REF = ["table", "window", "street", "paper", "letter", "cloth",
               "wood", "bridge", "door", "floor"]


def main() -> None:
    drift = torch.load(DRIFT_PT, weights_only=False)
    words, mean_drift = drift["words"], drift["mean_drift"]
    index = {w: i for i, w in enumerate(words)}
    vid, wid = drift["vintage_ids"], drift["web_ids"]

    dictionary = {w.strip().lower() for w in open("/usr/share/dict/words")}
    pool = [i for i, w in enumerate(words)
            if w.islower() and len(w) >= 4 and w in dictionary
            and RANK_LO <= vid[i] <= RANK_HI and RANK_LO <= wid[i] <= RANK_HI]
    pool.sort(key=lambda i: float(mean_drift[i]))
    pool_t = torch.tensor(pool)
    pool_drift = mean_drift[pool_t]
    print(f"pool: {len(pool)}")

    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(DEV)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(DEV)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")

    refs = [index[w] for w in NEUTRAL_REF if w in index]
    exclude = set(pool) | set(refs)
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(words), generator=gen)
    fit = [int(i) for i in perm[: int(len(words) * FIT_FRACTION)]
           if int(i) not in exclude]
    fit_t = torch.tensor(fit, device=DEV)

    v_dict = F.normalize(u_v @ j_v[MID].to(DEV), dim=1)
    w_dict = F.normalize(u_w @ j_w[MID].to(DEV), dim=1)
    R = procrustes(v_dict[fit_t], w_dict[fit_t])
    ref_t = torch.tensor(refs, device=DEV)
    ref_v, ref_w = v_dict[ref_t].mean(0), w_dict[ref_t].mean(0)

    v_pool = v_dict[pool_t.to(DEV)]  # pool-local vintage vectors

    rng = torch.Generator().manual_seed(42)
    deciles = [list(range(len(pool) * d // 10, len(pool) * (d + 1) // 10))
               for d in range(10)]
    seeds = []
    for d in range(10):
        picks = torch.randperm(len(deciles[d]), generator=rng)[:N_SEEDS_PER_DECILE]
        seeds.extend(deciles[d][int(p)] for p in picks)

    def drift_matched_random(exclude_local, targets):
        """Pool-local indices with drift close to each target, random ties."""
        out = []
        used = set(exclude_local)
        for t in targets:
            order = (pool_drift - t).abs().argsort()
            jitter = int(torch.randint(0, 8, (1,), generator=rng))
            k = 0
            for cand in order:
                c = int(cand)
                if c not in used:
                    if k >= jitter:
                        out.append(c)
                        used.add(c)
                        break
                    k += 1
        return out

    rows = []
    for si, seed_local in enumerate(seeds):
        sims = v_pool @ v_pool[seed_local]
        nn = [int(i) for i in sims.argsort(descending=True)
              if int(i) != seed_local][: SET_SIZE - 1]
        coherent = [seed_local] + nn
        for k in SWAPS:
            if k == 0:
                members = list(coherent)
            else:
                swap_pos = torch.randperm(SET_SIZE, generator=rng)[:k].tolist()
                keep = [m for p, m in enumerate(coherent) if p not in swap_pos]
                targets = [float(pool_drift[coherent[p]]) for p in swap_pos]
                members = keep + drift_matched_random(coherent + keep, targets)
            g = torch.tensor([pool[m] for m in members], device=DEV)
            vv_ = v_dict[g]
            ww_ = w_dict[g]
            sim_v = (vv_ @ vv_.T)
            sim_w = (ww_ @ ww_.T)
            off = ~torch.eye(SET_SIZE, dtype=torch.bool, device=DEV)
            raw_axis = vv_.mean(0) - ref_v
            axis_v = F.normalize(raw_axis, dim=0)
            axis_w = F.normalize(ww_.mean(0) - ref_w, dim=0)
            rows.append({
                "seed_word": words[pool[seed_local]],
                "k_swapped": k,
                "mean_drift": float(mean_drift[g.cpu()].mean()),
                "mean_logrank": float(torch.log1p(
                    (vid[g.cpu()] + wid[g.cpu()]).float() / 2).mean()),
                "coherence_v": float(sim_v[off].mean()),
                "coherence_w": float(sim_w[off].mean()),
                "axis_norm": float(raw_axis.norm()),
                "cos": float(F.normalize(axis_v @ R, dim=0) @ axis_w),
            })
        if si % 15 == 0:
            print(f"seed {si}/{len(seeds)} done", flush=True)

    t = {k: torch.tensor([r[k] for r in rows]) for k in
         ("k_swapped", "mean_drift", "mean_logrank", "coherence_v",
          "coherence_w", "axis_norm", "cos")}

    print(f"\ndose-response by k (n per cell = {len(seeds)}):")
    print(f"{'k':>2s} {'coherence_v':>11s} {'mean_drift':>10s} "
          f"{'mean_logrank':>12s} {'cos':>14s}")
    dose = []
    for k in SWAPS:
        m = t["k_swapped"] == k
        row = {kk: round(float(t[kk][m].mean()), 4)
               for kk in ("coherence_v", "mean_drift", "mean_logrank", "cos")}
        row["k"] = k
        row["cos_sd"] = round(float(t["cos"][m].std()), 4)
        dose.append(row)
        print(f"{k:2d} {row['coherence_v']:11.3f} {row['mean_drift']:10.3f} "
              f"{row['mean_logrank']:12.3f} "
              f"{row['cos']:7.3f}±{row['cos_sd']:5.3f}")

    def zs(x):
        return (x - x.mean()) / x.std()

    def r(a, b):
        return float((zs(a) * zs(b)).mean())

    def partial(y, x, controls):
        X = torch.stack(controls + [torch.ones_like(y)], 1)
        ry = y - X @ torch.linalg.lstsq(X, y.unsqueeze(1)).solution.flatten()
        rx = x - X @ torch.linalg.lstsq(X, x.unsqueeze(1)).solution.flatten()
        return r(ry, rx)

    y = t["cos"]
    print("\nraw correlations with cos:")
    for k in ("mean_drift", "mean_logrank", "coherence_v", "axis_norm"):
        print(f"  {k:13s} {r(y, t[k]):+.3f}")
    p_coh = partial(y, t["coherence_v"], [t["mean_drift"], t["mean_logrank"]])
    p_drift = partial(y, t["mean_drift"], [t["coherence_v"], t["mean_logrank"]])
    p_rank = partial(y, t["mean_logrank"], [t["mean_drift"], t["coherence_v"]])
    p_coh_norm = partial(y, t["coherence_v"],
                         [t["mean_drift"], t["mean_logrank"], t["axis_norm"]])
    p_norm = partial(y, t["axis_norm"],
                     [t["mean_drift"], t["mean_logrank"], t["coherence_v"]])
    print(f"\npartial corr(cos, coherence | drift, rank)      = {p_coh:+.3f}")
    print(f"partial corr(cos, drift | coherence, rank)      = {p_drift:+.3f}")
    print(f"partial corr(cos, rank | drift, coherence)      = {p_rank:+.3f}")
    print(f"partial corr(cos, coherence | drift, rank, norm) = {p_coh_norm:+.3f}")
    print(f"partial corr(cos, norm | drift, rank, coherence) = {p_norm:+.3f}")
    print(f"corr(coherence_v, axis_norm) = {r(t['coherence_v'], t['axis_norm']):+.3f}")

    (OUT_DIR / "coherence.json").write_text(json.dumps({
        "dose_response": dose,
        "partials": {"coherence": p_coh, "drift": p_drift, "rank": p_rank,
                     "coherence_given_norm": p_coh_norm, "norm": p_norm},
        "rows": rows,
    }, indent=1))
    print(f"\nwrote {OUT_DIR}/coherence.json")


if __name__ == "__main__":
    main()
