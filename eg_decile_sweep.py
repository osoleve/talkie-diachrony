"""E-G: Drift-decile band-departure curve — axis cos as a drift detector.

Pool: dictionary words, lowercase, len>=4, both BPE ranks in [2000, 25000]
(frequency-controlled so deciles differ in drift, not rarity). Decile by E-A
mean drift within the pool. Per decile: 20 random 8-anchor sets; per set,
axis = mean(anchor dictionary vectors) - mean(neutral refs) in each model's
space; transported via a single LOO rotation fit on tokens OUTSIDE the pool;
record cos(transported, web-native) per layer, plus sham-rotation cos.

Validation: compute each E-F / E-F2 axis's mean anchor drift and compare its
observed cos to the curve's prediction.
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
N_SETS = 20
SET_SIZE = 8
RANK_LO, RANK_HI = 2000, 25000

OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/eg_decile_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIFT_PT = Path.home() / "mechinterp-play/diachrony/artifacts/ea_20260712/drift_scores.pt"

NEUTRAL_REF = ["table", "window", "street", "paper", "letter", "cloth",
               "wood", "bridge", "door", "floor"]

EF_AXES = {  # observed mid-layer cos from E-F / E-F2
    "crime": (["crime", "criminal", "criminals", "police", "theft", "thief",
               "murder", "murderer", "robbery", "burglar"], 0.743),
    "religion": (["church", "God", "prayer", "holy", "priest", "bishop",
                  "faith", "worship"], 0.764),
    "medicine": (["disease", "doctor", "fever", "medicine", "physician",
                  "illness", "sick", "hospital"], 0.784),
    "war": (["war", "army", "battle", "soldier", "military", "enemy"], 0.788),
    "science": (["science", "scientific", "experiment", "laboratory",
                 "chemistry", "physics"], 0.776),
    "nature": (["forest", "river", "mountain", "meadow", "valley", "ocean"],
               0.694),
    "d1_tech": (["media", "network", "script", "menu", "host", "profile",
                 "spectrum", "chat"], 0.543),
    "d3_comm": (["message", "messages", "letters", "speech", "conversation",
                 "news", "telegraph", "correspondence"], 0.716),
}


def main() -> None:
    drift = torch.load(DRIFT_PT, weights_only=False)
    words = drift["words"]
    mean_drift = drift["mean_drift"]
    index = {w: i for i, w in enumerate(words)}
    vid, wid = drift["vintage_ids"], drift["web_ids"]

    dictionary = {w.strip().lower() for w in open("/usr/share/dict/words")}
    pool = [i for i, w in enumerate(words)
            if w.islower() and len(w) >= 4 and w in dictionary
            and RANK_LO <= vid[i] <= RANK_HI and RANK_LO <= wid[i] <= RANK_HI]
    pool.sort(key=lambda i: float(mean_drift[i]))
    print(f"pool size: {len(pool)}")

    vv = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    wv = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vv) & set(wv))
    assert [t.decode("utf-8", "replace").strip() for t in shared] == words

    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(DEV)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(DEV)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    layers = sorted(j_v)
    mid = layers[len(layers) // 2]

    refs = [index[w] for w in NEUTRAL_REF if w in index]
    ef_words = {w for spec, _ in EF_AXES.values() for w in spec if w in index}
    exclude = set(pool) | set(refs) | {index[w] for w in ef_words}
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(words), generator=gen)
    fit = [int(i) for i in perm[: int(len(words) * FIT_FRACTION)]
           if int(i) not in exclude]
    fit_t = torch.tensor(fit, device=DEV)
    sham_perm = torch.randperm(len(fit), generator=torch.Generator().manual_seed(11))
    sham_t = torch.tensor([fit[int(i)] for i in sham_perm], device=DEV)
    print(f"rotation fit tokens: {len(fit)}")

    deciles = [pool[len(pool) * d // 10: len(pool) * (d + 1) // 10]
               for d in range(10)]
    rng = torch.Generator().manual_seed(42)
    samples = {
        d: [torch.randperm(len(deciles[d]), generator=rng)[:SET_SIZE].tolist()
            for _ in range(N_SETS)]
        for d in range(10)
    }

    ref_t = torch.tensor(refs, device=DEV)
    cos_sets = torch.zeros(10, N_SETS, len(layers))
    sham_sets = torch.zeros(10, N_SETS, len(layers))
    ef_obs = {name: torch.zeros(len(layers)) for name in EF_AXES}

    for li, layer in enumerate(layers):
        v_dict = F.normalize(u_v @ j_v[layer].to(DEV), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(DEV), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        ref_v = v_dict[ref_t].mean(0)
        ref_w = w_dict[ref_t].mean(0)

        def axis_cos(anchor_idx, rot):
            a = torch.tensor(anchor_idx, device=DEV)
            axis_v = F.normalize(v_dict[a].mean(0) - ref_v, dim=0)
            axis_w = F.normalize(w_dict[a].mean(0) - ref_w, dim=0)
            return float(F.normalize(axis_v @ rot, dim=0) @ axis_w)

        for d in range(10):
            for s, picks in enumerate(samples[d]):
                anchors = [deciles[d][p] for p in picks]
                cos_sets[d, s, li] = axis_cos(anchors, r_loo)
                sham_sets[d, s, li] = axis_cos(anchors, r_sham)
        for name, (spec, _) in EF_AXES.items():
            idxs = [index[w] for w in spec if w in index]
            ef_obs[name][li] = axis_cos(idxs, r_loo)
        del v_dict, w_dict

    rows = []
    print(f"\n{'dec':>3s} {'drift lo-hi':>13s} {'mean_drift':>10s} "
          f"{'mean_rank':>9s} {'cos@mid':>15s} {'cos layermean':>13s} "
          f"{'sham':>6s}")
    for d in range(10):
        dr = [float(mean_drift[i]) for i in deciles[d]]
        rk = [float((vid[i] + wid[i]) / 2) for i in deciles[d]]
        cm = cos_sets[d, :, layers.index(mid)]
        cl = cos_sets[d].mean(1)
        row = {
            "decile": d + 1,
            "drift_range": [round(min(dr), 3), round(max(dr), 3)],
            "mean_anchor_drift": round(sum(dr) / len(dr), 3),
            "mean_rank": round(sum(rk) / len(rk)),
            "cos_mid_mean": round(float(cm.mean()), 3),
            "cos_mid_sd": round(float(cm.std()), 3),
            "cos_layermean": round(float(cl.mean()), 3),
            "sham_mean": round(float(sham_sets[d].mean()), 3),
        }
        rows.append(row)
        print(f"{d+1:3d} {row['drift_range'][0]:6.3f}-{row['drift_range'][1]:5.3f} "
              f"{row['mean_anchor_drift']:10.3f} {row['mean_rank']:9d} "
              f"{row['cos_mid_mean']:7.3f}±{row['cos_mid_sd']:5.3f} "
              f"{row['cos_layermean']:13.3f} {row['sham_mean']:6.3f}")

    flat_drift = torch.tensor(
        [sum(float(mean_drift[deciles[d][p]]) for p in picks) / SET_SIZE
         for d in range(10) for picks in samples[d]])
    flat_cos = cos_sets[:, :, layers.index(mid)].flatten()
    dr_ = (flat_drift - flat_drift.mean()) / flat_drift.std()
    co_ = (flat_cos - flat_cos.mean()) / flat_cos.std()
    pearson = float((dr_ * co_).mean())
    print(f"\nPearson(anchor-set mean drift, axis cos@mid) over "
          f"{len(flat_cos)} sets: {pearson:.3f}")

    # linear calibration: cos ≈ a * drift + b, then predict E-F axes
    a, b = torch.linalg.lstsq(
        torch.stack([flat_drift, torch.ones_like(flat_drift)], 1),
        flat_cos.unsqueeze(1)).solution.flatten().tolist()
    print(f"fit: cos = {a:.3f} * drift + {b:.3f}")
    print(f"\n{'axis':10s} {'anchor drift':>12s} {'predicted':>10s} "
          f"{'observed(E-F)':>13s} {'obs(refit)':>10s}")
    ef_report = {}
    for name, (spec, observed) in EF_AXES.items():
        idxs = [index[w] for w in spec if w in index]
        ad = sum(float(mean_drift[i]) for i in idxs) / len(idxs)
        pred = a * ad + b
        refit = float(ef_obs[name][layers.index(mid)])
        ef_report[name] = {"anchor_drift": round(ad, 3),
                           "predicted": round(pred, 3),
                           "observed_ef": observed,
                           "observed_refit": round(refit, 3)}
        print(f"{name:10s} {ad:12.3f} {pred:10.3f} {observed:13.3f} "
              f"{refit:10.3f}")

    (OUT_DIR / "decile_sweep.json").write_text(json.dumps(
        {"rows": rows, "pearson_mid": pearson, "linfit": [a, b],
         "ef_validation": ef_report}, indent=1))
    print(f"\nwrote {OUT_DIR}/decile_sweep.json")


if __name__ == "__main__":
    main()
