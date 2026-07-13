"""E-D: Diachronic valence drift of the probability/odds concept cluster.

Static phase (no forwards): build each model's dictionary V_l = U_shared @ J_l,
define a valence axis from era-stable positive/negative anchor words, z-score
every shared token's valence within model, and compare the probability cluster's
valence shift (web minus vintage) against the full-vocabulary distribution and
matched stable controls. Also dumps own-dictionary nearest neighbors per model
as sense evidence.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ea_dictionary_geometry import (
    LENS_DIR,
    VINTAGE_SNAP,
    WEB_SNAP,
    clean_word_tokens,
    load_jacobians,
    load_unembedding,
)

DEVICE = "cuda"
OUT_DIR = Path.home() / "mechinterp-play/diachrony/artifacts/ed_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POSITIVE = [
    "good", "happy", "joy", "love", "kind", "pleasant", "safe", "success",
    "hope", "comfort", "delight", "peace", "prosperity", "health", "gentle",
]
NEGATIVE = [
    "bad", "evil", "sad", "pain", "fear", "danger", "ruin", "misery",
    "grief", "cruel", "wretched", "disaster", "sorrow", "sick", "bitter",
]

CLUSTER = [
    "probability", "probabilities", "probable", "probably", "odds",
    "chance", "chances", "likelihood", "likely", "unlikely", "risk",
    "risks", "risky", "gamble", "gambling", "gambler", "bet", "betting",
    "wager", "hazard", "luck", "lucky", "unlucky", "fortune", "lottery",
    "random", "uncertain", "uncertainty", "speculation", "statistics",
]
# Era-stable controls spanning the valence range, for calibration.
CONTROLS = [
    "murder", "famine", "theft", "poison",          # stably negative
    "friendship", "sunshine", "garden", "music",    # stably positive
    "table", "window", "street", "paper",           # stably neutral
]


def main() -> None:
    vintage_vocab = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    web_vocab = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vintage_vocab) & set(web_vocab))
    words = [t.decode("utf-8", "replace").strip() for t in shared]
    index = {w: i for i, w in enumerate(words)}

    missing = [w for w in CLUSTER + CONTROLS + POSITIVE + NEGATIVE
               if w not in index]
    if missing:
        print(f"not single shared tokens (skipped): {missing}")

    vintage_ids = torch.tensor([vintage_vocab[t] for t in shared])
    web_ids = torch.tensor([web_vocab[t] for t in shared])
    u = {
        "vintage": load_unembedding(VINTAGE_SNAP / "final.ckpt")
        .index_select(0, vintage_ids).to(DEVICE),
        "web": load_unembedding(WEB_SNAP / "base.ckpt")
        .index_select(0, web_ids).to(DEVICE),
    }
    j = {
        "vintage": load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt"),
        "web": load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"),
    }
    layers = sorted(j["vintage"])
    pos_idx = torch.tensor([index[w] for w in POSITIVE if w in index])
    neg_idx = torch.tensor([index[w] for w in NEGATIVE if w in index])
    print(f"anchors resolved: {len(pos_idx)} positive, {len(neg_idx)} negative")

    z_scores = {}
    neighbors = {}
    for model in ("vintage", "web"):
        per_layer = []
        nn_accum = torch.zeros(len(shared), len(shared) if False else 0)
        for layer in layers:
            v = F.normalize(u[model] @ j[model][layer].to(DEVICE), dim=1)
            axis = F.normalize(
                v[pos_idx.to(DEVICE)].mean(0) - v[neg_idx.to(DEVICE)].mean(0),
                dim=0,
            )
            per_layer.append((v @ axis).cpu())
            del v
        valence = torch.stack(per_layer).median(0).values
        z_scores[model] = (valence - valence.mean()) / valence.std()

        # Own-dictionary nearest neighbors at the band midpoint, for sense
        # evidence. Anchor words excluded so the axis can't leak in.
        mid = layers[len(layers) // 2]
        v = F.normalize(u[model] @ j[model][mid].to(DEVICE), dim=1)
        banned = set(POSITIVE + NEGATIVE)
        neighbors[model] = {}
        for w in CLUSTER:
            if w not in index:
                continue
            sims = v @ v[index[w]]
            top = sims.topk(30).indices.cpu()
            neighbors[model][w] = [
                words[i] for i in top
                if words[i] != w and words[i].islower()
                and words[i] not in banned
            ][:15]
        del v

    delta = z_scores["web"] - z_scores["vintage"]

    def row(w: str) -> dict:
        i = index[w]
        return {
            "word": w,
            "z_vintage": round(float(z_scores["vintage"][i]), 3),
            "z_web": round(float(z_scores["web"][i]), 3),
            "delta": round(float(delta[i]), 3),
            "delta_percentile": round(
                float((delta < delta[i]).float().mean()) * 100, 1
            ),
        }

    cluster_rows = [row(w) for w in CLUSTER if w in index]
    control_rows = [row(w) for w in CONTROLS if w in index]
    cluster_delta = torch.tensor([r["delta"] for r in cluster_rows])
    result = {
        "n_shared": len(shared),
        "delta_dist": {
            "mean": round(float(delta.mean()), 4),
            "std": round(float(delta.std()), 4),
        },
        "cluster_mean_delta": round(float(cluster_delta.mean()), 4),
        "cluster_t_vs_population": round(
            float(
                (cluster_delta.mean() - delta.mean())
                / (cluster_delta.std() / len(cluster_delta) ** 0.5)
            ),
            2,
        ),
        "cluster": sorted(cluster_rows, key=lambda r: r["delta"]),
        "controls": control_rows,
        "neighbors": neighbors,
    }
    (OUT_DIR / "static_valence.json").write_text(json.dumps(result, indent=2))

    print(f"\npopulation delta: mean={result['delta_dist']['mean']} "
          f"std={result['delta_dist']['std']}")
    print(f"cluster mean delta={result['cluster_mean_delta']} "
          f"t={result['cluster_t_vs_population']}")
    print(f"\n{'word':14s} {'z1930':>7s} {'zweb':>7s} {'delta':>7s} {'pctl':>6s}")
    for r in result["cluster"]:
        print(f"{r['word']:14s} {r['z_vintage']:7.3f} {r['z_web']:7.3f} "
              f"{r['delta']:7.3f} {r['delta_percentile']:6.1f}")
    print("\ncontrols:")
    for r in control_rows:
        print(f"{r['word']:14s} {r['z_vintage']:7.3f} {r['z_web']:7.3f} "
              f"{r['delta']:7.3f} {r['delta_percentile']:6.1f}")


if __name__ == "__main__":
    main()
