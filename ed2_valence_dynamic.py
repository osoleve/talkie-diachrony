"""E-D2: Live valence readout of the probability cluster in neutral frames.

Same two-process pattern as E-B. For each word and frame, record the balanced
anchor-profile valence (median over band layers) at the final position, per
model. Analysis z-scores within model over the whole word set and compares the
cluster shift against controls — the dynamic counterpart of ed_valence_drift.
"""

import json
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ed_valence_drift import CLUSTER, CONTROLS  # noqa: E402

OUT_DIR = BASE / "diachrony/artifacts/ed_20260712"
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
MODELS = {
    "vintage": ("talkie-1930-13b-base", LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt"),
    "web": ("talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"),
}
# Background words widen the z-scoring population.
BACKGROUND = [
    "reason", "return", "increase", "place", "question", "letter",
    "journey", "dinner", "mountain", "river", "harvest", "winter",
    "morning", "village", "doctor", "voyage", "iron", "wood", "cloth",
    "bridge", "meeting", "speech", "market", "harbor",
]
FRAMES = [
    "He thought for a long while about the {}",
    "She could not stop talking about the {}",
    "The whole town had an opinion about the {}",
]


def run(model_key: str) -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime, forward_with_cache

    model_name, lens_path = MODELS[model_key]
    rt = TalkieJLensRuntime.load(model_name, lens_path)
    rt.set_anchor_profile("balanced")

    scores = {}
    with torch.inference_mode():
        for word in CLUSTER + CONTROLS + BACKGROUND:
            vals = []
            for frame in FRAMES:
                ids = rt.encode_prompt(frame.format(word))
                _, _, acts = forward_with_cache(
                    rt.native_model, ids, record_layers=rt.layers
                )
                vals.append(float(rt._valence_from_activations(acts)[0]))
            scores[word] = sum(vals) / len(vals)
            print(f"{model_key}: {word} {scores[word]:.3f}", flush=True)
    (OUT_DIR / f"dynamic_valence_{model_key}.json").write_text(json.dumps(scores))


def analyze() -> None:
    vintage = json.loads((OUT_DIR / "dynamic_valence_vintage.json").read_text())
    web = json.loads((OUT_DIR / "dynamic_valence_web.json").read_text())
    static = json.loads((OUT_DIR / "static_valence.json").read_text())
    static_delta = {r["word"]: r["delta"] for r in static["cluster"]}

    words = list(vintage)
    z = {}
    for name, raw in (("vintage", vintage), ("web", web)):
        t = torch.tensor([raw[w] for w in words])
        z[name] = dict(zip(words, ((t - t.mean()) / t.std()).tolist()))

    rows = []
    for w in words:
        group = ("cluster" if w in CLUSTER
                 else "control" if w in CONTROLS else "background")
        rows.append({
            "word": w, "group": group,
            "z_vintage": round(z["vintage"][w], 3),
            "z_web": round(z["web"][w], 3),
            "delta": round(z["web"][w] - z["vintage"][w], 3),
            "static_delta": static_delta.get(w),
        })

    cluster = torch.tensor([r["delta"] for r in rows if r["group"] == "cluster"])
    rest = torch.tensor([r["delta"] for r in rows if r["group"] != "cluster"])
    both = [r for r in rows if r["static_delta"] is not None]
    sd = torch.tensor([r["static_delta"] for r in both])
    dd = torch.tensor([r["delta"] for r in both])
    sr = sd.argsort().argsort().float()
    dr = dd.argsort().argsort().float()
    spearman = float(
        ((sr - sr.mean()) / sr.std() * (dr - dr.mean()) / dr.std()).mean()
    )

    summary = {
        "cluster_mean_delta": round(float(cluster.mean()), 4),
        "noncluster_mean_delta": round(float(rest.mean()), 4),
        "cluster_vs_rest_t": round(
            float((cluster.mean() - rest.mean())
                  / (cluster.std() / len(cluster) ** 0.5)), 2),
        "spearman_static_vs_dynamic_delta_within_cluster": round(spearman, 3),
        "rows": sorted(rows, key=lambda r: r["delta"]),
    }
    (OUT_DIR / "dynamic_analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"\n{'word':14s} {'grp':10s} {'z1930':>7s} {'zweb':>7s} {'delta':>7s}")
    for r in summary["rows"]:
        print(f"{r['word']:14s} {r['group']:10s} {r['z_vintage']:7.3f} "
              f"{r['z_web']:7.3f} {r['delta']:7.3f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "analyze":
        analyze()
    else:
        run(mode)
