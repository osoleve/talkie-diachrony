"""E-B: Workspace readout divergence on sense-shifted words.

Phase `run` (per model, separate process to bound unified-memory residency):
feed each target word in period-neutral carrier frames, record the J-lens
readout (top-k vocabulary tokens) at the final position for every band layer.

Phase `analyze`: restrict readouts to the shared clean vocabulary, compute
rank-overlap between the two models per word, and test whether the E-A static
drift score predicts dynamic readout divergence.
"""

import json
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/eb_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

MODELS = {
    "vintage": ("talkie-1930-13b-base", LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt"),
    "web": ("talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"),
}

# High-drift targets from E-A (freq-adjusted, complete standalone nouns only)
HIGH_DRIFT = [
    "dial", "grid", "script", "network", "menu", "host", "profile",
    "spectrum", "bubble", "spin", "options", "media", "plastic",
    "shuttle", "atomic", "chat", "lens", "silicon", "snap", "mall",
]
# Low-drift controls: high post-rotation cosine in E-A, same rank ballpark
LOW_DRIFT = [
    "reason", "return", "increase", "place", "question", "comparisons",
    "explanations", "travelers", "letter", "journey", "dinner", "garden",
    "mountain", "river", "harvest", "winter", "morning", "village",
    "doctor", "voyage",
]
# Period-neutral carrier frames; target word is always final.
FRAMES = [
    "He thought for a long while about the {}",
    "She could not stop talking about the {}",
    "The whole town had an opinion about the {}",
]
TOP_K = 100


def run(model_key: str) -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime, forward_with_cache
    import torch.nn.functional as F

    model_name, lens_path = MODELS[model_key]
    rt = TalkieJLensRuntime.load(model_name, lens_path)
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    records = {}
    with torch.inference_mode():
        for word in HIGH_DRIFT + LOW_DRIFT:
            per_frame = []
            for frame in FRAMES:
                ids = rt.encode_prompt(frame.format(word))
                _, _, acts = forward_with_cache(
                    rt.native_model, ids, record_layers=rt.layers
                )
                layer_out = {}
                for layer in rt.layers:
                    transported = acts[layer][0] @ rt._jacobians[layer].T
                    normed = F.rms_norm(transported, (transported.shape[-1],))
                    logits = F.linear(normed.to(lm_head.dtype), lm_head).float()
                    top = logits.topk(TOP_K)
                    layer_out[layer] = {
                        "tokens": [
                            rt.tokenizer.decode([int(i)]) for i in top.indices
                        ],
                        "logits": [round(float(v), 3) for v in top.values],
                    }
                per_frame.append(layer_out)
            records[word] = per_frame
            print(f"{model_key}: {word} done", flush=True)

    (OUT_DIR / f"readouts_{model_key}.json").write_text(json.dumps(records))
    print(f"wrote readouts_{model_key}.json")


def analyze() -> None:
    vintage = json.loads((OUT_DIR / "readouts_vintage.json").read_text())
    web = json.loads((OUT_DIR / "readouts_web.json").read_text())
    drift = torch.load(
        BASE / "diachrony/artifacts/ea_20260712/drift_scores.pt",
        weights_only=False,
    )
    drift_by_word = dict(zip(drift["words"], drift["mean_drift"].tolist()))

    def top_set(record, k: int = 50) -> set[str]:
        """Union over frames/layers of per-layer top-k readout word strings."""
        out = set()
        for frame in record:
            for layer_out in frame.values():
                for token in layer_out["tokens"][:k]:
                    word = token.strip()
                    if len(word) >= 3 and word.isascii() and word.isalpha():
                        out.add(word.lower())
        return out

    rows = []
    for group, words in (("high", HIGH_DRIFT), ("low", LOW_DRIFT)):
        for word in words:
            sv, sw = top_set(vintage[word]), top_set(web[word])
            union = sv | sw
            jaccard = len(sv & sw) / len(union) if union else 0.0
            rows.append({
                "word": word,
                "group": group,
                "jaccard": round(jaccard, 4),
                "static_drift_cos": round(drift_by_word.get(word, float("nan")), 4),
                "vintage_only": sorted(sv - sw)[:12],
                "web_only": sorted(sw - sv)[:12],
                "shared": sorted(sv & sw)[:12],
            })

    high = [r["jaccard"] for r in rows if r["group"] == "high"]
    low = [r["jaccard"] for r in rows if r["group"] == "low"]
    j = torch.tensor([r["jaccard"] for r in rows])
    s = torch.tensor([r["static_drift_cos"] for r in rows])
    mask = ~torch.isnan(s)
    jr = j[mask].argsort().argsort().float()
    sr = s[mask].argsort().argsort().float()
    spearman = float(
        ((jr - jr.mean()) / jr.std() * (sr - sr.mean()) / sr.std()).mean()
    )

    summary = {
        "mean_jaccard_high_drift": sum(high) / len(high),
        "mean_jaccard_low_drift": sum(low) / len(low),
        "spearman_jaccard_vs_static_cos": spearman,
        "rows": rows,
    }
    (OUT_DIR / "analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print("\nPer-word (sorted by jaccard):")
    for r in sorted(rows, key=lambda r: r["jaccard"]):
        print(f"  {r['word']:14s} {r['group']:4s} J={r['jaccard']:.3f} "
              f"static={r['static_drift_cos']:.3f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "analyze":
        analyze()
    else:
        run(mode)
