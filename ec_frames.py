"""E-C frame diversity: does the transplant survive carrier variation?

8 period-neutral frames, target word final. Per (word, frame): unsteered
baseline, LOO residual, sham residual, 2 random ⊥-own draws (frame-varied
seeds -> 16 null draws per word overall). Scoring = novel vintage-sense
readout hits vs that frame's own baseline. Reuses falsify_vectors.pt.
"""

import json
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ec_transplant import SENSE_SETS, WORDS  # noqa: E402

VEC_PATH = BASE / "diachrony/artifacts/ec_falsify_20260712/falsify_vectors.pt"
OUT_DIR = BASE / "diachrony/artifacts/ec_frames_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

RATIO = 0.15
GEN_TOKENS = 24

FRAMES = [
    "He thought for a long while about the {}",
    "She wrote him a letter concerning the {}",
    "The newspaper printed a long article on the {}",
    "Nobody in the room wanted to mention the {}",
    "It was the first time she had ever seen the {}",
    "The professor began his lecture with the {}",
    "They argued all evening about the {}",
    "At the bottom of the page was a note about the {}",
]


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(VEC_PATH, weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    results = {}
    for word in WORDS:
        results[word] = {}
        for fi, frame in enumerate(FRAMES):
            prompt = frame.format(word)
            # two frame-varied null draws from the falsify pool of 8
            conds = {
                "none": None,
                "loo_residual": vecs(word, "loo_residual"),
                "sham_residual": vecs(word, "sham_residual"),
                "randA": vecs(word, f"rand{(2 * fi) % 8}"),
                "randB": vecs(word, f"rand{(2 * fi + 1) % 8}"),
            }
            results[word][fi] = {}
            for cname, inj in conds.items():
                rec = episode(rt, lm_head, prompt, inj,
                              0.0 if inj is None else RATIO,
                              gen_tokens=GEN_TOKENS)
                rec["readout"] = sorted(rec["readout"])
                results[word][fi][cname] = rec
            print(f"{word:9s} frame{fi} done", flush=True)
    (OUT_DIR / "frames_results.json").write_text(json.dumps(results, indent=1))
    print("wrote frames_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "frames_results.json").read_text())
    summary = {}
    print(f"{'word':9s} {'frame':>5s} {'loo':>4s} {'sham':>5s} "
          f"{'randA':>6s} {'randB':>6s}")
    for word in WORDS:
        target = set(SENSE_SETS[word]["vintage"])
        per_frame = []
        for fi in sorted(results[word], key=int):
            recs = results[word][fi]
            base = set(recs["none"]["readout"])

            def hits(c):
                return len((set(recs[c]["readout"]) - base) & target)

            row = {c: hits(c) for c in
                   ("loo_residual", "sham_residual", "randA", "randB")}
            per_frame.append(row)
            print(f"{word:9s} {fi:>5s} {row['loo_residual']:4d} "
                  f"{row['sham_residual']:5d} {row['randA']:6d} "
                  f"{row['randB']:6d}")
        n = len(per_frame)
        loo = [r["loo_residual"] for r in per_frame]
        ctrl_max = [max(r["sham_residual"], r["randA"], r["randB"])
                    for r in per_frame]
        wins = sum(a > b for a, b in zip(loo, ctrl_max))
        ties = sum(a == b for a, b in zip(loo, ctrl_max))
        summary[word] = {
            "frames": n,
            "loo_mean": sum(loo) / n,
            "loo_nonzero_frames": sum(v > 0 for v in loo),
            "control_nonzero_frames": sum(v > 0 for v in ctrl_max),
            "wins_vs_best_control": wins,
            "ties": ties,
        }
        print(f"  -> {word}: loo mean {summary[word]['loo_mean']:.2f}, "
              f"nonzero {summary[word]['loo_nonzero_frames']}/{n}, "
              f"wins vs best control {wins}/{n} (+{ties} ties)")
    (OUT_DIR / "frames_analysis.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
