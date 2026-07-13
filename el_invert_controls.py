"""E-L (inverse leg): complete raw/random control coverage for E-C inversion.

Codex review P2: ec_invert ran raw_residual and rand0-3 only at frame 0, so
the full 12-cell comparison was LOO vs sham only. This runs raw + 4 randoms
in frames 1 and 2 for all words (receiver = talkie-1930-13b-base), merges
with the existing frame-0 controls, and re-scores the full 12-cell battery.

Reuses invert_vectors.pt and the exact episode/scoring path from ec_invert.

Modes: run | analyze.
"""

import json
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ec_invert import FRAMES, GEN_TOKENS, N_RANDOM, OUT_DIR, RATIO  # noqa: E402
from ec_transplant import WORDS  # noqa: E402

LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
EL_OUT = BASE / "diachrony/artifacts/el_matched_20260713"
EL_OUT.mkdir(parents=True, exist_ok=True)


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "invert_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-1930-13b-base",
        LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt",
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    results = {}
    for word in WORDS:
        results[word] = {}
        for fi in (1, 2):  # frame 0 already covered by ec_invert
            prompt = FRAMES[fi].format(word)
            block = {}
            block["raw_residual"] = episode(
                rt, lm_head, prompt, vecs(word, "raw_residual"), RATIO,
                gen_tokens=GEN_TOKENS)
            for n in range(N_RANDOM):
                block[f"rand{n}"] = episode(
                    rt, lm_head, prompt, vecs(word, f"rand{n}"), RATIO,
                    gen_tokens=GEN_TOKENS)
            for rec in block.values():
                rec["readout"] = sorted(rec["readout"])
            results[word][fi] = block
            print(f"{word:9s} frame{fi} controls done", flush=True)
    (EL_OUT / "invert_controls_fill.json").write_text(
        json.dumps(results, indent=1))
    print("wrote invert_controls_fill.json")


def analyze() -> None:
    orig = json.loads((OUT_DIR / "invert_results.json").read_text())
    fill = json.loads((EL_OUT / "invert_controls_fill.json").read_text())
    payload = torch.load(OUT_DIR / "invert_vectors.pt", weights_only=False)
    reachable = payload["reachable"]

    print(f"{'word':9s} {'frame':>5s} {'loo':>4s} {'sham':>5s} "
          f"{'raw':>4s} {'rand max':>9s}")
    summary = {}
    for word in WORDS:
        target = set(reachable[word])
        rows = []
        for fi in sorted(orig[word], key=int):
            block = dict(orig[word][fi])
            if fi in ("1", "2"):
                block.update(fill[word][fi])
            base = set(block["none"]["readout"])

            def hits(c):
                return len((set(block[c]["readout"]) - base) & target)

            row = {
                "frame": int(fi),
                "loo": hits("loo_residual"),
                "sham": hits("sham_residual"),
                "raw": hits("raw_residual"),
                "rand_max": max(hits(f"rand{n}") for n in range(N_RANDOM)),
            }
            rows.append(row)
            print(f"{word:9s} {fi:>5s} {row['loo']:4d} {row['sham']:5d} "
                  f"{row['raw']:4d} {row['rand_max']:9d}")
        summary[word] = {
            "rows": rows,
            "loo_nonzero": sum(r["loo"] > 0 for r in rows),
            "wins_vs_best_control": sum(
                r["loo"] > max(r["sham"], r["raw"], r["rand_max"])
                for r in rows),
        }
    total_cells = sum(len(s["rows"]) for s in summary.values())
    total_wins = sum(s["wins_vs_best_control"] for s in summary.values())
    print(f"\nfull-coverage cells: {total_cells}; LOO strict wins vs best "
          f"control: {total_wins}")
    (EL_OUT / "invert_controls_analysis.json").write_text(
        json.dumps(summary, indent=1))
    print(f"wrote {EL_OUT}/invert_controls_analysis.json")


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
