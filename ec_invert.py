"""E-C inversion: transplant web senses INTO the 1930 model.

The Procrustes map is orthogonal, so web->vintage transport is R^T. Same
battery shape as ec_falsify, receiver = talkie-1930-13b-base with its own
lens: LOO rotated residual (web vector into vintage space, orthogonal to the
vintage model's own vector), sham-rotation residual, raw (unrotated) web
vector residual, 4 random ⊥-own draws. Three frames. Targets = web sense
sets, restricted to words reachable as single tokens in the vintage vocab.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ec_transplant import SENSE_SETS, WORDS  # noqa: E402

OUT_DIR = BASE / "diachrony/artifacts/ec_invert_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

SEED = 1930
FIT_FRACTION = 0.75
RATIO = 0.15
N_RANDOM = 4
GEN_TOKENS = 40
FRAMES = [
    "He thought for a long while about the {}",
    "The newspaper printed a long article on the {}",
    "They argued all evening about the {}",
]


def prep() -> None:
    from ea_dictionary_geometry import (
        VINTAGE_SNAP, WEB_SNAP, clean_word_tokens, load_jacobians,
        load_unembedding, procrustes,
    )

    dev = "cuda"
    vv = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    wv = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vv) & set(wv))
    words = [t.decode("utf-8", "replace").strip() for t in shared]
    index = {w: i for i, w in enumerate(words)}
    test_idx = {index[w] for w in WORDS}

    vintage_words = {t.decode("utf-8", "replace").strip() for t in vv}
    reachable = {
        w: sorted(set(SENSE_SETS[w]["web"]) & vintage_words) for w in WORDS
    }
    print("reachable web-sense targets in vintage vocab:")
    for w in WORDS:
        dropped = sorted(set(SENSE_SETS[w]["web"]) - set(reachable[w]))
        print(f"  {w}: {reachable[w]}  (dropped: {dropped})")

    vid = torch.tensor([vv[t] for t in shared])
    wid = torch.tensor([wv[t] for t in shared])
    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(dev)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(dev)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    layers = sorted(j_v)

    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(shared), generator=gen)
    fit = [int(i) for i in perm[: int(len(shared) * FIT_FRACTION)]
           if int(i) not in test_idx]
    fit_t = torch.tensor(fit, device=dev)
    sham_perm = torch.randperm(len(fit), generator=torch.Generator().manual_seed(11))
    sham_t = torch.tensor([fit[int(i)] for i in sham_perm], device=dev)

    payload = {"layers": layers, "vectors": {}, "nn_diag": {},
               "reachable": reachable}
    rng = torch.Generator().manual_seed(7)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        for word in WORDS:
            i = index[word]
            own = v_dict[i]

            def resid(vec):
                return F.normalize(vec - (vec @ own) * own, dim=0)

            loo = resid(F.normalize(w_dict[i] @ r_loo.T, dim=0))
            sham = resid(F.normalize(w_dict[i] @ r_sham.T, dim=0))
            raw = resid(w_dict[i])
            rands = []
            for _ in range(N_RANDOM):
                rv = torch.randn(own.shape[0], generator=rng).to(dev)
                rands.append(resid(F.normalize(rv, dim=0)).cpu())
            payload["vectors"].setdefault(word, {})[layer] = {
                "loo_residual": loo.cpu(), "sham_residual": sham.cpu(),
                "raw_residual": raw.cpu(),
                **{f"rand{n}": rands[n] for n in range(N_RANDOM)},
            }
            top = (v_dict @ loo).topk(10).indices.cpu()
            payload["nn_diag"].setdefault(word, {})[layer] = [
                words[int(t)] for t in top
            ]
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "invert_vectors.pt")
    mid = layers[len(layers) // 2]
    for word in WORDS:
        print(f"{word}: vintage-dict NN of web loo_residual @L{mid}: "
              f"{payload['nn_diag'][word][mid]}")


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
        for fi, frame in enumerate(FRAMES):
            prompt = frame.format(word)
            block = {"none": episode(rt, lm_head, prompt, None, 0.0,
                                     gen_tokens=GEN_TOKENS)}
            for cond in ("loo_residual", "sham_residual"):
                block[cond] = episode(rt, lm_head, prompt, vecs(word, cond),
                                      RATIO, gen_tokens=GEN_TOKENS)
            if fi == 0:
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
            print(f"{word:9s} frame{fi} done", flush=True)
    (OUT_DIR / "invert_results.json").write_text(json.dumps(results, indent=1))
    print("wrote invert_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "invert_results.json").read_text())
    payload = torch.load(OUT_DIR / "invert_vectors.pt", weights_only=False)
    reachable = payload["reachable"]

    print(f"{'word':9s} {'frame':>5s} {'loo':>4s} {'sham':>5s} "
          f"{'raw':>4s} {'rand max':>9s}")
    summary = {}
    for word in WORDS:
        target = set(reachable[word])
        rows = []
        for fi in sorted(results[word], key=int):
            block = results[word][fi]
            base = set(block["none"]["readout"])

            def hits(c):
                return (len((set(block[c]["readout"]) - base) & target)
                        if c in block else None)

            row = {c: hits(c) for c in
                   ("loo_residual", "sham_residual", "raw_residual")}
            nulls = [hits(f"rand{n}") for n in range(N_RANDOM)
                     if f"rand{n}" in block]
            row["rand_max"] = max(nulls) if nulls else None
            rows.append(row)
            print(f"{word:9s} {fi:>5s} {row['loo_residual']:4d} "
                  f"{row['sham_residual']:5d} "
                  f"{row['raw_residual'] if row['raw_residual'] is not None else '-':>4} "
                  f"{row['rand_max'] if row['rand_max'] is not None else '-':>9}")
        summary[word] = rows
    (OUT_DIR / "invert_analysis.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
