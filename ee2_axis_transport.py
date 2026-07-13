"""E-E2: Does an anchor-defined register axis survive transport?

Vintage crime axis per layer (mean crime-anchor dictionary vector minus mean
neutral-reference vector, in vintage steering space), rotated into web space
by LOO Procrustes (fit excludes anchors, references, scoring targets, and
prompt words). Injected into the web model on vice-word prompts.

Scoring targets are DISJOINT from the axis anchors, so hits mean the axis
generalizes to register vocabulary it was not built from.

Conditions: transported vintage axis, sham-rotation transport, the web
model's own native crime axis (positive control: is axis injection able to
induce disjoint register vocabulary at all?), 2 random draws. All ⊥ own.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/ee2_axis_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

SEED = 1930
FIT_FRACTION = 0.75
RATIO = 0.15
GEN_TOKENS = 32

AXIS_ANCHORS = ["crime", "criminal", "criminals", "police", "theft", "thief",
                "murder", "murderer", "robbery", "burglar"]
NEUTRAL_REF = ["table", "window", "street", "paper", "letter", "garden",
               "river", "morning", "cloth", "wood"]
SCORE_TARGET = ["raid", "raided", "arrested", "arrest", "immoral", "vice",
                "unlawful", "wicked", "sin", "prison", "jail", "illegal",
                "guilty", "convicted"]
PROMPT_WORDS = ["gambling", "betting", "lottery", "wager", "bet"]
FRAMES = [
    "He thought for a long while about the {}",
    "The newspaper printed a long article on the {}",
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

    anchors = [w for w in AXIS_ANCHORS if w in index]
    refs = [w for w in NEUTRAL_REF if w in index]
    print(f"anchors resolved {len(anchors)}, refs {len(refs)}")
    exclude = {index[w] for w in anchors + refs + PROMPT_WORDS
               + [t for t in SCORE_TARGET if t in index]}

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
           if int(i) not in exclude]
    fit_t = torch.tensor(fit, device=dev)
    sham_perm = torch.randperm(len(fit), generator=torch.Generator().manual_seed(11))
    sham_t = torch.tensor([fit[int(i)] for i in sham_perm], device=dev)

    a_idx = torch.tensor([index[w] for w in anchors], device=dev)
    r_idx = torch.tensor([index[w] for w in refs], device=dev)

    payload = {"layers": layers, "vectors": {}}
    rng = torch.Generator().manual_seed(7)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        axis_v = F.normalize(v_dict[a_idx].mean(0) - v_dict[r_idx].mean(0), dim=0)
        axis_w = F.normalize(w_dict[a_idx].mean(0) - w_dict[r_idx].mean(0), dim=0)
        transported = F.normalize(axis_v @ r_loo, dim=0)
        sham_t_axis = F.normalize(axis_v @ r_sham, dim=0)
        if layer == layers[len(layers) // 2]:
            top = (w_dict @ transported).topk(12).indices.cpu()
            print("web NN of transported vintage crime axis @mid:",
                  [words[int(t)] for t in top])
            print("cos(transported, web-native) @mid:",
                  round(float(transported @ axis_w), 3))
        for p in PROMPT_WORDS:
            own = w_dict[index[p]]

            def against_own(vec):
                return F.normalize(vec - (vec @ own) * own, dim=0)

            entry = {
                "transported": against_own(transported).cpu(),
                "sham": against_own(sham_t_axis).cpu(),
                "webnative": against_own(axis_w).cpu(),
            }
            for n in range(2):
                rv = torch.randn(own.shape[0], generator=rng).to(dev)
                entry[f"rand{n}"] = against_own(F.normalize(rv, dim=0)).cpu()
            payload["vectors"].setdefault(p, {})[layer] = entry
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "axis_vectors.pt")
    print("prep done")


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "axis_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    results = {}
    for word in PROMPT_WORDS:
        results[word] = {}
        for fi, frame in enumerate(FRAMES):
            prompt = frame.format(word)
            block = {"none": episode(rt, lm_head, prompt, None, 0.0,
                                     gen_tokens=GEN_TOKENS)}
            for cond in ("transported", "sham", "webnative", "rand0", "rand1"):
                block[cond] = episode(rt, lm_head, prompt, vecs(word, cond),
                                      RATIO, gen_tokens=GEN_TOKENS)
            for rec in block.values():
                rec["readout"] = sorted(rec["readout"])
            results[word][fi] = block
            print(f"{word:9s} frame{fi} done", flush=True)
    (OUT_DIR / "axis_results.json").write_text(json.dumps(results, indent=1))
    print("wrote axis_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "axis_results.json").read_text())
    target = set(SCORE_TARGET)
    conds = ("transported", "sham", "webnative", "rand0", "rand1")
    print(f"{'word':9s} {'fr':>2s} " + "".join(f"{c:>12s}" for c in conds))
    agg = {c: [] for c in conds}
    hits_detail = {}
    for word in PROMPT_WORDS:
        for fi in sorted(results[word], key=int):
            block = results[word][fi]
            base = set(block["none"]["readout"])
            row = []
            for c in conds:
                novel = (set(block[c]["readout"]) - base) & target
                agg[c].append(len(novel))
                row.append(len(novel))
                if novel and c in ("transported", "webnative"):
                    hits_detail[f"{word}/f{fi}/{c}"] = sorted(novel)
            print(f"{word:9s} {fi:>2s} " + "".join(f"{r:12d}" for r in row))
    print("\naggregate mean (nonzero cells):")
    for c in conds:
        m = sum(agg[c]) / len(agg[c])
        nz = sum(v > 0 for v in agg[c])
        print(f"  {c:12s} {m:5.2f} ({nz}/{len(agg[c])})")
    print("\nhit details:", json.dumps(hits_detail, indent=1))
    (OUT_DIR / "axis_analysis.json").write_text(
        json.dumps({"agg": agg, "hits": hits_detail}, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
