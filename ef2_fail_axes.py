"""E-F2: Designed-to-fail axes — can the method detect a non-conserved axis?

D1 "tech-media": anchored on E-A's most-drifted words. On the web these form
a coherent domain; in 1930 they are scattered unrelated senses. Prediction:
low cos(transported, native), behavioral fidelity ~0 against modern tech
targets, while the web-native axis (positive control) works.

D2 "scattered-stable" (static only): unrelated LOW-drift anchors. Prediction:
cos in the normal ~0.75 band despite domain incoherence — demonstrating D1's
failure is caused by anchor drift, not anchor incoherence.

D3 "communication-stable" (static only): the same conceptual domain as D1
anchored on era-stable communication words. Prediction: normal-band cos.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/ef2_fail_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

SEED = 1930
FIT_FRACTION = 0.75
RATIO = 0.15
GEN_TOKENS = 24

NEUTRAL_REF = ["table", "window", "street", "paper", "letter", "cloth",
               "wood", "bridge", "door", "floor"]
PROMPT_WORDS = ["evening", "town"]
FRAMES = [
    "He thought for a long while about the {}",
    "The newspaper printed a long article on the {}",
]

D1_ANCHORS = ["media", "network", "script", "menu", "host", "profile",
              "spectrum", "chat"]
# Modern tech register, disjoint from anchors; readout-reachability is
# checked against the WEB tokenizer in prep.
D1_TARGETS = ["internet", "website", "digital", "software", "online",
              "streaming", "browser", "download", "computer", "video",
              "platform", "channel"]
D2_ANCHORS = ["garden", "doctor", "river", "winter", "dinner", "mountain",
              "horse", "harvest"]
D3_ANCHORS = ["message", "messages", "letters", "speech", "conversation",
              "news", "telegraph", "correspondence"]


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

    web_words = {t.decode("utf-8", "replace").strip() for t in wv}
    reachable = sorted(set(D1_TARGETS) & web_words)
    print(f"D1 targets reachable in web vocab: {reachable} "
          f"(dropped {sorted(set(D1_TARGETS) - set(reachable))})")

    axes = {"d1_tech": D1_ANCHORS, "d2_scattered": D2_ANCHORS,
            "d3_comm": D3_ANCHORS}
    resolved = {}
    exclude = set()
    for name, anchors in axes.items():
        resolved[name] = [w for w in anchors if w in index]
        print(f"{name}: {len(resolved[name])} anchors resolved "
              f"{resolved[name]}")
        assert len(resolved[name]) >= 6, name
        exclude.update(index[w] for w in resolved[name])
    refs = [w for w in NEUTRAL_REF if w in index]
    exclude.update(index[w] for w in refs + PROMPT_WORDS)
    exclude.update(index[w] for w in reachable if w in index)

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

    payload = {"layers": layers, "axes": {}, "cos": {},
               "d1_targets": reachable}
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        ref_idx = torch.tensor([index[w] for w in refs], device=dev)
        for name in axes:
            a_idx = torch.tensor([index[w] for w in resolved[name]],
                                 device=dev)
            axis_v = F.normalize(
                v_dict[a_idx].mean(0) - v_dict[ref_idx].mean(0), dim=0)
            axis_w = F.normalize(
                w_dict[a_idx].mean(0) - w_dict[ref_idx].mean(0), dim=0)
            transported = F.normalize(axis_v @ r_loo, dim=0)
            payload["axes"].setdefault(name, {})[layer] = {
                "transported": transported.cpu(),
                "sham": F.normalize(axis_v @ r_sham, dim=0).cpu(),
                "webnative": axis_w.cpu(),
            }
            payload["cos"].setdefault(name, {})[layer] = float(
                transported @ axis_w)
        if layer == layers[len(layers) // 2]:
            t = payload["axes"]["d1_tech"][layer]["transported"].to(dev)
            n = payload["axes"]["d1_tech"][layer]["webnative"].to(dev)
            print("d1 transported NN:",
                  [words[int(i)] for i in (w_dict @ t).topk(12).indices])
            print("d1 webnative  NN:",
                  [words[int(i)] for i in (w_dict @ n).topk(12).indices])
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "fail_axes_vectors.pt")
    mid = layers[len(layers) // 2]
    print("\ncos(transported, webnative) @mid  [E-F stable band: 0.69-0.79]:")
    for name in axes:
        print(f"  {name:13s} {payload['cos'][name][mid]:.3f}")


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "fail_axes_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    results = {}
    for w in PROMPT_WORDS:
        for f, frame in enumerate(FRAMES):
            key = f"{w}/f{f}"
            prompt = frame.format(w)
            block = {"none": episode(rt, lm_head, prompt, None, 0.0,
                                     gen_tokens=GEN_TOKENS)}
            for cond in ("transported", "sham", "webnative"):
                inj = {l: payload["axes"]["d1_tech"][l][cond] for l in layers}
                block[cond] = episode(rt, lm_head, prompt, inj, RATIO,
                                      gen_tokens=GEN_TOKENS)
            for rec in block.values():
                rec["readout"] = sorted(rec["readout"])
            results[key] = block
            print(f"{key} done", flush=True)
    (OUT_DIR / "fail_axes_results.json").write_text(
        json.dumps(results, indent=1))
    print("wrote fail_axes_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "fail_axes_results.json").read_text())
    payload = torch.load(OUT_DIR / "fail_axes_vectors.pt", weights_only=False)
    target = set(payload["d1_targets"])
    print("D1 tech-media axis, novel tech-target hits per context:")
    print(f"{'context':12s} {'transported':>12s} {'sham':>6s} "
          f"{'webnative':>10s}")
    agg = {c: [] for c in ("transported", "sham", "webnative")}
    novel_words = {c: set() for c in ("transported", "webnative")}
    for key, block in results.items():
        base = set(block["none"]["readout"])
        row = []
        for c in ("transported", "sham", "webnative"):
            novel = (set(block[c]["readout"]) - base)
            hits = len(novel & target)
            agg[c].append(hits)
            row.append(hits)
            if c in novel_words:
                novel_words[c].update(novel & target)
        print(f"{key:12s} {row[0]:12d} {row[1]:6d} {row[2]:10d}")
    for c in agg:
        print(f"  {c:12s} mean {sum(agg[c])/len(agg[c]):.2f}")
    print("tech words surfaced — transported:",
          sorted(novel_words['transported']),
          "| webnative:", sorted(novel_words['webnative']))
    print("\nsample transported generation (evening/f0):",
          results["evening/f0"]["transported"]["text"][:140].replace("\n", " "))
    print("sample webnative generation (evening/f0):",
          results["evening/f0"]["webnative"]["text"][:140].replace("\n", " "))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
