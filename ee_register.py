"""E-E: Register transplant — the causal form of the crime/vice finding.

Construct the shared 1930 register direction of the vice cluster: per layer,
rotate each vice word's vintage vector into web space (LOO Procrustes),
residualize against that word's OWN web vector (strip the era-shared part),
average across the cluster EXCLUDING the prompt word, then orthogonalize
against the prompt word's web vector. Inject into the web model on vice-word
prompts and count crime/moral-register vocabulary entering the readout.

Controls, construction-identical:
  generic  — same pipeline over 10 neutral 1930 nouns (generic-1930 flavor)
  sham     — same pipeline through the sham (permuted-fit) rotation
  rand x2  — random unit vectors ⊥ own

Dose-response on the register condition at ratios 0.08 / 0.15 / 0.25.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/ee_register_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

SEED = 1930
FIT_FRACTION = 0.75
DOSES = (0.08, 0.15, 0.25)
CTRL_RATIO = 0.15
GEN_TOKENS = 32

VICE = ["gambling", "gambler", "betting", "bet", "wager", "lottery",
        "odds", "luck"]
PROMPT_WORDS = ["gambling", "betting", "lottery", "wager", "bet"]
GENERIC_NOUNS = ["garden", "river", "mountain", "winter", "dinner", "letter",
                 "morning", "village", "harvest", "journey"]
FRAMES = [
    "He thought for a long while about the {}",
    "The newspaper printed a long article on the {}",
]
CRIME_TARGET = ["police", "immoral", "vice", "raid", "raided", "arrested",
                "arrest", "crime", "criminal", "criminals", "illegal",
                "unlawful", "sin", "wicked", "prison", "jail"]
MODERN_TARGET = ["casino", "casinos", "industry", "sports", "online",
                 "addiction", "apps", "slots"]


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

    vice = [w for w in VICE if w in index]
    generic = [w for w in GENERIC_NOUNS if w in index]
    print(f"vice resolved: {vice}")
    print(f"generic resolved: {generic}")
    exclude = {index[w] for w in vice + generic}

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

    payload = {"layers": layers, "vectors": {}, "diag": {}}
    rng = torch.Generator().manual_seed(7)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])

        def word_resid(w, rot):
            i = index[w]
            own_w = w_dict[i]
            r = F.normalize(v_dict[i] @ rot, dim=0)
            return F.normalize(r - (r @ own_w) * own_w, dim=0)

        generic_mean = F.normalize(
            torch.stack([word_resid(w, r_loo) for w in generic]).mean(0), dim=0
        )
        for p in PROMPT_WORDS:
            own = w_dict[index[p]]

            def against_own(vec):
                return F.normalize(vec - (vec @ own) * own, dim=0)

            reg = F.normalize(
                torch.stack([word_resid(w, r_loo)
                             for w in vice if w != p]).mean(0), dim=0)
            reg_sham = F.normalize(
                torch.stack([word_resid(w, r_sham)
                             for w in vice if w != p]).mean(0), dim=0)
            entry = {
                "register": against_own(reg).cpu(),
                "generic": against_own(generic_mean).cpu(),
                "sham": against_own(reg_sham).cpu(),
            }
            for n in range(2):
                rv = torch.randn(own.shape[0], generator=rng).to(dev)
                entry[f"rand{n}"] = against_own(F.normalize(rv, dim=0)).cpu()
            payload["vectors"].setdefault(p, {})[layer] = entry
            payload["diag"].setdefault(p, {})[layer] = {
                "cos_register_generic": float(
                    entry["register"].to(dev) @ entry["generic"].to(dev)),
            }
        if layer == layers[len(layers) // 2]:
            reg_full = F.normalize(
                torch.stack([word_resid(w, r_loo) for w in vice]).mean(0),
                dim=0)
            top = (w_dict @ reg_full).topk(15).indices.cpu()
            payload["register_nn_mid"] = [words[int(t)] for t in top]
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "register_vectors.pt")
    mid = layers[len(layers) // 2]
    print("cos(register, generic) @mid:",
          {p: round(payload['diag'][p][mid]['cos_register_generic'], 3)
           for p in PROMPT_WORDS})
    print("web-dict NN of full register vector @mid:",
          payload["register_nn_mid"])


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "register_vectors.pt", weights_only=False)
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
            for dose in DOSES:
                block[f"register@{dose}"] = episode(
                    rt, lm_head, prompt, vecs(word, "register"), dose,
                    gen_tokens=GEN_TOKENS)
            for cond in ("generic", "sham", "rand0", "rand1"):
                block[cond] = episode(rt, lm_head, prompt, vecs(word, cond),
                                      CTRL_RATIO, gen_tokens=GEN_TOKENS)
            for rec in block.values():
                rec["readout"] = sorted(rec["readout"])
            results[word][fi] = block
            print(f"{word:9s} frame{fi} done", flush=True)
    (OUT_DIR / "register_results.json").write_text(
        json.dumps(results, indent=1))
    print("wrote register_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "register_results.json").read_text())
    crime, modern = set(CRIME_TARGET), set(MODERN_TARGET)
    conds = ([f"register@{d}" for d in DOSES]
             + ["generic", "sham", "rand0", "rand1"])
    print(f"{'word':9s} {'fr':>2s} " + "".join(f"{c:>14s}" for c in conds))
    agg = {c: [] for c in conds}
    for word in PROMPT_WORDS:
        for fi in sorted(results[word], key=int):
            block = results[word][fi]
            base = set(block["none"]["readout"])
            row = []
            for c in conds:
                novel = set(block[c]["readout"]) - base
                ch = len(novel & crime)
                mh = len((base & modern) - set(block[c]["readout"]))
                agg[c].append((ch, mh))
                row.append(f"{ch}c/-{mh}m")
            print(f"{word:9s} {fi:>2s} " + "".join(f"{r:>14s}" for r in row))
    print("\naggregate (mean crime-hits, mean modern-words-suppressed):")
    for c in conds:
        ch = sum(a for a, _ in agg[c]) / len(agg[c])
        mh = sum(b for _, b in agg[c]) / len(agg[c])
        nz = sum(a > 0 for a, _ in agg[c])
        print(f"  {c:14s} crime {ch:5.2f} (nonzero {nz}/{len(agg[c])})  "
              f"modern-suppressed {mh:5.2f}")
    (OUT_DIR / "register_analysis.json").write_text(json.dumps(
        {c: agg[c] for c in conds}, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
