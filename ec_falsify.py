"""E-C falsification battery.

prep (no model load):
  F0  leave-words-out Procrustes (test words excluded from the fit split)
  F1  sham rotation (Procrustes on permuted correspondence)
  F2  raw vintage vector, no rotation
  F4  8 random unit vectors orthogonal to `own`, per word/layer
  F3s static diagnostic: nearest web-dictionary tokens to each LOO residual

run (web model):
  conditions per word: loo_residual, sham_residual, raw_residual,
  rand0..rand7, cross-word loo residuals (F3 specificity), at RATIO.

analyze:
  vintage-sense hits per condition against (a) hand sense sets and (b)
  model-derived sets = vintage E-B readout minus web baseline readout (F5,
  available for atomic and grid); empirical p of loo vs the random null.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ec_transplant import FRAME, SENSE_SETS, WORDS  # noqa: E402

OUT_DIR = BASE / "diachrony/artifacts/ec_falsify_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
EB_DIR = BASE / "diachrony/artifacts/eb_20260712"

SEED = 1930
FIT_FRACTION = 0.75
RATIO = 0.15
N_RANDOM = 8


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

    payload = {"layers": layers, "vectors": {}, "nn_diag": {}}
    rng = torch.Generator().manual_seed(7)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        for word in WORDS:
            i = index[word]
            own = w_dict[i]

            def resid(vec):
                return F.normalize(vec - (vec @ own) * own, dim=0)

            loo = resid(F.normalize(v_dict[i] @ r_loo, dim=0))
            sham = resid(F.normalize(v_dict[i] @ r_sham, dim=0))
            raw = resid(v_dict[i])
            rands = []
            for _ in range(N_RANDOM):
                rv = torch.randn(own.shape[0], generator=rng).to(dev)
                rands.append(resid(F.normalize(rv, dim=0)).cpu())
            payload["vectors"].setdefault(word, {})[layer] = {
                "loo_residual": loo.cpu(), "sham_residual": sham.cpu(),
                "raw_residual": raw.cpu(),
                **{f"rand{n}": rands[n] for n in range(N_RANDOM)},
            }
            top = (w_dict @ loo).topk(10).indices.cpu()
            payload["nn_diag"].setdefault(word, {})[layer] = [
                words[int(t)] for t in top
            ]
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "falsify_vectors.pt")
    for word in WORDS:
        mid = layers[len(layers) // 2]
        print(f"{word}: web-dict NN of loo_residual @L{mid}: "
              f"{payload['nn_diag'][word][mid]}")


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "falsify_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    results = {}
    for word in WORDS:
        prompt = FRAME.format(word)
        results[word] = {"none": episode(rt, lm_head, prompt, None, 0.0)}
        conditions = (["loo_residual", "sham_residual", "raw_residual"]
                      + [f"rand{n}" for n in range(N_RANDOM)])
        for condition in conditions:
            rec = episode(rt, lm_head, prompt, vecs(word, condition), RATIO)
            results[word][condition] = rec
            print(f"{word:9s} {condition:14s} KL={rec['kl_vs_base']:6.2f}",
                  flush=True)
        for donor in WORDS:
            if donor == word:
                continue
            rec = episode(rt, lm_head, prompt, vecs(donor, "loo_residual"),
                          RATIO)
            results[word][f"cross:{donor}"] = rec
            print(f"{word:9s} cross:{donor:9s} KL={rec['kl_vs_base']:6.2f}",
                  flush=True)
        for key, rec in results[word].items():
            rec["readout"] = sorted(rec["readout"])
    (OUT_DIR / "falsify_results.json").write_text(
        json.dumps(results, indent=1)
    )
    print("wrote falsify_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "falsify_results.json").read_text())

    # F5: model-derived vintage sense sets from E-B, where available.
    def eb_top_set(record, k=50):
        out = set()
        for frame in record:
            for layer_out in frame.values():
                for token in layer_out["tokens"][:k]:
                    w = token.strip()
                    if len(w) >= 3 and w.isascii() and w.isalpha():
                        out.add(w.lower())
        return out

    eb_v = json.loads((EB_DIR / "readouts_vintage.json").read_text())
    eb_w = json.loads((EB_DIR / "readouts_web.json").read_text())
    derived = {
        w: eb_top_set(eb_v[w]) - eb_top_set(eb_w[w])
        for w in WORDS if w in eb_v and w in eb_w
    }

    def score(word, rec, target):
        base = set(results[word]["none"]["readout"])
        return len((set(rec["readout"]) - base) & target)

    print(f"{'word':9s} {'target':8s} {'loo':>4s} {'sham':>5s} {'raw':>4s} "
          f"{'rand max(mean)':>15s} {'p_emp':>6s}")
    table = {}
    for word in WORDS:
        targets = {"hand": set(SENSE_SETS[word]["vintage"])}
        if word in derived:
            targets["derived"] = derived[word]
        for tname, target in targets.items():
            loo = score(word, results[word]["loo_residual"], target)
            sham = score(word, results[word]["sham_residual"], target)
            raw = score(word, results[word]["raw_residual"], target)
            nulls = [score(word, results[word][f"rand{n}"], target)
                     for n in range(N_RANDOM)]
            p = (1 + sum(n >= loo for n in nulls)) / (1 + len(nulls))
            table[f"{word}/{tname}"] = {
                "loo": loo, "sham": sham, "raw": raw, "nulls": nulls,
                "p_emp": round(p, 3),
            }
            print(f"{word:9s} {tname:8s} {loo:4d} {sham:5d} {raw:4d} "
                  f"{max(nulls):7d}({sum(nulls)/len(nulls):4.1f}) "
                  f"{p:6.3f}")

    print("\nF3 specificity: rows = prompt word, cols = donor residual; "
          "cell = donor's vintage-sense hits (hand sets) in readout")
    header = "          " + "".join(f"{d:>10s}" for d in WORDS)
    print(header)
    for word in WORDS:
        cells = []
        for donor in WORDS:
            key = "loo_residual" if donor == word else f"cross:{donor}"
            cells.append(score(word, results[word][key],
                               set(SENSE_SETS[donor]["vintage"])))
        print(f"{word:10s}" + "".join(f"{c:10d}" for c in cells))
    (OUT_DIR / "falsify_analysis.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
