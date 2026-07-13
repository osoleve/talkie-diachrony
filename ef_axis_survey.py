"""E-F: Axis stability survey — is register/domain axis congruence general?

For each axis: anchors define the direction (minus neutral refs, or minus the
opposite pole for bipolar axes) in each model's own steering space. The
vintage axis is transported by LOO Procrustes (fit excludes every anchor,
ref, target, and prompt word across ALL axes). Injection into NEUTRAL
contexts; scoring targets are disjoint from anchors.

Per axis: static cos(transported, web-native) per layer, and behavioral
novel-hit counts for transported / sham / web-native, with shared unsteered
baselines and 2 global random draws per context.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/ef_axes_20260712"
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

AXES = {
    "crime": {
        "anchors": ["crime", "criminal", "criminals", "police", "theft",
                    "thief", "murder", "murderer", "robbery", "burglar"],
        "targets": ["raid", "raided", "arrested", "arrest", "immoral", "vice",
                    "unlawful", "wicked", "sin", "prison", "jail", "illegal",
                    "guilty", "convicted"],
    },
    "religion": {
        "anchors": ["church", "God", "prayer", "holy", "priest", "bishop",
                    "faith", "worship"],
        "targets": ["sermon", "clergy", "sacred", "divine", "parish",
                    "chapel", "congregation", "pious", "devout", "scripture"],
    },
    "medicine": {
        "anchors": ["disease", "doctor", "fever", "medicine", "physician",
                    "illness", "sick", "hospital"],
        "targets": ["patient", "remedy", "epidemic", "symptoms", "cure",
                    "nurse", "surgeon", "clinic", "diagnosis", "treatment"],
    },
    "commerce": {
        "anchors": ["money", "price", "bank", "trade", "merchant", "market",
                    "profit", "business"],
        "targets": ["wages", "debt", "goods", "commerce", "payment",
                    "purchase", "seller", "buyer", "bargain", "invoice"],
    },
    "war": {
        "anchors": ["war", "army", "battle", "soldier", "military", "enemy"],
        "targets": ["troops", "regiment", "victory", "defeat", "siege",
                    "artillery", "infantry", "campaign", "fortress",
                    "weapons"],
    },
    "science": {
        "anchors": ["science", "scientific", "experiment", "laboratory",
                    "chemistry", "physics"],
        "targets": ["apparatus", "research", "theory", "hypothesis",
                    "observation", "microscope", "specimen", "analysis",
                    "discovery", "invention"],
    },
    "nature": {
        "anchors": ["forest", "river", "mountain", "meadow", "valley",
                    "ocean"],
        "targets": ["stream", "woods", "hills", "prairie", "grove", "cliffs",
                    "marsh", "lake", "shore", "fields"],
    },
    "gender_fem": {
        "anchors": ["woman", "women", "lady", "mother", "sister", "daughter",
                    "wife", "queen"],
        "contrast": ["man", "men", "gentleman", "father", "brother", "son",
                     "husband", "king"],
        "targets": ["girl", "aunt", "widow", "actress", "duchess", "maid",
                    "bride", "nun", "governess", "niece"],
    },
}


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

    resolved = {}
    exclude = set()
    for name, spec in AXES.items():
        r = {k: [w for w in spec.get(k, []) if w in index]
             for k in ("anchors", "contrast", "targets")}
        resolved[name] = r
        for k in r.values():
            exclude.update(index[w] for w in k)
        print(f"{name}: anchors {len(r['anchors'])}, "
              f"contrast {len(r['contrast'])}, targets {len(r['targets'])}")
        assert len(r["anchors"]) >= 6 and len(r["targets"]) >= 8, name
    refs = [w for w in NEUTRAL_REF if w in index]
    exclude.update(index[w] for w in refs + PROMPT_WORDS)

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

    payload = {"layers": layers, "axes": {}, "cos": {}, "resolved": resolved}
    rng = torch.Generator().manual_seed(7)
    payload["rand"] = {}
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        ref_idx = torch.tensor([index[w] for w in refs], device=dev)
        for name in AXES:
            r = resolved[name]
            a_idx = torch.tensor([index[w] for w in r["anchors"]], device=dev)
            if r["contrast"]:
                c_idx = torch.tensor([index[w] for w in r["contrast"]],
                                     device=dev)
            else:
                c_idx = ref_idx
            axis_v = F.normalize(
                v_dict[a_idx].mean(0) - v_dict[c_idx].mean(0), dim=0)
            axis_w = F.normalize(
                w_dict[a_idx].mean(0) - w_dict[c_idx].mean(0), dim=0)
            transported = F.normalize(axis_v @ r_loo, dim=0)
            sham_ax = F.normalize(axis_v @ r_sham, dim=0)
            payload["axes"].setdefault(name, {})[layer] = {
                "transported": transported.cpu(), "sham": sham_ax.cpu(),
                "webnative": axis_w.cpu(),
            }
            payload["cos"].setdefault(name, {})[layer] = float(
                transported @ axis_w)
        for n in range(2):
            rv = torch.randn(w_dict.shape[1], generator=rng).to(dev)
            payload["rand"].setdefault(layer, {})[f"rand{n}"] = F.normalize(
                rv, dim=0).cpu()
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "axis_survey_vectors.pt")
    mid = layers[len(layers) // 2]
    print("\ncos(transported, webnative) @mid:")
    for name in AXES:
        print(f"  {name:11s} {payload['cos'][name][mid]:.3f}")


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    from ec_common import episode

    payload = torch.load(OUT_DIR / "axis_survey_vectors.pt",
                         weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)

    contexts = [(w, f) for w in PROMPT_WORDS for f in range(len(FRAMES))]
    results = {"shared": {}}
    for w, f in contexts:
        key = f"{w}/f{f}"
        prompt = FRAMES[f].format(w)
        block = {"none": episode(rt, lm_head, prompt, None, 0.0,
                                 gen_tokens=GEN_TOKENS)}
        for n in range(2):
            inj = {l: payload["rand"][l][f"rand{n}"] for l in layers}
            block[f"rand{n}"] = episode(rt, lm_head, prompt, inj, RATIO,
                                        gen_tokens=GEN_TOKENS)
        for rec in block.values():
            rec["readout"] = sorted(rec["readout"])
        results["shared"][key] = block
        print(f"shared {key} done", flush=True)

    for name in AXES:
        results[name] = {}
        for w, f in contexts:
            key = f"{w}/f{f}"
            prompt = FRAMES[f].format(w)
            block = {}
            for cond in ("transported", "sham", "webnative"):
                inj = {l: payload["axes"][name][l][cond] for l in layers}
                block[cond] = episode(rt, lm_head, prompt, inj, RATIO,
                                      gen_tokens=GEN_TOKENS)
                block[cond]["readout"] = sorted(block[cond]["readout"])
            results[name][key] = block
        print(f"{name} done", flush=True)
    (OUT_DIR / "axis_survey_results.json").write_text(
        json.dumps(results, indent=1))
    print("wrote axis_survey_results.json")


def analyze() -> None:
    results = json.loads((OUT_DIR / "axis_survey_results.json").read_text())
    payload = torch.load(OUT_DIR / "axis_survey_vectors.pt",
                         weights_only=False)
    layers = payload["layers"]
    mid = layers[len(layers) // 2]

    print(f"{'axis':11s} {'cos@mid':>8s} {'transp':>7s} {'native':>7s} "
          f"{'sham':>5s} {'rand':>5s} {'fidelity':>9s}")
    table = {}
    for name in AXES:
        target = set(payload["resolved"][name]["targets"])
        t_hits, n_hits, s_hits, r_hits = [], [], [], []
        for key, shared_block in results["shared"].items():
            base = set(shared_block["none"]["readout"])
            block = results[name][key]

            def hits(readout):
                return len((set(readout) - base) & target)

            t_hits.append(hits(block["transported"]["readout"]))
            n_hits.append(hits(block["webnative"]["readout"]))
            s_hits.append(hits(block["sham"]["readout"]))
            r_hits.append(max(hits(shared_block["rand0"]["readout"]),
                              hits(shared_block["rand1"]["readout"])))
        tm = sum(t_hits) / len(t_hits)
        nm = sum(n_hits) / len(n_hits)
        fid = tm / nm if nm else float("nan")
        table[name] = {
            "cos_mid": round(payload["cos"][name][mid], 3),
            "cos_mean": round(sum(payload["cos"][name].values())
                              / len(layers), 3),
            "transported": t_hits, "webnative": n_hits,
            "sham": s_hits, "rand_max": r_hits,
            "fidelity": round(fid, 3) if nm else None,
        }
        print(f"{name:11s} {table[name]['cos_mid']:8.3f} {tm:7.2f} "
              f"{nm:7.2f} {sum(s_hits)/len(s_hits):5.2f} "
              f"{sum(r_hits)/len(r_hits):5.2f} "
              f"{fid if nm else float('nan'):9.3f}")
    (OUT_DIR / "axis_survey_analysis.json").write_text(
        json.dumps(table, indent=1))


if __name__ == "__main__":
    {"prep": prep, "run": run, "analyze": analyze}[sys.argv[1]]()
