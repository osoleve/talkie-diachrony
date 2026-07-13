"""E-L: matched-effective-dose controls for the E-C forward transplant.

Codex review P1: equal residual-space norm is not equal effective dose — the
LOO residual lands next-token KL ~1.3 at ratio 0.15 while random ⊥-own draws
land ~0.06, so "big perturbations surface era vocabulary" survives as a causal
alternative (acute for atomic: LOO KL 5x sham, 45x random).

Fix: for every (word, frame), bisect each control's injection ratio until its
next-token KL matches that frame's LOO KL at ratio 0.15 (from the E-C frames
run), then score everything in (KL, score) space:

  - LOO residual traced at doses 0.05/0.08/0.15/0.30 (dose-response curve)
  - sham / raw / 2 random controls at their matched dose
  - scores: novel hand-target readout hits (comparable to E-C) PLUS continuous
    target log-mass (logsumexp of target-token log-probs in the band-layer
    J-lens readout distributions and the next-token distribution), baseline-
    subtracted in analyze; token/char-level fluency diagnostics.

Dose matching uses prefill-only forwards (~1 forward per probe); only the
final matched point gets a full readout+generation episode.

Entropy confound (seen in smoke): a large perturbation flattens the readout
distribution, mechanically raising the log-mass of ANY small token set. So
every episode also records the log-mass of a fixed 64-token random reference
set of word-like tokens and per-layer readout entropy; the specificity score
is d(target mass) - d(reference mass), which cancels diffuse flattening.

Prediction if the transplant is mechanistic: at matched KL the transported
residual shows higher target-specific mass than all controls. If controls
catch up at matched dose, E-C deflates to a perturbation-size artifact.

Modes: smoke (1 word x 2 frames) | run | analyze. Reuses falsify_vectors.pt.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ec_common import forward_inject  # noqa: E402
from ec_frames import FRAMES  # noqa: E402
from ec_transplant import SENSE_SETS, WORDS  # noqa: E402

VEC_PATH = BASE / "diachrony/artifacts/ec_falsify_20260712/falsify_vectors.pt"
KL_PATH = BASE / "diachrony/artifacts/ec_frames_20260712/frames_results.json"
OUT_DIR = BASE / "diachrony/artifacts/el_matched_20260713"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

LOO_DOSES = (0.05, 0.08, 0.15, 0.30)
GEN_TOKENS = 24
N_REF = 64
REF_SEED = 424242
KL_TOL = 0.10          # relative tolerance on matched KL
MAX_BISECT = 10
RATIO_CAP = 1.5        # far into the degeneracy regime; saturation = finding


def single_token_ids(tokenizer, target_words) -> list[int]:
    """Web-vocab single-token ids for the target words (bare/space/cap)."""
    ids = set()
    for w in target_words:
        for s in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(s)
            if len(toks) == 1:
                ids.add(int(toks[0]))
    return sorted(ids)


def kl_from_base(logits, base_logits) -> float:
    return float(F.kl_div(
        F.log_softmax(logits[0], -1),
        F.log_softmax(base_logits[0], -1),
        log_target=True, reduction="sum",
    ))


@torch.inference_mode()
def probe_kl(model, ids, base_logits, inject, ratio) -> float:
    logits, _, _ = forward_inject(model, ids, inject=inject, ratio=ratio)
    return kl_from_base(logits, base_logits)


def match_dose(model, ids, base_logits, inject, target_kl):
    """Bisect (log-space) the injection ratio to hit target_kl within KL_TOL."""
    lo, hi = 1e-3, 0.15
    k_hi = probe_kl(model, ids, base_logits, inject, hi)
    n = 1
    while k_hi < target_kl and hi < RATIO_CAP:
        hi = min(hi * 1.8, RATIO_CAP)
        k_hi = probe_kl(model, ids, base_logits, inject, hi)
        n += 1
    if k_hi < target_kl:
        return hi, k_hi, "saturated", n
    best_r, best_k = hi, k_hi
    for _ in range(MAX_BISECT):
        mid = math.sqrt(lo * hi)
        k = probe_kl(model, ids, base_logits, inject, mid)
        n += 1
        if abs(k - target_kl) < abs(best_k - target_kl):
            best_r, best_k = mid, k
        if abs(k - target_kl) / target_kl <= KL_TOL:
            return mid, k, "matched", n
        if k < target_kl:
            lo = mid
        else:
            hi = mid
    return best_r, best_k, "tol_miss", n


@torch.inference_mode()
def episode_scored(rt, lm_head, ids, base_logits, inject, ratio, target_ids,
                   ref_ids, gen_tokens=GEN_TOKENS):
    """episode() plus continuous target/reference log-mass and entropy."""
    model = rt.native_model
    logits, cache, acts = forward_inject(
        model, ids, inject=inject, ratio=ratio, record_layers=rt.layers)
    tid = torch.tensor(target_ids, device=logits.device)
    rid = torch.tensor(ref_ids, device=logits.device)
    readout = set()
    per_layer_mass, per_layer_ref, per_layer_ent = [], [], []
    for layer in rt.layers:
        t = acts[layer][0] @ rt._jacobians[layer].T
        nrm = F.rms_norm(t, (t.shape[-1],))
        lg = F.linear(nrm.to(lm_head.dtype), lm_head).float()
        lp = F.log_softmax(lg, -1)
        per_layer_mass.append(float(torch.logsumexp(lp[tid], 0)))
        per_layer_ref.append(float(torch.logsumexp(lp[rid], 0)))
        per_layer_ent.append(float(-(lp.exp() * lp).sum()))
        for i in lg.topk(100).indices:
            readout.add(rt.tokenizer.decode([int(i)]).strip().lower())
    lp_next = F.log_softmax(logits[0], -1)
    rec = {
        "ratio": ratio,
        "readout": sorted(readout),
        "readout_target_logmass": per_layer_mass,
        "readout_ref_logmass": per_layer_ref,
        "readout_entropy": per_layer_ent,
        "next_target_logmass": float(torch.logsumexp(lp_next[tid], 0)),
        "next_ref_logmass": float(torch.logsumexp(lp_next[rid], 0)),
    }
    if inject:
        rec["kl_vs_base"] = kl_from_base(logits, base_logits)
    out_ids, cur = [], logits
    for _ in range(gen_tokens):
        nxt = int(cur.argmax(-1)[0])
        if nxt in rt.eos_token_ids:
            break
        out_ids.append(nxt)
        tok = torch.tensor([[nxt]], device=rt.device)
        cur, cache, _ = forward_inject(model, tok, cache, inject=inject,
                                       ratio=ratio)
    rec["text"] = rt.tokenizer.decode(out_ids)
    rec["gen_ids"] = out_ids
    return rec


def reference_ids(exclude: set[int]) -> list[int]:
    """Fixed random reference set of word-like web-vocab token ids."""
    from ea_dictionary_geometry import WEB_SNAP, clean_word_tokens

    vocab = clean_word_tokens(WEB_SNAP / "vocab.txt")
    pool = sorted(
        tid for tok, tid in vocab.items()
        if tid not in exclude
        and (w := tok.decode("utf-8", "replace").strip()).isalpha()
        and w.islower() and len(w) >= 4
    )
    gen = torch.Generator().manual_seed(REF_SEED)
    pick = torch.randperm(len(pool), generator=gen)[:N_REF]
    return sorted(pool[int(i)] for i in pick)


def run(words, frames) -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    payload = torch.load(VEC_PATH, weights_only=False)
    layers = payload["layers"]
    kl_targets = json.loads(KL_PATH.read_text())
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    model = rt.native_model

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    all_targets = {
        i for w in WORDS for era in ("vintage", "web")
        for i in single_token_ids(rt.tokenizer, SENSE_SETS[w][era])
    }
    ref_ids = reference_ids(all_targets)
    results = {"ref_ids": ref_ids}
    for word in words:
        target_ids = single_token_ids(rt.tokenizer, SENSE_SETS[word]["vintage"])
        results[word] = {"n_target_ids": len(target_ids), "frames": {}}
        for fi, frame in enumerate(frames):
            prompt = frame.format(word)
            ids = rt.encode_prompt(prompt)
            with torch.inference_mode():
                base_logits, _, _ = forward_inject(model, ids)
            target_kl = kl_targets[word][str(fi)]["loo_residual"]["kl_vs_base"]
            block = {"target_kl": target_kl, "loo": {}, "controls": {}}
            block["none"] = episode_scored(
                rt, lm_head, ids, base_logits, None, 0.0, target_ids, ref_ids)
            for r in LOO_DOSES:
                block["loo"][str(r)] = episode_scored(
                    rt, lm_head, ids, base_logits,
                    vecs(word, "loo_residual"), r, target_ids, ref_ids)
            controls = {
                "sham_residual": "sham_residual",
                "raw_residual": "raw_residual",
                "randA": f"rand{(2 * fi) % 8}",
                "randB": f"rand{(2 * fi + 1) % 8}",
            }
            for cname, cond in controls.items():
                inj = vecs(word, cond)
                ratio, kl, status, n = match_dose(
                    model, ids, base_logits, inj, target_kl)
                rec = episode_scored(
                    rt, lm_head, ids, base_logits, inj, ratio, target_ids,
                    ref_ids)
                rec.update({"source_cond": cond, "match_status": status,
                            "probe_kl": kl, "n_probes": n})
                block["controls"][cname] = rec
            results[word]["frames"][fi] = block
            print(f"{word:9s} frame{fi} target_kl={target_kl:5.2f} "
                  + " ".join(
                      f"{c}:{b['match_status'][:3]}@{b['ratio']:.3f}"
                      for c, b in block["controls"].items()),
                  flush=True)
    (OUT_DIR / "matched_results.json").write_text(json.dumps(results, indent=1))
    print("wrote matched_results.json")


def _fluency(rec: dict) -> dict:
    """Token/char-level degeneracy diagnostics from stored gen_ids.

    Whitespace-split distinct-2 misses subword loops ('ridridrid') and
    flatters short outputs (re-review P3), so everything here is computed
    on token ids, plus a character 4-gram check on the decoded text.
    """
    ids, text = rec["gen_ids"], rec["text"]
    n = len(ids)

    def distinct(k):
        grams = list(zip(*(ids[i:] for i in range(k))))
        return round(len(set(grams)) / len(grams), 3) if grams else None

    run, max_run = 1, min(n, 1)
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if a == b else 1
        max_run = max(max_run, run)
    char4 = [text[i:i + 4] for i in range(len(text) - 3)]
    return {
        "gen_tokens": n,
        "hit_eos": n < GEN_TOKENS,
        "tok_distinct1": distinct(1),
        "tok_distinct2": distinct(2),
        "tok_distinct3": distinct(3),
        "tok_rep_rate": round(
            sum(t in ids[:i] for i, t in enumerate(ids)) / n, 3) if n else None,
        "tok_max_run": max_run,
        "char4_rep": round(
            1 - len(set(char4)) / len(char4), 3) if char4 else None,
    }


def analyze() -> None:
    results = json.loads((OUT_DIR / "matched_results.json").read_text())
    points, summary = [], {}
    for word, wblock in results.items():
        if word == "ref_ids":
            continue
        target = set(SENSE_SETS[word]["vintage"])
        rows = []
        for fi, block in sorted(wblock["frames"].items(), key=lambda x: int(x[0])):
            base = block["none"]
            base_set = set(base["readout"])

            def mean(xs):
                return sum(xs) / len(xs)

            base_mass = mean(base["readout_target_logmass"])
            base_ref = mean(base["readout_ref_logmass"])

            def score(rec, cond, kind):
                dmass = mean(rec["readout_target_logmass"]) - base_mass
                dref = mean(rec["readout_ref_logmass"]) - base_ref
                pt = {
                    "word": word, "frame": int(fi), "cond": cond, "kind": kind,
                    "ratio": rec["ratio"],
                    "kl": rec.get("kl_vs_base"),
                    "hits": len((set(rec["readout"]) - base_set) & target),
                    "dmass": round(dmass, 3),
                    "dref": round(dref, 3),
                    "dspec": round(dmass - dref, 3),
                    "dent": round(mean(rec["readout_entropy"])
                                  - mean(base["readout_entropy"]), 3),
                    "dnext": round(rec["next_target_logmass"]
                                   - base["next_target_logmass"], 3),
                    "dnext_spec": round(
                        (rec["next_target_logmass"]
                         - base["next_target_logmass"])
                        - (rec["next_ref_logmass"]
                           - base["next_ref_logmass"]), 3),
                    **_fluency(rec),
                }
                if kind == "control":
                    pt["match_status"] = rec["match_status"]
                points.append(pt)
                return pt

            loo15 = score(block["loo"]["0.15"], "loo@0.15", "loo")
            for r, rec in block["loo"].items():
                if r != "0.15":
                    score(rec, f"loo@{r}", "loo")
            ctrl = {c: score(rec, c, "control")
                    for c, rec in block["controls"].items()}
            best_ctrl = max(ctrl.values(), key=lambda p: p["dspec"])
            rows.append({
                "frame": int(fi), "target_kl": block["target_kl"],
                "loo_hits": loo15["hits"], "loo_dspec": loo15["dspec"],
                "best_ctrl_hits": max(p["hits"] for p in ctrl.values()),
                "best_ctrl_dspec": best_ctrl["dspec"],
                "best_ctrl_name": best_ctrl["cond"],
                "loo_wins_spec": loo15["dspec"] > best_ctrl["dspec"],
                "loo_wins_hits": loo15["hits"] > max(
                    p["hits"] for p in ctrl.values()),
            })
        n = len(rows)
        summary[word] = {
            "frames": n,
            "spec_wins": sum(r["loo_wins_spec"] for r in rows),
            "hit_wins": sum(r["loo_wins_hits"] for r in rows),
            "hit_ties": sum(
                (not r["loo_wins_hits"])
                and r["loo_hits"] == r["best_ctrl_hits"] for r in rows),
            "loo_dspec_mean": round(sum(r["loo_dspec"] for r in rows) / n, 3),
            "best_ctrl_dspec_mean": round(
                sum(r["best_ctrl_dspec"] for r in rows) / n, 3),
            "rows": rows,
        }
        s = summary[word]
        print(f"{word:9s} spec wins {s['spec_wins']}/{n}  hit wins "
              f"{s['hit_wins']}/{n} (+{s['hit_ties']} ties)  "
              f"loo dspec {s['loo_dspec_mean']:+.2f} vs best-ctrl "
              f"{s['best_ctrl_dspec_mean']:+.2f}")
    statuses = [p["match_status"] for p in points if p["kind"] == "control"]
    print("control match statuses:",
          {s: statuses.count(s) for s in sorted(set(statuses))})
    (OUT_DIR / "matched_analysis.json").write_text(
        json.dumps({"summary": summary, "points": points}, indent=1))
    print(f"wrote {OUT_DIR}/matched_analysis.json")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        run(WORDS[:1], FRAMES[:2])
    elif mode == "run":
        run(WORDS, FRAMES)
    elif mode == "analyze":
        analyze()
    else:
        raise SystemExit(f"unknown mode {mode!r}")
