"""E-N: preregistered held-out word panel for the forward transplant.

Protocol: en_panel_prereg.md — read it first; it is the contract. The prereg
is frozen by committing it with the derivation artifacts (panel.json,
sense_sets.json) and this file's analyze() BEFORE any injection episode runs.

Pipeline (each stage writes a tracked artifact with a git stamp):

  derive     static filters (1-4a) over E-A drift scores + fragcheck
             shortlists. Mechanical, no model. -> candidates.json
  fragcheck  <era>: filter 4b, word-internal continuation mass per
             shortlisted word (one prefill each; no injections).
             -> fragcheck_<era>.json
  finalize   assemble the arms from fragcheck-passed candidates.
             -> panel.json
  senses     algorithmic sense sets: vintage-minus-web J-lens readout
             vocabulary over the E-C frames (E-B procedure, E-C F5
             precedent). Runs both models; no injections. -> sense_sets.json
  prep       leave-panel-out Procrustes refit (panel + pilot words excluded
             from the correspondence) and per-word injection vectors
             (loo/sham/raw/rand), extending ec_falsify.prep. -> vectors.pt
  run        E-L dose-matched episodes + E-M matched-reference scoring for
             every panel word. -> panel_results.json
  analyze    preregistered endpoints: per-word paired-margin CIs, H1 Fisher
             exact (high vs low arm pass counts), H2 bootstrap median
             margin. First execution on the full artifact is confirmatory.
             -> panel_analysis.json

Stages senses/prep/run/analyze are scaffolded with contracts below and
raise NotImplementedError until filled in.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from em_ref_robustness import DICT_PATH, same_family  # noqa: E402

EA_DIR = BASE / "diachrony/artifacts/ea_20260712"
OUT_DIR = BASE / "diachrony/artifacts/en_panel_20260713"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

N_HIGH = 12
N_LOW = 6
RANK_CAP = 20_000      # BPE rank ceiling in BOTH vocabs (rarity confound)
MIN_WORD_LEN = 4
FRAG_M = 60            # fragcheck shortlist depth for the high arm
FRAG_LOW_PER_ANCHOR = 6  # low-arm fragcheck depth (attrition headroom)
FRAG_THETA = 0.5       # word-internal continuation mass => fragment (4b)
MIN_SENSE_IDS = 8      # word dropped below this (prereg exclusion rule)
SENSE_CAP = 24
SENSE_TOP_K = 100      # readout depth for sense derivation (E-B)
K_DRAWS = 200
SEED = 1931
MIN_CANDS_EN = 20      # reference-matching floor per target id (prereg)
MAX_WIDEN_EN = 3       # band widening cap: 0.75 * 1.5^3 ~ 2.5 nats

# Sense sets are derived on these frames ONLY; evaluation uses
# ec_frames.FRAMES. Disjoint by construction so the derived target
# vocabulary is not tailored to the evaluation contexts (re-review round 3).
DERIVATION_FRAMES = [
    "The old man had strong opinions about the {}",
    "Everyone in the village knew the story of the {}",
    "She spent the whole morning dealing with the {}",
    "There was something unusual about the {}",
    "The committee met to discuss the {}",
    "His brother sent word asking about the {}",
]


def git_state() -> dict:
    import hashlib

    def g(*a):
        return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                              capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"),
            "worktree_dirty": bool(g("status", "--porcelain")),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}


def prior_words() -> list[str]:
    """Every word any prior experiment touched (prereg filter 3)."""
    import eb_readout_divergence as eb
    import ed_valence_drift as ed
    import ee_register as ee
    import ef_axis_survey as ef
    from ec_transplant import SENSE_SETS, WORDS

    def flat(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for v in o.values():
                yield from flat(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                yield from flat(v)

    ws = set(WORDS)
    for w in WORDS:
        ws |= set(SENSE_SETS[w]["vintage"]) | set(SENSE_SETS[w]["web"])
    ws |= set(eb.HIGH_DRIFT) | set(eb.LOW_DRIFT)
    ws |= set(ed.CLUSTER) | set(ed.CONTROLS) | set(ed.POSITIVE) | set(ed.NEGATIVE)
    ws |= (set(ee.VICE) | set(ee.PROMPT_WORDS) | set(ee.GENERIC_NOUNS)
           | set(ee.CRIME_TARGET) | set(ee.MODERN_TARGET))
    ws |= set(flat(ef.AXES)) | set(ef.PROMPT_WORDS)
    return sorted(w.lower() for w in ws)


def _vocab_ranks() -> tuple[dict[str, int], dict[str, int]]:
    """word -> BPE rank of its leading-space token, per full vocab (not just
    the shared universe: a web-only extension still contaminates web usage)."""
    from ea_dictionary_geometry import VINTAGE_SNAP, WEB_SNAP, clean_word_tokens

    def m(snap):
        return {t.decode("utf-8", "replace").strip(): r
                for t, r in clean_word_tokens(snap / "vocab.txt").items()}
    return m(VINTAGE_SNAP), m(WEB_SNAP)


def _fragment_dominated(word: str, dict_sorted: list[str],
                        vv: dict[str, int], wv: dict[str, int]) -> bool:
    """Prereg filter 4: some dictionary extension of `word` is a more
    frequent single token in either vocab, so this token's embedding is
    dominated by fragment usage inside the longer word."""
    from bisect import bisect_left

    i = bisect_left(dict_sorted, word)
    for x in dict_sorted[i + 1:]:
        if not x.startswith(word):
            break
        if ((x in vv and word in vv and vv[x] < vv[word])
                or (x in wv and word in wv and wv[x] < wv[word])):
            return True
    return False


def derive() -> None:
    """Prereg filters 1-4a; writes candidates.json with the fragcheck
    shortlists (filter 4b). Arm selection happens in finalize()."""
    d = torch.load(EA_DIR / "drift_scores.pt", weights_only=False)
    words, drift = d["words"], d["mean_drift"]
    v_rank, w_rank = d["vintage_ids"], d["web_ids"]
    dictionary = {
        w for line in DICT_PATH.read_text().splitlines()
        if (w := line.strip()).isascii() and w.isalpha() and w.islower()
    }
    dict_sorted = sorted(dictionary)
    vv, wvr = _vocab_ranks()
    excl = prior_words()

    survivors, n_frag = [], 0
    for i, w in enumerate(words):
        if (w in dictionary and len(w) >= MIN_WORD_LEN
                and int(v_rank[i]) <= RANK_CAP and int(w_rank[i]) <= RANK_CAP
                and not any(same_family(w, e) for e in excl)):
            if _fragment_dominated(w, dict_sorted, vv, wvr):
                n_frag += 1
                continue
            survivors.append({
                "word": w, "drift_cos": round(float(drift[i]), 4),
                "vintage_rank": int(v_rank[i]), "web_rank": int(w_rank[i]),
            })
    survivors.sort(key=lambda r: r["drift_cos"])

    # fragcheck shortlists (prereg 4b): top FRAG_M by drift for the high
    # arm; 3 nearest-rank low-drift candidates per provisional anchor.
    high_short = [r["word"] for r in survivors[:FRAG_M]]
    q75 = survivors[int(0.75 * len(survivors))]["drift_cos"]
    pool = [r for r in survivors if r["drift_cos"] >= q75]
    low_short = []
    for anchor in survivors[0:N_HIGH:2]:
        near = sorted(pool, key=lambda r: abs(
            _lg(r["web_rank"]) - _lg(anchor["web_rank"])))[:FRAG_LOW_PER_ANCHOR]
        low_short += [r["word"] for r in near if r["word"] not in low_short]

    out = {"git": git_state(),
           "params": {"n_high": N_HIGH, "n_low": N_LOW, "rank_cap": RANK_CAP,
                      "min_word_len": MIN_WORD_LEN, "frag_m": FRAG_M},
           "n_survivors": len(survivors),
           "n_fragment_dominated_static": n_frag,
           "n_excluded_families": len(excl),
           "fragcheck_shortlist": sorted(set(high_short + low_short)),
           "survivors": survivors}
    (OUT_DIR / "candidates.json").write_text(json.dumps(out, indent=1))
    print(f"{len(survivors)} survivors of {len(words)} "
          f"({n_frag} static-fragment-excluded)")
    print(f"fragcheck shortlist: {len(out['fragcheck_shortlist'])} words")
    print(f"wrote {OUT_DIR / 'candidates.json'}")


def _lg(x) -> float:
    import math
    return math.log(float(x))


def fragcheck(era: str) -> None:
    """Prereg filter 4b: word-internal continuation mass, one era.

    One prefill per shortlisted word with the word final in FRAMES[0];
    records the next-token probability mass on tokens whose decoded piece
    does not start with a space or punctuation. Run once per era; finalize
    excludes words exceeding FRAG_THETA in either.
    """
    from ec_common import forward_inject
    from ec_frames import FRAMES
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    name = {"vintage": "talkie-1930-13b-base",
            "web": "talkie-web-13b-base"}[era]
    rt = TalkieJLensRuntime.load(
        name, LENS_DIR / f"{name}/jacobian_lens.pt")
    cand = json.loads((OUT_DIR / "candidates.json").read_text())
    internal = None
    scores = {}
    for w in cand["fragcheck_shortlist"]:
        ids = rt.encode_prompt(FRAMES[0].format(w))
        with torch.inference_mode():
            logits, _, _ = forward_inject(rt.native_model, ids)
            probs = torch.softmax(logits[0].float(), -1)
        if internal is None:
            internal = torch.tensor([
                not rt.tokenizer.decode([t])[:1].isspace()
                and rt.tokenizer.decode([t])[:1].isalnum()
                for t in range(probs.shape[0])], device=probs.device)
        scores[w] = round(float(probs[internal].sum()), 4)
    (OUT_DIR / f"fragcheck_{era}.json").write_text(json.dumps(
        {"git": git_state(), "era": era, "theta": FRAG_THETA,
         "frame": FRAMES[0], "internal_mass": scores}, indent=1))
    flagged = sorted(w for w, s in scores.items() if s > FRAG_THETA)
    print(f"{era}: {len(flagged)}/{len(scores)} flagged: {flagged}")
    print(f"wrote {OUT_DIR / f'fragcheck_{era}.json'}")


def finalize() -> None:
    """Assemble panel.json from candidates + both fragcheck passes."""
    cand = json.loads((OUT_DIR / "candidates.json").read_text())
    frag = {}
    for era in ("vintage", "web"):
        f = json.loads((OUT_DIR / f"fragcheck_{era}.json").read_text())
        for w, s in f["internal_mass"].items():
            frag[w] = max(frag.get(w, 0.0), s)
    checked = set(frag)

    def passed(r):
        return r["word"] in checked and frag[r["word"]] <= FRAG_THETA

    survivors = cand["survivors"]
    high = [r for r in survivors if passed(r)][:N_HIGH]
    if len(high) < N_HIGH:
        raise SystemExit(
            f"only {len(high)} high-arm words passed fragcheck; extend "
            f"FRAG_M, re-run derive + fragcheck (document in Amendments)")

    q75 = survivors[int(0.75 * len(survivors))]["drift_cos"]
    pool = [r for r in survivors
            if r["drift_cos"] >= q75 and passed(r)]
    low = []
    for anchor in high[0:N_HIGH:2]:
        pick = min(pool, key=lambda r: abs(
            _lg(r["web_rank"]) - _lg(anchor["web_rank"])))
        pool.remove(pick)
        low.append(dict(pick, matched_to=anchor["word"]))
    if len(low) < N_LOW:
        raise SystemExit("low arm exhausted; extend shortlists per prereg")

    panel = {"git": git_state(),
             "params": dict(cand["params"], frag_theta=FRAG_THETA),
             "n_survivors": cand["n_survivors"],
             "n_fragment_dominated_static": cand["n_fragment_dominated_static"],
             "fragcheck_excluded": sorted(
                 w for w, s in frag.items() if s > FRAG_THETA),
             "high": high, "low": low}
    (OUT_DIR / "panel.json").write_text(json.dumps(panel, indent=1))
    print("high-drift arm:", [(r["word"], r["drift_cos"]) for r in high])
    print("low-drift arm:",
          [(r["word"], r["drift_cos"], r["matched_to"]) for r in low])
    print(f"wrote {OUT_DIR / 'panel.json'}")


def _passed_words() -> list[str]:
    """Fragcheck-passed candidates, in survivor (drift) order."""
    cand = json.loads((OUT_DIR / "candidates.json").read_text())
    frag = {}
    for era in ("vintage", "web"):
        f = json.loads((OUT_DIR / f"fragcheck_{era}.json").read_text())
        for w, s in f["internal_mass"].items():
            frag[w] = max(frag.get(w, 0.0), s)
    return [r["word"] for r in cand["survivors"]
            if r["word"] in frag and frag[r["word"]] <= FRAG_THETA]


def senses(era: str) -> None:
    """Readout vocabulary per fragcheck-passed candidate, one era, over
    DERIVATION_FRAMES only (prereg: disjoint from evaluation frames).
    Stores token -> max logit, union over band layers and frames."""
    import torch.nn.functional as F
    from talkie_lens_ui.runtime import TalkieJLensRuntime, forward_with_cache

    name = {"vintage": "talkie-1930-13b-base",
            "web": "talkie-web-13b-base"}[era]
    rt = TalkieJLensRuntime.load(name, LENS_DIR / f"{name}/jacobian_lens.pt")
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    words = _passed_words()
    out = {"git": git_state(), "era": era, "frames": DERIVATION_FRAMES,
           "top_k": SENSE_TOP_K, "readouts": {}}
    with torch.inference_mode():
        for w in words:
            vocab = {}
            for frame in DERIVATION_FRAMES:
                ids = rt.encode_prompt(frame.format(w))
                _, _, acts = forward_with_cache(
                    rt.native_model, ids, record_layers=rt.layers)
                for layer in rt.layers:
                    t = acts[layer][0] @ rt._jacobians[layer].T
                    nrm = F.rms_norm(t, (t.shape[-1],))
                    lg = F.linear(nrm.to(lm_head.dtype), lm_head).float()
                    top = lg.topk(SENSE_TOP_K)
                    for i, v in zip(top.indices, top.values):
                        s = rt.tokenizer.decode([int(i)]).strip().lower()
                        if len(s) >= 3 and s.isascii() and s.isalpha():
                            vocab[s] = max(vocab.get(s, -1e9),
                                           round(float(v), 3))
            out["readouts"][w] = vocab
            print(f"{era}: {w} ({len(vocab)} readout words)", flush=True)
    (OUT_DIR / f"senses_{era}.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT_DIR / f'senses_{era}.json'}")


def _sense_words(word: str, vintage: dict, web: dict,
                 dictionary: set[str]) -> list[str]:
    """Strict-difference vintage-specific vocabulary for one word (prereg:
    any web appearance removes; no logit margin)."""
    specific = {t: lg for t, lg in vintage.items()
                if t not in web and t in dictionary
                and not same_family(t, word)}
    return sorted(specific, key=specific.get, reverse=True)[:SENSE_CAP]


def match_candidates_capped(tid, form, pool, base_lp):
    """Reference matching with the prereg widening cap — shared verbatim
    by the floor check and the run stage so the floor's guarantee holds."""
    ids = sorted(pool[form])
    band, win = 0.75, 8192
    for _ in range(MAX_WIDEN_EN + 1):
        cands = [c for c in ids
                 if abs(c - tid) <= win
                 and abs(float(base_lp[c]) - float(base_lp[tid])) <= band]
        if len(cands) >= MIN_CANDS_EN:
            break
        band, win = band * 1.5, win * 2
    return cands, {"form": form, "n_cands": len(cands),
                   "lp_band": round(band, 3), "rank_win": win,
                   "target_id": tid}


def floor() -> None:
    """Sense-set assembly + reference-matching floor + arm refill.

    One web-model invocation. For each candidate (lazily, in arm order):
    strict-difference sense words -> form-expanded target ids -> per
    evaluation frame, base prefill and capped candidate count; ids below
    MIN_CANDS_EN in any frame are excluded; word usable iff >= MIN_SENSE_IDS
    survive. Arms assembled with mechanical refill; attrition recorded.
    -> sense_sets.json (the freeze bundle's derivation artifact).
    """
    from ec_frames import FRAMES
    from em_ref_robustness import build_pool, target_ids_by_form, readout_lps
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    sv = json.loads((OUT_DIR / "senses_vintage.json").read_text())["readouts"]
    sw = json.loads((OUT_DIR / "senses_web.json").read_text())["readouts"]
    cand = json.loads((OUT_DIR / "candidates.json").read_text())
    by_word = {r["word"]: r for r in cand["survivors"]}
    dictionary = {
        w for line in DICT_PATH.read_text().splitlines()
        if (w := line.strip()).isascii() and w.isalpha() and w.islower()
    }
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    pool = build_pool(rt.tokenizer)

    records, attrition = {}, {"high": [], "low": []}

    def usable(word: str) -> bool:
        if word in records:
            return records[word]["usable"]
        sense = _sense_words(word, sv[word], sw[word], dictionary)
        targets = target_ids_by_form(rt.tokenizer, sense)
        # exclude this word's own families from its reference pool
        wpool = {f: {i: t for i, t in pool[f].items()
                     if not same_family(t, word)
                     and not any(same_family(t, s) for s in sense)}
                 for f in pool}
        excluded, audits = [], []
        if len(targets) >= MIN_SENSE_IDS:
            keep = set(targets)
            for fi, frame in enumerate(FRAMES):
                ids = rt.encode_prompt(frame.format(word))
                lps, _ = readout_lps(rt, lm_head, ids, None, 0.0)
                mean_lp = lps.mean(0)
                for tid in sorted(keep):
                    cands, audit = match_candidates_capped(
                        tid, targets[tid], wpool, mean_lp)
                    if audit["n_cands"] < MIN_CANDS_EN:
                        keep.discard(tid)
                        excluded.append({
                            **audit, "frame": fi,
                            "token": rt.tokenizer.decode([tid]),
                            "baseline_logprob": round(float(mean_lp[tid]), 3),
                        })
                audits.append({"frame": fi, "n_kept": len(keep)})
        else:
            keep = set()
        rec = {"sense_words": sense,
               "target_ids": {str(t): targets[t] for t in sorted(keep)},
               "excluded_ids": excluded,
               "n_ids_pre_floor": len(targets),
               "n_ids": len(keep),
               "usable": len(keep) >= MIN_SENSE_IDS}
        records[word] = rec
        print(f"{word:12s} sense={len(sense):2d} ids={len(targets):2d}"
              f"->{len(keep):2d} usable={rec['usable']}", flush=True)
        return rec["usable"]

    passed = _passed_words()
    high = []
    for w in passed:                      # drift order
        if usable(w):
            high.append(w)
        else:
            attrition["high"].append(w)
        if len(high) == N_HIGH:
            break

    q75 = cand["survivors"][int(0.75 * len(cand["survivors"]))]["drift_cos"]
    low_pool = [w for w in passed
                if by_word[w]["drift_cos"] >= q75 and w not in high]
    low = []
    for anchor in high[0:N_HIGH:2]:
        for w in sorted(low_pool, key=lambda x: abs(
                _lg(by_word[x]["web_rank"])
                - _lg(by_word[anchor]["web_rank"]))):
            if w in low:
                continue
            if usable(w):
                low.append(w)
                break
            if w not in attrition["low"]:
                attrition["low"].append(w)

    out = {"git": git_state(),
           "params": {"min_sense_ids": MIN_SENSE_IDS, "sense_cap": SENSE_CAP,
                      "sense_top_k": SENSE_TOP_K,
                      "min_cands": MIN_CANDS_EN, "max_widen": MAX_WIDEN_EN},
           "arms": {"high": high, "low": low},
           "attrition": attrition,
           "low_arm_status": ("ok" if len(low) >= N_LOW else
                              "exhausted" if len(low) < 5 else "shrunk"),
           "words": {w: records[w] for w in sorted(records)}}
    (OUT_DIR / "sense_sets.json").write_text(json.dumps(out, indent=1))
    print(f"high arm ({len(high)}): {high}")
    print(f"low arm ({len(low)}): {low}")
    print(f"attrition: high={attrition['high']} low={attrition['low']}")
    print(f"wrote {OUT_DIR / 'sense_sets.json'}")


FIT_FRACTION = 0.75    # identical to ec_falsify for comparability
N_RANDOM = 8
PROCRUSTES_SEED = 1930  # ec_falsify seeds, unchanged
SHAM_SEED = 11
RAND_SEED = 7


def prep() -> None:
    """Leave-panel-out rotation + injection vectors -> panel_vectors.pt.

    ec_falsify.prep with the correspondence exclusion widened to ALL panel
    words (both arms) plus the four pilot words; construction, seeds and
    normalization otherwise identical.
    """
    import torch.nn.functional as F
    from ea_dictionary_geometry import (
        VINTAGE_SNAP, WEB_SNAP, clean_word_tokens, load_jacobians,
        load_unembedding, procrustes,
    )
    from ec_transplant import WORDS as PILOT_WORDS

    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    panel_words = ss["arms"]["high"] + ss["arms"]["low"]
    exclude = set(panel_words) | set(PILOT_WORDS)

    dev = "cuda"
    vv = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    wv = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vv) & set(wv))
    words = [t.decode("utf-8", "replace").strip() for t in shared]
    index = {w: i for i, w in enumerate(words)}
    test_idx = {index[w] for w in exclude if w in index}

    vid = torch.tensor([vv[t] for t in shared])
    wid = torch.tensor([wv[t] for t in shared])
    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(dev)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(dev)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    layers = sorted(j_v)

    gen = torch.Generator().manual_seed(PROCRUSTES_SEED)
    perm = torch.randperm(len(shared), generator=gen)
    fit = [int(i) for i in perm[: int(len(shared) * FIT_FRACTION)]
           if int(i) not in test_idx]
    fit_t = torch.tensor(fit, device=dev)
    sham_perm = torch.randperm(
        len(fit), generator=torch.Generator().manual_seed(SHAM_SEED))
    sham_t = torch.tensor([fit[int(i)] for i in sham_perm], device=dev)

    payload = {"layers": layers, "vectors": {}, "nn_diag": {},
               "git": git_state(),
               "fit_meta": {"n_fit": len(fit), "excluded": sorted(exclude),
                            "seeds": [PROCRUSTES_SEED, SHAM_SEED, RAND_SEED]}}
    rng = torch.Generator().manual_seed(RAND_SEED)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r_loo = procrustes(v_dict[fit_t], w_dict[fit_t])
        r_sham = procrustes(v_dict[fit_t], w_dict[sham_t])
        for word in panel_words:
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
                words[int(t)] for t in top]
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "panel_vectors.pt")
    mid = layers[len(layers) // 2]
    for word in panel_words:
        print(f"{word}: web-dict NN of loo_residual @L{mid}: "
              f"{payload['nn_diag'][word][mid]}")
    print(f"wrote {OUT_DIR / 'panel_vectors.pt'} (n_fit={len(fit)})")


GEN_TOKENS = 24
SAMPLE_SEEDS = (101, 102, 103)
SAMPLE_TEMP = 0.7
LOO_DOSES = (0.05, 0.08, 0.15, 0.30)


def _draw_sets_capped(targets, wpool, base_lp, gen, k, mult):
    """em_ref_robustness.draw_sets with the capped matcher (floor parity)."""
    per_target, audits = [], []
    for tid, form in sorted(targets.items()):
        cands, audit = match_candidates_capped(tid, form, wpool, base_lp)
        per_target.append(cands)
        audits.append(audit)
    sets = []
    for _ in range(k):
        used, out = set(), []
        for cands in per_target:
            picked = 0
            for j in torch.randperm(len(cands), generator=gen).tolist():
                if cands[j] not in used:
                    used.add(cands[j])
                    out.append(cands[j])
                    picked += 1
                    if picked == mult:
                        break
        sets.append(sorted(out))
    return sets, audits


@torch.inference_mode()
def _generate(rt, logits, cache, inject, ratio, temp=None, seed=None):
    """Continue from a prefill; greedy if temp is None, else sampled."""
    from ec_common import forward_inject

    gen = (torch.Generator().manual_seed(seed)
           if seed is not None else None)
    out, cur = [], logits
    for _ in range(GEN_TOKENS):
        if temp is None:
            nxt = int(cur.argmax(-1)[0])
        else:
            probs = torch.softmax(cur[0].float() / temp, -1).cpu()
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        if nxt in rt.eos_token_ids:
            break
        out.append(nxt)
        tok = torch.tensor([[nxt]], device=rt.device)
        cur, cache, _ = forward_inject(rt.native_model, tok, cache,
                                       inject=inject, ratio=ratio)
    return out


@torch.inference_mode()
def _episode(rt, lm_head, ids, inject, ratio, tid_tensor, sets, sets_w,
             base_next_lp=None, sampled=False):
    """Prefill + scoring + greedy generation (+ sampled if requested)."""
    import torch.nn.functional as F
    from ec_common import forward_inject
    from em_ref_robustness import set_masses

    logits, cache, acts = forward_inject(
        rt.native_model, ids, inject=inject, ratio=ratio,
        record_layers=rt.layers)
    rows, readout = [], set()
    for layer in rt.layers:
        t = acts[layer][0] @ rt._jacobians[layer].T
        nrm = F.rms_norm(t, (t.shape[-1],))
        lg = F.linear(nrm.to(lm_head.dtype), lm_head).float()
        rows.append(F.log_softmax(lg, -1))
        for i in lg.topk(SENSE_TOP_K).indices:
            readout.add(rt.tokenizer.decode([int(i)]).strip().lower())
    lps = torch.stack(rows)
    nxt = torch.log_softmax(logits[0].float(), -1)
    rec = {"ratio": ratio, "readout": sorted(readout),
           "target_mass": float(lps[:, tid_tensor].logsumexp(-1).mean(0)),
           "next_target": float(nxt[tid_tensor].logsumexp(0))}
    for tag, ss in (("", sets), ("_wide", sets_w)):
        rec[f"ref_mass{tag}"] = ([round(float(v), 4)
                                  for v in set_masses(lps, ss)] if ss else [])
        rec[f"next_ref{tag}"] = [
            round(float(nxt[torch.tensor(s, device=nxt.device)]
                        .logsumexp(0)), 4) for s in ss]
    if base_next_lp is not None:
        rec["kl_vs_base"] = float(torch.nn.functional.kl_div(
            nxt, base_next_lp, log_target=True, reduction="sum"))
    rec["gen_ids"] = _generate(rt, logits, cache, inject, ratio)
    rec["text"] = rt.tokenizer.decode(rec["gen_ids"])
    if sampled:
        rec["samples"] = []
        for s in SAMPLE_SEEDS:
            gids = _generate(rt, logits, cache, inject, ratio,
                             temp=SAMPLE_TEMP, seed=s)
            rec["samples"].append(
                {"seed": s, "gen_ids": gids,
                 "text": rt.tokenizer.decode(gids)})
    return rec, logits, nxt, lps


def run(node: str = "all") -> None:
    """Dose-matched episodes + matched-reference scoring, per word.

    node: 'all' | 'a' | 'b' — 'a' runs panel words [0::2], 'b' runs [1::2]
    (deterministic split across the two Sparks). One json per word under
    results/ (checkpointing: words with an existing file are skipped);
    analyze() merges.
    """
    from ec_frames import FRAMES
    from el_matched_dose import match_dose
    from em_ref_robustness import build_pool
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    panel_words = ss["arms"]["high"] + ss["arms"]["low"]
    my_words = {"all": panel_words, "a": panel_words[0::2],
                "b": panel_words[1::2]}[node]
    payload = torch.load(OUT_DIR / "panel_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    pool = build_pool(rt.tokenizer)
    res_dir = OUT_DIR / "results"
    res_dir.mkdir(exist_ok=True)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    for word in my_words:
        out_path = res_dir / f"{word}.json"
        if out_path.exists():
            print(f"{word}: exists, skipping", flush=True)
            continue
        wi = panel_words.index(word)
        wrec = ss["words"][word]
        targets = {int(t): f for t, f in wrec["target_ids"].items()}
        sense = set(wrec["sense_words"])
        wpool = {f: {i: t for i, t in pool[f].items()
                     if not same_family(t, word)
                     and not any(same_family(t, s) for s in sense)}
                 for f in pool}
        tid_tensor = torch.tensor(sorted(targets), device=rt.device)
        wout = {"git": git_state(), "word": word,
                "arm": "high" if word in ss["arms"]["high"] else "low",
                "target_ids": sorted(targets), "frames": {}}
        for fi, frame in enumerate(FRAMES):
            from em_ref_robustness import set_masses

            ids = rt.encode_prompt(frame.format(word))
            # ONE base prefill: raw logits feed bisection, readout lps feed
            # both the floor-parity matcher and the base scores.
            base, base_logits, base_next_lp, base_lps = _episode(
                rt, lm_head, ids, None, 0.0, tid_tensor, [], [])
            gen = torch.Generator().manual_seed(SEED + 1000 * wi + fi)
            sets, audits = _draw_sets_capped(
                targets, wpool, base_lps.mean(0), gen, K_DRAWS, 1)
            sets_w, _ = _draw_sets_capped(
                targets, wpool, base_lps.mean(0), gen, K_DRAWS, 4)
            for tag, ss_ in (("", sets), ("_wide", sets_w)):
                base[f"ref_mass{tag}"] = [
                    round(float(v), 4) for v in set_masses(base_lps, ss_)]
                base[f"next_ref{tag}"] = [
                    round(float(base_next_lp[
                        torch.tensor(s, device=rt.device)].logsumexp(0)), 4)
                    for s in ss_]
            fblock = {"ref_sets": sets, "ref_sets_wide": sets_w,
                      "match_audit": audits, "none": base,
                      "loo": {}, "controls": {}}
            for r in LOO_DOSES:
                rec, _, _, _ = _episode(
                    rt, lm_head, ids, vecs(word, "loo_residual"), r,
                    tid_tensor, sets, sets_w, base_next_lp,
                    sampled=(r == 0.15))
                fblock["loo"][str(r)] = rec
            target_kl = fblock["loo"]["0.15"]["kl_vs_base"]
            fblock["target_kl"] = target_kl
            controls = {"sham_residual": "sham_residual",
                        "raw_residual": "raw_residual",
                        "randA": f"rand{(2 * fi) % 8}",
                        "randB": f"rand{(2 * fi + 1) % 8}"}
            for cname, cond in controls.items():
                inj = vecs(word, cond)
                ratio, kl, status, n = match_dose(
                    rt.native_model, ids, base_logits, inj, target_kl)
                rec, _, _, _ = _episode(
                    rt, lm_head, ids, inj, ratio, tid_tensor, sets, sets_w,
                    base_next_lp, sampled=True)
                rec.update({"source_cond": cond, "match_status": status,
                            "probe_kl": kl, "n_probes": n})
                fblock["controls"][cname] = rec
            wout["frames"][fi] = fblock
            print(f"{word:12s} frame{fi} kl={target_kl:5.2f} "
                  + " ".join(f"{c}:{b['match_status'][:3]}"
                             for c, b in fblock["controls"].items()),
                  flush=True)
        out_path.write_text(json.dumps(wout, indent=1))
        print(f"wrote {out_path}", flush=True)


BOOT_SEED = 99
BOOT_N = 10_000


def _fisher_one_sided(pass_hi, n_hi, pass_lo, n_lo) -> float:
    """P(X >= pass_hi) under hypergeometric: population n_hi+n_lo words,
    pass_hi+pass_lo total passes, n_hi drawn into the high arm."""
    from math import comb

    N, K = n_hi + n_lo, pass_hi + pass_lo
    denom = comb(N, n_hi)
    return sum(comb(K, x) * comb(N - K, n_hi - x)
               for x in range(pass_hi, min(n_hi, K) + 1)) / denom


def _quantiles(xs):
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"mean": round(sum(xs) / len(xs), 3),
            "draw_lo95": round(q(0.025), 3),
            "draw_hi95": round(q(0.975), 3)}


def analyze() -> None:
    """Preregistered endpoints -> panel_analysis.json. The first execution
    on the full results/ directory is the confirmatory readout."""
    from el_matched_dose import _fluency

    ss = json.loads((OUT_DIR / "sense_sets.json").read_text())
    arms = ss["arms"]
    words = {}
    for w in arms["high"] + arms["low"]:
        p = OUT_DIR / "results" / f"{w}.json"
        if p.exists():
            words[w] = json.loads(p.read_text())
    report = {"git": git_state(),
              "interval_note": (
                  "per-word intervals are central 95% reference-draw "
                  "sensitivity intervals; H2's bootstrap interval is a "
                  "sampling CI over words"),
              "n_results": len(words), "words": {}, "flags": {}}

    for w, wr in words.items():
        margins, dnext_margins, excluded_frames = [], [], []
        sat_by_family = {}
        rows = []
        for fi, fb in sorted(wr["frames"].items(), key=lambda x: int(x[0])):
            base = fb["none"]

            def dspec(rec, tag=""):
                dm = rec["target_mass"] - base["target_mass"]
                return [dm - (r - b) for r, b in
                        zip(rec[f"ref_mass{tag}"], base[f"ref_mass{tag}"])]

            def dnext(rec):
                dt = rec["next_target"] - base["next_target"]
                return [dt - (r - b) for r, b in
                        zip(rec["next_ref"], base["next_ref"])]

            ok_ctrls = {c: rec for c, rec in fb["controls"].items()
                        if rec["match_status"] != "saturated"}
            for c, rec in fb["controls"].items():
                if rec["match_status"] == "saturated":
                    sat_by_family[c] = sat_by_family.get(c, 0) + 1
            if not ok_ctrls:
                excluded_frames.append(int(fi))
                continue
            loo = fb["loo"]["0.15"]
            ctrl_specs = [dspec(rec) for rec in ok_ctrls.values()]
            m = [l - max(cs) for l, *cs in zip(dspec(loo), *ctrl_specs)]
            margins.append(m)
            ctrl_next = [dnext(rec) for rec in ok_ctrls.values()]
            dnext_margins.append(
                [l - max(cs) for l, *cs in zip(dnext(loo), *ctrl_next)])
            base_set = set(base["readout"])
            sense = set(ss["words"][w]["sense_words"])
            rows.append({
                "frame": int(fi), "target_kl": fb["target_kl"],
                "loo_hits": len((set(loo["readout"]) - base_set) & sense),
                "best_ctrl_hits": max(
                    len((set(r["readout"]) - base_set) & sense)
                    for r in ok_ctrls.values()),
                "ctrl_ratios": {c: round(r["ratio"], 3)
                                for c, r in ok_ctrls.items()},
                "fluency_loo": _fluency(loo),
                "fluency_best_ctrl": min(
                    (_fluency(r) for r in ok_ctrls.values()),
                    key=lambda f: f["tok_rep_rate"] or 0),
                "sampled_loo_distinct2": round(sum(
                    _fluency(s)["tok_distinct2"] or 0
                    for s in loo["samples"]) / len(loo["samples"]), 3),
            })
        k = len(margins[0]) if margins else 0
        nf = len(margins)
        word_margin = [sum(margins[f][j] for f in range(nf)) / nf
                       for j in range(k)] if nf else []
        wq = _quantiles(word_margin) if word_margin else None
        flagged = any(v > 2 for v in sat_by_family.values())
        report["words"][w] = {
            "arm": wr["arm"],
            "margin": wq,
            "pass": bool(wq and wq["draw_lo95"] > 0),
            "dnext_margin": _quantiles(
                [sum(dnext_margins[f][j] for f in range(nf)) / nf
                 for j in range(k)]) if nf else None,
            "excluded_frames": excluded_frames,
            "saturated_by_family": sat_by_family,
            "flagged_saturation": flagged,
            "frames": rows,
        }
        if flagged:
            report["flags"][w] = "saturation >2 frames in a control family"

    usable = {a: [w for w in arms[a] if w in report["words"]
                  and not report["words"][w]["flagged_saturation"]]
              for a in ("high", "low")}
    passes = {a: sum(report["words"][w]["pass"] for w in usable[a])
              for a in ("high", "low")}
    report["arms"] = {"usable": usable, "passes": passes,
                      "attrition": ss["attrition"],
                      "low_arm_status": ss["low_arm_status"]}
    if len(usable["high"]) >= 9 and len(usable["low"]) >= 5:
        p = _fisher_one_sided(passes["high"], len(usable["high"]),
                              passes["low"], len(usable["low"]))
        report["h1"] = {"fisher_p_one_sided": round(p, 5),
                        "pass": p < 0.05}
    else:
        report["h1"] = {"status": "untestable: minimum usable panel "
                                  "not met (prereg fallback)"}
    hi_means = [report["words"][w]["margin"]["mean"] for w in usable["high"]
                if report["words"][w]["margin"]]
    if hi_means:
        gen = torch.Generator().manual_seed(BOOT_SEED)
        n = len(hi_means)
        meds = []
        for _ in range(BOOT_N):
            idx = torch.randint(n, (n,), generator=gen)
            meds.append(sorted(hi_means[int(i)] for i in idx)[n // 2])
        meds.sort()
        report["h2"] = {
            "median_margin": round(sorted(hi_means)[n // 2], 3),
            "boot_lo95": round(meds[int(0.025 * BOOT_N)], 3),
            "boot_hi95": round(meds[int(0.975 * BOOT_N)], 3),
        }
        report["h2"]["pass"] = report["h2"]["boot_lo95"] > 0
    (OUT_DIR / "panel_analysis.json").write_text(
        json.dumps(report, indent=1))
    for w in arms["high"] + arms["low"]:
        r = report["words"].get(w)
        if r and r["margin"]:
            print(f"{w:12s} {r['arm']:4s} margin {r['margin']['mean']:+.2f} "
                  f"[{r['margin']['draw_lo95']:+.2f}, "
                  f"{r['margin']['draw_hi95']:+.2f}] "
                  f"pass={r['pass']}")
    print("passes:", passes, "| h1:", report.get("h1"),
          "| h2:", report.get("h2"))
    print(f"wrote {OUT_DIR / 'panel_analysis.json'}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fragcheck":
        fragcheck(sys.argv[2])
    elif mode == "senses":
        senses(sys.argv[2])
    elif mode == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        {"derive": derive, "finalize": finalize, "floor": floor,
         "prep": prep, "analyze": analyze}[mode]()
