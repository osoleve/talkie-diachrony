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
FRAG_THETA = 0.5       # word-internal continuation mass => fragment (4b)
MIN_SENSE_IDS = 8      # word dropped below this (prereg exclusion rule)
SENSE_CAP = 24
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
            _lg(r["web_rank"]) - _lg(anchor["web_rank"])))[:3]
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


def senses() -> None:
    """Algorithmic sense sets -> sense_sets.json.

    Contract (prereg 'Sense-set derivation'):
    - For each panel word and each model (vintage, web), J-lens readout
      top-100 per band layer over DERIVATION_FRAMES (NOT the evaluation
      frames — disjointness is a prereg requirement), union over
      layers/frames with max logit tracked — lift the loop from
      eb_readout_divergence.run().
    - vintage_specific = vintage_set - web_set; dictionary-filter; family-
      exclude vs the panel word (em_ref_robustness.same_family); keep words
      with >= 1 single-token web-vocab form; rank by vintage max logit;
      cap SENSE_CAP.
    - Apply the MIN_SENSE_IDS exclusion after bare/space x lower/cap
      expansion (el_matched_dose.single_token_ids); record drops.
    - Reference-matching floor (prereg): per target id x evaluation frame,
      run the base (uninjected) prefill and check the matched-candidate
      count with band widening capped at MAX_WIDEN_EN. A target id with
      < MIN_CANDS_EN candidates in any frame is excluded from the scored
      set (recorded, with decoded form + baseline log-prob). Words falling
      below MIN_SENSE_IDS after this are attritioned; arms are refilled
      mechanically (drift order / nearest-rank) BEFORE the freeze, and
      arm-level attrition is reported in the artifact.
    - Output: {git, per-word: {sense_words, target_ids, excluded_ids,
      n_ids, dropped}, attrition: {high: [...], low: [...]}}.
    """
    raise NotImplementedError("senses: fill per contract before freeze")


def prep() -> None:
    """Leave-panel-out rotation + injection vectors -> vectors.pt.

    Contract (prereg 'Intervention'):
    - Extend ec_falsify.prep: the Procrustes correspondence excludes ALL
      panel words (both arms) AND the four pilot words, in addition to its
      existing fit/test split logic.
    - Per panel word x band layer: own, loo_residual, sham_residual,
      raw_residual, rand0..rand7 (orthogonal to own), same construction and
      normalization as ec_falsify.
    - Store fit metadata (excluded indices, seed) alongside the vectors.
    """
    raise NotImplementedError("prep: fill per contract before freeze")


def run() -> None:
    """Dose-matched episodes + matched-reference scoring -> panel_results.json.

    Contract:
    - Per (word, frame): LOO at doses 0.05/0.08/0.15/0.30 with generation
      (el_matched_dose.episode_scored); controls bisected to LOO@0.15's
      next-token KL (el_matched_dose.match_dose, tolerance/cap unchanged);
      saturated cells recorded, prereg cell-exclusion rule applied in
      analyze, never here.
    - E-M scoring in the same pass: em_ref_robustness.draw_sets with
      K_DRAWS=200 (SEED here, not E-M's), sets shared across conditions;
      per-episode per-layer readout log-probs scored via
      em_ref_robustness.set_masses. Scoring uses ONLY target ids that
      passed the senses-stage matching floor; no widening beyond
      MAX_WIDEN_EN occurs at run time. Store exact target/reference ids,
      match audits (with decoded forms + baseline log-probs), git stamp.
    """
    raise NotImplementedError("run: fill per contract before freeze")


def analyze() -> None:
    """Preregistered endpoints -> panel_analysis.json.

    Contract (prereg 'Endpoints and decision rules') — COMMIT BEFORE run:
    - Per word: paired margin (LOO@0.15 dspec - best control dspec) mean
      over non-excluded frames, 95% CI over draws; pass iff CI > 0.
    - H1: one-sided Fisher exact on pass counts, high vs low arm, alpha .05.
    - H2: bootstrap (10_000 resamples, fixed seed) median margin over
      high-arm words, 95% CI excludes zero.
    - Secondary (report only): dnext_spec margins, novel hits vs derived
      sense sets, token/char fluency, dose-response, dose economics,
      saturation and exclusion counts.
    """
    raise NotImplementedError("analyze: fill per contract before freeze")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fragcheck":
        fragcheck(sys.argv[2])
    else:
        {"derive": derive, "finalize": finalize, "senses": senses,
         "prep": prep, "run": run, "analyze": analyze}[mode]()
