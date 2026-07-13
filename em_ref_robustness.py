"""E-M: matched reference-set robustness for the E-L specificity contrast.

Re-review P1: dspec = d(target mass) - d(reference mass) is the decisive
metric for grid, but E-L used ONE fixed 64-token reference set drawn from a
pool that is alphabetic-but-not-dictionary-filtered (BPE fragments like
'manag' get in) and leading-space-lowercase only, while target ids include
bare and capitalized forms. A single mismatched reference can move for
nonsemantic reasons.

Fix: re-score the E-L episodes against K matched reference draws.

  - Pool: single-token encodings of /usr/share/dict/american-english words
    in all four form categories (bare/space x lower/cap), with every target
    sense family excluded (shared-prefix rule, both eras, all words).
  - Matching, per (word, frame), per target token: hard on form category;
    banded on baseline readout log-prob (from the uninjected prefill);
    windowed on BPE rank (= token id, merge order ~ frequency). Band and
    window widen until >= MIN_CANDS candidates; achieved balance is stored.
  - Draws: K_DRAWS size-matched sets (one partner per target id) plus a
    "wide" variant (WIDE_MULT partners per target, ~E-L's 64-token scale).
    Sets are drawn once per (word, frame) and shared across conditions, so
    LOO-vs-control contrasts are paired per draw.

No dose re-matching: injection ratios are pinned from matched_results.json
(controls at their bisected matched ratio, LOO at its swept doses); episodes
are prefill-only (the expensive parts of E-L -- bisection probes and 24-token
generation -- are not repeated). Per-layer readout log-probs are computed
once per episode and logsumexp'd over all K sets at once.

Decision rule (per re-review): grid's dose-confound closure stands only if
its dspec advantage over the best control survives across reference draws --
headline number is the fraction of draws where grid keeps 8/8 frame wins.
atomic/gambling have absolute-mass and hit support, so this is a robustness
check for them.

Modes: pool | smoke (1 word x 2 frames, K=20) | run | analyze.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

from ea_dictionary_geometry import WEB_SNAP  # noqa: E402
from ec_common import forward_inject  # noqa: E402
from ec_frames import FRAMES  # noqa: E402
from ec_transplant import SENSE_SETS, WORDS  # noqa: E402
from el_matched_dose import LOO_DOSES, VEC_PATH, single_token_ids  # noqa: E402

EL_DIR = BASE / "diachrony/artifacts/el_matched_20260713"
OUT_DIR = BASE / "diachrony/artifacts/em_ref_robustness_20260713"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"
DICT_PATH = Path("/usr/share/dict/american-english")

K_DRAWS = 200
WIDE_MULT = 4          # wide variant: WIDE_MULT partners per target id
MIN_CANDS = 30         # widen matching until this many candidates per target
LP_BAND0 = 0.75        # initial baseline-logprob band (nats), widens x1.5
RANK_WIN0 = 8192       # initial BPE-rank window, widens x2
MAX_WIDEN = 6
SEED = 202607

FORMS = ("bare_lower", "space_lower", "bare_cap", "space_cap")


def _variants(w: str) -> dict[str, str]:
    return {"bare_lower": w, "space_lower": " " + w,
            "bare_cap": w.capitalize(), "space_cap": " " + w.capitalize()}


def _stems(w: str) -> set[str]:
    """w plus crude inflection stems (betting -> bett/bet, gambling ->
    gambl/gamble). Over-generation only widens an exclusion, so it is safe."""
    out = {w}
    for suf in ("ally", "ing", "ers", "ies", "ed", "er", "es", "ly",
                "ic", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            s = w[: -len(suf)]
            out |= {s, s + "e"}
            if len(s) >= 4 and s[-1] == s[-2]:
                out.add(s[:-1])
    return out


def same_family(a: str, b: str) -> bool:
    """Stem-augmented shared-prefix family test (gamble~gambling, odd~odds,
    bets~betting despite the doubled consonant)."""
    for x in _stems(a.lower()):
        for y in _stems(b.lower()):
            p = 0
            for c, d in zip(x, y):
                if c != d:
                    break
                p += 1
            m = min(len(x), len(y))
            if (p == m and p >= 3) or (p >= 4 and p >= m - 2):
                return True
    return False


def family_words() -> list[str]:
    return sorted({w for word in WORDS for era in ("vintage", "web")
                   for w in SENSE_SETS[word][era]} | set(WORDS))


def build_pool(tokenizer) -> dict[str, dict[int, str]]:
    """form -> {token_id: word} for dictionary words, target families out."""
    fam = family_words()
    words = sorted({
        w for line in DICT_PATH.read_text().splitlines()
        if (w := line.strip()).isascii() and w.isalpha() and w.islower()
        and len(w) >= 3 and not any(same_family(w, f) for f in fam)
    })
    pool: dict[str, dict[int, str]] = {f: {} for f in FORMS}
    for w in words:
        for form, s in _variants(w).items():
            toks = tokenizer.encode(s)
            if len(toks) == 1:
                pool[form][int(toks[0])] = w
    return pool


def target_ids_by_form(tokenizer, sense_words) -> dict[int, str]:
    """token_id -> form category, over all single-token target variants."""
    out = {}
    for w in sense_words:
        for form, s in _variants(w).items():
            toks = tokenizer.encode(s)
            if len(toks) == 1:
                out[int(toks[0])] = form
    return out


def match_candidates(tid: int, form: str, pool, base_lp) -> tuple[list[int], dict]:
    """Candidates for one target id; widen band/window until MIN_CANDS."""
    ids = sorted(pool[form])
    band, win = LP_BAND0, RANK_WIN0
    for _ in range(MAX_WIDEN):
        cands = [c for c in ids
                 if abs(c - tid) <= win
                 and abs(float(base_lp[c]) - float(base_lp[tid])) <= band]
        if len(cands) >= MIN_CANDS:
            break
        band, win = band * 1.5, win * 2
    audit = {"form": form, "n_cands": len(cands),
             "lp_band": round(band, 3), "rank_win": win}
    return cands, audit


def draw_sets(targets: dict[int, str], pool, base_lp, gen,
              k: int, mult: int) -> tuple[list[list[int]], list[dict]]:
    """k reference sets, `mult` matched partners per target id, no repeats
    within a set."""
    per_target = []
    audits = []
    for tid, form in sorted(targets.items()):
        cands, audit = match_candidates(tid, form, pool, base_lp)
        audit["target_id"] = tid
        per_target.append(cands)
        audits.append(audit)
    sets = []
    for _ in range(k):
        used, out = set(), []
        for cands in per_target:
            picked = 0
            order = torch.randperm(len(cands), generator=gen).tolist()
            for j in order:
                if cands[j] not in used:
                    used.add(cands[j])
                    out.append(cands[j])
                    picked += 1
                    if picked == mult:
                        break
        sets.append(sorted(out))
    return sets, audits


@torch.inference_mode()
def readout_lps(rt, lm_head, ids, inject, ratio):
    """Per-band-layer readout log-probs [L, vocab] + next-token lp [vocab]."""
    logits, _, acts = forward_inject(
        rt.native_model, ids, inject=inject, ratio=ratio,
        record_layers=rt.layers)
    rows = []
    for layer in rt.layers:
        t = acts[layer][0] @ rt._jacobians[layer].T
        nrm = F.rms_norm(t, (t.shape[-1],))
        lg = F.linear(nrm.to(lm_head.dtype), lm_head).float()
        rows.append(F.log_softmax(lg, -1))
    return torch.stack(rows), F.log_softmax(logits[0], -1)


def set_masses(lps: torch.Tensor, sets: list[list[int]]) -> torch.Tensor:
    """Mean-over-layers logsumexp mass for ragged id sets -> [K]."""
    return torch.stack([
        lps[:, torch.tensor(s, device=lps.device)].logsumexp(-1).mean(0)
        for s in sets])


def git_state() -> dict:
    import hashlib

    def g(*a):
        return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                              capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"),
            "worktree_dirty": bool(g("status", "--porcelain")),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}


def run(words, frames, k_draws=K_DRAWS, out_name="ref_robustness.json"):
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    matched = json.loads((EL_DIR / "matched_results.json").read_text())
    payload = torch.load(VEC_PATH, weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    pool = build_pool(rt.tokenizer)
    print("pool sizes:", {f: len(pool[f]) for f in FORMS}, flush=True)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    results = {"git": git_state(), "k_draws": k_draws,
               "wide_mult": WIDE_MULT, "words": {}}
    for wi, word in enumerate(words):
        targets = target_ids_by_form(rt.tokenizer, SENSE_SETS[word]["vintage"])
        wblock = {"target_ids": sorted(targets), "frames": {}}
        for fi, frame in enumerate(frames):
            ids = rt.encode_prompt(frame.format(word))
            base_lps, base_next = readout_lps(rt, lm_head, ids, None, 0.0)
            tid_tensor = torch.tensor(sorted(targets), device=base_lps.device)
            base_mean_lp = base_lps.mean(0)
            gen = torch.Generator().manual_seed(SEED + 1000 * wi + fi)
            sets, audits = draw_sets(targets, pool, base_mean_lp, gen,
                                     k_draws, 1)
            sets_w, _ = draw_sets(targets, pool, base_mean_lp, gen,
                                  k_draws, WIDE_MULT)

            def score(lps, nxt):
                rec = {"target_mass": float(
                           lps[:, tid_tensor].logsumexp(-1).mean(0)),
                       "next_target": float(nxt[tid_tensor].logsumexp(0))}
                for tag, ss in (("", sets), ("_wide", sets_w)):
                    rec[f"ref_mass{tag}"] = [
                        round(float(v), 4) for v in set_masses(lps, ss)]
                    rec[f"next_ref{tag}"] = [
                        round(float(nxt[torch.tensor(s, device=nxt.device)]
                                    .logsumexp(0)), 4) for s in ss]
                return rec

            def episode(inject, ratio):
                return score(*readout_lps(rt, lm_head, ids, inject, ratio))

            fblock = {"ref_sets": sets, "ref_sets_wide": sets_w,
                      "match_audit": audits,
                      "none": score(base_lps, base_next),
                      "loo": {}, "controls": {}}
            for r in LOO_DOSES:
                fblock["loo"][str(r)] = episode(vecs(word, "loo_residual"), r)
            for cname, rec in matched[word]["frames"][str(fi)][
                    "controls"].items():
                fblock["controls"][cname] = episode(
                    vecs(word, rec["source_cond"]), rec["ratio"])
            wblock["frames"][fi] = fblock
            print(f"{word:9s} frame{fi} sets={len(sets)} "
                  f"cands_min={min(a['n_cands'] for a in audits)}", flush=True)
        results["words"][word] = wblock
    (OUT_DIR / out_name).write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT_DIR / out_name}")


def _quantiles(xs: list[float]) -> dict:
    """Central 95% reference-draw interval — sensitivity to reference
    choice, NOT a sampling CI over words/prompts (re-review round 3)."""
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"mean": round(sum(xs) / len(xs), 3),
            "draw_lo95": round(q(0.025), 3),
            "draw_hi95": round(q(0.975), 3)}


def analyze(in_name="ref_robustness.json") -> None:
    data = json.loads((OUT_DIR / in_name).read_text())
    k = data["k_draws"]
    report = {"k_draws": k, "git": data["git"],
              "interval_note": (
                  "draw_lo95/draw_hi95 are central 95% reference-draw "
                  "sensitivity intervals over the K matched reference "
                  "draws, not sampling CIs over words or prompts"),
              "words": {}}
    for word, wblock in data["words"].items():
        frames = wblock["frames"]
        per_frame = []
        # margin[k] per frame: (loo dspec - best control dspec) at draw k
        margins, margins_w, margins_next = [], [], []
        for fi, fb in sorted(frames.items(), key=lambda x: int(x[0])):
            base = fb["none"]

            def dspec(rec, tag=""):
                dmass = rec["target_mass"] - base["target_mass"]
                return [dmass - (r - b) for r, b in
                        zip(rec[f"ref_mass{tag}"], base[f"ref_mass{tag}"])]

            def dnext_spec(rec):
                dt = rec["next_target"] - base["next_target"]
                return [dt - (r - b) for r, b in
                        zip(rec["next_ref"], base["next_ref"])]

            loo = fb["loo"]["0.15"]
            ctrl_specs = [dspec(c) for c in fb["controls"].values()]
            ctrl_specs_w = [dspec(c, "_wide") for c in fb["controls"].values()]
            ctrl_next = [dnext_spec(c) for c in fb["controls"].values()]
            m = [l - max(cs) for l, *cs in zip(dspec(loo), *ctrl_specs)]
            m_w = [l - max(cs) for l, *cs in
                   zip(dspec(loo, "_wide"), *ctrl_specs_w)]
            m_n = [l - max(cs) for l, *cs in zip(dnext_spec(loo), *ctrl_next)]
            margins.append(m)
            margins_w.append(m_w)
            margins_next.append(m_n)
            audit = fb["match_audit"]
            n_targets = len(fb["match_audit"])
            wide_sizes = [len(s) for s in fb["ref_sets_wide"]]
            per_frame.append({
                "frame": int(fi),
                "win_frac": round(sum(x > 0 for x in m) / k, 3),
                "win_frac_wide": round(sum(x > 0 for x in m_w) / k, 3),
                "win_frac_next": round(sum(x > 0 for x in m_n) / k, 3),
                "margin": _quantiles(m),
                "audit_min_cands": min(a["n_cands"] for a in audit),
                "audit_max_band": max(a["lp_band"] for a in audit),
                "narrow_set_sizes": sorted(
                    {len(s) for s in fb["ref_sets"]}),
                "wide_set_size_min": min(wide_sizes),
                "wide_set_size_intended": (
                    data["wide_mult"] * n_targets),
            })
        n_frames = len(margins)
        all_wins = [sum(margins[f][j] > 0 for f in range(n_frames))
                    for j in range(k)]
        word_margin = [sum(margins[f][j] for f in range(n_frames)) / n_frames
                       for j in range(k)]
        report["words"][word] = {
            "frames": per_frame,
            "frac_draws_all_frames_win": round(
                sum(w == n_frames for w in all_wins) / k, 3),
            "min_frame_wins_over_draws": min(all_wins),
            "word_margin": _quantiles(word_margin),
        }
        r = report["words"][word]
        print(f"{word:9s} all-frames-win in {r['frac_draws_all_frames_win']:.0%} "
              f"of draws  margin {r['word_margin']['mean']:+.2f} "
              f"draw-interval [{r['word_margin']['draw_lo95']:+.2f}, "
              f"{r['word_margin']['draw_hi95']:+.2f}]", flush=True)
    out = OUT_DIR / in_name.replace(".json", "_analysis.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


def audit_enrich() -> None:
    """Decoded form + baseline readout log-prob per audited target id
    (re-review round 3, item 2). Base prefills only — no injections; the
    scored artifact is not mutated."""
    from ec_frames import FRAMES
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    results = json.loads((OUT_DIR / "ref_robustness.json").read_text())
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    out = {"git": git_state(), "words": {}}
    for word, wblock in results["words"].items():
        frames = {}
        for fi, fb in wblock["frames"].items():
            ids = rt.encode_prompt(FRAMES[int(fi)].format(word))
            lps, _ = readout_lps(rt, lm_head, ids, None, 0.0)
            mean_lp = lps.mean(0)
            frames[fi] = [
                {**a, "token": rt.tokenizer.decode([a["target_id"]]),
                 "baseline_logprob": round(float(mean_lp[a["target_id"]]), 3)}
                for a in fb["match_audit"]]
        out["words"][word] = frames
    path = OUT_DIR / "match_audit_enriched.json"
    path.write_text(json.dumps(out, indent=1))
    for word, frames in out["words"].items():
        worst = min((a for fa in frames.values() for a in fa),
                    key=lambda a: a["n_cands"])
        print(f"{word:9s} worst slot: {worst['token']!r} ({worst['form']}) "
              f"n_cands={worst['n_cands']} "
              f"baseline_lp={worst['baseline_logprob']}")
    print(f"wrote {path}")


def pool_stats() -> None:
    from talkie.tokenizer import build_tokenizer
    from talkie_lens_ui.runtime import TalkieTokenizerAdapter

    tok = TalkieTokenizerAdapter(
        build_tokenizer(WEB_SNAP / "vocab.txt", style="base"))
    pool = build_pool(tok)
    print("pool sizes:", {f: len(pool[f]) for f in FORMS})
    for word in WORDS:
        targets = target_ids_by_form(tok, SENSE_SETS[word]["vintage"])
        forms = {}
        for tid, form in targets.items():
            forms[form] = forms.get(form, 0) + 1
        print(f"{word:9s} {len(targets):3d} target ids  {forms}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pool":
        pool_stats()
    elif mode == "smoke":
        run(WORDS[:1], FRAMES[:2], k_draws=20, out_name="smoke.json")
    elif mode == "run":
        run(WORDS, FRAMES)
    elif mode == "analyze":
        analyze(sys.argv[2] if len(sys.argv) > 2 else "ref_robustness.json")
    elif mode == "audit":
        audit_enrich()
    else:
        raise SystemExit(f"unknown mode {mode!r}")
