"""E-O: register-stripped sense sets — diagnosing the E-N margin (EXPLORATORY).

E-N's confirmatory readout (H1 fail p=0.294, low-arm tripwire at 3/6)
suspended the sense-transplant claim: LOO residuals of low-drift words
deliver "target-specific" content as readily as high-drift words'. The
frozen interpretation: the injectable quantity may be era-specific readout
vocabulary associated with the token — register and BPE-neighborhood
included — rather than drifted senses.

E-O decomposes each E-N word's FROZEN target set into three channels and
asks which channel carries the margin:

  register      appears in the vintage-specific readout vocabulary of
                >= REGISTER_K of N_FILLERS generic era-stable filler words
                (a filler's vintage-minus-web vocabulary IS the register:
                by construction it has no drifted sense of its own).
  neighborhood  orthographic neighbors of the panel word (shared prefix
                >= 3 or Levenshtein <= 2) that survived the stem-family
                exclusion — the fart->farm / cheek->checks channel.
  sense_core    everything else: the candidate drifted-sense content.

Design: NO new injections. Ratios are pinned from the E-N artifact
(controls at their bisected matched dose, LOO at 0.15), episodes are
prefill-only, and each channel gets its own K_DRAWS size-matched reference
draws (E-N's capped matcher; every frozen id already passed the floor).
Margins are paired per draw exactly as in E-N: channel dspec(LOO) - best
control's channel dspec at the same draw.

Predictions written before running:
- Register story (E-N's suggested reading): register-channel margins
  positive in BOTH arms; sense_core margins ~ 0 everywhere; fart/cheek
  margins live in the neighborhood channel.
- Sense story survives: sense_core margins positive specifically in the
  high arm — the H1 contrast reappears on the stripped channel.
- Mixed outcomes: report per-channel, per-arm; no headline aggregation
  hides a channel.

Status: exploratory diagnosis (per CLAUDE.md post-E-N discipline: new
letter, no confirmatory claim without its own prereg). The analysis plan
above is fixed before the first run; deviations get dated notes here.

Modes: fillers | senses vintage|web | partition | run [a|b|all] | analyze
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "diachrony"))

from em_ref_robustness import (  # noqa: E402
    DICT_PATH, build_pool, same_family, set_masses,
)
from en_panel import (  # noqa: E402
    DERIVATION_FRAMES, LENS_DIR, SENSE_TOP_K,
    match_candidates_capped,
)

EN_DIR = BASE / "diachrony/artifacts/en_panel_20260713"
OUT_DIR = BASE / "diachrony/artifacts/eo_register_strip_20260713"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FILLERS = 20         # generic era-stable words defining the register pool
FILLER_MIN_LEN = 6     # excludes function words that break the nominal
                       # frame slot ("the their"); fixed before first run
REGISTER_K = 3         # token is "register" if in >= K fillers' vintage sets
K_DRAWS = 200
SEED = 2026
NEIGHBOR_PREFIX = 3    # shared-prefix threshold for the neighborhood channel
NEIGHBOR_LEV = 2       # Levenshtein threshold
CHANNELS = ("register", "neighborhood", "sense_core")
LOO_RATIO = 0.15


def _git_state() -> dict:
    import hashlib

    def g(*a):
        return subprocess.run(["git", "-C", str(BASE / "diachrony"), *a],
                              capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"),
            "worktree_dirty": bool(g("status", "--porcelain")),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}


def _lev(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > NEIGHBOR_LEV:
        return NEIGHBOR_LEV + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _is_neighbor(token: str, word: str) -> bool:
    p = 0
    for x, y in zip(token, word):
        if x != y:
            break
        p += 1
    return p >= NEIGHBOR_PREFIX or _lev(token, word) <= NEIGHBOR_LEV


def fillers() -> None:
    """N_FILLERS least-drifted E-N survivors (static filters already
    applied there), excluding the panel. Their vintage-specific readout
    vocabulary defines the register pool. -> fillers.json"""
    cand = json.loads((EN_DIR / "candidates.json").read_text())
    ss = json.loads((EN_DIR / "sense_sets.json").read_text())
    panel = set(ss["arms"]["high"] + ss["arms"]["low"])
    pool = [r for r in cand["survivors"]
            if r["word"] not in panel and len(r["word"]) >= FILLER_MIN_LEN]
    pool.sort(key=lambda r: -r["drift_cos"])          # least drifted first
    picks = pool[:N_FILLERS]
    out = {"git": _git_state(),
           "params": {"n_fillers": N_FILLERS,
                      "filler_min_len": FILLER_MIN_LEN},
           "note": ("filler fragcheck skipped (exploratory); fillers are "
                    "static-fragment-filtered via the E-N candidates file"),
           "fillers": picks}
    (OUT_DIR / "fillers.json").write_text(json.dumps(out, indent=1))
    print("fillers:", [(r["word"], r["drift_cos"]) for r in picks])
    print(f"wrote {OUT_DIR / 'fillers.json'}")


def senses(era: str) -> None:
    """Filler readouts over DERIVATION_FRAMES, one era (en_panel.senses
    loop over the filler list). -> eo_senses_<era>.json"""
    import torch.nn.functional as F
    from talkie_lens_ui.runtime import TalkieJLensRuntime, forward_with_cache

    name = {"vintage": "talkie-1930-13b-base",
            "web": "talkie-web-13b-base"}[era]
    rt = TalkieJLensRuntime.load(name, LENS_DIR / f"{name}/jacobian_lens.pt")
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    words = [r["word"] for r in
             json.loads((OUT_DIR / "fillers.json").read_text())["fillers"]]
    out = {"git": _git_state(), "era": era, "frames": DERIVATION_FRAMES,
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
    (OUT_DIR / f"eo_senses_{era}.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT_DIR / f'eo_senses_{era}.json'}")


def partition() -> None:
    """Three-way channel partition of each E-N word's FROZEN target set.

    Tokenizer-only. The frozen sense words and target ids come from
    sense_sets.json and are not altered — only labeled. -> partition.json
    """
    from ea_dictionary_geometry import WEB_SNAP
    from talkie.tokenizer import build_tokenizer
    from talkie_lens_ui.runtime import TalkieTokenizerAdapter

    tok = TalkieTokenizerAdapter(
        build_tokenizer(WEB_SNAP / "vocab.txt", style="base"))
    ss = json.loads((EN_DIR / "sense_sets.json").read_text())
    sv = json.loads((OUT_DIR / "eo_senses_vintage.json").read_text())["readouts"]
    sw = json.loads((OUT_DIR / "eo_senses_web.json").read_text())["readouts"]
    dictionary = {
        w for line in DICT_PATH.read_text().splitlines()
        if (w := line.strip()).isascii() and w.isalpha() and w.islower()
    }
    # register pool: token -> number of fillers whose vintage-specific
    # vocabulary contains it. UNCAPPED strict difference: the panel's
    # SENSE_CAP=24 keeps each word's top-scored (most word-specific)
    # readouts, which is exactly wrong for the register pool — the shared
    # era vocabulary sits below the cap and the pool degenerates (8 tokens
    # on the first, capped pass). Same dictionary + family rules otherwise.
    counts: dict[str, int] = {}
    for f in sv:
        specific = {t for t in sv[f]
                    if t not in sw[f] and t in dictionary
                    and not same_family(t, f)}
        for t in specific:
            counts[t] = counts.get(t, 0) + 1
    register_pool = {t for t, c in counts.items() if c >= REGISTER_K}

    out = {"git": _git_state(),
           "params": {"register_k": REGISTER_K,
                      "register_pool_rule": "uncapped strict difference",
                      "neighbor_prefix": NEIGHBOR_PREFIX,
                      "neighbor_lev": NEIGHBOR_LEV},
           "register_pool_size": len(register_pool),
           "register_pool": sorted(register_pool),
           "words": {}}
    for w, rec in ss["words"].items():
        if w not in ss["arms"]["high"] + ss["arms"]["low"]:
            continue
        chan: dict[str, list[str]] = {c: [] for c in CHANNELS}
        for s in rec["sense_words"]:
            if _is_neighbor(s, w):
                chan["neighborhood"].append(s)
            elif s in register_pool:
                chan["register"].append(s)
            else:
                chan["sense_core"].append(s)
        # expand to the frozen ids: decode each id, match to its sense word
        ids_by_chan: dict[str, dict[str, str]] = {c: {} for c in CHANNELS}
        for tid, form in rec["target_ids"].items():
            t = tok.decode([int(tid)]).strip().lower()
            for c in CHANNELS:
                if t in chan[c]:
                    ids_by_chan[c][tid] = form
                    break
        out["words"][w] = {
            "arm": "high" if w in ss["arms"]["high"] else "low",
            "channels": chan,
            "ids": ids_by_chan,
            "n_ids": {c: len(ids_by_chan[c]) for c in CHANNELS},
        }
        print(f"{w:12s} " + "  ".join(
            f"{c}:{len(chan[c]):2d}w/{len(ids_by_chan[c]):2d}id"
            for c in CHANNELS), flush=True)
    (OUT_DIR / "partition.json").write_text(json.dumps(out, indent=1))
    print(f"register pool: {len(register_pool)} tokens")
    print(f"wrote {OUT_DIR / 'partition.json'}")


def run(node: str = "all") -> None:
    """Prefill-only channel re-scoring of every E-N (word, frame, cond)
    cell. Ratios pinned from the E-N artifact; per-channel size-matched
    reference draws via the capped matcher. -> results_eo/<word>.json"""
    import torch.nn.functional as F
    from ec_common import forward_inject
    from ec_frames import FRAMES
    from talkie_lens_ui.runtime import TalkieJLensRuntime

    part = json.loads((OUT_DIR / "partition.json").read_text())
    ss = json.loads((EN_DIR / "sense_sets.json").read_text())
    panel = ss["arms"]["high"] + ss["arms"]["low"]
    my_words = {"all": panel, "a": panel[0::2], "b": panel[1::2]}[node]
    payload = torch.load(EN_DIR / "panel_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    lm_head = rt.native_model.lm_head_gain(rt.native_model.lm_head)
    pool = build_pool(rt.tokenizer)
    res_dir = OUT_DIR / "results_eo"
    res_dir.mkdir(exist_ok=True)

    def vecs(word, condition):
        return {l: payload["vectors"][word][l][condition] for l in layers}

    @torch.inference_mode()
    def lps_of(ids, inject, ratio):
        _, _, acts = forward_inject(rt.native_model, ids, inject=inject,
                                    ratio=ratio, record_layers=rt.layers)
        rows = []
        for layer in rt.layers:
            t = acts[layer][0] @ rt._jacobians[layer].T
            nrm = F.rms_norm(t, (t.shape[-1],))
            rows.append(F.log_softmax(
                F.linear(nrm.to(lm_head.dtype), lm_head).float(), -1))
        return torch.stack(rows)

    for word in my_words:
        out_path = res_dir / f"{word}.json"
        if out_path.exists():
            print(f"{word}: exists, skipping", flush=True)
            continue
        wi = panel.index(word)
        prec = part["words"][word]
        en_res = json.loads((EN_DIR / f"results/{word}.json").read_text())
        sense = set(ss["words"][word]["sense_words"])
        wpool = {f: {i: t for i, t in pool[f].items()
                     if not same_family(t, word)
                     and not any(same_family(t, s) for s in sense)}
                 for f in pool}
        chan_ids = {c: {int(t): f for t, f in prec["ids"][c].items()}
                    for c in CHANNELS if prec["n_ids"][c] > 0}
        wout = {"git": _git_state(), "word": word, "arm": prec["arm"],
                "channels": {c: sorted(chan_ids[c]) for c in chan_ids},
                "frames": {}}
        for fi, frame in enumerate(FRAMES):
            ids = rt.encode_prompt(frame.format(word))
            base_lps = lps_of(ids, None, 0.0)
            mean_lp = base_lps.mean(0)
            gen = torch.Generator().manual_seed(SEED + 1000 * wi + fi)
            draws, audits = {}, {}
            for c, targets in chan_ids.items():
                per_target = []
                for tid, form in sorted(targets.items()):
                    cands, audit = match_candidates_capped(
                        tid, form, wpool, mean_lp)
                    per_target.append(cands)
                    audits.setdefault(c, []).append(audit)
                sets = []
                for _ in range(K_DRAWS):
                    used, out_s = set(), []
                    for cands in per_target:
                        for j in torch.randperm(
                                len(cands), generator=gen).tolist():
                            if cands[j] not in used:
                                used.add(cands[j])
                                out_s.append(cands[j])
                                break
                    sets.append(sorted(out_s))
                draws[c] = sets

            def score(lps):
                rec = {}
                for c, targets in chan_ids.items():
                    tt = torch.tensor(sorted(targets), device=lps.device)
                    rec[c] = {
                        "target_mass": float(
                            lps[:, tt].logsumexp(-1).mean(0)),
                        "ref_mass": [round(float(v), 4) for v in
                                     set_masses(lps, draws[c])],
                    }
                return rec

            fblock = {"draws": {c: draws[c] for c in draws},
                      "match_audit": audits,
                      "none": score(base_lps), "conditions": {}}
            fblock["conditions"]["loo"] = score(
                lps_of(ids, vecs(word, "loo_residual"), LOO_RATIO))
            for cname, rec in en_res["frames"][str(fi)]["controls"].items():
                fblock["conditions"][cname] = score(
                    lps_of(ids, vecs(word, rec["source_cond"]),
                           rec["ratio"]))
            wout["frames"][fi] = fblock
            print(f"{word:12s} frame{fi} channels="
                  f"{{{', '.join(f'{c}:{len(chan_ids[c])}' for c in chan_ids)}}}",
                  flush=True)
        out_path.write_text(json.dumps(wout, indent=1))
        print(f"wrote {out_path}", flush=True)


def analyze() -> None:
    """Per-channel paired margins; arm x channel aggregates.
    -> eo_analysis.json"""
    part = json.loads((OUT_DIR / "partition.json").read_text())
    ss = json.loads((EN_DIR / "sense_sets.json").read_text())
    panel = ss["arms"]["high"] + ss["arms"]["low"]

    def quantiles(xs):
        s = sorted(xs)
        q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
        return {"mean": round(sum(xs) / len(xs), 3),
                "draw_lo95": round(q(0.025), 3),
                "draw_hi95": round(q(0.975), 3)}

    report = {"git": _git_state(),
              "interval_note": "central 95% reference-draw sensitivity "
                               "intervals (per E-M/E-N terminology)",
              "words": {}, "arm_channel": {}}
    missing = [w for w in panel
               if not (OUT_DIR / "results_eo" / f"{w}.json").exists()]
    if missing:
        raise SystemExit(f"REFUSED: missing results for {missing}")
    acc: dict[tuple, list] = {}
    for w in panel:
        wr = json.loads((OUT_DIR / "results_eo" / f"{w}.json").read_text())
        wrep = {"arm": wr["arm"], "n_ids": part["words"][w]["n_ids"],
                "channels": {}}
        for c in wr["channels"]:
            margins = []
            for fi, fb in sorted(wr["frames"].items(),
                                 key=lambda x: int(x[0])):
                base = fb["none"][c]

                def dspec(rec):
                    dm = rec[c]["target_mass"] - base["target_mass"]
                    return [dm - (r - b) for r, b in
                            zip(rec[c]["ref_mass"], base["ref_mass"])]

                loo = dspec(fb["conditions"]["loo"])
                ctrls = [dspec(fb["conditions"][k])
                         for k in fb["conditions"] if k != "loo"]
                margins.append(
                    [l - max(cs) for l, *cs in zip(loo, *ctrls)])
            nf, k = len(margins), len(margins[0])
            wm = [sum(m[j] for m in margins) / nf for j in range(k)]
            q = quantiles(wm)
            wrep["channels"][c] = {**q, "positive": q["draw_lo95"] > 0}
            acc.setdefault((wr["arm"], c), []).append(q["mean"])
        report["words"][w] = wrep
        print(f"{w:12s} {wr['arm']:4s} " + "  ".join(
            f"{c}:{wrep['channels'][c]['mean']:+.2f}"
            f"{'*' if wrep['channels'][c]['positive'] else ' '}"
            for c in wr["channels"]), flush=True)
    for (arm, c), vals in sorted(acc.items()):
        report["arm_channel"][f"{arm}/{c}"] = {
            "n_words": len(vals),
            "mean_of_means": round(sum(vals) / len(vals), 3),
            "n_positive_words": sum(v > 0 for v in vals),
        }
    print("\narm x channel (mean of per-word margin means):")
    for k, v in report["arm_channel"].items():
        print(f"  {k:22s} {v['mean_of_means']:+.3f} "
              f"({v['n_positive_words']}/{v['n_words']} words positive)")
    (OUT_DIR / "eo_analysis.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {OUT_DIR / 'eo_analysis.json'}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "senses":
        senses(sys.argv[2])
    elif mode == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        {"fillers": fillers, "partition": partition,
         "analyze": analyze}[mode]()
