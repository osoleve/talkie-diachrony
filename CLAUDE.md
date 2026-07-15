# diachrony/ — working notes for Claude

Jacobian-lens experiments on two 13B Talkie models differing only in
training-corpus era (pre-1931 vs modern web). Read `README.md` for the
science; `FINDINGS.md` is the canonical record of every result, number, and
caveat. This file is operational knowledge.

## Conventions

- **Experiment letters.** Each experiment is `e<letter>_*.py` (E-A … E-R so
  far). A new experiment gets the next letter, its own
  `artifacts/e<letter>_<name>_<YYYYMMDD>/` directory, and a FINDINGS.md
  section. Follow-ups within an experiment share its letter
  (`ec_falsify.py`, `ec_frames.py`).
- **Script shape.** Module docstring states the hypothesis/design and cites
  the review item it answers; constants up top; CLI modes via
  `sys.argv[1]` (typically `smoke | run | analyze`, one mode per model
  load). Heavy imports live inside functions so tokenizer-only modes stay
  cheap.
- **Artifacts.** Tracked JSON for everything a figure or claim rests on;
  `*.pt` tensors are regenerable and gitignored. Every artifact embeds
  `git_state()`: commit, dirty flag, and (since E-M round 3) the script's
  own sha256. `make_manifest.py` hashes artifacts into `manifest.json` —
  rerun it after adding artifacts. Never make the manifest self-reference
  its containing commit.
- **Reporting language.** Spread over reference draws is a "central 95%
  reference-draw (sensitivity) interval", never a CI; CIs are reserved for
  sampling/bootstrap uncertainty over words or prompts. Report saturation,
  attrition, and any silently-capped coverage; state per-word results even
  when a headline aggregate exists.
- **External review loop.** Codex reviews land as `*_REVIEW*.md` files;
  address findings point-by-point, verify the reviewer's factual claims
  against artifacts before editing anything, and commit corrections with a
  review-addressing message. Three rounds so far; all upheld on
  verification.

## E-N prereg discipline (readout final 2026-07-13)

`en_panel_prereg.md` was frozen at `b43a3ca`, amended twice pre-analysis
(dated Amendments; `en_panel.py` stayed byte-frozen, sha `70b551ac…`;
`en_analysis.py` superseded its `analyze()` before first execution). The
one-time confirmatory readout: **H1 FAIL (p=0.294), H2 PASS (+1.39
[+0.48, +4.43]), low-arm tripwire fired at 3/6** — the transplant claim
is suspended pending diagnosis and E-C/E-L/E-M are exploratory case
studies (see FINDINGS.md E-N). Post-readout discipline: no re-analysis
of E-N with tuned thresholds/targets/exclusions; diagnosis work gets a
new experiment letter and, if confirmatory, its own prereg. The E-N
machinery to reuse: `en_validate.py` (structural validation),
`en_analysis.py` (endpoints), `en_merge.py` (two-node merges),
`en_stats_tests.py` (32 checks).

## Environment

- **Always `.venv/bin/python`** (built by `setup_venv.sh` with uv; pins
  torch 2.12.1+cu130). System python lacks torch.
- **Unified memory (GB10).** Model weights and page cache share one 128GB
  pool. Large rsyncs/file churn evict nothing GPU-visible but can starve a
  model load into `cudaErrorMemoryAllocation` — sequence big I/O and model
  loads, don't overlap them. One 13B bf16 model at a time is comfortable;
  two is not.
- **elsie-2** mirrors the stack at the same paths (`~/mechinterp-play`,
  HF cache). Reach it as `192.168.100.11` (direct 200G link; `elsie-2` in
  /etc/hosts routes over the slow LAN). `uv` is at `~/.local/bin` — not on
  non-interactive ssh PATH. Re-rsync `diachrony/` before any remote run;
  its git stamp comes from the synced `.git`.
- **Dual-node runs** split deterministically (`en_panel.py run a|b`,
  words[0::2]/[1::2]) with per-word checkpoint files under `results/` —
  reruns skip completed words, so crashes are cheap.
- Model snapshots resolve from the local HF hub cache
  (`talkie-lm/talkie-{1930,web}-13b-base`); lenses live in
  `~/mechinterp-play/artifacts/talkie_jlens_pre1931_bridge_20260709/`. The
  retained WikiText foil used by E-Q lives in
  `~/mechinterp-play/artifacts/talkie_jlens_20260709/`.
- **Shared lab notebook.** `lab/index.html` reads the mutable, gitignored
  `lab/live.json` every five seconds, falling back to tracked
  `lab/notebook.json`. On Elsie-1, `diachrony-lab.service` serves it on port
  8791. Keep entries conceptual (questions, decisions, observations,
  caveats), not as command logs; checkpoint durable states into
  `notebook.json`.
- **E-R cloud fits.** `er_mixture_lens_fit.py prepare` freezes two disjoint,
  complementary 233-prompt bridge/WikiText mixtures. On a 4-GPU CUDA pod,
  use `deploy/prime/setup_er_cloud.sh` then `run_er_parallel.sh`; four output
  directories checkpoint independently. The two mixture lenses averaged per
  model should recover the endpoint arithmetic midpoint, so report cloud/
  numerical displacement separately from mixture-to-mixture variation.

## Reusable machinery (prefer these over reimplementing)

- `ec_common.forward_inject` — prefill/step with additive steering at the
  final position; returns (logits, cache, recorded acts).
- `el_matched_dose.match_dose` — log-space bisection to a target
  next-token KL; `single_token_ids`, `_fluency` (token/char-level).
- `em_ref_robustness` — `build_pool` (dictionary reference pool),
  `target_ids_by_form`, `same_family` (stem-augmented; catches
  bets~betting), `set_masses`, `readout_lps`, `git_state`.
- `en_panel.match_candidates_capped` — the prereg-capped reference
  matcher; floor check and run stage must share it.

## Known traps

- **BPE fragment tokens.** Token rank measures string frequency, not word
  frequency; fragments like ` belie` outrank their own completions and
  masquerade as high-drift words. Static extension-rank tests catch mild
  cases; the model completion test (word-final in a neutral frame,
  word-internal continuation mass > 0.5) catches the rest. Readout
  neighborhoods can be fragment-contaminated even when the completion
  test passes (see fart).
- **Bare/capitalized forms of common words** (bare `iron`, `Against`)
  have extreme baseline log-probs and near-empty same-form reference
  pools — hence the E-N matching floor. Don't silently widen bands.
- **Word-level fluency metrics lie** about subword loops; compute from
  `gen_ids`, not decoded text splits.
- The walkthrough notebook (`make_walkthrough.py` →
  `diachrony_walkthrough.ipynb`) covers E-A … E-O. Cell sources need
  `py("""\` openers with a SINGLE backslash and `\\n` inside cell print
  strings — doubled opener backslashes have now bitten two sessions.
  Regenerate + execute after edits (nbclient; jupyter-nbconvert isn't
  installed in the triangle-lab venv).
