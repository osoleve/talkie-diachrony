# E-N Preregistration: held-out word panel for the forward transplant

Status: **FROZEN 2026-07-13** — by the commit that adds this line together
with the completed derivation artifacts (`panel.json`, `sense_sets.json`,
`candidates.json`, fragcheck and senses artifacts) and the full pipeline
including `analyze()`, before any injection episode has run. From this
commit on, changes are permitted only as dated addenda in the Amendments
section.

## Hypothesis

H1 (primary): rotation-mediated LOO-residual transplant delivers
target-specific readout content at matched effective dose more often for
independently derived high-drift words than for rank-matched low-drift
control words.

H2 (secondary): the median paired specificity margin over high-drift panel
words is positive.

The pilot result (E-C/E-L/E-M: atomic, gambling, grid pass; odds fails) does
not enter either hypothesis; pilot words and their sense families are
excluded from the panel.

## Panel derivation (mechanical; no outcome peeking)

Universe: the 26,503 shared single-token words from E-A `drift_scores.pt`,
drift score = `mean_drift` (mean post-rotation cosine across band layers;
lower = more drifted).

Filters, applied in order, no manual vetoes:

1. word in `/usr/share/dict/american-english`; ASCII alphabetic lowercase;
   length ≥ 4;
2. BPE rank ≤ 20,000 in BOTH vocabularies (removes the rarity-drift
   confound documented in E-A/E-G);
3. not in, and not in the same morphological family as (stem-augmented
   shared-prefix rule, `em_ref_robustness.same_family`), any word used in a
   prior experiment: pilot words + sense sets (E-C), E-B HIGH_DRIFT /
   LOW_DRIFT, E-D CLUSTER / CONTROLS / POSITIVE / NEGATIVE, E-E VICE /
   PROMPT_WORDS / GENERIC_NOUNS / CRIME_TARGET / MODERN_TARGET, E-F axis
   seed words;
4. not fragment-dominated, tested in two mechanical stages:
   a. **static:** excluded if any dictionary word that extends the candidate
      (proper prefix) exists as a single leading-space token with a LOWER
      BPE rank (more frequent) in either vocabulary (catches ` whit` /
      *white*, ` carp` / *carpet*);
   b. **completion test:** the static test misses fragments so frequent
      they outrank their own completions (` belie` at web rank 1423 vs
      ` believe` at 2124). For each shortlisted candidate, each model runs
      one prefill with the candidate word-final in the neutral carrier
      frame `FRAMES[0]`; the candidate is excluded if the next-token
      probability mass on word-internal continuations (decoded piece not
      starting with a space or punctuation) exceeds **0.5** in either era.
      A fragment token is usually mid-word, so the model completes it
      (` belie` → `ve`); a standalone word is usually word-final.
      Shortlists: the top 60 survivors by drift (high arm) and the 6
      nearest-rank low-drift candidates per anchor (low arm — deep enough
      to absorb expected sense-set attrition without re-running models),
      extended mechanically if exclusions exhaust them. Applied uniformly to both
      arms — a fragment in the low arm would spuriously suppress its pass
      rate, which is anti-conservative for H1.

Selection (from filter-4b-passed candidates only):

- **High-drift arm (N=12):** the 12 lowest-drift-score passed survivors.
- **Low-drift control arm (N=6):** from the passed survivors in the top
  quartile of drift score (least drifted), greedily select the nearest
  web-BPE-rank match to every second high-drift pick (ranks 1,3,5,7,9,11),
  without replacement.

The derived panel is recorded in `panel.json` and frozen. Reviewing the
derived list for *procedural* errors (e.g. a leaked family) before freezing
is permitted; swapping words by judgment is not — a bad list means fixing
the rule and re-deriving, documented in Amendments.

## Sense-set derivation (algorithmic; replaces hand sets)

For each panel word, both models run J-lens readouts over the 6
**derivation frames** (`en_panel.DERIVATION_FRAMES`; top-100 tokens per
band layer, union over layers and frames, max logit tracked; E-B's
procedure). The derivation frames are disjoint from the 8 evaluation
frames (`ec_frames.FRAMES`) so the derived target vocabulary is not
tailored to the contexts in which transfer is scored. (The filter-4b
completion test does use evaluation frame 0, which is acceptable: it emits
no target vocabulary and gates panel membership symmetrically across
arms.) The vintage-specific target vocabulary is

    (vintage readout tokens) − (web readout tokens)

as a **strict set difference** (any appearance in the web readout union
removes the word — F5 precedent, no tunable margin), dictionary-filtered,
family-excluded against the panel word, restricted to tokens with at least
one single-token web-vocab form, ranked by vintage max logit, capped at 24
words. Stored in `sense_sets.json` with full provenance. To avoid an
attrition/refill loop across model loads, readouts are derived up front for
ALL fragcheck-passed candidates (not just the provisional arms); refill
then never requires revisiting the vintage model.

**Reference-matching floor (learned from E-M):** for each target id and
evaluation frame, the base (uninjected) prefill — outcome-free — is used
to count same-form reference candidates with the baseline-log-prob band
widened at most `MAX_WIDEN_EN = 3` times (~2.5 nats). A target id with
fewer than `MIN_CANDS_EN = 20` candidates in any frame is **excluded from
the scored target set** and recorded with its decoded form and baseline
log-prob. E-M's silent widening to 8.5 nats with 2 candidates (bare
`iron`) is not repeated: no widening beyond the cap occurs at run time.

**Word exclusion and attrition:** a panel word is dropped (before any
injection) if its derived set yields fewer than 8 single-token web-vocab
target ids after bare/space × lower/cap form expansion and the matching
floor. Because low-drift controls may attrition at a different rate than
high-drift words (their vintage-minus-web readout difference is small by
construction), attrition is handled as follows:

- Sense derivation, the matching floor, and any attrition all complete
  BEFORE the freeze; both arms are refilled mechanically to full size
  (high: next passed survivors in drift order; low: next nearest-rank
  passed candidates), extending the fragcheck shortlist mechanically if
  exhausted. Arm-level attrition counts and reasons are recorded in
  `sense_sets.json` and reported.
- After the freeze no refill occurs: a word dropped by any post-freeze
  rule shrinks its arm and is reported.
- **Minimum usable panel:** the H1 confirmatory test runs only if at least
  9 high-drift and 5 low-drift words remain usable at analysis time;
  otherwise the panel is declared underpowered, all per-word results are
  reported, and no confirmatory verdict is claimed.
- **Low-arm exhaustion fallback:** if fewer than 5 low-drift candidates
  EVER pass sense-set derivation (even after mechanically extending the
  refill pool) — plausible, since low drift means overlapping readouts by
  construction — then H1 is declared untestable as designed and only H2
  plus per-word results are reported. The low arm's bar is NOT lowered
  asymmetrically and no substitute control arm is improvised post hoc.

## Intervention

Forward direction only (vintage → web), mirroring E-L/E-M. Per word:

- Leave-panel-out Procrustes: rotation refit excluding ALL panel and pilot
  words from the correspondence (extends E-C F0).
- Conditions: `loo_residual` at ratio 0.15; `sham_residual`,
  `raw_residual`, and 2 random ⊥-own controls, each dose-matched by
  bisection to that (word, frame)'s LOO next-token KL (tolerance 10%,
  ratio cap 1.5) — exactly `el_matched_dose.match_dose`.
- **Cell exclusion rule:** control cells that saturate (cannot reach target
  KL at ratio 1.5) are excluded from margins and counted. A word with > 2
  saturated frames for any control family is reported separately and does
  not count toward either arm's denominator.

## Endpoints and decision rules

Scoring is E-M's matched-reference machinery, K = 200 draws per
(word, frame), sets shared across conditions (paired margins), both
size-matched and wide variants, exact ids stored.

- **Per-word primary endpoint:** mean over frames of the paired margin
  (LOO@0.15 dspec − best-control dspec), with the central 95%
  reference-draw interval (a sensitivity interval over reference choice,
  not a sampling CI — E-M terminology). The word **passes** iff the
  interval excludes zero from above.
- **H1 decision:** one-sided Fisher exact test on pass counts, high-drift
  arm vs low-drift arm, α = 0.05.
- **H2 decision:** median per-word margin across the high-drift arm > 0,
  assessed by the 95% bootstrap CI over words (10,000 resamples, fixed
  seed) excluding zero.
- **Secondary, reported not gated:** next-token margin (dnext_spec), novel
  readout hits against the derived sense sets, token/char-level fluency,
  dose-response at 0.05/0.08/0.30, dose economics (matched ratios), and
  **multi-seed sampled generation** (3 fixed seeds, temperature 0.7, 24
  tokens, for LOO@0.15 and every matched control per frame — "best" is not
  identifiable at run time; fluency and sense-hit counts over samples —
  closes the outstanding multi-seed behavioral item from the E-C review at
  report level).

All seeds are fixed constants in `en_panel.py`. No interim analyses: the
first execution of `analyze` on the full artifact is the confirmatory
readout.

## Interpretation commitments

- H1 pass + H2 pass: the transplant effect generalizes beyond the pilot;
  drift magnitude predicts transplantability.
- H1 pass + H2 fail: transplantability is real but weaker than the pilot
  suggested; report effect size honestly.
- H1 fail: the pilot result does not generalize under blinded derivation;
  E-C/E-L/E-M stand as exploratory case studies only, and FINDINGS.md is
  updated to say so.
- Low-drift arm passing at a high rate (≥ 3/6): the specificity contrast
  measures something other than sense drift; the transplant claim is
  suspended pending diagnosis.

## Compute plan

~18 words × 8 frames × (1 base + 4 LOO doses + 4 matched controls)
episodes, with greedy + 3-seed sampled generation, plus ~6 bisection probes
per control cell and prefill-only E-M scoring: the word list is split
deterministically across elsie-1 and elsie-2 (each node runs the same code
on its half; a merge step concatenates the two git-stamped partial
artifacts). Artifacts land in `artifacts/en_panel_<date>/`; every artifact
stamps git state and script sha256 at run time.

## Pre-freeze revision history

Recorded for transparency; pre-freeze edits do not require amendments.

- 2026-07-13: filter 4 added (fragment dominance, static + completion
  test) after the first derivation surfaced BPE-fragment artifacts
  (`belie`, `whit`, `tong`).
- 2026-07-13: external-review round 3 — derivation frames made disjoint
  from evaluation frames; reference-matching floor added (no silent band
  widening past ~2.5 nats / 20 candidates, learned from E-M's bare-`iron`
  slot); attrition policy with pre-freeze mechanical refill and a minimum
  usable panel size; interval terminology aligned with E-M
  (reference-draw sensitivity intervals).

## Amendments

### Amendment 1 — 2026-07-13 (post-collection, pre-analysis; external review, `PRE_ANALYSIS_CHECKLIST.md`)

Adopted after both collection runs exited and before any margin, pass
count, or endpoint was computed. No change to collected data, panel
membership, target/sense sets, reference draws, injection vectors/ratios,
hypotheses, alpha, the margin definition, or the minimum-panel rule.
`en_panel.py` remains byte-identical to the freeze (sha256 `70b551ac…`);
its `analyze()` is superseded, before first execution, by
`en_analysis.py`:

1. **Median correction (H2).** The frozen code used the upper-middle order
   statistic; the amended analysis uses the conventional median (even n:
   mean of the two middle values), identically for the observed statistic
   and every bootstrap resample.
2. **tol_miss handling (previously undefined).** Control cells with
   `match_status = tol_miss` are excluded from matched-dose margins
   (alongside `saturated`), counted and reported per word and family, and
   trigger the same word-level flag (>2 affected frames in any control
   family ⇒ excluded from H1 denominators, reported separately). (In the
   collected data: zero tol_miss and zero saturated cells, 576/576
   matched.)
3. **Completeness guard.** The analysis refuses to run unless the
   outcome-blind structural validator (`en_validate.py`) passes complete:
   all 18 frozen words, frames 0–7, all conditions, 200 draws per frame,
   frozen script sha and freeze-lineage commit stamps, matching-floor and
   KL-tolerance checks, finite numerics.
4. **Multi-seed secondary reporting completed as promised:** per-sample
   token distinct-1/2/3, repetition rate, max run, generated length, EOS
   rate, and sense-word hit fraction, for LOO@0.15 and every control.

Tests: `en_stats_tests.py` (29 checks). Two-node merge: `en_merge.py`
(no-clobber, hash-verified; `merge_inventory.json`).

- `en_analysis.py` sha256:
  `e7489456cf1a6fd4183941bfab22c8a9d507033d28d692924ff68140ece6bc5f`
- `en_validate.py` sha256:
  `f01c5435c791ceb85e0068bb3e74c53d3ac0ad9e3c7156c9c5942a480a5f5b75`

### Amendment 2 — 2026-07-13 (pre-analysis; final external-review pass)

Still before any endpoint computation; analysis/validation code and
archival only. No change to data, endpoints, or hypotheses.

1. **Sampled sense-hit tokenization** (secondary multi-seed reporting
   only): whitespace split missed punctuation-adjacent hits
   (`molecule,` ≠ `molecule`); replaced with ASCII word-regex extraction.
   Does not touch H1/H2.
2. **Validator hardening**: exactly 200 wide reference draws now required
   per frame (the collected data satisfies this everywhere; the assertion
   is future refusal safety).
3. **Archival**: `validator_report.json` + `validator_stdout.txt`
   (18/18 words, 0 errors, 0 notes), `run_timing.json` (per-node
   completion bounds reconstructed from artifact mtimes; node-b relaunch
   after an incomplete cache sync documented — no partial word files were
   accepted), and the saved one-time confirmatory command:
   `.venv/bin/python en_analysis.py`.
4. Tests extended to 32 checks (sense-hit through punctuation, no
   substring false-hits, wide-draw count refusal).

- `en_analysis.py` sha256 (amended):
  `a1d687e1277784f4a7f7b2f6c81d10ae7f33aa139f3b798c246c1c25e6dbe3f6`
- `en_validate.py` sha256 (amended):
  `80883bdc48b5d7a07c1722b223de17d3b426fbecbd4a7b60b33f6912ef894bb1`
