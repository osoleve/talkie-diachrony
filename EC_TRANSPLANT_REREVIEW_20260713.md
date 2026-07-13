# Re-review: E-L matched-dose transplant follow-up

Date: 2026-07-13

Reviewed state: `36453b5` (`E-L: matched-dose controls pass — dose confound
closed for 3/4 words`)

Scope: read-only review of `el_matched_dose.py`, `el_invert_controls.py`,
`make_manifest.py`, `manifest.json`, the E-L JSON artifacts, and the revised
claims in `FINDINGS.md`.

## Overall assessment

The revision substantially strengthens the transplant study. The
matched-effective-dose procedure is implemented correctly, inverse control
coverage is complete, provenance is much better documented, and the claims now
separate J-lens readout transfer from coherent generation transfer.

Current evidence assessment:

- `atomic`: strong exploratory result.
- `gambling`: strong exploratory result.
- `grid`: promising, but the decisive continuous score still needs a robustly
  matched reference distribution.
- `odds`: correctly downgraded to the weakest evidence tier.

The larger preregistered word panel remains the main confirmatory step.

## Checks completed

- Repository clean and synchronized with `origin/main` at review time.
- New Python files pass `py_compile`.
- Diff passes `git diff --check`.
- All **128/128** forward controls report `match_status = matched`.
- Maximum relative KL matching error: **9.90%** under the declared 10%
  tolerance.
- Mean relative KL matching error: **4.47%**.
- Probe KL and recorded episode KL agree exactly.
- Inverse LOO strictly beats the best of sham/raw/random in **12/12** cells.

Verified E-L summary at LOO ratio 0.15:

| word | specificity wins | hit wins | hit ties | LOO mean dspec | best-control mean dspec |
|---|---:|---:|---:|---:|---:|
| atomic | 8/8 | 7/8 | 0 | +0.961 | -1.208 |
| gambling | 8/8 | 6/8 | 2 | +1.870 | +0.185 |
| grid | 8/8 | 1/8 | 7 | +1.092 | -0.987 |
| odds | 3/8 | 6/8 | 2 | -0.778 | -0.335 |

## Remaining findings

### P1: Match the specificity reference distribution

The target and reference token sets are constructed differently:

- `single_token_ids()` includes bare, leading-space, lowercase, and capitalized
  target forms.
- `reference_ids()` draws one fixed set of 64 leading-space lowercase tokens.
- The reference pool is alphabetic but not dictionary-filtered. The realized
  set contains BPE fragments such as `writ`, `manag`, `imag`, `carn`, `cate`,
  and `imperson`.

This matters because `dspec = dmass - dref` is now the decisive metric for
`grid`. A single reference set with different token-form and frequency
properties can respond differently for nonsemantic reasons.

Acceptance criteria:

1. Generate many reference sets across independent seeds.
2. Dictionary-filter whole words, consistent with the spectral experiments.
3. Match references to target IDs by token form, BPE rank/frequency, baseline
   log-probability, capitalization/leading-space category, and set size.
4. Exclude all target families from the reference pool.
5. Report the distribution and confidence interval of LOO-minus-best-control
   dspec across reference draws, by word and frame.
6. Store the exact target IDs and reference IDs used in the artifact.

Expected interpretation:

- `atomic` and `gambling` are already supported by absolute target-mass and
  hit-count evidence, so this should be a robustness check for them.
- `grid` should remain provisional until its dspec advantage survives matched
  reference draws.

### P2: Narrow the current grid wording

At LOO ratio 0.15, `grid` has:

- mean target-mass change (`dmass`): **+0.030**;
- mean reference-mass change (`dref`): **-1.063**;
- mean specificity contrast (`dspec`): **+1.092**;
- absolute target mass nonpositive in **5/8** frames;
- hit wins in only **1/8** frames, with seven ties.

The 8/8 dspec wins therefore mean that LOO preserves or suppresses the target
less than the selected reference and controls. At the main dose, they do not
by themselves show a large absolute target-mass increase.

Lower-dose target mass and the saved next-token target scores provide useful
support. Until the reference-distribution check is complete, recommended
wording is:

> Grid survives matched dose on relative specificity and next-token evidence;
> reference-set robustness remains to be established.

Avoid saying the dose confound is fully closed for `grid` on the current dspec
result alone.

### P2: Correct the provenance commit

`manifest.json` records `git_commit = c0b3c64`, which predates the E-L
scaffolding and results. The manifest identifies models and lenses well, but it
does not currently identify the code commit that produced E-L.

Acceptance criteria:

- Record `experiment_code_commit` for the committed code used to run the
  experiment (likely `adb544f`, subject to execution history).
- Record dirty-worktree state at execution time.
- Hash `matched_results.json`, `matched_analysis.json`,
  `invert_controls_fill.json`, and `invert_controls_analysis.json`.
- Record a results commit or release/tag separately after artifacts are
  committed; do not try to make the manifest self-hash its containing commit.

### P3: Strengthen fluency measurement

The current `_fluency()` operates on whitespace-split decoded text. It can miss
subword or character loops such as `ridridrid`, and short outputs can receive
misleadingly high distinct-2 scores.

`gen_ids` are already stored. Add:

- token-level distinct-1/2/3;
- repeated-token and repeated-ngram rates;
- maximum token run;
- character n-gram repetition;
- generated-token count and EOS rate.

Until then, describe the reported fluency advantage as preliminary.

### P3: Correct two statements in `FINDINGS.md`

1. The sentence saying controls flip negative and "LOO stays positive" is too
   broad. `odds` is negative on average, and one `grid` frame is negative.
   State that atomic/gambling/grid are positive **on average**, while odds is
   not.
2. The stated `odds` target-KL range is `0.09-0.22`; the artifact range is
   approximately **0.086-0.672**, with one high-KL frame. Report the full range
   or median plus outlier.

The `+1.4-1.7` control target-mass statement should also be labeled as a smoke
observation if it refers only to the initial atomic smoke cells rather than the
full four-word run.

## Status of the original review items

| Original item | Status after E-L |
|---|---|
| Matched-effective-dose controls | Resolved technically; interpretation strong for atomic/gambling, pending reference robustness for grid |
| Inverse raw/random coverage | Resolved, 12/12 strict wins |
| Readout vs generation claim scoping | Resolved |
| Residual terminology | Resolved |
| Statistical independence wording | Resolved |
| Continuous readout scoring | Implemented; reference robustness still open |
| Model/lens provenance | Substantially improved; experiment commit stale |
| Multi-seed behavioral generation | Open |
| Larger preregistered held-out word panel | Open and still the main confirmatory requirement |

## Recommended order of work

1. Run matched, multi-seed reference-set robustness for dspec.
2. Update `grid` wording based on that result.
3. Repair the experiment/result provenance fields and artifact hashes.
4. Upgrade token- and character-level fluency metrics.
5. Run the preregistered larger word panel with blinded or independently
   derived targets and low-drift negative controls.

The E-L result is a meaningful advance. The next pass should focus on making
the specificity contrast itself as carefully controlled as the KL dose.
