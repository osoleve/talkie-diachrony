# E-N pre-analysis checklist

Purpose: protect the frozen E-N confirmatory analysis from an incomplete
two-node merge, provenance drift, or an implementation mistake discovered
after data collection began.

Do not calculate per-word margins, pass counts, H1, or H2 until every required
item below is complete. Operational checks such as file counts, hashes, schema,
reference-set sizes, and KL-match tolerances are allowed before unblinding.

## 0. While collection is running

- [ ] Do not stop either healthy `en_panel.py run` process.
- [ ] Do not modify `en_panel.py`, the frozen derivation artifacts, target
      sets, vectors, or `en_panel_prereg.md` while collection is active.
- [ ] Do not run `en_panel.py analyze`, even on a partial directory.
- [ ] Do not calculate or inspect dspec margins, word passes, arm pass rates,
      H1, or H2.
- [ ] Do not change branches or rewrite history on either compute node.
- [ ] Avoid new commits until collection finishes. A changed `HEAD` is visible
      to the per-word provenance stamp even if the experiment script is
      unchanged.

Frozen experiment identity:

- Freeze commit: `b43a3cae253df862dd9d460de1b2006870cef31c`
- Frozen `en_panel.py` SHA-256:
  `70b551ac2edfc02c6f62c4cfeb24e31150c8efe12e9fc759dba230740a063a6a`
- Expected arms: 12 high-drift words and 6 low-drift words.
- Expected total: 18 word result files, 8 frames per word.

Note: documentation-only commit `2d52166` was created on `elsie-1` after the
freeze and after collection started. A result may therefore stamp either the
freeze commit or a documented descendant. The script hash is the controlling
identity. For every stamped descendant commit, verify that
`git diff b43a3ca..<commit> -- en_panel.py` is empty.

## 1. Confirm both runs finished normally

- [ ] `elsie-1` node-a process exited successfully.
- [ ] `elsie-2` node-b process exited successfully.
- [ ] Preserve `run_a.log` and `run_b.log` before any rerun.
- [ ] Search both logs for `Traceback`, `Error`, `Killed`, `OOM`, `NaN`,
      `tol_miss`, and `saturated`.
- [ ] Confirm each assigned word ends with a `wrote .../results/<word>.json`
      line.
- [ ] Record start/end times, node name, final commit, and script hash.
- [ ] If a node was restarted, record why and verify checkpoint skipping did
      not accept a truncated JSON file.

## 2. Merge node-b results into elsie-1 without overwriting

- [ ] On each node, list result filenames, sizes, and SHA-256 hashes.
- [ ] Compare filenames to the deterministic split in `en_panel.py`.
- [ ] Copy the nine node-b JSON files into the elsie-1 `results/` directory
      using a no-clobber procedure.
- [ ] Abort on duplicate filenames rather than overwriting either copy.
- [ ] Recompute hashes after transfer and compare with the source hashes.
- [ ] Preserve a tracked merge inventory containing source node, filename,
      bytes, and SHA-256.
- [ ] Confirm exactly the 18 frozen panel words are present—no missing,
      duplicate, extra, temporary, or zero-byte files.

## 3. Run an outcome-blind structural validator

The validator must refuse analysis unless every check passes and must not
compute semantic margins or pass/fail outcomes.

- [ ] Every JSON parses completely.
- [ ] Every file's `word`, `arm`, and `target_ids` match frozen
      `sense_sets.json`.
- [ ] Every file records the frozen script SHA-256 above.
- [ ] Every stamped Git commit is either the freeze commit or a documented
      descendant with an empty `en_panel.py` diff from the freeze.
- [ ] Every word has exactly frames `0` through `7`.
- [ ] Every frame has `none`, all four LOO doses, and all four control
      families.
- [ ] Every frame contains exactly 200 narrow reference draws.
- [ ] Every narrow reference set has exactly one matched partner per scored
      target ID.
- [ ] Wide-set achieved sizes are recorded; any undersized wide set is
      reported and not silently treated as full size.
- [ ] Every reference ID is outside the excluded word/sense families.
- [ ] Every matching audit has at least `MIN_CANDS_EN = 20` candidates and
      remains within the preregistered widening cap.
- [ ] Every condition has the expected greedy generation; LOO@0.15 and all
      matched controls also have exactly three fixed-seed samples.
- [ ] All numeric fields are finite—no NaN or infinity.

## 4. Validate effective-dose matching without inspecting outcomes

- [ ] For every control cell, recompute relative KL error:
      `abs(control_kl - target_kl) / target_kl`.
- [ ] Confirm every `matched` cell is within the declared 10% tolerance.
- [ ] List every `tol_miss` and `saturated` cell by word, frame, and control
      family without calculating semantic margins.
- [ ] Do not treat `tol_miss` as matched. Resolve its analysis handling in the
      dated addendum below.
- [ ] Confirm probe KL agrees with the recorded full-episode KL.

## 5. Commit a dated analysis-only addendum before first analysis

The following corrections were identified after freeze but before confirmatory
analysis. They do not alter collected activations, targets, reference draws,
conditions, or primary endpoints. Record them in the Amendments section of
`en_panel_prereg.md`, update only validation/analysis code, and commit the
addendum before running `analyze`.

- [ ] Replace the current upper-middle H2 statistic with the conventional
      median: for even `n`, average the two middle values. Use the same median
      function for the observed statistic and every bootstrap resample.
- [ ] Add a hard completeness guard that refuses to analyze unless all 18
      frozen word files and all required frames/conditions pass the structural
      validator.
- [ ] Define `tol_miss` handling. Recommended: exclude the affected control
      cell from matched-dose margins, count and report it separately, and apply
      a preregistered word-level flag analogous to saturation. Do not silently
      include it as a matched control.
- [ ] Complete the promised multi-seed secondary reporting for LOO and every
      control: token distinct-n, repetition rate, maximum run, generated
      length/EOS, and fraction of samples containing a derived sense word.
- [ ] Add tests for even/odd medians, bootstrap use of the same median,
      Fisher-tail calculation, incomplete-result refusal, malformed JSON,
      commit/script mismatch, KL tolerance, `tol_miss`, and saturation.
- [ ] Record the amended analysis script SHA-256 and commit separately from
      the frozen collection-script identity.

Do not change:

- frozen words or arms;
- target/sense sets;
- reference draws;
- injection vectors or ratios;
- H1/H2 hypotheses or alpha;
- the per-word primary margin definition;
- the minimum usable-panel rule;
- collected result JSON files.

## 6. Final pre-unblinding gate

- [ ] Both raw logs are preserved.
- [ ] Merge inventory and all hashes verify.
- [ ] Structural validator passes with zero unexplained exceptions.
- [ ] No `panel_analysis.json` exists from a partial or test execution.
- [ ] Dated amendment and analysis tests are committed.
- [ ] The analysis worktree contains no unrelated changes.
- [ ] Confirm at least 9 usable high-drift and 5 usable low-drift words after
      the preregistered saturation/invalid-cell rules; otherwise report the
      preregistered underpowered/untestable fallback and do not claim H1.
- [ ] Save the exact command that will perform the one confirmatory analysis.
- [ ] Have one person verify this checklist before executing that command.

## 7. Run the confirmatory analysis once

- [ ] Run the outcome-blind validator first and archive its output.
- [ ] Run `en_panel.py analyze` exactly once on the complete merged result set.
- [ ] Immediately preserve `panel_analysis.json`, stdout/stderr, command,
      timestamp, Git commit, analysis-script hash, and input merge inventory.
- [ ] Do not tune thresholds, target sets, reference matching, exclusions, or
      wording after viewing H1/H2.

## 8. Report and archive

- [ ] Report every word, including failures and flagged/excluded words.
- [ ] Report arm denominators, attrition, saturation, `tol_miss`, and missing
      cells explicitly.
- [ ] Report H1 and H2 exactly as preregistered, regardless of outcome.
- [ ] Clearly distinguish reference-draw sensitivity intervals from bootstrap
      sampling confidence intervals.
- [ ] Report multi-seed behavioral results as secondary evidence.
- [ ] Update `FINDINGS.md` according to the frozen interpretation commitments.
- [ ] Hash and register all raw results, logs, merge inventory, validator
      output, analysis artifact, and amended analysis code in `manifest.json`.
- [ ] Commit the complete result record without rewriting the freeze or
      addendum history.
