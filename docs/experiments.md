# Guide to the experiments

[Overview](../README.md) · [Word atlas](words.md) · [Notebook](../diachrony_walkthrough.ipynb) · [Research record](../FINDINGS.md)

Experiment letters identify runs in the archive. You can follow a question
across several runs without reading the scripts in alphabetical order.

## Words in context

| Question | Code | Data |
|---|---|---|
| **E-D** Which neighbors change around *odds*, *hazard* and *probability*? | [Valence and neighbors](../ed_valence_drift.py) · [Prompted comparison](../ed2_valence_dynamic.py) | [Neighbors and valence](../artifacts/ed_20260712/static_valence.json) · [Crime axis](../artifacts/ed_20260712/crime_axis.json) · [Prompted results](../artifacts/ed_20260712/dynamic_analysis.json) |
| **E-B** Do words with lower static similarity also elicit different vocabulary in context? | [Readouts](../eb_readout_divergence.py) | [All 40 nouns](../artifacts/eb_20260712/analysis.json) · [Raw lists](../artifacts/eb_20260712/) |
| **E-E, E-E2** Can the models share a register? | [Averaged residuals](../ee_register.py) · [Anchor directions](../ee2_axis_transport.py) | [Averaging](../artifacts/ee_register_20260712/register_analysis.json) · [Anchors](../artifacts/ee2_axis_20260712/axis_analysis.json) |

A **neighbor** is another token close to the query direction by cosine
similarity within a model. A **readout** is a list of tokens scored by the
lens at a particular position in a particular prompt. A **continuation** is
text the model actually generated. E-B measures readouts. The steering
pilots below include continuations as a separate kind of evidence.

A tokenizer can split a word into several pieces. Even a string that looks
complete can occur mainly inside other words. The letter-only filter in E-B
keeps some fragments and drops many other tokens, unevenly across models.
In E-D, the original prompted frames fit nouns better than adjectives and
adverbs. See the noun-only discussion in [the research record](../FINDINGS.md).

## Geometry

For each layer ℓ from 27 through 34, the lens estimates how changes in the
hidden state propagate to layer 39, averaged over the same 233 passages.
Multiplying the output weights by this Jacobian gives a **steering dictionary**
`V = U J`. A row describes which small change would increase one token's output
score to first order. The two models have separate tokenizers. E-A compares
only shared byte strings with a leading space followed by at least three
ASCII letters. This leaves 26,503 tokens, including some word fragments.

The orthogonal Procrustes map `R` minimizes the squared difference between
`V R` and `W` on paired, normalized rows of the 1930 and web dictionaries.
E-A tests retrieval on a held-out quarter. Its per-token cosine scores cover
**both** the fit and test rows. Lower cosine means higher measured drift.
BPE merge rank is a proxy for frequency and correlates with that score.

| Experiment | Code | Data |
|---|---|---|
| **E-A** Alignment and retrieval | [Dictionary geometry](../ea_dictionary_geometry.py) | [Per-layer results and raw extremes](../artifacts/ea_20260712/results.json) |
| **E-F, E-F2** Transporting axes between models | [Eight domains](../ef_axis_survey.py) · [Stress tests](../ef2_fail_axes.py) | [Survey](../artifacts/ef_axes_20260712/axis_survey_analysis.json) · [Controls](../artifacts/ef2_fail_20260712/fail_axes_results.json) |
| **E-G, E-H** How drift and coherence of the anchors matter | [Drift deciles](../eg_decile_sweep.py) · [Coherence](../eh_coherence.py) | [Decile sweep](../artifacts/eg_decile_20260712/decile_sweep.json) · [Anchor swaps](../artifacts/eh_coherence_20260712/coherence.json) |
| **E-I** Agreement by principal component | [Layer 31 spectrum](../ei_norm_spectrum.py) | [Spectrum](../artifacts/ei_spectrum_20260712/spectrum.json) |
| **E-J** How the alignment estimator affects agreement | [Whitened fit](../ej_whitened_rotation.py) | [Raw and whitened](../artifacts/ej_whitened_20260712/whitened_control.json) |
| **E-K** How two lens fits on the same model compare | [Split-half fits](../ek_noise_floor_fit.py) · [Analysis](../ek_noise_floor_analysis.py) | [Correlations](../artifacts/ek_noise_floor_20260712/noise_floor_analysis.json) · [Split](../artifacts/ek_noise_floor_20260712/split.json) |

For the layer 31 spectrum, 5,546 tokens were left out of the rotation fit.
For each principal direction of the centered 1930 rows, project those tokens
onto the direction in each model, rotating the direction into web coordinates.
**Pattern r** correlates the two lists of projections across tokens.
Each table entry is a mean across components. The last row is a subset of the
preceding row.

| Components, counted from 1 | Across models (E-K) | Whitened fit (E-J) | Same model, two fits (E-K) |
|---|---:|---:|---:|
| 1–100 | 0.915 | 0.880 | 1.000 |
| 2,001–5,120 | 0.078 | 0.055 | 0.975 |
| 3,501–5,120 | 0.028 | 0.021 | 0.955 |

E-J compares raw and whitened alignment using its own fit-set centering.
E-K checks variation from fitting the 1930 lens on disjoint halves of the
bridge sample. Neither control isolates the effects of pretraining date.

### Residual energy

**The archived 60.9% tail share needs recomputation.** In E-I and E-K,
`V R − W` is in web coordinates, while the columns of `P` (called `eigvec`
or `u_p` in the scripts) are 1930 principal directions. Those scripts project
the residual directly onto `P`. Changing the web basis alone can therefore
change the reported shares, even with identical aligned geometry.

For a common basis, project the residual onto `R.T @ P`, equivalently
compute `V @ P - W @ (R.T @ P)` and square and sum over words.
The archived aggregate files cannot recover the corrected shares.
The 5.9% **variance** share uses only the 1930 dictionary. E-K's
**pattern correlations** already rotate the directions correctly.
The walkthrough uses those correlations. The run files remain as recorded.

One additional provenance gap matters for reruns. The archived E-I JSON
contains `pattern_r_bins` and `corr_logvar_pattern_r`, which the checked-in
E-I script does not write. E-K independently computes the same cross-model
bin correlations in `bins[].cross_r`.

## Steering and controls

| Question | Code | Data |
|---|---|---|
| **E-C** What changes when a direction is added during generation? | [Steering](../ec_transplant.py) · [Forward pass](../ec_common.py) · [Controls](../ec_falsify.py) · [Frames](../ec_frames.py) · [Reverse direction](../ec_invert.py) | [Examples](../artifacts/ec_20260712/transplant_results.json) · [Controls](../artifacts/ec_falsify_20260712/falsify_analysis.json) · [Frames](../artifacts/ec_frames_20260712/frames_analysis.json) · [Reverse](../artifacts/ec_invert_20260712/invert_analysis.json) |
| **E-L** Do controls perturb the output by the same amount? | [Match next-token KL](../el_matched_dose.py) · [Reverse controls](../el_invert_controls.py) | [Matched results](../artifacts/el_matched_20260713/matched_analysis.json) |
| **E-M** How sensitive is the score to the reference vocabulary? | [Matched reference sets](../em_ref_robustness.py) | [200 draws](../artifacts/em_ref_robustness_20260713/ref_robustness_analysis.json) |
| **E-N** Does a new panel distinguish high from low drift? | [Frozen collection](../en_panel.py) · [Merge](../en_merge.py) · [Validator](../en_validate.py) · [Amended analysis](../en_analysis.py) · [Tests](../en_stats_tests.py) | [Targets](../artifacts/en_panel_20260713/sense_sets.json) · [Validation](../artifacts/en_panel_20260713/validator_report.json) · [Final readout](../artifacts/en_panel_20260713/panel_analysis.json) |
| **E-O** Which parts of the target lists drive the scores? | [Partition](../eo_register_strip.py) · [Linear approximation](../eo_penumbra_pilot.py) | [Lists](../artifacts/eo_register_strip_20260713/partition.json) · [Scores](../artifacts/eo_register_strip_20260713/eo_analysis.json) · [Exploratory pilot](../artifacts/eo_register_strip_20260713/penumbra_pilot.json) |

The four pilot words were *atomic*, *gambling*, *grid* and *odds*.
The [first review](../EC_TRANSPLANT_REVIEW.md) and
[second review](../EC_TRANSPLANT_REREVIEW_20260713.md) explain the controls.

For E-N the study derived target vocabulary from prompts distinct from the
eight evaluation frames. Each target set consists of forms found in the
1930 readouts and absent from web readouts, subject to the protocol's filters.
The sets are **proxies for sense**. No human annotated them as senses.

1. Fit a rotation leaving the probe words out (LOO). Remove the component
   of the transferred direction parallel to the recipient's own token vector.
2. Compare that intervention with controls matched on the change in the
   next-token distribution. Specificity (`dspec`) measures the gain in
   target log mass relative to the gain for matched reference tokens.
3. Compare specificity with the best control and average the margin across
   frames. A word passes when the central 95% interval across reference draws
   lies entirely above zero. This interval measures sensitivity to the choice
   of reference tokens.
4. The [preregistered test](../en_panel_prereg.md) compared pass rates.
   It failed (9/12 vs 3/6, one-sided Fisher p = 0.294). The separate bootstrap
   interval over high-drift **words** was positive (median +1.39, 95% CI
   +0.48 to +4.43). The three control passes triggered the suspension rule.

The [pre-analysis checklist](../PRE_ANALYSIS_CHECKLIST.md) is historical.
The E-N readout is final. E-O labels the same targets after the fact.
Its `sense_core` field is simply what remains after the spelling and shared
register filters. The [atlas](words.md#steering) shows these scores separately.

## Reproduction and provenance

- **Read or check results.** The [README](../README.md#explore-locally)
  covers the CPU path. `python tools/word_atlas.py` rebuilds the tables.
  `python tools/plot_neighbors.py` rebuilds the README figure with Matplotlib.
  `python make_walkthrough.py --execute` regenerates and runs the notebook.
  Running the generator without `--execute` produces an unexecuted copy.
- **Audit files.** [manifest.json](../manifest.json) lists the model snapshots,
  lens hashes, dataset revisions, environment and hashes for E-L through E-O.
  Its absolute paths identify files on the original machine. The two E-N run
  logs are listed but ignored by Git. The other 62 listed result files are
  tracked. Large tensors (`*.pt`) are excluded.
- **Original research environment.** The scripts expect this checkout at
  `~/mechinterp-play/diachrony/`, the parent Python project providing
  `talkie_lens_ui` and `happy_life`, and editable packages under
  `../vendor/jacobian-lens` and `../vendor/talkie`. The original Linux setup
  uses `uv`, Python 3.13, CUDA 13, PyTorch 2.12.1+cu130, and a system word list
  at `/usr/share/dict/words` (E-N also uses `/usr/share/dict/american-english`). [setup_venv.sh](../setup_venv.sh) recreates
  `.venv` for that layout. It does not fetch the parent project or model files.
- **Model inputs.** [E-A](../ea_dictionary_geometry.py) specifies the exact
  Hugging Face cache paths for the two checkpoints and vocabularies. The
  paired lenses live under `../artifacts/talkie_jlens_pre1931_bridge_20260709/`,
  one `jacobian_lens.pt` per model directory. The manifest records the
  published lens identifiers. Other runs need additional inputs, such as
  `prompts.json` for fitting the E-K halves.
- **Optional live cells.** On the configured research machine, `RUN_LIVE = True`
  also uses the two checkpoints, vocabularies and lenses, E-A's `drift_scores.pt`
  and the two axis tensors from `ef_axis_survey.py prep` and `ef2_fail_axes.py prep`.
  The notebook never repeats the model generation experiments. Original scripts
  can overwrite saved results at fixed paths. Use a separate research checkout.

## Later work

The [E-Q and E-R research notes](https://github.com/osoleve/talkie-diachrony/blob/f0546fae9141790bc344ec5665dce12db1561001/FINDINGS.md#L793)
on a separate branch explore how the corpus used to fit a lens changes the
estimated map between models. They include a WikiText comparison and mixed
corpus controls. This guide and the walkthrough cover the E-A through E-O archive.
