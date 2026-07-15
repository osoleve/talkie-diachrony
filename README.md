# Diachronic structure of J-space: conserved spectrum, drifting tail

Jacobian-lens experiments comparing two 13B Talkie base models with identical
architecture whose only difference is training-corpus era:

- `talkie-1930-13b-base` — trained only on pre-1931 text
- `talkie-web-13b-base` — modern web corpus

Both lenses were fit on the *same* 233-passage pre-1931 bridge corpus (layers
27–34 → target 39, d=5120), so the corpus is held fixed and the century of
pretraining is the only intervention. E-Q repeats the map estimation through
a retained, known-contaminated WikiText lens pair as a corpus foil.

## Headline

Two models a century apart learn the same high-variance concept-space structure
up to rotation. Conservation is **monotone in component variance** (pattern-r
0.96 in the top components → 0.03 in the tail), and it is estimator-independent
(survives a whitened-rotation control, E-J) and above a measured same-model
noise floor (E-K: floor tail r = 0.975 vs cross-century 0.078). Drift
concentrates in the low-variance tail — 61% of drift energy in components
holding 5.9% of variance. The foil comparison (E-Q) finds that the estimated
model-to-model transform is corpus-robust but only approximately rotational:
clean↔foil transfer costs 0.025–0.030 paired cosine, while a validated linear
predictor outperforms rotation through a replicable direction-dependent
correction. Its fitted shrinkage is predictive attenuation on unit-normalized
rows, not evidence of literal geometric contraction. An exact 50/50 corpus
midpoint (E-R) induces a transform at action coordinate 0.506–0.515 across all
late layers; its off-path bend contracts monotonically from 13.8% to 7.9%.
Rotation-mediated transplant installs 1930-specific
content in the web model and vice-versa (E-C), surviving a full
sham/raw/null/specificity falsification battery plus matched-effective-dose
(E-L) and matched-reference-set (E-M) controls — **but the preregistered
18-word held-out panel (E-N) failed its primary hypothesis**: low-drift
control words transplant as readily as high-drift words (Fisher p = 0.29;
low-arm tripwire fired), while overall high-arm margins stay positive
(H2: median +1.39, bootstrap CI [+0.48, +4.43]). Per the frozen
interpretation commitments **the sense-transplant claim is suspended**,
and E-C/E-L/E-M stand as exploratory case studies. An exploratory channel
decomposition (E-O) attributes the margins to string-neighborhood tokens
(the two headline words) plus an arm-nonspecific word-topical vintage
penumbra, and refutes the shared-register alternative (0/14 words
positive). The spectral results (E-I/E-J/E-K) are unaffected.

Full narrative, every number, decision rule, and caveat: **[`FINDINGS.md`](FINDINGS.md)**.
Follow-along notebook: **[`diachrony_walkthrough.ipynb`](diachrony_walkthrough.ipynb)**
(live cells recompute E-A geometry; the rest render from the tracked JSON).
The lightweight shared lab notebook is served from Elsie-1 at
**[192.168.1.110:8791](http://192.168.1.110:8791/)** when the host is online.

## The experiment arc (E-A → E-R)

| script | what |
|---|---|
| `ea_dictionary_geometry.py` | dictionaries V_ℓ = U·J_ℓ; Procrustes retrieval@1, CKA, PR, per-token drift |
| `eb_readout_divergence.py` | J-lens readout divergence on drifted vs control nouns |
| `ed_valence_drift.py`, `ed2_valence_dynamic.py` | probability/odds valence + crime-axis decomposition |
| `ec_transplant.py`, `ec_common.py` | causal rotation-mediated sense transplant |
| `ec_falsify.py`, `ec_frames.py`, `ec_invert.py` | falsification battery, frame diversity, inversion |
| `ee_register.py`, `ee2_axis_transport.py` | registers as axes, not cluster means |
| `ef_axis_survey.py`, `ef2_fail_axes.py` | axis stability (8 axes) + designed-to-fail controls |
| `eg_decile_sweep.py` | calibrated label-free drift detector |
| `eh_coherence.py` | coherence bonus mechanism (norm mediation) |
| `ei_norm_spectrum.py` | spectral conservation (the unifying result) |
| `ej_whitened_rotation.py` | whitened-rotation estimator control |
| `ek_noise_floor_fit.py`, `ek_noise_floor_analysis.py` | split-half lens fits → spectral noise floor |
| `el_matched_dose.py`, `el_invert_controls.py` | matched-effective-dose transplant controls |
| `em_ref_robustness.py` | matched reference-set robustness for the specificity contrast |
| `en_panel.py`, `en_panel_prereg.md` | **preregistered** 18-word confirmatory panel — H1 negative, low-arm tripwire fired; transplant claim suspended |
| `en_validate.py`, `en_analysis.py`, `en_stats_tests.py`, `en_merge.py` | E-N outcome-blind validator, amended analysis (Amendments 1–2), tests, two-node merge |
| `eo_register_strip.py` | exploratory channel decomposition of the E-N margins — neighborhood + topical penumbra, register refuted |
| `eq_transform_foil.py` | clean-vs-WikiText transform families, held-out transfer, and map-norm stability control |
| `er_midpoint_path.py`, `er_mixture_lens_fit.py` | exact corpus midpoint path + complementary-mixture sampling control |

## Setup

```bash
bash setup_venv.sh          # builds ./.venv with uv, pins torch==2.12.1+cu130
source .venv/bin/activate
python ea_dictionary_geometry.py
```

**External dependencies (not in this repo).** These scripts run against the
larger `mechinterp-play` stack on the original DGX Spark (GB10) box:

- `setup_venv.sh` installs three editables from `../vendor` and `..`
  (`jlens`, `talkie`, `happy-model-happy-life` → `talkie_lens_ui`/`happy_life`).
- Model snapshots (`talkie-1930-13b-base`, `talkie-web-13b-base`) resolve from
  the local HF hub cache; the bridge lens lives in
  `~/mechinterp-play/artifacts/talkie_jlens_pre1931_bridge_20260709/`; E-Q's
  WikiText foil lives in `~/mechinterp-play/artifacts/talkie_jlens_20260709/`.

This repo is the record of methods and results — code, findings, the rendered
notebook, and the JSON data behind every figure. Large regenerable tensors
(lens matrices, checkpoints, steering vectors; `*.pt`) are gitignored.
