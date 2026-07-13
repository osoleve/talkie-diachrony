# Review: vintage Talkie to web/FineWeb Talkie sense transplant

Date: 2026-07-13

Scope: E-C forward transplant, falsification battery, frame-diversity sweep,
and web-to-vintage inversion. This review is based on the tracked scripts and
JSON artifacts at commit `796cf51`.

## Executive assessment

The experiments provide compelling exploratory evidence that an orthogonal
rotation can transport donor-era sense dispositions into the receiver model's
native J-space. The strongest result is not any single continuation; it is the
combination of leave-word-out fitting, sham and raw-coordinate controls,
donor-vector specificity, replication across carrier frames, and reverse
transport.

The evidence currently supports this narrower claim:

> A rotation-transported donor residual consistently changes the receiver's
> J-lens readout toward the donor-era sense family, and sometimes produces the
> corresponding sense in generation.

The results do not yet close the stronger claim that all four concepts undergo
a clean behavioral sense transplant. The most important missing control is a
matched-effective-dose comparison: random and some sham interventions have
substantially smaller output KL than the transported residual. The word set is
also small and partly hand-scored, and generation quality is uneven.

## Experiment reviewed

For each of `atomic`, `gambling`, `grid`, and `odds`, the pipeline:

1. Builds vintage and web per-layer J-space dictionaries over shared tokens.
2. Fits a per-layer orthogonal Procrustes map from vintage to web space.
3. Rotates the vintage word vector into the web receiver.
4. Removes its projection onto the web model's own word vector and normalizes
   the remainder.
5. Injects that residual at layers 27-34 at the final position during prefill
   and every decode step.
6. Measures prompt-position J-lens readout, next-token KL from baseline, and a
   greedy continuation.

The falsification run excludes all four probe words from the Procrustes fit and
compares the transported residual with a correspondence-shuffled rotation, an
unrotated donor vector, eight random directions orthogonal to the receiver's
own word vector, and cross-word donor residuals.

## Results confirmed from the artifacts

### Forward leave-word-out falsification

Novel hand-target readout hits after subtracting the unsteered baseline:

| Word | LOO residual | Sham | Raw | Best of 8 random |
|---|---:|---:|---:|---:|
| atomic | 3 | 1 | 0 | 0 |
| gambling | 2 | 0 | 0 | 0 |
| grid | 1 | 0 | 1 | 0 |
| odds | 2 | 0 | 0 | 0 |

All four LOO residuals are nonzero; all 32 random episodes are zero. With only
eight null draws per word, the empirical per-word p-value is floored at 1/9 =
0.111. The product reported in `FINDINGS.md` is valid only under an independence
assumption and should not be treated as a confirmatory global p-value.

The cross-word specificity matrix is column-structured: semantic content
follows the donor residual across prompts. This is useful evidence against a
generic archaism effect and against the carrier prompt being the source of the
target vocabulary.

### Frame diversity

Across eight period-neutral frames per word:

| Word | Nonzero LOO frames | Wins vs best control | Ties | Losses |
|---|---:|---:|---:|---:|
| atomic | 7/8 | 7 | 1 | 0 |
| gambling | 8/8 | 8 | 0 | 0 |
| grid | 6/8 | 6 | 2 | 0 |
| odds | 7/8 | 6 | 2 | 0 |
| **Total** | **28/32** | **27** | **5** | **0** |

This makes carrier-frame idiosyncrasy unlikely. The 32 cells are not 32
independent semantic probes, however: they reuse four words, the same fitted
maps, the same target sets, and eight random directions that cycle across the
frames.

### Reverse transport

Web-to-vintage transport produces nonzero target readout hits in 12/12
word-frame cells, while the sham residual produces zero in all 12. This is a
strong symmetry check on the geometric mechanism.

Control coverage needs to be stated precisely. `raw_residual` and `rand0-3`
are run only when `fi == 0`, so those controls cover four cells, not all 12.
The full 12-cell comparison is LOO versus sham.

### Generation evidence

The behavioral evidence is heterogeneous:

- Forward `atomic` is strong: the residual changes a bomb-heavy baseline into
  molecular-weight language.
- Forward `grid` is strong: the residual produces football/gridiron language.
- Forward `gambling` adds `immoral` and `police` to the readout, but its greedy
  continuation is repetitive gambling/gambit text rather than a clean
  crime/vice continuation.
- Forward `odds` adds disadvantage/handicap content to the readout, but its
  continuation loops on "oddness."
- Reverse `atomic` robustly recruits bomb vocabulary into the 1930 model.
- Reverse `gambling` reaches slot-machine language in two frames, with
  repetition.
- Reverse `grid` and `odds` are primarily readout-level results; their
  continuations are partial or repetitive.

The write-up should therefore distinguish "readout transfer in all four words"
from "coherent generation transfer," which is strongest for forward `atomic`
and `grid` and reverse `atomic`.

## Findings requiring follow-up

### P1: Match controls by effective dose, not only vector norm

The falsification code applies every unit direction at ratio 0.15, but equal
residual-space norm does not imply equal effect on the receiver. In the
single-frame falsification run:

- LOO residual mean KL: 1.339
- Sham mean KL: 0.614
- Raw mean KL: 0.568
- Random mean KL by draw: approximately 0.048-0.077

In the frame sweep, mean LOO/sham/random KL is approximately:

| Word | LOO | Sham | Random |
|---|---:|---:|---:|
| atomic | 3.674 | 0.739 | 0.081 |
| gambling | 0.767 | 1.014 | 0.081 |
| grid | 1.117 | 0.789 | 0.091 |
| odds | 0.210 | 0.230 | 0.023 |

This is an important nuance rather than a blanket invalidation. `gambling` and
`odds` have dose-comparable or stronger sham controls that still produce no
target hits; those results are especially persuasive. `grid` has a moderately
comparable sham. `atomic` most needs a matched-KL control because its LOO
residual is roughly five times the sham KL and about 45 times the random KL.

Suggested experiment:

- For every word, frame, and layer-banded condition, search the injection ratio
  for each sham/raw/random control until its next-token KL matches the LOO
  residual within a fixed tolerance.
- Repeat across several LOO doses rather than matching only ratio 0.15.
- Plot target score and fluency against KL. A semantic advantage at matched KL
  would directly address the strongest remaining causal alternative.

### P1: Expand and hold out the semantic evaluation set

The four probe words and most target lists are hard-coded. They were sensible
diagnostic choices, but the same exploratory path identified the drifted words,
motivated their sense sets, and evaluated the transplant. The model-derived
target check is informative for `grid`; the `atomic` derived target is
degenerate, and no derived set is available for `gambling` or `odds`.

Suggested experiment:

- Pre-register a larger set of shared, single-token drift probes before running
  the transplant.
- Derive targets from a held-out source: separate J-lens prompts, dated
  dictionaries/corpora, or an annotation pass blinded to transplant output.
- Include low-drift negative-control words and words whose historical sense is
  predicted not to be reachable in the receiver.
- Treat words, not carrier frames, as the primary independent sampling unit.

### P1: Replace threshold-only hit counts with continuous scores

`readout_top` unions exact decoded strings from the top 100 tokens at each of
eight correlated layers. A hit can therefore represent a small top-100
threshold crossing or a dominant semantic shift; those cases receive the same
score. The observed one-to-four-hit effects are meaningful but coarse.

Suggested additions:

- Target-set logit mass or log-sum-exp at each layer.
- Target rank changes relative to the frame-specific baseline.
- Donor-target versus receiver-target contrast scores.
- Layerwise curves instead of only the eight-layer union.
- Bootstrap confidence intervals over words and report sensitivity to top-k.

### P2: Complete inverse control coverage

Run raw and random inverse controls in all three frames, not only frame zero.
The existing 12/12 LOO-versus-sham result remains valid, but full control
coverage would make forward/inverse comparisons cleaner.

### P2: Quantify behavioral transfer and fluency

Most generation claims currently use one deterministic greedy trajectory.
Repeated-token degeneration is common enough that generation evidence should
be scored separately from readout evidence.

Suggested additions:

- Multiple sampling seeds at fixed temperature and nucleus settings.
- Fraction of generations containing a blinded donor-sense label.
- Repetition rate, distinct-n, entropy, and perplexity/likelihood under the
  unsteered receiver as fluency diagnostics.
- A matched-KL generation comparison against sham and random controls.
- Report successful-sense rate with and without a fluency requirement.

### P2: Use more precise language for the residual

Orthogonalization removes the component parallel to the receiver's own word
vector and helps rule out direct token amplification. It does not make the
remaining vector a mathematically "pure 1930 sense" component. It can also
contain transport error, tokenizer-related differences, and other
model-specific structure.

Recommended terminology: "orthogonal transported residual" or
"donor-specific difference direction." Reserve "sense component" for the
behavioral interpretation supported by the specificity and target results.

### P2: Record web/FineWeb model provenance

The tracked repository identifies the receiver as `talkie-web-13b-base` and
describes it as trained on a modern web corpus. It does not currently identify
a FineWeb dataset version or include checkpoint hashes, training token counts,
training configuration, or tokenizer provenance. Those details are needed to
audit the claim that corpus era is the only intervention.

Suggested tracked manifest:

- Exact model repository and snapshot/checkpoint hashes.
- Dataset name, version, filtering, cutoff date, and token count.
- Architecture and optimizer/training configuration hashes.
- Tokenizer training source and vocabulary hash.
- Lens artifact hashes and lens-fit configuration.
- Git commit and software/environment versions for each result directory.

## Recommended claim wording now

> Across four selected drift probes, leave-word-out Procrustes transport
> consistently injected donor-era semantic content into the receiver's J-lens
> readout, survived sham/raw/random and carrier-frame controls, and generalized
> in the reverse temporal direction. Coherent continuation-level transfer was
> strongest for atomic and grid; matched-KL controls and a larger preregistered
> probe set remain necessary for a confirmatory causal claim.

## Proposed order of work

1. Matched-KL forward dose-response, retaining the existing four words for
   direct comparability.
2. Complete inverse raw/random controls across all frames.
3. Add continuous readout scoring and automated fluency metrics.
4. Pre-register and run a larger held-out word panel.
5. Add model, tokenizer, lens, environment, and artifact provenance manifests.

The current result is worth preserving: it is a well-designed exploratory
demonstration with robust geometric and readout effects. The steps above would
turn it into a stronger confirmatory causal study without changing the core
mechanism.
