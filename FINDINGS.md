# Diachronic J-space: talkie-1930 vs talkie-web (13B)

Preliminary findings, 2026-07-12. Two base models, identical architecture,
identical fitting corpus (233-passage pre-1931 bridge), corpus era is the only
intervention. Lenses: layers 27–34 → target 39, d=5120. All experiments in
`~/mechinterp-play/diachrony/`; run with the interpreter at
`~/gpu-art/triangle-lab/.venv/bin/python`.

## E-A: Dictionary geometry (`ea_dictionary_geometry.py`, `artifacts/ea_20260712/`)

Steering dictionaries V_l = U_shared @ J_l over 26,503 shared clean BPE word
tokens.

- **Rotation transplant across a century:** orthogonal Procrustes fit on 75% of
  shared tokens → held-out retrieval@1 = **95–96% at every layer** (chance
  0.015%, identity 0). Corpus era does not break workspace congruence; it
  relocates a minority of tokens.
- **CKA** vintage↔web 0.63–0.71 (shuffled floor 0.03–0.06; within-model
  L27↔L34 ceiling 0.92).
- **Participation ratio:** web dictionary uniformly larger on the *same*
  fitting corpus — 757 vs 690 (L27) widening to 1830 vs 1380 (L34). Dictionary
  size is a model property carried to the corpus, sharpening open-jlens E5.
- **Drift ranking** (per-token post-rotation cosine; must dictionary-filter and
  residualize vs BPE rank, Spearman(drift, rank) = −0.47): most drifted =
  20th-c sense birth (dial, plastic, neon, media, grid, script, network, menu,
  host, profile, spectrum, atomic, silicon, shuttle, bubble, spin, options,
  chat, crypt) + register shift (fart, butt, penis, chick). Least drifted:
  gerunds, comparatives, numerals, give/receive.

## E-B: Live readout divergence (`eb_readout_divergence.py`, `artifacts/eb_20260712/`)

Top-k J-lens readouts, 20 high-drift nouns vs 20 low-drift controls, neutral
frames, final position, band layers.

- Jaccard of workspace content: high-drift **0.053** vs controls **0.169**;
  Spearman(static drift, readout overlap) = **0.58**. Static geometry predicts
  live workspace content.
- Qualitative: atomic → *weight* (1930) vs *bomb/blast/annihilation* (web);
  grid → *cage/irons/gridiron* vs *array/alignment/blackout*; media →
  *mediæ-val fragment* vs *advertising/bias*; chat → *betwixt* vs *bot/box*;
  silicon → *content* (assay) vs *amorphous/atoms* (zero overlap).
- Caveat: vintage readouts contain more BPE fragments (dropped by the word
  filter → smaller sets → globally depressed Jaccard). Contrast is valid;
  absolute levels understate similarity.

## E-D: Valence drift of the probability/odds cluster (`ed_valence_drift.py`, `ed2_valence_dynamic.py`, `artifacts/ed_20260712/`)

Valence axis per model (15+15 era-stable anchors), z-scored over all shared
tokens. Prompted by Andy's mood-ring observation of a weak valence change.

- **Static: cluster Δ(web−1930) = +0.46 (population σ 0.54), t = 5.3.**
- Structure: the shift is carried by the **vice/game register** (gambling
  +1.36, luck +1.22, odds +1.03, betting +0.86, lottery +0.71, random +0.93).
  Epistemic core ~flat (probability +0.02, probabilities −0.17, wager −0.16).
  **hazard moves opposite** (−0.70): sheds venture/daring neighbors
  (*venture, adventure*) for institutional danger (*threat, menace, unsafe*).
- Neighbor evidence: 1930 `gambling` top-15 includes **immoral**; 1930
  `lottery` includes **bribery**; 1930 `odds` lives with *queer, handicap,
  obstacles, disadvantage* (odds-as-conflict), web `odds` with
  *probability, prospects, bets*. Web `betting` gains *investing, trading,
  guessing, voting*.
- **Dynamic replication** (balanced-anchor valence, neutral frames): vice/game
  nouns **+0.447 ± 0.095** vs background **+0.044 ± 0.066**; epistemic nouns
  null (+0.03 ± 0.24). Whole-cluster dynamic test was polluted by a frame bug
  (nominal frames × adjective/adverb targets — "the probably" is
  ungrammatical); noun-only analysis is the valid one. Per-word dynamic noise
  is high (control `table` Δ +1.36); trust cluster-level stats.
- Detail: dynamic `risk` z = −3.99 (1930) → −2.70 (web). Risk went from peril
  to managed quantity.

## Crime/violence axis (Andy's prediction; `artifacts/ed_20260712/crime_axis.json`)

Axis from 15 crime/violence anchors vs 15 neutral references.

- **Cluster Δ(web−1930) = −0.53, t = −8.1; every cluster word decriminalized.**
- 1930 crime-axis loadings: gambling +2.7, gambler +1.6, risk +1.4, hazard
  +1.4, **probability +1.28**, lottery +1.1 → web: gambling +1.6,
  probability +0.20.
- Synthesis: in 1930 the vice and crime registers were one register (gambling
  broadly illegal); the valence rise and the decriminalization are the same
  historical process measured along two axes. The epistemic core of
  probability vocabulary was already neutral and stayed put; its *social
  penumbra* moved.

## Methodological gotchas (repeat offenders)

- vocab.txt holds >65k merges; model uses rank < 65535 only.
- BPE prefix fragments (belie, condu, disadvant) encode tokenizer machinery,
  not semantics — dictionary-filter before interpreting drift lists.
- Drift/valence scores correlate with token rarity; residualize vs merge rank.
- Match frame syntax to target POS or the readout measures ungrammaticality.
- One 13B bf16 ≈ 26 GB; run models in separate processes with the lens server
  up (~58 GB headroom total).

## E-C: Rotation-mediated steering transplant (`ec_transplant.py`, `artifacts/ec_20260712/`)

Per-layer Procrustes R maps vintage dictionary vectors into web steering
space. Conditions injected into the web model at band layers, final position,
each decode step, scaled to ratio × current residual norm: `own` (web's own
vector), `rotated` (R·v_vintage), `residual` (rotated ⊥ own — the **orthogonal
transported residual**, i.e. the donor-specific difference direction; "sense
component" is the behavioral interpretation earned by F3/F5, not a
mathematical identity — the vector can also carry transport error and
model-specific structure), `random`. Usable band: ratio 0.08–0.15 (KL 0.2–4 nats);
ratio ≥ 0.5 compounds across 8 layers into token-loop degeneracy.

**The 1930 senses transfer causally:**

- **atomic** (baseline continuation: Manhattan Project; readout bomb-heavy):
  `residual@0.15` → generation becomes *"weight of the molecule, and then he
  thought about the weight of the molecule in the atmosphere"*; readout gains
  all 6 chemistry-sense words, sheds blast/explosion/war. Sampled: *"the atom
  has positively charged protons and nega[tively]…"* — 1920s atomic physics.
- **grid**: `residual@0.15` → *"he thought about the football field"*
  (gridiron); readout: football/iron in, electricity/data/energy out.
  `rotated@0.15` → "girded girders" (structural-iron sense).
- **gambling**: `residual@0.15` (KL 0.84) puts **immoral, police** into the
  web model's readout — the crime/sin penumbra from E-D, causally installed.
  Amplifying `own` at ANY strength (KL up to 112) never surfaces those words:
  the register is absent from the web model's own vector and enters only via
  the transplanted orthogonal component.
- **odds**: rotated/residual readouts gain disadvantage/handicap/obstacles
  (1930 odds-as-adversity); weakest of the four, consistent with its higher
  rotated↔own cosine (~0.6 vs ~0.25 for atomic).

Controls/notes: `own` injections amplify the token (repetition loops), not the
sense — sense vs token dissociates cleanly. `residual` is 10–40× more
KL-potent than `random` at matched magnitude (consistent with the paper's
compositional-privilege claim). Residual ⊥ own by construction, so no
token-boosting explanation; e.g. the atomic residual generation never emits
"atomic". Readout hit counts are small-N; the hit *sets* and generations are
the evidence.

## E-C falsification battery (`ec_falsify.py`, `artifacts/ec_falsify_20260712/`)

Scoring counts only readout words NEWLY introduced vs the unsteered baseline
(stricter than the original E-C counts). All transplant vectors refit with
leave-words-out Procrustes (F0: no leakage).

- **F1 sham rotation** (Procrustes on permuted correspondence — identical
  construction, no semantic alignment): 0–1 hits vs LOO 1–3; atomic text
  stays "bomb". Alignment is the carrier.
- **F2 raw vintage vector, no rotation**: 0–1 hits; text stays "bomb".
  Coordinate transport is necessary, matching E-A's identity-retrieval = 0.
- **F3 specificity**: sense follows the donor vector across prompts —
  grid-residual in the *atomic* prompt yields "I think I will go to the
  football game"; atomic-residual in the *gambling* prompt yields "the
  chemicals…". Column-structured matrix (vector-driven, not prompt-driven,
  not generic archaism).
- **F4 null distribution**: 8 random ⊥-own unit vectors per word at matched
  *ratio* (not matched effective dose — see E-L) — 0 vintage-sense hits in
  all 32 draws; LOO residual hits in 4/4 words. Per-word empirical p is
  floored at 1/9 = 0.111 by n=8; the joint ≈ 1.5e-4 assumes independence
  across words (shared rotation fit, same frame) and is descriptive, not a
  confirmatory global p.
- **F5 model-derived targets** (vintage E-B readout minus web E-B readout,
  no hand-picking): grid passes 2 vs 0 across all controls. Atomic's derived
  cell is degenerate (target = {weight}, already in web baseline readout) —
  uninformative, not a failure.
- **F3-static mechanism note**: nearest web-dictionary tokens to each LOO
  residual are sense-coherent (atomic → chemical/molecule region; gambling →
  gaming/sporting + bribery; grid → gird/football; odds → scraps/handicap).
  Refined claim: the rotation delivers a valid receiver-native *address*; the
  vintage-specific content is the sense mixture/selection, expressed in the
  receiver's basis. It is a transplanted disposition, not new knowledge.

Surviving caveats: one carrier frame; small readout counts (1–4); hand sense
sets for gambling/odds; mild fluency degradation at ratio 0.15.

## E-C frame diversity (`ec_frames.py`, `artifacts/ec_frames_20260712/`)

8 diverse period-neutral frames × 4 words, per-frame baselines, strict novel-
hit scoring, sham + 2 random nulls per frame. LOO residual nonzero in 28/32
cells; vs best-of-3-controls: **27 wins, 5 ties, 0 losses**. gambling 8/8.
The only atomic zero is the lecture frame where final-position "the atomic"
parses as a dangling adjective. Not frame-idiosyncratic.

## E-C inversion (`ec_invert.py`, `artifacts/ec_invert_20260712/`)

Web→vintage transport via R^T (orthogonal inverse), receiver =
talkie-1930-13b-base with its own lens. Targets = web sense sets restricted
to single tokens in the vintage vocab (unreachable: nuclear, casino(s),
online, apps, addiction, blackout).

- **12/12 (word × frame) cells nonzero for LOO residual; sham 0 in all 12.**
  Raw and random controls originally ran only at frame 0; coverage completed
  in E-L (`el_invert_controls.py`): raw 0 and sham 0 in all 12 cells, rand
  max 1 in two cells — **LOO strictly beats the best control in 12/12**.
- **atomic**: unsteered 1930 continuation is *"theory, and the theory of the
  conservation of energy"*. With the rotated 2026 residual: *"bomb. He had a
  feeling that it was a bomb, and that it was a bomb that would be used in
  the future."* Readout gains bomb/bombs/explosion/radiation — the model's
  WWI-era bomb vocabulary recruited into the atomic context, 15 years before
  Trinity.
- **gambling**: unsteered 1930 baseline (frame 1) is *"the police raided the
  place and arrested the proprietor"* — generation-level corroboration of the
  E-D crime findings. With web residual: slot machines / industry register.
- **grid/odds**: partial — target vocabulary enters readout (electricity;
  prospects) but generations loop rather than land the sense.
- Static NN diagnostic: web atomic residual's nearest vintage tokens = bomb,
  electrical, chemical, scientific, radio; web grid → matrix, squares,
  labyrinth, grammar, electricity.
- **Asymmetry**: inversion transfers less cleanly than forward (more
  repetition, partial senses). Expected: the web model has 1930 in its
  corpus; the 1930 model has no future to reconstruct from, and a smaller
  dictionary PR to compose with. The receiver builds the sense from its own
  material or not at all.

**Claim scoping (post-review).** Two evidence tiers, and the write-up keeps
them distinct: (1) *readout transfer* — the transported residual moves the
J-lens readout toward the donor-era sense family — holds in all 4 words, both
directions, across frames; (2) *coherent generation transfer* is strongest
for forward atomic/grid and reverse atomic, partial-or-repetitive elsewhere
(gambling/odds readouts move but greedy continuations loop). External review
of this battery: `EC_TRANSPLANT_REVIEW.md`; matched-dose follow-up: E-L.

**Post-E-N status (2026-07-13): exploratory case study.** The preregistered
panel failed H1 and fired the low-arm tripwire — the specificity effect is
not specific to drifted senses. See E-N.

## E-L: Matched-effective-dose controls (`el_matched_dose.py`, `artifacts/el_matched_20260713/`)

Closes the review's P1 dose confound: all earlier controls ran at LOO's
*ratio* (0.15), but equal residual-space norm ≠ equal effective dose — LOO
landed next-token KL ~1.3 while randoms landed ~0.06, leaving "big kicks
surface era vocabulary" as a causal alternative (acute for atomic: 5× sham,
45× random). Here every control's ratio is bisected until its next-token KL
matches that (word, frame)'s LOO KL at 0.15 (prefill-only probes; tolerance
10%). **128/128 control cells matched.** LOO also traced at doses
0.05/0.08/0.15/0.30 for a dose-response curve.

Dose economics alone are informative: to reach LOO's KL, sham/raw need ratio
0.12–0.25 while random ⊥-own directions need 0.30–0.60 — 2–4× the norm, at
the edge of the degeneracy regime.

**Continuous scoring + a new confound caught in smoke:** target log-mass
(logsumexp over target-token log-probs in the band-layer readouts) rises for
*controls* at matched dose too (+1.4–1.7 in the atomic smoke cells; across
the full run control dmass is heterogeneous, −2.4 to +3.1) — because a large
perturbation flattens the readout, mechanically raising the mass of any small
set. Fixed with a specificity contrast: dspec = Δ(target mass) − Δ(reference
mass) over a fixed 64-token random word-like reference set. Under dspec,
control gains flip negative on average (they boost reference more than
target); LOO stays positive on average for atomic/gambling/grid (one grid
frame is negative) and goes negative for odds.

Per word (LOO@0.15 vs best control at matched KL, 8 frames):

| word | dspec wins | hit wins | LOO dspec | best-ctrl dspec |
|---|---|---|---|---|
| atomic | **8/8** | 7/8 | +0.96 | −1.21 |
| gambling | **8/8** | 6/8 (+2 tie) | +1.87 | +0.18 |
| grid | **8/8** | 1/8 (+7 tie) | +1.09 | −0.99 |
| odds | 3/8 | 6/8 (+2 tie) | −0.78 | −0.34 |

- **atomic** — the review's most-exposed word — survives outright: at
  matched KL the LOO advantage is intact on both metrics.
- **grid** shows why continuous scoring was needed: 7/8 hit-count ties
  resolve to clean 8/8 dspec wins (hits are floor-censored at small counts).
  Caveat on what those wins mean: grid's absolute target mass barely moves at
  the main dose (mean dmass +0.03, nonpositive in 5/8 frames; mean dref
  −1.06), so the 8/8 says LOO *spares the target while suppressing the
  reference* — a relative-specificity result resting on the single fixed
  reference set, plus lower-dose target mass and next-token evidence.
- **odds** retreats: readout hits survive at matched dose (6/8) but the mass
  shift is generic, not target-concentrated (dref +4.6–6.8 nats — the
  residual pushes toward generic word-space, consistent with its high
  rotated↔own cosine ~0.6). Dose-response confirms overdrive: dspec +0.27 at
  ratio 0.05 declining to −1.76 at 0.30 against its tiny natural coupling
  (target KL median 0.15, 7/8 frames in 0.09–0.22, one outlier at 0.67).
  Odds' transplant claim is readout-hit-level only.
- **Fluency at matched KL favors LOO for atomic/gambling/grid** (token-level
  distinct-2 0.80/0.79/0.81 vs 0.51/0.74/0.79 for controls; computed from
  gen_ids, so subword loops count) — the transported residual perturbs
  coherently while dose-matched controls degenerate. Odds reverses: its LOO
  generation is the degenerate one (0.57 vs 0.83, max token run 6),
  consistent with its overdrive story.

Verdict: the dose confound is closed for atomic and gambling — at equal
output perturbation the transported residual delivers target-specific
content that no control family reproduces. Grid survives matched dose on
relative specificity and next-token evidence; its reference-set robustness
is established in E-M (margin +1.20, central 95% reference-draw interval
[+0.62, +1.88] over 200 matched draws), closing the dose confound at the
margin level — though the
binary 8/8 sweep turns out to be draw-sensitive (see E-M). odds drops to
the weakest evidence tier. Inverse raw/random control coverage completed in
`el_invert_controls.py`: all 3 frames × 4 words, LOO strict wins 12/12
(sham/raw 0 everywhere, rand max 1).

## E-M: Reference-set robustness of the specificity contrast (`em_ref_robustness.py`, `artifacts/em_ref_robustness_20260713/`)

Closes the re-review's P1: E-L's dspec used a *single* fixed 64-token
reference set — leading-space lowercase only (while target ids include bare
and capitalized forms) and alphabetic-but-not-dictionary-filtered (BPE
fragments like `manag` in the pool). Since dspec was the decisive metric for
grid, one mismatched reference could move for nonsemantic reasons.

E-M re-scores the E-L episodes against **K=200 matched reference draws** per
(word, frame). Injection ratios are pinned from `matched_results.json` (no
re-bisection) and episodes are prefill-only; per-layer readout log-probs are
computed once per episode and logsumexp'd over every draw. Matching, per
target token: hard on form category (bare/space × lower/cap), banded on
baseline readout log-prob (0.75 nats, widening ×1.5 until ≥30 candidates),
windowed on BPE rank; pool is dictionary-filtered
(`/usr/share/dict/american-english`) with stem-augmented family exclusion
(catches bets~betting through the doubled consonant). A wide variant draws
4 partners per target (~E-L's 64-token scale). Sets are drawn once per frame
and shared across conditions, so the decision statistic is a **paired
per-draw margin**: LOO dspec − best-control dspec at the same draw. Exact
target and reference ids, matching audits, and the run's git state are
stored in the artifact.

Per word (LOO@0.15 vs best matched control, 8 frames × 200 draws; intervals
are central 95% **reference-draw sensitivity intervals** — spread over
reference choice, not sampling CIs over words or prompts):

| word | margin mean [95% draw interval] | all-8-frames win | weakest frame |
|---|---|---|---|
| atomic | **+1.70 [+1.11, +2.24]** | 86% of draws | 0.94 |
| gambling | **+1.37 [+0.85, +1.91]** | 61% | 0.81 |
| grid | **+1.20 [+0.62, +1.88]** | 41% | 0.67 |
| odds | +0.68 [−0.24, +1.64] | 2% | 0.34 |

- **atomic/gambling**: the robustness check the re-review predicted — both
  margins stay decisively positive under matched references.
- **grid**: the *margin* is reference-robust (draw interval excludes zero;
  wide-variant
  per-frame wins 0.86–1.00), but the E-L "8/8 sweep" was partly a draw
  artifact — only 41% of matched draws reproduce it, with frame 4 winning in
  just 67%. The right claim is magnitude, not sweep.
- **odds**: confirmed weakest tier — draw interval spans zero, all-8 in 2%
  of draws.
- **New nuance**: gambling's *next-token* specificity is not
  reference-robust (per-frame next-token win fractions 0.17–0.70); its case
  rests on readout dspec and hits, not dnext_spec. Atomic and grid keep
  strong next-token wins (0.71–1.00).

Matching-audit caveat, disclosed in the artifact: a few target tokens are
bare/capitalized forms of extremely common words — bare `iron` (grid,
2–9 candidates across all 8 frames) and four forms of `against` (odds) —
whose baseline log-probs are so extreme that the same-form candidate pool
bottoms out even at the widest band (8.5 nats). Pairing the draws across
conditions removes shared reference noise, but with 2–3 poorly matched
candidates a systematic mismatch for those slots cannot be ruled out;
treat it as residual matching uncertainty (decoded forms and baseline
log-probs per target id: `match_audit_enriched.json`). The same slots leave
some wide-variant sets slightly under size (grid 58–59 of 60, odds 46 of 48
in one frame; achieved sizes recorded in the analysis artifact) — narrow
sets, which carry the headline margins, are all full-size.

Verdict: the reference-set confound is closed. Grid's dose-confound closure
upgrades from provisional to margin-level; odds stays down. The
preregistered held-out word panel remains the main confirmatory step and
should inherit E-M's matched-reference scoring rather than a fixed set.

**Post-E-N status (2026-07-13): exploratory case study.** E-L/E-M closed
the dose and reference confounds *within* the pilot words, but E-N showed
the surviving margin is not specific to sense drift. See E-N.

## E-N: Preregistered held-out word panel (`en_panel.py`, `en_panel_prereg.md`, `artifacts/en_panel_20260713/`) — H1 NEGATIVE, transplant claim suspended

The confirmatory test. Protocol frozen 2026-07-13 (commit `b43a3ca`)
before any injection episode: mechanically derived panel (E-A drift scores
→ dictionary/rank/family filters → two-stage fragment-dominance exclusion,
including a model completion test that catches BPE fragments outranking
their own completions), algorithmic sense sets (strict vintage-minus-web
readout difference on 6 derivation frames disjoint from the 8 evaluation
frames), reference-matching floor (no silent band widening), E-L dose
matching + E-M paired matched-reference scoring, and preregistered
decision rules: H1 = one-sided Fisher exact on pass rates, 12 high-drift
vs 6 rank-matched low-drift words; H2 = bootstrap median margin over the
high arm.

- High arm: fart, plug, trick, cheek, sake, clock, cups, corporate,
  segment, such, remote, background. Low arm: opposing, rose, reaches,
  answered, entrance, promise. Zero derivation attrition.
- Derived sense sets pass face validity (plug → chewing/cigar/
  switchboard; remote → ancestry/contingencies; clock → steeple/chimes);
  `fart`'s set is BPE-fragment noise and stays per the no-veto rule
  (dilution is conservative for H1).
- Interpretation commitments, including the failure branches, are written
  in the prereg. Amendments 1–2 (dated, pre-analysis): analysis-code
  corrections (H2 median, tol_miss policy, completeness guard, sense-hit
  tokenization), outcome-blind validator, 32 tests, hash-verified
  two-node merge. Collection: both nodes clean, **576/576 control cells
  dose-matched, zero tol_miss, zero saturated** — every exclusion rule
  had nothing to exclude; all 18 words usable.

**Confirmatory readout** (one execution of `en_analysis.py`; intervals
are central 95% reference-draw sensitivity intervals; H2's is a bootstrap
sampling CI over words):

| word | arm | margin [draw interval] | pass |
|---|---|---|---|
| fart | high | +7.21 [+6.73, +7.62] | ✓ |
| plug | high | +1.60 [+1.08, +2.06] | ✓ |
| trick | high | +2.07 [+1.46, +2.60] | ✓ |
| cheek | high | +12.27 [+11.71, +12.66] | ✓ |
| sake | high | +0.73 [+0.07, +1.22] | ✓ |
| clock | high | −0.52 [−1.20, +0.07] | ✗ |
| cups | high | +0.98 [+0.34, +1.48] | ✓ |
| corporate | high | +6.27 [+5.87, +6.61] | ✓ |
| segment | high | +2.59 [+2.15, +2.94] | ✓ |
| such | high | −0.03 [−0.53, +0.34] | ✗ |
| remote | high | +0.24 [−1.34, +1.22] | ✗ |
| background | high | +1.18 [+0.64, +1.62] | ✓ |
| opposing | low | +2.07 [+1.27, +2.79] | ✓ |
| rose | low | −0.87 [−1.46, −0.30] | ✗ |
| reaches | low | +2.89 [+2.21, +3.43] | ✓ |
| answered | low | −0.42 [−1.82, +0.35] | ✗ |
| entrance | low | +0.33 [−0.98, +0.93] | ✗ |
| promise | low | +1.31 [+0.68, +1.84] | ✓ |

- **H1 (drift predicts transplantability): FAIL.** 9/12 high vs 3/6 low;
  one-sided Fisher exact p = **0.294**.
- **H2 (positive high-arm margins): PASS.** Median +1.39, bootstrap 95%
  CI [+0.48, +4.43].
- **Low-arm tripwire: FIRED** at exactly its ≥3/6 threshold.

**Verdict, per the frozen interpretation commitments:** the pilot
transplant result does not generalize under blinded derivation —
**E-C/E-L/E-M stand as exploratory case studies only** — and, per the
tripwire branch, **the specificity contrast measures something other
than word-sense drift; the transplant claim is suspended pending
diagnosis.** LOO residuals of *low-drift* words deliver target-specific
readout content vs dose-matched controls just as high-drift words'
residuals do.

Post-hoc observations recorded for the diagnosis (explicitly NOT
reinterpretation; nothing below alters the verdict):

- The two largest margins sit on the panel's most suspect derivations:
  `fart` (+7.2; sense set is far-family fragment vocabulary, and its LOO
  residual's web NNs are farther/far) and `cheek` (+12.3; residual NNs
  are checks/cheque — a near-neighbor family, not a sense). The
  machinery moves exactly the vocabulary the residual encodes, whether
  or not that vocabulary is a "sense."
- Low-arm passes ride derived sets full of 1930 register vocabulary
  (opposing → antagonist/claimants; promise → exacted/pled/guaranty).
  Together these suggest the injectable quantity is **era-specific
  readout vocabulary associated with the token** — register and
  neighborhood included — rather than drifted word senses specifically.
  Consistent with this, drift magnitude does not order the margins
  within either arm.
- A diagnosis experiment (next letter) should manipulate register
  content directly — e.g., register-stripped sense sets, or sense sets
  matched on register while varying drift.

## E-O: Channel decomposition of the E-N margins (`eo_register_strip.py`, `artifacts/eo_register_strip_20260713/`) — EXPLORATORY diagnosis

Decomposes each E-N word's **frozen** target set (ids unaltered, only
labeled) into three channels, then re-scores the E-N primary endpoint
per channel — same injections (ratios pinned from the E-N artifact),
same capped matcher, K=200 draws shared across conditions per frame:

- **register** — token appears in the vintage-specific readout
  vocabulary of ≥3 of 20 generic era-stable filler words (least-drifted
  E-N survivors, length ≥6, panel excluded). Pool = 269 tokens
  (telegrams, despatches, hitherto, proffered, voluminous, …).
  *Operationalization note:* a first pass built the pool from
  `_sense_words` output, whose SENSE_CAP=24 top-k anti-selects shared
  vocabulary — pool degenerated to 8 tokens; fixed pre-run to the
  uncapped strict difference (recorded in `partition.json` params).
- **neighborhood** — string neighbor of the panel word (shared prefix
  ≥3 or Levenshtein ≤2): the BPE-fragment/near-form penumbra.
- **sense_core** — everything else: the putative drifted-sense content.

Partition (id fractions): high arm 10.8% register / 7.7% neighborhood /
81.5% core; low arm 18.8% / 0.9% / 80.3%. Fixed predictions in the
script docstring: register story ⇒ register channel positive in both
arms, core ≈ 0; sense story ⇒ core positive specifically in the high arm.

Per-channel margins (mean over frames of LOO dspec − best-control
dspec, per shared draw; central 95% reference-draw sensitivity
intervals; * = interval excludes 0):

| word | arm | E-N whole | sense_core | neighborhood | register |
|---|---|---|---|---|---|
| cheek | high | +12.27 | −0.23 | **+15.36*** | −0.56 |
| fart | high | +7.21 | +3.59* | **+8.17*** | −0.55 |
| corporate | high | +6.27 | +6.22* | +9.44* | — |
| segment | high | +2.59 | +2.62* | — | −1.25 |
| trick | high | +2.07 | +2.11* | — | −0.08 |
| plug | high | +1.60 | +1.61* | — | −1.18 |
| background | high | +1.18 | +1.39* | — | −0.45 |
| cups | high | +0.98 | +1.00* | — | — |
| sake | high | +0.73 | −0.43 | +2.63* | −1.28 |
| remote | high | +0.24 | +0.18 | — | — |
| such | high | −0.03 | −0.09 | — | −0.34 |
| clock | high | −0.52 | −0.53 | — | −0.49 |
| reaches | low | +2.89 | +2.94* | — | −0.12 |
| opposing | low | +2.07 | +2.17* | — | −1.13 |
| promise | low | +1.31 | +1.54* | +4.19* | −0.31 |
| entrance | low | +0.33 | +0.25 | +2.32* | −1.77 |
| answered | low | −0.42 | −0.46 | — | — |
| rose | low | −0.87 | −0.89 | — | −0.46 |

Arm × channel (mean of per-word means): high/neighborhood +8.90 (4/4
positive), low/neighborhood +3.25 (2/2); high/core +1.46 (8/12),
low/core +0.92 (4/6); high/register −0.69 (**0/9**), low/register −0.76
(**0/5**).

**Both pre-stated stories lose; a third pattern wins:**

1. **Register channel: uniformly non-positive (0/14 words).** Injecting
   a word's LOO residual does not preferentially boost shared vintage
   register — if anything it loses mass relative to matched references.
   The "injectable = era register vocabulary" hypothesis is refuted as
   operationalized. (Scope caveat: register-as-shared-across-fillers;
   a word-specific register component would land in core.)
2. **Neighborhood dominates wherever present (6/6 positive).** cheek's
   entire +12.27 is the check/checks family (core −0.23); fart is
   majority-neighborhood; corporate's +9.44 is a single token,
   `incorporate` — a morphological relative that `same_family`'s
   suffix-stemming missed but Levenshtein ≤2 caught. The two E-N
   headline margins were string-neighborhood artifacts, not sense
   transplant.
3. **Core margins reproduce the E-N whole-set margins almost exactly
   for every uncontaminated word** (segment +2.62 vs +2.59, trick +2.11
   vs +2.07, plug +1.61 vs +1.60, cups +1.00 vs +0.98, reaches +2.94 vs
   +2.89 …) — and the core effect is **arm-nonspecific**: 8/12 high,
   4/6 low, comparable magnitudes. This restates the E-N H1 failure at
   channel resolution: the residual injects the word's *vintage topical
   penumbra*, which exists for drifted and undrifted words alike.

**Working diagnosis:** the transplantable quantity is
word-associated era vocabulary (topical penumbra + string
neighborhood), not drifted word senses and not shared register. A
confirmatory version of this claim needs its own prereg (per the
post-E-N discipline); candidate design: predict core margins from
penumbra size/specificity measured independently of drift.

Status: exploratory, one pass, no tuned thresholds (all constants fixed
pre-run; the register-pool fix predates any model scoring and is the
only post-scaffold change).

**Penumbra pilot (`eo_penumbra_pilot.py` → `penumbra_pilot.json`;
exploratory, artifact-only, no model forwards).** Which derivation-time
word properties order the E-O core margins? Spearman vs core margin,
n=18, 100k-permutation two-sided p:

| predictor | rho | p |
|---|---|---|
| penumbra size (uncapped vintage-specific vocab count) | +0.30 | 0.22 |
| penumbra mean logit | −0.30 | 0.23 |
| penumbra top-10 logit | −0.01 | 0.96 |
| core target-id count | +0.14 | 0.58 |
| LOO residual norm | degenerate (vectors stored unit-norm) | — |
| LOO↔sham residual cosine | −0.26 | 0.30 |
| **first-order alignment** (U·J·residual contrast, core ids vs the word's actual reference-draw ids) | **+0.52** | **0.029** |
| drift arm (high=1) | +0.09 | 0.75 |

Only the mechanistic linearization of the endpoint predicts it —
supporting "the margin measures residual↔readout-direction alignment,
not any scalar word property" — and even it explains only about a
quarter of the rank variance; `fart` realizes +3.59 from near-zero
first-order alignment (nonlinear amplification, consistent with its
fragment-heavy set). Caveats: seven predictors tested post-hoc
(Bonferroni would put fo_align at p≈0.2); fo_align shares the reference
draws with the outcome by construction (it is the endpoint's linear
model, so the test is of linear-response adequacy, not of an
independent property). Design implication for a confirmatory E-P:
preregister first-order alignment as the predictor of realized core
margin on a **fresh** panel, with drift rank as the null contrast.

## E-E: Register transplant by residual averaging — NEGATIVE
(`ee_register.py`, `artifacts/ee_register_20260712/`)

Shared 1930-register direction built by averaging the vice cluster's rotated
LOO residuals (prompt word held out; each word residualized against its own
web vector first). Injected on 5 vice-word prompts × 2 frames × 3 doses vs
generic-1930 mean (10 neutral nouns, same pipeline), sham, random.

- **Crime hits ≈ 0 everywhere**; register indistinguishable from all
  controls. Modern-word suppression is nonspecific (sham suppresses more).
- NN diagnostic: the averaged direction's neighbors are the shared *topic*
  (gaming, sporting, baseball, stakes), not the register. Averaging cancels
  the crime component.
- Register ⊥ generic (cos ≈ −0.004), so the null is not a construction
  artifact.
- Interpretation: the crime penumbra that E-C's per-word gambling residual
  demonstrably carries lives in **word-specific binding**, not as a common
  additive component of the cluster's drift residuals.

## E-E2: Anchor-defined axis transport — POSITIVE
(`ee2_axis_transport.py`, `artifacts/ee2_axis_20260712/`)

Vintage crime axis (10 crime anchors − 10 neutral refs, in vintage steering
space) transported by LOO rotation (fit excludes anchors, refs, prompts, AND
scoring targets). Scoring targets disjoint from anchors (raid, arrested,
convicted, guilty, immoral, vice, jail, prison, illegal…), so hits are
generalization, not tautology. Positive control: web model's own native
crime axis, same construction.

- **Transported axis: 10/10 cells, mean 4.8 disjoint-target hits. Sham 0/10.
  Random 0.1. Web-native control: 4.8, 10/10 — behaviorally identical.**
- cos(transported, web-native) = 0.74 at mid-band.
- Combined E-E/E-E2 picture: **register axes are stable across the century
  and transport essentially losslessly; what drifted is where the vice words
  sit relative to the axis** (E-D crime deltas). Axes stable, word positions
  moved. The 1930 gambling↔crime association can be reinstalled either via
  the word's own residual (E-C, binding included) or by exogenously supplying
  the register axis in a vice context (E-E2) — but not by averaging drift
  residuals (E-E).

## E-F: Axis stability survey (`ef_axis_survey.py`, `artifacts/ef_axes_20260712/`)

8 axes (crime, religion, medicine, commerce, war, science, nature, bipolar
gender), anchor/target disjoint, rotation fit excludes every anchor/ref/
target/prompt word across all axes, injected into NEUTRAL contexts (evening/
town × 2 frames) so the axis does all the work.

- **Static: all 8 axes transport at cos 0.69–0.79** (mean ≈ 0.76, remarkably
  uniform; nature lowest 0.69, war highest 0.79). Compare per-word drift
  cosines spanning 0.19–0.91: axes are far more conserved than words.
- **Behavioral: 8/8 axes at parity — fidelity (transported hits / native
  hits) 0.85–1.50, mean ≈ 1.12. Sham 0.00 in all 32 cells; random ≈ 0.**
- Qualitative (neutral "evening" prompt, baseline = grievance rumination):
  1930 religion axis → "the priest's prayer. He prayed that God would forgive
  him for his faithless worship"; war axis → "He had been a soldier… seen
  many battles"; gender axis → "the woman, and the child. She was a mother"
  (with pronoun flip).
- **Headline structural claim, now general: register/domain axes are
  century-stable and transport at behavioral parity through a single global
  rotation; diachronic semantic change is word positions moving within a
  conserved axis frame — not the frame moving.** (One-axis version shown by
  E-E2; E-F makes it 8/8.)

## E-F2: Designed-to-fail axes (`ef2_fail_axes.py`, `artifacts/ef2_fail_20260712/`)

Can the method detect a NON-conserved axis? Three probes, same machinery:

- **d1_tech** (anchored on E-A's most-drifted words: media, network, script,
  menu, host, profile, spectrum, chat — a coherent web domain, scattered
  unrelated senses in 1930): **cos 0.52–0.58 across all 8 layers — fully
  outside the stable population.** max(d1) = 0.576 < min(any E-F stable axis
  at any layer) = 0.672. Behavioral: transported = 0.00 tech-target hits.
  NN diagnostic: transported axis lands on mediator/meditate/melodies
  (mean of scattered 1930 senses points nowhere); web-native axis lands on
  the coherent tech cluster.
- **d2_scattered** (unrelated LOW-drift anchors, incoherent by construction):
  cos 0.68–0.73 — in band. Incoherence does not break transport.
- **d3_comm** (same conceptual domain as d1, era-stable anchors: message,
  letters, speech, telegraph…): cos 0.69–0.75 — in band. The domain is fine;
  the drifted anchors are what break it.
- Caveat, stated plainly: the behavioral positive control is weak here — the
  web-native tech axis is dominated by its anchors' own token vectors
  (generation loops "menu script"), scoring only 0.25 mean disjoint-target
  hits. The geometric separation carries this result; the behavioral 0.00 vs
  0.25 is directionally consistent but underpowered.
- Upshot: **the method detects moved axes.** E-F's uniform stability band is
  a property of the axes tested, not of the method. Axis conservation is
  real, and it is breakable exactly where E-A says the lexicon moved.

## E-G: Drift-decile band-departure curve (`eg_decile_sweep.py`, `artifacts/eg_decile_20260712/`)

Pool: 5,546 mid-frequency dictionary words (both BPE ranks in [2000, 25000]),
deciled by E-A drift. 20 random 8-anchor axes per decile, single LOO rotation
fit on 15,667 tokens outside the pool. All static; no model loads.

- **Monotone calibration curve**: axis cos@mid rises 0.584 → 0.698 from the
  most-drifted to the most-stable decile, non-decreasing at every step.
  Per-decile sd ≈ 0.015, so the endpoints are ~7σ apart. Sham ≈ 0.01 flat.
- **Per-set Pearson(anchor drift, axis cos) = 0.862** (n = 200).
- **Rank confound resolved**: within-pool drift still correlates with rarity
  (corr(drift, logrank) = −0.71), but partial corr(cos, drift | logrank) =
  **0.726** vs partial corr(cos, logrank | drift) = −0.24. OLS: cos =
  0.347·drift − 0.020·logrank + c, R² = 0.76. The detector detects drift,
  not rarity.
- **Curve predicts the earlier experiments**: linear fit puts d1_tech at
  0.498 predicted vs 0.512 refit-observed; correctly orders nature as the
  weakest stable axis. Residual structure: coherent-domain axes (E-F) sit
  ~+0.06–0.10 ABOVE the random-set curve at matched anchor drift — a
  "coherence bonus": real domains transport slightly better than random
  word sets. Unexplained variance remains (nature vs religion at equal
  anchor drift differ by ~0.07).
- Note the compression: per-word drift spans 0.19–0.89 but 8-word axis cos
  spans only 0.58–0.70 — averaging pools the stable common component. The
  axis detector trades dynamic range for ~10× lower noise.
- **Practical upshot**: cos-vs-band is a calibrated, label-free semantic
  drift detector for any two models with vocabulary overlap — including two
  retrain snapshots of one production model. Recipe: fit rotation on the
  full shared vocab minus probe set, place probe axes on the curve, flag
  departures.

## E-H: Coherence bonus characterization (`eh_coherence.py`, `artifacts/eh_coherence_20260712/`)

60 NN-cluster axes (seed + 7 nearest pool neighbors in vintage dictionary
space, stratified across drift deciles) × k-swap variants (k ∈ 0,2,4,6,8
members replaced by drift-matched random pool words). Drift and rank held
exactly constant across k (0.730 / 9.20 at every level); coherence (mean
pairwise anchor cos) declines 0.337 → 0.076.

- **Dose-response: cos declines monotonically 0.704 → 0.644 as coherence is
  scrambled out.** Δ = +0.060 full-coherent vs full-random — quantitatively
  matching the +0.06–0.10 offset of the E-F domain axes above the E-G
  random-set curve.
- **Partials (n=300)**: coherence +0.612 (controlling drift, rank) — stronger
  than drift itself (+0.472); rank collapses to +0.04.
- **Mechanism identified — signal averaging**: corr(coherence, pre-norm axis
  norm) = 0.97; adding norm to the controls transfers the effect to norm
  (+0.40) and kills coherence (−0.22, collinearity residual). The bonus IS
  the norm of the averaged direction: coherent anchors share a large common
  component that survives averaging; incoherent means are noise-dominated
  residuals, and the rotation conserves the former better than the latter.
- Reframing of the whole axis-stability story: **the rotation conserves
  high-norm shared components; drift lives disproportionately in low-norm
  idiosyncratic residuals.** Axis stability (E-F) and the coherence bonus
  are the same phenomenon at different scales.
- Detector upgrade: calibrate cos against BOTH anchor drift and axis norm
  (two-covariate curve); build probe axes from coherent sets for maximum
  sensitivity.

## E-I: Norm-spectrum conservation map (`ei_norm_spectrum.py`, `artifacts/ei_spectrum_20260712/`)

Eigendecomposition of the vintage dictionary over the mid-frequency pool
(centered unit rows, L31; pool PR = 747). Conservation metric per component:
pattern correlation between the transported direction's word-loading pattern
(W·(u_j R)) and the true pattern (V·u_j) — regularization-free. (First-pass
lstsq-direction cosine was ill-conditioned tail-amplified; discarded.)

- **Conservation is a smooth monotone function of component variance**:
  pattern r = 0.962 (top-10) → 0.929 → 0.894 → 0.834 → 0.731 → 0.569 →
  0.338 → 0.132 → 0.028 (tail). corr(log eigenvalue, pattern r) = **0.86**.
- **Drift energy concentrates in the non-conserved tail**: residual/signal
  energy ratio rises 0.029 (top-10) → 51.8 (tail). Top-500 components carry
  61% of dictionary variance but only 10% of drift energy; components 2000+
  carry 5.9% of variance and **61% of drift energy**.
- Expressibility (best-web-direction pattern fit) stays ≥ 0.94 everywhere —
  near-ceiling by construction (5120 dof); weak diagnostic, ordered but not
  load-bearing.
- **The unifying statement**: the cross-century rotation acts like a low-pass
  filter in the dictionary eigenbasis — conservation ∝ component variance.
  This subsumes everything upstream: E-A's 95% retrieval (neighborhoods live
  in top components), E-F axis parity (coherent axes load on top components),
  E-F2's detected failure (scattered-sense means land in the tail), E-H's
  coherence bonus (norm ≈ top-component loading). The century-invariant part
  of English concept space is its high-variance shared structure; change
  lives in the low-variance idiosyncratic detail.
- Caveat: no spectral noise-floor control on this box (WikiText lenses not
  local). Matrix-level bound from the bridge 2×2: same-model lens-corpus
  perturbation = 0.289 rel-Frobenius vs 0.838 cross-model → lens-fit noise
  ≈ 12% of cross-model residual energy. Tail-concentrated noise cannot be
  fully excluded without a second same-model lens fit (~94 min/model to
  produce).

## E-J: Whitened-rotation control (`ej_whitened_rotation.py`, `artifacts/ej_whitened_20260712/`)

The E-I gradient could have been estimator bias: Procrustes on raw vectors
allocates fit capacity ∝ variance, which would produce a head-favoring
conservation curve even on uniformly conserved geometry. Control: whiten each
dictionary in its own fit-set eigenbasis (condition-capped at 100×), fit R on
whitened vectors, evaluate the same pool eigencomponents with the same
loading-pattern metric in original coordinates via the composite map. Raw and
whitened curves computed in one pipeline; only the estimator differs.

- **The gradient survives: head(0–100) 0.880 / tail(2000+) 0.055 whitened,
  vs 0.915 / 0.078 raw. Gradient 0.824 vs 0.837 — 98% retained.**
  corr(log eigenvalue, pattern r): 0.821 whitened vs 0.860 raw.
- Whitened curve uniformly slightly lower — the expected signature of a
  variance-blind fit paying a head tax to chase unalignable tail directions.
  Capacity reallocation, no shape change.
- **Verdict: the low-pass structure is a property of the geometry, not the
  estimator. Pretraining on corpora a century apart genuinely conserves
  high-variance dictionary structure preferentially.**

## E-K: Spectral noise floor — HEADLINE SHIPS
(`ek_noise_floor_fit.py`, `ek_noise_floor_analysis.py`,
`artifacts/ek_noise_floor_20260712/`)

Two independent lens fits of talkie-1930-13b-base on disjoint seeded halves
of the 233 bridge prompts (117/116), exact production config, ~193 min each
on the GB10 (bf16 memory-efficient loader; smoke fit validated against the
production lens at 0.999 float64 matrix cosine — fp32 flatten-dot shows
cos > 1 on 210M-element matrices; use float64 for lens-level cosines).
Identical E-I measurement between the halves (same pool, same
Procrustes-outside-pool estimator, same eigenbasis), so the floor includes
estimator noise, and it is ~2x conservative (116-prompt halves vs 233-prompt
production fits).

Pre-registered decision rule: floor tail r ≈ 0.9 → headline ships;
≈ 0.1 → tail claim deflates to estimation noise.

- **Floor tail (2000+) pattern-r = 0.975** vs cross-century 0.078. Floor is
  ≥ 0.955 in every bin including 3500–5120.
- **Total same-model residual energy = 0.001× the cross-century residual.**
  Deep-tail bin residual/signal: floor 0.031 vs cross 51.8.
- **Verdict: the tail non-conservation is drift, not estimation noise. The
  "61% of drift energy in components carrying 5.9% of variance" headline is
  real.** Both confounds (estimator: E-J; noise floor: E-K) are closed.

## E-Q: Transform-family foil (`eq_transform_foil.py`, `artifacts/eq_transform_foil_20260715/`) — EXPLORATORY

Do the vintage→web maps belong to the model pair, or to the corpus used to
fit the Jacobian lenses? The clean pre-1931 bridge lenses and the retained,
known-contaminated WikiText lenses provide two views of the same checkpoints.
For each view, E-Q constructs row-normalized `V = U·J` dictionaries over the
same 26,503 shared word tokens. One seeded 65/10/25 train/validation/test split
is shared across corpora. The all-layer screen fits origin-preserving
Procrustes maps; L31 additionally compares rotation, scaled rotation, and a
validation-selected ridge-linear affine map.

- **The corpus effect is small and symmetric on held-out geometry.** At L31,
  the clean and foil rotations have Frobenius cosine **0.960** and differ in
  action by **0.304** on clean test rows / **0.307** on foil rows. Direct
  cross-application loses only 0.027 paired cosine in either direction
  (own 0.477–0.478; transferred 0.449–0.451). Retrieval remains 94.4% vs
  94.7–94.9% own.
- **The raw matrix norm fails as a primary distance.**
  `||R_clean − R_foil||F / sqrt(d) = 0.288`, but rotations fit on disjoint
  halves of the *same* corpus are far less stable: norm 1.240 and held-out
  action disagreement 0.958 (clean) / 0.936 (foil). With word halves matched,
  the clean-vs-foil action gap reproduces at 0.306–0.309. The observed corpus
  gap is therefore about one-third of the half-sample action gap and
  one-quarter of the half-sample full-matrix gap; weakly constrained
  directions dominate the latter.
- **Corpus agreement tightens monotonically with depth.** Rotation cosine
  rises **0.928 → 0.979** from L27→L34 while action disagreement falls
  **0.411 → 0.224** (clean probes; foil 0.418→0.229). At the same time each
  rotation's own paired cosine falls 0.526→0.457. The two estimates converge
  even as “one rotation predicts the whole dictionary” becomes a weaker
  approximation.
- **“Roughly rotational” is useful but incomplete.** At L31 the clean/foil
  origin rotations achieve paired cosine 0.477/0.478, centered R²
  −0.047/−0.045, and 94.7%/94.9% retrieval. A single fitted contraction
  (scale **0.631/0.620**) raises paired cosine to 0.500/0.510 and R² to
  0.159/0.158. Ridge-linear maps raise these again to **0.561/0.561** and
  **R² 0.265/0.252**. The validation optimum is bracketed at the same ridge
  multiplier (1.0) for both corpora. Because every target row has unit norm,
  the fitted 0.62–0.63 scale is optimal attenuation of an imperfect predictor,
  **not evidence that the web geometry is literally contracted.**
- **The non-rotational remainder also replicates.** The two ridge-linear maps
  have Frobenius cosine **0.952** and action disagreement 0.300–0.306. Their
  singular spectra are nearly identical (median 0.160/0.158; p95
  0.635/0.610; scaled-polar error fraction 0.674/0.669). Cross-corpus linear
  transfer costs only 0.025–0.030 paired cosine and retains R² 0.233–0.240.
  Replacing the linear map by its polar rotation erases the gain, so
  direction-dependent weighting—not merely a differently estimated
  rotation—carries predictive signal. The singular values themselves combine
  geometry with ridge shrinkage and are not yet interpretable as physical
  stretch.

**Working description:** the two Talkies share a corpus-robust,
rotation-like change of address plus a regularized, anisotropic predictive
correction. It is not a literal global rotation, but E-Q does **not** yet
establish literal contraction or stretch. Even the validated linear family
explains only 25–27% of centered held-out variance. The WikiText result is a
useful contaminated foil, not an independent clean replication; the linear
map is high-capacity and this is an exploratory family screen. The natural
next test is to localize the non-rotational gain in the E-I eigen-spectrum:
conserved head, drifting tail, or both.

## E-R: Exact corpus midpoint path (`er_midpoint_path.py`, `artifacts/er_midpoint_path_20260715/`) — EXPLORATORY

Does a 50/50 bridge/WikiText lens induce a version transform halfway between
the endpoint transforms? This question has an exact first stage: `jlens.fit`
is a per-prompt arithmetic mean, and both endpoint lenses use 233 prompts with
matching settings, so `J_mid = (J_bridge + J_foil)/2` is exactly the lens over
all 466 prompts. Raw `U·J` dictionaries inherit that midpoint algebraically.
E-R then applies the nonlinear steps—row normalization and a fresh Procrustes
fit on the E-Q split—and locates the resulting transform between the endpoint
maps by its action on fixed held-out probe dictionaries. Coordinate `t=0` is
bridge, `t=1` is foil; off-path residual is reported separately.

- **The transform lands halfway at every layer.** The pooled held-out action
  coordinate is **0.515, 0.514, 0.513, 0.509, 0.509, 0.508, 0.506, 0.508**
  from L27→L34. The full band lies in **[0.506, 0.515]** without any fitted
  interpolation parameter.
- **The nonlinear bend is small and decreases monotonically with depth.**
  Off-path action residual falls **13.8% → 12.9% → 12.4% → 10.8% → 9.9%
  → 9.3% → 8.6% → 7.9%** of the bridge-to-foil endpoint gap. This mirrors
  E-Q's monotone convergence between independently estimated corpus maps.
- **The rotation-manifold midpoint is closer still.** The fitted midpoint map
  and the polar factor of `(R_bridge + R_foil)` have held-out action cosine
  **0.99885–0.99993** across all probe corpora/layers; relative action
  disagreement ranges **1.2–4.8%** and tightens with depth.
- **Normalization contributes only mild curvature before the transform fit.**
  The normalized vintage dictionary has `t=0.530→0.510`, the web dictionary
  `t=0.498→0.500`, with off-path residual 2.5–4.8%. Raw midpoint error is
  ~1.7e−6 relative (floating accumulation only). The midpoint map's own
  held-out paired cosine also interpolates the endpoint scores at every layer.

**Interpretation:** corpus interpolation in lens space induces an almost
geodesic interpolation of the model-to-model transform. The result is
deterministic conditional on the two fitted endpoints; it does not yet say
whether the 8–14% bend exceeds prompt-sampling noise. E-R therefore freezes
two complementary 233-prompt mixtures (116/117 and 117/116 bridge/foil,
disjoint and exhaustive) for four matched cloud fits. Their separation will
measure finite-prompt variation, while their average-vs-endpoint-midpoint gap
will expose cloud hardware/numerical displacement.

## E-R cloud control: Complementary sampling around the midpoint (`er_cloud_mixture_analysis.py`, `artifacts/er_cloud_mixture_analysis_20260716/`) — EXPLORATORY

Four new lenses fit the two Talkie versions on two complementary balanced
corpora. Mix A contains 116 bridge + 117 foil passages; mix B contains
117 bridge + 116 foil passages. Each has 233 passages, they are disjoint, and
their union exhausts all 466 endpoint passages exactly once. The completed
fits share one frozen source commit (`ea5993a`), script SHA, runtime, and matched
RTX PRO 6000 Blackwell hardware. A spot attempt was preempted before producing
any completed lens; the recorded results are the unchanged non-spot retry.

- **The sampling center reproduces the exact midpoint path.** Averaging the
  two fitted rotations' held-out actions gives coordinates **0.5145, 0.5134,
  0.5126, 0.5087, 0.5087, 0.5079, 0.5061, 0.5081** from L27→L34. These differ
  from the exact-midpoint coordinates by at most **0.00049**. Center off-path
  residual falls monotonically **13.6% → 7.8%**, within 0.24 percentage points
  of the exact-midpoint curve at every layer.
- **The cloud fits close the raw lens identity to 0.025%.** For each model and
  layer, `(J_mixA + J_mixB)/2` differs from
  `(J_bridge + J_foil)/2` by only **0.022–0.025%** in relative Frobenius norm.
  This bounds numerical/hardware displacement far below the geometric effects
  being discussed.
- **Finite-corpus variation is real, mostly sideways, and shrinks with
  depth.** The complementary sampling half-span in held-out transform action
  decreases monotonically from **9.34% to 7.94%** of the endpoint displacement.
  Yet the individual along-path coordinates occupy only **0.504–0.518**, and
  their largest separation is 0.0077. Most of the sampling wobble therefore
  lies off the bridge→foil chord rather than changing the halfway conclusion.
- **The late-layer bend is not cleanly larger than one sampling realization.**
  Center curvature is about 1.45× the complementary half-span at L27, but the
  ratio tightens to about 0.98× by L34. The midpoint *location* is robust; the
  final few layers' 8–9% off-path curvature is the same scale as finite-prompt
  wobble and should not be over-interpreted as a precisely resolved nonlinear
  arc.

**Interpretation:** the user's halfway prediction survives actual refitting,
not just algebraic lens merging. Complementary resampling leaves a sizable
off-axis uncertainty cloud, but its center recovers the exact midpoint path
almost perfectly and numerical/hardware displacement is negligible. One
complementary partition calibrates scale; it is not a multi-seed confidence
interval.

## Next

- Write-up: spectral arc ("conserved spectrum, drifting tail") is
  paper-ready — E-I/E-J/E-K unaffected by the E-N outcome. The transplant
  arc now ends at E-N (negative) + E-O (diagnosis); write it up as such.
- Confirmatory follow-up to E-O's working diagnosis (own prereg, new
  letter): the penumbra pilot narrows the design — scalar penumbra
  properties don't order core margins, first-order residual↔readout
  alignment does (rho +0.52, p 0.029 unadjusted, n=18). E-P should
  preregister fo_align as predictor of realized core margin on a fresh
  panel, drift rank as the null contrast.
- Multi-seed generation stats; forward/inverse asymmetry quantification.
- POS-corrected predicative frames for the adjective/adverb half of E-D.
- Behavioral axis controls: subtract anchor own-token components.
- Bonus artifact: the two half-lenses merge (jlens.merge) into a 233-prompt
  lens fitted on this box — could be published alongside the originals.
