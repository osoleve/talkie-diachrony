"""Generate the Talkie Diachrony walkthrough. Use --execute to refresh outputs."""

import argparse
from hashlib import sha256
from pathlib import Path
from textwrap import indent

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def py(source):
    cells.append(nbf.v4.new_code_cell(source))


def live(source):
    """Keep the original model-dependent calculations available as opt-ins."""
    py("# Optional GPU calculation. See RUN_LIVE in the first cell.\n"
       "if RUN_LIVE:\n" + indent(source.rstrip(), "    ") + "\n")


md("""\
# Talkie Diachrony · What changes around a word?

In Talkie 1930, *odds* sits near *obstacles* and *disadvantage*. In Talkie Web,
*probability* moves from twelfth to second place among its neighbors. How far
can we go from a shift in association to a claim about a change of sense?

- **For a close reading**, start with the prompted words in §4 and try changing
  the word in the plot in §5. Compare *odds*, *probability* and *hazard*.
- **For the geometry**, see §§1–3 and §11. After alignment the models agree
  most on the directions that explain the most variation across tokens.
- **For the intervention**, follow the four pilot words in §6 through the
  controls in §§12–13. The preregistered test in §14 **failed** to show that
  the effect was specific to high-drift words. In §15, look for *cheek*.

**Run all** from the repository root with the [notebook dependencies](requirements-notebook.txt).
The default path uses only the saved results and runs on CPU. All model outputs
come from the archive. Set `RUN_LIVE` only on a configured research machine to
also rebuild one layer of geometry and load the auxiliary tensors in §§3 and 8.
See the [experiment guide](docs/experiments.md) for those prerequisites.
""")

py("""\
import json
from pathlib import Path

import matplotlib.pyplot as plt

RUN_LIVE = False
ART = Path("artifacts")
if not ART.is_dir():
    raise FileNotFoundError("Start the notebook from the talkie-diachrony repository root.")

def jload(p):
    return json.loads(Path(p).read_bytes())

def table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(str(c).rjust(w) for c, w in zip(r, widths))
    print(line(headers)); print(line(["-" * w for w in widths]))
    for r in rows: print(line(r))

manifest = jload("manifest.json")
""")

md("""\
## 1. The instruments

Two 13B base models share an architecture. One was trained on pre-1931
writing, the other on modern web text. The lens fits use the same **233
passages from 1880–1930**. That controls the lens sample. The models' training
data can differ in genre and source as well as date. See the manifest for
the limits of the comparison.

The lens for layer $\\ell$ stores $J_\\ell = \\mathbb{E}\\,
[\\partial h_{\\text{final}} / \\partial h_\\ell]$, the corpus-average Jacobian
transporting a residual into the final-layer basis before the model's own
unembedding.
""")

py("""\
for key in ("vintage", "web"):
    m = manifest["lenses"][key]["fit_metadata"]
    name = m["model_name"]
    print(f"{name}: layers {m['source_layers'][0]}-{m['source_layers'][-1]} -> "
          f"L{m['target_layer']}, d={5120}, prompts={m['n_prompts']}, "
          f"fit {m['elapsed_seconds']/60:.0f} min on {m['gpu']}")
""")

md("""\
## 2. Steering dictionaries

The per-layer *steering dictionary* assigns each vocabulary token $t$ the
direction $v_{t,\\ell} = J_\\ell^\\top u_t$ — the layer-$\\ell$ input direction
that most increases $t$'s future logit (to first order). In matrix form
$V_\\ell = U\\,J_\\ell$ over the token rows $U$ of the unembedding.

The two models have independently trained BPE vocabularies, so we work over
their intersection. Two gotchas learned the hard way:

- `vocab.txt` holds >65k merges but the models use ranks < 65535 only;
- BPE *prefix fragments* (`belie`, `condu`) encode tokenizer machinery, not
  so even an alphabetic string can be part of a longer word. E-A keeps
  leading-space ASCII alphabetic tokens of length ≥3. Later filters vary.
""")

py("""\
ea = jload(ART / "ea_20260712/results.json")
print(f"{ea['n_shared']:,} shared tokens · {ea['n_fit']:,} for alignment · {ea['n_test']:,} held out")
""")

live("""\
import torch
import torch.nn.functional as F
DEV = "cuda"
from ea_dictionary_geometry import (LENS_DIR as LENSES, VINTAGE_SNAP, WEB_SNAP, clean_word_tokens,
                                    load_jacobians, load_unembedding, procrustes)

vv = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
wv = clean_word_tokens(WEB_SNAP / "vocab.txt")
shared = sorted(set(vv) & set(wv))
words = [t.decode("utf-8", "replace").strip() for t in shared]
print(f"clean word tokens: vintage {len(vv)}, web {len(wv)}, shared {len(shared)}")

vid = torch.tensor([vv[t] for t in shared]); wid = torch.tensor([wv[t] for t in shared])
U_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(DEV)
U_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(DEV)
J_v = load_jacobians(LENSES / "talkie-1930-13b-base/jacobian_lens.pt")
J_w = load_jacobians(LENSES / "talkie-web-13b-base/jacobian_lens.pt")

L = 31
V = F.normalize(U_v @ J_v[L].to(DEV), dim=1)   # vintage dictionary at L31
W = F.normalize(U_w @ J_w[L].to(DEV), dim=1)   # web dictionary at L31
print(f"dictionaries at L{L}: {tuple(V.shape)} per model")
""")

md("""\
## 3. E-A · Matching held-out tokens

**Retrieval.** Fit one orthogonal rotation $R$ (Procrustes) on 75% of
shared tokens; ask whether held-out vintage entries land nearest their own web
counterparts. Identity (no rotation) is the "coordinate systems are unrelated"
baseline; shuffled-correspondence CKA is the relational-geometry noise floor.
""")

live("""\
g = torch.Generator().manual_seed(1930)
perm = torch.randperm(len(shared), generator=g)
n_fit = int(len(shared) * 0.75)
fit_i, test_i = perm[:n_fit].to(DEV), perm[n_fit:].to(DEV)

R = procrustes(V[fit_i], W[fit_i])
sim = F.normalize(V[test_i] @ R, dim=1) @ W[test_i].T
ret = float((sim.argmax(1) == torch.arange(len(test_i), device=DEV)).float().mean())
ret0 = float(((V[test_i] @ W[test_i].T).argmax(1) == torch.arange(len(test_i), device=DEV)).float().mean())

def cka(x, y):
    xc, yc = x - x.mean(0, keepdim=True), y - y.mean(0, keepdim=True)
    return float((xc.T @ yc).square().sum() /
                 ((xc.T @ xc).square().sum().sqrt() * (yc.T @ yc).square().sum().sqrt()))

shuf = torch.randperm(len(shared), generator=g).to(DEV)
print(f"L{L}: retrieval@1 = {ret:.3f}  (chance {1/len(test_i):.5f}, identity {ret0:.4f})")
print(f"L{L}: CKA = {cka(V, W):.3f}  (shuffled floor {cka(V, W[shuf]):.3f})")
""")

py("""\
rows = [[l, f'{r_["retrieval_at_1"]:.2%}', round(r_["cka"], 3), round(r_["cka_shuffled"], 3),
         round(r_["pr_vintage"]), round(r_["pr_web"])]
        for l, r_ in sorted(ea["layers"].items(), key=lambda kv: int(kv[0]))]
table(rows, ["layer", "retrieval@1", "CKA", "CKA shuf", "PR 1930", "PR web"])
print(f"\\nwithin-model cross-layer CKA ceiling: "
      f"{ea['cka_within_vintage_L27_L34']:.3f}")
""")

md("""\
The nearest web token matches the held-out 1930 token about 95% of the time.
This is a test of identity among 6,626 alternatives. A token can still have
very different neighbors. CKA (centered kernel alignment) compares the
similarities among all the rows. PR (participation ratio) estimates how
many dimensions carry substantial variation.

**Per-token drift** is indexed by post-rotation cosine. Lower cosine means
more drift. Raw lists include fragments, and both models' token ranks correlate
with the score. The optional cell adjusts for merge rank using the full
untracked score tensor and the system word list.
""")

live("""\
d = torch.load(ART / "ea_20260712/drift_scores.pt", weights_only=False)
dwords, drift = d["words"], d["mean_drift"]
dvid, dwid = d["vintage_ids"].float(), d["web_ids"].float()
dictionary = {w.strip().lower() for w in open("/usr/share/dict/words")}
keep = [i for i, w in enumerate(dwords) if w.islower() and len(w) >= 4 and w in dictionary]
idx = torch.tensor(keep)
x = (torch.log1p(dvid[idx]) + torch.log1p(dwid[idx])) / 2
y = drift[idx]
beta = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
resid = (y - y.mean()) - beta * (x - x.mean())
order = resid.argsort()
print("most drifted (freq-adjusted):",
      ", ".join(dwords[keep[int(j)]] for j in order[:30]))
print("\\nleast drifted:",
      ", ".join(dwords[keep[int(j)]] for j in order[-12:]))
""")

md("""\
The word comparisons below use the existing E-B selection. They show some
of the limits of treating the token itself as the unit of meaning.

## 4. E-B: Does static drift predict live workspace content?

20 high-drift nouns and 20 controls in neutral frames; top-k J-lens readouts at
band layers, both models (regenerate: `eb_readout_divergence.py`, needs one
13B load per model).
""")

py("""\
eb = jload(ART / "eb_20260712/analysis.json")
print(f"mean Jaccard, high-drift words : {eb['mean_jaccard_high_drift']:.3f}")
print(f"mean Jaccard, control words    : {eb['mean_jaccard_low_drift']:.3f}")
print(f"Reported rank association (static cosine, overlap): {eb['spearman_jaccard_vs_static_cos']:.2f}\\n")
from tools.word_atlas import readouts, frequent
for r, vintage, web in readouts():
    if r["word"] in {"atomic", "grid", "chat", "letter"}:
        print(f"{r['word']} (Jaccard {r['jaccard']:.3f})")
        print(f"  1930 ({len(vintage)} forms)  {frequent(vintage)}")
        print(f"  Web  ({len(web)} forms)  {frequent(web)}")
""")

md("""\
Each count is the number of top-50 lists containing that form, across
three prompts and eight layers. Jaccard overlap divides the number of
shared forms by the size of their union. We recompute it for all 40 words
from the archived lists and compare it with the reported values.

For **atomic**, the 1930 lists yield just *theory* and *weight* after
filtering, with *weight* in one list. The web lists yield 91 forms.
A striking contrast can owe something to which strings survive the filter.
Use [the atlas](docs/words.md#prompted-readouts) to find counterexamples.

## 5. E-D: Valence and crime — the probability/odds cluster

Anchor-defined axes (15+15 era-stable valence words; separately 15 crime
anchors vs neutral references), z-scored over all shared tokens per model.
Started from a mood-ring observation of a weak valence change.
""")

py("""\
ed = jload(ART / "ed_20260712/static_valence.json")
print(f"valence: cluster mean Δ(web−1930) = {ed['cluster_mean_delta']:+.3f} "
      f"(population σ {ed['delta_dist']['std']}), t = {ed['cluster_t_vs_population']}")
rows = [[r["word"], r["z_vintage"], r["z_web"], r["delta"], r["delta_percentile"]]
        for r in ed["cluster"][-8:]]
table(rows, ["word", "z 1930", "z web", "Δ", "pctl"])
from tools.plot_neighbors import plot_neighbors
plot_neighbors(ed["neighbors"], "odds")  # Try "hazard" or "probability".
plt.show()

crime = jload(ART / "ed_20260712/crime_axis.json")
print(f"\\ncrime axis: cluster mean Δ = {crime['cluster_mean_delta']:+.3f}")
top = sorted(crime["rows"], key=lambda r: r[1], reverse=True)[:6]
table([[w, round(a, 2), round(b, 2)] for w, a, b, *_ in top],
      ["word", "crime z 1930", "crime z web"])
""")

md("""\
The valence shift is larger for *gambling* (+1.36) than for *probability*
(+0.02). Yet *probability* moves from +1.28 to +0.20 on the crime axis.
These are separate dimensions of association. A claim about changing social
attitudes would need evidence from historical usage.

The first prompted analysis put some adjectives and adverbs in noun slots
(“the probably”). Only the noun comparison used appropriate frames.

## 6. E-C · Steering four pilot words

Rotate a 1930 vector into web coordinates and add it during generation at
the final position of each selected layer. The **residual** removes the
component parallel to the web model's vector for that token. What remains
can carry associations, spelling effects and alignment error. The held-out
test in §14 is essential for interpreting these examples.

Dose matters: ratio 0.5 compounds across 8 layers into token loops; the
usable band is 0.08–0.15 (KL 0.2–4 nats). Regenerate:
`python ec_transplant.py prep` followed by `python ec_transplant.py run`.
""")

py("""\
ec = jload(ART / "ec_20260712/transplant_results.json")
for cond in ("none", "own@0.15", "rotated@0.15", "residual@0.15"):
    r = ec["atomic"][cond]
    kl = r.get("kl_vs_base", 0.0)
    print(f"atomic/{cond:13s} KL={kl:5.2f}  {r['text'][:95].strip()!r}")
print()
print("grid/residual@0.15:", repr(ec["grid"]["residual@0.15"]["text"][:95].strip()))
""")

md("""\
The unsteered web continuation for *atomic* mentions the Manhattan Project.
After adding the residual it mentions molecular weight. Amplifying the web
vector alone produces repetition. Which aspect of the donor word moved?

**Falsification battery** (`ec_falsify.py`): leave-words-out rotation (F0),
sham rotation with permuted correspondence (F1), unrotated vintage vector
(F2), cross-word specificity (F3), 8-draw random null (F4), model-derived
target sets (F5). Scoring counts only readout words *newly introduced* vs the
unsteered baseline.
""")

py("""\
fa = jload(ART / "ec_falsify_20260712/falsify_analysis.json")
rows = [[k, v["loo"], v["sham"], v["raw"], max(v["nulls"]), v["p_emp"]]
        for k, v in fa.items()]
table(rows, ["word/target", "LOO", "sham", "raw", "null max", "p_emp"])

fr = jload(ART / "ec_frames_20260712/frames_analysis.json")
print("\\nframe diversity (8 frames/word):")
table([[w, s["loo_nonzero_frames"], s["wins_vs_best_control"], s["ties"]]
       for w, s in fr.items()],
      ["word", "nonzero/8", "wins/8", "ties"])

fres = jload(ART / "ec_falsify_20260712/falsify_results.json")
print("\\nspecificity: grid-residual injected into the ATOMIC prompt ->")
print(" ", repr(fres["atomic"]["cross:grid"]["text"][:100].strip()))
""")

md("""\
For the hand-selected targets, sham and raw controls sometimes produce one
hit. The random draws produce none. Across the eight frames for four words
there are 27 wins and five ties against the best control. §12 checks how
much each intervention changes the output distribution.

**Inversion** (`ec_invert.py`) uses the transpose of the rotation to
steer Talkie 1930 with a direction from Talkie Web.
""")

py("""\
inv = jload(ART / "ec_invert_20260712/invert_results.json")
print("1930 baseline :", repr(inv["atomic"]["0"]["none"]["text"][:90].strip()))
print("1930 + residual:", repr(inv["atomic"]["0"]["loo_residual"]["text"][:110].strip()))
print()
print("(unsteered 1930 'gambling', newspaper frame:",
      repr(inv["gambling"]["1"]["none"]["text"][:80].strip()), ")")
""")

md("""\
These are individual continuations. They illustrate how steering can draw
on material already available to the receiving model. They cannot establish
the origin or historical novelty of a concept.

## 7. E-E / E-E2: What is a register, geometrically?

Two attempts to transplant the 1930 crime *register* (rather than a word):

- **E-E (negative)**: averaging the vice cluster's rotated residuals cancels
  the register — the mean keeps the shared *topic* (gaming, sporting), crime
  hits ≈ 0, indistinguishable from a generic-1930 direction built identically
  from neutral nouns.
- **E-E2 (positive)**: an **anchor-defined axis** (10 crime anchors − 10
  neutral refs, scoring targets fully disjoint from anchors) transports at
  parity with the web's own native crime axis.
""")

py("""\
ee2 = jload(ART / "ee2_axis_20260712/axis_analysis.json")["agg"]
table([[c, round(sum(v) / len(v), 2), f"{sum(x > 0 for x in v)}/{len(v)}"]
       for c, v in ee2.items()],
      ["condition", "mean disjoint-target hits", "nonzero cells"])
""")

md("""\
## 8. E-F / E-F2: Axis stability is general — and breakable

Eight axes (crime, religion, medicine, commerce, war, science, nature, bipolar
gender) transported into *neutral* contexts; then three designed-to-fail
probes: **d1_tech** anchored on the most-drifted words (a coherent web domain
that was scattered senses in 1930), **d2_scattered** (incoherent but
era-stable anchors), **d3_comm** (same domain as d1, stable anchors).
""")

live("""\
surv = torch.load(ART / "ef_axes_20260712/axis_survey_vectors.pt", weights_only=False)
fail = torch.load(ART / "ef2_fail_20260712/fail_axes_vectors.pt", weights_only=False)
layers = surv["layers"]

plt.figure(figsize=(7, 4))
for name, cs in surv["cos"].items():
    plt.plot(layers, [cs[l] for l in layers], color="grey", alpha=0.6, lw=1)
plt.plot(layers, [fail["cos"]["d1_tech"][l] for l in layers], "r-o", label="d1_tech (drifted anchors)")
plt.plot(layers, [fail["cos"]["d2_scattered"][l] for l in layers], "b--", label="d2_scattered (stable, incoherent)")
plt.plot(layers, [fail["cos"]["d3_comm"][l] for l in layers], "g--", label="d3_comm (same domain, stable anchors)")
plt.xlabel("layer"); plt.ylabel("cos(transported, web-native)")
plt.title("Axis transport: 8 stable axes (grey) vs designed-to-fail probes")
plt.legend(); plt.tight_layout(); plt.show()

""")

py("""\
ef = jload(ART / "ef_axes_20260712/axis_survey_analysis.json")
table([[a, v["cos_mid"], round(sum(v["transported"]) / len(v["transported"]), 2),
        round(sum(v["webnative"]) / len(v["webnative"]), 2), v["fidelity"]]
       for a, v in ef.items()],
      ["axis", "cos@mid", "transported hits", "native hits", "fidelity"])
""")

md("""\
The table uses the saved E-F summary. The optional plot also uses the E-F2
vector files. The original run found lower alignment for the technology
probe than for any of the eight stable axes. The next section shows the
mid-layer comparison for the subset included in E-G.

## 9. E-G: The calibrated drift detector

200 random 8-anchor axes across ten drift deciles of a frequency-controlled
pool, one LOO rotation. Rank confound handled by partial correlation:
partial(cos, drift | log-rank) = **0.73** vs partial(cos, log-rank | drift) =
−0.24. Here drift is a geometric score, with lower cosine indicating more change.
""")

py("""\
eg = jload(ART / "eg_decile_20260712/decile_sweep.json")
xs = [r["mean_anchor_drift"] for r in eg["rows"]]
ys = [r["cos_mid_mean"] for r in eg["rows"]]
es = [r["cos_mid_sd"] for r in eg["rows"]]
plt.figure(figsize=(7, 4))
plt.errorbar(xs, ys, yerr=es, fmt="o-", capsize=3, label="random 8-anchor sets (20/decile)")
for name, v in eg["ef_validation"].items():
    plt.scatter([v["anchor_drift"]], [v["observed_refit"]],
                marker="x" if name == "d1_tech" else "^",
                color="red" if name == "d1_tech" else "green", zorder=5)
    offset = (-37, 4) if name == "science" else (5, 4)
    plt.annotate(name, (v["anchor_drift"], v["observed_refit"]), fontsize=8,
                 xytext=offset, textcoords="offset points")
plt.ylim(.495, .793)
plt.xlabel("Mean token cosine after alignment (higher = less drift)")
plt.ylabel("Axis cosine at layer 31")
plt.title(f"Anchor similarity and axis alignment (Pearson r = {eg['pearson_mid']:.2f})")
plt.legend(); plt.tight_layout(); plt.show()

""")

md("""\
## 10. E-H: The coherence bonus and its mechanism

Replace up to eight members of a group of close neighbors with random
words matched on drift. Across the five conditions, mean cosine stays
near 0.730 and mean log rank varies between 9.18 and 9.21.
""")

py("""\
eh = jload(ART / "eh_coherence_20260712/coherence.json")
dr = eh["dose_response"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
for ax, key, title, color in zip(axes, ["coherence_v", "cos"],
        ["Anchor coherence", "Axis alignment"], ["#a03d1e", "#146764"]):
    ax.plot([r["k"] for r in dr], [r[key] for r in dr], "o-", color=color)
    ax.set(title=title, xlabel="Number of anchors replaced", ylabel="Mean cosine",
           xticks=[0, 2, 4, 6, 8])
plt.tight_layout()
plt.show()
p = eh["partials"]
print(f"partial(cos, coherence | drift, rank) = {p['coherence']:+.3f}")
print(f"partial(cos, drift | coherence, rank) = {p['drift']:+.3f}")
print(f"partial(cos, coherence | drift, rank, norm) = {p['coherence_given_norm']:+.3f}")
""")

md("""\
The association with coherence shrinks and changes sign after controlling for the norm of
the averaged direction. A possible explanation is that a shared component
survives averaging more easily in a coherent group.

## 11. E-I, E-J and E-K · Where the models agree

At layer 31, rank the principal components of the 1930 dictionary by
variance over 5,546 tokens excluded from the alignment fit. For each
component, project the words onto that direction. Do the web projections,
using the rotated direction, put the same words high and low? **Pattern r**
is the correlation of those two lists of numbers.

- **E-J** repeats the fit with whitening to reduce the influence of
  high-variance directions when learning the rotation.
- **E-K** compares two lenses for the same 1930 model fitted on disjoint
  halves of the original sample. This checks sensitivity to lens fitting.

The [coordinate note](docs/experiments.md#residual-energy) explains why
this plot uses pattern correlation and omits the archived estimates of
residual energy by component.
""")

py("""\
ei = jload(ART / "ei_spectrum_20260712/spectrum.json")
ej = jload(ART / "ej_whitened_20260712/whitened_control.json")
ek = jload(ART / "ek_noise_floor_20260712/noise_floor_analysis.json")

mids = [(lo + hi) / 2 for lo, hi in (r["bin"] for r in ek["bins"])]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.semilogx(mids, [r["floor_r"] for r in ek["bins"]], "^:", color="#555e70",
            label="Same model, separate fits (E-K)")
ax.semilogx(mids, [r["cross_r"] for r in ek["bins"]], "o-", color="#146764",
            label="Across models (E-K)")
ax.semilogx(mids, [r["whitened"] for r in ej["bins"]], "s--", color="#a03d1e",
            label="Across models, whitened (E-J)")
ax.set(xlabel="Component rank (bin midpoint, log scale)", ylabel="Mean pattern correlation",
       ylim=(-.03, 1.06), title=f"Agreement across {ei['pool']:,} tokens at layer 31")
ax.legend(loc="lower left")
plt.tight_layout()
plt.show()

v = ek["verdict"]
print(f"Tail (indices 2000–5119): same model {v['floor_tail_r']}, across models {v['cross_tail_r']}")
print("E-J: first 100 and last 3,120 components", ej["head_tail"])
""")

md("""\
Across models, agreement drops as components account for less variation.
The decline persists with whitening. Agreement stays high for two fits of
the same model. The split-half result addresses one source of uncertainty.
It cannot separate changes in usage from differences in training or tokenization.

## 12. E-L: Matched effective dose — is it the sense, or just the kick?

External review caught the E-C battery's soft spot: controls ran at LOO's
injection *ratio*, but equal residual-space norm is not equal effective dose
— LOO landed next-token KL ~1.3 where randoms landed ~0.06, leaving "big
perturbations surface era vocabulary" alive as a causal alternative. E-L
bisects every control's ratio until its next-token KL matches that
(word, frame)'s LOO KL within 10% — 128/128 cells matched — and scores
everything in (KL, score) space (regenerate: `el_matched_dose.py`).

A second confound surfaced in smoke and got its own fix: a large
perturbation flattens the readout, mechanically inflating the log-mass of
*any* small token set. The specificity contrast dspec = Δ(target mass) −
Δ(reference mass) cancels the flattening.
""")

py("""\
el = jload(ART / "el_matched_20260713/matched_analysis.json")
rows = [[w, f"{s['spec_wins']}/{s['frames']}",
         f"{s['hit_wins']}/{s['frames']} (+{s['hit_ties']} tie)",
         f"{s['loo_dspec_mean']:+.2f}", f"{s['best_ctrl_dspec_mean']:+.2f}"]
        for w, s in el["summary"].items()]
table(rows, ["word", "dspec wins", "hit wins", "LOO dspec", "best-ctrl dspec"])

pts = el["points"]
ctrl = [p for p in pts if p["kind"] == "control"]
fams = sorted({p["cond"] for p in ctrl})
print("\\ndose economics (ratio needed to reach LOO's KL):")
table([[c, f"{min(p['ratio'] for p in ctrl if p['cond'] == c):.2f}",
        f"{max(p['ratio'] for p in ctrl if p['cond'] == c):.2f}"] for c in fams],
      ["control", "min ratio", "max ratio"])

print("\\ntoken-level fluency at matched KL:")
frows = []
for w in el["summary"]:
    loo = [p for p in pts if p["word"] == w and p["cond"] == "loo@0.15"]
    cc = [p for p in ctrl if p["word"] == w]
    frows.append([w, f"{sum(p['tok_distinct2'] for p in loo)/len(loo):.2f}",
                  f"{sum(p['tok_distinct2'] for p in cc)/len(cc):.2f}",
                  max(p['tok_max_run'] for p in loo)])
table(frows, ["word", "LOO tok-d2", "ctrl tok-d2", "LOO max run"])
""")

md("""\
LOO needs ratio 0.15; sham/raw need 0.12–0.25 and random ⊥-own directions
0.30–0.60 — 2–4× the norm — to cause the same output disturbance. At matched
dose, atomic/gambling/grid keep 8/8 dspec wins; **odds flips negative** (its
residual boosts generic word-space, consistent with its high rotated↔own
cosine) and its LOO generation is the *degenerate* one (max token run 6) —
token-level fluency reversed the word-level story there. Odds' transplant
claim demotes to readout-hit-level only.

## 13. E-M: Is dspec an artifact of the one reference set?

dspec's reference was a single fixed 64-token draw — leading-space lowercase
only (targets include bare/capitalized forms) and not dictionary-filtered.
Since dspec decided grid, E-M re-scores the E-L episodes against **200
matched reference draws** per (word, frame): dictionary pool, form-category
hard match, baseline-log-prob band, BPE-rank window, stem-augmented family
exclusion; sets shared across conditions so each draw yields a *paired*
margin, LOO dspec − best-control dspec (regenerate: `em_ref_robustness.py`;
ratios pinned from E-L, prefill-only, no re-bisection).
""")

py("""\
em = jload(ART / "em_ref_robustness_20260713/ref_robustness_analysis.json")
rows = [[w, f"{r['word_margin']['mean']:+.2f}",
         f"[{r['word_margin']['draw_lo95']:+.2f}, {r['word_margin']['draw_hi95']:+.2f}]",
         f"{r['frac_draws_all_frames_win']:.0%}",
         f"{r['min_frame_wins_over_draws']}/8"]
        for w, r in em["words"].items()]
table(rows, ["word", "margin", "95% draw interval", "all-8 wins", "worst draw"])

fig, ax = plt.subplots(figsize=(6.5, 3.5))
names = list(em["words"])
means = [em["words"][w]["word_margin"]["mean"] for w in names]
los = [means[i] - em["words"][w]["word_margin"]["draw_lo95"] for i, w in enumerate(names)]
his = [em["words"][w]["word_margin"]["draw_hi95"] - means[i] for i, w in enumerate(names)]
ax.errorbar(means, range(len(names)), xerr=[los, his], fmt="o", capsize=4, color="grey")
ax.axvline(0, color="#595959", lw=1, zorder=0)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("LOO − best-control dspec margin")
ax.set_title("E-M: margins across 200 matched reference draws")
plt.tight_layout(); plt.show()

aud = jload(ART / "em_ref_robustness_20260713/match_audit_enriched.json")
worst = []
for w, frames in aud["words"].items():
    a = min((a for fa in frames.values() for a in fa), key=lambda a: a["n_cands"])
    worst.append([w, repr(a["token"]), a["form"], a["n_cands"], a["baseline_logprob"]])
table(worst, ["word", "worst-matched token", "form", "n_cands", "baseline lp"])
""")

md("""\
The margins — not the binary sweeps — are the reference-robust statistic:
atomic +1.70, gambling +1.37, grid +1.20, draw intervals excluding zero;
odds spans zero. Grid's E-L "8/8" was partly a draw artifact (41% of draws
reproduce it) but its *magnitude* survives. These intervals are sensitivity
to reference choice, not sampling CIs. The audit table shows the honest
wart: bare `iron` (grid) carries baseline log-prob −3.0 in-frame, so its
same-form matching pool bottoms out at 2 candidates — residual matching
uncertainty, disclosed rather than hidden, and the direct motivation for
the E-N panel's preregistered matching floor.

## 14. E-N: The preregistered panel — the transplant claim meets its test

The steering pilot focused on four selected words. For the new 18-word
panel, the team froze the [protocol](en_panel_prereg.md) before steering,
with two dated amendments before analysis. The study derived its own
target lists from readouts on six prompts per word. Scoring used eight
different prompts. The [archive](artifacts/en_panel_20260713/) preserves
the validation and the one-time analysis.

- **H1** asks whether high-drift words pass at a higher rate than
  low-drift controls (one-sided Fisher test). A word passes if its 95%
  reference-draw interval lies entirely above zero.
- **H2** asks whether the median high-drift margin is positive (bootstrap
  over words).
- Three or more passes among the six controls trigger the protocol's
  rule to suspend the sense-transfer claim.
""")

py("""\
en = jload(ART / "en_panel_20260713/panel_analysis.json")
rows = [[w, r["arm"], f"{r['margin']['mean']:+.2f}",
         f"[{r['margin']['draw_lo95']:+.2f}, {r['margin']['draw_hi95']:+.2f}]",
         "pass" if r["pass"] else "—"]
        for w, r in en["words"].items()]
table(rows, ["word", "arm", "margin", "95% draw interval", "verdict"])

print(f"\\narm passes: high {en['arms']['passes']['high']}/12, "
      f"low {en['arms']['passes']['low']}/6  (attrition: none)")
print(f"H1 (Fisher one-sided): p = {en['h1']['fisher_p_one_sided']}  ->"
      f" {'PASS' if en['h1']['pass'] else 'FAIL'}")
print(f"H2 (high-arm median): {en['h2']['median_margin']:+.3f} "
      f"bootstrap CI [{en['h2']['boot_lo95']:+.3f}, {en['h2']['boot_hi95']:+.3f}]"
      f" -> {'PASS' if en['h2']['pass'] else 'FAIL'}")
print(f"low-arm tripwire (>=3/6): "
      f"{'FIRED' if en['arms']['passes']['low'] >= 3 else 'not fired'}")
""")

md("""\
**The primary test failed.** Nine of 12 high-drift words passed, as did
three of six low-drift controls (one-sided Fisher p = 0.294). Three passes
in the control group also triggered the preregistered stopping rule for the
interpretation. The positive high-group median (H2) does not establish
specificity to drift. The pilot examples remain exploratory and the
sense-transplant claim is suspended.

## 15. E-O: Where the margin actually lives

The exploratory [follow-up](eo_register_strip.py) kept the same target
IDs and rescored three subsets separately. **Register** covers forms
that appeared in the 1930-specific readouts for at least three of 20
filler words. **Near forms** share at least three initial characters
with the query or have an edit distance of at most two. **Remainder**
(`sense_core`) contains everything else. The labels give no guarantee
that this last group captures a sense.
""")

py("""\
eo = jload(ART / "eo_register_strip_20260713/eo_analysis.json")
CH = ("sense_core", "neighborhood", "register")
rows = []
for w, r in eo["words"].items():
    row = [w, r["arm"], f"{en['words'][w]['margin']['mean']:+.2f}"]
    for c in CH:
        q = r["channels"].get(c)
        row.append(f"{q['mean']:+.2f}{'*' if q['positive'] else ''}" if q else "—")
    rows.append(row)
table(rows, ["word", "arm", "E-N whole", "core", "neighborhood", "register"])
print("\\n(* = lower bound of the 95% reference-draw interval above zero)\\n")
for k, v in eo["arm_channel"].items():
    print(f"{k:22s} mean {v['mean_of_means']:+.2f} "
          f"({v['n_positive_words']}/{v['n_words']} words positive)")

fig, ax = plt.subplots(figsize=(8, 6.5))
names = sorted(eo["words"], key=lambda w: (eo["words"][w]["arm"] != "high",
                                           -en["words"][w]["margin"]["mean"]))
colors = {"sense_core": "#146764", "neighborhood": "#a03d1e", "register": "#6e64a2"}
labels = {"sense_core": "Remainder", "neighborhood": "Near forms", "register": "Register"}
for i, w in enumerate(names):
    ax.plot(en["words"][w]["margin"]["mean"], i, "k|", ms=12,
            label="E-N whole set" if i == 0 else None)
    for j, c in enumerate(CH):
        q = eo["words"][w]["channels"].get(c)
        if q:
            y = i + (j - 1) * 0.22
            ax.errorbar(q["mean"], y,
                        xerr=[[q["mean"] - q["draw_lo95"]],
                              [q["draw_hi95"] - q["mean"]]],
                        fmt=("o", "s", "^")[j], ms=4, capsize=2, color=colors[c],
                        label=labels[c] if w == names[0] else None)
ax.axvline(0, color="red", lw=1)
ax.axhline(11.5, color="grey", lw=0.5, ls="--")
ax.text(15.5, 8, "High drift", ha="right", color="#444444")
ax.text(15.5, 14, "Low drift", ha="right", color="#444444")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("LOO − best-control dspec margin")
ax.set_title("Whole target sets and independently scored subsets")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4, fontsize=9)
plt.tight_layout(); plt.show()
""")

md("""\
The largest whole-set margin belongs to **cheek**. Its near forms are
*check*, *checks*, *checking* and *checked*. Those forms score +15.36,
while the remainder scores −0.23. The scores are separate contrasts and
cannot be added together. For other words such as *reaches*, the remainder
still scores positively despite low drift. None of the 14 words with
shared-register targets has a positive register interval.

A final exploratory pilot considered how well a linear approximation of
the intervention predicts the score on the remaining tokens.
""")

py("""\
pilot = jload(ART / "eo_register_strip_20260713/penumbra_pilot.json")
print(pilot["note"])
for key in ("fo_align", "arm_high"):
    p = pilot["spearman_vs_core_margin"][key]
    print(f"{key}: rank correlation {p['rho']:+.3f}, unadjusted permutation p = {p['perm_p_two_sided']:.3f}")
""")

md("""\
The approximation (`fo_align`) shares reference draws with the outcome.
Several predictors were tried on these same 18 words. Its correlation is a
lead for a new panel, with no change to the preregistered verdict.

## 16. What the evidence supports

The models align closely enough to recover most held-out tokens. Their
high-variance directions agree more closely than their low-variance ones.
Intervening on a word's representation can change the associations we
read out. The experiment leaves open when that change counts as a
transfer of sense.

[Experiment guide](docs/experiments.md) · [Word atlas](docs/words.md) ·
[Detailed results](FINDINGS.md)

| section | script | artifact dir |
|---|---|---|
| E-A | `ea_dictionary_geometry.py` | `ea_20260712/` |
| E-B | `eb_readout_divergence.py` (2×13B loads) | `eb_20260712/` |
| E-D | `ed_valence_drift.py`, `ed2_valence_dynamic.py` | `ed_20260712/` |
| E-C | `ec_transplant.py`, `ec_falsify.py`, `ec_frames.py`, `ec_invert.py` | `ec_*_20260712/` |
| E-E/E-E2 | `ee_register.py`, `ee2_axis_transport.py` | `ee*_20260712/` |
| E-F/E-F2 | `ef_axis_survey.py`, `ef2_fail_axes.py` | `ef*_20260712/` |
| E-G | `eg_decile_sweep.py` | `eg_decile_20260712/` |
| E-H | `eh_coherence.py` | `eh_coherence_20260712/` |
| E-I/E-J | `ei_norm_spectrum.py`, `ej_whitened_rotation.py` | `ei/ej_*_20260712/` |
| E-K | `ek_noise_floor_fit.py` (~6.5 h GPU), `ek_noise_floor_analysis.py` | `ek_noise_floor_20260712/` |
| E-L | `el_matched_dose.py`, `el_invert_controls.py` | `el_matched_20260713/` |
| E-M | `em_ref_robustness.py` | `em_ref_robustness_20260713/` |
| E-N | `en_panel.py` + `en_validate.py`/`en_analysis.py`/`en_merge.py` (prereg: `en_panel_prereg.md`) | `en_panel_20260713/` |
| E-O | `eo_register_strip.py`, `eo_penumbra_pilot.py` | `eo_register_strip_20260713/` |

The table lists the original scripts. Rebuilding the experiments requires
the external stack described in the guide. The shipped notebook uses the
saved results and leaves the frozen E-N analysis untouched.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run the CPU walkthrough")
    args = parser.parse_args()
    for cell in cells:
        cell.id = sha256(cell.source.encode()).hexdigest()[:12]
    nb.cells = cells
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                              "name": "python3"}
    root = Path(__file__).resolve().parent
    if args.execute:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=120, record_timing=False).execute(cwd=str(root))
        # Jupyter may split one print across messages. Preserve figure order.
        for cell in cells:
            outputs = cell.get("outputs", [])
            for i in range(len(outputs) - 1, 0, -1):
                prev, curr = outputs[i - 1], outputs[i]
                if (prev.output_type == curr.output_type == "stream"
                        and prev.name == curr.name):
                    prev.text += curr.text
                    outputs.pop(i)
    nbf.validate(nb)
    out = root / "diachrony_walkthrough.ipynb"
    out.write_text(nbf.writes(nb) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out.name} with {len(cells)} cells")


if __name__ == "__main__":
    main()
