"""Generate diachrony_walkthrough.ipynb — a follow-along notebook for the
E-A → E-O diachronic J-space program. Cells load saved artifacts (fast) and
re-run the core geometry live (one layer) so the reader sees the actual math
execute. Regenerate with:  python make_walkthrough.py
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
py = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""\
# A Century in the Tail: Diachronic Structure of J-Space

**Two 13B language models, identical architecture, one trained on pre-1931 text
(`talkie-1930-13b-base`), one on the modern web (`talkie-web-13b-base`). Paired
Jacobian lenses fit on the same 233-passage 1880–1930 bridge corpus. Corpus era
is the only intervention.**

This notebook walks the full experimental arc:

1. **E-A** — the two models' J-space steering dictionaries are congruent up to a
   single rotation (95–96% held-out retrieval across a century).
2. **E-B** — static dictionary drift predicts live workspace content divergence.
3. **E-D** — the probability/odds cluster de-moralized and de-criminalized;
   axes reveal it.
4. **E-C** — 1930 word senses transplant *causally* into the web model through
   the rotation (and survive a falsification battery, frame diversity, and
   inversion into the 1930 model).
5. **E-E/E-E2** — registers transplant as anchor-defined axes, not as residual
   averages.
6. **E-F/E-F2** — axis stability is general, and the method detects
   deliberately broken axes.
7. **E-G/E-H** — a calibrated, label-free drift detector; the coherence bonus
   and its mechanism (signal averaging).
8. **E-I/E-J/E-K** — the unifying spectral claim with both controls closed:
   *conservation of dictionary structure is monotone in component variance;
   61% of a century's drift energy lives in components carrying 5.9% of the
   variance — and that tail is signal, not estimation noise.*
9. **E-L/E-M** — the transplant result stress-tested: every control re-dosed
   to *equal output perturbation* (E-L), then the decisive specificity metric
   re-scored against 200 matched reference draws (E-M). Atomic, gambling, and
   grid survive; odds demotes to the weakest evidence tier.
10. **E-N/E-O** — the preregistered 18-word held-out panel **fails the
    drift-specificity hypothesis** (low-drift controls transplant as readily
    as high-drift words; tripwire fired), and the exploratory channel
    decomposition explains why: the injectable quantity is word-associated
    era vocabulary — string neighborhood plus an arm-nonspecific topical
    penumbra — not drifted senses, and not shared register. The sense-
    transplant claim is suspended; the spectral claim (8) is untouched.

**Prerequisites.** Run from `~/mechinterp-play/diachrony/` with the interpreter
at `~/gpu-art/triangle-lab/.venv/bin/python` (has torch + tiktoken + the
vendored `talkie`/`jlens` packages on path via `mechinterp-play`). Sections
marked **[live]** recompute geometry on GPU (~1–2 min total) and need the two
Talkie checkpoints in the HF cache plus the paired lenses in
`~/mechinterp-play/artifacts/talkie_jlens_pre1931_bridge_20260709/`. Everything
else renders from saved artifacts under `diachrony/artifacts/`. The behavioral
experiments (model forwards) are **not** re-run here — each section names the
script that regenerates its artifact.
""")

py("""\
import json, sys
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

NB_DIR = Path.home() / "mechinterp-play/diachrony"
ART = NB_DIR / "artifacts"
LENSES = Path.home() / "mechinterp-play/artifacts/talkie_jlens_pre1931_bridge_20260709"
sys.path.insert(0, str(NB_DIR))

DEV = "cuda" if torch.cuda.is_available() else "cpu"

def jload(p):
    return json.loads(Path(p).read_text())

def table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(str(c).rjust(w) for c, w in zip(r, widths))
    print(line(headers)); print(line(["-" * w for w in widths]))
    for r in rows: print(line(r))

print(f"device: {DEV}")
""")

md("""\
## 1. The instruments

Both lenses were fit with identical config on the **same** pre-1931 bridge
corpus (Gutenberg, HathiTrust, LoC, American Stories newspapers, USPTO
patents, case law), so dictionary differences reflect the models, not the
corpus-of-fit. The lens for layer $\\ell$ stores $J_\\ell = \\mathbb{E}\\,
[\\partial h_{\\text{final}} / \\partial h_\\ell]$, the corpus-average Jacobian
transporting a residual into the final-layer basis before the model's own
unembedding.
""")

py("""\
for name in ("talkie-1930-13b-base", "talkie-web-13b-base"):
    m = jload(LENSES / name / "metadata.json")
    print(f"{name}: layers {m['source_layers'][0]}-{m['source_layers'][-1]} -> "
          f"L{m['target_layer']}, d={5120}, prompts={m['n_prompts']}, "
          f"fit {m['elapsed_seconds']/60:.0f} min on {m['gpu']}")
""")

md("""\
## 2. Steering dictionaries **[live]**

The per-layer *steering dictionary* assigns each vocabulary token $t$ the
direction $v_{t,\\ell} = J_\\ell^\\top u_t$ — the layer-$\\ell$ input direction
that most increases $t$'s future logit (to first order). In matrix form
$V_\\ell = U\\,J_\\ell$ over the token rows $U$ of the unembedding.

The two models have independently trained BPE vocabularies, so we work over
their intersection. Two gotchas learned the hard way:

- `vocab.txt` holds >65k merges but the models use ranks < 65535 only;
- BPE *prefix fragments* (`belie`, `condu`) encode tokenizer machinery, not
  semantics — all headline analyses filter to clean standalone words.
""")

py("""\
from ea_dictionary_geometry import (VINTAGE_SNAP, WEB_SNAP, clean_word_tokens,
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
## 3. E-A: Congruence across a century **[live]**

**The transplant test.** Fit one orthogonal rotation $R$ (Procrustes) on 75% of
shared tokens; ask whether held-out vintage entries land nearest their own web
counterparts. Identity (no rotation) is the "coordinate systems are unrelated"
baseline; shuffled-correspondence CKA is the relational-geometry noise floor.
""")

py("""\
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
ea = jload(ART / "ea_20260712/results.json")
rows = [[l, r_["retrieval_at_1"], round(r_["cka"], 3), round(r_["cka_shuffled"], 3),
         round(r_["pr_vintage"]), round(r_["pr_web"])]
        for l, r_ in sorted(ea["layers"].items(), key=lambda kv: int(kv[0]))]
table(rows, ["layer", "retrieval@1", "CKA", "CKA shuf", "PR 1930", "PR web"])
print(f"\\nwithin-model cross-layer CKA ceiling: "
      f"{ea['cka_within_vintage_L27_L34']:.3f}")
""")

md("""\
Retrieval@1 of ~96% across a century with a single rigid rotation: corpus era
does not break workspace congruence — it relocates a minority of tokens. Note
also the **participation ratio**: the web model's dictionary is uniformly
~15–35% larger *on the same fitting corpus* — dictionary size is a model
property it carries to any text.

**Per-token drift.** The post-rotation cosine of each token is its drift score.
It must be (a) dictionary-word filtered (fragments) and (b) residualized
against BPE merge rank (drift correlates −0.47 with rarity). What survives is a
catalog of 20th-century sense birth.
""")

py("""\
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
`dial, plastic, neon, media, grid, script, network, menu, host, profile,
spectrum, atomic, silicon…` — technology sense birth, plus a register cluster
(what 1930 print wouldn't say). Least drifted: gerunds, comparatives, numerals
— compositional morphology held still.

## 4. E-B: Does static drift predict live workspace content?

20 high-drift nouns and 20 controls in neutral frames; top-k J-lens readouts at
band layers, both models (regenerate: `eb_readout_divergence.py`, needs one
13B load per model).
""")

py("""\
eb = jload(ART / "eb_20260712/analysis.json")
print(f"mean Jaccard, high-drift words : {eb['mean_jaccard_high_drift']:.3f}")
print(f"mean Jaccard, control words    : {eb['mean_jaccard_low_drift']:.3f}")
print(f"Spearman(static drift, overlap): {eb['spearman_jaccard_vs_static_cos']:.2f}\\n")
for w in ("atomic", "grid", "media", "chat"):
    r = next(r for r in eb["rows"] if r["word"] == w)
    print(f"== {w} (J={r['jaccard']:.3f}) ==")
    print("  1930:", ", ".join(r["vintage_only"][:10]))
    print("  web :", ", ".join(r["web_only"][:10]))
""")

md("""\
1930's workspace for **atomic** is *weight* (a chemistry column header); the
web's is *bomb, blast, annihilation*. **grid** is gridiron vs power/data array.
**media** is the middle of *mediæval*. Static geometry predicts live content
(ρ = 0.58). Caveat: vintage readouts carry more BPE fragments, which the word
filter drops — absolute Jaccard understates similarity; the contrast is valid.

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
print("\\n1930 neighbors of 'gambling':", ", ".join(ed["neighbors"]["vintage"]["gambling"][:12]))
print("web  neighbors of 'gambling':", ", ".join(ed["neighbors"]["web"]["gambling"][:12]))

crime = jload(ART / "ed_20260712/crime_axis.json")
print(f"\\ncrime axis: cluster mean Δ = {crime['cluster_mean_delta']:+.3f} "
      f"(t = -8.1; every cluster word decriminalized)")
top = sorted(crime["rows"], key=lambda r: r[1], reverse=True)[:6]
table([[w, round(a, 2), round(b, 2)] for w, a, b, *_ in top],
      ["word", "crime z 1930", "crime z web"])
""")

md("""\
The valence rise is carried by the **vice register** (note `immoral` in 1930's
gambling neighbors — dropped by the web), the epistemic core is flat, and
`hazard` moves the other way (venture/daring → threat/menace). The crime axis
shows the same event from the other side: in 1930, gambling *was* crime
(z = +2.7) — even `probability` itself loaded +1.28. De-moralization and
de-criminalization are one historical process on two axes.

*(Lesson recorded in the artifacts: the first dynamic run put adjectives in
nominal frames — "the probably" — and measured ungrammaticality. Match frame
syntax to target POS; the noun-only analysis replicates the vice-register
shift at ~4 SEM.)*

## 6. E-C: The concept transplant

The causal move: rotate a vintage dictionary vector into web steering space
and **inject it during generation** (added at band layers, final position,
scaled to the residual norm). The load-bearing condition is the **residual**
— the component orthogonal to the web model's own vector for the same token,
i.e. the part of 1930's concept the modern model does not have.

Dose matters: ratio 0.5 compounds across 8 layers into token loops; the
usable band is 0.08–0.15 (KL 0.2–4 nats). Regenerate:
`ec_transplant.py prep && ec_transplant.py run`.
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
Unsteered, the web model's *atomic* is the Manhattan Project. The residual —
which **never contains the token "atomic"** and is orthogonal to the web's own
vector by construction — makes it discuss molecular weights. `own` amplifies
the token (loops); `rotated`/`residual` move the *sense*.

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
Sham and raw do nothing; 32/32 random draws produce zero hits; the sense
follows the donor vector across prompts (grid's residual drags the *atomic*
prompt to the football game). Across 32 word×frame cells: 27 wins, 5 ties,
0 losses vs the best control.

**Inversion** (`ec_invert.py`): the rotation is orthogonal, so web→1930 is
$R^\\top$. Handing a pre-Hiroshima model the 2026 atomic prior:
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
*"…a bomb that would be used in the future."* The receiver reconstructs the
injected prior from its own materials — WWI bombs, radium — and the only shape
available is premonition. (And the unsteered 1930 continuation for gambling is
a police raid: the E-D crime register confirmed behaviorally, no steering.)
The inversion is systematically weaker than the forward direction: the web
corpus contains 1930; 1930 contains no future, and has a smaller dictionary PR
to compose with.

## 7. E-E / E-E2: What is a register, geometrically?

Two attempts to transplant the 1930 crime *register* (rather than a word):

- **E-E (negative)**: averaging the vice cluster's rotated residuals cancels
  the register — the mean keeps the shared *topic* (gaming, sporting), crime
  hits ≈ 0, indistinguishable from a generic-1930 direction built identically
  from neutral nouns. Registers live in word-specific binding, not as
  cluster-mean components.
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

py("""\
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

ef = jload(ART / "ef_axes_20260712/axis_survey_analysis.json")
table([[a, v["cos_mid"], round(sum(v["transported"]) / len(v["transported"]), 2),
        round(sum(v["webnative"]) / len(v["webnative"]), 2), v["fidelity"]]
       for a, v in ef.items()],
      ["axis", "cos@mid", "transported hits", "native hits", "fidelity"])
""")

md("""\
Every stable axis transports at behavioral parity (fidelity 0.85–1.50, sham 0
in all cells); d1_tech's *best* layer (0.576) sits below every stable axis's
*worst* (0.672) — total separation, and the two controls pin the cause to
anchor drift, not incoherence or domain. The method detects moved axes.

## 9. E-G: The calibrated drift detector

200 random 8-anchor axes across ten drift deciles of a frequency-controlled
pool, one LOO rotation. Rank confound handled by partial correlation:
partial(cos, drift | log-rank) = **0.73** vs partial(cos, log-rank | drift) =
−0.24 — the detector detects drift, not rarity.
""")

py("""\
eg = jload(ART / "eg_decile_20260712/decile_sweep.json")
xs = [r["mean_anchor_drift"] for r in eg["rows"]]
ys = [r["cos_mid_mean"] for r in eg["rows"]]
es = [r["cos_mid_sd"] for r in eg["rows"]]
plt.figure(figsize=(7, 4))
plt.errorbar(xs, ys, yerr=es, fmt="o-", capsize=3, label="random 8-anchor sets (20/decile)")
a, b = eg["linfit"]
for name, v in eg["ef_validation"].items():
    plt.scatter([v["anchor_drift"]], [v["observed_refit"]],
                marker="x" if name == "d1_tech" else "^",
                color="red" if name == "d1_tech" else "green", zorder=5)
    plt.annotate(name, (v["anchor_drift"], v["observed_refit"]), fontsize=7,
                 xytext=(4, 4), textcoords="offset points")
plt.xlabel("anchor-set mean drift (E-A cosine)"); plt.ylabel("axis cos@mid")
plt.title(f"Band-departure calibration (per-set Pearson {eg['pearson_mid']:.2f})")
plt.legend(); plt.tight_layout(); plt.show()
print("coherent-domain axes sit +0.06–0.10 ABOVE the random-set curve -> §10")
""")

md("""\
## 10. E-H: The coherence bonus and its mechanism

k-swap dose-response: coherent NN-cluster axes vs variants with k members
replaced by drift-matched random words — drift and rank held *exactly* fixed,
only coherence varies.
""")

py("""\
eh = jload(ART / "eh_coherence_20260712/coherence.json")
dr = eh["dose_response"]
fig, ax1 = plt.subplots(figsize=(6.5, 4))
ax1.plot([r["k"] for r in dr], [r["cos"] for r in dr], "o-", color="tab:blue")
ax1.set_xlabel("k anchors swapped for drift-matched random words")
ax1.set_ylabel("axis cos", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot([r["k"] for r in dr], [r["coherence_v"] for r in dr], "s--", color="tab:orange")
ax2.set_ylabel("anchor coherence", color="tab:orange")
plt.title("Coherence dose-response (drift & rank held fixed)")
plt.tight_layout(); plt.show()
p = eh["partials"]
print(f"partial(cos, coherence | drift, rank) = {p['coherence']:+.3f}")
print(f"partial(cos, drift | coherence, rank) = {p['drift']:+.3f}")
print(f"partial(cos, coherence | ..., NORM)   = {p['coherence_given_norm']:+.3f}  "
      f"<- norm mediates: corr(coherence, axis norm) = 0.97")
""")

md("""\
The bonus is real (Δcos = +0.060, matching the E-F offset) and fully mediated
by the pre-normalization norm of the averaged direction: coherent anchors
share a large common component that survives averaging; random means are
noise-dominated residuals. **The rotation conserves high-norm shared
components** — which is the E-I claim in miniature.

## 11. E-I / E-J / E-K: The spectrum, with both controls closed

Eigendecompose the vintage dictionary over the pool; per component, measure
whether the transported direction reproduces the component's word-loading
pattern on the web side (regularization-free; the naive lstsq-direction cosine
is tail-amplified garbage — a recorded lesson).

Two confounds, two controls:

- **E-J (estimator)**: Procrustes spends capacity ∝ variance, so a
  head-favoring curve could be estimator bias. Refit on **whitened** vectors
  (variance-equalized influence, condition-capped): 98% of the gradient
  survives.
- **E-K (noise floor)**: the tail could be estimation noise. Two *independent*
  lens fits of the same model on disjoint halves of the bridge prompts
  (~3.2 h each on a GB10), identical measurement between them. Pre-registered
  rule: floor tail ≈ 0.9 → the tail claim ships; ≈ 0.1 → it deflates.
""")

py("""\
ei = jload(ART / "ei_spectrum_20260712/spectrum.json")
ej = jload(ART / "ej_whitened_20260712/whitened_control.json")
ek = jload(ART / "ek_noise_floor_20260712/noise_floor_analysis.json")

mids = [(lo + hi) / 2 for lo, hi in (r["bin"] for r in ei["pattern_r_bins"])]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.semilogx(mids, [r["pattern_r"] for r in ei["pattern_r_bins"]], "o-", label="cross-century (raw fit)")
ax1.semilogx(mids, [r["whitened"] for r in ej["bins"]], "s--", label="cross-century (whitened fit, E-J)")
ax1.semilogx(mids, [r["floor_r"] for r in ek["bins"]], "^-", color="green",
             label="same-model noise floor (E-K)")
ax1.set_xlabel("eigencomponent rank (bin midpoint)"); ax1.set_ylabel("conservation (pattern r)")
ax1.set_title("Conservation spectrum + controls"); ax1.legend(fontsize=8)

ax2.loglog(mids, [r["cross_rs"] for r in ek["bins"]], "o-", label="cross-century resid/signal")
ax2.loglog(mids, [max(r["floor_rs"], 1e-4) for r in ek["bins"]], "^-", color="green",
           label="same-model floor")
ax2.set_xlabel("eigencomponent rank"); ax2.set_ylabel("residual / signal energy")
ax2.set_title("Where drift energy lives"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()

v = ek["verdict"]
print(f"floor tail r = {v['floor_tail_r']}   cross tail r = {v['cross_tail_r']}")
print(f"total floor residual energy = {v['floor_total_resid_over_cross']}x the cross residual")
print(f"corr(log eigenvalue, pattern r): raw {ei['corr_logvar_pattern_r']}, "
      f"whitened {ej['corr_logvar']['whitened_fit']}")
""")

md("""\
**Verdict (against the pre-registered rule): floor tail r = 0.975 vs
cross-century 0.078; total same-model residual = 0.001× the cross-century
residual — and the floor is deliberately ~2× conservative (116-prompt halves
defending 233-prompt fits).** The tail is drift, not noise.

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
ax.axvline(0, color="red", lw=1)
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

Everything through E-M was built on four pilot words chosen *because* they
showed the effect. E-N is the confirmatory step: an 18-word panel derived
**mechanically and outcome-blind** from the E-A drift ranking (dictionary,
rank, family, and BPE-fragment filters — no judgment calls), split 12
high-drift / 6 low-drift *before* any model scoring, protocol frozen at
commit `b43a3ca` with two dated pre-analysis amendments, run dual-node, and
analyzed exactly once behind an outcome-blind structural validator
(regenerate: `en_panel.py`, `en_validate.py`, `en_analysis.py`; protocol:
`en_panel_prereg.md`).

Preregistered hypotheses: **H1** — high-drift words pass (positive
LOO−best-control margin) at a higher rate than low-drift controls (one-sided
Fisher); **H2** — high-arm margins are positive overall (bootstrap CI on the
median). Plus a tripwire: ≥3/6 low-arm passes means the contrast is not
measuring drift, whatever H1 says.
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
**H1 FAIL (p = 0.294), H2 PASS (+1.39 [+0.48, +4.43]), tripwire FIRED at
exactly 3/6.** The injections do something real and positive (H2), but
low-drift words' residuals deliver target-specific content just as readily
— so whatever the specificity contrast measures, it is not word-sense
drift. Per the frozen interpretation commitments: E-C/E-L/E-M demote to
exploratory case studies and the sense-transplant claim is suspended. Note
the two largest margins sit on `cheek` (+12.3) and `fart` (+7.2), the
panel's most string-neighborhood-suspect derivations — which motivates the
diagnosis.

## 15. E-O: Where the margin actually lives

Exploratory channel decomposition (`eo_register_strip.py`): each E-N word's
**frozen** target set is relabeled — never altered — into three channels,
and the E-N endpoint is re-scored per channel with pinned ratios and fresh
matched draws. **register** = appears in the vintage-specific vocabulary of
≥3 of 20 generic era-stable filler words (269-token pool: telegrams,
despatches, hitherto, …); **neighborhood** = string neighbor of the panel
word (prefix ≥3 or Levenshtein ≤2); **sense_core** = the rest, i.e. the
putative drifted-sense content. Fixed predictions: a register story puts
both arms' margins in the register channel; a sense story puts them in
high-arm core.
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
print("\\n(* = 95% reference-draw sensitivity interval excludes 0)\\n")
for k, v in eo["arm_channel"].items():
    print(f"{k:22s} mean {v['mean_of_means']:+.2f} "
          f"({v['n_positive_words']}/{v['n_words']} words positive)")

fig, ax = plt.subplots(figsize=(7, 5.5))
names = sorted(eo["words"], key=lambda w: (eo["words"][w]["arm"] != "high",
                                           -en["words"][w]["margin"]["mean"]))
colors = {"sense_core": "tab:blue", "neighborhood": "tab:orange",
          "register": "tab:green"}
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
                        fmt="o", ms=4, capsize=2, color=colors[c],
                        label=c if w == names[0] else None)
ax.axvline(0, color="red", lw=1)
ax.axhline(11.5, color="grey", lw=0.5, ls="--")
ax.text(14.5, 5.5, "high arm", rotation=90, va="center", color="grey")
ax.text(14.5, 14.7, "low arm", rotation=90, va="center", color="grey")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("LOO − best-control dspec margin")
ax.set_title("E-O: the E-N margin, decomposed by channel")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""\
Both pre-stated stories lose. **Register is uniformly non-positive (0/14
words, both arms)** — the residual does not carry shared era register.
**Neighborhood dominates wherever present (6/6 positive)**: cheek's entire
+12.3 is the check/checks family (its core is −0.2), and corporate's +9.4
neighborhood is the single token `incorporate`, a morphological relative the
family-exclusion stemmer missed but Levenshtein ≤2 caught. And for every
uncontaminated word, **core reproduces the E-N margin almost exactly —
in both arms** (high +1.46 mean, low +0.92). Working diagnosis: what
transplants is the word's *vintage topical penumbra* plus its string
neighborhood — word-associated era vocabulary that exists for drifted and
undrifted words alike. A confirmatory version needs its own prereg.

## 16. The claim, and how to reproduce everything

> Two language models trained on corpora a century apart learn the same
> high-variance structure of English concept space, up to a rotation.
> Conservation of dictionary structure is monotone in component variance
> (estimator-independent, E-J); 61% of a century's semantic-drift energy lives
> in components carrying 5.9% of the variance, above a measured same-model
> noise floor of 0.1% (E-K); and the drift axes are conserved while word
> positions move within them (E-F, E-G). Rotation-mediated injection moves
> real, dose-matched, reference-robust era content (E-C, E-L, E-M, E-N H2) —
> but the preregistered panel (E-N) showed the effect is **not specific to
> drifted senses**: what injects is word-associated era vocabulary (topical
> penumbra + string neighborhood, E-O). The sense-transplant claim is
> suspended pending a confirmatory diagnosis experiment.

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
| E-O | `eo_register_strip.py` | `eo_register_strip_20260713/` |

**Standing caveats.** Behavioral experiments use one to eight carrier frames
and small readout counts (the falsification battery, frame sweep, and
matched-dose/matched-reference controls are the defense); odds' transplant
claim is readout-hit-level only after E-L/E-M; a few bare/capitalized target
forms match loosely against any reference pool (E-M audit) — the E-N panel's
preregistered floor addresses this; E-D's adjective/adverb dynamic
measurements need POS-matched frames
(bug documented, noun analyses unaffected); the E-K floor is bf16-on-GB10
while the production lenses were fit elsewhere (conservative direction);
vintage/web sense-target reachability differs by tokenizer (checked and
reported wherever it matters); `talkie-1930`'s corpus is not perfectly virgin
of, e.g., Wells' 1914 "atomic bombs" — baselines quantify the prior's
weakness. Full details: `FINDINGS.md` beside this notebook.
""")

nb.cells = cells
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                          "name": "python3"}
out = "diachrony_walkthrough.ipynb"
nbf.write(nb, out)
print(f"wrote {out} with {len(cells)} cells")
