# Talkie Diachrony

**How much can you tell about a word's meaning from the company it keeps?**

Take *odds*. In Talkie 1930, *obstacles* and *disadvantage* are among its closest
neighbors. In Talkie Web, *risk* and *prospects* appear instead. Both models put
*chances* near the top. Follow *probability* from twelfth place to second.

[**Browse the word atlas**](docs/words.md) · [Open the rendered notebook](diachrony_walkthrough.ipynb) · [Find an experiment](docs/experiments.md) · [Read the full findings](FINDINGS.md)

[![Ranked neighbors of odds. The models share eight of fifteen forms, including chances, probability, and betting. The remaining seven differ on each side.](docs/odds.png)](docs/words.md#neighbors)

*The first 15 eligible neighbors by cosine similarity at layer 31.
Ranks describe the two models' internal representations. A missing word may
simply fall below the cutoff.* [Data](artifacts/ed_20260712/static_valence.json) · [Method](ed_valence_drift.py)

## From association to sense

This study compares two 13B Talkie language models with the same architecture.
One learned from pre-1931 text, the other from the modern web. Each model
gets a **Jacobian lens**, a local estimate of how a change inside the model
would affect its output scores. We fit both lenses on the same 233 passages
from 1880–1930.

For computational semiotics, the puzzle is how to distinguish a change of
sense from a change in the contexts where a form appears. Think of
*against the odds* and *betting odds*. Both readings can coexist, even if
one becomes more prominent.

The lens gives each token a direction in each model. We call a token
**high drift** when its directions are less similar after aligning the
two models. We then ask what that geometric difference predicts.

| Question | What we observed |
|---|---|
| Can we recognize the same form across models? | After fitting a rotation on 19,877 shared tokens, the nearest match was the corresponding token **94.8–96.4%** of the time among 6,626 held-out alternatives, depending on layer. [E-A](artifacts/ea_20260712/results.json) |
| Which relations persist? | Directions accounting for more variation across tokens agree more closely. At layer 31 the mean correlation of word loadings falls from **0.915** for the first 100 components to **0.078** for the last 3,120. Two separate lens fits on Talkie 1930 give **0.975** in that same tail. [E-I to E-K](docs/experiments.md#geometry) |
| Do the differences show up in prompts? | The two models' readouts overlap less for 20 high-drift words than for 20 controls (mean Jaccard **0.053 vs 0.169**). Tokenization can make the lists very different sizes. [See all 40 words](docs/words.md#prompted-readouts) |
| Can we transfer a changed sense? | **The preregistered test failed.** Nine of 12 high-drift words passed, as did three of six low-drift controls (one-sided Fisher p = 0.294). The control count also triggered the rule suspending the sense-transfer claim. [Protocol](en_panel_prereg.md) · [Results](docs/words.md#steering) |

**Why the last result matters.** The strongest apparent success was *cheek*.
In an exploratory follow-up, the target group containing *check*, *checks*, *checking*
and *checked* scored +15.36 over the best matched control. The remaining
forms after removing those and shared register vocabulary scored −0.23. A strong response to a written form
can look like evidence about its sense. [Inspect the target lists](artifacts/eo_register_strip_20260713/partition.json)

Dating a change in English usage would require independent evidence from
texts. The training collections also differ in source and genre, and the
full training conditions have not been independently verified.
An earlier estimate of the fraction of drift energy in the tail needs
[recomputation in a common coordinate system](docs/experiments.md#residual-energy).

## Explore locally

The [atlas](docs/words.md) and [executed notebook](diachrony_walkthrough.ipynb)
open directly on GitHub. To check the atlas and recompute the 40 overlap
scores from the saved token lists, use Python 3.10+ with no extra packages.
From a branch page, **Code → Download ZIP** gives you that exact version.
Alternatively, clone the reader branch and run the check from its root.

```sh
git clone --branch codex/reader-guide https://github.com/osoleve/talkie-diachrony.git
cd talkie-diachrony
python tools/word_atlas.py --check
```

To run the notebook, install its dependencies in a virtual environment and
select that environment in your notebook editor. Or regenerate the rendered
copy in place with the second command below. The default path uses the
checked-in results and needs no GPU, model downloads or API keys.

```sh
python -m pip install -r requirements-notebook.txt
python make_walkthrough.py --execute
```

For original GPU runs, further controls on a separate branch, provenance and
known gaps, see the [experiment guide](docs/experiments.md).
