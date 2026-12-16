"""Draw the two archived E-D lists for a word, preserving their original order."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Curve

ROOT = Path(__file__).resolve().parents[1]


def plot_neighbors(neighbors, word="odds"):
    left, right = (neighbors[key][word] for key in ("vintage", "web"))
    ink, shared, accent, paper = "#202f39", "#146764", "#a03d1e", "#fbf9f4"
    fig = plt.figure(figsize=(8, 5.8), facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(16, -3.7))
    ax.axis("off")

    def label(x, y, text, size, color=ink, ha="center", **kw):
        ax.text(x, y, text, fontsize=size, color=color, ha=ha, va="center", **kw)

    label(.5, -2.61, f'Neighbors of “{word}”', 19, family="serif", weight="bold")
    label(.5, -1.37, "Lines connect identical forms. Bold words appear in one list only.", 10.5)
    for x, title in ((.22, "TALKIE 1930"), (.78, "TALKIE WEB")):
        label(x, -.06, title, 10, weight="bold")
    for rank, w in enumerate(left, 1):
        if w in right:
            dest = right.index(w) + 1
            path = Curve([(.343, rank), (.48, rank), (.52, dest), (.657, dest)],
                         [Curve.MOVETO] + [Curve.CURVE4] * 3)
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=shared,
                                   lw=1.55, alpha=.58))
            ax.scatter([.343, .657], [rank, dest], s=15, color=shared, zorder=3)
    for group, other, x, ha, num_x in ((left, right, .324, "right", .069),
                                       (right, left, .676, "left", .931)):
        for rank, w in enumerate(group, 1):
            label(num_x, rank, f"{rank:02d}", 9, "#64717b", family="monospace")
            label(x, rank, w, 12, shared if w in other else accent, ha,
                  weight="normal" if w in other else "bold")
    return fig


if __name__ == "__main__":
    data = json.loads((ROOT / "artifacts/ed_20260712/static_valence.json").read_bytes())
    plot_neighbors(data["neighbors"]).savefig(ROOT / "docs/odds.png", dpi=192)
