"""
MDS layouts of the facial series in the trained network, from results/eval/null/mds_layouts/
(06_eval_null_model.py).

Output in results/figures/: fig3_mds_trained.pdf/.png

    python scripts/11_make_figures.py [--label_genes]
"""
import argparse
import json
import logging
import math
import string

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)    # "Ignoring fixed x limits ..." notes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull

from gene_graph import config as C
from gene_graph.null_model import align, pca_rotate

BLUE, GREY = "#35519F", "#9A9A9A"
SHORT = {"Cornelia de Lange syndrome": "CdLS", "Kabuki syndrome": "Kabuki", "Noonan syndrome": "Noonan",
         "Coffin-Siris syndrome": "Coffin-Siris", "Waardenburg syndrome": "Waardenburg"}
NETWORKS = [("Trained", "Trained network"), ("CombinedScore", "Combined score"), ("AllEqual", "All weights equal")]


def draw(ax, Y, k, genes=None, lim=None):
    """Background genes in grey, the series in blue with its convex hull."""
    bg, mod = Y[k:], Y[:k]
    ax.scatter(bg[:, 0], bg[:, 1], s=7, c=GREY, alpha=0.55, linewidths=0, zorder=1, rasterized=True)
    if k >= 3:
        hull = ConvexHull(mod)
        ax.fill(mod[hull.vertices, 0], mod[hull.vertices, 1], BLUE, alpha=0.12, zorder=2, linewidth=0)
        for s in hull.simplices:
            ax.plot(mod[s, 0], mod[s, 1], color=BLUE, lw=0.9, alpha=0.6, zorder=2)
    elif k == 2:
        ax.plot(mod[:, 0], mod[:, 1], color=BLUE, lw=0.9, alpha=0.6, zorder=2)
    ax.scatter(mod[:, 0], mod[:, 1], s=34, c=BLUE, edgecolors="black", linewidths=0.5, zorder=3)
    for (x, y), g in zip(mod, genes or []):
        ax.annotate(g, (x, y), xytext=(2.5, 2.5), textcoords="offset points", fontsize=5.5, zorder=4)
    if lim is None:
        lo, hi = Y.min(0), Y.max(0)
        lim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    ax.set_xlim(lim[0][0], lim[1][0])
    ax.set_ylim(lim[0][1], lim[1][1])
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")


def legend_handles():
    return [Line2D([], [], marker="o", ls="", color=GREY, alpha=0.8, markersize=4, label="Other genes"),
            Line2D([], [], marker="o", ls="", markerfacecolor=BLUE, markeredgecolor="black", markersize=6,
                   label="Genes of the series")]


def letter(ax, i):
    ax.text(0.0, 1.0, f"({string.ascii_lowercase[i]})", transform=ax.transAxes, ha="left", va="top",
            fontsize=9, fontweight="bold")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label_genes", action="store_true")
    ap.add_argument("--width", type=float, default=7.1, help="figure width in inches")
    args = ap.parse_args()
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    folder = C.EVAL_DIR / "null" / "mds_layouts"
    items = []
    for sid in C.FACIAL_SERIES:                                    # fixed panel order
        if (folder / f"{sid}.json").exists():
            meta = json.load(open(folder / f"{sid}.json"))
            z = np.load(folder / f"{sid}.npz")
            meta["Y"] = {n: z[f"Y_{n}"] for n, _ in NETWORKS}
            items.append(meta)
    if not items:
        raise SystemExit(f"no layouts in {folder} - run 06_eval_null_model.py first")

    # main figure: one panel per series, legend in the first free cell
    ncols = 3
    nrows = math.ceil((len(items) + 1) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(args.width, args.width / ncols * nrows))
    axes = axes.ravel()
    for i, m in enumerate(items):
        draw(axes[i], pca_rotate(m["Y"]["Trained"], m["k"]), m["k"], m["genes"] if args.label_genes else None)
        axes[i].set_title(SHORT.get(m["name"], m["name"]), fontsize=8, pad=2)
        letter(axes[i], i)
    for ax in axes[len(items):]:
        ax.axis("off")
    axes[len(items)].legend(handles=legend_handles(), loc="center", frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    save(fig, "fig3_mds_trained")
    print(f"written to {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
