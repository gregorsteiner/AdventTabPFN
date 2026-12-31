"""Generate widescreen figures for the Beamer presentation from results/jellyfish.npz.

Creates:
- slides/fig_baseline.pdf   (Logistic vs original nanoTabPFN)
- slides/fig_finetuned.pdf  (Original nanoTabPFN vs fine-tuned lambda = 0.5, 1)
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jellyfish import COLORS, GRID, INK, LOGISTIC, MODELS, MUTED, ate
from simulation import DESIGNS

plt.rcParams.update({
    "font.size": 9.5,
    "font.family": "sans-serif",
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlecolor": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
})


def line(color, label, **kwargs):
    return Line2D([], [], color=color, label=label, **kwargs)


def make_panel_figure(res, panels, out_path, ylim=None):
    steps = res["steps"]
    sequences = ate(res["sequences"])
    fig, axes = plt.subplots(
        len(panels),
        len(DESIGNS),
        figsize=(7.2, 4.7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    for j, design in enumerate(DESIGNS):
        for i, (title, models) in enumerate(panels.items()):
            ax = axes[i, j]
            ax.axhline(ate(res["truth"][j]), color=MUTED, lw=1.3, ls=":", zorder=1.5)
            for model in models:
                paths = sequences[j, MODELS.index(model)]
                mean_color = INK if len(models) == 1 else COLORS[model]
                ax.plot(steps, paths, color=COLORS[model], lw=0.65, alpha=0.35)
                ax.plot(steps, paths.mean(axis=1), color="white", lw=3.6)
                ax.plot(steps, paths.mean(axis=1), color=mean_color, lw=2.3)
                ax.axhline(paths[0, 0], color=mean_color, lw=1.1, ls="--")
            if len(models) > 1 and j == 0:
                ax.legend(
                    handles=[line(COLORS[m], m, lw=2.3) for m in models],
                    loc="upper right",
                    ncols=2,
                    frameon=False,
                    labelcolor=INK,
                    fontsize=9,
                )
            ax.set_title(f"{design}: {title}")
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.margins(x=0)
            if ylim is not None:
                ax.set_ylim(*ylim)

    fig.legend(
        handles=[
            line(INK, "Mean over sequences", lw=2.3),
            line(INK, "Initial fit", lw=1.1, ls="--"),
            line(MUTED, "True ATE", lw=1.3, ls=":"),
        ],
        loc="outside upper center",
        ncols=3,
        frameon=False,
        labelcolor=INK,
        fontsize=9.5,
    )
    fig.get_layout_engine().set(wspace=0.08, hspace=0.08)
    fig.supxlabel("Imputed observations", color=MUTED, fontsize=9.5)
    fig.supylabel(r"ATE  $\theta(1) - \theta(0)$", color=MUTED, fontsize=9.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    res = np.load(os.path.join(ROOT, "results", "jellyfish.npz"))
    out_dir = os.path.dirname(os.path.abspath(__file__))

    make_panel_figure(
        res,
        {LOGISTIC: [LOGISTIC], "nanoTabPFN": ["nanoTabPFN"]},
        os.path.join(out_dir, "fig_baseline.pdf"),
        ylim=(0.0, 0.65),
    )
    make_panel_figure(
        res,
        {"Original nanoTabPFN": ["nanoTabPFN"], "Fine-tuned nanoTabPFN": ["λ = 0.5", "λ = 1"]},
        os.path.join(out_dir, "fig_finetuned.pdf"),
        ylim=(0.0, 0.43),
    )
    print("Saved slides/fig_baseline.pdf and slides/fig_finetuned.pdf")


if __name__ == "__main__":
    main()
