"""Figures for the simulation study. Usage: python plot_results.py [results directory]"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_simulation import ESTIMANDS, METHODS, SETTINGS, add_ate

COLORS = dict(zip(METHODS, ("#257de0", "#f47230")))
LABELS = dict(zip(ESTIMANDS, (r"$\theta(0)$", r"$\theta(1)$", r"$\theta(1) - \theta(0)$")))
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlecolor": INK, "axes.titlesize": 10})


def plot_estimates(res, path):
    """Posterior mean and 95% credible interval for every dataset."""
    fig, axes = plt.subplots(len(SETTINGS), 3, figsize=(9, 8), sharey="col", layout="constrained")
    for i, (design, beta) in enumerate(SETTINGS):
        truth = res[f"{design}|{beta}|truth"]
        for j, e in enumerate(ESTIMANDS):
            ax = axes[i, j]
            ax.axhline(truth[j], color=INK, lw=1, ls="--", label="Truth")
            for k, m in enumerate(METHODS):
                d = add_ate(res[f"{design}|{beta}|{m}"][:, -1])[..., j]  # (datasets, B)
                low, high = np.quantile(d, [0.025, 0.975], axis=1)
                pos = np.arange(1, len(d) + 1) + (k - 0.5) * 0.35
                ax.vlines(pos, low, high, color=COLORS[m], lw=1.5)
                ax.scatter(pos, d.mean(axis=1), s=16, color=COLORS[m], zorder=3, label=m)
            ax.set_title(rf"{design}, $\beta = {beta}$: {LABELS[e]}")
            ax.set_xticks([])
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, labelcolor=INK)
    fig.supxlabel("Simulated datasets (posterior mean and 95% credible interval)", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=200)


def plot_convergence(res, path):
    """Distance to the initial fit, and its drift, along the predictive sequences."""
    steps = res["steps"]
    fig, axes = plt.subplots(2, len(SETTINGS), figsize=(10, 4.8), sharex=True, sharey="row",
                             layout="constrained")
    for i, (design, beta) in enumerate(SETTINGS):
        for m in METHODS:
            ate = add_ate(res[f"{design}|{beta}|{m}"])[..., 2]  # (datasets, steps, B)
            # change due to the predictive sequences, relative to the initial fit
            diff = ate - ate[:, :1]
            axes[0, i].plot(steps, np.abs(diff).mean(axis=(0, 2)), color=COLORS[m], lw=2,
                            marker="o", ms=4, label=m)
            drift = diff.mean(axis=2)
            axes[1, i].plot(steps, drift.mean(axis=0), color=COLORS[m], lw=2, marker="o", ms=4)
            if len(drift) > 1:
                se = drift.std(axis=0, ddof=1) / np.sqrt(len(drift))
                axes[1, i].fill_between(steps, drift.mean(axis=0) - 2 * se, drift.mean(axis=0) + 2 * se,
                                        color=COLORS[m], alpha=0.15, lw=0)
        axes[1, i].axhline(0, color=INK, lw=1, ls="--")
        axes[0, i].set_title(rf"{design}, $\beta = {beta}$")
        for ax in axes[:, i]:
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Mean absolute change\nin ATE from the initial fit")
    axes[1, 0].set_ylabel("Mean change in ATE\n(drift, with 2 SE band)")
    axes[0, 0].legend(frameon=False, labelcolor=INK)
    fig.supxlabel("Imputed observations", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results"
    res = np.load(f"{out}/draws.npz")
    plot_estimates(res, f"{out}/estimates.png")
    plot_convergence(res, f"{out}/convergence.png")
