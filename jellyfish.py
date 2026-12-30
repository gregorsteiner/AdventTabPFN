"""Predictive sequences of the average treatment effect for one simulated dataset per design
("jellyfish" plot), see README.md.

Usage: python jellyfish.py [--n 200] [--T 200] ...
       python jellyfish.py --plot-only    # redraw from the saved sequences
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from causal_mp import mp_logistic, mp_nanotabpfn, resample_rows
from simulation import DESIGNS, generate_data, true_theta
from train import CHECKPOINT, load_model

LOGISTIC = "Logistic"
CHECKPOINTS = {
    "nanoTabPFN": CHECKPOINT,
    "λ = 0.5": "checkpoints/finetuned_lam0.5.pt",
    "λ = 1": "checkpoints/finetuned_lam1.pt",
}
MODELS = [LOGISTIC, *CHECKPOINTS]
PANELS = {LOGISTIC: [LOGISTIC], "nanoTabPFN": ["nanoTabPFN"], "Fine-tuned nanoTabPFN": ["λ = 0.5", "λ = 1"]}
CHUNKS = 12  # the sequences of a model are split into chunks, each with its own random numbers

COLORS = {LOGISTIC: "#f47230", "nanoTabPFN": "#257de0", "λ = 0.5": "#1a9b76", "λ = 1": "#8a4fd0"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlecolor": INK, "axes.titlesize": 10})


def run_chunk(checkpoint, data, rows, seed, every):
    """nanoTabPFN sequences for a subset of the resampled rows."""
    torch.set_num_threads(1)
    return mp_nanotabpfn(load_model(checkpoint), *data, rows, np.random.default_rng(seed), every)


def run(args):
    """Sequences of (theta(0), theta(1)), shape (designs, models, 1 + T // every, B, 2)."""
    # all models and designs share the resampled rows of (x, w)
    rows = resample_rows(args.n, args.B, args.T, np.random.default_rng([args.seed, 1]))
    sequences = []
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = {}
        for design in DESIGNS:
            data = generate_data(args.n, design, args.seed)
            for model, checkpoint in CHECKPOINTS.items():
                jobs[design, model] = [ex.submit(run_chunk, checkpoint, data, r, [args.seed, 2, i], args.every)
                                       for i, r in enumerate(np.array_split(rows, CHUNKS))]
        for design in DESIGNS:
            data = generate_data(args.n, design, args.seed)
            logistic = mp_logistic(*data, rows, np.random.default_rng([args.seed, 2]), args.every)
            sequences.append([logistic] + [np.concatenate([job.result() for job in jobs[design, model]], axis=1)
                                           for model in CHECKPOINTS])
    return dict(steps=np.arange(0, args.T + 1, args.every), sequences=np.array(sequences),
                truth=np.array([true_theta(design) for design in DESIGNS]))


def ate(theta):
    return theta[..., 1] - theta[..., 0]


def line(color, label, **kwargs):
    return Line2D([], [], color=color, label=label, **kwargs)


def plot(res, path):
    steps, sequences = res["steps"], ate(res["sequences"])
    fig, axes = plt.subplots(len(PANELS), len(DESIGNS), figsize=(7.5, 7.4), sharex=True, sharey=True,
                             layout="constrained")
    for j, design in enumerate(DESIGNS):
        for i, (title, models) in enumerate(PANELS.items()):
            ax = axes[i, j]
            ax.axhline(ate(res["truth"][j]), color=MUTED, lw=1.3, ls=":", zorder=1.5)
            for model in models:
                paths = sequences[j, MODELS.index(model)]  # (steps, B)
                mean_color = INK if len(models) == 1 else COLORS[model]
                ax.plot(steps, paths, color=COLORS[model], lw=0.6, alpha=0.35)
                ax.plot(steps, paths.mean(axis=1), color="white", lw=3.6)
                ax.plot(steps, paths.mean(axis=1), color=mean_color, lw=2.2)
                ax.axhline(paths[0, 0], color=mean_color, lw=1, ls="--")
            if len(models) > 1 and j == 0:
                ax.legend(handles=[line(COLORS[m], m, lw=2.2) for m in models], loc="upper right", ncols=2,
                          frameon=False, labelcolor=INK)
            ax.set_title(f"{design}: {title}")
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.margins(x=0)
    fig.legend(handles=[line(INK, "Mean over sequences", lw=2.2), line(INK, "Initial fit", lw=1, ls="--"),
                        line(MUTED, "True value", lw=1.3, ls=":")],
               loc="outside upper center", ncols=3, frameon=False, labelcolor=INK)
    fig.supxlabel("Imputed observations", color=MUTED, fontsize=9)
    fig.supylabel(r"$\theta(1) - \theta(0)$", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=200)


def print_drift(res):
    sequences = ate(res["sequences"])
    for j, design in enumerate(DESIGNS):
        print(f"{design}: true effect {ate(res['truth'][j]):.3f}")
        for model, paths in zip(MODELS, sequences[j]):
            change = paths[-1] - paths[0]
            print(f"  {model.replace('λ', 'lambda'):<13} initial {paths[0, 0]:.3f}  final mean {paths[-1].mean():.3f}  "
                  f"drift {change.mean():6.3f} (SE {change.std(ddof=1) / np.sqrt(len(change)):.4f})  "
                  f"decreasing {(change < 0).sum()}/{len(change)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--B", type=int, default=48, help="predictive sequences")
    parser.add_argument("--T", type=int, default=200, help="imputed observations per sequence")
    parser.add_argument("--every", type=int, default=10, help="evaluate theta after this many draws")
    parser.add_argument("--out", default="results/jellyfish", help="output path without extension")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if not args.plot_only:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        start = time.time()
        np.savez_compressed(f"{args.out}.npz", **run(args))
        print(f"Saved {args.out}.npz ({time.time() - start:.0f}s)")
    res = np.load(f"{args.out}.npz")
    plot(res, f"{args.out}.png")
    print_drift(res)


if __name__ == "__main__":
    main()
