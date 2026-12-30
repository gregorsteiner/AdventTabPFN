"""Predictive sequences of theta(x) for a single simulated dataset ("jellyfish" plot), see README.md.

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

from causal_mp import mp_logistic, mp_nanotabpfn, resample_rows
from simulation import generate_data, true_theta
from train import CHECKPOINT, load_model

COLORS = {"nanoTabPFN": "#257de0", "Logistic": "#f47230"}
ESTIMANDS = {"theta(0)": r"$\theta(0)$", "theta(1)": r"$\theta(1)$", "ATE": r"$\theta(1) - \theta(0)$"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlecolor": INK, "axes.titlesize": 10})


def run_chunk(data, rows, seed, args):
    """nanoTabPFN sequences for a subset of the resampled rows."""
    torch.set_num_threads(args.threads)
    return mp_nanotabpfn(load_model(args.checkpoint), *data, rows, np.random.default_rng(seed), args.every)


def run(args):
    data = generate_data(args.n, args.seed)
    # both methods share the resampled rows of (x, w)
    rows = resample_rows(args.n, args.B, args.T, np.random.default_rng([args.seed, 1]))
    logistic = mp_logistic(*data, rows, np.random.default_rng([args.seed, 2]), args.every)
    chunks = np.array_split(rows, args.workers)
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = [ex.submit(run_chunk, data, r, [args.seed, 2, i], args) for i, r in enumerate(chunks)]
        nano = np.concatenate([job.result() for job in jobs], axis=1)
    return dict(steps=np.arange(0, args.T + 1, args.every), truth=true_theta(),
                nanoTabPFN=nano, Logistic=logistic)


def add_ate(p):
    """(..., 2) -> (..., 3) with columns theta(0), theta(1) and their difference."""
    return np.concatenate((p, p[..., 1:] - p[..., :1]), axis=-1)


def mean_and_se(paths):
    """Average over sequences and its Monte Carlo standard error, for paths of shape (steps, B)."""
    return paths.mean(axis=1), paths.std(axis=1, ddof=1) / np.sqrt(paths.shape[1])


def plot(res, path):
    steps = res["steps"]
    fig, axes = plt.subplots(len(COLORS), 3, figsize=(9, 5.2), sharex=True, sharey="col",
                             layout="constrained")
    for i, (m, color) in enumerate(COLORS.items()):
        draws = add_ate(res[m])  # (steps, B, 3)
        for j, label in enumerate(ESTIMANDS.values()):
            ax = axes[i, j]
            mean, se = mean_and_se(draws[..., j])
            ax.plot(steps, draws[..., j], color=color, lw=0.6, alpha=0.35)
            ax.fill_between(steps, mean - 2 * se, mean + 2 * se, color=INK, alpha=0.2, lw=0)
            ax.plot(steps, mean, color=INK, lw=2, label="Mean over sequences (2 SE band)")
            ax.axhline(draws[0, 0, j], color=INK, lw=1, ls="--", label="Initial fit")
            ax.set_title(f"{m}: {label}")
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.margins(x=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, labelcolor=INK)
    fig.supxlabel("Imputed observations", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=200)


def print_drift(res):
    truth = add_ate(res["truth"])
    for m in COLORS:
        draws = add_ate(res[m])
        for j, e in enumerate(ESTIMANDS):
            mean, se = mean_and_se(draws[..., j])
            print(f"{m:<10} {e:<8} truth {truth[j]:6.3f}  initial {mean[0]:6.3f}  final mean {mean[-1]:6.3f}  "
                  f"drift {mean[-1] - mean[0]:6.3f} (SE {se[-1]:.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--B", type=int, default=48, help="predictive sequences")
    parser.add_argument("--T", type=int, default=200, help="imputed observations per sequence")
    parser.add_argument("--every", type=int, default=5, help="evaluate theta after this many draws")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--out", default="results/jellyfish", help="output path without extension")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per worker")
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
