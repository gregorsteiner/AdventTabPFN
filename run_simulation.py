"""Simulation study described in experiment.md.

Usage: python run_simulation.py [--n-datasets 10] [--B 50] [--T 400] ...
Writes raw.csv (one row per dataset, method and estimand), summary.csv and draws.npz (posterior
draws along the predictive sequences) to the output directory.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np
import torch

from causal_mp import mp_logistic, mp_nanotabpfn, resample_rows
from simulation import DESIGNS, generate_data, true_theta
from train import CHECKPOINT, load_model

BETAS = (-1, 1)
SETTINGS = tuple(product(DESIGNS, BETAS))
METHODS = ("nanoTabPFN", "Logistic")
ESTIMANDS = ("theta(0)", "theta(1)", "ATE")
CHECKPOINTS = (50, 100, 200, 300, 500, 1000)


def run_dataset(design, beta, s, args):
    torch.set_num_threads(args.threads)
    y, x, w = generate_data(args.n, design, beta, seed=s)
    # both methods share the resampled rows of (x, w)
    rows = resample_rows(args.n, args.B, args.T, np.random.default_rng([s, 1]))
    model = load_model(args.checkpoint)
    fits = {
        "nanoTabPFN": lambda rng: mp_nanotabpfn(model, y, x, w, rows, rng, args.growth, CHECKPOINTS),
        "Logistic": lambda rng: mp_logistic(y, x, w, rows, rng, CHECKPOINTS),
    }
    paths, times = {}, {}
    for m in METHODS:
        start = time.perf_counter()
        res = fits[m](np.random.default_rng([s, 2]))
        times[m] = time.perf_counter() - start
        steps, paths[m] = list(res), np.stack(list(res.values()))  # (steps, B, 2)
    return steps, paths, times


def add_ate(p):
    """(..., 2) -> (..., 3) with columns theta(0), theta(1) and their difference."""
    return np.concatenate((p, p[..., 1:] - p[..., :1]), axis=-1)


def metrics(path, truth):
    """Posterior summaries at the end of the sequences, and the estimate from the initial fit."""
    d = add_ate(path[-1])
    initial, est = add_ate(path[0])[0], d.mean(axis=0)
    low, high = np.quantile(d, [0.025, 0.975], axis=0)
    return [dict(estimand=e, truth=truth[j], initial=initial[j], estimate=est[j], low=low[j],
                 high=high[j], cover=float(low[j] <= truth[j] <= high[j]))
            for j, e in enumerate(ESTIMANDS)]


def summarise(rows):
    out = []
    for (design, beta), e, m in product(SETTINGS, ESTIMANDS, METHODS):
        r = [q for q in rows if (q["design"], q["beta"], q["estimand"], q["method"]) == (design, beta, e, m)]
        err = np.array([q["estimate"] - q["truth"] for q in r])
        out.append(dict(design=design, beta=beta, estimand=e, method=m, n_datasets=len(r),
                        truth=r[0]["truth"], bias=err.mean(), rmse=np.sqrt((err ** 2).mean()),
                        coverage=np.mean([q["cover"] for q in r]),
                        width=np.mean([q["high"] - q["low"] for q in r]),
                        time_s=np.mean([q["time_s"] for q in r])))
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="sample size")
    parser.add_argument("--n-datasets", type=int, default=10, help="datasets per setting")
    parser.add_argument("--B", type=int, default=50, help="predictive sequences")
    parser.add_argument("--T", type=int, default=400, help="imputed observations per sequence")
    parser.add_argument("--growth", type=float, default=0.05,
                        help="block size relative to the sample size, 0 for one step at a time")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--out", default="results")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per worker")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    start, results = time.time(), {}
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(run_dataset, design, beta, s, args): (design, beta, s)
                for s in range(args.n_datasets) for design, beta in SETTINGS}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
            print(f"{len(results)}/{len(jobs)} fits ({time.time() - start:.0f}s)", flush=True)

    rows, draws = [], {}
    for design, beta in SETTINGS:
        truth = add_ate(true_theta(design, beta))
        draws[f"{design}|{beta}|truth"] = truth
        for m in METHODS:
            paths = []
            for s in range(args.n_datasets):
                steps, path, times = results[design, beta, s]
                paths.append(path[m])
                rows += [dict(design=design, beta=beta, dataset=s, method=m, time_s=times[m], **r)
                         for r in metrics(path[m], truth)]
            draws[f"{design}|{beta}|{m}"] = np.stack(paths)  # (datasets, steps, B, 2)

    summary = summarise(rows)
    write_csv(f"{args.out}/raw.csv", rows)
    write_csv(f"{args.out}/summary.csv", summary)
    np.savez_compressed(f"{args.out}/draws.npz", steps=steps, **draws)
    for r in summary:
        print(f"{r['design']:<8} beta {r['beta']:2d}  {r['estimand']:<8} {r['method']:<10} "
              f"truth {r['truth']:6.3f}  bias {r['bias']:6.3f}  rmse {r['rmse']:.3f}  "
              f"coverage {r['coverage']:.2f}  width {r['width']:.3f}  time {r['time_s']:.1f}s")


if __name__ == "__main__":
    main()
