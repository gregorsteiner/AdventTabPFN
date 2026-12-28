"""Martingale posteriors for theta(x) = P(Y(x) = 1) with a binary outcome and treatment.

(X, W) is resampled jointly with the Bayesian bootstrap and Y is drawn from a sequentially updated
model for Y | X, W, which is either nanoTabPFN or a logistic regression.
"""

import numpy as np
import torch
from scipy.special import expit


def resample_rows(n, B, T, rng):
    """Bayesian bootstrap (Polya urn) of the n observed rows of (x, w), shape (B, T).

    Uses that the urn is equivalent to sampling from Dirichlet(1, ..., 1) weights."""
    weights = rng.dirichlet(np.ones(n), size=B)
    return np.stack([rng.choice(n, size=T, p=p) for p in weights])


def _theta(prob, rows, n):
    """Average P(Y = 1 | x, w_i), shape (B, 2, n), over the observed and resampled covariates."""
    counts = 1 + np.stack([np.bincount(r, minlength=n) for r in rows])
    return np.einsum("bxi,bi->bx", prob, counts / counts.sum(axis=1, keepdims=True))


def _targets(T, checkpoints):
    return sorted({0, T, *(t for t in checkpoints if t < T)})


@torch.no_grad()
def predict_proba(model, z_context, y_context, z_test):
    """P(Y = 1 | z_test, context) under nanoTabPFN for a batch of contexts.

    Same computation as NanoTabPFNClassifier.predict_proba, which handles one context at a time.
    Shapes: (B, n, p), (B, n), (B, m, p) -> (B, m).
    """
    device = next(model.parameters()).device
    z = torch.as_tensor(np.concatenate((z_context, z_test), axis=1), dtype=torch.float32, device=device)
    y = torch.as_tensor(y_context, dtype=torch.float32, device=device)
    logits = model((z, y), train_test_split_index=z_context.shape[1])
    return torch.softmax(logits, dim=-1)[..., 1].cpu().numpy()


def mp_nanotabpfn(model, y, x, w, rows, rng, growth=0.05, checkpoints=()):
    """Martingale posterior with nanoTabPFN, whose context grows with the imputed observations.

    rows: resampled rows of (x, w) from resample_rows, shape (B, T).
    growth: number of outcomes drawn per model evaluation, relative to the current sample size.
        0 gives the exact one-step-ahead scheme. A small positive value draws a few outcomes
        from the same predictive before updating it, which is much faster.
    checkpoints: numbers of imputed observations after which theta is also evaluated.

    Returns {number of imputed observations: draws of (theta(0), theta(1)), shape (B, 2)}.
    """
    n, (B, T) = len(y), rows.shape
    z = np.column_stack((x, w))
    z_ctx = np.concatenate((np.repeat(z[None], B, axis=0), z[rows]), axis=1)
    y_ctx = np.concatenate((np.repeat(y[None], B, axis=0), np.zeros((B, T))), axis=1)
    z_eval = np.concatenate([np.column_stack((np.full(n, a), w)) for a in (0, 1)])

    def theta(t, b):  # b: number of sequences to evaluate
        prob = predict_proba(model, z_ctx[:b, :n + t], y_ctx[:b, :n + t], np.repeat(z_eval[None], b, axis=0))
        return _theta(np.broadcast_to(prob.reshape(b, 2, n), (B, 2, n)), rows[:, :t], n)

    out = {0: theta(0, 1)}  # all sequences start from the same context
    t = 0
    for target in _targets(T, checkpoints)[1:]:
        while t < target:
            i = n + t
            k = min(max(1, int(growth * i)), target - t)
            prob = predict_proba(model, z_ctx[:, :i], y_ctx[:, :i], z_ctx[:, i:i + k])
            y_ctx[:, i:i + k] = rng.uniform(size=prob.shape) < prob
            t += k
        out[t] = theta(t, B)
    return out


def fit_logistic(y, d, penalty, tol=1e-10, max_iter=100):
    """Penalised maximum likelihood estimate by Newton's method."""
    beta = np.zeros(d.shape[1])
    for _ in range(max_iter):
        p = expit(d @ beta)
        step = np.linalg.solve((d.T * (p * (1 - p))) @ d + penalty, d.T @ (y - p) - penalty @ beta)
        step *= min(1, 5 / max(np.abs(step).max(), 1e-12))
        beta += step
        if np.abs(step).max() < tol:
            return beta
    raise RuntimeError("logistic regression did not converge")


def mp_logistic(y, x, w, rows, rng, checkpoints=(), ridge=0.01):
    """Martingale posterior with a recursive logistic regression of y on (1, x, w).

    Starting from the maximum likelihood estimate, the parameter follows the natural gradient,
        psi_i = psi_{i-1} + i^{-1} I(psi_{i-1})^{-1} s(psi_{i-1}, y_i),
    where the Fisher information I(psi) is averaged over the observed design. The very small ridge
    penalty only keeps the estimate finite if the classes are separable.

    Same arguments and return value as mp_nanotabpfn.
    """
    n, (B, T) = len(y), rows.shape
    w = (w - w.mean(axis=0)) / w.std(axis=0)
    d = np.column_stack((np.ones(n), x, w))
    d_eval = np.stack([np.column_stack((np.ones(n), np.full(n, a), w)) for a in (0, 1)])
    penalty = ridge * np.eye(d.shape[1])
    psi = np.repeat(fit_logistic(y, d, penalty)[None], B, axis=0)
    outer = np.einsum("ij,ik->ijk", d, d).reshape(n, -1)

    def theta(t):
        return _theta(expit(np.einsum("xij,bj->bxi", d_eval, psi)), rows[:, :t], n)

    targets = _targets(T, checkpoints)
    out = {0: theta(0)}
    for t in range(1, T + 1):
        d_new = d[rows[:, t - 1]]
        p_new = expit((d_new * psi).sum(axis=1))
        y_new = rng.uniform(size=B) < p_new
        p = expit(psi @ d.T)
        info = ((p * (1 - p)) @ outer).reshape(B, d.shape[1], d.shape[1]) + penalty
        # info / n is the information per observation
        step = np.linalg.solve(info / n, (d_new * (y_new - p_new)[:, None])[..., None])[..., 0]
        psi = psi + step / (n + t)
        if t in targets:
            out[t] = theta(t)
    return out
