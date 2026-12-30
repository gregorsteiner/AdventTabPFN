"""Simulated data with a binary, confounded treatment and a binary outcome, see README.md."""

import numpy as np
from scipy.special import expit

P = 4  # number of covariates
BETA = 1  # treatment effect on the logit scale


def _centred_square(w):
    return w[:, 0] ** 2 - 4 / 3


def treatment_prob(w):
    """P(X = 1 | W = w) for covariate rows w."""
    return expit(1.2 * _centred_square(w))


def outcome_prob(w, x):
    """P(Y = 1 | X = x, W = w) for covariate rows w."""
    return expit(-0.5 + 1.5 * _centred_square(w) + 0.5 * w[:, 2] + BETA * x)


def true_theta(m=1_000_000):
    """(theta(0), theta(1)) by Monte Carlo integration over W."""
    w = np.random.default_rng(1).uniform(-2, 2, size=(m, P))
    return np.array([outcome_prob(w, x).mean() for x in (0, 1)])


def generate_data(n, seed):
    """Returns (y, x, w)."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-2, 2, size=(n, P))
    x = (rng.uniform(size=n) < treatment_prob(w)).astype(int)
    y = (rng.uniform(size=n) < outcome_prob(w, x)).astype(int)
    return y, x, w
