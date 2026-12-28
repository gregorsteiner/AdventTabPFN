"""Simulated data with a binary, confounded treatment and a binary outcome, see experiment.md."""

import numpy as np
from scipy.special import expit

P = 4  # number of covariates


def _centred_square(w):
    return w[:, 0] ** 2 - 4 / 3


# (g, h): logit of the propensity score and confounding part of the outcome logit
DESIGNS = {
    "Linear": (lambda w: 0.8 * (w[:, 0] + w[:, 1]), lambda w: 0.8 * (w[:, 0] + w[:, 1])),
    "U-shape": (lambda w: 1.2 * _centred_square(w), lambda w: 1.5 * _centred_square(w)),
}


def outcome_prob(w, x, design, beta):
    """P(Y = 1 | X = x, W = w) for covariate rows w."""
    return expit(-0.5 + DESIGNS[design][1](w) + 0.5 * w[:, 2] + beta * x)


def true_theta(design, beta, m=1_000_000):
    """(theta(0), theta(1)) by Monte Carlo integration over W."""
    w = np.random.default_rng(1).uniform(-2, 2, size=(m, P))
    return np.array([outcome_prob(w, x, design, beta).mean() for x in (0, 1)])


def generate_data(n, design, beta, seed):
    """Returns (y, x, w). For a given seed and design, w and x do not depend on beta."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-2, 2, size=(n, P))
    x = (rng.uniform(size=n) < expit(DESIGNS[design][0](w))).astype(int)
    y = (rng.uniform(size=n) < outcome_prob(w, x, design, beta)).astype(int)
    return y, x, w
