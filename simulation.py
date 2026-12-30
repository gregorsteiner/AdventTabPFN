"""Simulated data with a binary, confounded treatment and a binary outcome, see README.md."""

import numpy as np
from scipy.special import expit

P = 4  # number of covariates
BETA = 1  # treatment effect on the logit scale


def _centred_square(w):
    return w[:, 0] ** 2 - 4 / 3


# (g, h): logit of the propensity score and confounding part of the outcome logit
DESIGNS = {
    "Linear": (lambda w: 0.8 * (w[:, 0] + w[:, 1]), lambda w: 0.8 * (w[:, 0] + w[:, 1])),
    "Non-linear": (lambda w: 1.2 * _centred_square(w), lambda w: 1.5 * _centred_square(w)),
}


def treatment_prob(w, design):
    """P(X = 1 | W = w) for covariate rows w."""
    return expit(DESIGNS[design][0](w))


def outcome_prob(w, x, design):
    """P(Y = 1 | X = x, W = w) for covariate rows w."""
    return expit(-0.5 + DESIGNS[design][1](w) + 0.5 * w[:, 2] + BETA * x)


def true_theta(design, m=1_000_000):
    """(theta(0), theta(1)) by Monte Carlo integration over W."""
    w = np.random.default_rng(1).uniform(-2, 2, size=(m, P))
    return np.array([outcome_prob(w, x, design).mean() for x in (0, 1)])


def generate_data(n, design, seed):
    """Returns (y, x, w)."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-2, 2, size=(n, P))
    x = (rng.uniform(size=n) < treatment_prob(w, design)).astype(int)
    y = (rng.uniform(size=n) < outcome_prob(w, x, design)).astype(int)
    return y, x, w
