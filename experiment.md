# Experiment

## Goal

The goal is to learn the distributions of the potential outcomes $Y(0)$ and $Y(1)$ for a binary treatment $X \in \{0, 1\}$. Since nanoTabPFN only does classification, we restrict ourselves to the case where the outcome is binary, so that the distributions are fully characterised by the probability of $Y(x) = 1$. We assume the treatment assignment is unconfounded conditional on covariates $W$, such that
$$
\theta(x) = P(Y(x) = 1) = \int P(Y(x) = 1 \mid W = w) \, dP(w) = \int P(Y = 1 \mid X = x, W = w) \, dP(w).
$$
We take a martingale posterior perspective and perform inference by resampling from the observational distribution and then approximating the integral by averaging over the empirical distribution of the drawn covariates. Given the observed data, we resample $(X, W)$ jointly using the Bayesian bootstrap and then draw $Y$ from its predictive distribution given $(X, W)$, using either nanoTabPFN or a baseline method. The predictive is updated after each draw. Then, in each resampled sequence, we compute $\theta(x)$ as described above, using the final predictive. Our hypothesis is that nanoTabPFN should outperform the baseline by providing more accurate predictive sequences if the model for $Y \mid X, W$ is complicated enough. These ideas are inspired by our work in [Steiner and Steel (2026)](https://arxiv.org/abs/2607.24143), and we refer to that paper for more details.

## Data-generating process

We simulate four covariates $W_j \sim \mathrm{U}(-2, 2)$, $j = 1, \dots, 4$, independently. Together with the treatment, this gives five features, as in the tables nanoTabPFN is pretrained on. The treatment and the outcome are generated as
$$
X \mid W \sim \mathrm{Bernoulli}(\operatorname{expit}(g(W))), \qquad
Y \mid X, W \sim \mathrm{Bernoulli}(\operatorname{expit}(-0.5 + h(W) + 0.5 W_3 + \beta X)).
$$
We consider two designs, which differ in the functions $g$ and $h$:

1. **Linear**: $g(W) = h(W) = 0.8 (W_1 + W_2)$. The logistic model is correctly specified, so this is a control in which we expect the baseline to do well.
2. **U-shape**: $g(W) = 1.2 (W_1^2 - 4/3)$ and $h(W) = 1.5 (W_1^2 - 4/3)$, where $4/3 = E[W_1^2]$. The confounding is quadratic in $W_1$, so a logistic model that is linear in $W$ cannot adjust for it.

In both designs, $W_3$ only affects the outcome and $W_4$ is pure noise. We vary the treatment effect $\beta \in \{-1, 1\}$, because a method that shrinks effects towards zero could otherwise look accurate only because the shrinkage offsets the confounding bias. The true values, obtained by Monte Carlo integration over $W$, are:

| Design | $\beta$ | $\theta(0)$ | $\theta(1)$ | $\theta(1) - \theta(0)$ |
|---|---|---|---|---|
| Linear | -1 | 0.411 | 0.252 | -0.160 |
| Linear | 1 | 0.411 | 0.588 | 0.177 |
| U-shape | -1 | 0.403 | 0.277 | -0.126 |
| U-shape | 1 | 0.403 | 0.551 | 0.147 |

## Methods

We compare the original nanoTabPFN and our light modification [need to specify details] with a recursive logistic model for $Y \mid X, W$.

## Evaluation

To evaluate the results, we focus on the resulting inference on $\theta(x)$ for $x = 0, 1$. Across repeated simulated datasets, we evaluate the point estimates (posterior means across sequences) of $\theta(x)$ by the RMSE, and the credible intervals by their empirical coverage.

## References

Steiner, G. and Steel, M. (2026). Inference on Counterfactual Distributions Using Martingale Posteriors. [arXiv:2607.24143](https://arxiv.org/abs/2607.24143).
