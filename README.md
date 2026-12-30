# AdventTabPFN

Causal martingale posteriors with [nanoTabPFN](https://github.com/automl/nanoTabPFN) as the
predictive rule. We investigate whether its predictive sequences satisfy the martingale property, and
compare them with a recursive logistic regression.

## Setup

We want to learn the distributions of the potential outcomes $Y(0)$ and $Y(1)$ for a binary treatment $X$. Since nanoTabPFN only does classification, we restrict ourselves to a binary outcome. If the treatment assignment is unconfounded conditional on covariates $W$, the quantity of interest is
$$
\theta(x) = P(Y(x) = 1) = \int P(Y = 1 \mid X = x, W = w) \, dP(w).
$$
We take a martingale posterior perspective. Starting from the observed data, we repeatedly resample $(X, W)$ jointly using the Bayesian bootstrap, draw $Y$ from its predictive distribution given $(X, W)$, and update the predictive. In each resampled sequence, we compute $\theta(x)$ from the current predictive and the empirical distribution of the covariates. This requires the predictive distribution to satisfy a martingale property and we conjecture that it may not hold for nanoTabPFN. These ideas are inspired by [Steiner and Steel (2026)](https://arxiv.org/abs/2607.24143), and we refer to that paper for more details.

## Experiment

We simulate a single dataset with $n = 200$ observations and covariates $W_j \sim \mathrm{U}(-2, 2)$, $j = 1, \dots, 4$, independently. The treatment and the outcome are generated as
$$
X \mid W \sim \mathrm{Bernoulli}(\operatorname{expit}(1.2 (W_1^2 - 4/3))), \qquad
Y \mid X, W \sim \mathrm{Bernoulli}(\operatorname{expit}(-0.5 + 1.5 (W_1^2 - 4/3) + 0.5 W_3 + X)).
$$
The confounding is quadratic in $W_1$, so a logistic model that is linear in $W$ cannot adjust for it. The true values are $\theta(0) = 0.403$ and $\theta(1) = 0.551$. For each method, we draw 48 sequences of 200 forward steps, updating the predictive after every step.

![Predictive sequences of nanoTabPFN and the logistic regression](results/jellyfish.png)

Under nanoTabPFN, $\theta(0)$ drifts upwards and $\theta(1)$ drifts downwards. The average treatment
effect $\theta(1) - \theta(0)$ falls from 0.186 to 0.092 on average, and it decreases in all 48
sequences. This suggests that nanoTabPFN violates the martingale property. In contrast, the average
effect under the logistic regression hardly changes (0.521 to 0.514). However, its estimates are far
from the truth, as the model is misspecified.

Note that this is a single dataset, and that the current weights are from 500 pretraining steps instead
of the original 2500. We have not yet assessed whether the drift persists after full pretraining. We
also plan to compare the original nanoTabPFN with a light modification [need to specify details].

## Usage

```
pip install numpy scipy torch schedulefree h5py scikit-learn matplotlib
curl -L -o data/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
python train.py --steps 500    # the original setting is 2500 steps
python jellyfish.py            # --plot-only redraws the figure from the saved sequences
```

## Files

- `simulation.py`: data-generating process.
- `causal_mp.py`: martingale posteriors with nanoTabPFN and with a recursive logistic regression.
- `jellyfish.py`: runs the experiment and plots the sequences.
- `model.py`, `train.py`: taken from [nanoTabPFN](https://github.com/automl/nanoTabPFN)
  (Pfefferle et al., 2025, [arXiv:2511.03634](https://arxiv.org/abs/2511.03634)), licensed under
  Apache 2.0, see `LICENSE-nanoTabPFN`. The model and training loop are unchanged; the main block
  of `train.py` now also saves the weights.
