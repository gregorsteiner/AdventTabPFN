# AdventTabPFN: Door 22

Causal martingale posteriors with [nanoTabPFN](https://github.com/automl/nanoTabPFN) as the
predictive rule. We investigate whether its predictive sequences satisfy the martingale property, and compare them with a recursive logistic regression.

## Setup

We want to learn the distributions of the potential outcomes $Y(0)$ and $Y(1)$ for a binary treatment $X$. Since nanoTabPFN only does classification, we restrict ourselves to a binary outcome. If the treatment assignment is unconfounded conditional on covariates $W$, the quantity of interest is

$$
\theta(x) = P(Y(x) = 1) = \int P(Y = 1 \mid X = x, W = w) \, dP(w).
$$

The average treatment effect (ATE) is then $\theta(1) - \theta(0)$. We take a martingale posterior perspective. Starting from the observed data, we repeatedly resample $(X, W)$ jointly using the Bayesian bootstrap, draw $Y$ from its predictive distribution given $(X, W)$, and update the predictive. In each resampled sequence, we compute $\theta(x)$ from the current predictive and the empirical distribution of the covariates. This requires the predictive distribution to satisfy a martingale property and we conjecture that it may not hold for nanoTabPFN. These ideas are inspired by [Steiner and Steel (2026)](https://arxiv.org/abs/2607.24143), and we refer to that paper for more details.

## Experiment

We consider two designs and simulate a single dataset with $n = 200$ observations from each. The covariates are $W_j \sim \mathrm{U}(-2, 2)$, $j = 1, \dots, 4$, independently, and the treatment and the outcome are generated as

$$
X \mid W \sim \mathrm{Bernoulli}(\operatorname{expit}(g(W))), \qquad
Y \mid X, W \sim \mathrm{Bernoulli}(\operatorname{expit}(-0.5 + h(W) + 0.5 W_3 + X)).
$$

The two designs differ in the confounding through $g$ and $h$:

- **Linear**: $g(W) = h(W) = 0.8 (W_1 + W_2)$. The logistic model is correctly specified, and the true ATE is 0.177.
- **Non-linear**: $g(W) = 1.2 (W_1^2 - 4/3)$ and $h(W) = 1.5 (W_1^2 - 4/3)$. The confounding is quadratic in $W_1$, so a logistic model that is linear in $W$ cannot adjust for it. The true ATE is 0.147.

For each method and design, we draw 48 sequences of 200 forward steps, updating the predictive after every step.

![Predictive sequences of nanoTabPFN and the logistic regression](results/jellyfish.png)

The solid black lines show the average over the sequences, and the dashed lines show the initial fit. If the martingale property held, the average would stay close to the dashed line. NanoTabPFN clearly drifts away from the initial fit, and thus, violates the martingale property. On average over the sequences, its ATE falls from 0.136 to 0.079 in the linear design and from 0.246 to 0.148 in the non-linear design. In contrast, the logistic regression stays close to its initial fit.

Our conjecture was that modifying the loss to penalise such drift may help. We modified the loss function by adding $\lambda (n \cdot \mathrm{drift})^2$, averaged over the held-out observations, where $n$ is the context size and $\lambda$ is a tuning parameter. We scale by $n$ because a single observation changes the predictive by roughly $1/n$. Since evaluating the drift requires extra forward passes to compute the expected probability for an additional in-context observation, we only fine-tune for an extra 300 steps starting from the trained nanoTabPFN weights. We try multiple values of the tuning parameter $\lambda$ and report the results for $\lambda = 0.5, 1$. Fine-tuning with $\lambda = 1$ seems to help a little, and there is clearly still some drift left. The ATE decreases by 43% (linear) and 40% (non-linear) for $\lambda = 0.5$, and by 34% and 30% for $\lambda = 1$, compared with 42% and 40% without fine-tuning. 

Finally, we compare the estimates with the true ATE (dotted lines). In the linear design, the logistic regression is correctly specified and closest to the truth. In the non-linear design, it is misspecified and its estimate is far too large. Both the original and the fine-tuned nanoTabPFN are much closer to the truth, as they can capture non-linear relationships. However, these comparisons are based on a single simulated dataset per design, so they should not be overinterpreted. In particular, the original nanoTabPFN ends up almost exactly at the true ATE in the non-linear design, but only because its initial estimate is too large and then drifts downwards. In the linear design, the same downward drift moves it further away from the truth.



## Usage

```
pip install numpy scipy torch schedulefree h5py scikit-learn matplotlib
curl -L -o data/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
python train.py                # 2500 steps, as in the original
python finetune.py --lam 0.5   # 300 extra steps with the drift penalty
python finetune.py --lam 1
python jellyfish.py            # --plot-only redraws the figure from the saved sequences
```

## Files

- `simulation.py`: data-generating process.
- `causal_mp.py`: martingale posteriors with nanoTabPFN and with a recursive logistic regression.
- `finetune.py`: fine-tunes the pretrained nanoTabPFN with the drift penalty.
- `jellyfish.py`: runs the experiment and plots the sequences.
- `model.py`, `train.py`: taken from [nanoTabPFN](https://github.com/automl/nanoTabPFN)
  (Pfefferle et al., 2025, [arXiv:2511.03634](https://arxiv.org/abs/2511.03634)), licensed under
  Apache 2.0, see `LICENSE-nanoTabPFN`. The model and training loop are unchanged; the main block
  of `train.py` now also saves the weights.
