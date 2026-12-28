# AdventTabPFN

Causal martingale posteriors with [nanoTabPFN](https://github.com/automl/nanoTabPFN) as the
predictive rule, compared with a recursive logistic regression on simulated data with a binary
outcome. The experiment is described in [experiment.md](experiment.md).

## Files

- `model.py`, `train.py`: taken from [nanoTabPFN](https://github.com/automl/nanoTabPFN)
  (Pfefferle et al., 2025, [arXiv:2511.03634](https://arxiv.org/abs/2511.03634)), licensed under
  Apache 2.0, see `LICENSE-nanoTabPFN`. The model and training loop are unchanged; the main block
  of `train.py` now also saves the weights.
- `simulation.py`: data-generating processes.
- `causal_mp.py`: martingale posteriors with nanoTabPFN and with a recursive logistic regression.
- `run_simulation.py`, `plot_results.py`: simulation study and figures.

## Usage

```
pip install numpy scipy torch schedulefree h5py scikit-learn matplotlib
curl -L -o data/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
python train.py --steps 500    # the original setting is 2500 steps
python run_simulation.py
python plot_results.py
```

## Implementation details

- By default, outcomes are drawn from nanoTabPFN in blocks of 5% of the current sample size, and the
  predictive is updated after each block. `--growth 0` gives the exact one-step-ahead scheme.
- The logistic regression starts from the maximum likelihood estimate and is updated with the natural
  gradient after every imputed observation, as in
  [Steiner and Steel (2026)](https://arxiv.org/abs/2607.24143).
