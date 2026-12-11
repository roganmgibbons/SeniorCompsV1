# Learning to Correct Estimation Error in Portfolio Optimization with Simulated Markets

Rogan M. Gibbons, Occidental College CS Comps (COMP 490, Fall 2026)

The Markowitz formula picks the best trade-off between return and risk, but only if you know each
stock's true average return and risk. In practice those are estimated from noisy data, and the formula
breaks. This project builds 100,000 simulated stock markets where the perfect portfolio is known, trains
a neural network to turn noisy price histories into portfolio weights, and tests it on 25 real U.S.
stocks (2002 to 2026).

**Headline results**

| | Return given up per year (lower is better) |
|---|---|
| Markowitz formula | 41.3% |
| Even split (1/N) | 5.08% |
| **Final model** | **2.96%** (beats even split in 92% of 200,000 unseen histories) |
| Best possible (Bayes floor) | 2.66% |

On real stocks the model avoids the formula's collapse (the formula lost everything in 2008) but does not
beat an even split: Sharpe ratio 0.82 vs 0.90, a difference that is not statistically significant.

---

## 1. How to run it

### Requirements

- Python 3.10 or newer (developed on Python 3.14, macOS, Apple silicon)
- About 10 GB of free disk space and 8 GB of RAM for the full dataset
- No GPU needed; everything runs on a laptop CPU
- Internet access for downloading real stock prices (Yahoo Finance)

### Install

```bash
git clone https://github.com/roganmgibbons/SeniorCompsV1.git
cd SeniorCompsV1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.15.0 yfinance
```

Run every command below from the repository root. Outputs go to `data/` (datasets, models, prices),
`figures/` (charts) and the terminal.

### Step 1: generate the simulated markets

```bash
# 100,000 markets x 3 histories (data/train.npz) and the crisis set (data/stress.npz)
python -m ml.dataset

# 100,000 markets x 10 histories, used by the final model (data/train_100k_h10.npz, about 3.4 GB)
python -m ml.dataset --histories 10 --out train_100k_h10.npz --no-crisis
```

Seeds are fixed, so the same markets are generated on every machine. Useful options:
`--markets`, `--histories`, `--assets`, `--market-vol LOW HIGH`, `--idio-vol LOW HIGH`, `--out`.

### Step 2: train the models

```bash
# first generation (scikit-learn, squared weight error) -> data/model_100k.joblib
python -m ml.train

# final model (PyTorch, trained on the certainty-equivalent loss, formula answers as extra inputs)
# -> data/model_ce_h10_formula.joblib, about 3 minutes on a laptop
python -u -m ml.train_ce --loss ce --extra formula --data train_100k_h10.npz --tag ce_h10_formula

# same final model without formula inputs (used by the crisis test)
python -u -m ml.train_ce --loss ce --data train_100k_h10.npz --tag ce_h10
```

`ml.train_ce` options: `--loss ce|mse`, `--extra none|formula`, `--hidden 128 64`, `--wd`, `--lr`,
`--batch`, `--epochs`, `--patience`, `--seed`, `--tag`.

### Step 3: simulation experiments

```bash
# loss ladder, Bayes floor, results by history length
python -m experiments.exp09_bayes_floor --data train_100k_h10.npz --model model_ce_h10_formula
# loss by 5-year history bucket + chart in figures/
python -m experiments.exp06_history_length --data train_100k_h10.npz --model model_ce_h10_formula
# crisis markets
python -m experiments.exp07_stress --model model_ce_h10
# error bars over training seeds (scikit-learn baseline)
python -m experiments.exp08_seeds
```

### Step 4: real-stock test

```bash
python -m real.download main        # 25 stocks -> data/real_prices.csv
python -m real.download spy         # S&P 500 ETF -> data/real_prices_spy.csv
python -m real.experiments --model model_ce_h10_formula.joblib   # full backtest table
python -m real.sharpe_ci            # Sharpe ratio confidence intervals (block bootstrap)
python -m real.growth_chart         # growth-of-$1 chart in figures/
python -m real.real_params          # simulated vs real betas, alphas and volatilities
```

Prices are downloaded live, so later runs include newer months and can differ slightly from the
paper (data through October 2026).

---

## 2. How the code is organized

```
src/          core library (no file I/O)
ml/           dataset generation and training  -> data/*.npz, data/model_*.joblib
experiments/  analyses of saved models on saved data
real/         real-stock download and backtest -> data/real_prices*.csv
figures/      generated charts
data/         generated data and models (not in git; regenerate with the steps above)
```

Pipeline: `src/artificial_market.py` (true returns and risks) -> `src/optimize.py` (perfect portfolio)
-> `src/sample.py` (noisy histories) -> `ml/dataset.py` (351 numbers per history) -> `ml/train_ce.py`
(neural network) -> `src/metrics.py` (score against the perfect portfolio).

### `src/`
- `artificial_market.py`: draws one market from a one-factor model (betas, stock-specific volatilities,
  alphas) and returns the true mean vector and covariance matrix.
- `sample.py`: draws a history of monthly returns from a market.
- `estimate.py`: sample mean and sample covariance.
- `optimize.py`: the Markowitz mean-variance formula (risk aversion 3), used both for the perfect
  portfolio (true inputs) and the formula baseline (estimated inputs).
- `metrics.py`: certainty equivalent and certainty-equivalent loss.

### `ml/`
- `dataset.py`: builds markets and histories, applies the leverage filter, turns each history into
  351 features, and saves an `.npz` with arrays `X` (features), `y` (perfect weights), `market_id`,
  `market_mu`, `market_Sigma` (true values), `w_markowitz`, and every simulated parameter (`param_*`,
  `draw_*`).
- `train.py`: first-generation scikit-learn model.
- `train_ce.py`: final PyTorch training (CE or MSE loss, market-based validation, learning-rate
  schedule, early stopping).
- `torch_model.py`: the network, plus a wrapper with an sklearn-style `.predict()` and the optional
  formula-answer inputs, so every downstream script works with either model generation.

Saved models are `data/model_<tag>.joblib`: a dict `{"model": ..., "scaler": ...}`.

### `experiments/`
- `common.py`: the exact train/test split and loss calculation used in training, shared by all
  experiments.
- `exp05` parameter distributions, `exp06` loss by history length, `exp07` crisis markets,
  `exp08` training-seed error bars, `exp09` Bayes floor and loss ladder, `poster_figures.py` poster charts.

### `real/`
- `download.py`: monthly adjusted prices from Yahoo Finance for several stock universes.
- `experiments.py`: rolling backtest (120-month lookback, monthly rebalancing) for the model,
  Markowitz, Ledoit-Wolf, minimum-variance and even split, unconstrained and long-only.
- `sharpe_ci.py`, `growth_chart.py`, `real_params.py`: confidence intervals, growth chart, parameter
  comparison. `backtest.py` and `check_tickers.py` are earlier helpers.

### Extending it
- **New market type** (for example multi-factor markets): add a generator in `src/artificial_market.py`
  and an option in `ml/dataset.py`; training, experiments and the real test then work unchanged.
- **New strategy** in the real backtest: add one function to `real/experiments.py` that maps a
  `T x 25` return history to 25 weights.
- **Different network**: `--hidden` in `ml/train_ce.py`, or edit `WeightNet` in `ml/torch_model.py`.

`PROGRESS.md` is the full lab notebook: every experiment, result and problem encountered.
