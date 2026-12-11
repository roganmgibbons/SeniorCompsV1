# is the real-data difference between the model and even split real, or luck?
#
# reruns the main backtest (rolling lookback, monthly rebalance) for a few strategies,
# then resamples the monthly returns 10,000 times to get a 95% confidence interval for:
#   - each strategy's Sharpe ratio
#   - the DIFFERENCE between each strategy's Sharpe and even split's (the actual question)
#
# resampling is done in 12-month blocks (a "block bootstrap"), so calm and crisis months stay
# together like they really happened, and every strategy gets the SAME resampled months
# (paired), so a market-wide bad stretch hits all strategies at once, as it did in reality.
#
# if the interval for a difference contains 0, the data cannot tell the two strategies apart.
#
# usage:  python -m real.sharpe_ci
#         python -m real.sharpe_ci --model model_100k.joblib            (the old model, for comparison)
#         python -m real.sharpe_ci --lookback 60

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from ml.dataset import make_features
from src.estimate import sample_mean, sample_covariance
from src.optimize import GAMMA

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

p = argparse.ArgumentParser()
p.add_argument("--prices", default="real_prices.csv")
p.add_argument("--model", default="model_ce_h10_formula.joblib")
p.add_argument("--lookback", type=int, default=120)
p.add_argument("--block", type=int, default=12, help="months per resampled block")
p.add_argument("--draws", type=int, default=10_000)
a = p.parse_args()

# ---------------------------------------------------------------- data (same as real/experiments.py)
prices = pd.read_csv(DATA_DIR / a.prices, index_col=0, parse_dates=True)
this_month = pd.Timestamp.today().to_period("M").to_timestamp()
prices = prices[prices.index < this_month]
returns = prices.pct_change().dropna()
R_all = returns.values
N = R_all.shape[1]

saved = joblib.load(DATA_DIR / a.model)
model, scaler = saved["model"], saved["scaler"]


def long_only_minvar(S):
    obj = lambda w: w @ S @ w
    grad = lambda w: 2 * S @ w
    res = minimize(obj, np.full(N, 1 / N), jac=grad, method="SLSQP", bounds=[(0, 1)] * N,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x


def strategies(R):
    w = model.predict(scaler.transform([make_features(R)]))[0]
    w = w + (1 - w.sum()) / N
    w_lo = np.clip(w, 0, None)
    w_lo = w_lo / w_lo.sum()
    S_lw = LedoitWolf().fit(R).covariance_
    return {"model": w, "model LO": w_lo, "min-variance LO": long_only_minvar(S_lw),
            "even split": np.full(N, 1 / N)}


rows = []
for t in range(a.lookback, len(R_all)):
    ws = strategies(R_all[t - a.lookback:t])
    rows.append({k: w @ R_all[t] for k, w in ws.items()})
realized = pd.DataFrame(rows, index=returns.index[a.lookback:])
r = realized.values                                  # (months, strategies)
names = list(realized.columns)
T = len(r)
print(f"{a.prices} / {a.model}: {T} months ({realized.index[0]:%b %Y} to {realized.index[-1]:%b %Y}), "
      f"lookback {a.lookback}, {a.draws:,} block-bootstrap draws of {a.block}-month blocks")


def sharpe(x):
    return x.mean(axis=0) / x.std(axis=0) * np.sqrt(12)


# ---------------------------------------------------------------- paired block bootstrap
rng = np.random.default_rng(0)
n_blocks = int(np.ceil(T / a.block))
boot = np.empty((a.draws, len(names)))
for i in range(a.draws):
    starts = rng.integers(0, T, size=n_blocks)
    idx = (starts[:, None] + np.arange(a.block)[None, :]).ravel()[:T] % T   # wraps around the end
    boot[i] = sharpe(r[idx])

point = sharpe(r)
even = names.index("even split")

print(f"\n{'strategy':>16} {'sharpe':>7} {'95% interval':>17}   {'minus even split':>16} {'95% interval':>17} "
      f"{'P(better)':>10}")
print("-" * 92)
for j, name in enumerate(names):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    line = f"{name:>16} {point[j]:>7.2f}   [{lo:>5.2f}, {hi:>5.2f}]"
    if j != even:
        diff = boot[:, j] - boot[:, even]
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        line += (f"   {point[j] - point[even]:>+16.2f}   [{dlo:>+5.2f}, {dhi:>+5.2f}] "
                 f"{(diff > 0).mean():>10.1%}")
    print(line)

print("\nP(better) = share of resampled histories where the strategy's Sharpe beats even split's.")
print("A difference interval that contains 0 means the two cannot be told apart with this much data.")

j = names.index("model LO")
diff = boot[:, j] - boot[:, even]
dlo, dhi = np.percentile(diff, [2.5, 97.5])
print(f"\nSUMMARY sharpe_ci  model={a.model}  lookback={a.lookback}  model LO={point[j]:.2f}  "
      f"even={point[even]:.2f}  diff={point[j] - point[even]:+.2f} [{dlo:+.2f}, {dhi:+.2f}]  "
      f"P(model LO better)={(diff > 0).mean():.1%}")
