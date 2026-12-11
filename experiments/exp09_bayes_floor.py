# exp09: the exact floor, and where the loss actually comes from
#
# every test history is scored with a ladder of "cheating" portfolios, each one
# given a little more of the truth than the model ever gets:
#
#   markowitz               measured means + measured risk           (the formula, no help)
#   true risk, meas. means  TRUE covariance, measured means          -> cost of noisy MEANS
#   true means, meas. risk  TRUE means, measured covariance          -> cost of noisy RISK
#   true risk, beta only    TRUE covariance, means = beta x premium  (ignores the history's means)
#   BAYES FLOOR             TRUE covariance + the best possible guess of the means from the history
#
# the bayes floor: the means are mu = beta x premium + alpha, alpha ~ normal(0, 3%/yr) per stock.
# given the true covariance (and so the true betas), the best guess of alpha from T months of
# history is a shrinkage: alpha_hat = tau^2 (tau^2 I + Sigma/T)^-1 (measured mean - beta x premium).
# this is the textbook bayes posterior mean, and with the covariance known the best portfolio is
# simply markowitz with that guess. it knows MORE than the model (the true covariance), so no method
# working from the history alone can beat it on average: it is a true lower bound.
#
# no training. numpy only.
#
# usage:  python -m experiments.exp09_bayes_floor
#         python -m experiments.exp09_bayes_floor --data train_100k_h10.npz --model model_ce_h10_formula

import argparse

import joblib
import numpy as np

from experiments.common import DATA_DIR, test_split, predict_weights
from src.config import PERIODS_PER_YEAR
from src.metrics import GAMMA

PREMIUM = 0.06 / PERIODS_PER_YEAR          # same as artificial_market.py
TAU = 0.03 / PERIODS_PER_YEAR              # alpha's standard deviation, monthly

p = argparse.ArgumentParser()
p.add_argument("--data", default="train.npz")
p.add_argument("--model", default=None, help="optional, e.g. model_ce_h10_formula, to place it on the ladder")
a = p.parse_args()

d = np.load(DATA_DIR / a.data)
X, y, market_id = d["X"], d["y"], d["market_id"]
mu_all, Sigma_all, beta_all = d["market_mu"], d["market_Sigma"], d["param_beta"]
N = y.shape[1]
iu = np.triu_indices(N, k=1)
rows = np.where(~test_split(market_id))[0]
print(f"{a.data}: {len(rows):,} test histories (same test markets as train.py)")

w_model = None
if a.model:
    w_model = predict_weights(joblib.load(DATA_DIR / f"{a.model}.joblib"), X[rows])


def mv(mu, S):
    """markowitz weights for a batch: mu (n, N), S (n, N, N)"""
    sol = np.linalg.solve(S, np.stack([mu, np.ones_like(mu)], axis=2))
    A, B = sol[..., 0], sol[..., 1]
    lam = (A.sum(1) - GAMMA) / B.sum(1)
    return (A - lam[:, None] * B) / GAMMA


def ce(w, mu, S):
    return np.einsum("ij,ij->i", w, mu) - (GAMMA / 2) * np.einsum("ij,ijk,ik->i", w, S, w)


names = ["markowitz", "true risk, meas. means", "true means, meas. risk",
         "true risk, beta only", "BAYES FLOOR", "even split"]
if w_model is not None:
    names.insert(-1, f"model ({a.model})")
loss = {k: [] for k in names}

chunk = 20_000
for s in range(0, len(rows), chunk):
    r = rows[s:s + chunk]
    m = market_id[r]
    mu, Sig, beta, w_star = mu_all[m], Sigma_all[m], beta_all[m], y[r]
    x = X[r]
    T = x[:, -1]

    # measured mean and covariance, rebuilt from the features
    mu_hat, vol, cflat = x[:, :N], x[:, N:2 * N], x[:, 2 * N:2 * N + len(iu[0])]
    C = np.repeat(np.eye(N)[None], len(x), axis=0)
    C[:, iu[0], iu[1]] = cflat
    C[:, iu[1], iu[0]] = cflat
    S_hat = C * vol[:, :, None] * vol[:, None, :]

    prior = beta * PREMIUM
    # alpha_hat = tau^2 (tau^2 I + Sigma/T)^-1 (mu_hat - prior)
    M = TAU ** 2 * np.eye(N)[None] + Sig / T[:, None, None]
    alpha_hat = TAU ** 2 * np.linalg.solve(M, (mu_hat - prior)[..., None])[..., 0]

    best = ce(w_star, mu, Sig)
    ws = {
        "markowitz": mv(mu_hat, S_hat),
        "true risk, meas. means": mv(mu_hat, Sig),
        "true means, meas. risk": mv(mu, S_hat),
        "true risk, beta only": mv(prior, Sig),
        "BAYES FLOOR": mv(prior + alpha_hat, Sig),
        "even split": np.full_like(w_star, 1.0 / N),
    }
    if w_model is not None:
        ws[f"model ({a.model})"] = w_model[s:s + chunk]
    for k, w in ws.items():
        loss[k].append(best - ce(w, mu, Sig))

loss = {k: np.concatenate(v) * 12 for k, v in loss.items()}   # per year
years = X[rows, -1] / 12

# ---------------------------------------------------------------- ladder
print(f"\n{'portfolio':>32} {'mean %/yr':>10} {'median':>8}")
print("-" * 52)
for k in names:
    print(f"{k:>32} {loss[k].mean():>10.3%} {np.median(loss[k]):>8.3%}")

floor, even = loss["BAYES FLOOR"].mean(), loss["even split"].mean()
print(f"\nthe floor: no method using only the history can average below {floor:.3%} per year")
print(f"room between even split and the floor: {even - floor:.3%} per year")
if w_model is not None:
    mdl = loss[f"model ({a.model})"].mean()
    print(f"the model covers {(even - mdl) / (even - floor):.1%} of that room "
          f"and is {mdl - floor:.3%} per year above the floor")

# ---------------------------------------------------------------- by history length
print(f"\nby years of history (mean % per year)")
cols = ["markowitz", "true risk, meas. means", "true means, meas. risk", "BAYES FLOOR"]
if w_model is not None:
    cols.append(f"model ({a.model})")
cols.append("even split")
short = {"markowitz": "markowitz", "true risk, meas. means": "noisy means", "true means, meas. risk": "noisy risk",
         "BAYES FLOOR": "floor", "even split": "even"}
print(f"{'years':>8} " + " ".join(f"{short.get(c, 'model'):>11}" for c in cols)
      + (f" {'covered':>8}" if w_model is not None else ""))
for lo, hi in [(5, 10), (10, 20), (20, 35), (35, 50.1)]:
    s = (years >= lo) & (years < hi)
    line = f"{lo:>3}-{hi:<4.0f} " + " ".join(f"{loss[c][s].mean():>11.2%}" for c in cols)
    if w_model is not None:
        f, e, mm = loss["BAYES FLOOR"][s].mean(), loss["even split"][s].mean(), loss[f"model ({a.model})"][s].mean()
        line += f" {(e - mm) / (e - f):>8.1%}"
    print(line)

print(f"\nSUMMARY floor  data={a.data}  floor={floor:.3%}  even={even:.3%}  "
      f"noisy means={loss['true risk, meas. means'].mean():.2%}  "
      f"noisy risk={loss['true means, meas. risk'].mean():.2%}  markowitz={loss['markowitz'].mean():.2%}"
      + (f"  model={loss[f'model ({a.model})'].mean():.3%}  covered={(even - mdl) / (even - floor):.1%}"
         if w_model is not None else ""))
