# exp07: crisis stress test
#
# stress.npz holds 2,000 crisis markets (x 3 histories) the model never saw:
#   market vol 25-45% (normal 10-30%), stock-specific vol 8-18% (normal 12-45%),
#   so stocks move together much more, and the oracle may use up to 8x leverage
#   (normal training data stops at 4x).
# question: does the model still beat even split and markowitz when the world
# looks different from everything it trained on?
#
# usage:  python -m experiments.exp07_stress
#         python -m experiments.exp07_stress --model model_big_512_256

import argparse

import joblib
import numpy as np

from experiments.common import DATA_DIR, test_split, predict_weights, ce_losses

p = argparse.ArgumentParser()
p.add_argument("--model", default="model_100k")
p.add_argument("--normal", default="train.npz", help="normal data, for the side-by-side")
p.add_argument("--stress", default="stress.npz")
a = p.parse_args()

bundle = joblib.load(DATA_DIR / f"{a.model}.joblib")
N = 25
iu = np.triu_indices(N, k=1)
n_corr = len(iu[0])


def avg_corr(X):
    # features are [25 means, 25 vols, 300 correlations, months]
    return X[:, 2 * N: 2 * N + n_corr].mean(axis=1)


results = {}
for label, fname, only_test in [("normal test", a.normal, True), ("crisis", a.stress, False)]:
    d = np.load(DATA_DIR / fname)
    X = d["X"]
    rows = np.where(~test_split(d["market_id"]))[0] if only_test else np.arange(len(X))
    w = predict_weights(bundle, X[rows])
    L = ce_losses(rows, w, d)
    gross = np.abs(d["y"][rows]).sum(axis=1)
    results[label] = dict(L=L, gross=gross, corr=avg_corr(X[rows]), w=w)
    print(f"{label}: {len(rows):,} histories from {fname}")

# ---------------------------------------------------------------- how different is a crisis?
print(f"\n{'':>22} {'normal test':>12} {'crisis':>12}")
for name, f in [("avg measured corr", lambda r: np.median(r["corr"])),
                ("oracle leverage (med)", lambda r: np.median(r["gross"])),
                ("model leverage (med)", lambda r: np.median(np.abs(r["w"]).sum(axis=1)))]:
    print(f"{name:>22} {f(results['normal test']):>12.2f} {f(results['crisis']):>12.2f}")
hi_corr = np.percentile(results["normal test"]["corr"], 99)
print(f"crisis histories with avg correlation above the normal 99th percentile "
      f"({hi_corr:.2f}): {(results['crisis']['corr'] > hi_corr).mean():.1%}")

# ---------------------------------------------------------------- main table
print(f"\n{'':>12} {'model':>8} {'markowitz':>10} {'even':>8} {'win rate':>9} {'gap closed':>11}")
print("-" * 62)
for label, r in results.items():
    L = r["L"]
    mdl, mk, ev = (L[k].mean() * 12 for k in ("model", "markowitz", "even split"))
    win = (L["model"] < L["even split"]).mean()
    print(f"{label:>12} {mdl:>8.2%} {mk:>10.2%} {ev:>8.2%} {win:>9.1%} {1 - mdl / ev:>11.1%}")

# medians too: a few disasters can drag a mean around
print(f"\nmedian loss per year")
for label, r in results.items():
    print(f"{label:>12} " + "  ".join(f"{k}={np.median(v) * 12:.2%}" for k, v in r["L"].items()))

# ---------------------------------------------------------------- inside vs outside training range
r = results["crisis"]
print(f"\ncrisis split by oracle leverage (training data only went up to 4x)")
for lo, hi, tag in [(0, 4, "inside  (<=4x)"), (4, np.inf, "outside (4-8x)")]:
    sel = (r["gross"] > lo) & (r["gross"] <= hi)
    if sel.sum() == 0:
        continue
    L = r["L"]
    print(f"  {tag} {sel.sum():>5,} rows  " + "  ".join(
        f"{k}={L[k][sel].mean() * 12:.2%}" for k in L)
        + f"  win rate={(L['model'][sel] < L['even split'][sel]).mean():.1%}")

L = results["crisis"]["L"]
print(f"\nSUMMARY stress  model={a.model}  model={L['model'].mean() * 12:.2%}  "
      f"even={L['even split'].mean() * 12:.2%}  markowitz={L['markowitz'].mean() * 12:.2%}  "
      f"win rate={(L['model'] < L['even split']).mean():.1%}")
