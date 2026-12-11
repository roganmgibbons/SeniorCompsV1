# exp08: error bars. every result so far is ONE training run (random_state=0).
# this retrains the same network with different seeds to see how much the
# headline number moves by luck alone.
#
#   default        : seed changes the network's starting weights and its
#                    early-stopping validation slice, test markets stay fixed
#   --vary-split   : seed ALSO changes which 20,000 markets are the test set
#
# nothing is saved, data/model_100k.joblib is untouched.
#
# usage:  python -m experiments.exp08_seeds
#         python -m experiments.exp08_seeds --vary-split
#         python -m experiments.exp08_seeds --data train_100k_h10.npz --hidden 512 256 --seeds 0 1 2

import argparse
import time

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from experiments.common import DATA_DIR, test_split, predict_weights, ce_losses

p = argparse.ArgumentParser()
p.add_argument("--data", default="train.npz")
p.add_argument("--alpha", type=float, default=1e-1)
p.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--vary-split", action="store_true")
a = p.parse_args()

d = np.load(DATA_DIR / a.data)
X, y, market_id = d["X"], d["y"], d["market_id"]
print(f"{a.data}: {len(X):,} rows, hidden={tuple(a.hidden)}, alpha={a.alpha}, "
      f"seeds={a.seeds}, vary split={a.vary_split}")

rows = []
for seed in a.seeds:
    is_train = test_split(market_id, split_seed=seed if a.vary_split else 0)
    scaler = StandardScaler().fit(X[is_train])
    model = MLPRegressor(hidden_layer_sizes=tuple(a.hidden), alpha=a.alpha, max_iter=500,
                         early_stopping=True, random_state=seed)
    t0 = time.perf_counter()
    model.fit(scaler.transform(X[is_train]), y[is_train])
    secs = time.perf_counter() - t0

    test_rows = np.where(~is_train)[0]
    w = predict_weights({"model": model, "scaler": scaler}, X[test_rows])
    L = ce_losses(test_rows, w, d)
    mdl, ev, mk = (L[k].mean() * 12 for k in ("model", "even split", "markowitz"))
    win = (L["model"] < L["even split"]).mean()
    r2 = model.score(scaler.transform(X[test_rows]), y[test_rows])
    rows.append((seed, model.n_iter_, secs, r2, mdl, ev, mk, win))
    print(f"  seed {seed}: iters={model.n_iter_:>3}  {secs:>4.0f}s  r2={r2:.3f}  "
          f"model={mdl:.3%}  even={ev:.3%}  markowitz={mk:.2%}  win rate={win:.1%}")

t = np.array(rows)
print(f"\n{'':>10} {'mean':>8} {'sd':>8} {'min':>8} {'max':>8}")
for col, name, fmt in [(3, "r2 test", "{:>8.3f}"), (4, "model", "{:>8.3%}"),
                       (5, "even", "{:>8.3%}"), (7, "win rate", "{:>8.1%}")]:
    v = t[:, col]
    print(f"{name:>10} " + " ".join(fmt.format(x) for x in (v.mean(), v.std(ddof=1), v.min(), v.max())))

sd = t[:, 4].std(ddof=1)
print(f"\nheadline: model loses {t[:, 4].mean():.3%} +/- {sd:.3%} per year "
      f"(mean +/- sd over {len(t)} seeds)")
print(f"rule of thumb: two settings that differ by less than ~{2 * sd:.3%} are a tie")
print(f"\nSUMMARY seeds  data={a.data}  hidden={tuple(a.hidden)}  vary_split={a.vary_split}  "
      f"model={t[:, 4].mean():.3%}+/-{sd:.3%}  win rate={t[:, 7].mean():.1%}+/-{t[:, 7].std(ddof=1):.1%}")
