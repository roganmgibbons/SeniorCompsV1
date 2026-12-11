# trains the model on the score it is graded on (ce loss) instead of squared weight error
#
# train.py (sklearn) minimizes   mean (w_hat - w*)^2         every weight mistake costs the same
# this script minimizes          (gamma/2) d' Sigma d,  d = w_hat - w*
# which is EXACTLY the ce loss (the weights sum to 1, so the mu term cancels).
# a mistake on a volatile stock that moves with the rest costs more than one on a calm stock.
# Sigma is the TRUE covariance, used only to score the training answers, never as an input,
# so the model still only sees the 351 numbers from the history.
#
# --loss mse runs the same pytorch pipeline with squared error, the fair control:
# same network, data, split, optimizer, stopping rule; only the loss differs.
#
# also fixes a known issue: early stopping now validates on held-out MARKETS (10% of the
# training markets), not random rows of markets the model also trains on.
#
# usage:  python -u -m ml.train_ce --loss mse --tag torch_mse
#         python -u -m ml.train_ce --loss ce  --tag ce
#         python -u -m ml.train_ce --loss ce  --hidden 512 256 --tag ce_512
#         python -u -m ml.train_ce --loss ce  --extra formula --tag ce_formula   (experiment 6)

import argparse
import time

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from experiments.common import DATA_DIR, test_split, ce_losses
from ml.torch_model import WeightNet, TorchPredictor, FormulaFeatures
from src.metrics import GAMMA

p = argparse.ArgumentParser()
p.add_argument("--data", default="train.npz")
p.add_argument("--loss", choices=["ce", "mse"], default="ce")
p.add_argument("--tag", default=None)
p.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
p.add_argument("--wd", type=float, default=1e-5, help="weight decay (L2 penalty), like sklearn alpha")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--epochs", type=int, default=300, help="maximum, early stopping usually ends sooner")
p.add_argument("--patience", type=int, default=15, help="epochs without improvement before stopping")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--extra", choices=["none", "formula"], default="none",
               help="formula: also give the model the markowitz + min-variance weights (experiment 6)")
a = p.parse_args()

TAG = a.tag or f"{a.loss}"
MODEL_FILE = DATA_DIR / f"model_{TAG}.joblib"
torch.manual_seed(a.seed)
torch.set_num_threads(max(1, torch.get_num_threads()))

# ---------------------------------------------------------------- load + split
d = np.load(DATA_DIR / a.data)
X, y, market_id = d["X"], d["y"], d["market_id"]
Sigma_all = d["market_Sigma"]
N = y.shape[1]

is_train = test_split(market_id)                      # same test markets as train.py
train_markets = np.unique(market_id[is_train])
rng = np.random.default_rng(a.seed + 1)
val_markets = rng.choice(train_markets, size=len(train_markets) // 10, replace=False)
is_val = np.isin(market_id, val_markets)
fit_rows = np.where(is_train & ~is_val)[0]
val_rows = np.where(is_val)[0]
test_rows = np.where(~is_train)[0]
print(f"{a.data}: extra={a.extra}  fit {len(fit_rows):,} rows / validation {len(val_rows):,} / test {len(test_rows):,}  "
      f"(split by market)  loss={a.loss}  hidden={tuple(a.hidden)}  wd={a.wd}  lr={a.lr}", flush=True)

# scaler fit on the fitting rows only (sklearn object, so the real-data scripts can use it)
scaler = (FormulaFeatures(N) if a.extra == "formula" else StandardScaler()).fit(X[fit_rows])


def tensors(rows):
    return (torch.tensor(scaler.transform(X[rows]), dtype=torch.float32),
            torch.tensor(y[rows], dtype=torch.float32),
            torch.tensor(market_id[rows], dtype=torch.long))


Xf, yf, mf = tensors(fit_rows)
Xv, yv, mv = tensors(val_rows)
Sigma = torch.tensor(Sigma_all, dtype=torch.float32)  # true covariances, indexed by market

TO_PCT_YEAR = 12 * 100                                 # monthly loss -> % per year


def ce_batch(w, w_star, m):
    dlt = w - w_star
    return (GAMMA / 2) * torch.einsum("bi,bij,bj->b", dlt, Sigma[m], dlt) * TO_PCT_YEAR


def loss_fn(w, w_star, m):
    if a.loss == "ce":
        return ce_batch(w, w_star, m).mean()
    return ((w - w_star) ** 2).mean()


# ---------------------------------------------------------------- train
net = WeightNet(Xf.shape[1], N, tuple(a.hidden))
print(f"model inputs: {Xf.shape[1]} numbers per history (extra={a.extra})", flush=True)
opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)

best, best_state, bad, start = np.inf, None, 0, time.perf_counter()
print(f"\n{'epoch':>5} {'train loss':>11} {'val ce %/yr':>12} {'val mse':>9} {'lr':>8} {'secs':>6}")
for epoch in range(1, a.epochs + 1):
    net.train()
    perm = torch.randperm(len(Xf))
    total = 0.0
    for i in range(0, len(perm), a.batch):
        b = perm[i:i + a.batch]
        loss = loss_fn(net(Xf[b]), yf[b], mf[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)

    net.eval()
    with torch.no_grad():
        wv = net(Xv)
        val_ce = ce_batch(wv, yv, mv).mean().item()
        val_mse = ((wv - yv) ** 2).mean().item()
    # both runs stop on validation ce loss, the number we are graded on
    sched.step(val_ce)
    lr = opt.param_groups[0]["lr"]
    print(f"{epoch:>5} {total / len(perm):>11.5f} {val_ce:>12.3f} {val_mse:>9.5f} {lr:>8.1e} "
          f"{time.perf_counter() - start:>6.0f}", flush=True)

    if val_ce < best - 1e-4:
        best, bad = val_ce, 0
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            print(f"no improvement for {a.patience} epochs, stopping", flush=True)
            break

net.load_state_dict(best_state)
secs = time.perf_counter() - start
print(f"\nbest validation ce loss {best:.3f}% per year, {epoch} epochs, {secs:.0f} seconds")

# ---------------------------------------------------------------- test (same scoring as train.py)
predictor = TorchPredictor(net, epoch, info=vars(a))
w_test = predictor.predict(scaler.transform(X[test_rows]))
L = ce_losses(test_rows, w_test, d)
mse_test = np.mean((w_test - y[test_rows]) ** 2)
win = (L["model"] < L["even split"]).mean()

print(f"\n{'strategy':>12} {'mean %/yr':>10} {'median %/yr':>12}")
for k, v in L.items():
    print(f"{k:>12} {v.mean() * 12:>10.2%} {np.median(v) * 12:>12.2%}")
print(f"\nweight mse on test: {mse_test:.5f}   (sklearn baseline: 0.01266)")
print(f"model beats even split in {win:.1%} of test histories")

years = X[test_rows, -1] / 12
print("\nby years of history:")
for lo, hi in [(5, 10), (10, 20), (20, 35), (35, 50.1)]:
    s = (years >= lo) & (years < hi)
    print(f"  {lo:>2}-{hi:<4.0f} model={L['model'][s].mean() * 12:.2%}  even={L['even split'][s].mean() * 12:.2%}  "
          f"win rate={(L['model'][s] < L['even split'][s]).mean():.1%}")

joblib.dump({"model": predictor, "scaler": scaler}, MODEL_FILE)
print(f"\nsaved {MODEL_FILE}")

print(f"\nSUMMARY torch  data={a.data}  tag={TAG}  loss={a.loss}  extra={a.extra}  hidden={tuple(a.hidden)}  wd={a.wd}  "
      f"lr={a.lr}  epochs={epoch}  secs={secs:.0f}  mse test={mse_test:.5f}  "
      f"model={L['model'].mean() * 12:.3%}  even={L['even split'].mean() * 12:.3%}  "
      f"markowitz={L['markowitz'].mean() * 12:.2%}  win rate={win:.1%}")
