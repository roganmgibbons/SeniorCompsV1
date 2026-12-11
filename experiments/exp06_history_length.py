# exp06: does the model's advantage depend on how much history it gets?
#
# every test history is randomly 5 to 50 years long (the last feature, X[:, -1],
# is the number of months). this splits the held-out test set into 5-year
# buckets and scores model / markowitz / even split in each one.
#
# no training, it reuses a saved model.
#
# usage:  python -m experiments.exp06_history_length
#         python -m experiments.exp06_history_length --model model_big_512_256 --data train_100k_h10.npz

import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import DATA_DIR, FIG_DIR, test_split, predict_weights, ce_losses

p = argparse.ArgumentParser()
p.add_argument("--data", default="train.npz")
p.add_argument("--model", default="model_100k")
a = p.parse_args()

d = np.load(DATA_DIR / a.data)
X, market_id = d["X"], d["market_id"]
bundle = joblib.load(DATA_DIR / f"{a.model}.joblib")

test_rows = np.where(~test_split(market_id))[0]
w_model = predict_weights(bundle, X[test_rows])
losses = ce_losses(test_rows, w_model, d)
years = X[test_rows, -1] / 12
print(f"{a.data} / {a.model}: {len(test_rows):,} test histories, "
      f"{years.min():.0f} to {years.max():.0f} years long")

# sanity check: same overall numbers as the train.py SUMMARY line
print("overall (should match train.py): " + "  ".join(
    f"{k}={v.mean() * 12:.2%}" for k, v in losses.items()))

# ---------------------------------------------------------------- buckets
edges = np.arange(5, 55, 5)                 # 5-10, 10-15, ..., 45-50 years
print(f"\n{'years':>8} {'rows':>7} {'model':>8} {'markowitz':>10} {'even':>8} "
      f"{'win rate':>9} {'gap closed':>11}")
print("-" * 68)

table = []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (years >= lo) & ((years < hi) if hi < edges[-1] else (years <= hi))
    mdl, mk, ev = (losses[k][sel].mean() * 12 for k in ("model", "markowitz", "even split"))
    win = (losses["model"][sel] < losses["even split"][sel]).mean()
    # how much of even split's loss the model removes (0% = no better, 100% = perfect)
    closed = 1 - mdl / ev
    table.append((lo, hi, sel.sum(), mdl, mk, ev, win, closed))
    print(f"{lo:>3}-{hi:<4} {sel.sum():>7,} {mdl:>8.2%} {mk:>10.2%} {ev:>8.2%} "
          f"{win:>9.1%} {closed:>11.1%}")

t = np.array(table)
print(f"\nmodel loss, shortest vs longest bucket: {t[0, 3]:.2%} -> {t[-1, 3]:.2%} per year")
print(f"markowitz loss, shortest vs longest:    {t[0, 4]:.2%} -> {t[-1, 4]:.2%} per year")
print("even split uses no data, so its row-to-row changes are just different markets (noise)")

# ---------------------------------------------------------------- plot
centers = (t[:, 0] + t[:, 1]) / 2
BLUE, ORANGE, VIOLET = "#2a78d6", "#eb6834", "#4a3aa7"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dcdcd8"

fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
for col, name, c in [(3, "model", VIOLET), (4, "markowitz", ORANGE), (5, "even split", BLUE)]:
    ax.plot(centers, t[:, col] * 100, color=c, lw=2.4, marker="o", ms=7,
            mec="white", mew=1.5, label=name)
ax.set_yscale("log")
ax.set_xlabel("years of history the strategy gets", fontsize=12, color=MUTED, labelpad=9)
ax.set_ylabel("return given up, % per year (log scale)", fontsize=12, color=MUTED, labelpad=9)
ax.set_title(f"more history helps markowitz most ({a.model})",
             fontsize=14.5, color=INK, fontweight="bold", loc="left", pad=16)
ax.grid(color=GRID, lw=0.8, which="both"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=11)
ax.legend(frameon=False, fontsize=11)
fig.tight_layout()
out = FIG_DIR / f"loss_by_history_{a.model}.png"
fig.savefig(out, facecolor="white")
print(f"\nsaved {out}")
plt.show()
