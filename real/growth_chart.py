# poster figure: what $1 grew into on real stocks, 2002-2026, with the FINAL model
#
# same backtest as real/experiments.py "EXP 1-2": 25 real stocks, every month each strategy picks
# its weights from the previous 10 years of returns, holds them for one month, repeats.
#
# lines: even split, final model (no shorting), final model (can short), Ledoit-Wolf, and the Markowitz formula
# (can short), which loses everything, so it is drawn until it hits zero.
#
# saves figures/poster_growth.png (300 dpi) and .pdf
#
# usage:  python -m real.growth_chart
#         python -m real.growth_chart --model model_100k.joblib --out poster_growth_old   (old model)

import argparse
from pathlib import Path

import joblib
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.dataset import make_features
from src.estimate import sample_mean, sample_covariance
from sklearn.covariance import LedoitWolf

from src.optimize import mean_variance_weights

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, FIG_DIR = ROOT / "data", ROOT / "figures"

p = argparse.ArgumentParser()
p.add_argument("--model", default="model_ce_h10_formula.joblib")
p.add_argument("--lookback", type=int, default=120)
p.add_argument("--out", default="poster_growth")
a = p.parse_args()

prices = pd.read_csv(DATA_DIR / "real_prices.csv", index_col=0, parse_dates=True)
this_month = pd.Timestamp.today().to_period("M").to_timestamp()
prices = prices[prices.index < this_month]
returns = prices.pct_change().dropna()
R_all = returns.values
N = R_all.shape[1]
saved = joblib.load(DATA_DIR / a.model)
model, scaler = saved["model"], saved["scaler"]

rows = []
for t in range(a.lookback, len(R_all)):
    R = R_all[t - a.lookback:t]
    w = model.predict(scaler.transform([make_features(R)]))[0]
    w = w + (1 - w.sum()) / N
    w_lo = np.clip(w, 0, None)
    w_lo = w_lo / w_lo.sum()
    ws = {"even": np.full(N, 1 / N), "model_lo": w_lo, "model": w,
          "markowitz": mean_variance_weights(sample_mean(R), sample_covariance(R)),
          "ledoit": mean_variance_weights(sample_mean(R), LedoitWolf().fit(R).covariance_)}
    rows.append({k: v @ R_all[t] for k, v in ws.items()})
realized = pd.DataFrame(rows, index=returns.index[a.lookback:])

# start every line at $1 one month before the first decision
start = realized.index[0] - pd.offsets.MonthBegin(1)
wealth = (1 + realized).cumprod()
wealth.loc[start] = 1.0
wealth = wealth.sort_index()

# markowitz: stop the line once it has lost (essentially) everything
mk = wealth["markowitz"]
bust = mk[(mk <= 0.02) | (realized["markowitz"].reindex(mk.index) <= -1)].index
bust_date = bust[0] if len(bust) else None
if bust_date is not None:
    wealth.loc[wealth.index > bust_date, "markowitz"] = np.nan
    wealth.loc[bust_date, "markowitz"] = 0.03          # it went to zero or below; draw the end at the floor

for k in ["even", "model_lo", "model", "ledoit", "markowitz"]:
    last = wealth[k].dropna()
    if k == "markowitz" and bust_date is not None:
        print(f"{k:>10}: $1 -> $0 (lost everything by {bust_date:%b %Y})")
    else:
        print(f"{k:>10}: $1 -> ${last.iloc[-1]:.2f}")

# ---------------------------------------------------------------- plot
BLUE, VIOLET, VIOLET_LIGHT, ORANGE = "#2a78d6", "#4a3aa7", "#9d92d8", "#eb6834"
INK, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#dcdcd8", "#fbebe4"
plt.rcParams["font.size"] = 18
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Avenir Next", "Avenir", "Helvetica Neue", "Arial", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(15, 7.6))
fig.patch.set_facecolor("white")

for lo, hi, name in [("2007-10-01", "2009-03-01", "2008 financial crisis"), ("2020-02-01", "2020-04-01", "COVID crash")]:
    ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color=SHADE, lw=0)
    ax.text(pd.Timestamp(lo), 40, name, color="#b24a1f", fontsize=16, va="top")

lines = [("even", BLUE, 3.6, "Even split (1/25 each)"),
         ("model_lo", VIOLET, 3.6, "Model, long-only"),
         ("model", VIOLET_LIGHT, 3.0, "Model, shorts allowed"),
         ("ledoit", "#2e8b57", 2.6, "Ledoit-Wolf (textbook fix)"),
         ("markowitz", ORANGE, 3.0, "Markowitz formula")]
end = wealth.index[-1]
# end labels, pushed apart so they never overlap (spacing measured in powers of ten on the log axis)
ends = sorted([(wealth[k].dropna().values[-1], k) for k, *_ in lines if k != "markowitz"], reverse=True)
label_y, prev = {}, None
for v, k in ends:
    y = np.log10(v) if prev is None else min(np.log10(v), prev - 0.38)
    label_y[k], prev = 10 ** y, y
for k, c, lw, label in lines:
    s = wealth[k].dropna()
    ax.plot(s.index, s.values, color=c, lw=lw)
    if k == "markowitz":
        ax.plot(s.index[-1], s.values[-1], "X", color=c, ms=16, mec="white", mew=1.5)
        ax.text(s.index[-1] + pd.Timedelta(days=90), s.values[-1], f"{label}\nlost everything by {s.index[-1]:%Y}",
                color=c, fontsize=17, fontweight="bold", va="center")
    else:
        val = f"${s.values[-1]:.0f}" if s.values[-1] >= 1 else f"{s.values[-1] * 100:.0f}¢"
        ax.text(end + pd.Timedelta(days=60), label_y[k], f"{label}\n{val}",
                color=c, fontsize=17, fontweight="bold", va="center")
ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2004, 2027, 4)])
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))

ax.set_yscale("log")
ax.set_ylim(0.01, 60)
ax.set_yticks([0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20])
ax.yaxis.set_major_formatter(lambda y, _: f"${y:g}" if y >= 1 else f"{y * 100:.0f}¢")
ax.yaxis.set_minor_formatter(lambda y, _: "")
ax.set_xlim(wealth.index[0], end + pd.Timedelta(days=5 * 365))
ax.set_ylabel("value of $1 invested (log scale)", fontsize=17, color=MUTED, labelpad=10)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=16)
ax.tick_params(axis="y", which="minor", length=0)

fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"{a.out}.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / (a.out + '.png')} and .pdf")
