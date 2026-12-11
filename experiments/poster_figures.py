# poster figure: where the machine lines up in the simulation
#
# numbers are copied from the logs (no recomputation), see PROGRESS.md "CURRENT HEADLINE RESULTS":
#   markowitz, even split, bayes floor : real/results/exp09_floor_1M.txt
#   final model (3 seeds)              : real/results/log_ce_h10_formula*.txt
#   first model (sklearn, 5 seeds)     : real/results/exp08_seeds.txt
#
# saves figures/poster_ladder.png (300 dpi) and .pdf (vector, best for printing)
#
# usage:  python -m experiments.poster_figures

from pathlib import Path

import logging

import matplotlib.pyplot as plt

# same font as the Keynote poster template; falls back quietly if a font is missing
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Avenir Next", "Avenir", "Helvetica Neue", "Arial", "DejaVu Sans"]

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

MARKOWITZ = 41.30
EVEN = 5.077
FIRST_MODEL = 3.383
FINAL_MODEL = 2.955
FLOOR = 2.659

rows = [  # label, value, kind
    ("Markowitz formula", MARKOWITZ, "other"),
    ("Even split (1/N)", EVEN, "other"),
    ("First model", FIRST_MODEL, "model_old"),
    ("Final model", FINAL_MODEL, "model"),
    ("Best possible\n(Bayes floor)", FLOOR, "floor"),
]

VIOLET, VIOLET_LIGHT = "#4a3aa7", "#b7aee6"
GRAY, INK, MUTED, GRID = "#a3a29d", "#0b0b0b", "#52514e", "#dcdcd8"
XMAX = 6.0                                   # markowitz runs off the chart

plt.rcParams["font.size"] = 18
fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor("white")

for i, (label, v, kind) in enumerate(rows):
    y = len(rows) - 1 - i
    color = {"other": GRAY, "model_old": VIOLET_LIGHT, "model": VIOLET, "floor": "white"}[kind]
    width = min(v, XMAX)
    ax.barh(y, width, height=0.62, color=color, edgecolor=INK if kind == "floor" else "none",
            hatch="//" if kind == "floor" else None, linewidth=1.2 if kind == "floor" else 0)
    text = f"{v:.1f}% per year  (off the chart)" if v > XMAX else f"{v:.2f}%"
    if v > XMAX:
        ax.text(XMAX - 0.08, y, text, va="center", ha="right", color="white", fontsize=18, fontweight="bold")
        # zig-zag break marker at the end of the truncated bar
        ax.plot([XMAX - 0.02, XMAX + 0.06, XMAX - 0.02], [y - 0.31, y, y + 0.31], color="white", lw=4,
                clip_on=False)
    else:
        ax.text(width + 0.08, y, text, va="center", ha="left", color=INK, fontsize=19,
                fontweight="bold" if kind == "model" else "normal")

ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=19, color=INK)
ax.set_xlim(0, XMAX)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("return given up vs. the perfect portfolio (lower is better)", fontsize=17, color=MUTED,
              labelpad=10)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED, labelsize=15)
ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")

# callout: how much of the achievable gain the final model captures
covered = (EVEN - FINAL_MODEL) / (EVEN - FLOOR)
y_even, y_model = 3, 1
ax.annotate("", xy=(FINAL_MODEL, y_model + 0.36), xytext=(EVEN, y_model + 0.36),
            arrowprops=dict(arrowstyle="->", color=VIOLET, lw=2.5))
ax.text(XMAX - 0.05, 0.92, f"captures {covered:.0%} of the\npossible improvement",
        color=VIOLET, fontsize=17, fontweight="bold", ha="right", va="center")

fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"poster_ladder.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / 'poster_ladder.png'} and .pdf  (covered = {covered:.1%})")


# ---------------------------------------------------------------- figure 2: data flow for the methods box
# tall and narrow so it fits under the methods text. violet = hidden truth, blue = what the model sees.
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE = "#2a78d6", "#eb6834"
fig, ax = plt.subplots(figsize=(8, 8.6))
fig.patch.set_facecolor("white")
ax.set_xlim(0, 10)
ax.set_ylim(0, 10.9)
ax.axis("off")


def box(x0, y0, w, h, color, title, sub, fill="white"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                lw=3, edgecolor=color, facecolor=fill))
    top = y0 + h - 0.25
    ax.text(x0 + 0.3, top, title, fontsize=22, fontweight="bold", color=INK, va="top", linespacing=1.1)
    ax.text(x0 + 0.3, top - 0.6 * (title.count("\n") + 1) - 0.05, sub, fontsize=18.5, color=MUTED,
            va="top", linespacing=1.3)


def arrow(x0, y0, x1, y1, color=INK, dashed=False, lw=2.6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=22,
                                linestyle=(0, (5, 3)) if dashed else "-"))


W = 6.5                                                    # main column width
LIGHT_V, LIGHT_B = "#f3f1fb", "#f1f6fd"
box(0, 8.95, W, 1.9, VIOLET, "1  Simulate a market", "random risks + hidden bonuses\n× 100,000 markets", LIGHT_V)
box(7.1, 8.95, 2.9, 1.9, VIOLET, "Perfect\nportfolio", "answer key", LIGHT_V)
box(0, 7.0, W, 1.35, BLUE, "2  Draw a history", "5–50 years of returns", LIGHT_B)
box(0, 4.5, W, 1.9, BLUE, "3  Summarize", "averages, risks, correlations\n+ the formula's answer", LIGHT_B)
box(0, 2.4, W, 1.35, BLUE, "4  Neural network", "→ 25 portfolio weights", LIGHT_B)
ax.add_patch(FancyBboxPatch((0, 0), 10, 1.2, boxstyle="round,pad=0,rounding_size=0.18",
                            lw=3, edgecolor=ORANGE, facecolor="white"))
ax.text(0.3, 0.6, "5  Score", fontsize=22, fontweight="bold", color=INK, va="center")
ax.text(2.6, 0.6, "return lost vs. the perfect portfolio", fontsize=18.5, color=MUTED, va="center")

for y_top, y_bot in [(8.95, 8.35), (7.0, 6.4), (4.5, 3.75), (2.4, 1.2)]:
    arrow(W / 2, y_top, W / 2, y_bot)
arrow(W, 9.9, 7.1, 9.9, color=VIOLET)                      # market -> perfect portfolio
arrow(8.55, 8.95, 8.55, 1.2, color=VIOLET, dashed=True)    # answer key -> score
arrow(8.55, 3.075, W, 3.075, color=VIOLET, dashed=True)    # answer key -> training
ax.text(8.7, 5.6, "hidden from\nthe model", fontsize=18, color=VIOLET, fontweight="bold", va="center")
ax.text(W + 0.15, 3.25, "trains", fontsize=17, color=VIOLET, fontweight="bold", va="bottom")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"poster_flow.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / 'poster_flow.png'} and .pdf")
# appended to experiments/poster_figures.py


# ---------------------------------------------------------------- figure 3: simple x/y version for the poster
# model vs even split by years of history. numbers from real/results/exp09_floor_1M.txt
# (final model, 200,000 test histories, 4 history-length groups)
YEARS = [7.5, 15, 27.5, 42.5]                 # middle of 5-10, 10-20, 20-35, 35-50 years
MODEL_BY_YEARS = [3.73, 3.26, 2.87, 2.57]
EVEN_BY_YEARS = [5.08, 5.10, 5.07, 5.07]
MARKOWITZ_BY_YEARS = [182.28, 47.80, 20.01, 11.52]

GRAY_LINE = "#8a8984"
fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor("white")
ax.plot(YEARS, EVEN_BY_YEARS, color=GRAY_LINE, lw=3.5, marker="o", ms=11, mec="white", mew=2)
ax.plot(YEARS, MODEL_BY_YEARS, color=VIOLET, lw=4, marker="o", ms=12, mec="white", mew=2)
ax.fill_between(YEARS, MODEL_BY_YEARS, EVEN_BY_YEARS, color=VIOLET, alpha=0.08, lw=0)

# direct labels instead of a legend
ax.text(43.5, 5.32, "Even split (1/N)", color=GRAY_LINE, fontsize=20, fontweight="bold", ha="right")
ax.text(43.5, 2.12, "Machine learning model", color=VIOLET, fontsize=20, fontweight="bold", ha="right")
for x, v in zip(YEARS, MODEL_BY_YEARS):
    ax.text(x, v + 0.2, f"{v:.1f}%", color=VIOLET, fontsize=17, ha="center", va="bottom", fontweight="bold")
ax.text(26, 4.15, "return saved by\nusing the model", color=VIOLET, fontsize=16, ha="center", va="center",
        alpha=0.9)

# markowitz is far above the chart: say so instead of squashing everything
ax.text(7.0, 7.3, f"Markowitz formula: {MARKOWITZ_BY_YEARS[0]:.0f}% with 5–10 years, "
        f"{MARKOWITZ_BY_YEARS[-1]:.0f}% with 35–50 years (far above this chart)",
        color=MUTED, fontsize=15.5, ha="left", va="center", style="italic")

ax.set_xlim(4, 46)
ax.set_ylim(0, 7.8)
ax.set_xticks([5, 10, 15, 20, 25, 30, 35, 40, 45])
ax.set_xlabel("years of past data the strategy gets to see", fontsize=18, color=MUTED, labelpad=10)
ax.set_ylabel("return given up per year\n(lower is better)", fontsize=18, color=MUTED, labelpad=10)
ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=16)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"poster_simple.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / 'poster_simple.png'} and .pdf")


# ---------------------------------------------------------------- figure 4: real stocks, honest version
# sharpe ratio minus even split's, with 95% intervals (paired 12-month block bootstrap, 10,000 draws)
# numbers from real/results/sharpe_ci_ce_h10_formula.txt and sharpe_ci_100k.txt
# 25 real stocks, 10-year lookback, Jan 2002 - Oct 2026 (298 months)
REAL = [  # label, point, low, high, color
    ("First model\n(can short)", -0.30, -0.58, -0.02, VIOLET_LIGHT),
    ("Final model\n(can short)", -0.16, -0.44, 0.10, VIOLET),
    ("Final model\n(no shorting)", -0.08, -0.22, 0.06, VIOLET),
    ("Min-variance\n(textbook fix)", -0.06, -0.26, 0.12, GRAY_LINE),
]
fig, ax = plt.subplots(figsize=(13, 6.6))
fig.patch.set_facecolor("white")
ax.axvspan(-0.7, 0, color="#f6f5f2", lw=0)
ax.axvline(0, color=INK, lw=2)
for i, (label, pt, lo, hi, c) in enumerate(REAL):
    y = len(REAL) - 1 - i
    ax.plot([lo, hi], [y, y], color=c, lw=5, solid_capstyle="round")
    ax.plot(pt, y, "o", color=c, ms=17, mec="white", mew=2.5)
    ax.text(max(hi, 0) + 0.03, y, f"{pt:+.2f}", va="center", ha="left", fontsize=17, color=INK)
ax.set_yticks(range(len(REAL)))
ax.set_yticklabels([r[0] for r in REAL][::-1], fontsize=18, color=INK)
ax.set_xlim(-0.7, 0.35)
ax.set_ylim(-0.7, len(REAL) - 0.2)
ax.text(0.015, len(REAL) - 0.45, "better than\neven split →", fontsize=15.5, color=MUTED, va="center")
ax.text(-0.015, len(REAL) - 0.45, "← worse than\neven split", fontsize=15.5, color=MUTED, va="center", ha="right")
ax.set_xlabel("Sharpe ratio minus even split's (dot = measured, line = 95% range)", fontsize=17,
              color=MUTED, labelpad=10)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED, labelsize=15)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"poster_real.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / 'poster_real.png'} and .pdf")


# ---------------------------------------------------------------- figure 5: WIDE data flow for the top of the center column
# same content as figure 2, laid out left to right
fig, ax = plt.subplots(figsize=(20, 6.6))
fig.patch.set_facecolor("white")
ax.set_xlim(0, 30)
ax.set_ylim(0, 9.4)
ax.axis("off")

BW, GAP, BH = 5.2, 1.0, 3.6                     # box width, gap, height


def wbox(i, color, fill, title, sub):
    x0 = i * (BW + GAP)
    ax.add_patch(FancyBboxPatch((x0, 0), BW, BH, boxstyle="round,pad=0,rounding_size=0.25",
                                lw=3.5, edgecolor=color, facecolor=fill))
    ax.text(x0 + 0.35, BH - 0.35, title, fontsize=25, fontweight="bold", color=INK, va="top")
    ax.text(x0 + 0.35, BH - 1.45, sub, fontsize=19.5, color=MUTED, va="top", linespacing=1.3)
    return x0


steps = [
    (VIOLET, LIGHT_V, "1  Simulate", "a market: random\nrisks + hidden\nbonuses (×100,000)"),
    (BLUE, LIGHT_B, "2  History", "draw 5–50 years of\nmonthly returns"),
    (BLUE, LIGHT_B, "3  Summarize", "averages, risks,\ncorrelations + the\nformula's answer"),
    (BLUE, LIGHT_B, "4  Network", "neural network\n→ 25 portfolio\nweights"),
    (ORANGE, "white", "5  Score", "return lost vs. the\nperfect portfolio"),
]
xs = [wbox(i, *s) for i, s in enumerate(steps)]
for i in range(4):
    arrow(xs[i] + BW, BH / 2, xs[i + 1], BH / 2, lw=3)

# the answer key, above steps 4-5, hidden from the model
px0, px1, py0, py1 = xs[3], xs[4] + BW, 6.0, 9.3
ax.add_patch(FancyBboxPatch((px0, py0), px1 - px0, py1 - py0, boxstyle="round,pad=0,rounding_size=0.25",
                            lw=3.5, edgecolor=VIOLET, facecolor=LIGHT_V))
ax.text(px0 + 0.35, py1 - 0.35, "Perfect portfolio", fontsize=25, fontweight="bold", color=INK, va="top")
ax.text(px0 + 0.35, py1 - 1.45, "the answer key: known only because\nthe market is simulated, hidden from the model",
        fontsize=19.5, color=MUTED, va="top", linespacing=1.3)

# market -> answer key (up from step 1, across to the box)
mx = xs[0] + BW / 2
ax.plot([mx, mx], [BH, 7.65], color=VIOLET, lw=3, solid_capstyle="round")
arrow(mx, 7.65, px0, 7.65, color=VIOLET, lw=3)
ax.text((mx + px0) / 2, 7.9, "the true market gives the perfect answer", fontsize=18, color=VIOLET,
        ha="center", va="bottom", fontweight="bold")

# answer key -> training (step 4) and -> scoring (step 5)
for x, label in [(xs[3] + BW / 2, "trains"), (xs[4] + BW / 2, "scores")]:
    arrow(x, py0, x, BH, color=VIOLET, dashed=True, lw=3)
    ax.text(x + 0.2, (py0 + BH) / 2, label, fontsize=18, color=VIOLET, fontweight="bold", va="center")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"poster_flow_wide.{ext}", dpi=300, facecolor="white")
print(f"saved {FIG_DIR / 'poster_flow_wide.png'} and .pdf")
