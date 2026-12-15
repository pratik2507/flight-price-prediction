"""Charts used in the README.   Run after training:  python scripts/figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flightprice.data import load_fares  # noqa: E402

OUT = ROOT / "reports" / "figures"
RUST, BLUE, QUIET, INK, MUTED = "#b5482a", "#2f6f9f", "#d9c9c0", "#1f1e1a", "#6b675f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#cfcbc2", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})


def titled(ax, title, sub, y=1.04):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.text(0, y, sub, transform=ax.transAxes, color=MUTED, fontsize=9.5)


def model_comparison(m):
    rows = [("Route median (baseline)", "baseline_route_median"), ("Ridge regression", "ridge"), ("XGBoost, default", "xgboost_default"), ("XGBoost, tuned", "xgboost_tuned")][::-1]
    v = [m["results"][k]["mae"] for _, k in rows]
    fig, ax = plt.subplots(figsize=(9, 3.1))
    ax.barh([n for n, _ in rows], v, height=.6, color=[RUST] + [QUIET] * 3)
    for i, x in enumerate(v):
        ax.text(x + 50, i, f"₹{x:,}", va="center", fontsize=9.5)
    ax.set_xlim(0, 5200); ax.set_xticks([]); ax.spines[["bottom", "left"]].set_visible(False); ax.tick_params(left=False, labelcolor=INK)
    titled(ax, f"Tuned XGBoost cuts the average error by {100 * (1 - v[0] / v[-1]):.0f}%", f"Mean absolute error on {m['test_flights']} flights the model never saw. Lower is better.", 1.06)
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", facecolor="white"); plt.close(fig)


def booking_window(fares):
    e = fares[fares.cabin == "Economy"].groupby("days_left").price.median()
    fig, ax = plt.subplots(figsize=(9, 3.7))
    ax.plot(e.index, e.values, color=RUST, lw=2); ax.invert_xaxis(); ax.set_ylim(0, e.max() * 1.12)
    far, near = e.loc[30:].median(), e.loc[1:7].median()
    ax.axhline(far, color="#cfcbc2", lw=1, ls="--"); ax.text(49, far - 900, f"Typical fare 30+ days ahead: ₹{far:,.0f}", fontsize=9, color=MUTED)
    ax.annotate(f"Last week: ₹{near:,.0f}", (4, e.loc[4]), xytext=(24, e.max() * .97), fontsize=9.5, arrowprops=dict(arrowstyle="-", color="#cfcbc2"))
    ax.yaxis.set_major_formatter("₹{x:,.0f}"); ax.grid(axis="y", color="#eceae4", lw=.8); ax.set_axisbelow(True); ax.set_xlabel("Days before departure")
    titled(ax, "Economy fares start climbing about two weeks before departure", f"Median economy fare by days left, all routes. The last week costs {near / far:.1f}x the 30+ day fare.")
    fig.tight_layout(); fig.savefig(OUT / "booking_window.png", facecolor="white"); plt.close(fig)
    print("far", far, "near", near)


def actual_vs_predicted():
    t = pd.read_parquet(ROOT / "reports" / "test_predictions.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, (cabin, top) in zip(axes, (("Economy", 20_000), ("Business", 90_000))):
        g = t[t.cabin == cabin]
        ax.hexbin(g.price, g.predicted, gridsize=42, extent=(0, top, 0, top), cmap="OrRd", bins="log", mincnt=1, linewidths=0)
        ax.plot([0, top], [0, top], color=INK, lw=1); ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_title(cabin, loc="left", fontsize=10.5, color=MUTED)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(plt.MultipleLocator(top / 4 if top == 20_000 else 20_000)); axis.set_major_formatter(lambda x, _: f"₹{x / 1000:.0f}k")
        ax.set_xlabel("Actual fare")
    axes[0].set_ylabel("Predicted fare")
    fig.suptitle("Predictions track the actual fare, with more spread on expensive tickets", x=.012, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "actual_vs_predicted.png", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model_comparison(json.loads((ROOT / "models" / "metrics.json").read_text())); booking_window(load_fares()); actual_vs_predicted()
