"""Fig. 1: Macro-F1 per year and quarterly accuracy of own vs. neighbors' previous ratings."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

from style import C, FULL, load, pts, save, setup


def per_year(d: dict, ax) -> None:
    t = d["teaser"]
    years = t["years"]
    graph = t["best_graph"]
    assert t["best_tabular_arm"] == ["TabPFN-lag+Dinf"] * len(years)
    ax.axvspan(2022.5, 2023.5, color=C["band"], lw=0, zorder=0)
    ax.text(2023, 83.2, "held out", ha="center", va="top", fontsize=6.5, color=C["muted"])
    series = [
        ("BRACE", t["brace"], C["brace"], "o", "-", 1.6, 4),
        ("Best pub. tabular", t["best_tabular"], C["tabular"], "^", "-", 1.1, 3),
        ("Best graph model", graph, C["graph"], "s", "-", 1.1, 2),
        ("Persistence", t["persistence"], C["ref"], "", (0, (3, 2)), 1.0, 1),
    ]
    for label, ys, color, marker, ls, lw, z in series:
        ax.plot(
            years, pts(ys), color=color, marker=marker, ls=ls, lw=lw, label=label, zorder=z,
            markerfacecolor=color, markeredgecolor="white" if marker else color, markersize=4.0,
        )
    ax.annotate(
        f"{100 * t['brace'][-1]:.2f}", (2023, 100 * t["brace"][-1]), xytext=(-2, 4),
        textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=C["ink"],
    )
    ax.annotate(
        f"{100 * graph[-1]:.2f}", (2023, 100 * graph[-1]), xytext=(-2, -5),
        textcoords="offset points", ha="center", va="top", fontsize=6.5, color=C["ink"],
    )
    ax.set_xlim(2018.6, 2023.58)
    ax.set_ylim(48, 84.2)
    ax.set_xticks(years, ["'19", "'20", "'21", "'22", "'23"])
    ax.set_xlabel("Target year")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(a) Macro-F1 per year")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), ncol=1, handlelength=1.4, labelspacing=0.15)


def per_quarter(d: dict, ax) -> None:
    t = d["teaser"]
    q = t["quarters"]
    x = np.arange(len(q))
    ax.axvspan(15.5, 19.5, color=C["band"], lw=0, zorder=0)
    ax.text(17.5, 103.5, "held out", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.plot(
        x, pts(t["own_prev_acc"]), color=C["ink"], marker="o", markersize=2.9, markeredgecolor="white",
        label="Own prev. rating", zorder=3,
    )
    ax.plot(
        x, pts(t["neigh_major_acc"]), color=C["graph"], marker="s", markersize=2.9, markeredgecolor="white",
        label="Neighbors' majority", zorder=3,
    )
    ax.plot(x, pts(t["chance"]), color=C["ref"], ls=(0, (3, 2)), lw=1.0, label="Chance", zorder=2)
    ax.set_xlim(-0.6, len(q) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_xticks([i for i, s in enumerate(q) if s.endswith("Q1")], ["'19", "'20", "'21", "'22", "'23"])
    ax.xaxis.set_minor_locator(FixedLocator(x))
    ax.set_xlabel("Target quarter")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Accuracy of previous ratings")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), ncol=2, handlelength=1.3,
              columnspacing=0.55, labelspacing=0.15)


def main() -> None:
    setup()
    d = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.82), gridspec_kw={"width_ratios": [1.0, 1.18]})
    per_year(d, a)
    per_quarter(d, b)
    save(fig, "fig1_teaser")


if __name__ == "__main__":
    main()
