"""Fig. 7: Controlled within-dataset edge-rewiring perturbation curves."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from style import C, DASHED, FULL, load, save, setup


def weight_panel(d: dict, ax) -> None:
    rw = d["gad"]["rewire"]
    x = np.array(rw["rhos_pct"], dtype=float)
    yelp_tv = np.array(rw["datasets"]["YelpChi"]["TrainVal"]["graph_wt"])
    yelp_to = np.array(rw["datasets"]["YelpChi"]["TrainOnly"]["graph_wt"])
    tfin_tv = np.array(rw["datasets"]["T-Finance"]["TrainVal"]["graph_wt"])
    amz_tv = np.array(rw["datasets"]["Amazon"]["TrainVal"]["graph_wt"])

    ax.plot(
        x, tfin_tv, color=C["ours_alt"], marker="D", markersize=3.5,
        markeredgecolor="white", lw=1.2, label="T-Finance (TV, deg 1078)", zorder=2,
    )
    ax.plot(
        x, amz_tv, color=C["family_b"], marker="^", markersize=3.6,
        markeredgecolor="white", lw=1.15, label="Amazon (TV)", zorder=2,
    )
    ax.plot(
        x, yelp_to, color=C["ours"], ls=DASHED, marker="o", markersize=3.4,
        markerfacecolor="white", markeredgecolor=C["ours"], lw=1.1,
        label="YelpChi (Val=0)", zorder=3,
    )
    ax.plot(
        x, yelp_tv, color=C["ours"], marker="o", markersize=4.0,
        markeredgecolor="white", lw=1.6, label="YelpChi (TV)", zorder=4,
    )

    ax.set_xticks(x, [f"{int(v)}" for v in x])
    ax.set_xlim(-4, 105)
    ax.set_ylim(-6, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Edge rewiring (%)")
    ax.set_ylabel("KKT graph weight (%)")
    ax.set_title("(a) Adaptive KKT graph weight")
    ax.legend(loc="lower left", fontsize=6.3, handlelength=1.45, labelspacing=0.22)


def delta_panel(d: dict, ax) -> None:
    rw = d["gad"]["rewire"]
    x = np.array(rw["rhos_pct"], dtype=float)
    ytv = rw["datasets"]["YelpChi"]["TrainVal"]
    du = np.array(ytv["delta_ultra_auprc"])
    du_sem = np.array(ytv["delta_ultra_auprc_sd"]) / np.sqrt(5.0)
    dj = np.array(ytv["delta_joint_auprc"])
    dj_sem = np.array(ytv["delta_joint_auprc_sd"]) / np.sqrt(5.0)

    ax.axhline(0.0, color=C["ref"], ls=DASHED, lw=0.8, zorder=1)
    ax.text(2.0, -1.0, "Pure Ego-3TFM", fontsize=6.2, color=C["muted"], ha="left", va="top")

    ax.fill_between(x, dj - dj_sem, dj + dj_sem, color=C["family_a"], alpha=0.13, lw=0, zorder=1)
    ax.fill_between(x, du - du_sem, du + du_sem, color=C["ours"], alpha=0.15, lw=0, zorder=2)

    ax.plot(
        x, dj, color=C["family_a"], marker="s", markersize=3.6,
        markeredgecolor="white", lw=1.25, label="JointFusion-only (3 TFMs)", zorder=3,
    )
    ax.plot(
        x, du, color=C["ours"], marker="o", markersize=4.0,
        markeredgecolor="white", lw=1.6, label="BRACE-Ultra (KKT)", zorder=4,
    )

    ax.annotate(
        f"{du[-1]:+.1f}", (100, du[-1]), xytext=(3.5, 0.5),
        textcoords="offset points", ha="left", va="center", fontsize=6.4, color=C["ink"],
    )
    ax.annotate(
        f"{dj[-1]:+.1f}", (100, dj[-1]), xytext=(3.5, -0.5),
        textcoords="offset points", ha="left", va="center", fontsize=6.4, color=C["ink"],
    )

    ax.set_xticks(x, [f"{int(v)}" for v in x])
    ax.set_xlim(-4, 114)
    ax.set_ylim(-6.6, 14.8)
    ax.set_xlabel("Edge rewiring (%)")
    ax.set_ylabel("AUPRC gain (pts)")
    ax.set_title("(b) YelpChi gain vs. Ego-3TFM")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.45, labelspacing=0.25)


def main() -> None:
    setup()
    d = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.34))
    weight_panel(d, a)
    delta_panel(d, b)
    save(fig, "fig7_rewire")


if __name__ == "__main__":
    main()
