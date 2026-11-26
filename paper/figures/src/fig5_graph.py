"""Fig. 5: Diagnostics and controlled falsification of the estimated interbank network (2x2 layout)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

from style import C, FULL, load, pts, save, setup


def homophily(d: dict, ax) -> None:
    t = d["teaser"]
    q = t["quarters"]
    x = np.arange(len(q))
    ax.axvspan(15.5, 19.5, color=C["band"], lw=0, zorder=0)
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    ax.plot(
        x, t["adj_homophily"], color=C["graph"], marker="s", markersize=2.8, markeredgecolor="white",
        label="Adjusted homophily", zorder=3,
    )
    ax.plot(
        x, t["label_info"], color=C["tabular"], marker="^", markersize=3.0, markeredgecolor="white",
        label="Label informativeness", zorder=3,
    )
    ax.set_xticks([i for i, s in enumerate(q) if s.endswith("Q1")], ["'19", "'20", "'21", "'22", "'23"])
    ax.xaxis.set_minor_locator(FixedLocator(x))
    ax.set_xlim(-0.6, len(q) - 0.4)
    ax.set_ylim(-0.19, 0.11)
    ax.set_xlabel("Target quarter")
    ax.set_ylabel("Statistic")
    ax.text(17.5, 0.105, "held out", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.set_title("(a) Ratings on the network")
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.1, labelspacing=0.2)


def transductive_vs_mlp(d: dict, ax) -> None:
    gm = d["hetero_gnn"]["protocol2"]["gnn_minus_mlp"]
    years = d["hetero_gnn"]["years"]
    x = np.arange(len(years))
    ax.axvspan(3.5, 4.5, color=C["band"], lw=0, zorder=0)
    ax.text(4.0, 1.45, "held out", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    specs = [
        ("BWGNN", "BWGNN", C["ours_alt"], "D", "-"),
        ("GPRGNN", "GPR-GNN", C["tabular"], "^", "-"),
        ("GraphSAGE", "GraphSAGE", C["graph"], "s", "-"),
        ("GCN", "GCN", C["muted"], "o", (0, (3, 2))),
    ]
    offsets = [-0.15, -0.05, 0.05, 0.15]
    for (key, label, color, marker, ls), off in zip(specs, offsets):
        rec = gm[key]
        for i, cells in enumerate(rec["cells_d"]):
            ax.scatter([i + off] * len(cells), pts(cells), s=4, color=color, alpha=0.32, lw=0, zorder=2)
        ax.plot(
            x + off, pts(rec["mean_d"]), color=color, ls=ls, lw=1.05, marker=marker,
            markersize=3.2, markeredgecolor="white", zorder=3, label=label,
        )
    ax.set_xlim(-0.48, len(years) - 0.52)
    ax.set_ylim(-16.4, 1.9)
    ax.set_xticks(x, ["'19", "'20", "'21", "'22", "'23"])
    ax.set_xlabel("Target year")
    ax.set_ylabel(r"$\Delta$ Macro-F1 (pts)")
    ax.set_title("(b) Transductive GNNs vs. MLP")
    ax.legend(loc="lower left", ncol=2, handlelength=1.25, columnspacing=0.6, labelspacing=0.12, borderaxespad=0.1)


def retrain(d: dict, ax) -> None:
    methods = d["graph"]["retrain"]["methods"]
    cats = [("TGAR", "empty_selfloop"), ("TGAR", "rewired"), ("HFT", "empty_selfloop"), ("HFT", "rewired")]
    names = {"empty_selfloop": "loops", "rewired": "rewired"}
    readouts = [
        ("last", "o", C["graph"], "last epoch"),
        ("support", "s", C["ink"], "support-sel."),
        ("oracle", "^", C["ref"], "query-sel."),
    ]
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    for i, (m, g) in enumerate(cats):
        for j, (r, marker, color, label) in enumerate(readouts):
            x = i + (j - 1) * 0.24
            years = pts(methods[m][g][r]["delta_mf1"])
            ax.scatter([x] * len(years), years, s=5, color=color, alpha=0.4, lw=0, zorder=2)
            ax.plot(
                x, np.mean(years), ls="none", marker=marker, markersize=3.6, color=color,
                markeredgecolor="white", zorder=3, label=label if i == 0 else None,
            )
    ax.set_xticks(range(len(cats)), [names[g] for _, g in cats])
    ax.axvline(1.5, color=C["grid"], lw=0.8, zorder=0)
    for x, m in ((0.5, "TGAR"), (2.5, "HFTCRNet")):
        ax.text(x, 1.08, m, ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.set_xlim(-0.55, len(cats) - 0.45)
    ax.set_ylim(-2.55, 1.15)
    ax.set_xlabel("Perturbed graph")
    ax.set_ylabel(r"$\Delta$ Macro-F1 (pts)")
    ax.set_title("(c) Self-loops or rewired edges")
    ax.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1, ncol=1, labelspacing=0.2)


def tabpfn_graph(d: dict, ax) -> None:
    tg = d["graph"]["tabpfn_graph"]
    years = tg["years"]
    decs = [
        ("Dinf", -0.16, C["tabular"], "^", "argmax"),
        ("BCTS+Wopt10", 0.16, C["brace"], "o", "BCTS + decode"),
    ]
    jitter = np.linspace(-0.05, 0.05, 9)
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    for key, off, color, marker, label in decs:
        rec = tg["decoders"][key]
        for i, cells in enumerate(rec["cells_mf1"]):
            assert abs(np.mean(cells) - rec["mean_mf1"][i]) < 1e-12
            ax.scatter(
                i + off + jitter, 100 * np.sort(np.array(cells)), s=5, color=color, alpha=0.45, lw=0, zorder=2
            )
        ax.plot(
            np.arange(len(years)) + off, pts(rec["mean_mf1"]), ls="none", marker=marker, markersize=3.8,
            color=color, markeredgecolor="white", zorder=3, label=label,
        )
    ax.set_xticks(range(len(years)), ["'19", "'20", "'21", "'22"])
    ax.set_ylim(-1.05, 1.0)
    ax.set_xlabel("Development year")
    ax.set_ylabel(r"$\Delta$ Macro-F1 (pts)")
    ax.set_title("(d) Graph columns in TabPFN")
    ax.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2)


def main() -> None:
    setup()
    d = load()
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 2.75))
    homophily(d, axes[0, 0])
    transductive_vs_mlp(d, axes[0, 1])
    retrain(d, axes[1, 0])
    tabpfn_graph(d, axes[1, 1])
    save(fig, "fig5_graph")


if __name__ == "__main__":
    main()
