"""Fig. 3: Cell-level Macro-F1 leads on Interbank and on external FDIC Call Report panels."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from style import C, FULL, load, save, setup


def interbank_panel(d: dict, ax) -> None:
    pub, base = d["cells_interbank"], d["cells_interbank_base"]
    years = pub["years"]
    assert years == base["years"]
    ax.axvspan(len(years) - 1.5, len(years) - 0.5, color=C["band"], lw=0, zorder=0)
    ax.text(len(years) - 1, 5.75, "held out", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    ax.axhline(-0.5, color=C["muted"], lw=0.6, ls=(0, (3, 2)), zorder=1)
    jitter = np.linspace(-0.07, 0.07, 9)
    sets = [
        (pub, -0.17, "vs. best pub.", C["brace"], C["brace"]),
        (base, 0.17, "vs. 87 base arms", "white", C["brace"]),
    ]
    for rec, off, label, face, edge in sets:
        for i, cells in enumerate(rec["d"]):
            vals = 100 * np.sort(np.array(cells))
            ax.scatter(
                i + off + jitter, vals, s=8, facecolor=face, edgecolor=edge, linewidth=0.6, zorder=3,
                label=label if i == 0 else None,
            )
            m = 100 * rec["mean_d"][i]
            ax.plot([i + off - 0.11, i + off + 0.11], [m, m], color=C["ink"], lw=1.1, zorder=4)
    ax.set_xticks(range(len(years)), ["'19", "'20", "'21", "'22", "'23"])
    ax.set_xlim(-0.55, len(years) - 0.45)
    ax.set_ylim(-0.8, 5.9)
    ax.set_ylabel("Lead (Macro-F1 pts)")
    ax.set_title("(a) Interbank benchmark")
    ax.legend(loc="upper left", bbox_to_anchor=(0.18, 1.02), handletextpad=0.25, labelspacing=0.18)


def fdic_panel(d: dict, ax) -> None:
    f1, f2 = d["fdic1"], d["fdic2"]
    ax.axhspan(-0.5, 0, color=C["band"], lw=0, zorder=0)
    ax.axhline(0, color=C["ink"], lw=0.6, zorder=1)
    ax.axhline(-0.5, color=C["muted"], lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(8.15, -0.47, "non-inf. (-0.5)", ha="right", va="bottom", fontsize=6.5, color=C["muted"])
    x1 = np.arange(4.0)
    x2 = np.arange(4.0) + 4.6
    jitter = np.linspace(-0.06, 0.06, 9)

    def draw(xs, rec, color, marker, off, label):
        for i, cells in enumerate(rec["d"]):
            ax.scatter(
                xs[i] + off + jitter, 100 * np.sort(np.array(cells)), s=5, color=color, alpha=0.45,
                lw=0, zorder=2,
            )
        ax.plot(
            xs + off, 100 * np.array(rec["mean_d"]), ls="none", marker=marker, markersize=4.2, color=color,
            markeredgecolor="white", zorder=3, label=label,
        )

    draw(x1, f1["lead"]["brace"], C["brace"], "o", 0.0, "BRACE")
    draw(x2, f2["lead"]["brace"], C["brace"], "o", -0.17, None)
    draw(x2, f2["lead"]["brace26"], C["brace26"], "D", 0.17, "BRACE-2.6")
    ax.axvline(3.8, color=C["grid"], lw=0.8, zorder=0)
    ticks = ["'" + str(y)[2:] for y in f1["calendar_years"] + f2["calendar_years"]]
    ax.set_xticks(np.r_[x1, x2], ticks)
    ax.text(1.5, 0.57, "FDIC-1", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.text(6.1, 0.57, "FDIC-2", ha="center", va="top", fontsize=6.5, color=C["muted"])
    ax.set_xlim(-0.5, 8.2)
    ax.set_ylim(-0.65, 0.62)
    ax.set_ylabel("Lead vs. pub. (pts)")
    ax.set_title("(b) External U.S. Call Reports")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), ncol=2, handletextpad=0.2, columnspacing=0.6)


def main() -> None:
    setup()
    d = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.78), gridspec_kw={"width_ratios": [0.95, 1.25]})
    interbank_panel(d, a)
    fdic_panel(d, b)
    save(fig, "fig3_leads")


if __name__ == "__main__":
    main()
