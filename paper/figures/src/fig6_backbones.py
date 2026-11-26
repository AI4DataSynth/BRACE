"""Fig. 6: Support-size sweep and cross-family foundation-model backbones (2019-2022)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from style import C, FULL, load, save, setup


def support_panel(d: dict, ax) -> None:
    s = d["support"]
    k = np.array(s["k"])
    brace = 100 * np.array(s["brace_mf1"]).mean(axis=1)
    lead = 100 * np.array(s["mean_lead"]).mean(axis=1)
    other = brace - lead
    ax.plot(
        k, brace, color=C["brace"], marker="o", markersize=4.0, markeredgecolor="white", lw=1.6,
        label="BRACE", zorder=3,
    )
    ax.plot(
        k, other, color=C["ref"], marker="s", markersize=3.4, markeredgecolor="white",
        label="Best baseline", zorder=2,
    )
    for i, (x, y, g) in enumerate(zip(k, brace, lead)):
        dx = -3.5 if i == 0 else 0.0
        ax.annotate(
            f"+{g:.1f}", (x, y), xytext=(dx, 3.8), textcoords="offset points", ha="center", va="bottom",
            fontsize=6.5, color=C["ink"],
        )
    ax.axvline(100, color=C["grid"], lw=0.8, zorder=0)
    ax.text(
        100, 72.5, "default", ha="center", va="top", fontsize=6.5, color=C["muted"],
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
    )
    ax.set_xscale("log")
    ax.set_xticks(k, [str(v) for v in k])
    ax.minorticks_off()
    ax.set_xlim(7.5, 260)
    ax.set_ylim(60.5, 72.8)
    ax.set_xlabel("Support banks / class")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(a) Support budget")
    ax.legend(loc="lower right", handlelength=1.4)


def backbones_panel(d: dict, ax) -> None:
    t = d["tfm"]
    ub = d["ultra_bank"]["stacked"]
    assert t["arm"] == "hs1+BCTS+Wopt10"
    singles = [
        ("TabICL v2", np.mean(t["mf1"]["TABICL"]), C["graph"], "s"),
        ("LimiX-16M", np.mean(t["mf1"]["LIMIX"]), C["ours_alt"], "D"),
        ("TabPFN v2", np.mean(t["mf1"]["C0"]), C["tabular"], "^"),
        ("TabPFN-3.5", np.mean(t["mf1"]["C5"]), C["tabular"], "^"),
        ("TabPFN-2.5", np.mean(t["mf1"]["C1"]), C["tabular"], "^"),
        ("TabPFN-2.6", np.mean(t["mf1"]["C3"]), C["tabular"], "^"),
    ]
    brace = np.mean(d["main"]["brace"]["mf1"][:4])
    blimix = np.mean(d["main"]["brace_limix"]["mf1"][:4])
    brace26 = np.mean(t["brace26"]["mf1"])
    ensembles = [
        ("BRACE (TabPFN v2)", brace, C["brace"], "o"),
        ("BRACE-LimiX", blimix, C["ours_alt"], "D"),
        ("BRACE-2.6", brace26, C["brace"], "o"),
        ("BRACE-CF-13", ub["BRACE_CF_13"]["four_year_mean_mf1"], C["ours_alt"], "D"),
        ("BRACE-Ultra-Bank (15c)", ub["BRACE_Ultra_Bank_15c"]["four_year_mean_mf1"], C["brace"], "o"),
        ("BRACE-Ultra-Bank (18c)", ub["BRACE_Ultra_Bank_v35_18c"]["four_year_mean_mf1"], C["brace"], "o"),
    ]
    rows = singles + ensembles
    n_s = len(singles)
    ys = [len(rows) - i + (0.0 if i < n_s else -0.55) for i in range(len(rows))]
    ax.axhline(ys[n_s - 1] - 0.77, color=C["grid"], lw=0.7, zorder=0)
    for (label, v, color, marker), y in zip(rows, ys):
        ax.plot([67.4, 100 * v], [y, y], color=C["grid"], lw=0.8, zorder=1)
        ax.plot(
            100 * v, y, ls="none", marker=marker, markersize=4.1, color=color,
            markeredgecolor="white", zorder=3,
        )
        ax.text(100 * v + 0.08, y, f"{100 * v:.2f}", ha="left", va="center", fontsize=6.5, color=C["ink"])
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=C["grid"], lw=0.4)
    ax.set_xlim(67.4, 71.35)
    ax.set_ylim(min(ys) - 0.65, max(ys) + 0.65)
    ax.set_xlabel("Macro-F1, 2019" + chr(0x2013) + "22 (%)")
    ax.set_title("(b) Backbones and BRACE-Ultra")


def main() -> None:
    setup()
    d = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.70), gridspec_kw={"width_ratios": [0.82, 1.38]})
    support_panel(d, a)
    backbones_panel(d, b)
    save(fig, "fig6_backbones")


if __name__ == "__main__":
    main()
