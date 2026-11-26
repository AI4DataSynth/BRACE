"""Fig. 4: Change in Macro-F1 and accuracy when one step of BRACE's second stage is replaced."""
from __future__ import annotations

import matplotlib.pyplot as plt

from style import C, FULL, load, save, setup

GROUPS = [
    ("Decoding", [
        ("bcts_argmax", "Argmax (no F1 decoding)"),
        ("bcts_mapem10_argmax", "Prior adapt, then argmax"),
        ("plain_argmax", "No calibration, argmax"),
    ]),
    ("Calibration", [
        ("no_bcts", "No calibration"),
        ("ts", "Temperature scaling only"),
    ]),
    ("Mixing weights", [
        ("w_support", "Support rows only"),
        ("w_prev", "Prev.-quarter rows only"),
        ("w_both_unbalanced", "Unbalanced rows"),
        ("w_equal", "Equal weights"),
    ]),
    ("Components", [
        ("only_tabpfn", "TabPFN components only"),
        ("only_lr", "Logistic heads only"),
        ("drop_recency", "Drop recency heads"),
        ("drop_history_context", "Drop history contexts"),
    ]),
]


def layout() -> tuple[list, list, list]:
    ys, labels, keys = [], [], []
    y = 0.0
    for name, rows in GROUPS:
        ys.append(y)
        labels.append(name)
        keys.append(None)
        y -= 1
        for key, label in rows:
            ys.append(y)
            labels.append(label)
            keys.append(key)
            y -= 1
        y -= 0.35
    return ys, labels, keys


def panel(ax, rows: dict, metric: str, ys: list, keys: list, title: str) -> None:
    ax.axvline(0, color=C["ink"], lw=0.6, zorder=1)
    for y, key in zip(ys, keys):
        if key is None:
            continue
        dev = 100 * rows[key][metric]["dev"]["mean_d"]
        new = 100 * rows[key][metric]["2023"]["mean_d"]
        ax.plot([0, dev], [y, y], color=C["brace_light"], lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot(dev, y, ls="none", marker="o", markersize=4.0, color=C["brace"], markeredgecolor="white", zorder=3)
        ax.plot(
            new, y, ls="none", marker="D", markersize=3.3, markerfacecolor="white",
            markeredgecolor=C["ink"], markeredgewidth=0.75, zorder=4,
        )
    ax.set_title(title)
    ax.grid(axis="x", color=C["grid"], lw=0.4)
    ax.grid(axis="y", visible=False)


def main() -> None:
    setup()
    d = load()["ablation"]
    assert {k for _, rows in GROUPS for k, _ in rows} == set(d["variants"])
    ys, labels, keys = layout()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.34), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    panel(a, d["rows"], "mf1", ys, keys, "(a) Macro-F1 change (pts)")
    panel(b, d["rows"], "acc", ys, keys, "(b) Accuracy change (pts)")
    a.set_yticks(ys, labels)
    for tick, key in zip(a.get_yticklabels(), keys):
        if key is None:
            tick.set_fontweight("bold")
    a.tick_params(axis="y", length=0)
    b.tick_params(axis="y", length=0)
    a.set_ylim(min(ys) - 0.6, 0.6)
    a.set_xlim(-2.9, 0.6)
    b.set_xlim(-3.3, 1.0)
    dev = plt.Line2D(
        [], [], ls="none", marker="o", markersize=4.0, color=C["brace"], markeredgecolor="white",
        label="2019" + chr(0x2013) + "2022 (36 cells)",
    )
    new = plt.Line2D(
        [], [], ls="none", marker="D", markersize=3.3, markerfacecolor="white",
        markeredgecolor=C["ink"], markeredgewidth=0.75, label="2023 held-out (9 cells)",
    )
    fig.legend(handles=[dev, new], loc="outside lower center", ncol=2, handletextpad=0.25, columnspacing=1.2)
    save(fig, "fig4_ablation")


if __name__ == "__main__":
    main()
