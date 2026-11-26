"""Publication figure style for Springer LNCS (DASFAA 2027, single column 347.124 pt)."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

TEX_PT = 72.27
VENUES = {
    "lncs": (347.124, 347.124),
    "ieee-compsoc": (252.945, 517.935),
}
VENUE = os.environ.get("FIG_VENUE", "lncs")
COL, FULL = (w / TEX_PT for w in VENUES[VENUE])

# Validated with dataviz/scripts/validate_palette.js --mode light --pairs all:
# ["#d1342f", "#2a78d6", "#0f8a62", "#4a3aa7"] -> ALL CHECKS PASS (worst CVD dE 8.2, normal dE 16.3, >=3:1)
C = {
    "ours": "#d1342f",
    "brace": "#d1342f",
    "ours_light": "#ef9a94",
    "brace_light": "#ef9a94",
    "ours_alt": "#4a3aa7",
    "brace26": "#4a3aa7",
    "family_a": "#2a78d6",
    "graph": "#2a78d6",
    "family_b": "#0f8a62",
    "tabular": "#0f8a62",
    "extra": "#c76a00",
    "ref": "#7a7a76",
    "ink": "#1f1f1d",
    "muted": "#5f5e5a",
    "grid": "#e6e5e1",
    "band": "#efeeea",
}
M = {"ours": "o", "ours_alt": "D", "family_a": "s", "family_b": "^", "extra": "v", "ref": ""}
DASHED = (0, (3, 2))
SIZES = {"label": 8.0, "tick": 7.0, "annot": 6.5, "min": 6.0}
FIG_DIR = Path(__file__).resolve().parents[1]


def installed(name: str) -> bool:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        return True
    except ValueError:
        return False


def setup(font: str = "Arial", serif: bool = False, base: float = 8.0) -> None:
    SIZES.update(label=base, tick=base - 1, annot=base - 1.5)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    family = "serif" if serif else "sans-serif"
    fallback = (
        ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        if serif
        else ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    )
    chosen = next((f for f in [font, *fallback] if installed(f)), fallback[-1])
    if chosen != font:
        warnings.warn(f"font {font!r} is not installed; using {chosen!r}", stacklevel=2)
    font = chosen
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "figures",
            "text.usetex": False,
            "font.family": family,
            f"font.{family}": [font, *fallback],
            "mathtext.fontset": "custom",
            "mathtext.rm": font,
            "mathtext.it": f"{font}:italic",
            "mathtext.bf": f"{font}:bold",
            "mathtext.sf": font,
            "mathtext.cal": f"{font}:italic",
            "mathtext.fallback": "stix" if serif else "stixsans",
            "axes.unicode_minus": True,
            "font.size": base,
            "axes.titlesize": base,
            "axes.labelsize": base,
            "xtick.labelsize": base - 1,
            "ytick.labelsize": base - 1,
            "legend.fontsize": base - 1,
            "axes.linewidth": 0.6,
            "axes.edgecolor": C["muted"],
            "axes.labelcolor": C["ink"],
            "axes.titlecolor": C["ink"],
            "axes.titlelocation": "left",
            "axes.titlepad": 4,
            "xtick.color": C["muted"],
            "ytick.color": C["muted"],
            "xtick.labelcolor": C["ink"],
            "ytick.labelcolor": C["ink"],
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": C["grid"],
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.5,
            "lines.markeredgewidth": 0.6,
            "patch.linewidth": 0.6,
            "hatch.linewidth": 0.5,
            "errorbar.capsize": 2,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "legend.columnspacing": 0.8,
            "legend.borderaxespad": 0.2,
            "figure.constrained_layout.use": True,
            "savefig.bbox": "standard",
            "savefig.dpi": 600,
            "figure.dpi": 150,
        }
    )


def pts(values) -> list:
    return [100.0 * float(v) for v in values]


def load(path: str | Path | None = None) -> dict:
    path = path or os.environ.get("FIGDATA") or FIG_DIR / "data" / "figdata.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(fig, name: str, out: str | Path | None = None) -> None:
    out = Path(out or os.environ.get("FIGOUT") or FIG_DIR)
    (out / "png").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.svg")
    fig.savefig(out / "png" / f"{name}.png", dpi=220)
    plt.close(fig)
