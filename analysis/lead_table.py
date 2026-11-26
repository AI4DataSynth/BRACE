"""Markdown table of BRACE against published methods, simple baselines and reference arms: per year, the arm's
Macro-F1 and BRACE - arm, plus BRACE against the cellwise best of the 12 published arms.

    python analysis/lead_table.py <arms json> [<arms json> ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

ROWS = [
    ("published", "TGAR_support", "TGAR"),
    ("published", "HFT_support", "HFTCRNet"),
    ("published", "GAT_support", "GAT"),
    ("published", "GCN_support", "GCN"),
    ("published", "LGBM(tuned)+Dinf", "LightGBM, tuned"),
    ("published", "TabPFN-lag+Dinf", "TabPFN v2, lag"),
    ("published", "TabPFN-sl+Dinf", "TabPFN v2, sl"),
    ("simple", "persistence", "persistence"),
    ("simple", "support_LR", "support_LR"),
    ("unpublished", "O", "O"),
    ("reference", "TabPFN-hs1+Dinf", "TabPFN-hs1+Dinf"),
    ("reference", "v4", "v4"),
]
PUBLISHED = ["TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support", "GAT_last",
             "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf"]


def year_mf1(arm: dict, year: int) -> float:
    return float(np.mean([v[0] for k, v in arm["episodes"].items() if int(k[:4]) == year]))


def cells(arm: dict, year: int) -> dict:
    acc: dict = {}
    for key, (mf1, _) in arm["episodes"].items():
        t, rs, s = key.split("__")
        if int(t[:4]) == year:
            acc.setdefault((rs, s), []).append(mf1)
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) == 4}


def table(path: str) -> None:
    rec = json.load(open(path, encoding="utf-8"))
    arms, years = rec["arms"], [int(y) for y in rec["years"]]
    brace = arms["brace"]
    print(f"\n#### {rec.get('panel', path)}: Macro-F1 (BRACE - method)\n")
    print("| Group | Method | " + " | ".join(str(y) for y in years) + " |")
    print("|---|---|" + "---|" * len(years))
    print("| | **BRACE** | " + " | ".join(f"**{year_mf1(brace, y):.4f}**" for y in years) + " |")
    for group, key, name in ROWS:
        if key not in arms:
            continue
        cols = []
        for y in years:
            m = year_mf1(arms[key], y)
            cols.append(f"{m:.4f} ({year_mf1(brace, y) - m:+.3f})")
        print(f"| {group} | {name} | " + " | ".join(cols) + " |")
    best = []
    for y in years:
        cv = cells(brace, y)
        others = [cells(arms[a], y) for a in PUBLISHED if a in arms]
        d = [cv[k] - max(o[k] for o in others) for k in sorted(cv)]
        best.append(f"{np.mean(d):+.4f} ({sum(x > 0 for x in d)}/9)")
    print("| | cellwise best of the 12 published arms | " + " | ".join(best) + " |")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        table(p)
