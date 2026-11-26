"""BRACE against each published method as published (no recalibration, prior correction, history context or stacking),
the simple baselines and O. Per year: the arm's Macro-F1, BRACE - arm, the cells and episodes BRACE wins, and the
SUPERIOR / NON_INFERIOR criterion against the cellwise best of each group.

    python analysis/published_compare.py <arms json> [<arms json> ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

MARGIN, MIN_CELLS = -0.005, 7
GROUPS = {
    "published": ["TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support", "GAT_last",
                  "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf"],
    "simple": ["persistence", "support_LR", "P"],
    "group": ["O"],
}


def cells(arm: dict, year: int) -> dict[tuple, float]:
    acc: dict[tuple, list] = {}
    for key, (mf1, _) in arm["episodes"].items():
        t, rs, s = key.split("__")
        if int(t[:4]) == year:
            acc.setdefault((rs, s), []).append((t, mf1))
    return {k: float(np.mean([v for _, v in sorted(x)])) for k, x in acc.items() if len(x) == 4}


def year_mean(arm: dict, year: int, i: int = 0) -> float:
    return float(np.mean([v[i] for k, v in arm["episodes"].items() if int(k[:4]) == year]))


def main() -> None:
    for path in sys.argv[1:]:
        rec = json.load(open(path, encoding="utf-8"))
        arms, years = rec["arms"], [int(y) for y in rec["years"]]
        print(f"\n### {rec.get('panel', path)}")
        missing = [a for g in GROUPS.values() for a in g if a not in arms]
        if missing:
            print("missing arms:", missing)
        brace = arms["brace"]
        print("BRACE Macro-F1 / accuracy:", "  ".join(f"{y}: {year_mean(brace, y):.4f} / {year_mean(brace, y, 1):.4f}" for y in years))
        print("per year: arm Macro-F1, BRACE - arm, cells BRACE leads, episodes BRACE wins")
        print(f"{'arm':22s}" + "".join(f"{y:>28d}" for y in years))
        for names in GROUPS.values():
            for a in names:
                if a not in arms:
                    continue
                row = []
                for y in years:
                    cv, ca = cells(brace, y), cells(arms[a], y)
                    if len(ca) != 9:
                        row.append("n/a")
                        continue
                    d = [cv[k] - ca[k] for k in sorted(cv)]
                    eps = [k for k in brace["episodes"] if int(k[:4]) == y]
                    won = sum(brace["episodes"][k][0] > arms[a]["episodes"][k][0] for k in eps)
                    row.append(f"{year_mean(arms[a], y):.4f} {np.mean(d):+.4f} {sum(x > 0 for x in d)}/9 {won:2d}/36")
                print(f"{a:22s}" + "".join(f"{r:>28s}" for r in row))
        for label, names in (("published", GROUPS["published"]),
                             ("published+simple+O", GROUPS["published"] + GROUPS["simple"] + GROUPS["group"])):
            names = [a for a in names if a in arms]
            out = []
            for y in years:
                cv = cells(brace, y)
                per = {a: cells(arms[a], y) for a in names}
                d = [cv[k] - max(per[a][k] for a in names) for k in sorted(cv)]
                m, pos, ni = float(np.mean(d)), sum(x > 0 for x in d), sum(x >= MARGIN for x in d)
                state = ("SUPERIOR" if m > 0 and pos >= MIN_CELLS
                         else "NON_INFERIOR" if m >= MARGIN and ni >= MIN_CELLS else "neither")
                out.append(f"{y}: {m:+.4f} ({pos}/9) {state}")
            print(f"vs cellwise best of {label} ({len(names)} arms): " + "; ".join(out))


if __name__ == "__main__":
    main()
