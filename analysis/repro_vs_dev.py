"""Years 2019-2022 of one arms record against another (e.g. the 2023 evaluation against the development record):
per arm, the episodes that agree bitwise and the largest Macro-F1 difference; per year, BRACE against base and
base + matched (mean d, cells d > 0, cells d >= -0.005) in both records.

    python analysis/repro_vs_dev.py results/dev/arms_dev.json results/holdout2023/arms/arms_fdic_y2023.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

YEARS = (2019, 2020, 2021, 2022)
MARGIN = -0.005


def cells(arm: dict, year: int) -> dict[tuple, float]:
    acc: dict[tuple, list] = {}
    for key, (mf1, _) in arm["episodes"].items():
        t, rs, s = key.split("__")
        if int(t[:4]) == year:
            acc.setdefault((rs, s), []).append((t, mf1))
    return {k: float(np.mean([v for _, v in sorted(x)])) for k, x in acc.items() if len(x) == 4}


def reading(rec: dict, members: list[str], year: int) -> str:
    brace = cells(rec["arms"]["brace"], year)
    others = [cells(rec["arms"][a], year) for a in members if a in rec["arms"] and a != "brace"]
    others = [c for c in others if len(c) == 9]
    if len(brace) != 9 or not others:
        return "n/a"
    d = [brace[k] - max(c[k] for c in others) for k in sorted(brace)]
    return f"{np.mean(d):+.4f} {sum(x > 0 for x in d)}/9 {sum(x >= MARGIN for x in d)}/9 ({len(others)} arms)"


def main() -> None:
    dev = json.load(open(sys.argv[1], encoding="utf-8"))
    new = json.load(open(sys.argv[2], encoding="utf-8"))
    same_arms, diff_rows, only_dev = 0, [], []
    for a, arm in dev["arms"].items():
        if a not in new["arms"]:
            only_dev.append(a)
            continue
        ne = new["arms"][a]["episodes"]
        common = [k for k in arm["episodes"] if int(k[:4]) in YEARS and k in ne]
        if not common:
            continue
        diffs = [ne[k][0] - arm["episodes"][k][0] for k in common]
        equal = sum(d == 0.0 for d in diffs)
        if equal == len(common):
            same_arms += 1
            continue
        years = "  ".join(f"{y}: {np.mean([d for k, d in zip(common, diffs) if int(k[:4]) == y]):+.5f}"
                          for y in YEARS if any(int(k[:4]) == y for k in common))
        diff_rows.append((max(abs(d) for d in diffs), a, equal, len(common), years))
    print(f"arms in both with every 2019-2022 episode bitwise equal: {same_arms}")
    print(f"arms with differences: {len(diff_rows)}; arms only in the development record: {len(only_dev)}")
    for mx, a, equal, n, years in sorted(diff_rows, reverse=True):
        print(f"  {a:34s} equal {equal:3d}/{n:3d}  max |diff| {mx:.5f}  mean diff by year {years}")
    if only_dev:
        print("  only in the development record:", ", ".join(only_dev))
    sets = dev.get("sets") or {}
    for name in ("base", "matched"):
        if name not in sets:
            continue
        members = sets[name] if isinstance(sets[name], list) else list(sets[name])
        if name == "matched":
            members = list(dict.fromkeys(list(sets["base"]) + members))
            name = "base+matched"
        print(f"\nBRACE against {name} (mean d, cells d > 0, cells d >= {MARGIN}):")
        for y in YEARS:
            print(f"  {y}  development {reading(dev, members, y):32s}  evaluation {reading(new, members, y)}")


if __name__ == "__main__":
    main()
