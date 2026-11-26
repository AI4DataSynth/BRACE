"""Positive control of the FDIC evaluation's generic producers on the development panel: their outputs must equal the
development runs' saved arrays (DEV) to the bit, every key the development run saved, dtype included.

  part_a   <control>/step4a_<y>_arrays.npz          vs  the development part A run's step4a_<y>_arrays.npz,
           and every cell's arm scores in the records
  tier1    <control>/comp_<y>_arrays.npz            vs  v8 tier 1 (every key it saved), v7 tier 1 (p_all; oof__M2 as
                                                         oof__M2_0; oof__TR2)
  gplain   <control>/gplain_<y>_arrays.npz          vs  part B final_plain r2post__47, v8 tier 2 oof__Gplain

    python fdic_eval/compare_control.py <development root> <control out dir> <output json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

YEARS = (2019, 2020, 2021, 2022)
DEV = {
    "part_a": "runs/step4a_20260924_183349/out/step4a_{y}",
    "v7": "runs/sota_v7_20260924_230143/out/v7_tier1_{y}",
    "v8": "runs/sota_v8_20260925_025033/out/v8_tier1_{y}",
    "v8t2": "runs/sota_v8_20260925_025033/out/v8_tier2_{y}",
    "part_b": "runs/step4b_20260924_220902/out/final_plain_{y}",
}


def load(stem: Path) -> dict:
    with np.load(f"{stem}_arrays.npz") as z:
        return {k: z[k] for k in z.files}


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


class Tally:
    def __init__(self):
        self.rows: dict = {}

    def add(self, name: str, ok: bool, where: str) -> None:
        r = self.rows.setdefault(name, {"compared": 0, "equal": 0, "first_differences": []})
        r["compared"] += 1
        r["equal"] += int(ok)
        if not ok and len(r["first_differences"]) < 5:
            r["first_differences"].append(where)


def main() -> None:
    root, control, target = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    tally = Tally()
    for y in YEARS:
        dev = {name: load(root / pattern.format(y=y)) for name, pattern in DEV.items()}
        if Path(f"{control / f'step4a_{y}'}_arrays.npz").exists():
            mine = load(control / f"step4a_{y}")
            tally.add("part_a/key_set", set(mine) == set(dev["part_a"]), str(y))
            for k, v in dev["part_a"].items():
                tally.add("part_a/arrays", k in mine and same(mine[k], v), f"{y} {k}")
            ours = json.loads((control / f"step4a_{y}.json").read_text(encoding="utf-8"))["cells"]
            theirs = json.loads((root / (DEV["part_a"].format(y=y) + ".json")).read_text(encoding="utf-8"))["cells"]
            key = lambda c: (c["quarter"], c["model_seed"], c["support_seed"])  # noqa: E731
            ref = {key(c): c["arms"] for c in theirs}
            for c in ours:
                tally.add("part_a/cell_scores", c["arms"] == ref.get(key(c)), f"{y} {key(c)}")
        if Path(f"{control / f'comp_{y}'}_arrays.npz").exists():
            mine = load(control / f"comp_{y}")
            for k, v in dev["v8"].items():
                tally.add("tier1/v8_keys", k in mine and same(mine[k], v), f"{y} {k}")
            for k, v in dev["v7"].items():
                if k.startswith("p_all__"):
                    tally.add("tier1/p_all", k in mine and same(mine[k], v), f"{y} {k}")
                elif k.startswith("oof__M2__"):
                    mk = k.replace("oof__M2__", "oof__M2_0__")
                    tally.add("tier1/oof_M2_0", mk in mine and same(mine[mk], v), f"{y} {k}")
                elif k.startswith("oof__TR2__"):
                    tally.add("tier1/oof_TR2", k in mine and same(mine[k], v), f"{y} {k}")
        if Path(f"{control / f'gplain_{y}'}_arrays.npz").exists():
            mine = load(control / f"gplain_{y}")
            for k, v in mine.items():
                _, _, rest = k.split("__", 2)
                t, rs, s = rest.split("__")
                if k.startswith("q__"):
                    tally.add("gplain/q", same(v, dev["part_b"][f"r2post__47__{t}__{rs}__{s}"]), f"{y} {k}")
                else:
                    tally.add("gplain/oof", same(v, dev["v8t2"][f"oof__Gplain__{rest}"]), f"{y} {k}")
        print(y, "compared", flush=True)
    passed = bool(tally.rows) and all(r["compared"] == r["equal"] for r in tally.rows.values())
    out = {"rows": tally.rows, "passed": passed}
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({n: (r["equal"], r["compared"]) for n, r in tally.rows.items()} | {"passed": passed}, indent=1))
    if not passed:
        raise SystemExit("the control differs from the development runs")


if __name__ == "__main__":
    main()
