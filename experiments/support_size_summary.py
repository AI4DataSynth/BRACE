"""Macro-F1 and accuracy per year and support size; k = 100 is scored from the development run's records.

    python experiments/support_size_summary.py --archive-dir <dev run>/out --arms-dir results/dev \
        --run-dir <support_size output> --output <file>

A class never gets more support banks than it has, so the realised counts are kept with the scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import support_size as S


def mean(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def score(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    return {"mf1": S.K.macro_f1(pred, truth), "acc": S.K.accuracy(pred, truth)}


def archived(archive: Path, arms_dir: Path) -> tuple[dict, dict]:
    arm_record = json.loads((arms_dir / "arms_dev.json").read_text(encoding="utf-8"))
    if S.sha256(arms_dir / "arms_dev.npz") != arm_record["arrays_sha256"]:
        raise RuntimeError("arms_dev.npz is not the file its record names")
    rows = {name: arm_record["arm_order"].index(name) for name in S.METHODS if name != "BRACE"}
    _, brace = S.R.load_record(archive / "brace_frozen")
    scores = {name: {} for name in S.METHODS}
    counts = {}
    with np.load(arms_dir / "arms_dev.npz") as arms:
        for year in S.YEARS:
            _, cpu = S.R.load_record(archive / f"cpu_{year}")
            for quarter in S.m.quarters_of(year):
                counts[quarter] = {}
                for seed in S.m.SUPPORT_SEEDS:
                    ys = cpu[f"ys__{quarter}__{seed}"]
                    counts[quarter][str(seed)] = np.bincount(ys, minlength=4).tolist()
                    truth = cpu[f"truthq__{quarter}__{seed}"]
                    if not np.array_equal(truth, arms[f"truth__{quarter}__{seed}"]):
                        raise RuntimeError(f"{quarter}/{seed}: archived truth differs from the arms record")
                    for model_seed in S.m.MODEL_SEEDS:
                        key = f"{quarter}__{model_seed}__{seed}"
                        scores["BRACE"][key] = score(brace[f"pred__{key}"], truth)
                        for name, row in rows.items():
                            scores[name][key] = score(arms[f"pred__{key}"][row], truth)
    return scores, counts


def measured(run: Path, size: int) -> tuple[dict, dict]:
    scores = {name: {} for name in S.METHODS}
    counts = {}
    for year in S.YEARS:
        cpu_rec = json.loads((run / f"k{size}" / f"cpu_{year}.json").read_text(encoding="utf-8"))
        rec, arrays = S.load(run / f"k{size}" / f"stack_{year}")
        if (cpu_rec["k"], rec["k"], cpu_rec["year"], rec["year"]) != (size, size, year, year):
            raise RuntimeError(f"k{size}/{year}: record k or year differs")
        for key, value in cpu_rec["support_counts"].items():
            quarter, seed = key.split("__")
            counts.setdefault(quarter, {})[seed] = value
        for name in S.METHODS:
            for key, pair in rec["scores"][name].items():
                if f"pred__{name}__{key}" not in arrays:
                    raise RuntimeError(f"k{size}: no prediction for {name}/{key}")
                scores[name][key] = pair
    return scores, counts


def aggregate(scores: dict) -> dict:
    out = {}
    for year in S.YEARS:
        yearly = {}
        for name in S.METHODS:
            keys = [f"{quarter}__{model_seed}__{seed}"
                    for quarter in S.m.quarters_of(year)
                    for model_seed in S.m.MODEL_SEEDS for seed in S.m.SUPPORT_SEEDS]
            if set(keys) - scores[name].keys():
                raise RuntimeError(f"{year}/{name}: incomplete episode scores")
            yearly[name] = {metric: mean([scores[name][key][metric] for key in keys]) for metric in ("mf1", "acc")}
            yearly[name]["episodes"] = len(keys)
        difference = {}
        for baseline in S.METHODS[1:]:
            cells = {}
            for model_seed in S.m.MODEL_SEEDS:
                for seed in S.m.SUPPORT_SEEDS:
                    keys = [f"{quarter}__{model_seed}__{seed}" for quarter in S.m.quarters_of(year)]
                    cells[f"{model_seed}/{seed}"] = (mean([scores["BRACE"][key]["mf1"] for key in keys])
                                                     - mean([scores[baseline][key]["mf1"] for key in keys]))
            difference[baseline] = {"d_by_cell": cells, "mean_d": mean(list(cells.values())),
                                    "cells_positive": sum(value > 0 for value in cells.values())}
        out[str(year)] = {"methods": yearly, "brace_difference": difference}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--arms-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output}: a record is never overwritten")
    summary = {"years": list(S.YEARS), "sizes": {}}
    for size in S.SIZES:
        if size != 100:
            scores, counts = measured(args.run_dir, size)
        else:
            scores, counts = archived(args.archive_dir, args.arms_dir)
        summary["sizes"][str(size)] = {"years": aggregate(scores), "support_counts": counts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("k | year | smallest class in the support (min over quarters and seeds) | "
          + " | ".join(S.METHODS) + " | d vs TabPFN-lag+Dinf")
    for size, block in summary["sizes"].items():
        for year, by_year in block["years"].items():
            smallest = min(min(c) for q, by_seed in block["support_counts"].items() if q.startswith(year)
                           for c in by_seed.values())
            scores_row = " | ".join(f"{by_year['methods'][name]['mf1']:.4f}" for name in S.METHODS)
            d = by_year["brace_difference"]["TabPFN-lag+Dinf"]
            print(f"{size} | {year} | {smallest} | {scores_row} | {d['mean_d']:+.4f} ({d['cells_positive']}/9)")


if __name__ == "__main__":
    main()
