"""TabICL and TabPFN v2.5 (new_tfm.py) against BRACE and TabPFN v2 on the development years.

    python experiments/new_tfm_summary.py --run-dir <new_tfm output> [--output <file>]

TabPFN v2 is also decoded from the development run's stored posteriors with new_tfm.decode, so each new model is
compared with v2 under the same inputs and the same decoder. A cell is one (model seed, support seed) pair averaged
over the quarters; d is new minus reference per cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import new_tfm as N

MODELS = ("tabicl", "tabpfn25")
WEIGHTS = {"tabicl": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
           "tabpfn25": "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"}
DECODERS = ("Dinf", "BCTS+Wopt10")
ARMS = ("TabPFN-lag+Dinf", "TabPFN-sl+Dinf")
CLASSES = 4
ROOT = N.ROOT
DEV = N.CPU_OUT


def mean(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def macro_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    total = 0.0
    for c in range(CLASSES):
        is_pred, is_true = pred == c, truth == c
        tp = int(np.count_nonzero(is_pred & is_true))
        fp = int(np.count_nonzero(is_pred & ~is_true))
        fn = int(np.count_nonzero(~is_pred & is_true))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return total / CLASSES


def score(pred: np.ndarray, truth: np.ndarray, label: str) -> tuple[float, float]:
    if pred.shape != truth.shape or pred.ndim != 1 or truth.size == 0:
        raise ValueError(f"{label}: prediction and truth shapes differ")
    if pred.dtype.kind not in "iu" or np.any(pred < 0) or np.any(pred >= CLASSES):
        raise ValueError(f"{label}: predictions must be integer labels 0..3")
    if truth.dtype.kind not in "iu" or np.any(truth < 0) or np.any(truth >= CLASSES):
        raise ValueError(f"{label}: truth must be integer labels 0..3")
    return macro_f1(pred, truth), int(np.count_nonzero(pred == truth)) / truth.size


def quarters(year: int, quarter: str | None) -> tuple[str, ...]:
    if year not in N.YEARS or quarter is not None and quarter not in {f"{year}Q{q}" for q in range(1, 5)}:
        raise ValueError("quarter must be in 2019Q1-2022Q4")
    return (quarter,) if quarter else tuple(f"{year}Q{q}" for q in range(1, 5))


def episode_keys(year: int, quarter: str | None) -> list[str]:
    return [f"{t}__{rs}__{s}" for t in quarters(year, quarter) for s in N.SUPPORT_SEEDS for rs in N.MODEL_SEEDS]


def summarize_scores(episodes: dict[str, tuple[float, float]], year: int, quarter: str | None) -> dict:
    expected = episode_keys(year, quarter)
    if set(episodes) != set(expected):
        raise ValueError(f"{year}: missing or unexpected episodes: {sorted(set(expected) ^ set(episodes))[:5]}")
    cells = {}
    for rs in N.MODEL_SEEDS:
        for s in N.SUPPORT_SEEDS:
            values = [episodes[f"{t}__{rs}__{s}"] for t in quarters(year, quarter)]
            cells[f"{rs}/{s}"] = {"macro_f1": mean([v[0] for v in values]), "accuracy": mean([v[1] for v in values])}
    return {"macro_f1": mean([v["macro_f1"] for v in cells.values()]),
            "accuracy": mean([v["accuracy"] for v in cells.values()]), "episodes": len(episodes), "cells": cells}


def checked(stem: Path) -> tuple[dict, Path]:
    record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    arrays = stem.parent / f"{stem.name}_arrays.npz"
    if N.sha256(arrays) != record["arrays_sha256"]:
        raise ValueError(f"{arrays.name} is not the file its record names")
    return record, arrays


def references(years: tuple[int, ...], quarter: str | None) -> tuple[dict, dict]:
    """BRACE and the published TabPFN v2 arms from the records, and v2 per structure and decoder from the stored
    posteriors."""
    arms_record = json.loads((ROOT / "results/dev/arms_dev.json").read_text(encoding="utf-8"))
    if N.sha256(ROOT / "results/dev/arms_dev.npz") != arms_record["arrays_sha256"]:
        raise ValueError("arms_dev.npz is not the file its record names")
    brace_record, brace_path = checked(DEV / "brace_frozen")
    rows = {name: arms_record["arm_order"].index(name) for name in ARMS}
    names = ("BRACE",) + ARMS + tuple(f"v2 {st}+{dec}" for st in N.STRUCTURES for dec in DECODERS)
    result = {year: {name: {} for name in names} for year in years}
    agree = {st: 0 for st in ("lag", "sl")}
    with np.load(ROOT / "results/dev/arms_dev.npz") as arms, np.load(brace_path) as brace:
        for year in years:
            _, tab_path = checked(DEV / f"tabpfn_{year}")
            _, cpu_path = checked(DEV / f"cpu_{year}")
            with np.load(tab_path) as tab, np.load(cpu_path) as cpu:
                for key in episode_keys(year, quarter):
                    t, _, s = key.split("__")
                    truth = arms[f"truth__{t}__{s}"]
                    for name in ARMS:
                        value = score(arms[f"pred__{key}"][rows[name]], truth, f"{name} {key}")
                        if value != tuple(arms_record["arms"][name]["episodes"][key]):
                            raise ValueError(f"{name} {key}: score differs from its record")
                        result[year][name][key] = value
                    value = score(brace[f"pred__{key}"], truth, f"BRACE {key}")
                    recorded = brace_record["episodes"][key]
                    if value != (recorded["mf1"], recorded["acc"]):
                        raise ValueError(f"BRACE {key}: score differs from its record")
                    result[year]["BRACE"][key] = value
                    for st in N.STRUCTURES:
                        post, oof = tab[f"q__TabPFN-{st}__{key}"], tab[f"o__TabPFN-{st}__{key}"]
                        for dec, pred in N.decode(post, oof, cpu[f"ys__{t}__{s}"].astype(np.int64)).items():
                            result[year][f"v2 {st}+{dec}"][key] = score(pred, truth, f"v2 {st} {key}")
                        if st in agree:
                            arm = arms[f"pred__{key}"][rows[f"TabPFN-{st}+Dinf"]]
                            agree[st] += bool(np.array_equal(post.argmax(axis=1), arm))
    sources = {"arms": "results/dev/arms_dev.json", "brace": "results/raw/runs/brace_dev_20260925_170858/out",
               "v2_dinf_equal_to_arm": agree}
    return result, sources


def compare(new: dict, reference: dict) -> dict:
    d = {cell: new["cells"][cell]["macro_f1"] - reference["cells"][cell]["macro_f1"] for cell in new["cells"]}
    return {"d_by_cell": d, "mean_d": mean(list(d.values())), "cells_positive": sum(x > 0 for x in d.values())}


def summarize(run_dir: Path, quarter: str | None) -> dict:
    years = (int(quarter[:4]),) if quarter else N.YEARS
    models = tuple(m for m in MODELS if any((run_dir / f"new_tfm_{m}_{y}.json").exists() for y in years))
    if not models:
        raise ValueError("no new-model records in the run directory")
    episodes, sources = references(years, quarter)
    refs = {y: {name: summarize_scores(scores, y, quarter) for name, scores in episodes[y].items()} for y in years}
    results = {}
    for model in models:
        results[model] = {}
        for year in years:
            record, array_path = checked(run_dir / f"new_tfm_{model}_{year}")
            if (record["model"], record["year"]) != (model, year):
                raise ValueError(f"new_tfm_{model}_{year}.json: model or year differs")
            if record["weight_sha256"] != WEIGHTS[model]:
                raise ValueError(f"new_tfm_{model}_{year}.json: not the pinned {model} weights")
            keys = episode_keys(year, quarter)
            scores = {(st, dec): {} for st in N.STRUCTURES for dec in DECODERS}
            with np.load(array_path) as arrays, np.load(ROOT / "results/dev/arms_dev.npz") as arms:
                if quarter is None:
                    expected = {f"pred__{st}__{dec}__{key}" for st, dec in scores for key in keys}
                    if {name for name in arrays.files if name.startswith("pred__")} != expected:
                        raise ValueError(f"{array_path.name}: missing or unexpected prediction keys")
                for key in keys:
                    t, _, s = key.split("__")
                    truth = arms[f"truth__{t}__{s}"]
                    for st, dec in scores:
                        name = f"pred__{st}__{dec}__{key}"
                        scores[st, dec][key] = score(arrays[name], truth, f"{model} {name}")
            results[model][str(year)] = {}
            for st, dec in scores:
                current = summarize_scores(scores[st, dec], year, quarter)
                versus = ("BRACE",) + ARMS + (f"v2 {st}+{dec}",)
                current["versus"] = {name: compare(current, refs[year][name]) for name in versus}
                results[model][str(year)][f"{st}+{dec}"] = current
    run = run_dir.resolve()
    return {"years": list(years), "quarter": quarter, "models": list(models),
            "run": run.relative_to(ROOT).as_posix() if run.is_relative_to(ROOT) else run.name,
            "difference": "new minus reference", "sources": sources,
            "references": {str(y): refs[y] for y in years}, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--quarter", choices=[f"{y}Q{q}" for y in N.YEARS for q in range(1, 5)])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.quarter and args.output is None:
        parser.error("--quarter needs --output")
    output = args.output or ROOT / "results/new_tfm/summary.json"
    if output.exists():
        raise SystemExit(f"{output}: a record is never overwritten")
    result = summarize(args.run_dir, args.quarter)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("model | inputs+decoder | year | Macro-F1 | d vs v2 | d vs BRACE | d vs TabPFN-lag+Dinf")
    for model, by_year in result["results"].items():
        for year, by_arm in by_year.items():
            for arm, r in by_arm.items():
                v = r["versus"]
                st, dec = arm.split("+", 1)
                print(f"{model} | {arm} | {year} | {r['macro_f1']:.4f} | {v[f'v2 {st}+{dec}']['mean_d']:+.4f}"
                      f" | {v['BRACE']['mean_d']:+.4f} | {v['TabPFN-lag+Dinf']['mean_d']:+.4f}")
    print("v2 Dinf equal to the arms record, episodes:", result["sources"]["v2_dinf_equal_to_arm"])


if __name__ == "__main__":
    main()
