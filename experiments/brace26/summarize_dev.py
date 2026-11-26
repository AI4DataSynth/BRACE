"""Summarize a development-year stack against the archived BRACE predictions and base arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "interbank-rating"
sys.path.insert(0, str(PROJECT / "fdic_eval"))
sys.path.insert(0, str(PROJECT / "analysis"))

from analyze_fdic import set_reading  # noqa: E402
from recompute import accuracy, macro_f1  # noqa: E402
from weight_check import check_record_weight, load_expected_weights  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
ARMS_PATH = PROJECT / "results" / "dev" / "arms_dev.json"
DEFAULT_OUTPUT = HERE / "results" / "dev_summary.json"
CANDIDATE = "brace26"
BRACE25_ARRAYS = HERE.parent / "brace25" / "results" / "formal_deid" / "brace_frozen_arrays.npz"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DevArms:
    """The archived development scores and predictions in the evaluation layer's reading interface."""

    def __init__(self, path: Path):
        self.rec = json.loads(path.read_text(encoding="utf-8"))
        self.path = path
        self.npz_path = path.with_suffix(".npz")
        self.sha256 = {"json": sha256_file(path), "npz": sha256_file(self.npz_path)}
        if self.rec["arrays_sha256"] != self.sha256["npz"]:
            raise SystemExit("development arrays differ from their record")
        self.years = self.rec["years"]
        self.keys = [(t, int(rs), int(s)) for t, rs, s in
                     (key.split("__") for key in self.rec["episodes"])]
        self.order = list(self.rec["arm_order"])
        self.sets = {name: list(members) for name, members in self.rec["sets"].items()}
        self.mf1 = {}
        self.acc = {}
        for name in self.order:
            entries = self.rec["arms"][name]["episodes"]
            self.mf1[name] = {key: entries[f"{key[0]}__{key[1]}__{key[2]}"][0]
                              for key in self.keys if f"{key[0]}__{key[1]}__{key[2]}" in entries}
            self.acc[name] = {key: entries[f"{key[0]}__{key[1]}__{key[2]}"][1]
                             for key in self.keys if f"{key[0]}__{key[1]}__{key[2]}" in entries}
        self._arrays = np.load(self.npz_path)

    def truth(self, t: str, s: int) -> np.ndarray:
        return self._arrays[f"truth__{t}__{s}"].astype(np.int64)

    def pred(self, name: str, t: str, rs: int, s: int) -> np.ndarray:
        rows = self._arrays[f"pred__{t}__{rs}__{s}"]
        return rows[self.order.index(name)]

    def ep(self, names, years=None) -> dict:
        selected = set(self.years if years is None else years)
        return {key: {name: self.mf1[name][key] for name in names if key in self.mf1[name]}
                for key in self.keys if int(key[0][:4]) in selected}


def check_sources(record: dict, stack_dir: Path, source_dirs: dict[str, Path] | None = None,
                  expected: dict[str, str] | None = None) -> dict[str, str]:
    """Check each TabPFN source record, its array bytes, and its stack input hash."""
    declared = load_expected_weights() if expected is None else expected
    if "weight_sources" in record and record["weight_sources"] != declared:
        raise SystemExit("stack weight source declaration differs from the pinned manifest")
    directories = {"v26": stack_dir, **(source_dirs or {})}
    versions = {name.split("-")[1] for name in record["components"] if name.startswith("TabPFN-v")}
    if not versions and any(name.startswith("TabPFN-") for name in record["components"]):
        versions = {"v26"}
    if not versions:
        raise SystemExit("stack has no TabPFN component")
    verified = {}
    for year in YEARS:
        entry = record["inputs"].get(str(year), {})
        for version in sorted(versions):
            directory = directories.get(version)
            if directory is None:
                raise SystemExit(f"{version}/{year}: source directory is required")
            source = directory / f"tabpfn_{year}"
            source_record = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
            if source_record.get("stage") != "tabpfn" or source_record.get("year") != year:
                raise SystemExit(f"{version}/{year}: incorrect source record")
            check_record_weight(source_record, version, declared)
            array_sha = sha256_file(source.with_name(source.name + "_arrays.npz"))
            recorded_sha = source_record.get("arrays_sha256")
            input_sha = (entry.get("tabpfn") if record["stage"] == "stack"
                         else record["inputs"].get(f"{version}_{year}"))
            if array_sha != recorded_sha or recorded_sha != input_sha:
                raise SystemExit(f"{version}/{year}: TabPFN array hash mismatch")
            cpu_sha = (entry.get("cpu") if record["stage"] == "stack"
                       else record["inputs"].get(f"cpu_{year}"))
            if source_record.get("cpu_arrays_sha256") != cpu_sha:
                raise SystemExit(f"{version}/{year}: CPU source mismatch")
            verified[f"{version}_{year}"] = array_sha
    return verified


def read_stack_scores(stack_arrays: Path, arms: DevArms, name: str) -> tuple[dict, dict, int, dict]:
    stack_record = stack_arrays.with_name(stack_arrays.name.removesuffix("_arrays.npz") + ".json")
    record = json.loads(stack_record.read_text(encoding="utf-8"))
    if record.get("arrays_sha256") != sha256_file(stack_arrays):
        raise SystemExit(f"{name}: stack arrays differ from their record")
    if record.get("stage") not in ("stack", "restack") or record.get("mode") != "frozen" or record.get("years") != list(YEARS):
        raise SystemExit(f"{name}: expected a frozen stack over 2019-2022")
    keys = [f"{t}__{rs}__{s}" for t, rs, s in arms.keys]
    if len(keys) != 144 or set(record.get("episodes", {})) != set(keys):
        raise SystemExit(f"{name}: stack record does not cover 144 development episodes")
    scores, accuracies = {}, {}
    differences = 0
    with np.load(stack_arrays) as arrays:
        if set(arrays.files) != {f"pred__{key}" for key in keys}:
            raise SystemExit(f"{name}: stack arrays do not contain exactly 144 predictions")
        for t, rs, s in arms.keys:
            key = f"{t}__{rs}__{s}"
            pred = arrays[f"pred__{key}"]
            truth = arms.truth(t, s)
            if pred.shape != truth.shape or not np.isin(pred, [0, 1, 2, 3]).all():
                raise SystemExit(f"{name}/{key}: invalid prediction shape or label")
            differences += int(np.count_nonzero(pred != arms.pred("brace", t, rs, s)))
            ep = (t, rs, s)
            scores[ep] = macro_f1(pred, truth)
            accuracies[ep] = accuracy(pred, truth)
            if (scores[ep], accuracies[ep]) != (record["episodes"][key]["mf1"],
                                                  record["episodes"][key]["acc"]):
                raise SystemExit(f"{name}/{key}: score differs from predictions")
    return scores, accuracies, differences, record


def summarize(stack_arrays: Path, source_dirs: dict[str, Path] | None = None,
              brace25_arrays: Path = BRACE25_ARRAYS) -> dict:
    stack_arrays = stack_arrays.resolve()
    if not stack_arrays.name.endswith("_arrays.npz"):
        raise SystemExit("stack arrays must have an _arrays.npz suffix")
    stack_record = stack_arrays.with_name(stack_arrays.name.removesuffix("_arrays.npz") + ".json")
    arrays_sha256 = sha256_file(stack_arrays)
    arms = DevArms(ARMS_PATH)
    if arms.years != list(YEARS):
        raise SystemExit("development arms contain unexpected years")
    scores, accuracies, prediction_differences, record = read_stack_scores(stack_arrays, arms, CANDIDATE)
    sources = check_sources(record, stack_arrays.parent, source_dirs)
    brace25_arrays = brace25_arrays.resolve()
    base_scores, base_accuracies, _, _ = read_stack_scores(brace25_arrays, arms, "brace25")

    arms.mf1[CANDIDATE] = scores
    arms.acc[CANDIDATE] = accuracies
    arms.mf1["brace25"] = base_scores
    arms.acc["brace25"] = base_accuracies
    brace = set_reading(arms, CANDIDATE, "brace", ["brace"], list(YEARS))["years"]
    brace25 = set_reading(arms, CANDIDATE, "brace25", ["brace25"], list(YEARS))["years"]
    base = set_reading(arms, CANDIDATE, "base", arms.sets["base"], list(YEARS))["years"]
    yearly = {}
    for year in YEARS:
        selected = [k for k in arms.keys if int(k[0][:4]) == year]
        y = str(year)
        yearly[y] = {
            "episodes": len(selected),
            "macro_f1": sum(scores[k] for k in selected) / len(selected),
            "accuracy": sum(accuracies[k] for k in selected) / len(selected),
            "vs_brace": {k: brace[y][k] for k in ("d_by_cell", "mean_d", "cells_positive")},
            "vs_brace25": {k: brace25[y][k] for k in ("d_by_cell", "mean_d", "cells_positive")},
            "vs_base": base[y],
        }
    zero_cells = sum(value == 0 for y in yearly.values() for value in y["vs_brace"]["d_by_cell"].values())
    annual_diff = {str(year): yearly[str(year)]["macro_f1"] -
                   sum(base_scores[k] for k in arms.keys if int(k[0][:4]) == year) / yearly[str(year)]["episodes"]
                   for year in YEARS}
    annual_brace_diff = {str(year): yearly[str(year)]["macro_f1"] -
                         sum(arms.mf1["brace"][k] for k in arms.keys if int(k[0][:4]) == year) /
                         yearly[str(year)]["episodes"]
                         for year in YEARS}
    return {
        "years": list(YEARS),
        "candidate": CANDIDATE,
        "stack": {"file": stack_arrays.name, "arrays_sha256": arrays_sha256,
                  "record_sha256": sha256_file(stack_record)},
        "brace25": {"file": brace25_arrays.name, "arrays_sha256": sha256_file(brace25_arrays),
                    "record_sha256": sha256_file(brace25_arrays.with_name(
                        brace25_arrays.name.removesuffix("_arrays.npz") + ".json"))},
        "weight_sources": load_expected_weights(),
        "verified_tabpfn_inputs": sources,
        "development_arms": {"file": ARMS_PATH.name, **arms.sha256},
        "prediction_labels_different_from_brace": prediction_differences,
        "zero_difference_cells_vs_brace": zero_cells,
        "annual_macro_f1_difference_vs_brace25": annual_diff,
        "four_year_mean_difference_vs_brace25": sum(annual_diff.values()) / 4,
        "worst_year_difference_vs_brace25": min(annual_diff.values()),
        "annual_macro_f1_difference_vs_brace": annual_brace_diff,
        "four_year_mean_difference_vs_brace": sum(annual_brace_diff.values()) / 4,
        "worst_year_difference_vs_brace": min(annual_brace_diff.values()),
        "yearly": yearly,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack-arrays", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--v2-dir", type=Path)
    parser.add_argument("--v25-dir", type=Path)
    parser.add_argument("--v26-dir", type=Path)
    parser.add_argument("--brace25-arrays", type=Path, default=BRACE25_ARRAYS)
    args = parser.parse_args()
    source_dirs = {version: path for version, path in (("v2", args.v2_dir), ("v25", args.v25_dir),
                                                        ("v26", args.v26_dir)) if path is not None}
    result = summarize(args.stack_arrays, source_dirs, args.brace25_arrays)
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(args.output), "episodes": 144,
                      "labels_different_from_brace": result["prediction_labels_different_from_brace"],
                      "zero_difference_cells": result["zero_difference_cells_vs_brace"]}))


if __name__ == "__main__":
    main()
