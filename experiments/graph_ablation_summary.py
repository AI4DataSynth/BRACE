"""Graph models retrained on an edge variant against the same cells on the original graph, 2019-2022.

    python experiments/graph_ablation_summary.py \
        --tgar-original results/raw/reports/tgar_port/eval_tgar.json \
        --hft-original-1920 results/raw/reports/hftcrnet_port/y1920/eval_1920.json \
        --hft-original-dev results/raw/reports/hftcrnet_port/eval_dev.json \
        --variant TGAR empty_selfloop <run>/eval/tgar_empty_selfloop.json \
        --variant TGAR rewired <run>/eval/tgar_rewired.json \
        --variant HFT empty_selfloop <run>/eval/hftcrnet_empty_selfloop.json \
        --variant HFT rewired <run>/eval/hftcrnet_rewired.json \
        --output results/graph/graph_ablation_summary.json

<run> is results/raw/runs/graph_ablation_20260928_205316. Cells are (target quarter, model seed, support seed); TGAR
has three model seeds, HFTCRNet one. Each year's value is the mean over the four quarters of a cell, then over cells.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean


YEARS = tuple(range(2019, 2023))
SUPPORT_SEEDS = (43, 44, 45)
MODEL_SEEDS = {"TGAR": (0, 1, 2), "HFT": (0,)}
ARMS = {"TGAR": ("TGAR_last", "TGAR_support", "TGAR_oracle"),
        "HFT": ("HFT_last", "HFT_support", "HFT_oracle")}
METRICS = ("mf1", "acc")


def read_cells(path: Path) -> list[dict]:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    if any(cell["year"] not in YEARS or cell["quarter"][:4] != str(cell["year"])
           or cell["quarter"][-2:] not in ("Q1", "Q2", "Q3", "Q4") for cell in cells):
        raise ValueError(f"{path.name}: only 2019-2022 target quarters are allowed")
    return cells


def index_cells(cells: list[dict], method: str, model_seeds: tuple[int, ...]) -> dict:
    indexed = {}
    for cell in cells:
        model_seed, support_seed = cell["model_seed"], cell["support_seed"]
        if model_seed not in model_seeds:
            continue
        if support_seed not in SUPPORT_SEEDS:
            raise ValueError(f"unexpected support seed: {support_seed}")
        key = (cell["quarter"], model_seed, support_seed)
        if key in indexed:
            raise ValueError(f"duplicate evaluation cell: {key}")
        for arm in ARMS[method]:
            for metric in METRICS:
                float(cell["arms"][arm][metric])
        indexed[key] = cell
    expected = {(f"{year}Q{quarter}", model_seed, support_seed)
                for year in YEARS for quarter in range(1, 5)
                for model_seed in model_seeds for support_seed in SUPPORT_SEEDS}
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        extra = sorted(set(indexed) - expected)
        raise ValueError(f"{method}: incomplete evaluation cells; missing={missing[:5]}, extra={extra[:5]}")
    return indexed


def yearly_cells(indexed: dict, year: int, model_seed: int, support_seed: int, arm: str, metric: str) -> float:
    return fmean(indexed[(f"{year}Q{quarter}", model_seed, support_seed)]["arms"][arm][metric]
                 for quarter in range(1, 5))


def compare(original: dict, variant: dict, method: str) -> dict:
    output = {}
    for year in YEARS:
        output[str(year)] = {}
        for arm in ARMS[method]:
            readout = arm.split("_", 1)[1]
            cells = {}
            for model_seed in MODEL_SEEDS[method]:
                for support_seed in SUPPORT_SEEDS:
                    key = f"{model_seed}:{support_seed}"
                    baseline = {metric: yearly_cells(original, year, model_seed, support_seed, arm, metric)
                                for metric in METRICS}
                    changed = {metric: yearly_cells(variant, year, model_seed, support_seed, arm, metric)
                               for metric in METRICS}
                    cells[key] = {"original": baseline, "variant": changed,
                                  "delta": {metric: changed[metric] - baseline[metric] for metric in METRICS}}
            output[str(year)][readout] = {
                "original": {metric: fmean(item["original"][metric] for item in cells.values()) for metric in METRICS},
                "variant": {metric: fmean(item["variant"][metric] for item in cells.values()) for metric in METRICS},
                "delta": {metric: fmean(item["delta"][metric] for item in cells.values()) for metric in METRICS},
                "cells": cells,
            }
    return output


def build(tgar_original: Path, hft_original_1920: Path, hft_original_dev: Path,
          variants: list[tuple[str, str, Path]]) -> dict:
    originals = {"TGAR": index_cells(read_cells(tgar_original), "TGAR", MODEL_SEEDS["TGAR"]),
                 "HFT": index_cells(read_cells(hft_original_1920) + read_cells(hft_original_dev),
                                    "HFT", MODEL_SEEDS["HFT"])}
    output = {"years": list(YEARS), "metrics": {"mf1": "Macro-F1", "acc": "accuracy"}, "methods": {}}
    for method, name, path in variants:
        if method not in MODEL_SEEDS or not name:
            raise ValueError(f"invalid variant: {method}:{name}")
        by_method = output["methods"].setdefault(method, {})
        if name in by_method:
            raise ValueError(f"duplicate variant: {method}:{name}")
        changed = index_cells(read_cells(path), method, MODEL_SEEDS[method])
        by_method[name] = compare(originals[method], changed, method)
    if not variants:
        raise ValueError("at least one variant evaluation is required")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tgar-original", type=Path, required=True)
    parser.add_argument("--hft-original-1920", type=Path, required=True)
    parser.add_argument("--hft-original-dev", type=Path, required=True)
    parser.add_argument("--variant", nargs=3, action="append", metavar=("METHOD", "NAME", "EVAL"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = build(args.tgar_original, args.hft_original_1920, args.hft_original_dev,
                   [(method, name, Path(path)) for method, name, path in args.variant])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({method: {name: len(years) for name, years in variants.items()}
                      for method, variants in result["methods"].items()}))


if __name__ == "__main__":
    main()
