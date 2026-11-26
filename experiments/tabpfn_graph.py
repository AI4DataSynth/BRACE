"""Neighbour features for the pinned tabular classifier on development episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "frozen" / "BRACE_2023_20260928"
sys.path.insert(0, str(FROZEN))
import brace_components as V  # noqa: E402
import brace_stack as K  # noqa: E402
import brace_tabpfn as T  # noqa: E402
import mainline_m1 as M  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
ARCHIVE = ROOT / "results" / "raw" / "runs" / "brace_dev_20260925_170858" / "out"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_year(year: int) -> None:
    if year not in YEARS:
        raise SystemExit(f"year must be one of {YEARS}")


def check_environment(weights: Path) -> str:
    import sklearn
    import torch

    if (version("tabpfn"), sklearn.__version__) != (T.TABPFN_VERSION, T.SKLEARN_VERSION):
        raise SystemExit("package versions differ from the pinned run")
    if sha256(weights) != T.CKPT_SHA256:
        raise SystemExit("checkpoint checksum differs from the pinned run")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit() or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one physical GPU must be visible")
    if any(int(os.environ.get(name, "0")) not in (1, 2, 3, 4) for name in THREAD_VARS):
        raise SystemExit("CPU thread limits must be between 1 and 4")
    if not hasattr(os, "getpriority") or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise SystemExit("process priority must be nice 10 or lower")
    torch.set_num_threads(4)
    return gpu


def graph_rows(data_dir: Path, frames: M.Frames, quarter: str, lag: np.ndarray) -> tuple[np.ndarray, Path]:
    """Append one-hop means, previous-label frequencies, log degree and an isolate flag."""
    graph_q = M.previous_quarter(quarter)
    edge_path = data_dir / "edges" / f"edge_{graph_q}.csv"
    edge = pd.read_csv(edge_path, usecols=["Sourceid", "Targetid"])
    ids = np.asarray(frames.ids)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise RuntimeError("graph node IDs do not match feature-row positions")
    a = edge["Sourceid"].to_numpy(np.int64)
    b = edge["Targetid"].to_numpy(np.int64)
    if (a < 0).any() or (b < 0).any() or (a >= len(ids)).any() or (b >= len(ids)).any():
        raise RuntimeError(f"{graph_q}: graph endpoint outside the bank universe")
    keep = a != b
    pairs = np.unique(np.stack([np.minimum(a, b)[keep], np.maximum(a, b)[keep]], axis=1), axis=0)
    u, v = pairs[:, 0], pairs[:, 1]
    degree = np.bincount(np.r_[u, v], minlength=len(ids))
    totals = np.zeros_like(lag, dtype=np.float64)
    np.add.at(totals, u, lag[v])
    np.add.at(totals, v, lag[u])
    label = frames.y(graph_q)
    if (label < 0).any() or (label > 3).any():
        raise RuntimeError(f"{graph_q}: invalid previous-quarter label")
    counts = np.zeros((len(ids), 4), dtype=np.float64)
    np.add.at(counts, (u, label[v]), 1.0)
    np.add.at(counts, (v, label[u]), 1.0)
    divisor = np.maximum(degree, 1)[:, None]
    extra = np.hstack([totals / divisor, counts / divisor, np.log1p(degree)[:, None],
                       (degree == 0)[:, None].astype(np.float64)]).astype(np.float32)
    return np.hstack([lag, extra]), edge_path


def episode(cpu: dict, quarter: str, seed: int, size: int) -> tuple[np.ndarray, ...]:
    support = cpu[f"support__{quarter}__{seed}"].astype(np.int64)
    query = cpu[f"query__{quarter}__{seed}"].astype(np.int64)
    ys = cpu[f"ys__{quarter}__{seed}"].astype(np.int64)
    fold = cpu[f"fold__{quarter}__{seed}"].astype(np.int64)
    truth = cpu[f"truthq__{quarter}__{seed}"].astype(np.int64)
    if (len(support) == 0 or len(support) > 400 or len(support) + len(query) != size
            or not np.array_equal(np.sort(np.r_[support, query]), np.arange(size))
            or len(ys) != len(support) or len(fold) != len(support) or len(truth) != len(query)
            or len(np.unique(ys)) != 4 or set(fold) != set(range(5))):
        raise RuntimeError(f"{quarter}/{seed}: invalid archived episode")
    return support, query, ys, fold, truth


def split_for(ys: np.ndarray, fold: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    split = V.folds(ys)
    if len(split) != 5 or any(not np.array_equal(fold[test], np.full(len(test), k))
                              for k, (_, test) in enumerate(split)):
        raise RuntimeError("archived fold assignment differs from the frozen split")
    return split


def infer(weights: Path, rs: int, rows: np.ndarray, support: np.ndarray, query: np.ndarray,
          ys: np.ndarray, fold: np.ndarray, where: str) -> tuple[np.ndarray, np.ndarray]:
    return T.query_and_oof(str(weights), rs, rows, None, None, support, query, ys,
                           split_for(ys, fold), where)


def decode(post: np.ndarray, oof: np.ndarray, ys: np.ndarray) -> dict[str, np.ndarray]:
    calibrated, _ = K.bcts_exact(post, oof, ys)
    return {"Dinf": post.argmax(axis=1), "BCTS+Wopt10": K.wopt(calibrated)[0]}


def load_cpu(cpu_dir: Path, year: int) -> dict[str, np.ndarray]:
    check_year(year)
    with np.load(cpu_dir / f"cpu_{year}_arrays.npz") as archive:
        return {name: archive[name] for name in archive.files if name.startswith(
            ("support__", "query__", "ys__", "fold__", "truthq__", "prev__"))}


def environment(gpu: str) -> dict:
    import scipy
    import sklearn
    import torch

    return {"host": "server-a", "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
            "tabpfn": version("tabpfn"), "device": torch.cuda.get_device_name(0), "gpu_index": gpu,
            "threads": {name: os.environ[name] for name in THREAD_VARS}}


def source_hashes(data_dir: Path, year: int) -> dict[str, str]:
    quarters = {"2016Q1", "2016Q2"}
    edge_quarters = {"2016Q2"}
    for quarter in M.quarters_of(year):
        current = M.previous_quarter(quarter)
        for _ in range(4):
            quarters.add(current)
            current = M.previous_quarter(current)
        edge_quarters.update((M.previous_quarter(quarter),
                              M.previous_quarter(M.previous_quarter(quarter))))
    paths = [data_dir / "nodes" / f"{quarter}.csv" for quarter in sorted(quarters)]
    paths.extend(data_dir / "edges" / f"edge_{quarter}.csv" for quarter in sorted(edge_quarters))
    return {str(path.relative_to(data_dir)).replace("\\", "/"): sha256(path) for path in paths}


def run(args: argparse.Namespace) -> None:
    check_year(args.year)
    gpu = check_environment(args.weights)
    stem = args.output_dir / f"tabpfn_graph_{args.year}"
    if stem.with_suffix(".json").exists() or Path(f"{stem}_arrays.npz").exists():
        raise SystemExit("refusing to overwrite an existing year")
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    cpu_path = args.cpu_dir / f"cpu_{args.year}_arrays.npz"
    cpu = load_cpu(args.cpu_dir, args.year)
    frames = M.Frames(args.data_dir)
    arrays = {}
    edges = {}
    cells = []
    scores = {"Dinf": [], "BCTS+Wopt10": []}
    for quarter in M.quarters_of(args.year):
        lag, _, _ = T.inputs(frames, quarter, "lag")
        rows, edge_path = graph_rows(args.data_dir, frames, quarter, lag)
        edges[f"edges/{edge_path.name}"] = sha256(edge_path)
        prev = cpu[f"prev__{quarter}"]
        if not np.array_equal(prev, frames.y(M.previous_quarter(quarter))):
            raise RuntimeError(f"{quarter}: previous labels differ from archive")
        for seed in M.SUPPORT_SEEDS:
            support, query, ys, fold, truth = episode(cpu, quarter, seed, len(frames.ids))
            for rs in M.MODEL_SEEDS:
                key = f"{quarter}__{rs}__{seed}"
                t0 = time.monotonic()
                post, oof = infer(args.weights, rs, rows, support, query, ys, fold, key)
                arrays[f"q__TabPFN-graph__{key}"] = post
                arrays[f"o__TabPFN-graph__{key}"] = oof
                for name, pred in decode(post, oof, ys).items():
                    arrays[f"pred__{name}__{key}"] = pred.astype(np.int8)
                    scores[name].append({"macro_f1": K.macro_f1(pred, truth),
                                         "accuracy": K.accuracy(pred, truth)})
                cells.append({"quarter": quarter, "model_seed": rs, "support_seed": seed,
                              "seconds": round(time.monotonic() - t0, 3)})
                print(json.dumps(cells[-1]), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    array_path = Path(f"{stem}_arrays.npz")
    np.savez_compressed(array_path, **arrays)
    source = {f"cpu_{args.year}_arrays.npz": sha256(cpu_path), **source_hashes(args.data_dir, args.year),
              **edges}
    code = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in (Path(__file__), FROZEN / "brace_tabpfn.py", FROZEN / "brace_stack.py",
                         FROZEN / "mainline_m1.py", FROZEN / "brace_components.py")}
    record = {"year": args.year, "episodes": len(cells), "cells": cells, "input_sha256": source,
              "scores": {name: {metric: float(np.mean([cell[metric] for cell in values]))
                                for metric in ("macro_f1", "accuracy")} for name, values in scores.items()},
              "code_sha256": code, "checkpoint_sha256": sha256(args.weights), "environment": environment(gpu),
              "started_at_utc": started, "seconds": round(time.monotonic() - start, 3),
              "arrays_sha256": sha256(array_path)}
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": stem.name, "episodes": len(cells), "seconds": record["seconds"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run",))
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
