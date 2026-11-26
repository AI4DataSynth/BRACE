"""Run newer tabular classifiers on the saved development episodes.

The self-check reuses this inference path with the pinned earlier checkpoint before any new run.
"""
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

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "frozen" / "BRACE_2023_20260928"
sys.path.insert(0, str(FROZEN))
import brace_stack as K  # noqa: E402
import brace_tabpfn as T  # noqa: E402
import mainline_m1 as M  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
STRUCTURES = ("lag", "sl", "hs1")
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
CPU_OUT = ROOT / "results" / "raw" / "runs" / "brace_dev_20260925_170858" / "out"
PINNED_V2_SHA256 = T.CKPT_SHA256
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_year(year: int) -> None:
    if year not in YEARS:
        raise SystemExit(f"year must be one of {YEARS}")


def check_environment() -> str:
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit():
        raise SystemExit("CUDA_VISIBLE_DEVICES must name one physical GPU")
    for name in THREAD_VARS:
        if int(os.environ.get(name, "0")) not in (1, 2, 3, 4):
            raise SystemExit(f"{name} must be between 1 and 4")
    if not hasattr(os, "getpriority") or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise SystemExit("the process must run at nice 10 or lower priority")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA device must be visible")
    torch.set_num_threads(4)
    return gpu


def classifier(model: str, weights: Path, rs: int):
    if model == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(model_path=str(weights), device="cuda", random_state=rs)
    if model == "tabpfn25":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2_5, model_path=str(weights), device="cuda", random_state=rs)
    if model == "v2":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(model_path=str(weights), device="cuda", random_state=rs, n_jobs=4)
    raise ValueError(model)


def fit_predict(model: str, weights: Path, rs: int, x: np.ndarray, y: np.ndarray,
                test: np.ndarray, where: str) -> np.ndarray:
    clf = classifier(model, weights, rs).fit(x, y)
    if list(clf.classes_) != [0, 1, 2, 3]:
        raise RuntimeError(f"{where}: classes {clf.classes_}")
    post = np.asarray(clf.predict_proba(test), dtype=np.float64)
    if post.shape != (len(test), 4) or not np.isfinite(post).all():
        raise RuntimeError(f"{where}: invalid posterior shape or value")
    return post


def context(x_h: np.ndarray | None, y_h: np.ndarray | None, xs: np.ndarray, ys: np.ndarray,
            rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x_h is None:
        return xs[rows], ys[rows]
    return np.vstack([x_h, xs[rows]]), np.concatenate([y_h, ys[rows]])


def infer(model: str, weights: Path, rs: int, rows: tuple, support: np.ndarray, query: np.ndarray,
          ys: np.ndarray, fold: np.ndarray, where: str) -> tuple[np.ndarray, np.ndarray]:
    x_t, x_h, y_h = rows
    xs = x_t[support]
    all_rows = np.arange(len(ys))
    x, y = context(x_h, y_h, xs, ys, all_rows)
    post = fit_predict(model, weights, rs, x, y, x_t[query], where)
    oof = np.empty((len(ys), 4), dtype=np.float64)
    for k in range(5):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        x, y = context(x_h, y_h, xs, ys, train)
        oof[test] = fit_predict(model, weights, rs, x, y, xs[test], f"{where}/fold {k}")
    return post, oof


def episode(cpu: dict, t: str, s: int, n_banks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support = cpu[f"support__{t}__{s}"].astype(np.int64)
    query = cpu[f"query__{t}__{s}"].astype(np.int64)
    ys = cpu[f"ys__{t}__{s}"].astype(np.int64)
    fold = cpu[f"fold__{t}__{s}"].astype(np.int64)
    if (len(support) + len(query) != n_banks or len(np.unique(np.r_[support, query])) != n_banks
            or len(ys) != len(support) or len(fold) != len(support) or set(fold) != set(range(5))
            or set(ys) != set(range(4))):
        raise RuntimeError(f"{t}/{s}: invalid saved episode")
    return support, query, ys, fold


def decode(post: np.ndarray, oof: np.ndarray, ys: np.ndarray) -> dict[str, np.ndarray]:
    calibrated, _ = K.bcts_exact(post, oof, ys)
    return {"Dinf": post.argmax(axis=1), "BCTS+Wopt10": K.wopt(calibrated)[0]}


def source_hashes(data_dir: Path, year: int) -> dict[str, str]:
    quarters = {"2016Q1", "2016Q2"}
    for t in M.quarters_of(year):
        q = M.previous_quarter(t)
        for _ in range(4):
            quarters.add(q)
            q = M.previous_quarter(q)
    files = {f"nodes/{q}.csv": sha256(data_dir / "nodes" / f"{q}.csv") for q in sorted(quarters)}
    files["edges/edge_2016Q2.csv"] = sha256(data_dir / "edges" / "edge_2016Q2.csv")
    return files


def record_environment(model: str, gpu: str) -> dict:
    import scipy
    import sklearn
    import torch
    return {"host": "server-a", "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
            "package": version("tabicl" if model == "tabicl" else "tabpfn"),
            "device": torch.cuda.get_device_name(0), "gpu_index": gpu,
            "threads": {v: os.environ[v] for v in THREAD_VARS}}


def run(args: argparse.Namespace) -> None:
    check_year(args.year)
    if args.model not in ("tabicl", "tabpfn25"):
        raise SystemExit("run requires tabicl or tabpfn25")
    gpu = check_environment()
    if not args.weights.is_file():
        raise SystemExit("weights file is missing")
    stem = args.output_dir / f"new_tfm_{args.model}_{args.year}"
    if stem.with_suffix(".json").exists() or stem.parent.joinpath(stem.name + "_arrays.npz").exists():
        raise SystemExit("run output already exists")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    cpu_path = args.cpu_dir / f"cpu_{args.year}_arrays.npz"
    with np.load(cpu_path) as z:
        cpu = {k: z[k] for k in z.files if k.startswith(("support__", "query__", "ys__", "fold__"))}
    frames = M.Frames(args.data_dir)
    arrays, cells = {}, []
    for t in M.quarters_of(args.year):
        row_sets = {st: T.inputs(frames, t, st) for st in STRUCTURES}
        for s in SUPPORT_SEEDS:
            support, query, ys, fold = episode(cpu, t, s, len(frames.ids))
            for st, rows in row_sets.items():
                for rs in MODEL_SEEDS:
                    t0 = time.monotonic()
                    key = f"{st}__{t}__{rs}__{s}"
                    post, oof = infer(args.model, args.weights, rs, rows, support, query, ys, fold, key)
                    arrays[f"q__{key}"], arrays[f"o__{key}"] = post, oof
                    for decoder, pred in decode(post, oof, ys).items():
                        arrays[f"pred__{st}__{decoder}__{t}__{rs}__{s}"] = pred.astype(np.int8)
                    cells.append({"structure": st, "quarter": t, "model_seed": rs, "support_seed": s,
                                  "seconds": round(time.monotonic() - t0, 3)})
                    print(json.dumps(cells[-1]), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    array_path = stem.parent / f"{stem.name}_arrays.npz"
    np.savez_compressed(array_path, **arrays)
    rec = {"model": args.model, "year": args.year, "structures": list(STRUCTURES),
           "decoders": ["Dinf", "BCTS+Wopt10"], "cells": cells, "episodes": 36,
           "input_sha256": {f"cpu_{args.year}_arrays.npz": sha256(cpu_path),
                            **source_hashes(args.data_dir, args.year)},
           "code_sha256": {p.name: sha256(p) for p in (Path(__file__), FROZEN / "brace_tabpfn.py",
                                                   FROZEN / "brace_stack.py", FROZEN / "mainline_m1.py")},
           "weight_sha256": sha256(args.weights), "weight_file": args.weights.name,
           "environment": record_environment(args.model, gpu), "started_at_utc": started_at,
           "seconds": round(time.monotonic() - started, 3), "arrays_sha256": sha256(array_path)}
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": stem.name, "cells": len(cells), "seconds": rec["seconds"]}), flush=True)


def selfcheck(args: argparse.Namespace) -> None:
    check_year(args.year)
    gpu = check_environment()
    if sha256(args.weights) != PINNED_V2_SHA256 or version("tabpfn") != T.TABPFN_VERSION:
        raise SystemExit("earlier checkpoint or package differs from the pinned record")
    t = f"{args.year}Q{args.quarter}"
    if args.quarter not in (1, 2, 3, 4):
        raise SystemExit("quarter must be 1, 2, 3 or 4")
    with np.load(args.cpu_dir / f"cpu_{args.year}_arrays.npz") as z:
        cpu = {k: z[k] for k in z.files if f"__{t}__" in k and
               k.startswith(("support__", "query__", "ys__", "fold__"))}
    with np.load(args.cpu_dir / f"tabpfn_{args.year}_arrays.npz") as z:
        archived = {k: z[k] for k in z.files if f"__{t}__" in k and k.startswith(("q__", "o__"))}
    with np.load(ROOT / "results" / "dev" / "arms_dev.npz") as z:
        arm_predictions = {k: z[k] for k in z.files if f"__{t}__" in k and k.startswith("pred__")}
    arm_order = json.loads((ROOT / "results" / "dev" / "arms_dev.json").read_text(encoding="utf-8"))["arm_order"]
    frames = M.Frames(args.data_dir)
    rows = {st: T.inputs(frames, t, st) for st in STRUCTURES}
    checks = []
    for s in SUPPORT_SEEDS:
        support, query, ys, fold = episode(cpu, t, s, len(frames.ids))
        for st in STRUCTURES:
            for rs in MODEL_SEEDS:
                key = f"{t}__{rs}__{s}"
                post, oof = infer("v2", args.weights, rs, rows[st], support, query, ys, fold, f"{st}/{key}")
                again_q, again_o = infer("v2", args.weights, rs, rows[st], support, query, ys, fold,
                                         f"{st}/{key}/repeat")
                noise = max(float(np.abs(post - again_q).max()), float(np.abs(oof - again_o).max()))
                archived_q, archived_o = (archived[f"{prefix}__TabPFN-{st}__{key}"] for prefix in ("q", "o"))
                difference = max(float(np.abs(post - archived_q).max()), float(np.abs(oof - archived_o).max()))
                tolerance = max(4 * noise, 1e-6)
                if difference > tolerance:
                    raise RuntimeError(f"{st}/{key}: posterior difference {difference} > {tolerance}")
                if st in ("lag", "sl"):
                    row = arm_predictions[f"pred__{key}"][arm_order.index(f"TabPFN-{st}+Dinf")]
                    if not np.array_equal(archived_q.argmax(axis=1), row):
                        raise RuntimeError(f"{st}/{key}: archived posterior fails arm decode")
                    differing = int(np.count_nonzero(post.argmax(axis=1) != row))
                    if differing:
                        raise RuntimeError(f"{st}/{key}: Dinf differs in {differing} rows")
                else:
                    differing = None
                checks.append({"structure": st, "key": key, "repeat_noise": noise,
                               "archive_difference": difference, "tolerance": tolerance,
                               "dinf_differing_banks": differing})
                print(json.dumps(checks[-1]), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"selfcheck_{t}.json"
    if out.exists():
        raise SystemExit("self-check record already exists")
    out.write_text(json.dumps({"year": args.year, "quarter": t, "cells": checks,
                               "environment": record_environment("v2", gpu),
                               "code_sha256": sha256(Path(__file__)), "weight_sha256": sha256(args.weights)},
                              indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selfcheck": "passed", "quarter": t, "cells": len(checks),
                      "dinf_cells": sum(x["dinf_differing_banks"] is not None for x in checks)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "selfcheck"):
        p = sub.add_parser(command)
        p.add_argument("--year", type=int, required=True)
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--cpu-dir", type=Path, default=CPU_OUT)
        p.add_argument("--weights", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        if command == "run":
            p.add_argument("--model", choices=("tabicl", "tabpfn25"), required=True)
        else:
            p.add_argument("--quarter", type=int, default=1)
    args = parser.parse_args()
    (run if args.command == "run" else selfcheck)(args)


if __name__ == "__main__":
    main()
