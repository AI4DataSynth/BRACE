"""Run LimiX-16M on saved interbank credit-rating episodes (2019-2023)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from limix_wrapper import LimiXClassifierAdapter, get_predictor, sha256_file

YEARS = (2019, 2020, 2021, 2022, 2023)
STRUCTURES = ("lag", "sl", "hs1", "hssl")
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def infer(predictor, rs: int, rows: tuple, support: np.ndarray, query: np.ndarray,
          ys: np.ndarray, fold: np.ndarray, where: str) -> tuple[np.ndarray, np.ndarray]:
    x_t, x_h, y_h = rows
    xs = x_t[support]

    def build_ctx(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if x_h is None:
            return xs[idx], ys[idx]
        return np.vstack([x_h, xs[idx]]), np.concatenate([y_h, ys[idx]])

    x_full, y_full = build_ctx(np.arange(len(ys)))
    post = LimiXClassifierAdapter(predictor, rs).fit(x_full, y_full).predict_proba(x_t[query])
    oof = np.empty((len(ys), 4), dtype=np.float64)
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        x_f, y_f = build_ctx(tr)
        oof[te] = LimiXClassifierAdapter(predictor, rs).fit(x_f, y_f).predict_proba(xs[te])
    if post.shape != (len(query), 4) or oof.shape != (len(ys), 4):
        raise RuntimeError(f"{where}: invalid posterior shapes {post.shape} / {oof.shape}")
    if not (np.isfinite(post).all() and np.isfinite(oof).all()):
        raise RuntimeError(f"{where}: non-finite posteriors")
    return post, oof


def episode(cpu: dict, t: str, s: int, n_banks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support = cpu[f"support__{t}__{s}"].astype(np.int64)
    query = cpu[f"query__{t}__{s}"].astype(np.int64)
    ys = cpu[f"ys__{t}__{s}"].astype(np.int64)
    fold = cpu[f"fold__{t}__{s}"].astype(np.int64)
    if (
        len(support) + len(query) != n_banks
        or len(np.unique(np.r_[support, query])) != n_banks
        or len(ys) != len(support)
        or len(fold) != len(support)
        or set(fold) != set(range(5))
        or set(ys) != set(range(4))
    ):
        raise RuntimeError(f"{t}/{s}: invalid episode partition or labels")
    return support, query, ys, fold


def source_hashes(data_dir: Path, year: int, prev_q_fn, quarters_fn) -> dict[str, str]:
    quarters = {"2016Q1", "2016Q2"}
    for t in quarters_fn(year):
        q = prev_q_fn(t)
        for _ in range(4):
            quarters.add(q)
            q = prev_q_fn(q)
    files = {f"nodes/{q}.csv": sha256_file(data_dir / "nodes" / f"{q}.csv") for q in sorted(quarters)}
    files["edges/edge_2016Q2.csv"] = sha256_file(data_dir / "edges" / "edge_2016Q2.csv")
    return files


def valid_existing(stem: Path) -> bool:
    rec_p = stem.with_suffix(".json")
    arr_p = stem.parent / f"{stem.name}_arrays.npz"
    if not (rec_p.is_file() and arr_p.is_file()):
        return False
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    return rec.get("arrays_sha256") == sha256_file(arr_p) and len(rec.get("cells", [])) == 144


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-brace", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    args = parser.parse_args()

    sys.path.insert(0, str(args.frozen_brace.resolve()))
    import brace_stack as K
    import brace_tabpfn as T
    import mainline_m1 as M
    import scipy
    import sklearn
    import torch

    for var in THREAD_VARS:
        os.environ.setdefault(var, "4")
    torch.set_num_threads(4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictor = get_predictor(args.repo_dir, args.weights, args.config_path, device="cuda")
    repo_commit = subprocess.check_output(["git", "-C", str(args.repo_dir), "rev-parse", "HEAD"], text=True).strip()
    cpu_meta = json.loads((args.cpu_dir / "cpu_source_sha256.json").read_text(encoding="utf-8"))
    frames = M.Frames(args.data_dir)

    for year in args.years:
        stem = args.output_dir / f"limix_{year}"
        if valid_existing(stem):
            print(json.dumps({"skip_existing_year": year}), flush=True)
            continue

        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        ep_path = args.cpu_dir / f"cpu_{year}_episodes.npz"
        with np.load(ep_path) as z:
            cpu = {k: z[k] for k in z.files if k.startswith(("support__", "query__", "ys__", "fold__"))}

        arrays, cells, repeat = {}, [], {}
        torch.cuda.reset_peak_memory_stats()
        for t in M.quarters_of(year):
            row_sets = {st: T.inputs(frames, t, st) for st in STRUCTURES}
            for s in SUPPORT_SEEDS:
                support, query, ys, fold = episode(cpu, t, s, len(frames.ids))
                for st in STRUCTURES:
                    rows = row_sets[st]
                    for rs in MODEL_SEEDS:
                        t0 = time.monotonic()
                        key = f"{t}__{rs}__{s}"
                        post, oof = infer(predictor, rs, rows, support, query, ys, fold, f"{st}/{key}")
                        if st not in repeat:
                            again_post, again_oof = infer(predictor, rs, rows, support, query, ys, fold, f"{st}/{key}/repeat")
                            repeat[st] = {
                                "cell": key,
                                "max_abs_diff": max(
                                    float(np.abs(post - again_post).max()),
                                    float(np.abs(oof - again_oof).max()),
                                ),
                            }
                        arrays[f"q__LimiX-{st}__{key}"] = post
                        arrays[f"o__LimiX-{st}__{key}"] = oof
                        calibrated, _ = K.bcts_exact(post, oof, ys)
                        for decoder, pred in (("Dinf", post.argmax(axis=1)), ("BCTS+Wopt10", K.wopt(calibrated)[0])):
                            arrays[f"pred__{st}__{decoder}__{key}"] = pred.astype(np.int8)
                        cells.append({"structure": st, "quarter": t, "model_seed": rs, "support_seed": s, "seconds": round(time.monotonic() - t0, 3)})
                print(json.dumps({"year": year, "quarter": t, "support_seed": s, "cells": len(cells)}), flush=True)

        array_path = stem.parent / f"{stem.name}_arrays.npz"
        np.savez_compressed(array_path, **arrays)
        rec = {
            "model": "limix-16m",
            "year": year,
            "structures": list(STRUCTURES),
            "decoders": ["Dinf", "BCTS+Wopt10"],
            "cells": cells,
            "episodes": 36,
            "repeat": repeat,
            "cpu_arrays_sha256": cpu_meta[str(year)]["sha256"],
            "cpu_episodes_sha256": sha256_file(ep_path),
            "panel_sha256": source_hashes(args.data_dir, year, M.previous_quarter, M.quarters_of),
            "weight_sha256": sha256_file(args.weights),
            "weight_file": args.weights.name,
            "config_sha256": sha256_file(args.config_path),
            "repo_commit": repo_commit,
            "environment": {
                "host": "colab",
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            },
            "started_at_utc": started_at,
            "seconds": round(time.monotonic() - started, 3),
            "arrays_sha256": sha256_file(array_path),
        }
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"written": stem.name, "year": year, "seconds": rec["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
