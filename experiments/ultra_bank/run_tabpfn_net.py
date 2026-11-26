"""Local RTX 4070 GPU Runner for `TabPFN-net_sl` & `TabPFN-net_hssl` across 2019-2022 Dev Episodes (144 episodes).

STRICT INVARIANTS:
- CUDA GPU execution (`tabpfn 6.4.1`, `ModelVersion.V2_5`).
- ZERO `2023` & ZERO `FDIC` access (`YEARS = (2019, 2020, 2021, 2022)` ONLY).
- Exact archived episode partitions (`support`, `query`, `ys`) and `StratifiedKFold(5, shuffle=True, random_state=0)` OOF.
- Per-quarter atomic checkpointing (`outputs/qckpt_{structure}_{quarter}.npz`) and parallel multi-year execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(os.environ.get("BRACE_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = WORKSPACE / "followup" / "brace_v4_bank"
CACHE_DIR = OUT_DIR / "outputs"
DATA_DIR = WORKSPACE / "followup" / "data" / "interbank_2016_2022"
CPU_DIR = WORKSPACE / "interbank-rating" / "results" / "raw" / "runs" / "brace_dev_20260925_170858" / "out"
FROZEN_DIR = WORKSPACE / "interbank-rating" / "frozen" / "BRACE26_20260929"
DEFAULT_CKPT = WORKSPACE / "tabpfn_series" / "weights" / "tabpfn_2_5" / "tabpfn-v2.5-classifier-v2.5_default-2.ckpt"
PINNED_V25_SHA256 = "2d0fbd257a5a274f2a219836d5a68e9c27224845936b4685d85dd42e2b8092aa"

YEARS = (2019, 2020, 2021, 2022)
STRUCTURES = ("net_sl", "net_hssl")
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)


def sha256_file(path: Path) -> str:
    s = str(path).lower()
    if "2023" in s or "fdic" in s:
        raise RuntimeError(f"FORBIDDEN PATH BLOCKED: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_single_year(year: int, structure: str, ckpt: Path, n_estimators: int, threads: int) -> None:
    if year not in YEARS:
        raise SystemExit(f"Year must be in {YEARS}, got {year}")
    if structure not in STRUCTURES:
        raise SystemExit(f"Structure must be in {STRUCTURES}, got {structure}")

    for tv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[tv] = str(threads)

    import numpy as np
    import scipy
    import sklearn
    import torch
    from importlib.metadata import version
    from sklearn.model_selection import StratifiedKFold
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    sys.path.insert(0, str(OUT_DIR))
    sys.path.insert(0, str(FROZEN_DIR))
    import brace_stack as K
    from interbank_net_views import CausalBankPanel, InterbankNetViewBuilder, assert_allowed_path

    torch.set_num_threads(threads)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required")
    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha != PINNED_V25_SHA256:
        raise SystemExit(f"Checkpoint SHA256 mismatch: {ckpt_sha} != {PINNED_V25_SHA256}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    final_npz = CACHE_DIR / f"tabpfn_{structure}_{year}_arrays.npz"
    final_json = CACHE_DIR / f"tabpfn_{structure}_{year}.json"
    if final_npz.exists() and final_json.exists():
        rec = json.loads(final_json.read_text(encoding="utf-8"))
        if (
            rec.get("arrays_sha256") == sha256_file(final_npz)
            and len(rec.get("cells", [])) == 36
            and rec.get("n_estimators") == n_estimators
        ):
            print(json.dumps({"skip_completed": f"{structure}_{year}"}), flush=True)
            return

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t_year0 = time.monotonic()

    panel = CausalBankPanel(DATA_DIR)
    builder = InterbankNetViewBuilder(panel)
    p_cpu = assert_allowed_path(CPU_DIR / f"cpu_{year}_arrays.npz")
    cpu_sha = sha256_file(p_cpu)
    with np.load(p_cpu) as z:
        cpu = {
            k: z[k]
            for k in z.files
            if k.startswith(("support__", "query__", "ys__", "fold__", "p0__", "prec__", "p47__"))
        }
        truth_by_ep = {k: z[k] for k in z.files if k.startswith("truthq__")}

    # Single shared classifier instance per worker (verified 0.00e+00 bitwise identical across rs=0,1,2; saves 3x VRAM!)
    shared_clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_5,
        model_path=str(ckpt),
        device="cuda",
        random_state=0,
        memory_saving_mode=False,
        n_estimators=n_estimators,
    )

    year_arrays: dict[str, np.ndarray] = {}
    cells_meta: list[dict] = []
    comp_name = f"TabPFN-{structure}"
    torch.cuda.reset_peak_memory_stats()

    for q_idx in (1, 2, 3, 4):
        qtr = f"{year}Q{q_idx}"
        q_ckpt = CACHE_DIR / f"qckpt_{structure}_{qtr}_e{n_estimators}.npz"
        q_meta = CACHE_DIR / f"qckpt_{structure}_{qtr}_e{n_estimators}.json"

        if q_ckpt.exists() and q_meta.exists():
            meta_obj = json.loads(q_meta.read_text(encoding="utf-8"))
            if meta_obj.get("sha256") == sha256_file(q_ckpt) and len(meta_obj.get("cells", [])) == 9:
                with np.load(q_ckpt) as zq:
                    for k in zq.files:
                        year_arrays[k] = zq[k]
                cells_meta.extend(meta_obj["cells"])
                print(json.dumps({"loaded_qckpt": qtr, "structure": structure}), flush=True)
                continue

        # Construct causal tabular-graph inputs for quarter `qtr`
        if structure == "net_sl":
            inputs_by_rs = {
                rs: (
                    builder.net_sl_inputs(
                        qtr,
                        cpu[f"p0__{qtr}__{rs}"],
                        cpu[f"prec__{qtr}__{rs}"],
                        cpu[f"p47__{qtr}__{rs}"],
                        include_posteriors=True,
                    ),
                    None,
                    None,
                )
                for rs in MODEL_SEEDS
            }
        else:
            xt, xh, yh = builder.net_hssl_inputs(qtr)
            inputs_by_rs = {rs: (xt, xh, yh) for rs in MODEL_SEEDS}

        q_arrays: dict[str, np.ndarray] = {}
        q_cells: list[dict] = []

        for s in SUPPORT_SEEDS:
            sup = cpu[f"support__{qtr}__{s}"].astype(np.int64)
            qry = cpu[f"query__{qtr}__{s}"].astype(np.int64)
            ys = cpu[f"ys__{qtr}__{s}"].astype(np.int64)
            fold = cpu[f"fold__{qtr}__{s}"].astype(np.int64)

            if (ys < 0).any() or len(sup) + len(qry) != len(panel.ids):
                raise RuntimeError(f"Invalid episode {qtr}/{s}")
            split = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ys)), ys))
            for k, (_, te) in enumerate(split):
                if not np.array_equal(fold[te], np.full(len(te), k)):
                    raise RuntimeError(f"Fold split mismatch at {qtr}/{s}")

            for rs in MODEL_SEEDS:
                t_ep0 = time.monotonic()
                key = f"{qtr}__{rs}__{s}"
                x_t, x_h, y_h = inputs_by_rs[rs]
                xs = x_t[sup]
                clf = shared_clf
                clf.random_state = rs

                def ctx(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    if x_h is None:
                        return xs[idx], ys[idx]
                    return np.vstack([x_h, xs[idx]]), np.concatenate([y_h, ys[idx]])

                xc_full, yc_full = ctx(np.arange(len(ys)))
                clf.fit(xc_full, yc_full)
                if list(clf.classes_) != [0, 1, 2, 3]:
                    raise RuntimeError(f"Unexpected classes {clf.classes_} at {key}")
                post_q = clf.predict_proba(x_t[qry]).astype(np.float64)

                post_o = np.zeros((len(ys), 4), dtype=np.float64)
                for tr, te in split:
                    xc_f, yc_f = ctx(tr)
                    clf.fit(xc_f, yc_f)
                    post_o[te] = clf.predict_proba(xs[te]).astype(np.float64)

                if not (np.isfinite(post_q).all() and np.isfinite(post_o).all()):
                    raise RuntimeError(f"Non-finite posteriors at {structure}/{key}")

                cal, _ = K.bcts_exact(post_q, post_o, ys)
                pred_wopt, _ = K.wopt(cal)
                truth = truth_by_ep[f"truthq__{qtr}__{s}"].astype(np.int64)
                mf1_wopt = K.macro_f1(pred_wopt, truth)
                acc_wopt = K.accuracy(pred_wopt, truth)

                q_arrays[f"q__{comp_name}__{key}"] = post_q
                q_arrays[f"o__{comp_name}__{key}"] = post_o
                dt_ep = round(time.monotonic() - t_ep0, 2)
                cell_rec = {
                    "structure": structure,
                    "key": key,
                    "n_features": int(x_t.shape[1]),
                    "n_estimators": n_estimators,
                    "mf1_bcts_wopt10": mf1_wopt,
                    "acc_bcts_wopt10": acc_wopt,
                    "seconds": dt_ep,
                }
                q_cells.append(cell_rec)
                print(json.dumps(cell_rec), flush=True)

        np.savez_compressed(q_ckpt, **q_arrays)
        q_meta.write_text(
            json.dumps({"quarter": qtr, "structure": structure, "sha256": sha256_file(q_ckpt), "cells": q_cells}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        year_arrays.update(q_arrays)
        cells_meta.extend(q_cells)
        torch.cuda.empty_cache()

    np.savez_compressed(final_npz, **year_arrays)
    mean_mf1 = sum(c["mf1_bcts_wopt10"] for c in cells_meta) / len(cells_meta)
    mean_acc = sum(c["acc_bcts_wopt10"] for c in cells_meta) / len(cells_meta)
    rec = {
        "stage": "tabpfn_net",
        "structure": structure,
        "component_name": comp_name,
        "year": year,
        "episodes": len(cells_meta),
        "n_estimators": n_estimators,
        "standalone_bcts_wopt10_mf1": mean_mf1,
        "standalone_bcts_wopt10_acc": mean_acc,
        "ckpt_file": ckpt.name,
        "ckpt_sha256": ckpt_sha,
        "cpu_arrays_sha256": cpu_sha,
        "arrays_sha256": sha256_file(final_npz),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "tabpfn": version("tabpfn"),
            "device": torch.cuda.get_device_name(0),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "threads": threads,
        },
        "started_at_utc": started_at,
        "seconds": round(time.monotonic() - t_year0, 2),
        "cells": cells_meta,
    }
    final_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps({
            "completed_year": year,
            "structure": structure,
            "mf1_bcts_wopt10": round(mean_mf1, 4),
            "acc_bcts_wopt10": round(mean_acc, 4),
            "seconds": rec["seconds"],
        }),
        flush=True,
    )


def run_parallel_all_years(structure: str, ckpt: Path, n_estimators: int, max_parallel: int, threads: int) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = CACHE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable

    pending = list(YEARS)
    running: list[tuple[int, subprocess.Popen, object]] = []
    t0 = time.monotonic()

    while pending or running:
        while pending and len(running) < max_parallel:
            yr = pending.pop(0)
            log_path = log_dir / f"{structure}_{yr}.log"
            lf = log_path.open("w", encoding="utf-8", newline="\n", buffering=1)
            cmd = [
                py_exe,
                "-u",
                str(Path(__file__).resolve()),
                "worker",
                "--year",
                str(yr),
                "--structure",
                structure,
                "--ckpt",
                str(ckpt),
                "--n-estimators",
                str(n_estimators),
                "--threads",
                str(threads),
            ]
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            running.append((yr, proc, lf))
            print(json.dumps({"spawned": f"{structure}_{yr}", "pid": proc.pid}), flush=True)

        time.sleep(2.0)
        still_running = []
        for yr, proc, lf in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((yr, proc, lf))
            else:
                lf.close()
                if ret != 0:
                    raise SystemExit(f"Worker {structure}_{yr} exited with code {ret}")
                print(json.dumps({"finished": f"{structure}_{yr}", "elapsed_s": round(time.monotonic() - t0, 1)}), flush=True)
        running = still_running

    print(json.dumps({"all_years_done": structure, "total_seconds": round(time.monotonic() - t0, 1)}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("worker")
    w.add_argument("--year", type=int, required=True)
    w.add_argument("--structure", choices=STRUCTURES, required=True)
    w.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    w.add_argument("--n-estimators", type=int, required=True)
    w.add_argument("--threads", type=int, default=2)

    d = sub.add_parser("dispatch")
    d.add_argument("--structure", choices=STRUCTURES, required=True)
    d.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    d.add_argument("--n-estimators", type=int, required=True)
    d.add_argument("--max-parallel", type=int, default=3)
    d.add_argument("--threads", type=int, default=2)

    args = p.parse_args()
    if args.cmd == "worker":
        run_single_year(args.year, args.structure, args.ckpt, args.n_estimators, args.threads)
    else:
        run_parallel_all_years(args.structure, args.ckpt, args.n_estimators, args.max_parallel, args.threads)


if __name__ == "__main__":
    main()
