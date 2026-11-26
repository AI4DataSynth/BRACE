"""BRACE runner with the TabPFN-2.6 backbone: stage 1a (CPU components), stage 1b (TabPFN components, one GPU) and
stage 2 (stacking).

    stage 1a (CPU; scikit-learn 1.9.0, LightGBM 4.7.0 on PYTHONPATH; 4 threads):
        python run_brace.py cpu --data-dir <panel> --year 2019 --output-dir <run>/out [--compat]
    stage 1b (one free GPU; tabpfn 9.0.0 and scikit-learn 1.9.0 on PYTHONPATH; 4 threads):
        python run_brace.py tabpfn --data-dir <panel> --year 2019 --output-dir <run>/out --ckpt <v2.6 checkpoint>
    stage 2 (CPU, after every year's stages 1a and 1b):
        python run_brace.py stack --output-dir <run>/out --mode frozen [--years 2019,2020,2021,2022]

<panel> is any directory in the protocol's layout (nodes/<quarter>.csv, edges/edge_<quarter>.csv); a year is one of
2019-2022 and no quarter from 2023Q1 on is read. With --compat, stage 1a also computes the LR components under the
development solvers, for the reproduction checks. BRACE_SMOKE=1 lifts the library-version, priority and GPU checks and
marks the records as smoke runs, which stage 2 will not mix with real ones.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mainline_m1 as m  # noqa: E402
import brace_components as V  # noqa: E402
import brace_stack as K  # noqa: E402
import brace_tabpfn as T  # noqa: E402

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
THREADS = 4
NICE = 10
YEARS = [2019, 2020, 2021, 2022]
G8S = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "Gplain", "TabPFN-hssl")
CPU_VERSIONS = {"sklearn": "1.9.0", "lightgbm": "4.7.0"}
CPU_ARCHIVE_HASHES = {
    2019: ("7e85342109fca0c8e98b9f17659ef47e08dd59b0158d142617e6cff1c2c0891e",
           "813e413e824d7be2bb5322599bdaabd7f1bf0481c2588fbe53b83c7233a59570"),
    2020: ("89c67b4f284f3d65b64980c2d51b0723250e42325d6f34b651584ebcbc45f9fe",
           "93a6cbed5fd0cab36cd59606a27249e733a62365b9aae4c101a33aac18814bca"),
    2021: ("ee4e4b43f37d9f640d888208674c25e849bd797e455eeeab8c4d4c5610907b12",
           "61608de6cf7f6ea151fcc88a30fd10e32cd66306d468b25e47f33b36a6d231f1"),
    2022: ("d0ea8d95e1b2fc9e6277804d1c0f71843bdd839be04cbd538156c6a2079b635d",
           "0b9db472bb80bc5dac17cfe0470775af1715d96f6f58c7fcba9a2a8874bb1bb7"),
}
CPU_SERVER_RECORD_HASHES = {
    2019: "569aa86dcd61f0ebf65082d037b19ba51180676e072a5ce8be7170fafc873e1b",
    2020: "b96e28798d6d53b051ee62d7c0f9d4bee7723bbc6237f6fa375ec953a0a02cd8",
    2021: "c68dfc88edf3e0d3bd6ce942861ddba16291346fde60f9bdf31bbeb8b3f2b87c",
    2022: "3b7fb6713c72f638cc027cb6b1a8e6e3ed6561a9ac8e0cdcb827dbb0b330a807",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def smoke() -> bool:
    return os.environ.get("BRACE_SMOKE") == "1"


def check_manifest(where: Path = HERE) -> dict[str, str]:
    """Every file named in MANIFEST.sha256 must have its sha256; no other .py file may sit in the package."""
    manifest = {}
    for line in (where / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            manifest[name.lstrip("*").removeprefix("./")] = sha
    for name, sha in manifest.items():
        if sha256_file(where / name) != sha:
            raise SystemExit(f"{name}: not the frozen file (sha256 differs from MANIFEST.sha256)")
    extra = sorted(p.name for p in where.glob("*.py") if p.name not in manifest)
    if extra:
        raise SystemExit(f"files outside the manifest: {extra}")
    return manifest


def check_threads() -> None:
    for var in THREAD_VARIABLES:
        if os.environ.get(var) != str(THREADS):
            raise SystemExit(f"{var} must be {THREADS}")


def check_priority(priority=None) -> None:
    """A real run runs at nice >= NICE. `priority` stands in for os.getpriority in tests."""
    if smoke():
        return
    if priority is None:
        if not hasattr(os, "getpriority"):
            raise SystemExit("a real run needs a POSIX system (its nice value is checked)")
        priority = os.getpriority(os.PRIO_PROCESS, 0)
    if priority < NICE:
        raise SystemExit(f"a real run must run at nice >= {NICE} (it runs at {priority})")


def nvidia_smi(args: list[str]) -> str:
    import subprocess
    return subprocess.run(["nvidia-smi", *args], check=True, capture_output=True, text=True).stdout


def compute_apps_on(gpu: str, query=nvidia_smi) -> list[str]:
    """The compute processes nvidia-smi lists on physical GPU `gpu` (nvidia-smi's index, the PCI bus order that
    CUDA_DEVICE_ORDER=PCI_BUS_ID gives CUDA too)."""
    bus = query(["-i", gpu, "--query-gpu=gpu_bus_id", "--format=csv,noheader"]).strip()
    if not bus:
        raise SystemExit(f"nvidia-smi knows no GPU {gpu}")
    apps = query(["--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"])
    return [line.strip() for line in apps.splitlines() if line.strip() and line.split(",")[0].strip() == bus]


EXIT_GPU_BUSY = 75
"""Stage 1b's exit status when its card is not free at start (nothing written); a wrapper can wait and retry."""


class GpuBusy(Exception):
    pass


def check_gpu_free(gpu: str, query=nvidia_smi) -> None:
    """Only a card without any compute process; checked before this process opens CUDA."""
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("CUDA_DEVICE_ORDER must be PCI_BUS_ID (so that CUDA's and nvidia-smi's indices agree)")
    busy = compute_apps_on(gpu, query)
    if busy:
        raise GpuBusy(f"GPU {gpu} is not free: {busy}")


def same_package(records: dict[str, dict], manifest: dict[str, str]) -> None:
    """Every record read was written by this very package (the manifest it recorded is the current one)."""
    for name, rec in records.items():
        if rec["manifest"] != manifest:
            raise SystemExit(f"{name} was written by another version of the package")
        if name.startswith("cpu_") and "origin" in rec:
            year = int(name.removeprefix("cpu_"))
            origin = rec["origin"]
            record_hashes = (CPU_ARCHIVE_HASHES[year][0], CPU_SERVER_RECORD_HASHES[year])
            if (origin["record_sha256"] not in record_hashes
                    or origin["arrays_sha256"] != CPU_ARCHIVE_HASHES[year][1]
                    or origin["arrays_sha256"] != rec["arrays_sha256"]):
                raise SystemExit(f"{name}: the imported CPU source differs from the pinned archive")


def one_panel(records: dict[str, dict]) -> dict[str, str]:
    """The records' data files agree wherever they overlap: one panel, whatever path it was reached by."""
    merged: dict[str, str] = {}
    for name, rec in records.items():
        for path, sha in rec["data"].items():
            if merged.setdefault(path, sha) != sha:
                raise SystemExit(f"{name}: {path} differs from the other records' (not one panel)")
    return merged


def data_files(data_dir: Path, last: str) -> dict[str, str]:
    """sha256 of every node and edge file up to quarter `last` (the files a run can read)."""
    out = {}
    for sub, prefix in (("nodes", ""), ("edges", "edge_")):
        for p in sorted((data_dir / sub).glob(f"{prefix}*.csv")):
            q = p.stem.removeprefix(prefix)
            if len(q) == 6 and q[4] == "Q" and q <= last:
                out[f"{sub}/{p.name}"] = sha256_file(p)
    if not out:
        raise SystemExit(f"{data_dir}: no node or edge files")
    return out


def environment() -> dict:
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(), "host": "server-a",
            "threads": {v: os.environ.get(v) for v in THREAD_VARIABLES}, "smoke": smoke()}


def write_record(stem: Path, record: dict, arrays: dict) -> None:
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")


def fresh(stem: Path) -> None:
    if Path(f"{stem}.json").exists() or Path(f"{stem}_arrays.npz").exists():
        raise SystemExit(f"{stem}: a run never overwrites a record")


def load_record(stem: Path) -> tuple[dict, dict]:
    rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    if sha256_file(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
        raise SystemExit(f"{stem}: the arrays are not the ones its record names")
    with np.load(f"{stem}_arrays.npz") as z:
        return rec, {k: z[k] for k in z.files}


def episode(data_dir: Path, frames, t: str, s: int) -> tuple[np.ndarray, np.ndarray]:
    """The protocol's support / query for (t, s), checked against the frames and for being a partition."""
    ep = m.make_episode(data_dir, t, s, history=0)
    support, query = np.asarray(ep["support"]), np.asarray(ep["query"])
    if not (np.array_equal(ep["source"]["ids"], frames.ids) and np.array_equal(ep["target"]["y"], frames.y(t))
            and np.array_equal(ep["source"]["y"], frames.y(m.previous_quarter(t)))):
        raise RuntimeError(f"{t}/{s}: episode rows or labels differ from the frames")
    if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
        raise RuntimeError(f"{t}/{s}: support/query is not a partition")
    return support, query


# ------------------------------------------------------------------------------------------ stage 1a
def cpu_stage(data_dir: Path, year: int, compat: bool, lgb, log=print) -> tuple[dict, dict, dict, int]:
    """Every bank's history-model posteriors and the five LR-based components of every episode of `year`."""
    V.check_year(year)
    frames = m.Frames(data_dir)
    quarters = m.quarters_of(year)
    for t in quarters:
        V.check_quarter(t)
    arrays: dict = {}
    fits: dict = {"P0": {}, "Prec": {}, "LightGBM47": {}}
    p0, lgbm = {}, {}
    for rs in m.MODEL_SEEDS:
        t0 = time.monotonic()
        p0[rs] = V.fit_p0(frames, year, rs)
        fits["P0"][str(rs)] = {"n_iter": int(p0[rs].n_iter_), "seconds": round(time.monotonic() - t0, 1)}
        t0 = time.monotonic()
        booster, rounds, window = V.fit_lgbm(lgb, frames, year, rs)
        lgbm[rs] = booster
        fits["LightGBM47"][str(rs)] = {"rounds": rounds, "window": window, "seconds": round(time.monotonic() - t0, 1)}
    # canary: P0 and LightGBM (seed 0) refitted on frames corrupted from `year` on must predict the year identically
    poisoned = m.PoisonedFrames(frames, year)
    fake_p0 = V.fit_p0(poisoned, year, 0)
    fake_lgbm, fake_rounds, _ = V.fit_lgbm(lgb, poisoned, year, 0)
    for t in quarters:
        x_lag, x_g = m.p_inputs(frames, t, "lag"), m.p_inputs(frames, t, V.CONFIG_47["variant"])
        same_p = np.array_equal(fake_p0.predict_proba(x_lag), p0[0].predict_proba(x_lag))
        same_g = fake_rounds == fits["LightGBM47"]["0"]["rounds"] and np.array_equal(
            fake_lgbm.predict(x_g), lgbm[0].predict(x_g))
        if not (same_p and same_g):
            raise RuntimeError(f"canary: a history model read something from {year} ({t}: P0 {same_p}, "
                               f"LightGBM {same_g})")
    stats = {"frozen": {}, "compat": {}}
    for t in quarters:
        prev = frames.y(m.previous_quarter(t))
        truth_all = frames.y(t)
        guard = V.Guard(frames, t)
        x_mm = V.minmax_prev(frames, t)
        p_all = {}
        for rs in m.MODEL_SEEDS:
            t0 = time.monotonic()
            rec = V.fit_rec(guard, t, rs)
            fits["Prec"][f"{t}/{rs}"] = {"n_iter": int(rec.n_iter_), "seconds": round(time.monotonic() - t0, 1)}
            p_all[rs] = (p0[rs].predict_proba(m.p_inputs(frames, t, "lag")),
                         rec.predict_proba(m.p_inputs(guard, t, "lag")),
                         lgbm[rs].predict(m.p_inputs(frames, t, V.CONFIG_47["variant"])))
            for name, p in zip(("p0", "prec", "p47"), p_all[rs]):
                arrays[f"{name}__{t}__{rs}"] = p
        arrays[f"prev__{t}"] = prev
        for s in m.SUPPORT_SEEDS:
            support, query = episode(data_dir, frames, t, s)
            visible = truth_all.copy()
            visible[query] = -1
            ys = visible[support]
            split = V.folds(ys)
            fold = np.full(len(ys), -1, dtype=np.int8)
            for k, (_, test) in enumerate(split):
                fold[test] = k
            arrays.update({f"support__{t}__{s}": support, f"query__{t}__{s}": query, f"ys__{t}__{s}": ys,
                           f"fold__{t}__{s}": fold, f"truthq__{t}__{s}": truth_all[query]})
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{s}"
                for mode, qp, op in (("frozen", "q", "o"), ("compat", "qc", "oc")):
                    if mode == "compat" and not compat:
                        continue
                    q, o = V.lr_components(*p_all[rs], x_mm, prev, support, query, ys, split, mode, stats[mode])
                    for n in V.LR_COMPONENTS:
                        arrays[f"{qp}__{n}__{key}"], arrays[f"{op}__{n}__{key}"] = q[n], o[n]
        log(json.dumps({"stage": "cpu", "year": year, "quarter": t}))
    return arrays, fits, stats, int(len(frames.ids))


def run_cpu(args) -> None:
    import lightgbm as lgb
    import sklearn
    versions = {"sklearn": sklearn.__version__, "lightgbm": lgb.__version__}
    if versions != CPU_VERSIONS and not smoke():
        raise SystemExit(f"stage 1a needs {CPU_VERSIONS}, found {versions}")
    stem = args.output_dir / f"cpu_{args.year}"
    fresh(stem)
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    data_before = data_files(args.data_dir, f"{args.year}Q4")
    arrays, fits, stats, n_banks = cpu_stage(args.data_dir, args.year, args.compat, lgb,
                                             log=lambda s: print(s, flush=True))
    if data_files(args.data_dir, f"{args.year}Q4") != data_before:
        raise RuntimeError("a data file changed while the run was going")
    record = {"stage": "cpu", "year": args.year, "data_dir": "data/interbank", "n_banks": n_banks,
              "compat": bool(args.compat), "fits": fits, "lr_stats": stats, "canary": "identical",
              "versions": versions, "manifest": check_manifest(), "environment": environment(), "data": data_before,
              "started_at_utc": started_at, "seconds": round(time.monotonic() - started, 1)}
    write_record(stem, record, arrays)
    print(json.dumps({"written": str(stem), "seconds": record["seconds"]}), flush=True)


# ------------------------------------------------------------------------------------------ stage 1b
def tabpfn_stage(data_dir: Path, year: int, cpu: dict, ckpt: str, structures: tuple[str, ...],
                 log=print, quarters: tuple[str, ...] | None = None) -> tuple[dict, list, dict]:
    """The TabPFN components of every episode of `year`, on stage 1a's episodes and split."""
    V.check_year(year)
    frames = m.Frames(data_dir)
    arrays, cells, repeat = {}, [], {}
    for t in (quarters if quarters is not None else m.quarters_of(year)):
        V.check_quarter(t)
        rows = {st: T.inputs(frames, t, st) for st in structures}
        for s in m.SUPPORT_SEEDS:
            support, query = episode(data_dir, frames, t, s)
            ys = cpu[f"ys__{t}__{s}"]
            visible = frames.y(t).copy()
            visible[query] = -1
            if not (np.array_equal(support, cpu[f"support__{t}__{s}"])
                    and np.array_equal(query, cpu[f"query__{t}__{s}"])
                    and np.array_equal(visible[support], ys)):
                raise RuntimeError(f"{t}/{s}: not stage 1a's episode")
            fold = cpu[f"fold__{t}__{s}"]
            split = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(V.FOLDS)]
            own = V.folds(ys)
            if not all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(split, own)):
                raise RuntimeError(f"{t}/{s}: this scikit-learn's split differs from stage 1a's")
            for st in structures:
                x_t, x_h, y_h = rows[st]
                for rs in m.MODEL_SEEDS:
                    t0 = time.monotonic()
                    key = f"{t}__{rs}__{s}"
                    post, oof = T.query_and_oof(ckpt, rs, x_t, x_h, y_h, support, query, ys, split, f"{st}/{key}")
                    if st not in repeat:
                        repeat[st] = {"cell": key, "max_abs_diff": T.repeat_difference(
                            ckpt, rs, x_t, x_h, y_h, support, query, ys, post)}
                    arrays[f"q__TabPFN-{st}__{key}"], arrays[f"o__TabPFN-{st}__{key}"] = post, oof
                    cells.append({"structure": st, "key": key, "seconds": round(time.monotonic() - t0, 1)})
            log(json.dumps({"stage": "tabpfn", "year": year, "quarter": t, "support_seed": s}))
    return arrays, cells, repeat


def run_tabpfn(args) -> None:
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_gpus.isdigit():
        raise SystemExit("CUDA_VISIBLE_DEVICES must name exactly one free GPU")
    if not smoke():
        try:
            check_gpu_free(visible_gpus)             # before torch opens CUDA in this process
        except GpuBusy as busy:
            print(busy, file=sys.stderr, flush=True)
            sys.exit(EXIT_GPU_BUSY)
    import sklearn
    import torch
    from importlib.metadata import version
    versions = {"tabpfn": version("tabpfn"), "sklearn": sklearn.__version__}
    if versions != {"tabpfn": T.TABPFN_VERSION, "sklearn": T.SKLEARN_VERSION} and not smoke():
        raise SystemExit(f"stage 1b needs tabpfn {T.TABPFN_VERSION} / sklearn {T.SKLEARN_VERSION}, found {versions}")
    if sha256_file(args.ckpt) != T.CKPT_SHA256:
        raise SystemExit(f"{args.ckpt}: not the pinned checkpoint")
    from tabpfn.model_loading import resolve_model_version
    if resolve_model_version(str(args.ckpt)).value != "v2.6":
        raise SystemExit("checkpoint model version is not v2.6")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("CUDA_VISIBLE_DEVICES must name exactly one free GPU")
    torch.set_num_threads(THREADS)
    stem = args.output_dir / f"tabpfn_{args.year}"
    fresh(stem)
    cpu_rec, cpu = load_record(args.output_dir / f"cpu_{args.year}")
    if cpu_rec["environment"]["smoke"] != smoke():
        raise SystemExit("stage 1a and 1b must both be real runs (or both smoke runs)")
    same_package({f"cpu_{args.year}": cpu_rec}, check_manifest())
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    data_before = data_files(args.data_dir, f"{args.year}Q4")
    if data_before != cpu_rec["data"]:
        raise SystemExit("the panel is not the one stage 1a read")
    structures = tuple(args.structures.split(",")) if args.structures else T.STRUCTURES
    arrays, cells, repeat = tabpfn_stage(args.data_dir, args.year, cpu, str(args.ckpt), structures,
                                         log=lambda s: print(s, flush=True))
    if data_files(args.data_dir, f"{args.year}Q4") != data_before:
        raise RuntimeError("a data file changed while the run was going")
    record = {"stage": "tabpfn", "year": args.year, "data_dir": "data/interbank", "structures": list(structures),
              "cells": cells, "repeat": repeat, "cpu_arrays_sha256": cpu_rec["arrays_sha256"],
              "ckpt_sha256": T.CKPT_SHA256, "versions": versions, "tabpfn_file": "tabpfn/__init__.py",
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
              "cuda_visible_devices": visible_gpus, "manifest": check_manifest(), "environment": environment(),
              "data": data_before, "started_at_utc": started_at, "seconds": round(time.monotonic() - started, 1)}
    write_record(stem, record, arrays)
    print(json.dumps({"written": str(stem), "seconds": record["seconds"]}), flush=True)


# ------------------------------------------------------------------------------------------ stage 2
def stack_stage(comp: dict, years: list[int], mode: str, components: tuple[str, ...] = G8S
                ) -> tuple[dict, dict, dict]:
    """brace on every episode of `years` (the t-1 rows of the "both" weights from this run's own episodes)."""
    qp, op = ("q", "o") if mode == "frozen" else ("qc", "oc")

    def posts(prefix_lr: str, prefix_tab: str, key: str) -> list:
        return [comp[f"{prefix_tab if n.startswith('TabPFN') else prefix_lr}__{n}__{key}"] for n in components]

    keys = sorted(k.split("__", 2)[2] for k in comp if k.startswith(f"{qp}__SLP0__"))
    if {int(k[:4]) for k in keys} != set(years):
        raise RuntimeError(f"the components cover {sorted({k[:4] for k in keys})}, not {years}")
    quarters = sorted({k.split("__")[0] for k in keys})
    arrays, episodes = {}, {}
    for key in keys:
        t, rs, s = key.split("__")
        prev_t = m.previous_quarter(t)
        ys = comp[f"ys__{t}__{s}"].astype(np.int64)
        if prev_t in quarters:
            prev_posts = posts(qp, "q", f"{prev_t}__{rs}__{s}")
            prev_y = comp[f"truthq__{prev_t}__{s}"].astype(np.int64)
        else:
            prev_posts, prev_y = None, None
        res = K.stack_episode(posts(qp, "q", key), posts(op, "o", key), ys, prev_posts, prev_y, mode)
        truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
        arrays[f"pred__{key}"] = res["pred"].astype(np.int8)
        episodes[key] = {"mf1": K.macro_f1(res["pred"], truth), "acc": K.accuracy(res["pred"], truth),
                         "pred_sha256": hashlib.sha256(
                             np.ascontiguousarray(res["pred"], np.int64).tobytes()).hexdigest(),
                         "weights": res["weights"], "weights_certificate": res["weights_certificate"],
                         "bcts": res["bcts"], "chosen_c": res["chosen_c"], "both_rows": res["both_rows"]}
    yearly = {}
    for y in years:
        ks = [k for k in keys if k.startswith(str(y))]
        total_f1, total_acc = 0.0, 0.0
        for k in ks:
            total_f1 += episodes[k]["mf1"]
            total_acc += episodes[k]["acc"]
        yearly[str(y)] = {"episodes": len(ks), "mf1": total_f1 / len(ks), "acc": total_acc / len(ks)}
    return arrays, episodes, yearly


def stack_weight(source_file: Path = HERE.parent / "weights_sources.json") -> str:
    pinned = json.loads(source_file.read_text(encoding="utf-8"))["v26"]
    if pinned != T.CKPT_SHA256:
        raise SystemExit("v26: weight source declaration mismatch")
    return pinned


def run_stack(args) -> None:
    years = [int(y) for y in args.years.split(",")]
    if years != YEARS and not smoke():
        # the first year's first quarter has no t-1 rows; a later start would move that fallback
        raise SystemExit(f"a real stage 2 reads exactly the years {YEARS}")
    stem = args.output_dir / f"brace_{args.mode}"
    fresh(stem)
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    manifest = check_manifest()
    pinned_weight = stack_weight()
    comp: dict = {}
    inputs, smokes, records = {}, set(), {}
    for y in years:
        cpu_rec, cpu = load_record(args.output_dir / f"cpu_{y}")
        tab_rec, tab = load_record(args.output_dir / f"tabpfn_{y}")
        if tab_rec["ckpt_sha256"] != pinned_weight:
            raise SystemExit(f"tabpfn_{y}: v26 checkpoint hash mismatch")
        if tab_rec["cpu_arrays_sha256"] != cpu_rec["arrays_sha256"] or tab_rec["data"] != cpu_rec["data"]:
            raise SystemExit(f"{y}: stage 1b did not read this stage 1a")
        if sorted(tab_rec["structures"]) != sorted(T.STRUCTURES):
            raise SystemExit(f"{y}: stage 1b lacks a structure")
        if args.mode == "compat" and not cpu_rec["compat"]:
            raise SystemExit(f"{y}: stage 1a ran without --compat")
        smokes |= {cpu_rec["environment"]["smoke"], tab_rec["environment"]["smoke"]}
        records.update({f"cpu_{y}": cpu_rec, f"tabpfn_{y}": tab_rec})
        inputs[str(y)] = {"cpu": cpu_rec["arrays_sha256"], "tabpfn": tab_rec["arrays_sha256"],
                          "data_dir": cpu_rec["data_dir"]}
        comp.update(cpu)
        comp.update(tab)
    if len(smokes) != 1:
        raise SystemExit("stage 2 reads only real runs (or only smoke runs)")
    same_package(records, manifest)
    one_panel(records)
    arrays, episodes, yearly = stack_stage(comp, years, args.mode)
    record = {"stage": "stack", "mode": args.mode, "years": years, "components": list(G8S), "inputs": inputs,
              "episodes": episodes, "yearly": yearly,
              "max_kkt_support": max(e["weights_certificate"]["kkt_support"] for e in episodes.values()),
              "max_bcts_grad": max(e["bcts"].get("grad", 0.0) for e in episodes.values()),
              "fallback_episodes": sorted(k for k, e in episodes.items() if not e["both_rows"]),
              "manifest": manifest, "environment": environment(), "smoke": smokes.pop(),
              "started_at_utc": started_at, "seconds": round(time.monotonic() - started, 1)}
    write_record(stem, record, arrays)
    print(json.dumps({"written": str(stem), "yearly": yearly}), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("cpu", "tabpfn"):
        q = sub.add_parser(name)
        q.add_argument("--data-dir", type=Path, required=True)
        q.add_argument("--year", type=int, required=True)
        q.add_argument("--output-dir", type=Path, required=True)
        if name == "cpu":
            q.add_argument("--compat", action="store_true")
        else:
            q.add_argument("--ckpt", type=Path, required=True)
            q.add_argument("--structures", default="")
    q = sub.add_parser("stack")
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--mode", choices=("frozen", "compat"), required=True)
    q.add_argument("--years", default="2019,2020,2021,2022")
    args = p.parse_args(argv)
    if args.stage in ("cpu", "tabpfn"):
        V.check_year(args.year)
    elif [int(y) for y in args.years.split(",")] != YEARS:
        raise SystemExit(f"stage 2 reads exactly the years {YEARS}")
    check_manifest()
    check_threads()
    check_priority()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"cpu": run_cpu, "tabpfn": run_tabpfn, "stack": run_stack}[args.stage](args)


if __name__ == "__main__":
    main()
