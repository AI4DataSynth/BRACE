"""Support-size follow-up on the 2019-2022 development quarters."""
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

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "frozen" / "BRACE_2023_20260928"
sys.path.insert(0, str(FROZEN))
import brace_components as V  # noqa: E402
import brace_stack as K  # noqa: E402
import brace_tabpfn as T  # noqa: E402
import core_episode_protocol as C  # noqa: E402
import mainline_m1 as m  # noqa: E402
import run_brace as R  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
SIZES = (10, 25, 50, 100, 200)
METHODS = ("BRACE", "persistence", "support_LR", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf")
CODE_FILES = ("experiments/support_size.py", "experiments/support_size_summary.py",
              "experiments/support_size_selfcheck.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_year_size(year: int, size: int) -> None:
    if year not in YEARS or size not in SIZES:
        raise SystemExit(f"year must be 2019-2022 and k must be one of {SIZES}")


def code_hashes() -> dict[str, str]:
    paths = [ROOT / name for name in CODE_FILES if (ROOT / name).exists()]
    paths += sorted(FROZEN.glob("*.py"))
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in paths}


def environment() -> dict:
    import scipy
    import sklearn
    return {"host": "server-a", "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "platform": platform.system(),
            "threads": {name: os.environ.get(name) for name in R.THREAD_VARIABLES}}


def checked_data(data_dir: Path, year: int) -> dict[str, str]:
    data = R.data_files(data_dir, f"{year}Q4")
    if any(name.split("/")[-1].removeprefix("edge_")[:6] > "2022Q4" for name in data):
        raise RuntimeError("data include a quarter after 2022Q4")
    return data


def fresh(stem: Path) -> None:
    if stem.with_suffix(".json").exists() or Path(f"{stem}_arrays.npz").exists():
        raise SystemExit(f"refusing to overwrite {stem.name}")


def write(stem: Path, record: dict, arrays: dict[str, np.ndarray]) -> None:
    fresh(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    array_path = Path(f"{stem}_arrays.npz")
    np.savez_compressed(array_path, **arrays)
    record["arrays_sha256"] = sha256(array_path)
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def load(stem: Path) -> tuple[dict, dict[str, np.ndarray]]:
    record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    array_path = Path(f"{stem}_arrays.npz")
    if sha256(array_path) != record["arrays_sha256"]:
        raise RuntimeError(f"{stem.name}: arrays checksum differs")
    with np.load(array_path) as archive:
        return record, {name: archive[name] for name in archive.files}


def episode(data_dir: Path, frames: m.Frames, quarter: str, seed: int, size: int):
    ep = C.make_episode(data_dir, quarter, seed, shot_num=size)
    support, query = ep["support"], ep["query"]
    if not (np.array_equal(ep["source"]["ids"], frames.ids)
            and np.array_equal(ep["target"]["y"], frames.y(quarter))
            and np.array_equal(ep["source"]["y"], frames.y(C.previous_quarter(quarter)))):
        raise RuntimeError(f"{quarter}/{seed}: episode differs from frame order or labels")
    if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
        raise RuntimeError(f"{quarter}/{seed}: support and query do not partition the banks")
    return support, query


def cpu(args) -> None:
    check_year_size(args.year, args.k)
    if __import__("sklearn").__version__ != "1.9.0" or np.__version__ != "2.4.6":
        raise SystemExit("CPU stage requires sklearn 1.9.0 and numpy 2.4.6")
    stem = args.output_dir / f"k{args.k}" / f"cpu_{args.year}"
    fresh(stem)
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    data_before = checked_data(args.data_dir, args.year)
    source, saved = R.load_record(args.archive_dir / f"cpu_{args.year}")
    if source["data"] != data_before:
        raise RuntimeError("the historical posterior archive has different panel data")
    frames = m.Frames(args.data_dir)
    arrays: dict[str, np.ndarray] = {}
    stats: dict = {}
    support_counts = {}
    for quarter in m.quarters_of(args.year):
        V.check_quarter(quarter)
        prev = frames.y(m.previous_quarter(quarter))
        truth = frames.y(quarter)
        x_mm = V.minmax_prev(frames, quarter)
        arrays[f"prev__{quarter}"] = prev
        for seed in m.SUPPORT_SEEDS:
            support, query = episode(args.data_dir, frames, quarter, seed, args.k)
            ys = truth[support]
            split = V.folds(ys)
            fold = np.full(len(ys), -1, dtype=np.int8)
            for fold_no, (_, test) in enumerate(split):
                fold[test] = fold_no
            arrays.update({f"support__{quarter}__{seed}": support, f"query__{quarter}__{seed}": query,
                           f"ys__{quarter}__{seed}": ys, f"fold__{quarter}__{seed}": fold,
                           f"truthq__{quarter}__{seed}": truth[query]})
            support_counts[f"{quarter}__{seed}"] = np.bincount(ys, minlength=4).tolist()
            for model_seed in m.MODEL_SEEDS:
                key = f"{quarter}__{model_seed}__{seed}"
                p_all = [saved[f"{name}__{quarter}__{model_seed}"] for name in ("p0", "prec", "p47")]
                q, o = V.lr_components(*p_all, x_mm, prev, support, query, ys, split, "frozen", stats)
                for name in V.LR_COMPONENTS:
                    arrays[f"q__{name}__{key}"] = q[name]
                    arrays[f"o__{name}__{key}"] = o[name]
        print(json.dumps({"stage": "cpu", "k": args.k, "quarter": quarter}), flush=True)
    if checked_data(args.data_dir, args.year) != data_before:
        raise RuntimeError("panel data changed during CPU stage")
    write(stem, {"stage": "cpu", "k": args.k, "year": args.year, "host": "server-a",
                 "source_arrays_sha256": source["arrays_sha256"], "data": data_before,
                 "code": code_hashes(), "environment": environment(), "support_counts": support_counts,
                 "lr_stats": stats, "started_at_utc": started_at,
                 "seconds": round(time.monotonic() - start, 3)}, arrays)
    print(json.dumps({"written": str(stem.relative_to(args.output_dir)),
                      "seconds": round(time.monotonic() - start, 1)}), flush=True)


def tabpfn(args) -> None:
    check_year_size(args.year, args.k)
    if not args.gpu.isdigit() or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise SystemExit("one physical GPU must be set in CUDA_VISIBLE_DEVICES and --gpu")
    R.check_gpu_free(args.gpu)
    from importlib.metadata import version
    import sklearn
    import torch
    if (version("tabpfn"), sklearn.__version__) != (T.TABPFN_VERSION, T.SKLEARN_VERSION):
        raise SystemExit("TabPFN stage requires tabpfn 2.0.9 and sklearn 1.6.1")
    if sha256(args.ckpt) != T.CKPT_SHA256 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("checkpoint checksum or one-GPU visibility differs")
    torch.set_num_threads(4)
    stem = args.output_dir / f"k{args.k}" / f"tabpfn_{args.year}"
    fresh(stem)
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    cpu_rec, cpu_arrays = load(args.output_dir / f"k{args.k}" / f"cpu_{args.year}")
    data_before = checked_data(args.data_dir, args.year)
    if cpu_rec["data"] != data_before:
        raise RuntimeError("CPU stage used different panel data")
    frames = m.Frames(args.data_dir)
    arrays: dict[str, np.ndarray] = {}
    repeat = {}
    quarters = [args.quarter] if args.quarter else m.quarters_of(args.year)
    if any(quarter not in m.quarters_of(args.year) for quarter in quarters):
        raise SystemExit("--quarter must be in the selected year")
    for quarter in quarters:
        rows = {name: T.inputs(frames, quarter, name) for name in T.STRUCTURES}
        for seed in m.SUPPORT_SEEDS:
            support = cpu_arrays[f"support__{quarter}__{seed}"]
            query = cpu_arrays[f"query__{quarter}__{seed}"]
            ys = cpu_arrays[f"ys__{quarter}__{seed}"]
            if not all(np.array_equal(a, b) for a, b in zip((support, query),
                       episode(args.data_dir, frames, quarter, seed, args.k))):
                raise RuntimeError(f"{quarter}/{seed}: CPU episode differs")
            split = V.folds(ys)
            fold = cpu_arrays[f"fold__{quarter}__{seed}"]
            if any(not np.array_equal(fold[test], np.full(len(test), number))
                   for number, (_, test) in enumerate(split)):
                raise RuntimeError(f"{quarter}/{seed}: folds differ")
            for structure, (x_t, x_h, y_h) in rows.items():
                for model_seed in m.MODEL_SEEDS:
                    key = f"{quarter}__{model_seed}__{seed}"
                    post, oof = T.query_and_oof(str(args.ckpt), model_seed, x_t, x_h, y_h,
                                                support, query, ys, split, f"{structure}/{key}")
                    arrays[f"q__TabPFN-{structure}__{key}"] = post
                    arrays[f"o__TabPFN-{structure}__{key}"] = oof
                    if args.repeat_quarter == quarter:
                        again, again_oof = T.query_and_oof(str(args.ckpt), model_seed, x_t, x_h, y_h,
                                                           support, query, ys, split, f"repeat/{structure}/{key}")
                        repeat[f"{structure}__{key}"] = {
                            "query": float(np.max(np.abs(post - again))),
                            "oof": float(np.max(np.abs(oof - again_oof)))}
            print(json.dumps({"stage": "tabpfn", "k": args.k, "quarter": quarter, "seed": seed}), flush=True)
    if checked_data(args.data_dir, args.year) != data_before:
        raise RuntimeError("panel data changed during TabPFN stage")
    record = {"stage": "tabpfn", "k": args.k, "year": args.year, "host": "server-a",
              "quarters": quarters,
              "cpu_arrays_sha256": cpu_rec["arrays_sha256"], "data": data_before, "code": code_hashes(),
              "environment": environment(), "versions": {"tabpfn": version("tabpfn"), "torch": torch.__version__},
              "checkpoint_sha256": T.CKPT_SHA256, "repeat": repeat,
              "started_at_utc": started_at, "seconds": round(time.monotonic() - start, 3)}
    write(stem, record, arrays)
    print(json.dumps({"written": str(stem.relative_to(args.output_dir)), "seconds": record["seconds"]}), flush=True)


def stack(args) -> None:
    check_year_size(args.year, args.k)
    if __import__("sklearn").__version__ != "1.9.0" or np.__version__ != "2.4.6":
        raise SystemExit("stack stage requires sklearn 1.9.0 and numpy 2.4.6")
    stem = args.output_dir / f"k{args.k}" / f"stack_{args.year}"
    fresh(stem)
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    records, comp = {}, {}
    first = args.year - (args.year > 2019)
    for year in range(first, args.year + 1):
        for stage in ("cpu", "tabpfn"):
            rec, arrays = load(args.output_dir / f"k{args.k}" / f"{stage}_{year}")
            if rec["k"] != args.k or rec["year"] != year:
                raise RuntimeError("component record has the wrong k or year")
            records[f"{stage}_{year}"] = rec["arrays_sha256"]
            comp.update(arrays)
        if rec["cpu_arrays_sha256"] != records[f"cpu_{year}"]:
            raise RuntimeError("TabPFN components used different CPU episodes")
    arrays: dict[str, np.ndarray] = {}
    scores = {}
    frames = m.Frames(args.data_dir)
    for quarter in m.quarters_of(args.year):
        prev_quarter = m.previous_quarter(quarter)
        support_features = np.hstack([V.minmax_prev(frames, quarter), m.EYE[comp[f"prev__{quarter}"]]])
        for seed in m.SUPPORT_SEEDS:
            support = comp[f"support__{quarter}__{seed}"]
            query = comp[f"query__{quarter}__{seed}"]
            ys = comp[f"ys__{quarter}__{seed}"].astype(np.int64)
            truth = comp[f"truthq__{quarter}__{seed}"].astype(np.int64)
            prev = comp[f"prev__{quarter}"]
            for model_seed in m.MODEL_SEEDS:
                key = f"{quarter}__{model_seed}__{seed}"
                q_posts = [comp[f"q__{name}__{key}"] for name in R.G8S]
                o_posts = [comp[f"o__{name}__{key}"] for name in R.G8S]
                prev_key = f"{prev_quarter}__{model_seed}__{seed}"
                prev_posts = ([comp[f"q__{name}__{prev_key}"] for name in R.G8S]
                              if f"q__SLP0__{prev_key}" in comp else None)
                prev_y = comp[f"truthq__{prev_quarter}__{seed}"] if prev_posts is not None else None
                result = K.stack_episode(q_posts, o_posts, ys, prev_posts, prev_y, "frozen")
                predictions = {
                    "BRACE": result["pred"],
                    "persistence": prev[query],
                    "TabPFN-lag+Dinf": q_posts[R.G8S.index("TabPFN-lag")].argmax(1),
                    "TabPFN-sl+Dinf": q_posts[R.G8S.index("TabPFN-sl")].argmax(1),
                }
                # The frozen baseline uses the unaugmented support-level input and balanced LR.
                predictions["support_LR"] = m.fit_lr(
                    support_features[support], ys, balanced=True, scale=False)(support_features[query])
                for name, pred in predictions.items():
                    pred = np.asarray(pred, dtype=np.int8)
                    arrays[f"pred__{name}__{key}"] = pred
                    scores.setdefault(name, {})[key] = {"mf1": K.macro_f1(pred, truth),
                                                         "acc": K.accuracy(pred, truth)}
        print(json.dumps({"stage": "stack", "k": args.k, "quarter": quarter}), flush=True)
    write(stem, {"stage": "stack", "k": args.k, "year": args.year, "host": "server-a",
                 "inputs": records, "code": code_hashes(), "environment": environment(),
                 "scores": scores, "started_at_utc": started_at,
                 "seconds": round(time.monotonic() - start, 3)}, arrays)
    print(json.dumps({"written": str(stem.relative_to(args.output_dir)),
                      "seconds": round(time.monotonic() - start, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("cpu", "tabpfn", "stack"):
        part = sub.add_parser(name)
        part.add_argument("--year", type=int, required=True)
        part.add_argument("--k", type=int, required=True)
        part.add_argument("--output-dir", type=Path, required=True)
        if name in ("cpu", "tabpfn"):
            part.add_argument("--data-dir", type=Path, required=True)
        if name == "cpu":
            part.add_argument("--archive-dir", type=Path, required=True)
        elif name == "tabpfn":
            part.add_argument("--ckpt", type=Path, required=True)
            part.add_argument("--gpu", required=True)
            part.add_argument("--quarter", default="")
            part.add_argument("--repeat-quarter", default="")
        else:
            part.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    check_year_size(args.year, args.k)
    R.check_manifest()
    R.check_threads()
    R.check_priority()
    {"cpu": cpu, "tabpfn": tabpfn, "stack": stack}[args.stage](args)


if __name__ == "__main__":
    main()
