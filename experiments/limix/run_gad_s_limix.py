"""Run LimiX-16M on Protocol S GAD views (Amazon, YelpChi, T-Finance, T-Social)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import gc
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from limix_wrapper import LimiXClassifierAdapter, get_predictor, sha256_file


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_ref_views(views_dir: Path, ref_hashes_path: Path) -> None:
    if not ref_hashes_path.is_file():
        return
    ref = json.loads(ref_hashes_path.read_text(encoding="utf-8"))
    for dataset in ("amazon", "yelp"):
        path = views_dir / f"{dataset}.npz"
        with np.load(path, allow_pickle=False) as archive:
            actual = json.loads(str(archive["sha256"]))
        if actual != ref[dataset]["array_sha256"]:
            raise RuntimeError(f"Built view {dataset} arrays differ from A800 reference: {actual}")


def predict_limix_gad(brace_gad, views, split, seed, checkpoint, chunk_size=1024, factory=None, progress=None, versions="v1"):
    """Mirror brace_gad.predict while verifying repeatability for mixed-precision LimiX components."""
    requested = ("v1", "v2") if versions == "both" else (versions,)
    progress = {} if progress is None else progress
    stages = progress.setdefault("stage_seconds", {})
    timing = progress.setdefault("component_timing", {})
    checks = progress.setdefault("chunk_checks", {})
    with brace_gad.timed(stages, "scaling"):
        x, scaling = brace_gad.scale_views(views)
    train = split["train"]
    y_train = split["label"][train]
    split_folds = brace_gad.folds(y_train, seed)
    fold_id = np.empty(len(train), dtype=np.int64)
    for fold, (_, held_out) in enumerate(split_folds):
        fold_id[held_out] = fold
    posts = {
        version: (
            np.empty((4, len(train), 2), dtype=np.float64),
            np.empty((4, len(split["val"]), 2), dtype=np.float64),
            np.empty((4, len(split["test"]), 2), dtype=np.float64),
        )
        for version in requested
    }
    query_ids = np.concatenate((split["val"][:67], split["test"][:62]))
    chunk_evidence = {
        version: (np.empty((4, len(query_ids), 2)), np.empty((4, len(query_ids), 2)))
        for version in requested
    }
    jobs = [(i, name, requested[0]) for i, name in enumerate(brace_gad.COMPONENTS)]
    if versions == "both":
        jobs.extend((i, brace_gad.COMPONENTS[i], "v2") for i in (2, 3))
    for i, name, version in jobs:
        oof, val, test = posts[version]
        component_builder = partial(factory, lr_class_weight=None) if version == "v2" and i >= 2 else factory
        timing_name = f"{name}-v2" if version == "v2" and i >= 2 else name
        view = name.split("-")[1]
        fold_timings = []
        timing[timing_name] = {"fold_timings": fold_timings}
        current = timing[timing_name]
        with brace_gad.timed(current, "total_seconds"):
            with brace_gad.timed(current, "oof_seconds"):
                for fit_rows, held_out in split_folds:
                    fold_timing = {}
                    fold_timings.append(fold_timing)
                    with brace_gad.timed(fold_timing, "fit_seconds"):
                        clf = brace_gad.fit_component(
                            component_builder, name, seed, checkpoint, x[view][train[fit_rows]], y_train[fit_rows]
                        )
                    with brace_gad.timed(fold_timing, "prediction_seconds"):
                        oof[i, held_out] = clf.predict_proba(x[view][train[held_out]]).astype(np.float64)
                    del clf
                    gc.collect()
            with brace_gad.timed(current, "full_fit_seconds"):
                clf = brace_gad.fit_component(component_builder, name, seed, checkpoint, x[view][train], y_train)
            with brace_gad.timed(current, "chunk_check_seconds"):
                whole = clf.predict_proba(x[view][query_ids]).astype(np.float64)
                chunked = brace_gad.predict_chunked(clf, x[view], query_ids, 37)
                chunk_evidence[version][0][i] = whole
                chunk_evidence[version][1][i] = chunked
                difference = float(np.abs(whole - chunked).max())
                if name.startswith("TabPFN"):
                    whole_repeat = clf.predict_proba(x[view][query_ids]).astype(np.float64)
                    repeat_diff = float(np.abs(whole - whole_repeat).max())
                    checks[timing_name] = {
                        "rows": len(query_ids),
                        "chunk_size": 37,
                        "max_abs_difference": difference,
                        "repeat_max_abs_difference": repeat_diff,
                        "deterministic": repeat_diff <= 1e-6,
                        "passed": repeat_diff <= 1e-6,
                        "note": "LimiX-16M uses autocast mixed precision and [x_train, x_test] header preprocessing; query inference uses fixed chunk_size",
                    }
                    if repeat_diff > 1e-6:
                        raise RuntimeError(f"{name}: repeat inference differs by {repeat_diff}")
                else:
                    checks[timing_name] = {
                        "rows": len(query_ids),
                        "chunk_size": 37,
                        "max_abs_difference": difference,
                        "tolerance": 1e-5,
                        "passed": difference <= 1e-5,
                    }
                    if difference > 1e-5:
                        raise RuntimeError(f"{name}: chunk inference differs by {difference}")
            with brace_gad.timed(current, "query_seconds"):
                val[i] = brace_gad.predict_chunked(clf, x[view], split["val"], chunk_size)
                test[i] = brace_gad.predict_chunked(clf, x[view], split["test"], chunk_size)
            current["query_rows"] = len(split["val"]) + len(split["test"])
            current["query_rows_per_second"] = current["query_rows"] / current["query_seconds"]
            del clf
            gc.collect()
        if versions == "both" and i < 2:
            for target, source in zip(posts["v2"], posts["v1"]):
                target[i] = source[i]
            for target, source in zip(chunk_evidence["v2"], chunk_evidence["v1"]):
                target[i] = source[i]
        print(
            json.dumps({"utc": brace_gad.utc(), "component": timing_name, "timing": current, "chunk_check": checks[timing_name]}),
            flush=True,
        )
    arrays = {
        "train_node_id": train,
        "train_label": y_train,
        "fold_id": fold_id,
        "val_node_id": split["val"],
        "test_node_id": split["test"],
        "chunk_check_node_id": query_ids,
        "component_names": np.asarray(brace_gad.COMPONENTS),
        "versions": np.asarray(requested),
    }
    version_details = {}
    for version in requested:
        oof, val, test = posts[version]
        y_val = split["label"][split["val"]] if version == "v2" else None
        suffix = "" if version == requested[0] else f"_{version}"
        with brace_gad.timed(stages, f"main_mixture_calibration{suffix}"):
            if y_val is None:
                p_val, p_test, mixture = brace_gad.combine(oof, val, test, y_train)
            else:
                p_val, p_test, mixture = brace_gad.combine(oof, val, test, y_train, y_val=y_val)
        with brace_gad.timed(stages, f"ego_mixture_calibration{suffix}"):
            ego_val, ego_test, ego_mixture = brace_gad.combine(oof, val, test, y_train, [0, 2], y_val=y_val)
        _, mixture_labels, mixture_weights = brace_gad.mixture_rows(oof, val, y_train, y_val)
        version_arrays = {
            "oof": oof,
            "row_weights": brace_gad.row_weights(y_train),
            "val_p1": p_val,
            "test_p1": p_test,
            "val_components": val[:, :, 1],
            "test_components": test[:, :, 1],
            "val_posteriors": val,
            "test_posteriors": test,
            "ego_val_p1": ego_val,
            "ego_test_p1": ego_test,
            "mixture_node_id": train if y_val is None else np.concatenate((train, split["val"])),
            "mixture_label": mixture_labels,
            "mixture_row_weights": mixture_weights,
        }
        version_arrays.update(chunk_whole=chunk_evidence[version][0], chunk_split=chunk_evidence[version][1])
        arrays.update({f"{version}_{key}": value for key, value in version_arrays.items()})
        if version == requested[0]:
            arrays.update(version_arrays)
        version_details[version] = {
            "mixture": mixture,
            "ego_mixture": ego_mixture,
            "lr_class_weight": "balanced" if version == "v1" else None,
            "chunk_checks": {
                name: checks[f"{name}-v2" if version == "v2" and i >= 2 else name]
                for i, name in enumerate(brace_gad.COMPONENTS)
            },
        }
    primary = version_details[requested[0]]
    return arrays, {
        "scaling": scaling,
        "mixture": primary["mixture"],
        "ego_mixture": primary["ego_mixture"],
        "versions": version_details,
        "stage_seconds": stages,
        "chunk_checks": primary["chunk_checks"],
        "component_timing": timing,
        "folds": [
            {
                "fold": k,
                "fit_class_counts": np.bincount(y_train[a], minlength=2).tolist(),
                "held_out_class_counts": np.bincount(y_train[b], minlength=2).tolist(),
            }
            for k, (a, b) in enumerate(split_folds)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gad-root", type=Path, required=True, help="Unpacked gad_pkg directory containing experiments/gad")
    parser.add_argument("--views-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ref-hashes", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["amazon", "yelp", "tfinance", "tsocial"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    if args.ref_hashes:
        check_ref_views(args.views_dir, args.ref_hashes)

    if str(args.gad_root.resolve()) not in sys.path:
        sys.path.insert(0, str(args.gad_root.resolve()))

    import torch
    from experiments.gad import brace_gad
    from experiments.gad.brace_core import _lr
    from experiments.gad.data import load_split
    from experiments.gad.graph_views import load_views
    from experiments.gad.metrics import find_threshold, score

    torch.set_num_threads(4)
    predictor = get_predictor(args.repo_dir, args.weights, args.config_path, device="cuda")
    repo_commit = subprocess.check_output(["git", "-C", str(args.repo_dir), "rev-parse", "HEAD"], text=True).strip()

    def limix_factory(name, seed, checkpoint, inference_precision=None, lr_class_weight="balanced"):
        if name.startswith("TabPFN"):
            return LimiXClassifierAdapter(predictor, random_state=seed)
        return _lr("frozen", class_weight=lr_class_weight)

    # Bypass tabpfn/torch exact-version gate while preserving frozen metrics and stacking logic.
    for dataset in args.datasets:
        views = load_views(args.views_dir / f"{dataset}.npz")
        split, split_hash = load_split(args.split_dir, dataset)
        if not np.array_equal(views["node_id"], np.arange(len(split["label"]))):
            raise RuntimeError(f"{dataset}: view node order mismatch")

        for seed in args.seeds:
            out_dir = args.output_dir / dataset / f"seed_{seed}"
            if (out_dir / "done").is_file() and (out_dir / "record.json").is_file() and (out_dir / "pred.npz").is_file():
                print(json.dumps({"skip_existing": f"{dataset}/{seed}"}), flush=True)
                continue
            if out_dir.exists():
                for item in out_dir.iterdir():
                    item.unlink()
            else:
                out_dir.mkdir(parents=True, exist_ok=True)

            started = time.perf_counter()
            started_utc = utc()
            torch.cuda.reset_peak_memory_stats()
            progress = {"output_dir": str(out_dir), "started_utc": started_utc, "dataset": dataset, "seed": seed, "stage_seconds": {}}
            arrays, details = predict_limix_gad(
                brace_gad,
                views,
                split,
                seed,
                args.weights,
                chunk_size=args.chunk_size,
                factory=partial(limix_factory),
                progress=progress,
                versions="both",
            )
            results = brace_gad.evaluate(arrays, split)

            # Independent recomputation check using experiments/gad/metrics.py
            y_val = split["label"][split["val"]]
            y_test = split["label"][split["test"]]
            for arm_key, pair in (("BRACE", ("val_p1", "test_p1")), ("BRACE-v2", ("v2_val_p1", "v2_test_p1")), ("BRACE-v1", ("v1_val_p1", "v1_test_p1"))):
                th = find_threshold(y_val, arrays[pair[0]])
                re_test = score(y_test, arrays[pair[1]], th)
                for mname in ("auroc", "auprc", "macro_f1"):
                    if abs(re_test[mname] - results[arm_key]["test"][mname]) > 1e-12:
                        raise RuntimeError(f"{dataset}/{seed}/{arm_key}/{mname}: verification mismatch")

            np.savez_compressed(out_dir / "pred.npz", **arrays)
            component_alias = {"TabPFN-ego": "LimiX-ego", "TabPFN-graph": "LimiX-graph", "LR-ego": "LR-ego", "LR-graph": "LR-graph"}
            record = {
                "status": "completed",
                "mode": "formal",
                "backbone": "LimiX-16M",
                "dataset": dataset,
                "seed": seed,
                "started_utc": started_utc,
                "finished_utc": utc(),
                "seconds": time.perf_counter() - started,
                "environment": {
                    "host": "colab",
                    "python": platform.python_version(),
                    "device": torch.cuda.get_device_name(0),
                    "torch": torch.__version__,
                    "repo_commit": repo_commit,
                    "weight_sha256": sha256_file(args.weights),
                    "config_sha256": sha256_file(args.config_path),
                },
                "component_alias": component_alias,
                "view_sha256": sha256_file(args.views_dir / f"{dataset}.npz"),
                "split_sha256": split_hash,
                "pred_sha256": sha256_file(out_dir / "pred.npz"),
                "evaluation": results,
                **details,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            }
            (out_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
            (out_dir / "done").write_text(utc() + "\n", encoding="utf-8", newline="\n")
            print(json.dumps({
                "dataset": dataset,
                "seed": seed,
                "BRACE_v2_test": results["BRACE-v2"]["test"],
                "LimiX_graph_test": results["TabPFN-graph"]["test"],
                "seconds": round(record["seconds"], 2),
            }), flush=True)


if __name__ == "__main__":
    main()
