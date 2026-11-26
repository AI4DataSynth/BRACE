"""Certified BRACE mixtures on public graph anomaly detection views."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from .brace_core import EPS, MAX_ITER_FROZEN, _lr, balanced, bcts_exact, certified_weights
from .data import DATASETS, load_split, sha256
from .metrics import find_threshold, score

CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
COMPONENTS = ("TabPFN-ego", "TabPFN-graph", "LR-ego", "LR-graph")


def utc():
    return datetime.now(timezone.utc).isoformat()


def scale_views(views):
    """Fit each MinMax scaler on all nodes, without accepting labels."""
    result, records = {}, {}
    for view in ("ego", "graph"):
        scaler = MinMaxScaler()
        result[view] = scaler.fit_transform(views[view])
        records[view] = {"n_samples_seen": int(scaler.n_samples_seen_),
                         "data_min": scaler.data_min_.tolist(), "data_max": scaler.data_max_.tolist()}
    return result, records


def folds(y_train, seed):
    if np.bincount(y_train, minlength=2).min() < 5:
        raise ValueError("Each training class requires at least five rows")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y_train)), y_train))


def row_weights(y_train):
    weights = balanced(y_train, k=2)
    return weights / weights.sum()


def component_factory(name, seed, checkpoint, inference_precision=None, lr_class_weight="balanced"):
    if name.startswith("TabPFN"):
        from tabpfn import TabPFNClassifier

        precision = {} if inference_precision is None else {"inference_precision": inference_precision}
        return TabPFNClassifier(model_path=str(checkpoint), device="cuda", random_state=seed,
                                n_jobs=4, n_estimators=4, **precision)
    return _lr("frozen", class_weight=lr_class_weight)


def fit_component(factory, name, seed, checkpoint, x, y):
    clf = factory(name, seed, checkpoint).fit(x, y)
    if list(clf.classes_) != [0, 1]:
        raise RuntimeError(f"{name}: classes {clf.classes_}")
    if name.startswith("LR") and hasattr(clf, "n_iter_") and int(clf.n_iter_.max()) >= MAX_ITER_FROZEN:
        raise RuntimeError(f"{name}: LogisticRegression stopped at its cap")
    return clf


def predict_chunked(clf, x, node_ids, chunk_size):
    result = np.empty((len(node_ids), 2), dtype=np.float64)
    for start in range(0, len(node_ids), chunk_size):
        ids = node_ids[start:start + chunk_size]
        result[start:start + len(ids)] = clf.predict_proba(x[ids]).astype(np.float64)
    return result


def apply_bcts(post, parameters):
    return np.exp(log_softmax(np.log(np.clip(post, EPS, 1.0)) / parameters["temperature"]
                             + np.asarray(parameters["bias"]), axis=1))


def mixture_rows(oof, val, y_train, y_val=None):
    """D11: each class-balanced half has mass 1/2 in v2."""
    if y_val is None:
        return oof, y_train, row_weights(y_train)
    return (np.concatenate((oof, val), axis=1), np.concatenate((y_train, y_val)),
            np.concatenate((row_weights(y_train) / 2, row_weights(y_val) / 2)))


def combine(oof, val, test, y_train, selected=None, y_val=None):
    indices = list(range(len(oof))) if selected is None else selected
    chosen_oof = oof[indices]
    fit_posts, fit_labels, fit_weights = mixture_rows(chosen_oof, val[indices], y_train, y_val)
    weights, certificate = certified_weights(list(fit_posts), fit_labels, fit_weights)
    mixed_oof = np.tensordot(weights, chosen_oof, axes=1)
    mixed_val = np.tensordot(weights, val[indices], axes=1)
    mixed_test = np.tensordot(weights, test[indices], axes=1)
    calibrated_val, calibration = bcts_exact(mixed_val, mixed_oof, y_train, k=2)
    calibrated_test = apply_bcts(mixed_test, calibration)
    return calibrated_val[:, 1], calibrated_test[:, 1], {
        "components": [COMPONENTS[i] for i in indices], "weights": weights,
        "certificate": certificate, "bcts": calibration,
        "weight_fit_rows": len(fit_labels), "bcts_fit_rows": len(y_train),
        "bcts_fit_source": "train_oof", "weight_fit_source": "train_oof" if y_val is None else "train_oof+val"}


@contextmanager
def timed(target, key):
    """Retain elapsed time even when a stage raises."""
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        target.setdefault("failed_stage", key)
        raise
    finally:
        target[key] = time.perf_counter() - started


def predict(views, split, seed, checkpoint, chunk_size=1024, factory=component_factory, progress=None,
            versions="v1"):
    """Fit components on train; v2 uses val labels for weights, never for BCTS or components."""
    if versions not in ("v1", "v2", "both"):
        raise ValueError(f"Unknown versions: {versions}")
    requested = ("v1", "v2") if versions == "both" else (versions,)
    progress = {} if progress is None else progress
    stages = progress.setdefault("stage_seconds", {})
    timing = progress.setdefault("component_timing", {})
    checks = progress.setdefault("chunk_checks", {})
    with timed(stages, "scaling"):
        x, scaling = scale_views(views)
    train = split["train"]
    y_train = split["label"][train]
    split_folds = folds(y_train, seed)
    fold_id = np.empty(len(train), dtype=np.int64)
    for fold, (_, held_out) in enumerate(split_folds):
        fold_id[held_out] = fold
    posts = {version: (np.empty((4, len(train), 2), dtype=np.float64),
                       np.empty((4, len(split["val"]), 2), dtype=np.float64),
                       np.empty((4, len(split["test"]), 2), dtype=np.float64)) for version in requested}
    query_ids = np.concatenate((split["val"][:67], split["test"][:62]))
    chunk_evidence = {version: (np.empty((4, len(query_ids), 2)), np.empty((4, len(query_ids), 2)))
                      for version in requested}
    jobs = [(i, name, requested[0]) for i, name in enumerate(COMPONENTS)]
    if versions == "both":
        jobs.extend((i, COMPONENTS[i], "v2") for i in (2, 3))
    for i, name, version in jobs:
        oof, val, test = posts[version]
        component_builder = partial(factory, lr_class_weight=None) if version == "v2" and i >= 2 else factory
        timing_name = f"{name}-v2" if version == "v2" and i >= 2 else name
        view = name.split("-")[1]
        fold_timings = []
        timing[timing_name] = {"fold_timings": fold_timings}
        current = timing[timing_name]
        with timed(current, "total_seconds"):
            with timed(current, "oof_seconds"):
                for fit_rows, held_out in split_folds:
                    fold_timing = {}
                    fold_timings.append(fold_timing)
                    with timed(fold_timing, "fit_seconds"):
                        clf = fit_component(component_builder, name, seed, checkpoint,
                                            x[view][train[fit_rows]], y_train[fit_rows])
                    with timed(fold_timing, "prediction_seconds"):
                        oof[i, held_out] = clf.predict_proba(x[view][train[held_out]]).astype(np.float64)
                    del clf
                    gc.collect()
            with timed(current, "full_fit_seconds"):
                clf = fit_component(component_builder, name, seed, checkpoint, x[view][train], y_train)
            with timed(current, "chunk_check_seconds"):
                whole = clf.predict_proba(x[view][query_ids]).astype(np.float64)
                chunked = predict_chunked(clf, x[view], query_ids, 37)
                chunk_evidence[version][0][i] = whole
                chunk_evidence[version][1][i] = chunked
                difference = float(np.abs(whole - chunked).max())
                checks[timing_name] = {"rows": len(query_ids), "chunk_size": 37, "max_abs_difference": difference,
                                "tolerance": 1e-5, "passed": difference <= 1e-5}
                if difference > 1e-5:
                    raise RuntimeError(f"{name}: chunk inference differs by {difference}")
            with timed(current, "query_seconds"):
                val[i] = predict_chunked(clf, x[view], split["val"], chunk_size)
                test[i] = predict_chunked(clf, x[view], split["test"], chunk_size)
            current["query_rows"] = len(split["val"]) + len(split["test"])
            current["query_rows_per_second"] = current["query_rows"] / current["query_seconds"]
            del clf
            gc.collect()
        if versions == "both" and i < 2:
            for target, source in zip(posts["v2"], posts["v1"]):
                target[i] = source[i]
            for target, source in zip(chunk_evidence["v2"], chunk_evidence["v1"]):
                target[i] = source[i]
        print(json.dumps({"utc": utc(), "component": timing_name, "timing": current,
                          "chunk_check": checks[timing_name]}),
              flush=True)
    arrays = {"train_node_id": train, "train_label": y_train, "fold_id": fold_id,
              "val_node_id": split["val"], "test_node_id": split["test"],
              "chunk_check_node_id": query_ids,
              "component_names": np.asarray(COMPONENTS), "versions": np.asarray(requested)}
    version_details = {}
    for version in requested:
        oof, val, test = posts[version]
        y_val = split["label"][split["val"]] if version == "v2" else None
        suffix = "" if version == requested[0] else f"_{version}"
        with timed(stages, f"main_mixture_calibration{suffix}"):
            if y_val is None:
                p_val, p_test, mixture = combine(oof, val, test, y_train)
            else:
                p_val, p_test, mixture = combine(oof, val, test, y_train, y_val=y_val)
        with timed(stages, f"ego_mixture_calibration{suffix}"):
            ego_val, ego_test, ego_mixture = combine(oof, val, test, y_train, [0, 2], y_val=y_val)
        _, mixture_labels, mixture_weights = mixture_rows(oof, val, y_train, y_val)
        version_arrays = {"oof": oof, "row_weights": row_weights(y_train),
                          "val_p1": p_val, "test_p1": p_test, "val_components": val[:, :, 1],
                          "test_components": test[:, :, 1], "val_posteriors": val, "test_posteriors": test,
                          "ego_val_p1": ego_val, "ego_test_p1": ego_test,
                          "mixture_node_id": train if y_val is None else np.concatenate((train, split["val"])),
                          "mixture_label": mixture_labels, "mixture_row_weights": mixture_weights}
        version_arrays.update(chunk_whole=chunk_evidence[version][0], chunk_split=chunk_evidence[version][1])
        arrays.update({f"{version}_{key}": value for key, value in version_arrays.items()})
        if version == requested[0]:
            arrays.update(version_arrays)
        version_details[version] = {"mixture": mixture, "ego_mixture": ego_mixture,
                                    "lr_class_weight": "balanced" if version == "v1" else None,
                                    "chunk_checks": {name: checks[f"{name}-v2" if version == "v2" and i >= 2
                                                                 else name] for i, name in enumerate(COMPONENTS)}}
    primary = version_details[requested[0]]
    return arrays, {"scaling": scaling, "mixture": primary["mixture"], "ego_mixture": primary["ego_mixture"],
                    "versions": version_details,
                    "stage_seconds": stages,
                    "chunk_checks": primary["chunk_checks"], "component_timing": timing,
                    "folds": [{"fold": k, "fit_class_counts": np.bincount(y_train[a], minlength=2).tolist(),
                               "held_out_class_counts": np.bincount(y_train[b], minlength=2).tolist()}
                              for k, (a, b) in enumerate(split_folds)]}


def evaluation(y_val, p_val, y_test, p_test):
    threshold = find_threshold(y_val, p_val)
    return {"threshold": threshold, "val": score(y_val, p_val, threshold),
            "test": score(y_test, p_test, threshold)}


def evaluate(arrays, split):
    y_val, y_test = split["label"][split["val"]], split["label"][split["test"]]
    arrays.update(val_label=y_val, test_label=y_test)
    results = {"BRACE": evaluation(y_val, arrays["val_p1"], y_test, arrays["test_p1"]),
               "BRACE-ego": evaluation(y_val, arrays["ego_val_p1"], y_test, arrays["ego_test_p1"])}
    for i, name in enumerate(COMPONENTS):
        results[name] = evaluation(y_val, arrays["val_components"][i], y_test, arrays["test_components"][i])
    for version in arrays.get("versions", []):
        results[f"BRACE-{version}"] = evaluation(y_val, arrays[f"{version}_val_p1"],
                                                 y_test, arrays[f"{version}_test_p1"])
        results[f"BRACE-{version}-ego"] = evaluation(y_val, arrays[f"{version}_ego_val_p1"],
                                                     y_test, arrays[f"{version}_ego_test_p1"])
        if version == "v2":
            for i, view in ((2, "ego"), (3, "graph")):
                results[f"LR-v2-{view}"] = evaluation(y_val, arrays[f"{version}_val_components"][i],
                                                      y_test, arrays[f"{version}_test_components"][i])
    return results


def environment(checkpoint):
    import torch

    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "scipy", "scikit-learn", "tabpfn", "torch")}
    expected = {"tabpfn": "2.0.9", "scikit-learn": "1.6.1", "torch": "2.6.0+cu124"}
    for name, version in expected.items():
        if versions[name] != version:
            raise RuntimeError(f"{name}: {versions[name]} != {version}")
    digest = sha256(checkpoint)
    if digest != CKPT_SHA256:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: {digest}")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "4":
            raise RuntimeError(f"{name} must equal 4")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Process nice must be at least 10")
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    return {"versions": versions, "checkpoint_sha256": digest, "python": sys.version,
            "platform": platform.platform(), "device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "threads": {name: os.environ[name] for name in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "nice": os.getpriority(os.PRIO_PROCESS, 0)}


def _main(progress):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--split-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-memory-limit-gib", type=float)
    parser.add_argument("--pilot-full-query", action="store_true")
    parser.add_argument("--inference-precision", choices=("auto", "float32"), default="auto")
    parser.add_argument("--versions", choices=("v1", "v2", "both"), default="v1")
    args = parser.parse_args()
    if args.pilot_memory_limit_gib is not None and not args.pilot:
        parser.error("A memory limit is available only for a profiling pilot")
    if args.pilot_full_query and not args.pilot:
        parser.error("Full-query profiling is available only for a pilot")
    started, started_utc = time.perf_counter(), utc()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    progress.update(output_dir=str(args.output_dir), started_utc=started_utc,
                    mode="pilot" if args.pilot else "formal", dataset=args.dataset, seed=args.seed,
                    inference_precision=args.inference_precision, requested_versions=args.versions)
    stages = progress.setdefault("stage_seconds", {})
    with timed(stages, "environment"):
        env = environment(args.checkpoint)
    if args.pilot_memory_limit_gib is not None:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.pilot_memory_limit_gib * 2**30 / total
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        env["pilot_allocator_limit_gib"] = args.pilot_memory_limit_gib
    from .graph_views import load_views

    with timed(stages, "view_split_loading"):
        views = load_views(args.views)
        split, split_hash = load_split(args.split_dir, args.dataset)
    if not np.array_equal(views["node_id"], np.arange(len(split["label"]))):
        raise RuntimeError("View node order does not match the pinned split")
    if args.pilot and not args.pilot_full_query:
        split = {**split, "val": split["val"][:args.chunk_size], "test": split["test"][:args.chunk_size]}
    factory = component_factory
    deviations = []
    if args.inference_precision == "float32":
        import torch

        factory = partial(component_factory, inference_precision=torch.float32)
        deviations.append("All TabPFN OOF and full-training fits use inference_precision=torch.float32; "
                          "frozen BRACE uses the library default auto precision. Other constructor parameters unchanged.")
    arrays, details = predict(views, split, args.seed, args.checkpoint, args.chunk_size,
                              factory=factory, progress=progress, versions=args.versions)
    with timed(stages, "evaluation"):
        results = evaluate(arrays, split)
    with timed(stages, "save_predictions"):
        np.savez_compressed(args.output_dir / "pred.npz", **arrays)
    import resource
    import torch

    code = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    provenance_path = Path(__file__).resolve().parents[2] / "followup/gad_brace/source_snapshot.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    if provenance is None:
        raise RuntimeError("Source snapshot is required")
    record = {"status": "completed", "mode": "pilot" if args.pilot else "formal", "dataset": args.dataset,
              "seed": args.seed, "started_utc": started_utc, "finished_utc": utc(),
              "seconds": time.perf_counter() - started, "environment": env, "code_sha256": code,
              "source_snapshot": provenance, "view_sha256": sha256(args.views), "split_sha256": split_hash,
              "view_metadata": views["metadata"], "pred_sha256": sha256(args.output_dir / "pred.npz"),
              "chunk_size": args.chunk_size, "inference_precision": args.inference_precision,
              "requested_versions": args.versions,
              "numeric_deviations_from_frozen": deviations, "pilot_full_query": args.pilot_full_query,
              "evaluation": results, **details,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
              "command": sys.argv}
    (args.output_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    (args.output_dir / "done").write_text(utc() + "\n")
    print(json.dumps({"dataset": args.dataset, "seed": args.seed, "evaluation": results,
                      "seconds": record["seconds"], "peak_reserved_bytes": record["peak_reserved_bytes"]}), flush=True)


def main():
    progress = {}
    try:
        with timed(progress, "seconds"):
            _main(progress)
    except BaseException:
        import resource
        import traceback

        if "output_dir" in progress:
            output = Path(progress["output_dir"])
            failure = {"status": "failed", "utc": utc(), "error": traceback.format_exc(), **progress,
                       "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
            torch_module = sys.modules.get("torch")
            if torch_module is not None and torch_module.cuda.is_initialized():
                failure["peak_allocated_bytes"] = torch_module.cuda.max_memory_allocated()
                failure["peak_reserved_bytes"] = torch_module.cuda.max_memory_reserved()
            (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
