"""Independently verify saved predictions and metrics using NumPy and scikit-learn."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def independent_metrics(labels, probabilities, threshold):
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "macro_f1": float(f1_score(labels, probabilities > threshold, average="macro")),
    }


def independent_threshold(labels, probabilities):
    thresholds = np.linspace(0.05, 0.95, 19)
    values = [f1_score(labels, probabilities > threshold, average="macro") for threshold in thresholds]
    return float(thresholds[int(np.argmax(values))])


def check_record(record_path, split_dir, require_done=True):
    record_path = Path(record_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["status"] != "completed":
        raise ValueError("Record is not completed")
    if require_done and not (record_path.parent / "done").is_file():
        raise ValueError("Completion marker is missing")
    split_path = Path(split_dir) / f"{record['dataset']}.npz"
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if split_sha != record["split_sha256"]:
        raise ValueError("Split SHA256 differs from the recorded split")
    with np.load(split_path, allow_pickle=False) as source:
        split = {key: source[key] for key in ("train", "val", "test", "label")}
    prediction_path = record_path.parent / "pred_best.npz"
    prediction_sha = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    if prediction_sha != record["prediction_sha256"]:
        raise ValueError("Prediction SHA256 differs from the recorded artifact")
    with np.load(prediction_path, allow_pickle=False) as source:
        prediction = {key: source[key] for key in source.files}
    for part in ("val", "test"):
        ids, labels, probabilities = (prediction[f"{part}_{key}"] for key in ("ids", "labels", "prob"))
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not np.array_equal(ids, split[part]):
            raise ValueError(f"{part}: prediction ids differ from the split or its order")
        if not np.array_equal(labels, split["label"][ids]):
            raise ValueError(f"{part}: saved labels differ from the split labels")
        if probabilities.shape != labels.shape or probabilities.dtype != np.float32:
            raise ValueError(f"{part}: probabilities must be one float32 per node")
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(f"{part}: invalid probabilities")
    threshold = independent_threshold(prediction["val_labels"], prediction["val_prob"])
    if not np.isclose(threshold, record["threshold"], rtol=0, atol=1e-12):
        raise ValueError("Recorded threshold differs from the validation optimum")
    results = {}
    for part in ("val", "test"):
        metrics = independent_metrics(prediction[f"{part}_labels"], prediction[f"{part}_prob"], threshold)
        for key, value in metrics.items():
            if not np.isclose(value, record[f"{part}_metrics"][key], rtol=0, atol=1e-10):
                raise ValueError(f"{part}.{key}: recomputed {value} != recorded {record[f'{part}_metrics'][key]}")
        results[f"{part}_metrics"] = metrics
    history = record["epochs"]
    if len(history) != record["epochs_target"] or record["iterations_per_epoch"] != 128:
        raise ValueError("Recorded training duration differs from the declared protocol")
    best = max(history, key=lambda item: item["val_auroc"])
    if best["epoch"] != record["best_epoch"]:
        raise ValueError("Best epoch is not the first validation AUROC maximum")
    if not np.isclose(best["val_auroc"], results["val_metrics"]["auroc"], rtol=0, atol=1e-10):
        raise ValueError("Saved validation predictions do not match the selected epoch")
    return {
        "record": str(record_path), "verified": True, "threshold": threshold,
        "prediction_sha256": prediction_sha, "split_sha256": split_sha, **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split-dir", "--split", dest="split_dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, default=Path("results"))
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    records = [root / args.record] if args.record else sorted((root / args.output_dir).glob("*/*/seed*/record.json"))
    if not records:
        parser.error("No record.json files were found")
    failed = False
    for record_path in records:
        try:
            result = check_record(record_path, root / args.split_dir)
            result["record"] = Path(os.path.relpath(record_path, root)).as_posix()
            print(json.dumps(result, allow_nan=False))
        except Exception as error:
            failed = True
            print(f"FAIL {record_path.name}: {type(error).__name__}: {error}", file=sys.stderr)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
