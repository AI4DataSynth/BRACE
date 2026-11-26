"""Independently reconstruct development scores and KKT certificates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .components import CANDIDATES
from .protocol import load_development
from .runtime import code_sha256, file_sha256, utc, write_json


def independent_metrics(y, p, threshold):
    positive = y == 1
    n1, n0 = int(positive.sum()), int((~positive).sum())
    auc = (rankdata(p)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    predicted = p > threshold
    tp, tn = int((predicted & positive).sum()), int((~predicted & ~positive).sum())
    fp, fn = int((predicted & ~positive).sum()), int((~predicted & positive).sum())
    macro = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
    return {"auroc": float(auc), "macro_f1": float(macro)}


def balanced(y):
    weight = 1 / np.bincount(y, minlength=2)[y]
    return weight / weight.sum()


def reconstruct(oof, selection, query, labels, y_selection, mixture):
    weight = np.asarray(mixture["weights"])
    if np.min(weight) < 0 or abs(weight.sum() - 1) > 1e-10:
        raise AssertionError("Mixture is outside the probability simplex")
    if y_selection is None:
        posts, ys, rows = oof, labels, balanced(labels)
    else:
        posts = np.concatenate((oof, selection), axis=1)
        ys = np.concatenate((labels, y_selection))
        rows = np.concatenate((balanced(labels) / 2, balanced(y_selection) / 2))
    own = np.clip(posts[:, np.arange(len(ys)), ys], 1e-12, None)
    gradient = own @ (rows / (weight @ own))
    support = weight > 0
    if np.max(np.abs(gradient[support] - 1)) > 1e-7:
        raise AssertionError("Independent KKT support check failed")
    if (~support).any() and np.max(gradient[~support] - 1) > 1e-7:
        raise AssertionError("Independent KKT rest check failed")
    calibration = mixture["bcts"]
    if mixture["bcts_fit_rows"] != len(labels) or mixture["bcts_fit_source"] != "train_oof":
        raise AssertionError("BCTS was not fitted only on OOF rows")
    mixed_oof = np.tensordot(weight, oof, axes=1)
    logp = np.log(np.clip(mixed_oof, 1e-12, 1))
    inv_temperature = 1 / calibration["temperature"]
    logits = logp * inv_temperature + calibration["bias"]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    error = exp / exp.sum(axis=1, keepdims=True)
    error[np.arange(len(labels)), labels] -= 1
    gradient = [float((error * logp).sum() * inv_temperature / len(labels)), float(error[:, 1].mean())]
    if max(abs(value) for value in gradient) > 1e-6:
        raise AssertionError("Independent OOF BCTS gradient check failed")

    def calibrated(values):
        mixed = np.tensordot(weight, values, axes=1)
        logits = np.log(np.clip(mixed, 1e-12, 1)) / calibration["temperature"] + calibration["bias"]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return (exp / exp.sum(axis=1, keepdims=True))[:, 1]

    return calibrated(selection), calibrated(query)


def verify_candidate(data, root, candidate):
    path = root / candidate
    record = json.loads((path / "record.json").read_text(encoding="utf-8"))
    if record["code_sha256"] != code_sha256():
        raise AssertionError("Code differs from the recorded implementation")
    components = CANDIDATES[candidate]
    predictions = []
    for component in components:
        source = root / "components" / component.name
        source_record = json.loads((source / "record.json").read_text(encoding="utf-8"))
        if file_sha256(source / "predictions.npz") != source_record["prediction_sha256"]:
            raise AssertionError("Component cache hash mismatch")
        with np.load(source / "predictions.npz") as archive:
            predictions.append({key: archive[key] for key in archive.files})
    query, mixture = predictions[0]["query_ids"], predictions[0]["mixture_ids"]
    for prediction in predictions:
        np.testing.assert_array_equal(query, prediction["query_ids"])
        np.testing.assert_array_equal(mixture, prediction["mixture_ids"])
    oof = np.stack([values["oof"] for values in predictions])
    post = np.stack([values["posterior"] for values in predictions])
    ys, yd = data.labels[mixture], data.labels[query]
    evaluation = record["evaluation"]
    with np.load(path / "development.npz") as archive:
        probability = archive["probability"]
        np.testing.assert_array_equal(query, archive["query_ids"])
    metrics = []
    parts = evaluation["folds"] if data.protocol == "S" else [evaluation]
    for part in parts:
        if data.protocol == "S":
            fit, held = np.array(part["fit_index"]), np.array(part["score_index"])
            if np.intersect1d(fit, held).size or len(fit) + len(held) != len(query):
                raise AssertionError("Validation folds overlap or omit rows")
            p_fit, p_held = reconstruct(oof, post[:, fit], post[:, held], ys, yd[fit], part["mixture"])
            y_fit, y_held = yd[fit], yd[held]
            np.testing.assert_allclose(p_held, probability[held], rtol=0, atol=1e-12)
        else:
            p_fit, p_held = reconstruct(oof, post, post, ys, None, part["mixture"])
            y_fit, y_held = yd, yd
            np.testing.assert_allclose(p_held, probability, rtol=0, atol=1e-12)
        grid = np.linspace(.05, .95, 19)
        threshold = float(grid[np.argmax([independent_metrics(y_fit, p_fit, t)["macro_f1"] for t in grid])])
        if threshold != part["threshold"]:
            raise AssertionError("Independent threshold selection differs")
        values = independent_metrics(y_held, p_held, threshold)
        for key, value in values.items():
            np.testing.assert_allclose(value, part["metrics"][key], rtol=0, atol=1e-12)
        metrics.append(values)
    expected_score = float(np.mean([(value["auroc"] + value["macro_f1"]) / 2 for value in metrics]))
    np.testing.assert_allclose(expected_score, evaluation["score"], rtol=0, atol=1e-12)
    return {"candidate": candidate, "passed": True, "score": expected_score,
            "record_sha256": file_sha256(path / "record.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", choices=("S", "G"), required=True)
    parser.add_argument("--dataset", choices=("amazon", "yelp", "tfinance", "tsocial"), required=True)
    parser.add_argument("--seed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_development(args.data, args.dataset, args.protocol)
    checks = [verify_candidate(data, args.seed_root, name) for name in CANDIDATES]
    write_json(args.output, {"passed": True, "finished_utc": utc(), "checks": checks,
                            "code_sha256": code_sha256()})
    print(json.dumps({"passed": True, "candidate_count": len(checks)}))


if __name__ == "__main__":
    main()
