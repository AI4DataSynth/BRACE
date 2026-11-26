"""Independent scoring of the TabPFN-Bank pilot reading and its go/no-go gates (registration_pilot.md).

Query rows are rebuilt from the frozen protocol and labels are read from the node files here,
so nothing is taken from the files that produced the predictions except the predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "interbank" / "nodes"
sys.path.insert(0, str(ROOT / "frozen" / "BRACE_2023_20260928"))
from core_episode_protocol import fewshot_indices, previous_quarter  # noqa: E402
import brace_stack  # noqa: E402

PILOT_TARGETS = [f"{y}Q{q}" for y in (2019, 2020) for q in (1, 2, 3, 4)]
ARMS = ("C", "C-stat", "B1")
ARRAY_KEYS = {"query_probability", "oof_probability", "support", "query", "support_labels", "prediction"}
GO_MEAN, GO_WORST = 0.003, -0.003
# Collapse is judged on the decoded predictions pooled over the pilot episodes; the frozen v2
# components already decode the rarest 2019 grade to 0.9-1.7% of single episodes.
MIN_SHARE = 0.01


def labels(target: str) -> np.ndarray:
    """Released grade of every bank at `target`, 0-based, from file t-1."""
    frame = pd.read_csv(DATA / f"{previous_quarter(target)}.csv").set_index("index").sort_index()
    y = frame["rank_next_quarter"].to_numpy(dtype=np.float64)
    if not np.isin(y, [1, 2, 3, 4]).all():
        raise ValueError(f"unexpected labels for {target}")
    return y.astype(np.int64) - 1


def query_rows(target: str, support_seed: int) -> tuple[np.ndarray, np.ndarray]:
    y = labels(target)
    _, query, _ = fewshot_indices(y, 100, support_seed)
    return np.asarray(query), y[np.asarray(query)]


def class_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = 4) -> list[float]:
    scores = []
    for c in range(k):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return scores


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = 4) -> float:
    return float(np.mean(class_f1(y_true, y_pred, k)))


def engineering(pred: np.ndarray, proba: np.ndarray | None, k: int = 4) -> dict:
    shares = np.bincount(pred, minlength=k) / len(pred)
    out = {"min_predicted_share": float(shares.min()), "below_1pct": bool(shares.min() < MIN_SHARE)}
    if proba is not None:
        out["finite"] = bool(np.isfinite(proba).all())
    return out


def load_archive(directory: Path, support_seed: int = 43, targets=PILOT_TARGETS) -> tuple[dict, dict]:
    """Read archived posteriors, check them against the protocol and decode them again."""
    predictions, checks = {}, {}
    for arm in ARMS:
        for target in targets:
            stem = directory / f"{arm}_train0_E1_{target}_model0_support{support_seed}"
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
                if set(archive.files) != ARRAY_KEYS:
                    raise ValueError(f"{stem.name}: unexpected arrays {sorted(archive.files)}")
                arrays = {key: archive[key] for key in ARRAY_KEYS}
            meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            if (meta["candidate"], meta["target"], meta["estimators"], meta["model_seed"]) != (arm, target, 1, 0):
                raise ValueError(f"{stem.name}: metadata identity mismatch")
            y = labels(target)
            support, query, _ = fewshot_indices(y, 100, support_seed)
            if not (np.array_equal(arrays["support"], support) and np.array_equal(arrays["query"], query)):
                raise ValueError(f"{stem.name}: support or query differs from the protocol")
            if not np.array_equal(arrays["support_labels"], y[support]):
                raise ValueError(f"{stem.name}: support labels differ from the node files")
            q, oof = arrays["query_probability"], arrays["oof_probability"]
            finite = bool(np.isfinite(q).all() and np.isfinite(oof).all())
            normalized = bool(np.allclose(q.sum(1), 1, atol=1e-5) and np.allclose(oof.sum(1), 1, atol=1e-5))
            calibrated, _ = brace_stack.bcts_exact(q, oof, y[support])
            decoded = np.asarray(brace_stack.wopt(calibrated)[0], dtype=np.int64)
            checks[f"{arm}|{target}"] = {"finite": finite, "rows_sum_to_one": normalized,
                                         "archived_prediction_equal": bool(np.array_equal(decoded, arrays["prediction"]))}
            predictions[(arm, target)] = (decoded, np.vstack((q, oof)))
    return predictions, checks


def score(predictions: dict, support_seed: int = 43, targets=PILOT_TARGETS) -> dict:
    """predictions[(arm, target)] = (decoded query predictions, query posteriors or None)."""
    arms = sorted({arm for arm, _ in predictions})
    years = sorted({int(t[:4]) for t in targets})
    per_episode, per_year, per_year_accuracy, engineering_by_arm = {}, {}, {}, {}
    for arm in arms:
        for target in targets:
            pred, proba = predictions[(arm, target)]
            query, truth = query_rows(target, support_seed)
            if len(pred) != len(query):
                raise ValueError(f"{arm} {target}: {len(pred)} predictions for {len(query)} query rows")
            pred = np.asarray(pred)
            per_episode[f"{arm}|{target}"] = {"macro_f1": macro_f1(truth, pred),
                                              "accuracy": float(np.mean(truth == pred)),
                                              "class_f1": class_f1(truth, pred),
                                              **engineering(pred, proba)}
        for year in years:
            year_targets = [t for t in targets if int(t[:4]) == year]
            per_year[f"{arm}|{year}"] = float(np.mean([per_episode[f"{arm}|{t}"]["macro_f1"] for t in year_targets]))
            per_year_accuracy[f"{arm}|{year}"] = float(np.mean([per_episode[f"{arm}|{t}"]["accuracy"]
                                                                for t in year_targets]))
        pooled = np.concatenate([np.asarray(predictions[(arm, t)][0]) for t in targets])
        pooled_min = float((np.bincount(pooled, minlength=4) / len(pooled)).min())
        engineering_by_arm[arm] = {"finite": all(per_episode[f"{arm}|{t}"].get("finite", True) for t in targets),
                                   "pooled_min_share": pooled_min,
                                   "no_collapse": pooled_min >= MIN_SHARE,
                                   "episodes_below_1pct": [t for t in targets
                                                           if per_episode[f"{arm}|{t}"]["below_1pct"]]}
    out = {"per_episode": per_episode, "per_year": per_year, "per_year_accuracy": per_year_accuracy,
           "engineering_by_arm": engineering_by_arm}
    if "C" in arms:
        out["engineering_go_C"] = engineering_by_arm["C"]["finite"] and engineering_by_arm["C"]["no_collapse"]
    if "C" in arms and "B1" in arms:
        diff = {year: per_year[f"C|{year}"] - per_year[f"B1|{year}"] for year in years}
        mean, worst = float(np.mean(list(diff.values()))), float(min(diff.values()))
        out["C_minus_B1"] = {"by_year": diff, "mean": mean, "worst_year": worst,
                             "effect_go": bool(mean >= GO_MEAN and worst >= GO_WORST),
                             "accuracy_by_year": {year: per_year_accuracy[f"C|{year}"] - per_year_accuracy[f"B1|{year}"]
                                                  for year in years}}
    if "C" in arms and "C-stat" in arms:
        out["C_minus_Cstat"] = {year: per_year[f"C|{year}"] - per_year[f"C-stat|{year}"] for year in years}
    return out


if __name__ == "__main__":
    import argparse
    import hashlib

    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="directory holding the posterior files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    predictions, checks = load_archive(args.archive)
    result = score(predictions)
    result["archive_checks"] = checks
    result["archive_checks_pass"] = all(all(v.values()) for v in checks.values())
    result["scorer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("per_year", "per_year_accuracy", "C_minus_B1", "C_minus_Cstat",
                                             "engineering_by_arm", "engineering_go_C", "archive_checks_pass")},
                     indent=1))
