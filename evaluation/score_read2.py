"""Independent scoring of reading 2, the TabPFN-Bank model selection.

The node files supply labels and the frozen sampler supplies row order. Only
probabilities are taken from the inference archive to reconstruct predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import score_pilot as pilot


TARGETS = tuple(f"{year}Q{quarter}" for year in (2019, 2020) for quarter in range(1, 5))
SUPPORT_SEEDS = (43, 44, 45)
ARMS = ("A", "B", "C", "C-stat", "B1")
CANDIDATES = ("A", "B", "C")
SIMPLICITY = {arm: rank for rank, arm in enumerate(CANDIDATES)}


def load_archive(
    directory: Path, *, targets: tuple[str, ...] = TARGETS,
    support_seeds: tuple[int, ...] = SUPPORT_SEEDS,
) -> tuple[dict, dict]:
    """Verify all episodes against the frozen protocol and decode the posteriors."""
    predictions, checks = {}, {}
    for arm in ARMS:
        for seed in support_seeds:
            for target in targets:
                stem = directory / f"{arm}_train0_E1_{target}_model0_support{seed}"
                with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
                    if set(archive.files) != pilot.ARRAY_KEYS:
                        raise ValueError(f"{stem.name}: unexpected arrays {sorted(archive.files)}")
                    arrays = {key: archive[key] for key in pilot.ARRAY_KEYS}
                meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
                identity = (meta["candidate"], meta["training_seed"], meta["target"],
                            meta["estimators"], meta["model_seed"], meta["support_seed"])
                if identity != (arm, 0, target, 1, 0, seed):
                    raise ValueError(f"{stem.name}: metadata identity mismatch")
                y = pilot.labels(target)
                support, query, _ = pilot.fewshot_indices(y, 100, seed)
                if not (np.array_equal(arrays["support"], support)
                        and np.array_equal(arrays["query"], query)):
                    raise ValueError(f"{stem.name}: support or query differs from the protocol")
                if not np.array_equal(arrays["support_labels"], y[support]):
                    raise ValueError(f"{stem.name}: support labels differ from the node files")
                q, oof = arrays["query_probability"], arrays["oof_probability"]
                if q.shape != (len(query), 4) or oof.shape != (len(support), 4):
                    raise ValueError(f"{stem.name}: probability shape mismatch")
                finite = bool(np.isfinite(q).all() and np.isfinite(oof).all())
                if not finite:
                    raise ValueError(f"{stem.name}: nonfinite probabilities")
                normalized = bool(np.allclose(q.sum(1), 1, atol=1e-5)
                                  and np.allclose(oof.sum(1), 1, atol=1e-5))
                if not normalized:
                    raise ValueError(f"{stem.name}: probability rows do not sum to one")
                calibrated, _ = pilot.brace_stack.bcts_exact(q, oof, y[support])
                decoded = np.asarray(pilot.brace_stack.wopt(calibrated)[0], dtype=np.int64)
                key = f"{arm}|{seed}|{target}"
                checks[key] = {"finite": finite, "rows_sum_to_one": normalized,
                               "archived_prediction_equal": bool(np.array_equal(decoded, arrays["prediction"]))}
                predictions[(arm, seed, target)] = (decoded, np.vstack((q, oof)))
    return predictions, checks


def select(per_year: dict, years: tuple[int, ...]) -> dict:
    """Apply the reading-2 selection rule exactly: maximize the worst year, then break near ties by simplicity."""
    differences = {}
    for arm in CANDIDATES:
        by_year = {year: per_year[f"{arm}|{year}"] - per_year[f"B1|{year}"] for year in years}
        differences[arm] = {"by_year": by_year, "mean": float(np.mean(list(by_year.values()))),
                            "M": float(min(by_year.values()))}
    largest = max(value["M"] for value in differences.values())
    near = [arm for arm in CANDIDATES if largest - differences[arm]["M"] < 0.001]
    winner = min(near, key=SIMPLICITY.__getitem__)
    return {"winner": winner, "stop": bool(differences[winner]["mean"] <= 0),
            "candidate_minus_B1": differences}


def score(
    predictions: dict, *, targets: tuple[str, ...] = TARGETS,
    support_seeds: tuple[int, ...] = SUPPORT_SEEDS,
) -> dict:
    """Score exactly the requested arm, seed, and target product."""
    expected = {(arm, seed, target) for arm in ARMS for seed in support_seeds for target in targets}
    if set(predictions) != expected:
        raise ValueError(f"episode set mismatch: missing {len(expected - set(predictions))}, "
                         f"unexpected {len(set(predictions) - expected)}")
    years = tuple(sorted({int(target[:4]) for target in targets}))
    per_episode, per_seed_year, per_year, per_year_accuracy, engineering_by_arm = {}, {}, {}, {}, {}
    for arm in ARMS:
        for seed in support_seeds:
            for target in targets:
                pred, proba = predictions[(arm, seed, target)]
                _, truth = pilot.query_rows(target, seed)
                pred = np.asarray(pred)
                if pred.shape != truth.shape or not np.isin(pred, np.arange(4)).all():
                    raise ValueError(f"{arm} support{seed} {target}: invalid query predictions")
                key = f"{arm}|{seed}|{target}"
                per_episode[key] = {"macro_f1": pilot.macro_f1(truth, pred),
                                    "accuracy": float(np.mean(truth == pred)),
                                    "class_f1": pilot.class_f1(truth, pred),
                                    "predicted_share": (np.bincount(pred, minlength=4) / len(pred)).tolist(),
                                    **pilot.engineering(pred, proba)}
            for year in years:
                keys = [f"{arm}|{seed}|{target}" for target in targets if int(target[:4]) == year]
                per_seed_year[f"{arm}|{seed}|{year}"] = {
                    "macro_f1": float(np.mean([per_episode[key]["macro_f1"] for key in keys])),
                    "accuracy": float(np.mean([per_episode[key]["accuracy"] for key in keys])),
                }
        for year in years:
            keys = [f"{arm}|{seed}|{target}" for seed in support_seeds
                    for target in targets if int(target[:4]) == year]
            per_year[f"{arm}|{year}"] = float(np.mean([per_episode[key]["macro_f1"] for key in keys]))
            per_year_accuracy[f"{arm}|{year}"] = float(np.mean([per_episode[key]["accuracy"] for key in keys]))
        pooled = np.concatenate([np.asarray(predictions[(arm, seed, target)][0])
                                 for seed in support_seeds for target in targets])
        shares = np.bincount(pooled, minlength=4) / len(pooled)
        episode_keys = [f"{arm}|{seed}|{target}" for seed in support_seeds for target in targets]
        engineering_by_arm[arm] = {
            "finite": all(per_episode[key]["finite"] for key in episode_keys),
            "pooled_predicted_share": shares.tolist(),
            "pooled_min_share": float(shares.min()),
            "no_collapse": bool(shares.min() >= pilot.MIN_SHARE),
            "episodes_below_1pct": [key for key in episode_keys if per_episode[key]["below_1pct"]],
        }
    selection = select(per_year, years)
    return {"per_episode": per_episode, "per_seed_year": per_seed_year,
            "per_year": per_year, "per_year_accuracy": per_year_accuracy,
            "engineering_by_arm": engineering_by_arm, **selection,
            "C_minus_Cstat": {year: per_year[f"C|{year}"] - per_year[f"C-stat|{year}"] for year in years}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="directory holding the posterior files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    predictions, checks = load_archive(args.archive)
    result = score(predictions)
    result["archive_checks"] = checks
    result["archive_check_failures"] = {key: [name for name, passed in value.items() if not passed]
                                        for key, value in checks.items() if not all(value.values())}
    result["archive_checks_pass"] = not result["archive_check_failures"]
    result["scorer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({key: result[key] for key in ("per_year", "candidate_minus_B1", "C_minus_Cstat",
                                                  "engineering_by_arm", "winner", "stop", "archive_checks_pass",
                                                  "archive_check_failures")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
