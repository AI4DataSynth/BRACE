"""Score reading 2b (second training stage) with the reading-2 archive checks and metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import check_read2b_records
import score_read2 as read2


TARGETS = read2.TARGETS
SUPPORT_SEEDS = read2.SUPPORT_SEEDS


def arms(winner: str) -> tuple[str, ...]:
    if winner not in {"A", "B", "C"}:
        raise ValueError("W must be A, B, or C")
    return (winner, f"{winner}-R", "v2-R", f"{winner}-RO", "B1")


@contextmanager
def _archive_arms(requested: tuple[str, ...]):
    original = read2.ARMS
    read2.ARMS = requested
    try:
        yield
    finally:
        read2.ARMS = original


def load_archives(
    read2_directory: Path, read2b_directory: Path, winner: str, *,
    targets: tuple[str, ...] = TARGETS,
    support_seeds: tuple[int, ...] = SUPPORT_SEEDS,
) -> tuple[dict, dict]:
    """W and B1 from reading 2, the new arms from reading 2b, all with the reading-2 checks."""
    selected = arms(winner)
    with _archive_arms((winner, "B1")):
        old_predictions, old_checks = read2.load_archive(
            read2_directory, targets=targets, support_seeds=support_seeds)
    with _archive_arms(selected[1:4]):
        new_predictions, new_checks = read2.load_archive(
            read2b_directory, targets=targets, support_seeds=support_seeds)
    return old_predictions | new_predictions, old_checks | new_checks


def select(per_year: dict, years: tuple[int, ...], winner: str) -> dict:
    """Maximize worst-year lift; a gap below 0.001 favors W."""
    continuation = f"{winner}-R"
    lifts = {}
    for arm in (winner, continuation):
        by_year = {year: per_year[f"{arm}|{year}"] - per_year[f"B1|{year}"] for year in years}
        lifts[arm] = {"by_year": by_year, "mean": float(np.mean(list(by_year.values()))),
                      "M": float(min(by_year.values()))}
    chosen = continuation if lifts[continuation]["M"] - lifts[winner]["M"] >= 0.001 else winner
    return {"winner": chosen, "stop": bool(lifts[chosen]["mean"] <= 0),
            "candidate_minus_B1": lifts}


def _rename_keys(table: dict, aliases: dict[str, str]) -> dict:
    return {"|".join((aliases[key.split("|", 1)[0]], *key.split("|")[1:])): value
            for key, value in table.items()}


def score(
    predictions: dict, winner: str, *, targets: tuple[str, ...] = TARGETS,
    support_seeds: tuple[int, ...] = SUPPORT_SEEDS,
) -> dict:
    """Use the reading-2 episode scoring and engineering checks, then the reading-2b selection."""
    selected = arms(winner)
    aliases = dict(zip(read2.ARMS, selected))
    reverse = {value: key for key, value in aliases.items()}
    old_names = {(reverse[arm], seed, target): value for (arm, seed, target), value in predictions.items()}
    base = read2.score(old_names, targets=targets, support_seeds=support_seeds)
    result = {key: _rename_keys(base[key], aliases) for key in
              ("per_episode", "per_seed_year", "per_year", "per_year_accuracy")}
    result["engineering_by_arm"] = {aliases[arm]: value for arm, value in base["engineering_by_arm"].items()}
    years = tuple(sorted({int(target[:4]) for target in targets}))
    result.update(select(result["per_year"], years, winner))
    result["report_only"] = {arm: {
        year: result["per_year"][f"{arm}|{year}"] - result["per_year"][f"B1|{year}"]
        for year in years} for arm in selected[2:4]}
    return result


def verify_prerequisites(checkpoints: Path, records_root: Path, winner: str) -> dict:
    """Reject incomplete checkpoints or training records before loading any posterior."""
    checks = json.loads(checkpoints.read_text(encoding="utf-8"))
    required = arms(winner)[1:4]
    if any(arm not in checks for arm in required):
        raise ValueError("checkpoint checks do not cover all three new arms")
    for arm in required:
        item = checks[arm]
        if (item.get("ok") is not True or type(item.get("step")) is not int
                or item["step"] != 5000 or item.get("truncated") is not False):
            raise ValueError(f"{arm}: checkpoint failed step or truncation check")
    records = check_read2b_records.check(records_root, winner)
    if not records["records_pass"]:
        raise ValueError("stage-2 training records failed; see check_read2b_records.py")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("W", choices=("A", "B", "C"))
    parser.add_argument("--read2-archive", type=Path, required=True)
    parser.add_argument("--read2b-archive", type=Path, required=True)
    parser.add_argument("--checkpoint-checks", type=Path, required=True)
    parser.add_argument("--records-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    records = verify_prerequisites(args.checkpoint_checks, args.records_root, args.W)
    predictions, checks = load_archives(args.read2_archive, args.read2b_archive, args.W)
    # Non-finite or unnormalized archives already raise in load_archive; a decode mismatch is
    # recorded as in score_read2, since scores use the re-decoded predictions.
    failures = {key: [name for name, passed in value.items() if not passed]
                for key, value in checks.items() if not all(value.values())}
    result = score(predictions, args.W)
    result.update(archive_checks=checks, archive_check_failures=failures,
                  archive_checks_pass=not failures, training_records=records,
                  checkpoint_checks=json.loads(args.checkpoint_checks.read_text(encoding="utf-8")),
                  scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({key: result[key] for key in
                      ("per_year", "candidate_minus_B1", "report_only", "engineering_by_arm",
                       "winner", "stop", "archive_checks_pass")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
