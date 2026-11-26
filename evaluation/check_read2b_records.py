"""Verify complete stage-2 training logs before reading-2b scoring."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path


EXPECTED_STEPS = 5000
SOURCES = ("fdic", "public", "synthetic")
RATIOS = {"W-R": (.25, .10, .65), "v2-R": (.25, .10, .65), "W-RO": (.71, .29, 0.)}
RATIO_TOLERANCE = .03
GENERIC = "generic_static_replay"


def summarize(log: Path, mode: str) -> dict:
    """Check the records of one run; after a resume the later record of a step replaces the earlier one."""
    if mode not in RATIOS:
        raise ValueError(f"unknown mode: {mode}")
    effective: dict[int, dict] = {}
    raw_records = 0
    resumes = 0
    previous_step = 0
    last_step = None
    events: list[dict] = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "event" in row:
                events.append(row)
            if "step" not in row or "loss" not in row:
                continue
            if type(row["step"]) is not int or row["step"] < 1:
                raise ValueError(f"invalid step: {row['step']!r}")
            raw_records += 1
            resumes += row["step"] != previous_step + 1 and raw_records > 1
            previous_step = last_step = row["step"]
            effective[row["step"]] = row
    rows = [effective[step] for step in sorted(effective)]
    complete = sorted(effective) == list(range(1, EXPECTED_STEPS + 1)) and last_step == EXPECTED_STEPS
    nonfinite_losses = sum(not math.isfinite(row["loss"]) for row in rows)
    sources = Counter(row["source"] for row in rows)
    synthetic_families = Counter(row.get("family") for row in rows if row["source"] == "synthetic")
    replay = [{"step": row["step"], "ce": row["replay_ce"]} for row in rows if "replay_ce" in row]
    shares = {source: sources[source] / max(1, len(rows)) for source in SOURCES}
    composition = {"shares_within_tolerance": all(
        abs(shares[source] - ratio) <= RATIO_TOLERANCE for source, ratio in zip(SOURCES, RATIOS[mode]))}
    if mode == "W-RO":
        composition["no_synthetic_steps"] = sources["synthetic"] == 0
    elif mode == "v2-R":
        composition["synthetic_only_generic"] = set(synthetic_families) <= {GENERIC}
    else:
        composition["synthetic_uses_training_prior"] = any(family != GENERIC for family in synthetic_families)
    result = {
        "mode": mode,
        "records": len(rows),
        "raw_records": raw_records,
        "resumed_segments": resumes,
        "final_step": last_step,
        "complete_steps": complete,
        "truncation_events": sum(event["event"] == "truncated" for event in events),
        "nonfinite_losses": nonfinite_losses,
        "source_counts": {source: sources[source] for source in SOURCES},
        "unknown_sources": sorted(set(sources) - set(SOURCES)),
        "synthetic_families": dict(synthetic_families),
        "composition": composition,
        "events": events,
        "replay": replay,
        "replay_finite": all(math.isfinite(item["ce"]) for item in replay),
    }
    result["pass"] = (complete and nonfinite_losses == 0 and not result["unknown_sources"]
                      and result["replay_finite"] and all(composition.values()))
    return result


def arm_modes(winner: str) -> dict[str, str]:
    if winner not in {"A", "B", "C"}:
        raise ValueError("W must be A, B, or C")
    return {f"{winner}-R": "W-R", "v2-R": "v2-R", f"{winner}-RO": "W-RO"}


def check(pulled: Path, winner: str) -> dict:
    report: dict[str, object] = {"winner": winner}
    modes = arm_modes(winner)
    for arm, mode in modes.items():
        log = pulled / "reports" / "read2b" / f"{arm}_seed0" / "train.jsonl"
        try:
            report[arm] = summarize(log, mode)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            report[arm] = {"pass": False, "error": str(exc)}
    report["records_pass"] = all(report[arm]["pass"] for arm in modes)
    return report


def main(pulled: Path, winner: str) -> int:
    report = check(pulled, winner)
    print(json.dumps(report, indent=1, allow_nan=False))
    return 0 if report["records_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python check_read2b_records.py PULLED_DIRECTORY W")
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
