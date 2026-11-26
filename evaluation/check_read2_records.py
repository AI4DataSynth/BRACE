"""Check the reading-2 training records before any validation posterior is scored."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED_STEPS = 44736
ARMS = ("A", "B", "C", "C-stat")


def summarize(log: Path) -> dict:
    records = 0
    final_step = None
    sequential = True
    nonfinite_losses = 0
    nan_logits = 0
    by_stage: dict[str, dict] = {}
    events: list[dict] = []
    replay: list[dict] = []
    final_backbone_lr = None
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "event" in row:
                events.append(row)
            if "ce" not in row or "step" not in row:
                continue
            records += 1
            final_step = row["step"]
            sequential &= final_step == records
            nonfinite_losses += not math.isfinite(row["loss"])
            nan_logits += row["nan_count"]
            final_backbone_lr = row["backbone_lr"]
            stage = by_stage.setdefault(row["stage"], {"steps": 0, "seconds": 0.0, "peak_gib": 0.0})
            stage["steps"] += 1
            stage["seconds"] += row["elapsed_seconds"]
            stage["peak_gib"] = max(stage["peak_gib"], row["peak_memory_gib"])
            if "replay_ce" in row:
                replay.append({"step": final_step, "ce": row["replay_ce"]})
    result = {
        "records": records,
        "final_step": final_step,
        "sequential_steps": sequential,
        "truncated": any(event["event"] == "truncated" for event in events),
        "nonfinite_losses": nonfinite_losses,
        "nan_logits": nan_logits,
        "events": events,
        "replay": replay,
        "by_stage": by_stage,
        "d_stage_peak_gib": by_stage.get("D", {}).get("peak_gib"),
        "final_backbone_lr": final_backbone_lr,
    }
    result["pass"] = (records == EXPECTED_STEPS and final_step == EXPECTED_STEPS
                      and sequential and not result["truncated"] and nonfinite_losses == 0)
    return result


def main(pulled: Path) -> int:
    report: dict[str, object] = {}
    for arm in ARMS:
        log = pulled / "reports" / "read2" / f"{arm}_seed0" / "train.jsonl"
        try:
            report[arm] = summarize(log)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report[arm] = {"pass": False, "error": str(exc)}
    report["records_pass"] = all(report[arm]["pass"] for arm in ARMS)
    print(json.dumps(report, indent=1, allow_nan=False))
    return 0 if report["records_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python check_read2_records.py PULLED_DIRECTORY")
    sys.exit(main(Path(sys.argv[1])))
