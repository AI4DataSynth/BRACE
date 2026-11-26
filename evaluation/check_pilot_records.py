"""Checks on the pilot training records before any posterior is scored (registration_pilot.md, addendum 2, item 6)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED_STEPS = 7958
PEAK_LIMIT_GIB = 65.0


def summarize(log: Path) -> dict:
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [r for r in rows if "ce" in r and "step" in r]
    events = [r for r in rows if "event" in r]
    by_stage = {}
    for r in steps:
        stage = by_stage.setdefault(r["stage"], {"steps": 0, "seconds": 0.0, "peak_gib": 0.0})
        stage["steps"] += 1
        stage["seconds"] += r["elapsed_seconds"]
        stage["peak_gib"] = max(stage["peak_gib"], r["peak_memory_gib"])
    return {
        "records": len(steps),
        "final_step": steps[-1]["step"] if steps else None,
        "events": [e["event"] for e in events],
        "truncated": any(e["event"] == "truncated" for e in events),
        "replay": [(r["step"], r["replay_ce"]) for r in steps if "replay_ce" in r],
        "nonfinite_losses": sum(not math.isfinite(r["loss"]) for r in steps),
        "nan_logits": sum(r["nan_count"] for r in steps),
        "by_stage": by_stage,
        "final_backbone_lr": steps[-1]["backbone_lr"] if steps else None,
    }


def main(pulled: Path) -> int:
    report, ok = {}, True
    for arm in ("C", "C-stat"):
        summary = summarize(pulled / "reports" / "pilot" / f"{arm}_seed0" / "train.jsonl")
        summary["pass"] = (summary["final_step"] == EXPECTED_STEPS and summary["records"] == EXPECTED_STEPS
                           and not summary["truncated"] and summary["nonfinite_losses"] == 0)
        summary["d_stage_peak_below_limit"] = summary["by_stage"].get("D", {}).get("peak_gib", math.inf) < PEAK_LIMIT_GIB
        ok &= summary["pass"]
        report[arm] = summary
    report["records_pass"] = ok
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
