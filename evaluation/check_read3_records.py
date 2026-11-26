"""Verify the two new full-length training records before reading-3 scoring."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_read2_records import summarize
from check_read2b_records import summarize as summarize_stage2


def summarize_first_stage(log: Path) -> dict:
    """After a resume the later record of a step replaces the earlier one; then the reading-2 checks apply."""
    events, effective = [], {}
    raw_records = resumes = 0
    previous = None
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            line = line if line.endswith("\n") else line + "\n"
            row = json.loads(line)
            if "ce" not in row or "step" not in row:
                events.append(line)
                continue
            raw_records += 1
            resumes += previous is not None and row["step"] != previous + 1
            previous = row["step"]
            effective[row["step"]] = line
    if resumes == 0:
        return summarize(log)
    with tempfile.TemporaryDirectory() as folder:
        merged = Path(folder) / "train.jsonl"
        merged.write_text("".join(events + [effective[step] for step in sorted(effective)]),
                          encoding="utf-8", newline="\n")
        result = summarize(merged)
    result["raw_records"] = raw_records
    result["resumed_segments"] = resumes
    return result


def main(pulled: Path, winner: str, continuation: str | None = None) -> int:
    if winner not in {"A", "B", "C"}:
        raise ValueError("winner must be A, B, or C")
    if continuation not in {None, "R", "RO"}:
        raise ValueError("second argument must be R or RO")
    report: dict[str, object] = {"winner": winner}
    for seed in (1, 2):
        key = f"{winner}_seed{seed}"
        log = pulled / "reports" / "read3" / key / "train.jsonl"
        try:
            report[key] = summarize_first_stage(log)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report[key] = {"pass": False, "error": str(exc)}
    report["records_pass"] = all(report[f"{winner}_seed{seed}"]["pass"] for seed in (1, 2))
    if continuation is not None:
        for seed in (1, 2):
            key = f"{winner}-{continuation}_seed{seed}"
            log = pulled / "reports" / "read3" / key / "train.jsonl"
            try:
                report[key] = summarize_stage2(log, f"W-{continuation}")
                with log.open(encoding="utf-8") as stream:
                    peaks = [row["peak_memory_gib"] for line in stream if line.strip()
                             for row in [json.loads(line)] if row.get("peak_memory_gib") is not None]
                report[key]["peak_memory_gib"] = max(peaks, default=None)
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                report[key] = {"pass": False, "error": str(exc)}
        report["records_pass"] = report["records_pass"] and all(
            report[f"{winner}-{continuation}_seed{seed}"]["pass"] for seed in (1, 2))
    print(json.dumps(report, indent=1, allow_nan=False))
    return 0 if report["records_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: python check_read3_records.py PULLED_DIRECTORY W [R]")
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None))
