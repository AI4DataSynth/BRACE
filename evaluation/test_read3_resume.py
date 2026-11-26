"""First-stage record checks for runs resumed from a checkpoint."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_read2_records
import check_read3_records as records

STEPS = check_read2_records.EXPECTED_STEPS


def row(step, peak=2.):
    return {"step": step, "ce": 1., "loss": 1., "nan_count": 0, "stage": "D", "elapsed_seconds": .1,
            "peak_memory_gib": peak, "backbone_lr": .01}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8", newline="\n")


def resumed_rows(crash=41733, restart=41601):
    # The crashed segment shows a peak that the resumed segment does not reach.
    return ([row(step, 99. if step >= restart else 2.) for step in range(1, crash + 1)] +
            [row(step) for step in range(restart, STEPS + 1)])


class FirstStageResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = self.root / "train.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_resumed_log_passes_with_later_records(self):
        write(self.log, resumed_rows())
        result = records.summarize_first_stage(self.log)
        self.assertTrue(result["pass"])
        self.assertEqual((result["records"], result["final_step"]), (STEPS, STEPS))
        self.assertEqual((result["raw_records"], result["resumed_segments"]), (STEPS + 133, 1))
        self.assertEqual(result["d_stage_peak_gib"], 2.)

    def test_uninterrupted_log_matches_read2_check(self):
        write(self.log, [row(step) for step in range(1, STEPS + 1)])
        self.assertEqual(records.summarize_first_stage(self.log), check_read2_records.summarize(self.log))

    def test_resume_gap_incomplete_and_truncation_fail(self):
        cases = {
            "gap": [row(step) for step in range(1, 41734)] + [row(step) for step in range(41801, STEPS + 1)],
            "incomplete": resumed_rows()[:-1],
            "truncated": resumed_rows() + [{"event": "truncated", "step": STEPS, "elapsed_seconds": 1.}],
            "nonfinite": resumed_rows()[:-5] + [{**row(step), "loss": float("nan")} for step in range(STEPS - 4, STEPS + 1)],
        }
        for name, rows in cases.items():
            with self.subTest(case=name):
                write(self.log, rows)
                self.assertFalse(records.summarize_first_stage(self.log)["pass"])

    def test_cli_accepts_one_resumed_seed(self):
        write(self.root / "reports/read3/C_seed1/train.jsonl", resumed_rows())
        write(self.root / "reports/read3/C_seed2/train.jsonl", [row(step) for step in range(1, STEPS + 1)])
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            status = records.main(self.root, "C")
        report = json.loads(stream.getvalue())
        self.assertEqual(status, 0)
        self.assertTrue(report["records_pass"])
        self.assertEqual(report["C_seed1"]["resumed_segments"], 1)
        self.assertNotIn("resumed_segments", report["C_seed2"])


if __name__ == "__main__":
    unittest.main()
