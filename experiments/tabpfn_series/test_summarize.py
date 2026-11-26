"""Focused checks for series identity, partial runs, and selection."""
from __future__ import annotations

import unittest

import summarize as series


class SummaryChecks(unittest.TestCase):
    @staticmethod
    def candidate(deltas: tuple[float, ...]) -> dict:
        return {str(year): {"hs1+BCTS+Wopt10": {"versus_C1": {"macro_f1": {"year": d}}}}
                for year, d in zip(series.YEARS, deltas)}

    def test_swapped_weight_is_rejected(self) -> None:
        manifest = {"C2": {"status": "verified", "model_version": "v2.5", "sha256": "correct"}}
        record = {"candidate": "C2", "year": 2019, "model_version": "v2.5",
                  "weight_sha256": "wrong", "episodes": 36}
        with self.assertRaisesRegex(ValueError, "weight_sha256 identity mismatch"):
            series.identity(record, "C2", 2019, manifest)

    def test_wrong_version_is_rejected(self) -> None:
        manifest = {"C2": {"status": "verified", "model_version": "v3", "sha256": "correct"}}
        record = {"candidate": "C2", "year": 2019, "model_version": "v3",
                  "weight_sha256": "correct", "episodes": 36}
        with self.assertRaisesRegex(ValueError, "manifest model version"):
            series.identity(record, "C2", 2019, manifest)

    def test_partial_run_keeps_decision_pending(self) -> None:
        result = series.choose({"C2": {"2019": {}}}, {})
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["candidates"]["C2"]["completed_years"], ["2019"])

    def test_tie_uses_worst_year(self) -> None:
        results = {"C2": self.candidate((0.001, 0.004333, 0.004333, 0.004333)),
                   "C3": self.candidate((0.003, 0.003, 0.003, 0.003))}
        manifest = {"C4": {"status": "skipped"}, "C5": {"status": "skipped"}}
        decision = series.choose(results, manifest)
        self.assertEqual(decision["status"], "stage_B")
        self.assertEqual(decision["stage_B_candidate"], "C3")

    def test_thresholds_are_applied_before_ranking(self) -> None:
        results = {"C2": self.candidate((0.002, 0.002, 0.002, 0.002)),
                   "C3": self.candidate((-0.006, 0.006, 0.006, 0.006))}
        manifest = {"C4": {"status": "skipped"}, "C5": {"status": "skipped"}}
        decision = series.choose(results, manifest)
        self.assertTrue(decision["candidates"]["C2"]["eligible"])
        self.assertFalse(decision["candidates"]["C3"]["eligible"])
        self.assertEqual(decision["stage_B_candidate"], "C2")


if __name__ == "__main__":
    unittest.main()
