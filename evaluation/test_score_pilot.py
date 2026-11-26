"""Tests for the pilot scorer on design-period targets only (2017-2018)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_pilot as sp  # noqa: E402

TARGETS = [f"{y}Q{q}" for y in (2017, 2018) for q in (1, 2, 3, 4)]


def _posterior(previous: np.ndarray, rng: np.random.Generator, sharp: float) -> np.ndarray:
    p = np.full((len(previous), 4), (1 - sharp) / 3)
    p[np.arange(len(previous)), previous] = sharp
    p = p * rng.uniform(0.8, 1.2, size=p.shape)
    return p / p.sum(1, keepdims=True)


def write_archive(directory: Path, corrupt: str | None = None) -> None:
    rng = np.random.default_rng(0)
    for arm, sharp in (("C", 0.75), ("C-stat", 0.5), ("B1", 0.7)):
        for target in TARGETS:
            y = sp.labels(target)
            previous = sp.labels(sp.previous_quarter(target))
            support, query, _ = sp.fewshot_indices(y, 100, 43)
            q = _posterior(previous[query], rng, sharp)
            oof = _posterior(previous[support], rng, sharp)
            calibrated, bcts = sp.brace_stack.bcts_exact(q, oof, y[support])
            prediction = np.asarray(sp.brace_stack.wopt(calibrated)[0], dtype=np.int64)
            if corrupt == "prediction" and (arm, target) == ("C", "2018Q2"):
                prediction = prediction.copy()
                prediction[0] = (prediction[0] + 1) % 4
            if corrupt == "query" and (arm, target) == ("B1", "2017Q3"):
                query = query[::-1].copy()
            stem = directory / f"{arm}_train0_E1_{target}_model0_support43"
            np.savez_compressed(stem.with_suffix(".npz"), query_probability=q, oof_probability=oof,
                                support=support, query=query, support_labels=y[support], prediction=prediction)
            stem.with_suffix(".json").write_text(json.dumps({"candidate": arm, "training_seed": 0, "estimators": 1,
                                                             "target": target, "model_seed": 0, "support_seed": 43}),
                                                 encoding="utf-8")


class ScorePilotTest(unittest.TestCase):
    def test_clean_archive_passes_and_matches_direct_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_archive(Path(tmp))
            predictions, checks = sp.load_archive(Path(tmp), targets=TARGETS)
        self.assertEqual(len(checks), 24)
        self.assertTrue(all(all(v.values()) for v in checks.values()))
        result = sp.score(predictions, targets=TARGETS)
        for year in (2017, 2018):
            direct = np.mean([sp.macro_f1(sp.query_rows(t, 43)[1], predictions[("C", t)][0])
                              for t in TARGETS if t.startswith(str(year))])
            self.assertAlmostEqual(result["per_year"][f"C|{year}"], direct, places=12)
        diff = result["C_minus_B1"]
        self.assertAlmostEqual(diff["mean"], np.mean(list(diff["by_year"].values())), places=12)
        self.assertEqual(diff["worst_year"], min(diff["by_year"].values()))
        self.assertEqual(diff["effect_go"], diff["mean"] >= 0.003 and diff["worst_year"] >= -0.003)

    def test_altered_prediction_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_archive(Path(tmp), corrupt="prediction")
            _, checks = sp.load_archive(Path(tmp), targets=TARGETS)
        self.assertFalse(checks["C|2018Q2"]["archived_prediction_equal"])
        self.assertEqual(sum(not all(v.values()) for v in checks.values()), 1)

    def test_query_order_differing_from_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_archive(Path(tmp), corrupt="query")
            with self.assertRaises(ValueError):
                sp.load_archive(Path(tmp), targets=TARGETS)

    def test_macro_f1_counts_absent_classes_as_zero(self):
        self.assertAlmostEqual(sp.macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])), 0.5)
        self.assertAlmostEqual(sp.macro_f1(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])), 1.0)

    def test_share_flag(self):
        self.assertTrue(sp.engineering(np.zeros(200, dtype=np.int64), None)["below_1pct"])
        self.assertFalse(sp.engineering(np.arange(200) % 4, None)["below_1pct"])

    def test_accuracy_matches_direct_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_archive(Path(tmp))
            predictions, _ = sp.load_archive(Path(tmp), targets=TARGETS)
        result = sp.score(predictions, targets=TARGETS)
        for year in (2017, 2018):
            direct = {arm: np.mean([np.mean(sp.query_rows(t, 43)[1] == predictions[(arm, t)][0])
                                    for t in TARGETS if t.startswith(str(year))]) for arm in ("C", "B1")}
            self.assertAlmostEqual(result["per_year_accuracy"][f"C|{year}"], direct["C"], places=12)
            self.assertAlmostEqual(result["C_minus_B1"]["accuracy_by_year"][year], direct["C"] - direct["B1"],
                                   places=12)
        episode = result["per_episode"]["C|2017Q1"]
        self.assertAlmostEqual(np.mean(episode["class_f1"]), episode["macro_f1"], places=12)

    def test_engineering_gate_reads_candidate_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_archive(Path(tmp))
            predictions, _ = sp.load_archive(Path(tmp), targets=TARGETS)
        collapsed = dict(predictions)
        for target in TARGETS:
            pred, proba = collapsed[("B1", target)]
            collapsed[("B1", target)] = (np.zeros_like(pred), proba)
        result = sp.score(collapsed, targets=TARGETS)
        self.assertFalse(result["engineering_by_arm"]["B1"]["no_collapse"])
        self.assertEqual(result["engineering_by_arm"]["B1"]["episodes_below_1pct"], TARGETS)
        self.assertTrue(result["engineering_go_C"])
        rare = dict(predictions)
        pred, proba = rare[("C", "2018Q1")]
        rare[("C", "2018Q1")] = (np.where(pred == 3, 2, pred), proba)
        result = sp.score(rare, targets=TARGETS)
        self.assertIn("2018Q1", result["engineering_by_arm"]["C"]["episodes_below_1pct"])
        self.assertTrue(result["engineering_go_C"])
        pred, proba = collapsed[("C", "2017Q4")]
        proba = proba.copy()
        proba[0, 0] = np.nan
        collapsed[("C", "2017Q4")] = (pred, proba)
        self.assertFalse(sp.score(collapsed, targets=TARGETS)["engineering_go_C"])


if __name__ == "__main__":
    unittest.main()
