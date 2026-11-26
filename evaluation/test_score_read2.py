"""Reading-2 scorer tests using design-period targets only (2017-2018)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_pilot as pilot  # noqa: E402
import score_read2 as read2  # noqa: E402


TARGETS = tuple(f"{year}Q{quarter}" for year in (2017, 2018) for quarter in range(1, 5))
SEEDS = (43, 44, 45)


def _posterior(previous: np.ndarray, rng: np.random.Generator, sharp: float) -> np.ndarray:
    p = np.full((len(previous), 4), (1 - sharp) / 3)
    p[np.arange(len(previous)), previous] = sharp
    p *= rng.uniform(0.8, 1.2, size=p.shape)
    return p / p.sum(1, keepdims=True)


def write_archive(directory: Path) -> None:
    rng = np.random.default_rng(0)
    for target in TARGETS:
        y = pilot.labels(target)
        previous = pilot.labels(pilot.previous_quarter(target))
        for seed in SEEDS:
            support, query, _ = pilot.fewshot_indices(y, 100, seed)
            for arm, sharp in (("A", 0.6), ("B", 0.68), ("C", 0.75),
                               ("C-stat", 0.5), ("B1", 0.7)):
                q = _posterior(previous[query], rng, sharp)
                oof = _posterior(previous[support], rng, sharp)
                calibrated, _ = pilot.brace_stack.bcts_exact(q, oof, y[support])
                prediction = np.asarray(pilot.brace_stack.wopt(calibrated)[0], dtype=np.int64)
                stem = directory / f"{arm}_train0_E1_{target}_model0_support{seed}"
                np.savez_compressed(stem.with_suffix(".npz"), query_probability=q, oof_probability=oof,
                                    support=support, query=query, support_labels=y[support], prediction=prediction)
                stem.with_suffix(".json").write_text(json.dumps({
                    "candidate": arm, "training_seed": 0, "estimators": 1, "target": target,
                    "model_seed": 0, "support_seed": seed,
                }), encoding="utf-8", newline="\n")


def _replace_array(path: Path, name: str, value: np.ndarray) -> bytes:
    original = path.read_bytes()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays[name] = value
    np.savez_compressed(path, **arrays)
    return original


class ScoreRead2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        write_archive(cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_clean_archive_and_annual_values(self):
        predictions, checks = read2.load_archive(self.directory, targets=TARGETS)
        self.assertEqual(len(checks), 5 * 3 * 8)
        self.assertTrue(all(all(check.values()) for check in checks.values()))
        result = read2.score(predictions, targets=TARGETS)
        self.assertEqual(len(result["per_episode"]), 5 * 3 * 8)
        for arm in read2.ARMS:
            for year in (2017, 2018):
                values = [pilot.macro_f1(pilot.query_rows(target, seed)[1],
                                         predictions[(arm, seed, target)][0])
                          for seed in SEEDS for target in TARGETS if target.startswith(str(year))]
                self.assertEqual(len(values), 12)
                self.assertAlmostEqual(result["per_year"][f"{arm}|{year}"], np.mean(values), places=12)
                for seed in SEEDS:
                    seed_values = [pilot.macro_f1(pilot.query_rows(target, seed)[1],
                                                  predictions[(arm, seed, target)][0])
                                   for target in TARGETS if target.startswith(str(year))]
                    self.assertAlmostEqual(result["per_seed_year"][f"{arm}|{seed}|{year}"]["macro_f1"],
                                           np.mean(seed_values), places=12)
            pooled = np.concatenate([predictions[(arm, seed, target)][0]
                                     for seed in SEEDS for target in TARGETS])
            direct_shares = np.bincount(pooled, minlength=4) / len(pooled)
            self.assertTrue(np.allclose(result["engineering_by_arm"][arm]["pooled_predicted_share"],
                                        direct_shares))
            self.assertTrue(result["engineering_by_arm"][arm]["finite"])
        episode = result["per_episode"]["C|43|2017Q1"]
        self.assertAlmostEqual(np.mean(episode["class_f1"]), episode["macro_f1"], places=12)
        self.assertTrue(np.allclose(episode["predicted_share"],
                                    np.bincount(predictions[("C", 43, "2017Q1")][0], minlength=4)
                                    / len(predictions[("C", 43, "2017Q1")][0])))
        self.assertAlmostEqual(result["C_minus_Cstat"][2017],
                               result["per_year"]["C|2017"] - result["per_year"]["C-stat|2017"])

    def test_altered_prediction_is_reported(self):
        path = self.directory / "C_train0_E1_2018Q2_model0_support44.npz"
        with np.load(path, allow_pickle=False) as archive:
            changed = archive["prediction"].copy()
        changed[0] = (changed[0] + 1) % 4
        original = _replace_array(path, "prediction", changed)
        try:
            _, checks = read2.load_archive(self.directory, targets=("2018Q2",))
            self.assertFalse(checks["C|44|2018Q2"]["archived_prediction_equal"])
            self.assertEqual(sum(not all(check.values()) for check in checks.values()), 1)
        finally:
            path.write_bytes(original)

    def test_wrong_query_order_is_rejected(self):
        path = self.directory / "B1_train0_E1_2017Q3_model0_support45.npz"
        with np.load(path, allow_pickle=False) as archive:
            changed = archive["query"][::-1].copy()
        original = _replace_array(path, "query", changed)
        try:
            with self.assertRaisesRegex(ValueError, "support or query differs from the protocol"):
                read2.load_archive(self.directory, targets=("2017Q3",))
        finally:
            path.write_bytes(original)

    def test_selection_maximum_M_and_Cstat_exclusion(self):
        scores = {f"{arm}|{year}": score for arm, pair in {
            "A": (0.51, 0.52), "B": (0.54, 0.55), "C": (0.52, 0.53),
            "C-stat": (0.95, 0.95), "B1": (0.50, 0.50),
        }.items() for year, score in zip((2017, 2018), pair)}
        chosen = read2.select(scores, (2017, 2018))
        self.assertEqual(chosen["winner"], "B")
        self.assertFalse(chosen["stop"])
        self.assertAlmostEqual(chosen["candidate_minus_B1"]["B"]["M"], 0.04)
        self.assertNotIn("C-stat", chosen["candidate_minus_B1"])

    def test_near_tie_prefers_simpler_A_over_C(self):
        scores = {f"{arm}|{year}": score for arm, pair in {
            "A": (0.5200, 0.5300), "B": (0.5100, 0.5100), "C": (0.5205, 0.5305),
            "C-stat": (0.99, 0.99), "B1": (0.50, 0.50),
        }.items() for year, score in zip((2017, 2018), pair)}
        chosen = read2.select(scores, (2017, 2018))
        self.assertAlmostEqual(chosen["candidate_minus_B1"]["C"]["M"]
                               - chosen["candidate_minus_B1"]["A"]["M"], 0.0005)
        self.assertEqual(chosen["winner"], "A")

    def test_nonpositive_winner_mean_stops(self):
        scores = {f"{arm}|{year}": score for arm, pair in {
            "A": (0.51, 0.49), "B": (0.49, 0.47), "C": (0.48, 0.46),
            "C-stat": (0.99, 0.99), "B1": (0.50, 0.50),
        }.items() for year, score in zip((2017, 2018), pair)}
        chosen = read2.select(scores, (2017, 2018))
        self.assertEqual(chosen["winner"], "A")
        self.assertAlmostEqual(chosen["candidate_minus_B1"]["A"]["mean"], 0)
        self.assertTrue(chosen["stop"])


if __name__ == "__main__":
    unittest.main()
