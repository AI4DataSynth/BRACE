"""Reading-2b scorer tests use only design-period targets and synthetic archives."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_read2b_records as records  # noqa: E402
import score_pilot as pilot  # noqa: E402
import score_read2b as read2b  # noqa: E402


TARGETS = ("2017Q1", "2018Q1")
SEEDS = (43, 44, 45)


def write_arm(directory: Path, arm: str, sharp: float) -> None:
    rng = np.random.default_rng(sum(map(ord, arm)))
    for target in TARGETS:
        y = pilot.labels(target)
        previous = pilot.labels(pilot.previous_quarter(target))
        for seed in SEEDS:
            support, query, _ = pilot.fewshot_indices(y, 100, seed)

            def probabilities(indices):
                p = np.full((len(indices), 4), (1 - sharp) / 3)
                p[np.arange(len(indices)), previous[indices]] = sharp
                p *= rng.uniform(0.8, 1.2, size=p.shape)
                return p / p.sum(1, keepdims=True)

            q, oof = probabilities(query), probabilities(support)
            calibrated, _ = pilot.brace_stack.bcts_exact(q, oof, y[support])
            prediction = np.asarray(pilot.brace_stack.wopt(calibrated)[0], dtype=np.int64)
            stem = directory / f"{arm}_train0_E1_{target}_model0_support{seed}"
            np.savez_compressed(stem.with_suffix(".npz"), query_probability=q,
                                oof_probability=oof, support=support, query=query,
                                support_labels=y[support], prediction=prediction)
            stem.with_suffix(".json").write_text(json.dumps({
                "candidate": arm, "training_seed": 0, "target": target,
                "estimators": 1, "model_seed": 0, "support_seed": seed,
            }), encoding="utf-8", newline="\n")


class ScoreRead2bTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.old = root / "read2"
        cls.new = root / "read2b"
        cls.old.mkdir()
        cls.new.mkdir()
        for arm, sharp in (("B", 0.65), ("B1", 0.6)):
            write_arm(cls.old, arm, sharp)
        for arm, sharp in (("B-R", 0.7), ("v2-R", 0.8), ("B-RO", 0.75)):
            write_arm(cls.new, arm, sharp)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_five_archives_and_annual_scoring(self):
        predictions, checks = read2b.load_archives(self.old, self.new, "B", targets=TARGETS)
        self.assertEqual(len(checks), 5 * 3 * 2)
        self.assertTrue(all(all(value.values()) for value in checks.values()))
        self.assertEqual(set(arm for arm, _, _ in predictions), set(read2b.arms("B")))
        result = read2b.score(predictions, "B", targets=TARGETS)
        self.assertEqual(len(result["per_episode"]), 5 * 3 * 2)
        for arm in read2b.arms("B"):
            for year in (2017, 2018):
                direct = [pilot.macro_f1(pilot.query_rows(target, seed)[1],
                                         predictions[(arm, seed, target)][0])
                          for seed in SEEDS for target in TARGETS if target.startswith(str(year))]
                self.assertAlmostEqual(result["per_year"][f"{arm}|{year}"], np.mean(direct))
        self.assertEqual(set(result["report_only"]), {"v2-R", "B-RO"})

    def test_corrupt_protocol_is_rejected(self):
        path = self.new / "B-R_train0_E1_2018Q1_model0_support44.npz"
        original = path.read_bytes()
        try:
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["query"] = arrays["query"][::-1].copy()
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "support or query differs"):
                read2b.load_archives(self.old, self.new, "B", targets=TARGETS)
        finally:
            path.write_bytes(original)

    def test_maximum_M_and_report_only_exclusion(self):
        annual = {f"{arm}|{year}": value for arm, pair in {
            "B": (0.52, 0.53), "B-R": (0.54, 0.55), "B1": (0.50, 0.50),
            "v2-R": (0.99, 0.99), "B-RO": (0.98, 0.98),
        }.items() for year, value in zip((2017, 2018), pair)}
        result = read2b.select(annual, (2017, 2018), "B")
        self.assertEqual(result["winner"], "B-R")
        self.assertAlmostEqual(result["candidate_minus_B1"]["B-R"]["M"], 0.04)
        self.assertNotIn("v2-R", result["candidate_minus_B1"])
        self.assertNotIn("B-RO", result["candidate_minus_B1"])

    def test_near_tie_favors_W(self):
        annual = {"B|2017": 0.52, "B|2018": 0.53,
                  "B-R|2017": 0.5205, "B-R|2018": 0.5305,
                  "B1|2017": 0.50, "B1|2018": 0.50}
        self.assertEqual(read2b.select(annual, (2017, 2018), "B")["winner"], "B")

    def test_nonpositive_mean_stops(self):
        annual = {"B|2017": 0.51, "B|2018": 0.49,
                  "B-R|2017": 0.50, "B-R|2018": 0.48,
                  "B1|2017": 0.50, "B1|2018": 0.50}
        result = read2b.select(annual, (2017, 2018), "B")
        self.assertEqual(result["winner"], "B")
        self.assertTrue(result["stop"])
        self.assertAlmostEqual(result["candidate_minus_B1"]["B"]["mean"], 0)

    @staticmethod
    def _log_rows(mode: str, steps=range(1, 5001), synthetic_family: str = "bank"):
        # Twenty-step pattern with the registered shares: 5/2/13 or, without synthetic tasks, 14/6.
        pattern = (["fdic"] * 5 + ["public"] * 2 + ["synthetic"] * 13 if mode != "W-RO"
                   else ["fdic"] * 14 + ["public"] * 6)
        rows = []
        for step in steps:
            source = pattern[step % 20]
            family = {"fdic": "panel", "public": "taiwan_bankruptcy"}.get(source, synthetic_family)
            rows.append({"step": step, "loss": 1.0, "source": source, "family": family,
                         **({"replay_ce": 1.2} if step == 200 else {})})
        return rows

    @staticmethod
    def _write(log: Path, rows) -> None:
        log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")

    def test_records_require_full_sequence_and_finite_loss(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "train.jsonl"
            rows = self._log_rows("W-R")
            self._write(log, rows)
            good = records.summarize(log, "W-R")
            self.assertTrue(good["pass"])
            self.assertEqual(good["source_counts"], {"fdic": 1250, "public": 500, "synthetic": 3250})
            self.assertEqual(good["replay"], [{"step": 200, "ce": 1.2}])
            broken = [dict(row) for row in rows]
            broken[2500]["loss"] = float("nan")
            self._write(log, broken)
            bad = records.summarize(log, "W-R")
            self.assertFalse(bad["pass"])
            self.assertEqual(bad["nonfinite_losses"], 1)
            self._write(log, rows[:2499] + rows[2500:])
            self.assertFalse(records.summarize(log, "W-R")["pass"])
            self._write(log, rows[:4000] + [{"event": "truncated", "step": 4000}])
            short = records.summarize(log, "W-R")
            self.assertFalse(short["pass"])
            self.assertEqual(short["truncation_events"], 1)

    def test_records_accept_exact_resume_after_crash_or_truncation(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "train.jsonl"
            rows = self._log_rows("W-R")
            # Crash at step 350 after the step-200 checkpoint; the resumed run repeats 201..350.
            self._write(log, rows[:350] + rows[200:])
            resumed = records.summarize(log, "W-R")
            self.assertTrue(resumed["pass"])
            self.assertEqual((resumed["records"], resumed["raw_records"], resumed["resumed_segments"]),
                             (5000, 5150, 1))
            self._write(log, rows[:3000] + [{"event": "truncated", "step": 3000}] + rows[3000:])
            truncated = records.summarize(log, "W-R")
            self.assertTrue(truncated["pass"])
            self.assertEqual(truncated["truncation_events"], 1)
            self._write(log, rows + rows[:10])
            self.assertFalse(records.summarize(log, "W-R")["pass"])

    def test_records_match_each_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "train.jsonl"
            self._write(log, self._log_rows("W-RO"))
            self.assertTrue(records.summarize(log, "W-RO")["pass"])
            self.assertFalse(records.summarize(log, "W-R")["pass"])
            self._write(log, self._log_rows("W-R"))
            self.assertFalse(records.summarize(log, "W-RO")["pass"])
            self.assertFalse(records.summarize(log, "v2-R")["pass"])
            self._write(log, self._log_rows("v2-R", synthetic_family="generic_static_replay"))
            self.assertTrue(records.summarize(log, "v2-R")["pass"])
            self.assertFalse(records.summarize(log, "W-R")["pass"])

    def test_checkpoint_guard_rejects_short_and_truncated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checks = {arm: {"ok": True, "step": 5000, "truncated": False}
                      for arm in read2b.arms("B")[1:4]}
            path = root / "checks.json"
            for changed in ({"step": 4999}, {"truncated": True}):
                checks["B-R"].update({"ok": True, "step": 5000, "truncated": False})
                checks["B-R"].update(changed)
                path.write_text(json.dumps(checks), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "checkpoint failed"):
                    read2b.verify_prerequisites(path, root, "B")


if __name__ == "__main__":
    unittest.main()
