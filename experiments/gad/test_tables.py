"""Regression tests for the four-dataset reporting tables."""

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from . import tables
from .published import METRICS, MODELS, PUBLISHED


BRACE_EXPECTED = {
    "BRACE-v2": "BRACE",
    "BRACE-v2-ego": "BRACE, ego view only",
    "TabPFN-ego": "TabPFN, ego view",
    "TabPFN-graph": "TabPFN, graph view",
    "BRACE-v1": "BRACE v1 (pre-registered)",
    "BRACE-v1-ego": "BRACE v1, ego view only",
}
DATASET_NAMES = {
    "amazon": "Amazon",
    "yelp": "YelpChi",
    "tfinance": "T-Finance",
    "tsocial": "T-Social",
}


def save_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")


def metric_values(value):
    return dict.fromkeys(METRICS, value)


class TablesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.g1, self.g2, self.brace = (
            self.root / name for name in ("g1", "g2", "brace")
        )
        for dataset in DATASET_NAMES:
            baseline = self.g1 if dataset in ("amazon", "yelp") else self.g2
            for model in (*MODELS, "ConsisGAD(GNN)"):
                for seed in range(5):
                    save_record(
                        baseline / dataset / model / f"seed{seed}" / "record.json",
                        {
                            "dataset": dataset,
                            "model": model,
                            "seed": seed,
                            "status": "completed",
                            "mode": "formal",
                            "epochs_target": 100,
                            "iterations_per_epoch": 128,
                            "test_metrics": metric_values(0.5 + seed * 0.01),
                        },
                    )
            for seed in range(5):
                evaluation = {
                    key: {
                        "threshold": 0.5,
                        "val": metric_values(0.99),
                        "test": metric_values(0.2 + index * 0.1 + seed * 0.01),
                    }
                    for index, key in enumerate(BRACE_EXPECTED)
                }
                # Legacy aliases have different values and must never become the main row.
                evaluation["BRACE"] = {"test": metric_values(0.01)}
                evaluation["BRACE-ego"] = {"test": metric_values(0.02)}
                save_record(
                    self.brace / dataset / f"seed{seed}" / "record.json",
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "status": "completed",
                        "mode": "formal",
                        "evaluation": evaluation,
                    },
                )

    def build(self, partial=False):
        return tables.build_summary(self.g1, self.g2, self.brace, partial=partial)

    @staticmethod
    def row(result, dataset="Amazon", model="BRACE"):
        return next(
            row
            for row in result["rows"]
            if row["dataset"] == dataset and row["model"] == model
        )

    def test_mean_and_population_std(self):
        result = self.build()
        for model, percentages in (
            ("MLP", [50, 51, 52, 53, 54]),
            ("BRACE", [20, 21, 22, 23, 24]),
        ):
            row = self.row(result, model=model)
            expected_mean = sum(percentages) / 5
            expected_std = math.sqrt(
                sum((value - expected_mean) ** 2 for value in percentages) / 5
            )
            for metric in METRICS:
                stat = row["metrics"][metric]
                self.assertAlmostEqual(stat["mean"], expected_mean)
                self.assertAlmostEqual(stat["std"], expected_std)
                for seed, value in enumerate(percentages):
                    self.assertAlmostEqual(stat["values"][str(seed)], value)
            self.assertEqual(row["seeds"], list(range(5)))
            self.assertTrue(
                all(Path(path).is_file() for path in row["records"].values())
            )

    def test_tolerance_flags(self):
        path = self.g1 / "amazon" / "MLP"
        # Exercise each term of max(2*ours_std, 2*published_std, 1), plus equality.
        scenarios = (
            ("auroc", [92.39] * 5, True),
            ("auroc", [92.39 + 1.45] * 5, False),
            ("auroc", [82.39, 87.39, 92.39, 97.39, 99.39], True),
            ("macro_f1", [87.53 + 3.22] * 5, True),
        )
        for metric, percentages, expected_within in scenarios:
            for seed, percentage in enumerate(percentages):
                record_path = path / f"seed{seed}" / "record.json"
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record["test_metrics"][metric] = percentage / 100
                save_record(record_path, record)
            stat = self.row(self.build(), model="MLP")["metrics"][metric]
            mean = sum(percentages) / 5
            std = math.sqrt(sum((value - mean) ** 2 for value in percentages) / 5)
            pub_mean, pub_std = PUBLISHED["Amazon"]["MLP"][metric]
            self.assertAlmostEqual(stat["delta"], mean - pub_mean)
            self.assertAlmostEqual(stat["tolerance"], max(2 * std, 2 * pub_std, 1))
            self.assertEqual(stat["within_tolerance"], expected_within)
        for seed in range(5):
            record_path = (
                self.g1 / "yelp" / "ConsisGAD(GNN)" / f"seed{seed}" / "record.json"
            )
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["test_metrics"]["auprc"] = 0.4425
            save_record(record_path, record)
        stat = self.row(self.build(), "YelpChi", "ConsisGAD(GNN)")["metrics"]["auprc"]
        self.assertEqual(stat["tolerance"], 1)
        self.assertTrue(stat["within_tolerance"])

    def test_formal_requires_every_seed(self):
        candidates = (
            self.g1 / "amazon" / "MLP" / "seed4" / "record.json",
            self.g2 / "tsocial" / "ConsisGAD(GNN)" / "seed4" / "record.json",
            self.brace / "tfinance" / "seed4" / "record.json",
        )
        for path in candidates:
            original = path.read_text(encoding="utf-8")
            path.unlink()
            with self.assertRaises(ValueError):
                self.build()
            partial = self.build(partial=True)
            self.assertEqual(partial["status"], "partial")
            self.assertTrue(
                any(4 in cell["missing_seeds"] for cell in partial["missing_formal"])
            )
            path.write_text(original, encoding="utf-8", newline="\n")
        path = self.brace / "amazon" / "seed4" / "record.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for key in BRACE_EXPECTED:
            record = copy.deepcopy(original)
            del record["evaluation"][key]
            save_record(path, record)
            with self.assertRaises(ValueError):
                self.build()
            partial = self.build(partial=True)
            missing = next(
                cell
                for cell in partial["missing_formal"]
                if cell["model"] == BRACE_EXPECTED[key]
            )
            self.assertEqual(missing["missing_seeds"], [4])
            save_record(path, original)

    def test_complete_input_requires_formal_mode(self):
        result = self.build()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["missing_formal"], [])
        self.assertEqual(len(result["rows"]), 52)
        with self.assertRaises(ValueError):
            self.build(partial=True)

    def test_invalid_metrics_and_duplicate_seed_are_rejected(self):
        paths = (
            (self.g1 / "amazon" / "MLP" / "seed0" / "record.json", "baseline"),
            (self.brace / "amazon" / "seed0" / "record.json", "brace"),
        )
        for path, kind in paths:
            original = json.loads(path.read_text(encoding="utf-8"))
            for value in (float("nan"), float("inf"), -0.1, 1.1, True):
                record = copy.deepcopy(original)
                metrics = (
                    record["test_metrics"]
                    if kind == "baseline"
                    else record["evaluation"]["BRACE-v2"]["test"]
                )
                metrics["auroc"] = value
                save_record(path, record)
                with self.assertRaises(ValueError):
                    self.build()
            save_record(path, original)
            duplicate = path.parent.parent / "duplicate" / "record.json"
            save_record(duplicate, original)
            with self.assertRaises(ValueError):
                self.build()
            duplicate.unlink()

    def test_key_name_mapping_preserves_versions(self):
        self.assertEqual(tables.BRACE_ROWS, BRACE_EXPECTED)
        result = self.build()
        self.assertEqual(len(result["rows"]), 4 * 13)
        for dataset in DATASET_NAMES.values():
            for index, (key, label) in enumerate(BRACE_EXPECTED.items()):
                row = self.row(result, dataset, label)
                self.assertEqual(row["key"], key)
                for metric in METRICS:
                    self.assertAlmostEqual(
                        row["metrics"][metric]["mean"], 22 + index * 10
                    )
        text = tables.render_markdown(result)
        for label in BRACE_EXPECTED.values():
            self.assertIn(label, text)

    def test_existing_output_directory_is_not_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_bytes(b"retained\n")
        with self.assertRaises(FileExistsError):
            tables.write_summary(self.build(), output)
        self.assertEqual(list(output.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"retained\n")
        output = self.root / "written"
        tables.write_summary(self.build(), output)
        original = {path.name: path.read_bytes() for path in output.iterdir()}
        changed = copy.deepcopy(self.build())
        changed["status"] = "different"
        with self.assertRaises(FileExistsError):
            tables.write_summary(changed, output)
        self.assertEqual(
            {path.name: path.read_bytes() for path in output.iterdir()}, original
        )

    def test_repeated_output_is_byte_identical(self):
        first, second = self.root / "first", self.root / "second"
        tables.write_summary(self.build(), first)
        tables.write_summary(self.build(), second)
        self.assertEqual(
            {p.name for p in first.iterdir()}, {"summary.json", "README.md"}
        )
        for name in ("summary.json", "README.md"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            self.assertNotIn(b"\r", (first / name).read_bytes())
        self.assertEqual(
            json.loads((first / "summary.json").read_text(encoding="utf-8"))["status"],
            "complete",
        )

    def test_nested_pilot_records_stay_out_of_formal_tables(self):
        save_record(
            self.brace / "pilot" / "run" / "tsocial" / "seed0" / "record.json",
            {
                "dataset": "tsocial",
                "seed": 0,
                "status": "completed",
                "mode": "pilot",
                "evaluation": {
                    key: {"test": metric_values(0.9)} for key in BRACE_EXPECTED
                },
            },
        )
        result = self.build()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["excluded_records"], [])
        self.assertEqual(self.row(result, "T-Social")["n"], 5)
        save_record(
            self.brace / "tsocial" / "seed5" / "record.json",
            {
                "dataset": "tsocial",
                "seed": 0,
                "status": "completed",
                "mode": "pilot",
                "evaluation": {},
            },
        )
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
