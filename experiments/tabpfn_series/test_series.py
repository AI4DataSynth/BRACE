"""Focused guards for archived posterior comparison and candidate identity."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import series


class SeriesGuards(unittest.TestCase):
    def test_reference_mutant_is_rejected(self):
        first = {}
        for structure in ("lag", "sl", "hs1"):
            for support_seed in (43, 44, 45):
                for model_seed in (0, 1, 2):
                    suffix = f"{structure}__2019Q1__{model_seed}__{support_seed}"
                    for prefix in ("q__", "o__"):
                        first[prefix + suffix] = np.full((2, 4), 0.25)
        second = {key: value.copy() for key, value in first.items()}
        reference = {key: value.copy() for key, value in first.items()}
        self.assertEqual(len(series.check_reference(first, second, reference)), 27)
        reference["q__lag__2019Q1__0__43"][0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "posterior difference"):
            series.check_reference(first, second, reference)

    def test_swapped_weight_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = root / "tabpfn-v2.6-classifier-v2.6_default.ckpt"
            weight.write_bytes(b"wrong weight")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"candidates": {"C3": {
                "sha256": hashlib.sha256(b"correct weight").hexdigest()}}}), encoding="utf-8")
            helper = argparse.Namespace(sha256=lambda path: hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "weight sha256 mismatch"):
                series.candidate_identity("C3", weight, manifest, helper)

    def test_real_swapped_weight_is_rejected(self):
        root = Path(__file__).resolve().parent
        weight = root / "weights/tabpfn_2_5/tabpfn-v2.5-classifier-v2.5_default-2.ckpt"
        if not weight.exists():
            self.skipTest("the downloaded weight is unavailable")

        def sha256(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        helper = argparse.Namespace(sha256=sha256)
        with self.assertRaisesRegex(ValueError, "C3: weight sha256 mismatch"):
            series.candidate_identity("C3", weight, root / "weights_manifest.json", helper)

    def test_future_year_rejected_before_source_access(self):
        args = argparse.Namespace(year=2023, command="run", candidate="C2")
        with self.assertRaisesRegex(SystemExit, "year must be"):
            series.run(args)


if __name__ == "__main__":
    unittest.main()
