"""D11 regression tests; synthetic LR stand-ins make TabPFN sharing CPU-testable."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from . import brace_gad as runner
from .brace_core import _lr
from .test_brace_gad import fixture, lr_factory


class TrackingFactory:
    def __init__(self):
        self.calls = Counter()

    def __call__(self, name, seed, checkpoint, lr_class_weight="balanced"):
        self.calls[(name, lr_class_weight)] += 1
        return _lr("frozen", class_weight=lr_class_weight)


def run_both(split=None, factory=None):
    views, original = fixture()
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.predict(views, original if split is None else split, 0, None, 23,
                              TrackingFactory() if factory is None else factory, versions="both")


def reference_runner():
    repo = Path(__file__).resolve().parents[2]
    root = repo if (repo / "followup/gad_brace").is_dir() else repo.parent
    path = root / "followup/gad_brace/b2_evidence/b1_reference_brace_gad.py"
    if not path.is_file():
        raise FileNotFoundError(f"B1 source reference is required: {path}")
    spec = importlib.util.spec_from_file_location("experiments.gad.b1_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class B2Tests(unittest.TestCase):
    def test_v2_class_balanced_halves(self):
        y_train = np.array([0] * 78 + [1] * 8)
        y_val = np.array([1] * 19 + [0] * 103)
        oof = np.zeros((4, len(y_train), 2))
        val = np.ones((4, len(y_val), 2))
        posts, labels, weights = runner.mixture_rows(oof, val, y_train, y_val)
        assert_array_equal(posts, np.concatenate((oof, val), axis=1))
        assert_array_equal(labels, np.r_[y_train, y_val])
        self.assertAlmostEqual(weights.sum(), 1, places=14)
        for rows in (slice(None, len(y_train)), slice(len(y_train), None)):
            self.assertAlmostEqual(weights[rows].sum(), 0.5, places=14)
            for label in (0, 1):
                self.assertAlmostEqual(weights[rows][labels[rows] == label].sum(), 0.25, places=14)
        calls = []
        original = runner.certified_weights

        def checked(posts, labels, weights):
            calls.append((np.asarray(posts).copy(), labels.copy(), weights.copy()))
            return original(posts, labels, weights)

        with patch.object(runner, "certified_weights", checked):
            arrays, _ = run_both()
        _, split = fixture()
        expected_labels = split["label"][np.r_[split["train"], split["val"]]]
        expected_weights = np.r_[runner.row_weights(expected_labels[:90]) / 2,
                                 runner.row_weights(expected_labels[90:]) / 2]
        self.assertEqual(len(calls), 4)
        for position, indices in ((2, [0, 1, 2, 3]), (3, [0, 2])):
            assert_array_equal(calls[position][0], np.concatenate(
                (arrays["v2_oof"][indices], arrays["v2_val_posteriors"][indices]), axis=1))
            assert_array_equal(calls[position][1], expected_labels)
            assert_array_equal(calls[position][2], expected_weights)

    def test_v2_lr_no_class_weight(self):
        self.assertEqual(runner.component_factory("LR-ego", 0, None).class_weight, "balanced")
        self.assertIsNone(runner.component_factory("LR-ego", 0, None, lr_class_weight=None).class_weight)
        factory = TrackingFactory()
        run_both(factory=factory)
        for name in ("LR-ego", "LR-graph"):
            self.assertEqual(factory.calls[(name, None)], 6)
            self.assertEqual(factory.calls[(name, "balanced")], 6)

    def test_shared_tabpfn_fits_and_posteriors(self):
        factory = TrackingFactory()
        arrays, details = run_both(factory=factory)
        for name in ("TabPFN-ego", "TabPFN-graph"):
            self.assertEqual(sum(n for (component, _), n in factory.calls.items() if component == name), 6)
        self.assertEqual(sum(factory.calls.values()), 36)
        for key in ("oof", "val_posteriors", "test_posteriors"):
            assert_array_equal(arrays[f"v1_{key}"][:2], arrays[f"v2_{key}"][:2])
        self.assertEqual(set(details["chunk_checks"]), set(runner.COMPONENTS))

    def test_test_label_permutation_both_versions(self):
        _, split = fixture()
        altered = {**split, "label": split["label"].copy()}
        ids = split["test"]
        altered["label"][ids] = np.random.default_rng(48).permutation(split["label"][ids])
        self.assertFalse(np.array_equal(split["label"][ids], altered["label"][ids]))
        before, _ = run_both(split)
        after, _ = run_both(altered)
        for version in ("v1", "v2"):
            for name in ("val_p1", "test_p1", "ego_val_p1", "ego_test_p1", "oof",
                         "val_posteriors", "test_posteriors"):
                assert_array_equal(before[f"{version}_{name}"], after[f"{version}_{name}"],
                                   err_msg=f"{version}_{name}")

    def test_v1_b1_runner_bitwise(self):
        legacy = reference_runner()
        views, split = fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            expected, expected_details = legacy.predict(views, split, 0, None, 23, lr_factory)
            default, _ = runner.predict(views, split, 0, None, 23, lr_factory)
        both, details = run_both()
        for key in expected:
            assert_array_equal(default[key], expected[key], err_msg=f"default/{key}")
            assert_array_equal(both[key], expected[key], err_msg=f"both/{key}")
        for key in ("mixture", "ego_mixture"):
            assert_array_equal(details[key]["weights"], expected_details[key]["weights"])
            self.assertEqual(details[key]["bcts"], expected_details[key]["bcts"])

    def test_bcts_uses_training_oof_only(self):
        _, split = fixture()
        expected_labels = split["label"][split["train"]]
        original = runner.bcts_exact
        calls = []

        def checked(post_q, post_o, ys, k):
            assert_array_equal(ys, expected_labels)
            self.assertEqual(len(post_o), len(expected_labels))
            calls.append((post_q.copy(), post_o.copy()))
            return original(post_q, post_o, ys, k=k)

        with patch.object(runner, "bcts_exact", checked):
            arrays, details = run_both()
        self.assertEqual(len(calls), 4)
        for position, version in enumerate(("v1", "v2")):
            for offset, (key, indices) in enumerate((("mixture", [0, 1, 2, 3]), ("ego_mixture", [0, 2]))):
                weights = details["versions"][version][key]["weights"]
                expected = np.tensordot(weights, arrays[f"{version}_oof"][indices], axes=1)
                assert_array_equal(calls[2 * position + offset][1], expected)

    def test_saved_b1_input_recombination_bitwise(self):
        """Replay real saved component inputs through both implementations in one environment."""
        legacy = reference_runner()
        root = Path(__file__).resolve().parents[2]
        run_root = root / "results/raw/runs/brace_b1_20261029T161128Z"
        paths = sorted(run_root.glob("*/seed*/pred.npz"))
        self.assertEqual(len(paths), 10, "All ten B1 runs are required for this regression")
        for path in paths:
            with self.subTest(run=str(path.parent)), np.load(path) as saved:
                for selected in (None, [0, 2]):
                    inputs = (saved["oof"], saved["val_posteriors"], saved["test_posteriors"],
                              saved["train_label"], selected)
                    actual = runner.combine(*inputs)
                    expected = legacy.combine(*inputs)
                    assert_array_equal(actual[0], expected[0])
                    assert_array_equal(actual[1], expected[1])
                    assert_array_equal(actual[2]["weights"], expected[2]["weights"])
                    self.assertEqual(actual[2]["bcts"], expected[2]["bcts"])

    def test_chunk_evidence_matches_checks(self):
        arrays, details = run_both()
        for version in ("v1", "v2"):
            whole, chunked = arrays[f"{version}_chunk_whole"], arrays[f"{version}_chunk_split"]
            self.assertEqual(whole.shape, (4, len(arrays["chunk_check_node_id"]), 2))
            for i, name in enumerate(runner.COMPONENTS):
                measured = float(np.abs(whole[i] - chunked[i]).max())
                record = details["versions"][version]["chunk_checks"][name]
                self.assertEqual(measured, record["max_abs_difference"])
                self.assertLessEqual(measured, 1e-5)


if __name__ == "__main__":
    unittest.main()
