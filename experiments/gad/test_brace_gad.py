"""Regression tests for BRACE graph anomaly detection."""
from __future__ import annotations

import contextlib
import io
import unittest

import numpy as np
from numpy.testing import assert_array_equal
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from . import brace_gad as runner
from .brace_core import _lr, bcts_exact


def fixture():
    rng = np.random.default_rng(120)
    x = rng.normal(size=(180, 25)).astype(np.float32)
    x[-1] = 70
    labels = np.zeros(180, dtype=np.int64)
    labels[np.arange(0, 180, 9)] = 1
    x[:, 0] += labels * 1.2
    return {"ego": x, "graph": np.hstack((x, x ** 2))}, {
        "train": np.arange(90), "val": np.arange(90, 130), "test": np.arange(130, 180), "label": labels}


def lr_factory(name, seed, checkpoint):
    return _lr("frozen", class_weight="balanced")


class ProtocolTests(unittest.TestCase):
    def test_row_weights(self):
        y = np.array([0] * 78 + [1] * 8)
        weights = runner.row_weights(y)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        for label in (0, 1):
            self.assertAlmostEqual(float(weights[y == label].sum()), 0.5, places=14)

    def test_no_query_label_leakage(self):
        views, split = fixture()
        altered = {**split, "label": split["label"].copy()}
        rng = np.random.default_rng(48)
        for name in ("val", "test"):
            altered["label"][split[name]] = rng.permutation(split["label"][split[name]])
        self.assertFalse(np.array_equal(split["label"], altered["label"]))
        with contextlib.redirect_stdout(io.StringIO()):
            before, _ = runner.predict(views, split, 0, None, 23, lr_factory)
            after, _ = runner.predict(views, altered, 0, None, 23, lr_factory)
        for key in ("val_p1", "test_p1", "oof", "val_components", "test_components", "ego_val_p1", "ego_test_p1"):
            assert_array_equal(before[key], after[key], err_msg=key)

    def test_oof_stratification_and_seed(self):
        labels = np.array([0] * 78 + [1] * 8)
        first, second = runner.folds(labels, 0), runner.folds(labels, 1)
        held_out = []
        for fit, hold in first:
            self.assertEqual(set(labels[fit]), {0, 1})
            self.assertEqual(set(labels[hold]), {0, 1})
            self.assertEqual(len(np.intersect1d(fit, hold)), 0)
            held_out.extend(hold)
        assert_array_equal(np.sort(held_out), np.arange(len(labels)))
        self.assertTrue(any(not np.array_equal(a[1], b[1]) for a, b in zip(first, second)))

    def test_bcts_monotonic_and_auroc(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0.02, 0.98, 240)
        labels = (rng.random(len(p)) < p ** 0.8).astype(np.int64)
        post = np.column_stack((1 - p, p))
        calibrated, parameters = bcts_exact(post, post, labels, k=2)
        applied = runner.apply_bcts(post, parameters)
        assert_array_equal(calibrated, applied)
        self.assertGreater(parameters["temperature"], 0)
        self.assertTrue(np.all(np.diff(applied[np.argsort(p), 1]) > 0))
        self.assertEqual(roc_auc_score(labels, p), roc_auc_score(labels, applied[:, 1]))

    def test_minmax_all_features_without_labels(self):
        views, split = fixture()
        before, records = runner.scale_views(views)
        split["label"] = split["label"][::-1]
        after, _ = runner.scale_views(views)
        for name in views:
            assert_array_equal(before[name], after[name])
            assert_array_equal(before[name], MinMaxScaler().fit_transform(views[name]))
            self.assertEqual(records[name]["n_samples_seen"], len(views[name]))
            assert_array_equal(before[name].min(0), np.zeros(views[name].shape[1]))
            np.testing.assert_allclose(before[name].max(0), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
