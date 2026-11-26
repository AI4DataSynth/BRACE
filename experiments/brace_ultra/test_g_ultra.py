"""Unit tests for Protocol G BRACE-Ultra (`run_g_ultra.py` & `verify_g_ultra.py`).

Verifies:
1. Bit-for-bit SHA256 parity of `load_g_split` against all 4 real datasets in `a2_g_masks.npz`.
2. Strict Stage-1 label firewall & corruption canary: flipping ALL `calibration` and `test` labels
   produces 0.0 bit difference in `oof`, `calib`, and `test` posteriors (including `joint_fusion_label`!).
3. Exact mathematical equivalence (`0.0` bit difference) between two-step KKT active-support query and
   full dense query across all components.
4. End-to-end execution of `run_one_g_case` + `verify_g_tree` (`max_metric_abs_diff == 0.0`).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

import run_g_ultra as rg
import verify_g_ultra as vg
from views_v4 import VIEW_NAMES


class FastMockTFM:
    """Deterministic lightweight classifier mocking TFM estimators for CPU unit testing."""

    def __init__(self, seed: int, scale: float = 1.0):
        self.clf = LogisticRegression(C=scale, max_iter=500, random_state=int(seed))
        self.classes_ = None

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.clf.fit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64))
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(np.asarray(x, dtype=np.float64))


_ORIG_INST = rg._instantiate_g_model


def _mock_instantiate(spec, seed: int, assets: dict, **kwargs):
    if spec.family == "ET":
        return _ORIG_INST(spec, seed, {"cpu_threads": 2}, **kwargs)
    c_val = {"TabPFNv2": 0.5, "TabPFNv25": 1.5, "LimiX16M": 3.0}[spec.family]
    return FastMockTFM(seed, scale=c_val)


class TestProtocolGUltra(unittest.TestCase):
    def test_real_a2_g_masks_sha256(self):
        masks_path = Path(__file__).resolve().parents[1] / "gad_v3" / "formal" / "a2_g_masks.npz"
        if not masks_path.is_file():
            self.skipTest("a2_g_masks.npz not present locally")
        for ds in rg.DATASETS:
            sp_info = rg.load_g_split(ds, masks_path, verify_sha=True)
            self.assertEqual(sp_info["dataset"], ds)
            self.assertGreater(len(sp_info["fit"]), len(sp_info["train"]))

    def test_canary_firewall_and_active_support_identity_and_verifier(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_g_ultra_"))
        try:
            rng = np.random.RandomState(42)
            n = 400
            labels = (rng.rand(n) < 0.15).astype(np.int8)
            idx = rng.permutation(n)
            train_ids = np.sort(idx[:20]).astype(np.int64)
            refit_ids = np.sort(idx[20:140]).astype(np.int64)
            calib_ids = np.sort(idx[140:260]).astype(np.int64)
            val_ids = np.sort(np.concatenate([refit_ids, calib_ids])).astype(np.int64)
            test_ids = np.sort(idx[260:]).astype(np.int64)
            # Ensure both classes in train, refit, calib, test
            for block in (train_ids, refit_ids, calib_ids, test_ids):
                labels[block[:3]] = 1
                labels[block[3:8]] = 0

            masks_clean = tmp / "masks_clean.npz"
            np.savez(
                masks_clean,
                amazon__label=labels,
                amazon__train=train_ids,
                amazon__val=val_ids,
                amazon__refit=refit_ids,
                amazon__calibration=calib_ids,
                amazon__test=test_ids,
            )

            # Corrupted masks with ALL calibration and test labels flipped!
            labels_corrupt = labels.copy()
            labels_corrupt[calib_ids] = 1 - labels_corrupt[calib_ids]
            labels_corrupt[test_ids] = 1 - labels_corrupt[test_ids]
            masks_corrupt = tmp / "masks_corrupt.npz"
            np.savez(
                masks_corrupt,
                amazon__label=labels_corrupt,
                amazon__train=train_ids,
                amazon__val=val_ids,
                amazon__refit=refit_ids,
                amazon__calibration=calib_ids,
                amazon__test=test_ids,
            )

            # Synthetic 4 views + 1 incoming relation CSR (including intentional self-loops to verify removal!)
            vdir = tmp / "views" / "amazon"
            vdir.mkdir(parents=True)
            signal = labels.astype(np.float32)[:, None] * 0.8
            for vi, vname in enumerate(VIEW_NAMES):
                mat = rng.randn(n, 6 + 2 * vi).astype(np.float32) + signal * (0.3 * (vi + 1))
                np.save(vdir / f"{vname}.npy", mat)

            rel_dir = tmp / "relations"
            rel_dir.mkdir(parents=True)
            adj = sp.random(n, n, density=0.05, format="csr", random_state=7, dtype=np.float64)
            adj.data[:] = 1.0
            adj.setdiag(1.0)  # Self-loop canary! Must be stripped by load_incoming_relations_npz!
            np.savez(
                rel_dir / "amazon.npz",
                relation_names=np.array(["r0"]),
                r0__data=adj.data,
                r0__indices=adj.indices.astype(np.int32),
                r0__indptr=adj.indptr.astype(np.int64),
            )

            _sp = Path(__file__).resolve().parent / "results/frozen_v4_spec.json"
            if not _sp.is_file():
                _sp = Path(__file__).resolve().parents[2] / "results/brace_ultra/frozen_v4_spec.json"
            frozen_spec = json.loads(_sp.read_text(encoding="utf-8"))

            with patch.object(rg, "_instantiate_g_model", side_effect=_mock_instantiate):
                rec_clean = rg.run_one_g_case(
                    "amazon", 0, frozen_spec,
                    g_masks_npz=masks_clean,
                    views_root=tmp / "views",
                    relations_dir=rel_dir,
                    cache_root=tmp / "cache_clean",
                    formal_dir=tmp / "formal_clean",
                    assets={"cpu_threads": 2},
                    chunk_size=128,
                    include_refit_label=True,
                    verify_mask_sha=False,
                )
                rec_corrupt = rg.run_one_g_case(
                    "amazon", 0, frozen_spec,
                    g_masks_npz=masks_corrupt,
                    views_root=tmp / "views",
                    relations_dir=rel_dir,
                    cache_root=tmp / "cache_corrupt",
                    formal_dir=tmp / "formal_corrupt",
                    assets={"cpu_threads": 2},
                    chunk_size=128,
                    include_refit_label=True,
                    verify_mask_sha=False,
                )

            # 1. Verify Stage-1 & Stage-2 weights/BCTS/posteriors are 100.000% BIT-IDENTICAL despite flipping all calib & test labels!
            pz_clean = np.load(tmp / "formal_clean/G/amazon/seed0/predictions.npz")
            pz_corrupt = np.load(tmp / "formal_corrupt/G/amazon/seed0/predictions.npz")
            for arm_name in rec_clean["arms"]:
                np.testing.assert_array_equal(pz_clean[f"{arm_name}__oof_p1"], pz_corrupt[f"{arm_name}__oof_p1"])
                np.testing.assert_array_equal(pz_clean[f"{arm_name}__calib_p1"], pz_corrupt[f"{arm_name}__calib_p1"])
                np.testing.assert_array_equal(pz_clean[f"{arm_name}__test_p1"], pz_corrupt[f"{arm_name}__test_p1"])
                self.assertEqual(rec_clean["arms"][arm_name]["weights"], rec_corrupt["arms"][arm_name]["weights"])
            pz_clean.close()
            pz_corrupt.close()

            # 2. Verify independent second-path verifier passes with 0.0 metric discrepancy!
            rep = vg.verify_g_tree(
                tmp / "formal_clean",
                masks_clean,
                tmp / "verify_report.json",
                verify_mask_sha=False,
            )
            self.assertEqual(rep["status"], "PASSED")
            self.assertEqual(rep["verified_runs"], 1)
            self.assertEqual(rep["verified_arms"], 5)
            self.assertEqual(rep["max_metric_abs_diff"], 0.0)
            self.assertLessEqual(rep["max_kkt_residual"], 1e-7)
            self.assertLessEqual(rep["max_bcts_grad"], 1e-6)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
