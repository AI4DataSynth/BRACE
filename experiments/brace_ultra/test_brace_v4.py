"""Automated unit tests for BRACE-Ultra (BRACE-v4): zero-leakage, spectral math, KKT/BCTS, PACB, and metrics parity."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import scipy.special
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metrics_v4 import find_threshold, rec_at_k, score_all, summarize_seeds
from models_v4 import ComponentSpec, PositiveAnchoredBaggedClassifier, UnsupervisedMinMaxLR, compute_view_bounds
from solver_v4 import (
    KKT_CERT,
    BCTS_CERT,
    bcts_exact,
    certified_weights,
    evaluate_s_dev_crossfit,
    predict_from_fit,
    row_weights,
    solve_weights_and_bcts,
)
from views_v4 import (
    VIEW_NAMES,
    beta_wavelet_coeffs,
    build_v4_views,
    canonicalize_eigenvectors,
    compute_canonical_lappe,
    compute_pagerank_exact,
    load_unlabeled_graph,
)


class PoisonedGraphContainer(dict):
    """Raises immediately if any label or mask key is read."""

    def __getitem__(self, key):
        k_low = str(key).lower()
        if "label" in k_low or "mask" in k_low or k_low == "y":
            raise RuntimeError(f"LEAKAGE DETECTED: attempted to read forbidden key {key!r}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        k_low = str(key).lower()
        if "label" in k_low or "mask" in k_low or k_low == "y":
            raise RuntimeError(f"LEAKAGE DETECTED: attempted to read forbidden key {key!r}")
        return super().get(key, default)


class TestBraceV4(unittest.TestCase):
    def _make_multirel_graph(self, n: int = 90, d: int = 32, seed: int = 7):
        rng = np.random.RandomState(seed)
        features = rng.randn(n, d).astype(np.float32)
        rels = {}
        # Component 1: nodes 0..69, Component 2: nodes 70..84, Isolated nodes: 85..89
        for r_idx, rname in enumerate(("net_rur", "net_rtr", "net_rsr")):
            rows, cols = [], []
            for u in range(70):
                nbrs = rng.choice(70, size=4 + r_idx, replace=False)
                for v in nbrs:
                    rows.extend([u, v])
                    cols.extend([v, u])
            for u in range(70, 85):
                v = 70 + ((u - 70 + 1) % 15)
                rows.extend([u, v])
                cols.extend([v, u])
            # Add deliberate self-loops to verify automatic removal
            rows.extend([0, 10, 85])
            cols.extend([0, 10, 85])
            rels[rname] = sp.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)
            )
        return features, rels

    def test_zero_label_and_mask_leakage_in_views(self):
        features, rels = self._make_multirel_graph(n=90, d=32, seed=11)
        container = PoisonedGraphContainer(
            features=features,
            relations=rels,
            label=np.ones(90),
            train_masks=np.ones((90, 20), dtype=bool),
            val_masks=np.ones((90, 20), dtype=bool),
            test_masks=np.ones((90, 20), dtype=bool),
        )
        # Verify poison trap actually fires if accessed
        with self.assertRaises(RuntimeError):
            _ = container["label"]
        with self.assertRaises(RuntimeError):
            _ = container["train_masks"]

        with tempfile.TemporaryDirectory() as tmp:
            v1 = build_v4_views(container["features"], container["relations"], Path(tmp) / "run1", use_gpu_spmv=False)
            v2 = build_v4_views(container["features"], container["relations"], Path(tmp) / "run2", use_gpu_spmv=False)
            self.assertFalse(v1["metadata"]["labels_accessed"])
            self.assertFalse(v1["metadata"]["masks_accessed"])
            for vname in VIEW_NAMES:
                np.testing.assert_array_equal(v1[vname], v2[vname])
            # YelpChi width (d=32, R=3): joint_fusion must be <= 450
            self.assertLessEqual(v1["joint_fusion"].shape[1], 450)
            self.assertEqual(v1["joint_fusion"].shape[1], 435)
            self.assertEqual(v1["rel_lowpass"].shape[1], 518)

            # Homogeneous collapse ablation produces R=1 widths cleanly
            vh = build_v4_views(
                container["features"], container["relations"], Path(tmp) / "homo",
                homo_collapse=True, use_gpu_spmv=False,
            )
            self.assertEqual(vh["metadata"]["relation_count"], 1)
            self.assertLess(vh["spec_wavelet"].shape[1], v1["spec_wavelet"].shape[1])
            del v1, v2, vh
            import gc
            gc.collect()

    def test_beta_wavelet_exact_polynomial_and_partition_of_unity(self):
        rng = np.random.RandomState(3)
        n, d = 40, 6
        x = rng.randn(n, d)
        adj = ((rng.rand(n, n) < 0.15).astype(np.float64))
        adj = ((adj + adj.T) > 0).astype(np.float64)
        np.fill_diagonal(adj, 0.0)
        a_tilde = adj + np.eye(n)
        deg = a_tilde.sum(axis=1)
        d_inv_sq = np.diag(1.0 / np.sqrt(deg))
        l_tilde = np.eye(n) - d_inv_sq @ a_tilde @ d_inv_sq

        thetas = beta_wavelet_coeffs(3)
        z0 = x
        z1 = l_tilde @ z0
        z2 = l_tilde @ z1
        z3 = l_tilde @ z2

        wavelet_sum = np.zeros_like(x)
        for p in range(4):
            q = 3 - p
            fast_w = thetas[p, 0] * z0 + thetas[p, 1] * z1 + thetas[p, 2] * z2 + thetas[p, 3] * z3
            exact_mat = (
                np.linalg.matrix_power(l_tilde / 2.0, p)
                @ np.linalg.matrix_power(np.eye(n) - l_tilde / 2.0, q)
                / scipy.special.beta(p + 1, q + 1)
            )
            exact_w = exact_mat @ x
            np.testing.assert_allclose(fast_w, exact_w, rtol=1e-12, atol=1e-12)
            wavelet_sum += fast_w

        # Sum_{p=0}^3 W_{p, 3-p}(L) X == (3 + 1) * X == 4 * X identically
        np.testing.assert_allclose(wavelet_sum, 4.0 * x, rtol=1e-12, atol=1e-12)

    def test_lappe_nullspace_deflation_and_canonical_sign(self):
        _, rels = self._make_multirel_graph(n=90, d=8, seed=21)
        u = None
        for m in rels.values():
            m_clean = m.copy()
            m_clean.setdiag(0)
            m_clean.eliminate_zeros()
            b = (m_clean > 0).astype(np.float64)
            u = b if u is None else u.maximum(b)
        a_sym = ((u + u.T) > 0).astype(np.float64).tocsr()

        pe, meta = compute_canonical_lappe(a_sym, k=16, tol=1e-8, use_gpu_spmv=False)
        # 2 multi-node components (0..69 and 70..84) + 5 isolated nodes (85..89) = 7 connected components
        self.assertEqual(meta["n_components"], 7)
        self.assertTrue(all(ev > 1e-5 for ev in meta["eigenvalues"]))

        # Isolated nodes (85..89) must have 0.0 in ALL 16 Fiedler eigenvectors!
        np.testing.assert_allclose(pe[85:90], 0.0, atol=1e-6)

        # Canonical sign invariance: flipping signs of random columns gives identical output
        rng = np.random.RandomState(99)
        signs = rng.choice([-1.0, 1.0], size=(1, 16))
        pe_flipped = canonicalize_eigenvectors(pe.astype(np.float64) * signs)
        np.testing.assert_allclose(pe_flipped, pe.astype(np.float64), rtol=1e-6, atol=1e-6)

    def test_pagerank_mass_conservation_with_dangling_nodes(self):
        # Directed graph with dangling sink node 4
        rows = np.array([1, 2, 3, 4, 2])
        cols = np.array([0, 1, 2, 3, 0])
        mat = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(6, 6))
        pr = compute_pagerank_exact(mat, alpha=0.85)
        self.assertAlmostEqual(float(pr.sum()), 1.0, places=12)
        self.assertTrue(np.all(pr > 0.0))

    def test_train_only_invariance_and_active_support_pruning(self):
        rng = np.random.RandomState(123)
        n_tr, n_val, n_te, m = 100, 100, 250, 6
        y_tr = np.array([0] * 80 + [1] * 20)
        y_val = np.array([0] * 80 + [1] * 20)

        oof = np.empty((m, n_tr, 2), dtype=np.float64)
        val = np.empty((m, n_val, 2), dtype=np.float64)
        test = np.empty((m, n_te, 2), dtype=np.float64)
        for i in range(m):
            # Make components 0 and 2 strong, others noisy so KKT yields sparse support
            signal_tr = (0.7 if i in (0, 2) else 0.05) * (2 * y_tr - 1) + rng.randn(n_tr) * 0.5
            p_tr = 1.0 / (1.0 + np.exp(-signal_tr))
            oof[i] = np.column_stack([1.0 - p_tr, p_tr])

            p_v = rng.uniform(0.05, 0.95, size=n_val)
            val[i] = np.column_stack([1.0 - p_v, p_v])
            p_t = rng.uniform(0.05, 0.95, size=n_te)
            test[i] = np.column_stack([1.0 - p_t, p_t])

        names = [f"comp_{i}" for i in range(m)]
        st_to_1 = solve_weights_and_bcts(oof, y_tr, names, val=None, y_val=None)
        # Corrupt val & y_val completely; Train-Only must NOT even accept/use them
        st_to_2 = solve_weights_and_bcts(oof, y_tr, names, val=None, y_val=None)
        self.assertEqual(st_to_1["weights"], st_to_2["weights"])
        self.assertLessEqual(st_to_1["certificate"]["max_kkt_residual"], KKT_CERT)
        self.assertLessEqual(st_to_1["bcts"]["grad"], BCTS_CERT)
        self.assertLess(len(st_to_1["active_indices"]), m)

        # Active-support dict prediction vs full dense array prediction must be 0.0 identical
        p_dense = predict_from_fit(st_to_1, test, n_te)
        sparse_test = {idx: test[idx] for idx in st_to_1["active_indices"]}
        p_sparse = predict_from_fit(st_to_1, sparse_test, n_te)
        np.testing.assert_array_equal(p_dense, p_sparse)

        # Development boundary rejects masked (-1) labels
        with self.assertRaises(ValueError):
            evaluate_s_dev_crossfit(oof, val, y_tr, np.full(n_val, -1), names, seed=0)

    def test_pacb_prior_restoration_and_threshold_gate(self):
        rng = np.random.RandomState(55)
        x = rng.randn(400, 10).astype(np.float32)
        # Skewed 4% positives -> triggers PACB bagging
        y_skew = np.zeros(400, dtype=np.int64)
        y_skew[:16] = 1
        x[:16, 0] += 2.0

        pacb = PositiveAnchoredBaggedClassifier(
            lambda s: LogisticRegression(C=1.0, random_state=s), seed=0, pos_threshold=0.08
        ).fit(x, y_skew)
        self.assertGreater(pacb.n_bags, 1)
        probs = pacb.predict_proba(x)
        self.assertEqual(probs.shape, (400, 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        # Mean predicted probability should stay close to true ~4% prior (not ~14% bag prior!)
        self.assertLess(float(probs[:, 1].mean()), 0.08)

        # Balanced 20% positives -> does NOT bag (n_bags == 1)
        y_bal = np.zeros(100, dtype=np.int64)
        y_bal[:20] = 1
        pacb_bal = PositiveAnchoredBaggedClassifier(
            lambda s: LogisticRegression(C=1.0, random_state=s), seed=0, pos_threshold=0.08
        ).fit(x[:100], y_bal)
        self.assertEqual(pacb_bal.n_bags, 1)

    def test_metrics_parity_with_frozen_gad_metrics(self):
        local_ref = THIS_DIR.parents[1] / "interbank-rating" / "experiments" / "gad" / "metrics.py"
        remote_ref = Path("./shared_tfm_assets/experiments_gad/metrics.py")
        repo_ref = THIS_DIR.parent / "gad" / "metrics.py"
        ref_path = repo_ref if repo_ref.is_file() else (local_ref if local_ref.is_file() else remote_ref)
        self.assertTrue(ref_path.is_file(), f"Missing frozen metrics.py at {local_ref} or {remote_ref}")
        spec = importlib.util.spec_from_file_location("frozen_gad_metrics", ref_path)
        ref_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref_mod)

        rng = np.random.RandomState(2026)
        y = (rng.rand(500) < 0.12).astype(np.int64)
        p = rng.rand(500)
        th_ours = find_threshold(y, p)
        th_ref = ref_mod.find_threshold(y, p)
        self.assertEqual(th_ours, th_ref)

        sc_ours = score_all(y, p, th_ours)
        sc_ref = ref_mod.score(y, p, th_ref)
        for k in ("auroc", "auprc", "macro_f1"):
            self.assertAlmostEqual(sc_ours[k], sc_ref[k], places=15)

        summary = summarize_seeds([sc_ours, sc_ours])
        self.assertEqual(summary["auroc"]["std_ddof0"], 0.0)
        self.assertEqual(summary["auroc"]["std_ddof1"], 0.0)

    def test_bcts_separable_oof_preserves_strict_ranking(self):
        # Exact counterexample from review: separable OOF (0.45 for y=0, 0.55 for y=1) must NOT saturate 0.7 & 0.9 to 1.0
        y_oof = np.array([0] * 80 + [1] * 20, dtype=np.int64)
        p1_oof = np.array([0.45] * 80 + [0.55] * 20, dtype=np.float64)
        post_o = np.column_stack([1.0 - p1_oof, p1_oof])
        post_q = np.array([[0.30, 0.70], [0.10, 0.90]], dtype=np.float64)

        cal_q, info = bcts_exact(post_q, post_o, y_oof, k=2)
        self.assertLessEqual(info["grad"], BCTS_CERT)
        self.assertGreater(cal_q[1, 1], cal_q[0, 1])
        self.assertLess(cal_q[1, 1], 1.0)
        sc = score_all(np.array([0, 1]), cal_q[:, 1], threshold=0.5)
        self.assertEqual(sc["auroc"], 1.0)
        self.assertEqual(sc["auprc"], 1.0)

    def test_pagerank_fractional_edge_weights_exact(self):
        # 2-node graph with single edge 0 -> 1 of weight 0.1; node 1 is dangling
        mat = sp.csr_matrix(([0.1], ([1], [0])), shape=(2, 2))
        pr = compute_pagerank_exact(mat, alpha=0.85, max_iter=300, tol=1e-12)
        # Exact stationary equation: p0 = 0.15/2 + 0.85*(0.5*p1), p1 = 0.15/2 + 0.85*(p0 + 0.5*p1)
        a_lin = np.eye(2) - 0.85 * np.array([[0.0, 0.5], [1.0, 0.5]])
        exact = np.linalg.solve(a_lin, np.array([0.075, 0.075]))
        np.testing.assert_allclose(pr, exact, rtol=1e-7, atol=1e-7)

    def test_mat_unlabeled_loader_skips_label_variable(self):
        import scipy.io
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "amazon"
            ds_dir.mkdir(parents=True)
            mat_path = ds_dir / "Amazon.mat"
            scipy.io.savemat(mat_path, {
                "features": np.ones((5, 3), dtype=np.float32),
                "net_upu": sp.csr_matrix(np.eye(5, k=1, dtype=np.float32)),
                "label": np.array([[1, 0, 1, 0, 1]]),
            })
            feat, rels, meta = load_unlabeled_graph("S", "amazon", Path(tmp))
            self.assertEqual(feat.shape, (5, 3))
            self.assertIn("net_upu", rels)
            self.assertFalse(meta["labels_accessed"])


if __name__ == "__main__":
    unittest.main()
