"""Unit tests of the frozen brace package (python -m unittest test_brace -v, from this directory; 4 threads).

The end-to-end smoke builds a synthetic panel in the protocol's layout, runs stage 1a for 2019 (LightGBM needed), a
stand-in for TabPFN (scikit-learn's LR behind brace_tabpfn.model) and stage 2 in both modes. Its scores mean nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_brace as R  # noqa: E402
import brace_components as V  # noqa: E402
import brace_stack as K  # noqa: E402
import brace_tabpfn as T  # noqa: E402


def random_posteriors(rng, n: int, k: int = 4) -> np.ndarray:
    p = rng.dirichlet(np.ones(k), size=n)
    return np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(axis=1, keepdims=True)


class TestStack(unittest.TestCase):
    def test_bcts_gradient_is_exact(self):
        rng = np.random.RandomState(0)
        logp = np.log(random_posteriors(rng, 300))
        ys = rng.randint(0, 4, 300)
        theta = np.array([0.3, -0.2, 0.1, 0.4])
        _, grad = K.bcts_nll_grad(theta, logp, ys)
        num = np.zeros(4)
        for j in range(4):
            e = np.zeros(4)
            e[j] = 1e-6
            num[j] = (K.bcts_nll_grad(theta + e, logp, ys)[0] - K.bcts_nll_grad(theta - e, logp, ys)[0]) / 2e-6
        np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-8)

    def test_bcts_exact_reaches_the_optimum_the_fd_solver_approaches(self):
        rng = np.random.RandomState(1)
        post_o, post_q = random_posteriors(rng, 400), random_posteriors(rng, 1000)
        ys = rng.randint(0, 4, 400)
        cal_e, cert = K.bcts_exact(post_q, post_o, ys)
        cal_f, info = K.bcts_fd(post_q, post_o, ys)
        self.assertLessEqual(cert["grad"], K.BCTS_CERT)
        np.testing.assert_allclose(cal_e.sum(axis=1), 1.0, atol=1e-12)
        self.assertLess(np.abs(cal_e - cal_f).max(), 1e-3)
        logp = np.log(np.clip(post_o, K.EPS, 1.0))
        exact = K.bcts_nll_grad(np.concatenate([[-np.log(cert["temperature"])], cert["bias"][1:]]), logp, ys)[0]
        fd = K.bcts_nll_grad(np.concatenate([[-np.log(info["temperature"])], info["bias"][1:]]), logp, ys)[0]
        self.assertLessEqual(exact, fd + 1e-12)

    def test_certified_weights_match_a_long_em(self):
        rng = np.random.RandomState(2)
        oofs = [random_posteriors(rng, 500) for _ in range(5)]
        ys = rng.randint(0, 4, 500)
        w, cert = K.certified_weights(oofs, ys, np.ones(500))
        self.assertLessEqual(cert["kkt_support"], K.KKT_CERT)
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        w_em, _ = K.em_weights(oofs, ys, np.ones(500), max_iter=200000)
        own = np.clip(np.stack([p[np.arange(500), ys] for p in oofs]), 1e-12, None)
        self.assertGreaterEqual(K._objective(own, np.full(500, 1 / 500), np.asarray(w)),
                                K._objective(own, np.full(500, 1 / 500), np.asarray(w_em)) - 1e-12)

    def test_a_dominated_component_gets_zero(self):
        rng = np.random.RandomState(3)
        good = random_posteriors(rng, 400)
        ys = good.argmax(1)
        bad = np.full((400, 4), 0.25)
        bad[np.arange(400), ys] = 0.01
        bad /= bad.sum(axis=1, keepdims=True)
        w, _ = K.certified_weights([good, bad], ys, np.ones(400))
        self.assertEqual(w[1], 0.0)

    def test_both_rows_and_the_fallback(self):
        rng = np.random.RandomState(4)
        o = [random_posteriors(rng, 40) for _ in range(3)]
        ys = np.repeat(np.arange(4), 10)
        rows, y, r = K.weight_problem(o, ys, None, None)
        self.assertIs(rows, o)
        np.testing.assert_array_equal(r, np.ones(40))
        prev = [random_posteriors(rng, 100) for _ in range(3)]
        prev_y = rng.randint(0, 4, 100)
        rows, y, r = K.weight_problem(o, ys, prev, prev_y)
        self.assertEqual(rows[0].shape, (140, 4))
        self.assertAlmostEqual(r[:40].sum(), 1.0, places=12)
        self.assertAlmostEqual(r[40:].sum(), 1.0, places=12)
        for c in range(4):                                           # class-balanced within each set
            self.assertAlmostEqual(r[40:][prev_y == c].sum(), 0.25, places=12)

    def test_stack_refuses_a_hidden_label(self):
        rng = np.random.RandomState(5)
        q = [random_posteriors(rng, 50) for _ in range(2)]
        o = [random_posteriors(rng, 20) for _ in range(2)]
        ys = np.repeat(np.arange(4), 5)
        ys[3] = -1
        with self.assertRaises(ValueError):
            K.stack_episode(q, o, ys, None, None, "frozen")

    def test_wopt_never_below_the_adaptive_c_choice(self):
        rng = np.random.RandomState(6)
        cal = random_posteriors(rng, 2000) ** 2
        cal /= cal.sum(axis=1, keepdims=True)
        pred, chosen = K.wopt(cal)
        _, ref = K.map_em(cal, K.C_REF)
        dadapt = K.map_em(cal, chosen)[1].argmax(1)
        self.assertGreaterEqual(K.expected_mf1_counts(pred, ref, ref.sum(axis=0)),
                                K.expected_macro_f1(dadapt, ref) - 1e-12)
        self.assertIn(chosen, K.C_ORDER)

    def test_macro_f1(self):
        truth = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(K.macro_f1(truth, truth), 1.0)
        self.assertEqual(K.macro_f1(np.zeros(8, dtype=int), truth), (2 * 0.25 * 1 / 1.25) / 4)


class TestComponents(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(7)
        self.x = np.hstack([rng.rand(400, 70), np.eye(4)[rng.randint(0, 4, 400)], np.log(random_posteriors(rng, 400))])
        self.y = np.repeat(np.arange(4), 100)
        self.xq = self.x[:50] + 0.01

    def test_compat_is_the_selection_call(self):
        dev = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(self.x, self.y)
        np.testing.assert_array_equal(V.sl_model(self.x, self.y, self.xq, "compat"), dev.predict_proba(self.xq))
        r_in = self.x[:, -8:]
        sc = StandardScaler().fit(r_in)
        dev = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(r_in), self.y)
        np.testing.assert_array_equal(V.r2_model(r_in, self.y, r_in[:50], "compat"),
                                      dev.predict_proba(sc.transform(r_in[:50])))

    def test_frozen_converges_to_the_optimum(self):
        stats: dict = {}
        mine = V.sl_model(self.x, self.y, self.xq, "frozen", stats)
        ref = LogisticRegression(C=1.0, max_iter=200000, tol=1e-14, class_weight="balanced").fit(self.x, self.y)
        self.assertLess(np.abs(np.log(mine) - np.log(ref.predict_proba(self.xq))).max(), 1e-5)
        self.assertLess(stats["max_iter_seen"], V.MAX_ITER_FROZEN)

    def test_a_hidden_label_is_refused(self):
        y = self.y.copy()
        y[0] = -1
        for f in (V.sl_model, V.r2_model):
            with self.assertRaises(ValueError):
                f(self.x, y, self.xq, "frozen")
        with self.assertRaises(ValueError):
            V.folds(y)

    def test_guard_windows_and_seals(self):
        class F:
            ids = np.arange(3)

            def x(self, q):
                return np.zeros((3, 70))

            def y(self, q):
                return np.zeros(3, dtype=int)

        g = V.Guard(F(), "2019Q2")
        g.x("2019Q1")
        with self.assertRaises(RuntimeError):
            g.y("2019Q2")
        with self.assertRaises(RuntimeError):
            V.fit_rec(F(), "2019Q2", 0)
        self.assertEqual(V.rolling_quarters("2019Q1"), ["2017Q2", "2017Q3", "2017Q4", "2018Q1", "2018Q2", "2018Q3",
                                                        "2018Q4"])
        self.assertEqual(len(V.rolling_quarters("2021Q3")), 12)
        self.assertEqual(V.lgb_window_quarters(2020, 8)[0], "2018Q1")
        self.assertEqual(V.lgb_window_quarters(2020, 8)[-1], "2019Q4")
        for bad in (2018, 2023, 2024):
            with self.assertRaises(SystemExit):
                V.check_year(bad)
        with self.assertRaises(SystemExit):
            V.check_quarter("2023Q1")

    def test_config_47_is_part_b_sampler_draw(self):
        rng = np.random.RandomState(20260925)

        def log_uniform(lo, hi):
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

        for j in range(48):
            cfg = {"index": j, "num_leaves": int(round(log_uniform(8, 256))), "learning_rate": log_uniform(0.005, 0.3),
                   "min_child_samples": int(round(log_uniform(5, 200))),
                   "feature_fraction": float(rng.uniform(0.5, 1.0)), "bagging_fraction": float(rng.uniform(0.5, 1.0)),
                   "lambda_l1": log_uniform(1e-8, 10.0), "lambda_l2": log_uniform(1e-8, 10.0),
                   "extra_trees": bool(rng.rand() < 0.5), "window": (4, 8, 12, "all")[rng.randint(4)],
                   "decay": (1.0, 0.9, 0.8)[rng.randint(3)], "variant": ("lag", "base")[rng.randint(2)]}
        self.assertEqual(cfg, V.CONFIG_47)


QUARTERS = [f"{y}Q{q}" for y in range(2016, 2020) for q in (1, 2, 3, 4)]


def make_panel(root: Path, n: int = 240, seed: int = 0) -> None:
    """A synthetic panel: labels are quartiles of a drifting latent score; features are noisy views of it."""
    rng = np.random.RandomState(seed)
    (root / "nodes").mkdir(parents=True)
    (root / "edges").mkdir()
    z = rng.randn(n)
    scores = []
    for _ in range(len(QUARTERS) + 1):
        z = 0.85 * z + 0.4 * rng.randn(n)
        scores.append(z.copy())
    labels = [np.searchsorted(np.quantile(s, [0.25, 0.5, 0.75]), s) + 1 for s in scores]
    load = rng.randn(70)
    for i, q in enumerate(QUARTERS):
        x = scores[i][:, None] * load[None, :] + rng.randn(n, 70)
        frame = pd.DataFrame(x, columns=[f"f{j}" for j in range(70)])
        frame.insert(0, "index", np.arange(n))
        frame["rank_next_quarter"] = labels[i + 1]
        frame["srisk_ratio"], frame["srisk_value"] = np.nan, np.nan
        frame.to_csv(root / "nodes" / f"{q}.csv", index=False)
        edges = pd.DataFrame({"Sourceid": rng.randint(0, n, 300), "Targetid": rng.randint(0, n, 300),
                              "Weights": rng.rand(300)})
        edges.to_csv(root / "edges" / f"edge_{q}.csv", index=False)


class StandIn:
    """scikit-learn's LR behind TabPFN's interface (the smoke has no GPU)."""

    def __init__(self, *_, **__):
        self.clf = LogisticRegression(max_iter=2000)

    def fit(self, x, y):
        self.clf.fit(x, y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, x):
        return self.clf.predict_proba(x)


def fake_smi(apps: str):
    """nvidia-smi's two queries on a machine with GPUs 0 and 1; `apps` is the compute-apps listing."""
    buses = {"0": "00000000:3B:00.0\n", "1": "00000000:3C:00.0\n"}

    def query(args: list[str]) -> str:
        return buses[args[1]] if args[0] == "-i" else apps
    return query


class TestRunRules(unittest.TestCase):
    def test_stack_rejects_wrong_weight_source_declaration(self):
        self.assertEqual(R.stack_weight(), T.CKPT_SHA256)
        with tempfile.TemporaryDirectory() as directory:
            mutant = Path(directory) / "weights_sources.json"
            mutant.write_text(json.dumps({"v26": "0" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "weight source declaration mismatch"):
                R.stack_weight(mutant)

    def test_real_run_uses_four_threads(self):
        self.assertEqual(R.THREADS, 4)
        with mock.patch.dict(os.environ, {name: "4" for name in R.THREAD_VARIABLES}):
            R.check_threads()
        with mock.patch.dict(os.environ, {name: "1" for name in R.THREAD_VARIABLES}):
            with self.assertRaisesRegex(SystemExit, "must be 4"):
                R.check_threads()

    def test_a_real_run_needs_nice_10(self):
        with mock.patch.dict(os.environ, {"BRACE_SMOKE": "0"}):
            for low in (0, 5, 9):
                with self.assertRaises(SystemExit):
                    R.check_priority(low)
            R.check_priority(10)
            R.check_priority(19)
        with mock.patch.dict(os.environ, {"BRACE_SMOKE": "1"}):
            R.check_priority(0)

    def test_stage_1b_refuses_a_card_with_a_compute_process(self):
        with mock.patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}):
            R.check_gpu_free("1", fake_smi("00000000:3B:00.0, 1234\n"))
            R.check_gpu_free("0", fake_smi(""))
            with self.assertRaises(R.GpuBusy):
                R.check_gpu_free("1", fake_smi("00000000:3B:00.0, 1234\n00000000:3C:00.0, 99\n"))
        with mock.patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}):
            with self.assertRaises(SystemExit):
                R.check_gpu_free("0", fake_smi(""))

    def test_records_of_one_package_and_one_panel(self):
        current = {"run_brace.py": "aa"}
        R.same_package({"cpu_2019": {"manifest": dict(current)}}, current)
        with self.assertRaises(SystemExit):
            R.same_package({"cpu_2019": {"manifest": {"run_brace.py": "bb"}}}, current)
        a = {"data": {"nodes/2019Q1.csv": "x", "nodes/2019Q2.csv": "y"}}
        b = {"data": {"nodes/2019Q1.csv": "x", "nodes/2020Q1.csv": "z"}}
        self.assertEqual(len(R.one_panel({"a": a, "b": b})), 3)
        with self.assertRaises(SystemExit):
            R.one_panel({"a": a, "c": {"data": {"nodes/2019Q1.csv": "rebuilt"}}})

    def test_a_real_stage_2_reads_exactly_the_four_years(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"BRACE_SMOKE": "0"}):
            args = argparse.Namespace(years="2020,2021,2022", output_dir=Path(tmp), mode="frozen")
            with self.assertRaises(SystemExit) as caught:
                R.run_stack(args)
            self.assertIn("exactly the years", str(caught.exception))


class TestEndToEndSmoke(unittest.TestCase):
    def test_stages_on_a_synthetic_panel(self):
        import lightgbm as lgb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "panel"
            make_panel(root)
            before = R.data_files(root, "2019Q4")
            cpu, fits, stats, n = R.cpu_stage(root, 2019, True, lgb, log=lambda s: None)
            self.assertEqual(n, 240)
            self.assertEqual(R.data_files(root, "2019Q4"), before)
            self.assertEqual(len(fits["Prec"]), 12)
            self.assertLess(stats["frozen"]["max_iter_seen"], V.MAX_ITER_FROZEN)
            with mock.patch.object(T, "model", lambda ckpt, rs: StandIn()):
                tab, cells, repeat = R.tabpfn_stage(root, 2019, cpu, "none", T.STRUCTURES, log=lambda s: None)
            self.assertEqual(len(cells), 4 * 3 * 3 * 4)
            hs = tab["q__TabPFN-hs1__2019Q2__0__43"]
            self.assertEqual(hs.shape, (len(cpu["query__2019Q2__43"]), 4))
            comp = {**cpu, **tab}
            for mode in ("frozen", "compat"):
                arrays, episodes, yearly = R.stack_stage(comp, [2019], mode)
                self.assertEqual(len(episodes), 36)
                fallback = sorted(k for k, e in episodes.items() if not e["both_rows"])
                self.assertEqual(len(fallback), 9)
                self.assertTrue(all(k.startswith("2019Q1") for k in fallback))
                for k, e in episodes.items():
                    self.assertAlmostEqual(sum(e["weights"]), 1.0, places=12)
                    self.assertLessEqual(e["weights_certificate"]["kkt_support"], K.KKT_CERT)
                    pred = arrays[f"pred__{k}"]
                    self.assertEqual(len(pred), len(cpu[f"query__{k.split('__')[0]}__{k.split('__')[2]}"]))
                    self.assertTrue(set(np.unique(pred)) <= {0, 1, 2, 3})
                if mode == "frozen":
                    self.assertTrue(all(e["bcts"]["grad"] <= K.BCTS_CERT for e in episodes.values()))
                self.assertTrue(0.0 <= yearly["2019"]["mf1"] <= 1.0)
            with self.assertRaises(RuntimeError):
                R.stack_stage(comp, [2019, 2020], "frozen")


if __name__ == "__main__":
    unittest.main()
