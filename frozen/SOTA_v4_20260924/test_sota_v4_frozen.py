"""Tests of the frozen SOTA v4 package (run from the repository root:
python -m unittest frozen/SOTA_v4_20260924/test_sota_v4_frozen.py). The full-data proof is the reproduction run
with --check-v16, --check-v18, --check-v19 and --check-v20 (every cell to the bit); these tests cover the pieces
around it, the acceptance wiring on the real records included."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
SELECTION = HERE / "selection"
sys.path.insert(0, str(HERE))
import sota_v4_frozen as frozen  # noqa: E402

m, method = frozen.frozen_modules()
import decoding  # noqa: E402  (the frozen copies, imported by frozen_modules)
import sota_method  # noqa: E402
import sota_v2_method  # noqa: E402
import sota_v3_method  # noqa: E402

PLAN_SHA256 = "dfc01336de042839fc9ccd57b1ab670fa574b650d7fdb0ec687028b381b16642"
VEHICLE19_SCRIPT_SHA256 = "c74d1195f93b6a89f90128a741aac8a49386503080e8f0fbb1646e12b5d36121"
VEHICLE20_SCRIPT_SHA256 = "00f0b32cbee996b41ee088f0ff8763c7f7eb4a997cdd141654921dc0437b288c"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_script(name: str, filename: str, stand_in: str | None = None):
    """A script as the package holds it (selection/, covered by MANIFEST.sha256). A module-level import of SOTA v3's
    runner (vehicle19's) is served by a stand-in: the functions used here do not touch it."""
    saved_path, saved = list(sys.path), (sys.modules.get(stand_in) if stand_in else None)
    if stand_in:
        sys.modules[stand_in] = types.ModuleType(stand_in)
    try:
        spec = importlib.util.spec_from_file_location(name, SELECTION / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        if stand_in:
            if saved is None:
                del sys.modules[stand_in]
            else:
                sys.modules[stand_in] = saved
    return module


def vehicle18():
    return load_script("vehicle18_pinned", "vehicle18_sota_v2.py")


def vehicle19():
    return load_script("vehicle19_pinned", "vehicle19_v3_strength.py", stand_in="sota_v3_frozen")


def copy_package(d: str) -> Path:
    copy = Path(d) / "pkg"
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", "selection", "inputs"),
                    copy_function=shutil.copyfile)     # contents only: the installed package is read-only
    return copy


class TestPackage(unittest.TestCase):
    def test_a_changed_module_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = copy_package(d) / "sota_v4_method.py"
            path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8", newline="\n")
            with self.assertRaisesRegex(SystemExit, r"sota_v4_method\.py is not the frozen copy"):
                frozen.frozen_modules(path.parent)

    def test_modules_must_come_from_the_package_they_were_checked_in(self):
        with tempfile.TemporaryDirectory() as d:
            copy = copy_package(d)                     # same bytes, but the modules were imported from HERE
            with self.assertRaisesRegex(SystemExit, "not from the frozen copy"):
                frozen.frozen_modules(copy)

    def test_the_frozen_constants_are_checked(self):
        for change, message in (({"main": "SL+PT+I2b-D"}, "main arm"), ({"pseudo_count": 10.0}, "pseudo-count")):
            with self.subTest(message), mock.patch.dict(frozen.FROZEN, change):
                with self.assertRaisesRegex(SystemExit, message):
                    frozen.frozen_modules()

    def test_the_reserved_year_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "reserved"):
            frozen.check_year(2024)
        with self.assertRaisesRegex(SystemExit, "one of"):
            frozen.check_year(2018)

    def test_the_package_holds_the_registered_evidence(self):
        self.assertEqual(sha256_file(SELECTION / "sota_v4_plan.txt"), PLAN_SHA256)
        self.assertEqual(sha256_file(SELECTION / "vehicle19_v3_strength.py"), VEHICLE19_SCRIPT_SHA256)
        self.assertEqual(sha256_file(SELECTION / "vehicle20_v4_strength.py"), VEHICLE20_SCRIPT_SHA256)
        plan = (SELECTION / "sota_v4_plan.txt").read_text(encoding="utf-8")
        for year, digest in frozen.VEHICLE19_RECORDS.items():
            self.assertEqual(sha256_file(SELECTION / f"vehicle19_ablation_s1234_{year}.json"), digest)
            self.assertIn(f"{year} {digest[:8]}...", plan)          # the plan names each record by its prefix
        for year, digest in frozen.VEHICLE20_RECORDS.items():
            path = SELECTION / f"vehicle20_s1234_{year}.json"
            self.assertEqual(sha256_file(path), digest)
            rec = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((rec["seed_base"], rec["year"], rec["script_sha256"]),
                             (1234, year, VEHICLE20_SCRIPT_SHA256))

    def test_tgar_export_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.npz"
            np.savez(path, ids=np.arange(5), **{"logp__2019Q1__1234": np.zeros((5, 4), np.float32),
                                                "logp__2020Q1__1234": np.zeros((5, 4), np.float32)})
            good = {"epoch": 2000, "output_sha256": frozen.sha256_file(path)}
            path.with_suffix(".json").write_text(json.dumps(good), encoding="utf-8")
            arrays, meta = frozen.load_tgar(path, np.arange(5), 2019)
            self.assertEqual(set(arrays), {("2019Q1", 1234)})           # nothing after the evaluation year
            self.assertEqual(len(frozen.load_tgar(path, np.arange(5), 2020)[0]), 2)
            with self.assertRaises(SystemExit):
                frozen.load_tgar(path, np.arange(5)[::-1], 2019)       # bank order differs
            path.with_suffix(".json").write_text(json.dumps({**good, "output_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                frozen.load_tgar(path, np.arange(5), 2019)             # not the manifest's file

    def test_check_compares_every_named_field_under_the_records_name(self):
        ours = {"year": 2019, "quarter": "2019Q1", "model_seed": 0, "support_seed": 43,
                "arms": {"A": {"mf1": 0.5, "acc": 0.6, "pred_sha256": "x"},
                         "SL+PT+D": {"mf1": 0.7, "acc": 0.8, "pred_sha256": "z"}}}
        theirs = json.loads(json.dumps(ours))
        theirs["arms"]["abl-F1"] = theirs["arms"].pop("SL+PT+D")
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / "r.json"
            record.write_text(json.dumps({"cells": [theirs]}), encoding="utf-8")
            self.assertEqual(frozen.check([ours], 2019, record, ("A",))["checked"], 1)
            self.assertEqual(frozen.check([ours], 2019, record, ("A", "SL+PT+D"), frozen.V19_NAMES)["checked"], 1)
            self.assertEqual(frozen.check([ours], 2020, record, ("A",))["checked"], 0)
            for arm, field in (("A", "pred_sha256"), ("SL+PT+D", "mf1"), ("SL+PT+D", "acc"), ("SL+PT+D", "pred_sha256")):
                with self.subTest(arm=arm, field=field):
                    changed = json.loads(json.dumps(ours))
                    changed["arms"][arm][field] = "y" if field == "pred_sha256" else 0.0
                    with self.assertRaises(RuntimeError):
                        frozen.check([changed], 2019, record, ("A", "SL+PT+D"), frozen.V19_NAMES)

    def test_only_the_registered_vehicle19_and_vehicle20_records_are_taken(self):
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / "r.json"
            record.write_text(json.dumps({"cells": []}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "is not vehicle19's 2019 record"):
                frozen.verify_records(2019, record, None)
            with self.assertRaisesRegex(SystemExit, "is not vehicle20's 2019 record"):
                frozen.verify_records(2019, None, record)
        with self.assertRaisesRegex(SystemExit, "is not vehicle19's 2019 record"):
            frozen.verify_records(2019, SELECTION / "vehicle19_ablation_s1234_2020.json", None)   # another year's
        with self.assertRaisesRegex(SystemExit, "is not vehicle20's 2019 record"):
            frozen.verify_records(2019, None, SELECTION / "vehicle20_s1234_2020.json")
        frozen.verify_records(2019, SELECTION / "vehicle19_ablation_s1234_2019.json",
                              SELECTION / "vehicle20_s1234_2019.json")


class TestAcceptance(unittest.TestCase):
    """acceptance() on the real 2019 records: cells built from vehicle20's record (whose v1-v3 arms vehicle20 checked
    against vehicle16 and vehicle19), renamed to the package's arm names."""

    @classmethod
    def setUpClass(cls):
        rec = json.loads((SELECTION / "vehicle20_s1234_2019.json").read_text(encoding="utf-8"))
        cls.cells = [{"year": 2019, "quarter": c["quarter"], "model_seed": c["model_seed"],
                      "support_seed": c["support_seed"],
                      "arms": {a: dict(c["arms"][frozen.V20_NAMES.get(a, a)]) for a in method.ARMS}}
                     for c in rec["cells"]]
        cls.records = {"v16": SELECTION / "vehicle16_full.json", "v18": SELECTION / "vehicle18.json",
                       "v19": SELECTION / "vehicle19_ablation_s1234_2019.json",
                       "v20": SELECTION / "vehicle20_s1234_2019.json"}

    def given(self, *names: str) -> dict:
        return {k: (v if k in names else None) for k, v in self.records.items()}

    def test_every_check_passes_on_every_cell(self):
        out = frozen.acceptance(self.cells, 2019, method, **self.given("v16", "v18", "v19", "v20"))
        self.assertEqual({k: v["checked"] for k, v in out.items()},
                         {"check_v16": 36, "check_v18": 36, "check_v19": 36, "check_v20": 36})
        self.assertEqual(set(out["check_v16"]["arms"]), set(sota_method.ARMS))
        self.assertEqual(set(out["check_v18"]["arms"]), set(sota_v3_method.V3_ARMS))
        self.assertEqual(set(out["check_v19"]["arms"]), set(method.ARMS) - {"SL+P+D"})
        self.assertEqual(set(out["check_v20"]["arms"]), set(method.ARMS))

    def test_each_check_refuses_a_changed_arm_that_it_covers(self):
        for record, arm in (("v16", "SL+P+I2b"), ("v18", "SL+PT+I2b-D"), ("v19", "SL+PT+D"), ("v20", "SL+P+D")):
            with self.subTest(record=record, arm=arm):
                cells = json.loads(json.dumps(self.cells))
                cells[5]["arms"][arm]["pred_sha256"] = "0" * 64
                with self.assertRaises(RuntimeError):
                    frozen.acceptance(cells, 2019, method, **self.given(record))

    def test_a_missing_cell_is_refused(self):
        with self.assertRaises(RuntimeError):
            frozen.acceptance(self.cells[:-1], 2019, method, **self.given("v20"))


class TestMapEm(unittest.TestCase):
    def posteriors(self, seed: int, n: int = 3000) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.dirichlet(np.array([4.0, 3.0, 2.0, 0.3]), n)

    def test_zero_pseudo_counts_is_the_frozen_em(self):
        for seed in (0, 1, 2):
            post = self.posteriors(seed)
            ours = sota_v3_method.em_prior_dirichlet(post, sota_method.UNIFORM, np.zeros(4))
            theirs = decoding.em_prior(post, sota_method.UNIFORM)
            self.assertTrue(np.array_equal(ours[0], theirs[0]))
            self.assertTrue(np.array_equal(ours[1], theirs[1]))
            self.assertEqual(ours[2:], tuple(theirs[2:]))

    def test_pseudo_counts_keep_every_class_above_the_floor(self):
        # posteriors that give class 3 almost nothing: plain EM drives its prior towards 0, MAP-EM cannot
        post = self.posteriors(3)
        post[:, 3] = 1e-9
        post = post / post.sum(axis=1, keepdims=True)
        plain = decoding.em_prior(post, sota_method.UNIFORM)[0]
        alpha = np.full(4, method.PSEUDO_COUNT)
        prior = sota_v3_method.em_prior_dirichlet(post, sota_method.UNIFORM, alpha)[0]
        floor = method.PSEUDO_COUNT / (len(post) + alpha.sum())
        self.assertLess(plain[3], 1e-3)
        self.assertGreaterEqual(prior[3], floor * (1 - 1e-9))
        self.assertAlmostEqual(float(prior.sum()), 1.0, places=12)

    def test_map_argmax_is_the_argmax_of_map_em(self):
        post = self.posteriors(0)
        pred, diag = method.map_argmax(post)
        prior, adjusted, iterations, converged = sota_v3_method.em_prior_dirichlet(
            post, sota_method.UNIFORM, np.full(4, 100.0))
        self.assertTrue(np.array_equal(pred, adjusted.argmax(axis=1)))
        self.assertEqual(diag, {"em_iterations": iterations, "em_converged": converged, "em_prior": prior.tolist()})
        self.assertFalse(np.array_equal(pred, decoding.f1_decode(adjusted)[0]))   # v3's decoding differs here


class TestCell(unittest.TestCase):
    def synthetic(self, seed: int):
        rng = np.random.default_rng(seed)
        n = 2400
        truth = np.repeat(np.arange(4), n // 4)
        rng.shuffle(truth)
        prev = np.where(rng.random(n) < 0.6, truth, rng.integers(0, 4, n))
        x_mm = rng.random((n, 70)) + truth[:, None] * 0.02
        lp = np.log(np.clip(rng.dirichlet(np.full(4, 2.0), n), 1e-6, 1.0))
        logp_tgar = np.log(rng.dirichlet(np.full(4, 2.0), n)).astype(np.float32)
        from core_episode_protocol import fewshot_indices
        support, query, _ = fewshot_indices(truth, 100, 44)
        visible = truth.copy()
        visible[query] = -1
        return prev, x_mm, lp, logp_tgar, visible, support, query

    def test_v3_arms_are_sota_v3(self):
        prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(1)
        preds, diag = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
        v3, v3_diag = sota_v3_method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
        for arm in sota_v3_method.ARMS:
            self.assertTrue(np.array_equal(preds[arm], v3[arm]), arm)
        self.assertEqual({k: v for k, v in diag.items() if k not in ("SL+PT+D", "SL+P+D")}, v3_diag)
        self.assertEqual(method.ARMS, sota_v3_method.ARMS + ("SL+PT+D", "SL+P+D"))
        self.assertEqual(set(preds), set(method.ARMS))
        self.assertEqual((method.MAIN, method.FALLBACK), ("SL+PT+D", "SL+P+D"))

    def test_v3_arms_are_vehicle18s_pt_branch(self):
        v18 = vehicle18()
        for seed in (2, 3):
            prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(seed)
            preds, _ = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
            sl_p = np.hstack([x_mm, m.EYE[prev], lp])
            sl_pt = np.hstack([sl_p, v18.tgar_input(logp_tgar)])
            ref, _ = v18.cell_candidates(sota_method, decoding, sl_p, sl_pt, visible[support], support, query)
            for arm in sota_v3_method.V3_ARMS:
                self.assertTrue(np.array_equal(preds[arm], ref[arm]), arm)

    def test_v4_is_vehicle19s_abl_f1_and_the_fallback_is_vehicle20s_v4_abl_t(self):
        v19 = vehicle19()
        for seed in (2, 3):
            prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(seed)
            preds, diag = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
            blocks = {"X": x_mm, "O": m.EYE[prev], "P": lp, "T": sota_v2_method.tgar_input(logp_tgar)}
            ref, failed, ref_diag = v19.strength_arms(sota_v3_method, decoding, sota_method.UNIFORM, blocks,
                                                      visible[support], support, query)
            self.assertTrue(np.array_equal(preds["SL+PT+D"], ref["abl-F1"]), seed)
            self.assertEqual(diag["SL+PT+D"]["em_prior"], ref_diag["abl-F1"]["prior"])
            self.assertEqual(diag["SL+PT+D"]["em_iterations"], ref_diag["abl-F1"]["iterations"])
            # vehicle20's v4-abl-T: vehicle19's refit of the XOP input, MAP-EM (100), argmax
            post = v19.lr_posteriors(np.hstack([blocks[b] for b in "XOP"]), visible[support], support, query)
            _, adjusted, _, _ = sota_v3_method.em_prior_dirichlet(post, sota_method.UNIFORM, np.full(4, 100.0))
            self.assertTrue(np.array_equal(preds["SL+P+D"], adjusted.argmax(axis=1)), seed)
            self.assertFalse(np.array_equal(preds["SL+PT+D"], preds["SL+PT+I2b-D"]))   # the arms differ here
            self.assertFalse(np.array_equal(preds["SL+PT+D"], preds["SL+P+D"]))

    def test_the_fallback_reads_no_tgar_input(self):
        prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(6)
        pred, diag = method.predict_fallback(lp, prev, x_mm, visible, support, query)
        preds, _ = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
        other, _ = method.predict_cell(lp, logp_tgar[::-1].copy(), prev, x_mm, visible, support, query)
        self.assertTrue(np.array_equal(pred, preds["SL+P+D"]))
        self.assertTrue(np.array_equal(other["SL+P+D"], preds["SL+P+D"]))       # another T: the fallback is unmoved
        self.assertFalse(np.array_equal(other["SL+PT+D"], preds["SL+PT+D"]))   # while the main arm moves

    def test_deterministic_and_a_hidden_row_in_a_fit_is_refused(self):
        # the cell sees labels only through `visible`, where query rows are -1; two calls agree to the bit
        prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(4)
        preds, diag = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
        again, _ = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
        for arm in method.ARMS:
            self.assertTrue(np.array_equal(preds[arm], again[arm]), arm)
        self.assertEqual(diag["SL+PT+D"]["support_per_class"], [100, 100, 100, 100])
        with self.assertRaises(ValueError):                    # a query row (label -1) reaching a fit is refused
            method.predict_cell(lp, logp_tgar, prev, x_mm, visible, np.concatenate([support, query[:5]]), query)
        with self.assertRaises(ValueError):
            method.predict_fallback(lp, prev, x_mm, visible, np.concatenate([support, query[:5]]), query)

    def test_each_guard_against_v3_refuses_its_own_fault(self):
        prev, x_mm, lp, logp_tgar, visible, support, query = self.synthetic(5)
        real = sota_v3_method.predict_cell

        def other_sl_pt(*args):
            preds, diag = real(*args)
            preds["SL+PT"] = (preds["SL+PT"] + 1) % 4
            return preds, diag

        def other_prior(*args):
            preds, diag = real(*args)
            diag["SL+PT+I2b-D"]["em_prior"][0] += 1e-12
            return preds, diag
        for fault, message in ((other_sl_pt, "SL\\+PT prediction"), (other_prior, "prior other than")):
            with self.subTest(fault.__name__), mock.patch.object(method.v3, "predict_cell", fault):
                with self.assertRaisesRegex(RuntimeError, message):
                    method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)


if __name__ == "__main__":
    unittest.main()
