"""Synthetic 2017-2018 coverage of final-arm continuation and provenance."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import check_read3_records as records
import freeze_record as freeze
import score_read3 as score

TARGETS = score.quarters((2017, 2018))
COUNTS = {"total": 12, "inherited_v2": 10, "plugins": 2}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def synthetic_labels(target):
    if target > "2018Q4":
        raise AssertionError(f"test attempted to read later labels: {target}")
    return np.tile(np.arange(4), 3)


def synthetic_rows(target, seed):
    return np.arange(8), np.arange(8, 12), synthetic_labels(target)


def checkpoint(step, seed):
    return {"ok": True, "step": step, "truncated": False,
            "generator_version": "1.2-m1a-candidate13", "config_hash": f"config-{seed}",
            "sha256": str(seed + 1) * 64, "checkpoint": f"reports/checkpoint{step}_seed{seed}/latest.pt",
            "parameter_counts": dict(COUNTS)}


def cost_fixture(root, continuation=True):
    archive = root / "posteriors"
    archive.mkdir(exist_ok=True)
    checks = {f"C_seed{seed}": checkpoint(44736, seed) for seed in range(3)}
    report = {"records_pass": True, "C": {"pass": True, "d_stage_peak_gib": 1},
              "C_seed1": {"pass": True, "d_stage_peak_gib": 2},
              "C_seed2": {"pass": True, "d_stage_peak_gib": 3}}
    entries = [{"job": "continued-train", "phase": f"C_seed{seed}", "gpu_seconds": 3600}
               for seed in range(3)]
    if continuation:
        checks.update({f"C-R_seed{seed}": checkpoint(5000, seed) for seed in range(3)})
        report.update({"C-R": {"pass": True, "peak_memory_gib": 4},
                       "C-R_seed1": {"pass": True}, "C-R_seed2": {"pass": True, "peak_memory_gib": 6}})
        entries += [{"job": "stage2-train", "phase": f"W-R_seed{seed}", "gpu_seconds": 1200}
                    for seed in range(3)]
    jobs = ("read2-eval", "read2b-eval", "read3-eval") if continuation else ("read2-eval", "read3-eval")
    entries += [{"job": job, "phase": "eval", "gpu_seconds": 1800} for job in jobs]
    write_json(root / "checks.json", checks)
    write_json(root / "records.json", report)
    write_ledger(root / "ledger.jsonl", entries)
    write_json(root / "C-R_inference.log", {"peak_cuda_bytes": 12345})
    return archive, entries, report


def write_ledger(path, entries):
    path.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8", newline="\n")


def freeze_fixture(root, continuation=True):
    checks = {f"C_seed{seed}": checkpoint(44736, seed) for seed in range(3)}
    if continuation:
        checks.update({f"C-R_seed{seed}": checkpoint(5000, seed + 3) for seed in range(3)})
    write_json(root / "checks.json", checks)
    write_json(root / "environment.json", {"python": "synthetic"})
    write_json(root / "manifest.json", {"files": {path: "f" * 64 for path in (freeze.INDEX_PATH, *freeze.PRIOR_PATHS)}})
    write_json(root / "read2.json", {"winner": "C", "stop": False,
                                    "candidate_minus_B1": {arm: {"M": .01} for arm in freeze.ARMS}})
    write_json(root / "read3.json", {"winner": "C", "v3_mode": "replace", "checks_pass": True,
                                    **({"arm": "C-R"} if continuation else {})})
    write_json(root / "read2b.json", {"winner": "C-R" if continuation else "C", "stop": False})
    for name in ("registration.md", "pilot.md"):
        (root / name).write_text("Registered (UTC): 2018-01-01T00:00:00Z.\n", encoding="utf-8", newline="\n")
    return [root / name for name in ("checks.json", "environment.json", "manifest.json", "read2.json",
                                   "read3.json", "registration.md", "pilot.md")]


def cli_stdout(function, argv):
    stream = io.StringIO()
    with patch.object(sys, "argv", argv), contextlib.redirect_stdout(stream):
        function()
    return stream.getvalue().encode("utf-8")


def original_module(path):
    module = types.ModuleType("read3_original_" + path.stem)
    module.__file__ = str(Path(__file__).with_name(path.name))
    exec(compile(path.read_text(encoding="utf-8"), module.__file__, "exec"), module.__dict__)
    return module


class Read3RArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.comp, cls.refs, cls.archive = {}, {}, {}
        support, query, y = synthetic_rows("2017Q1", 43)
        o, q = [.7 * np.eye(4)[y[index]] + .075 for index in (support, query)]
        with patch.object(score, "rows", side_effect=synthetic_rows):
            prediction = score.decode(q, o, y[support])
        row = {"q": q, "o": o, "pred": prediction}
        for target in TARGETS:
            for model, seed in score.CELLS:
                for name in score.G8S:
                    for prefix, value in (("q", q), ("o", o)):
                        cls.comp[f"{prefix}__{name}__{target}__{model}__{seed}"] = value
                for name in ("TabPFN-lag", "TabPFN-hs1", "TabPFN-hssl", "TabPFN-2.5-hs1", "TabPFN-2.6-hs1", "BRACE"):
                    cls.refs[(name, model, seed, target)] = row
                for arm in ("C", "C-R", "B1", "T0"):
                    for estimators in ((1,) if arm == "T0" else (1, 4)):
                        if arm == "T0" and model != 0:
                            continue
                        training = model if arm in ("C", "C-R") else 0
                        path = cls.root / f"{arm}_train{training}_E{estimators}_{target}_model{model}_support{seed}.npz"
                        np.savez_compressed(path, query_probability=q, oof_probability=o, support=support,
                                            query=query, support_labels=y[support], prediction=prediction)
                        write_json(path.with_suffix(".json"), dict(candidate=arm, training_seed=training,
                                   target=target, estimators=estimators, model_seed=model, support_seed=seed))
                        cls.archive[(arm, estimators, model, seed, target)] = row

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_r_archive_uses_final_arm_and_model_training_seed(self):
        with patch.object(score, "rows", side_effect=synthetic_rows):
            archive, checks = score.load_archive([self.root], "C", TARGETS, arm="C-R")
        self.assertEqual({key[0] for key in archive}, {"C-R", "B1", "T0"})
        self.assertEqual(len(archive), 312)
        self.assertTrue(all(check["archived_prediction_equal"] for check in checks.values()))
        self.assertEqual(archive[("C-R", 4, 2, 45, "2018Q4")]["meta"]["training_seed"], 2)

    def test_r_archive_rejects_wrong_training_identity(self):
        path = self.root / "C-R_train2_E4_2017Q1_model2_support43.json"
        original = path.read_bytes()
        metadata = json.loads(original)
        metadata["training_seed"] = 0
        write_json(path, metadata)
        try:
            with patch.object(score, "rows", side_effect=synthetic_rows):
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    score.load_archive([self.root], "C", ("2017Q1",), estimators=(4,), models=(2,),
                                       support_seeds=(43,), arms=("C-R",), arm="C-R")
        finally:
            path.write_bytes(original)

    def test_r_score_all_uses_final_arm_labels(self):
        with patch.object(score, "rows", side_effect=synthetic_rows), patch.object(score, "labels", side_effect=synthetic_labels):
            result = score.score_all(self.archive, self.refs, self.comp, "C", [2017, 2018], [2017, 2018], arm="C-R")
        self.assertEqual(result["winner"], "C")
        self.assertEqual(result.get("arm"), "C-R")
        self.assertIn("C-R:E4", result["annual"])
        self.assertIn("BRACE+C-R:E4:replace", result["annual"])
        self.assertNotIn("C:E4", result["annual"])
        self.assertEqual(set(result["annual"]["C-R:E4"]), {"2017", "2018"})

    def test_r_score_cli_uses_final_arm(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, _, _ = cost_fixture(root)
            for path in self.root.iterdir():
                shutil.copyfile(path, archive / path.name)
            for year in (2017, 2018):
                components = {key: value for key, value in self.comp.items() if f"__{year}Q" in key}
                modern = {}
                for target in score.quarters((year,)):
                    for seed in score.SUPPORTS:
                        support, query, y = synthetic_rows(target, seed)
                        components.update({f"{name}__{target}__{seed}": value for name, value in
                                           (("support", support), ("query", query), ("ys", y[support]), ("truthq", y[query]))})
                    for model, seed in score.CELLS:
                        row = self.refs[("TabPFN-hs1", model, seed, target)]
                        key = f"{target}__{model}__{seed}"
                        modern.update({f"q__hs1__{key}": row["q"], f"o__hs1__{key}": row["o"],
                                       f"pred__hs1__BCTS+Wopt10__{key}": row["pred"]})
                np.savez_compressed(root / f"cpu_{year}_arrays.npz", **components)
                np.savez_compressed(root / f"tabpfn_{year}_arrays.npz")
                for name in (f"new_tfm_tabpfn25_{year}_arrays.npz", f"series_C3_{year}_arrays.npz"):
                    np.savez_compressed(root / name, **modern)
            np.savez_compressed(root / "brace.npz", **{f"pred__{target}__{model}__{seed}": self.refs[("BRACE", model, seed, target)]["pred"]
                                                   for target in TARGETS for model, seed in score.CELLS})
            output = root / "score.json"
            argv = ["score_read3.py", "--winner", "C", "--arm", "C-R", "--years", "2017", "2018",
                    "--archive", str(archive), "--brace-dir", str(root), "--tabpfn25-dir", str(root),
                    "--tabpfn26-dir", str(root), "--brace-archive", str(root / "brace.npz"), "--nodes", str(root / "nodes"),
                    "--ledger", str(root / "ledger.jsonl"), "--records", str(root / "records.json"),
                    "--checkpoint-checks", str(root / "checks.json"), "--output", str(output)]
            with patch.object(score, "rows", side_effect=synthetic_rows), patch.object(score, "labels", side_effect=synthetic_labels), \
                    patch.object(score.pilot, "DATA", score.pilot.DATA), patch.dict(score.INPUTS, {}, clear=True):
                stdout = cli_stdout(score.main, argv)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(result["checks_pass"])
            self.assertEqual(result.get("arm"), "C-R")
            self.assertEqual(result["report_years"], [2017, 2018])
            self.assertTrue(all(key.startswith(("C-R|", "B1|", "T0|")) for key in result["archive_checks"]))
            self.assertTrue(json.loads(stdout)["checks_pass"])


class Read3RCostTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.archive, self.entries, self.report = cost_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def cost(self, arm="C-R"):
        return score.cost_report(self.root / "ledger.jsonl", [self.root / "records.json"],
                                 self.root / "checks.json", "C", [self.archive], arm=arm)

    def test_r_cost_includes_stage2_literal_phases_and_read2b(self):
        result = self.cost()
        self.assertEqual(result["training_gpu_hours"], 4)
        self.assertEqual(result["inference_gpu_hours"], 1.5)
        self.assertEqual(set(result["inference_by_job_hours"]), {"read2-eval", "read2b-eval", "read3-eval"})
        self.assertEqual(len(result["training_entries"]), 6)
        self.assertEqual(result["stage2_peak_gib_by_seed"], {"C-R": 4, "C-R_seed1": None, "C-R_seed2": 6})
        self.assertEqual(result["stage2_peak_gib"], 6)
        self.assertEqual(len(result["parameter_counts"]), 6)

    def test_shared_gpu_excluded_and_listed_in_r_and_w(self):
        shared = [{"job": "stage2-train", "phase": "W-R_seed1", "gpu_seconds": 360000, "shared_gpu": True},
                  {"job": "read3-eval", "phase": "C-R", "gpu_seconds": 720000, "shared_gpu": True},
                  {"job": "continued-train", "phase": "C_seed0", "gpu_seconds": 360000, "shared_gpu": True}]
        write_ledger(self.root / "ledger.jsonl", self.entries + shared)
        result = self.cost()
        self.assertEqual(result["training_gpu_hours"], 4)
        self.assertEqual(result["inference_gpu_hours"], 1.5)
        self.assertEqual(result["inference_by_job_hours"]["read3-eval"], .5)
        self.assertCountEqual(result["shared_gpu_entries"], shared)
        w = self.cost("C")
        self.assertEqual(w["training_gpu_hours"], 3)
        self.assertEqual(w["inference_gpu_hours"], 1)
        self.assertEqual(len(w["shared_gpu_entries"]), 2)

    def test_r_cost_rejects_missing_second_stage_and_first_stage_peak(self):
        write_ledger(self.root / "ledger.jsonl", [entry for entry in self.entries if entry.get("phase") != "W-R_seed2"])
        with self.assertRaisesRegex(ValueError, "missing stage-2"):
            self.cost()
        write_ledger(self.root / "ledger.jsonl", self.entries)
        self.report["C_seed2"]["d_stage_peak_gib"] = None
        write_json(self.root / "records.json", self.report)
        with self.assertRaisesRegex(ValueError, "D-stage"):
            self.cost()

    def test_r_cost_rejects_failed_stage2_records_and_checkpoints(self):
        self.report["C-R_seed2"]["pass"] = False
        write_json(self.root / "records.json", self.report)
        with self.assertRaisesRegex(ValueError, "final-arm seed0"):
            self.cost()
        self.report["C-R_seed2"]["pass"] = True
        write_json(self.root / "records.json", self.report)
        checks = json.loads((self.root / "checks.json").read_text(encoding="utf-8"))
        checks["C-R_seed2"]["ok"] = False
        write_json(self.root / "checks.json", checks)
        with self.assertRaisesRegex(ValueError, "final-arm seeds"):
            self.cost()


class Read3RRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        pattern = ["fdic"] * 5 + ["public"] * 2 + ["synthetic"] * 13
        cls.stage2_rows = [{"step": step, "loss": 1., "source": pattern[(step - 1) % 20], "family": "bank"}
                           for step in range(1, 5001)]
        first = [{"step": step, "ce": 1., "loss": 1., "nan_count": 0, "stage": "D", "elapsed_seconds": .1,
                  "peak_memory_gib": 2., "backbone_lr": .01} for step in range(1, 44737)]
        for seed in (1, 2):
            for name, rows in ((f"C_seed{seed}", first), (f"C-R_seed{seed}", cls.stage2_rows)):
                folder = cls.root / "reports" / "read3" / name
                folder.mkdir(parents=True)
                write_ledger(folder / "train.jsonl", rows)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            status = records.main(self.root, "C", "R")
        return status, json.loads(stream.getvalue())

    def test_r_records_require_both_first_and_second_stage(self):
        status, report = self.check()
        self.assertEqual(status, 0)
        self.assertTrue(report["records_pass"])
        for seed in (1, 2):
            self.assertEqual(report[f"C_seed{seed}"]["final_step"], 44736)
            self.assertEqual(report[f"C-R_seed{seed}"]["final_step"], 5000)
            self.assertEqual(report[f"C-R_seed{seed}"]["source_counts"], {"fdic": 1250, "public": 500, "synthetic": 3250})

    def test_r_records_reject_incomplete_nonfinite_and_wrong_mix(self):
        log = self.root / "reports/read3/C-R_seed2/train.jsonl"
        original = log.read_bytes()
        cases = {"incomplete": self.stage2_rows[:-1],
                 "nonfinite": [{**row, "loss": float("nan") if row["step"] == 21 else row["loss"]} for row in self.stage2_rows],
                 "wrong_mix": [{**row, "source": "synthetic"} for row in self.stage2_rows]}
        try:
            for name, rows in cases.items():
                with self.subTest(case=name):
                    write_ledger(log, rows)
                    status, report = self.check()
                    self.assertEqual(status, 1)
                    self.assertFalse(report["records_pass"])
                    self.assertFalse(report["C-R_seed2"]["pass"])
        finally:
            log.write_bytes(original)

    def test_r_records_cli_and_invalid_mode(self):
        source = Path(records.__file__)
        stream = io.StringIO()
        with patch.object(sys, "argv", [str(source), str(self.root), "C", "R"]), contextlib.redirect_stdout(stream):
            with self.assertRaises(SystemExit) as outcome:
                runpy.run_path(str(source), run_name="__main__")
        self.assertEqual(outcome.exception.code, 0)
        self.assertTrue(json.loads(stream.getvalue())["records_pass"])
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "must be R or RO"):
            records.main(self.root, "C", "X")

    def test_r_records_preserve_observed_peak_and_missing_peak(self):
        log = self.root / "reports/read3/C-R_seed2/train.jsonl"
        original = log.read_bytes()
        try:
            write_ledger(log, [{**row, "peak_memory_gib": 7.5 if row["step"] == 2500 else 6.}
                               for row in self.stage2_rows])
            status, report = self.check()
            self.assertEqual(status, 0)
            self.assertEqual(report["C-R_seed2"].get("peak_memory_gib"), 7.5)
            self.assertIsNone(report["C-R_seed1"].get("peak_memory_gib"))
        finally:
            log.write_bytes(original)


class Read3RFreezeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = freeze_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def make(self):
        return freeze.make_record(*self.paths, read2b_path=self.root / "read2b.json")

    def test_r_freeze_records_both_checkpoint_hashes_and_rule(self):
        result = self.make()
        self.assertEqual(result["winner"], "C")
        self.assertEqual(result["arm"], "C-R")
        self.assertEqual(len(result["checkpoints"]), 6)
        for seed in range(3):
            self.assertEqual(result["checkpoints"][f"C_seed{seed}"]["sha256"], str(seed + 1) * 64)
            self.assertEqual(result["checkpoints"][f"C-R_seed{seed}"]["sha256"], str(seed + 4) * 64)
        self.assertEqual(result["checkpoint_rule"], "Use the second-stage latest.pt at exactly step 5000 for each training seed, "
                         "continued from the first-stage latest.pt at step 44736; never select by validation score.")
        self.assertEqual(result["input_sha256"]["second_read_b_score"], freeze.sha256(self.root / "read2b.json"))

    def test_r_freeze_rejects_mismatched_arm_and_bad_stage2_checkpoint(self):
        write_json(self.root / "read3.json", {"winner": "C", "v3_mode": "replace", "checks_pass": True})
        with self.assertRaisesRegex(ValueError, "third-read"):
            self.make()
        write_json(self.root / "read3.json", {"winner": "C", "arm": "C-R", "v3_mode": "replace", "checks_pass": True})
        original = json.loads((self.root / "checks.json").read_text(encoding="utf-8"))
        for change in ({"step": 4999}, {"truncated": True}, {"sha256": "invalid"}, {"ok": False}):
            with self.subTest(change=change):
                checks = {key: dict(value) for key, value in original.items()}
                checks["C-R_seed1"].update(change)
                write_json(self.root / "checks.json", checks)
                with self.assertRaises(ValueError):
                    self.make()

    def test_r_freeze_cli_and_legacy_final_winner_field(self):
        write_json(self.root / "read3.json", {"winner": "C-R", "v3_mode": "replace", "checks_pass": True})
        argv = [str(Path(freeze.__file__))]
        options = ("--checkpoint-checks", "--environment", "--manifest", "--read2-score", "--read3-score", "--registration", "--pilot-registration")
        for option, path in zip(options, self.paths):
            argv += [option, str(path)]
        output = self.root / "freeze.json"
        argv += ["--read2b-score", str(self.root / "read2b.json"), "--output", str(output)]
        stdout = cli_stdout(freeze.main, argv)
        self.assertIn(b"checkpoints=6", stdout)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["arm"], "C-R")


def run_w_compatibility(baseline_directory):
    old_score = original_module(baseline_directory / "score_read3.py")
    old_records = original_module(baseline_directory / "check_read3_records.py")
    old_freeze = original_module(baseline_directory / "freeze_record.py")
    results = []
    Read3RArchiveTest.setUpClass()
    Read3RRecordsTest.setUpClass()
    try:
        fixture = Read3RArchiveTest
        with patch.object(score, "rows", side_effect=synthetic_rows), patch.object(old_score, "rows", side_effect=synthetic_rows):
            old_archive = old_score.load_archive([fixture.root], "C", TARGETS)
            new_archive = score.load_archive([fixture.root], "C", TARGETS)
        def archive_bytes(value):
            archive, checks = value
            return json.dumps({"archive": {"|".join(map(str, key)): {name: row.tolist() if isinstance(row, np.ndarray) else row for name, row in value.items()}
                                           for key, value in archive.items()}, "checks": checks}, sort_keys=True).encode()
        if archive_bytes(old_archive) != archive_bytes(new_archive):
            raise AssertionError("W archive differs")
        results.append(f"W archive: byte-identical ({len(archive_bytes(new_archive))} bytes)")
        with patch.object(score, "rows", side_effect=synthetic_rows), patch.object(old_score, "rows", side_effect=synthetic_rows), \
                patch.object(score, "labels", side_effect=synthetic_labels), patch.object(old_score, "labels", side_effect=synthetic_labels):
            args = (fixture.archive, fixture.refs, fixture.comp, "C", [2017, 2018], [2017, 2018])
            old_result, new_result = old_score.score_all(*args), score.score_all(*args)
        before, after = [json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() for value in (old_result, new_result)]
        if before != after:
            raise AssertionError("W score_all differs")
        results.append(f"W score_all: byte-identical ({len(after)} bytes)")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, _, _ = cost_fixture(root, continuation=False)
            args = (root / "ledger.jsonl", [root / "records.json"], root / "checks.json", "C", [archive])
            before, after = [json.dumps(module.cost_report(*args), ensure_ascii=False, indent=2).encode() for module in (old_score, score)]
            if before != after:
                raise AssertionError("W cost_report differs")
            results.append(f"W cost_report: byte-identical ({len(after)} bytes)")
        before, after = [], []
        for module, destination in ((old_records, before), (records, after)):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                status = module.main(Read3RRecordsTest.root, "C")
            destination.extend((status, stream.getvalue().encode()))
        if before != after:
            raise AssertionError("W record CLI differs")
        results.append(f"W record CLI: byte-identical ({len(after[1])} bytes), status={after[0]}")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = freeze_fixture(root, continuation=False)
            argv = ["freeze_record.py"]
            for option, path in zip(("--checkpoint-checks", "--environment", "--manifest", "--read2-score", "--read3-score", "--registration", "--pilot-registration"), paths):
                argv += [option, str(path)]
            output = root / "freeze.json"
            argv += ["--output", str(output)]
            before_stdout = cli_stdout(old_freeze.main, argv)
            before = output.read_bytes()
            output.unlink()
            after_stdout = cli_stdout(freeze.main, argv)
            after = output.read_bytes()
            if before != after or before_stdout != after_stdout:
                raise AssertionError("W freeze CLI differs")
            results.append(f"W freeze CLI JSON/stdout: byte-identical ({len(after)} / {len(after_stdout)} bytes)")
    finally:
        Read3RArchiveTest.tearDownClass()
        Read3RRecordsTest.tearDownClass()
    print("\n".join(results))


def run_mutants():
    mutations = (
        (score, "final_arm = arm or winner", "final_arm = winner", Read3RArchiveTest, "test_r_archive_uses_final_arm_and_model_training_seed", "archive_final_arm"),
        (score, "if identity != (arm, training_seed, t, e, m, s):", "if False:", Read3RArchiveTest, "test_r_archive_rejects_wrong_training_identity", "archive_training_identity"),
        (score, "winner = arm or winner", "winner = selected_winner", Read3RArchiveTest, "test_r_score_all_uses_final_arm_labels", "score_final_arm"),
        (score, "arm=args.arm", "arm=None", Read3RArchiveTest, "test_r_score_cli_uses_final_arm", "score_cli_arm_forwarding"),
        (score, "r.get(\"shared_gpu\") is not True", "True", Read3RCostTest, "test_shared_gpu_excluded_and_listed_in_r_and_w", "shared_gpu_cost"),
        (score, "training += stage2_training", "training += []", Read3RCostTest, "test_r_cost_includes_stage2_literal_phases_and_read2b", "stage2_cost"),
        (score, "if missing:", "if False:", Read3RCostTest, "test_r_cost_rejects_missing_second_stage_and_first_stage_peak", "stage2_ledger_gate"),
        (score, "if observed != stage2_expected or any(not value.get(\"pass\") for value in stage2_records.values()):", "if False:", Read3RCostTest, "test_r_cost_rejects_failed_stage2_records_and_checkpoints", "stage2_cost_record_gate"),
        (records, "report[key] = summarize_stage2(log, \"W-R\")", "report[key] = summarize_stage2(log, \"W-R\")\n                report[key][\"final_step\"] = 4999", Read3RRecordsTest, "test_r_records_require_both_first_and_second_stage", "stage2_record_step"),
        (records, "report[\"records_pass\"] = report[\"records_pass\"] and all(", "report[\"records_pass\"] = report[\"records_pass\"] or all(", Read3RRecordsTest, "test_r_records_reject_incomplete_nonfinite_and_wrong_mix", "stage2_record_gate"),
        (records, "if continuation not in {None, \"R\"}:", "if False:", Read3RRecordsTest, "test_r_records_cli_and_invalid_mode", "record_mode_gate"),
        (records, "report[key][\"peak_memory_gib\"] = max(peaks, default=None)", "report[key][\"peak_memory_gib\"] = None", Read3RRecordsTest, "test_r_records_preserve_observed_peak_and_missing_peak", "stage2_record_peak"),
        (freeze, "checksum = record.get(\"sha256\") or record.get(\"checkpoint_sha256\")", "checksum = '0' * 64", Read3RFreezeTest, "test_r_freeze_records_both_checkpoint_hashes_and_rule", "freeze_checkpoint_hashes"),
        (freeze, "if third_arm != final_arm or", "if False or", Read3RFreezeTest, "test_r_freeze_rejects_mismatched_arm_and_bad_stage2_checkpoint", "freeze_final_arm_gate"),
        (freeze, "step != (5000 if stage2 else EXPECTED_STEPS)", "(not stage2 and step != EXPECTED_STEPS)", Read3RFreezeTest, "test_r_freeze_rejects_mismatched_arm_and_bad_stage2_checkpoint", "freeze_stage2_step_gate"),
        (freeze, "f\"checkpoints={len(record['checkpoints'])}\"", "f\"checkpoints=0\"", Read3RFreezeTest, "test_r_freeze_cli_and_legacy_final_winner_field", "freeze_cli_checkpoint_count"),
    )
    for module, needle, replacement, case, name, label in mutations:
        source = Path(module.__file__).read_text(encoding="utf-8")
        if needle not in source:
            raise AssertionError(f"missing mutant target: {label}")
        namespace = {"__name__": f"read3_mutant_{label}", "__file__": module.__file__}
        exec(compile(source.replace(needle, replacement), module.__file__, "exec"), namespace)
        names = ("load_archive", "score_all", "cost_report", "main") if module is score else (("main",) if module is records else ("checked_checkpoint", "make_record", "main"))
        replacements = {}
        for key in names:
            function = namespace[key]
            replacement_function = types.FunctionType(function.__code__, module.__dict__, function.__name__,
                                                       function.__defaults__, function.__closure__)
            replacement_function.__kwdefaults__ = function.__kwdefaults__
            replacements[key] = replacement_function
        stream = io.StringIO()
        with patch.multiple(module, **replacements):
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.TestSuite([case(name)]))
        print(f"MUTANT {label}")
        print(stream.getvalue().rstrip())
        if result.wasSuccessful() or not result.failures:
            raise AssertionError(f"mutant {label} did not produce a test failure")
    print(f"All {len(mutations)} deliberately broken source mutants produced FAIL.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--w-compat":
        run_w_compatibility(Path(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "--mutants":
        run_mutants()
    else:
        unittest.main()
