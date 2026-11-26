"""fdic_eval tests (unittest). From fdic_eval/:

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        python -m unittest test_fdic_eval -v

TestCriterion, TestMissingArms and TestBootstrapEngine are synthetic (made-up episodes). TestRunMap and TestGuards read
the run maps and, where a guard needs real files, the development inputs the run maps name (part A, the evaluation
records, the a1g exports, runmap_dev_declared_missing.json's broken scratch copies); TestDevelopment reads
fdic_eval/out_dev/arms_dev.json, arms_dev_graphfree.json and arms_dev_declared.json (arms.py on runmap_dev.json,
runmap_dev_graphfree.json and runmap_dev_declared_missing.json). A missing file fails a test, never skips it. Every test
prints how many episodes / arms / values it compared. Temporary files go to $FDIC_EVAL_TMP (default: the system's
temporary directory).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import analyze_fdic as AF  # noqa: E402
import arms as AR  # noqa: E402
import arms_families as F  # noqa: E402
import arms_spec as AS  # noqa: E402
import fdic_common as C  # noqa: E402
from fdic_common import BS, bsr  # noqa: E402

DEV_ARMS = HERE / "out_dev" / "arms_dev.json"
HFT_ARMS = ["HFT_last", "HFT_support", "HFT+R1", "HFT+R2"]
DECLARED = {"part_c_hs2": [2021], "x8_hs2": [2021], "b_plus.gnn.GAT": [2020], "b_plus.hft": [2022]}
DECLARED_EXPECTED = {                      # runmap_dev_declared_missing.json: the arms that must lack each year
    2020: ["GAT_last", "GAT_support", "GAT+R1", "GAT+R2"],
    2021: ["TabPFN-hs2+Dinf", "TabPFN-hs2+D100", "TabPFN-hs2+D*", "TabPFN-hs2+Dbal", "x13:TabPFN-hs2+U1000",
           "x13:TabPFN-hs2+Uadapt30", "TabPFN-hs2+Wopt10", "TabPFN-hs2+BCTS+Wopt10"],
    2022: HFT_ARMS,
}
DECLARED_KEYS = {2020: {"b_plus.gnn.GAT"}, 2021: {"part_c_hs2", "x8_hs2"}, 2022: {"b_plus.hft"}}


def tmpdir():
    return tempfile.TemporaryDirectory(dir=os.environ.get("FDIC_EVAL_TMP"))


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strip(entry: dict) -> dict:
    """A bootstrap entry without its left-out labels (to compare with a run on the arms present)."""
    return {k: v for k, v in entry.items() if k not in ("state", "arms_missing", "arms_left_out_predictions_unusable")}


def unlabel(reading: dict) -> dict:
    """A reading without the missing arms, without its label (to compare with the plain reading on those arms)."""
    if reading.get("label") != AF.WITHOUT_MISSING_LABEL:
        raise AssertionError("not a labelled reading without the missing arms")
    return {k: v for k, v in reading.items() if k != "label"}


class FakeArms:
    """The part of analyze_fdic.Arms the reading and the bootstrap use, on made-up episodes."""

    def __init__(self, years, names, seed=0, n=300, shared=()):
        rng = np.random.default_rng(seed)
        self.years = list(years)
        self.keys = C.episodes_of(self.years)
        self.shared = {n_: n_ in shared for n_ in names}
        self.unusable: dict = {}
        self._truth = {(t, s): rng.integers(0, 4, size=n) for y in years for t in C.quarters_of(y)
                       for s in C.SUPPORT_SEEDS}
        self._pred = {}
        for name in names:
            for t, rs, s in self.keys:
                truth = self._truth[(t, s)]
                keep = rng.random(n) < rng.uniform(0.4, 0.9)
                p = np.where(keep, truth, rng.integers(0, 4, size=n)).astype(np.int8)
                if self.shared[name] and rs != 0:
                    p = self._pred[(name, t, 0, s)]
                self._pred[(name, t, rs, s)] = p
        self.mf1 = {name: {k: C.score(self._pred[(name, *k)], self._truth[(k[0], k[2])])[0] for k in self.keys}
                    for name in names}
        self.acc = {name: {k: C.score(self._pred[(name, *k)], self._truth[(k[0], k[2])])[1] for k in self.keys}
                    for name in names}

    def truth(self, t, s):
        return self._truth[(t, s)].astype(np.int64)

    def pred(self, name, t, rs, s):
        return self._pred[(name, t, rs, s)]

    def ep(self, names, years=None):
        ys = set(self.years if years is None else years)
        return {k: {n: self.mf1[n][k] for n in names if n in self.mf1 and k in self.mf1[n]}
                for k in self.keys if int(k[0][:4]) in ys}

    def drop(self, name, year):
        """The arm lacks every episode of `year` (as when an input is declared missing)."""
        for k in [k for k in self.mf1[name] if int(k[0][:4]) == year]:
            del self.mf1[name][k]
            del self.acc[name][k]


class TestCriterion(unittest.TestCase):
    def test_judge_boundaries(self):
        cases = [
            ([0.01] * 7 + [-0.001] * 2, True, "exactly 7 cells positive, mean > 0"),
            ([0.01] * 6 + [-0.001] * 3, False, "6 cells positive"),
            ([0.02] * 7 + [0.0] * 2, True, "7 positive, 2 at d = 0"),
            ([0.02] * 6 + [0.0] * 3, False, "d = 0 is not positive: 6 positive"),
            ([0.0] * 9, False, "all d = 0"),
            ([0.25] * 7 + [-0.875] * 2, False, "7 positive but mean exactly 0"),
        ]
        for d, expected, why in cases:
            r = AF.judge(d)
            self.assertEqual(r["SUPERIOR"], expected, why)
        self.assertEqual(AF.judge([0.25] * 7 + [-0.875] * 2)["mean_d"], 0.0)
        ni = [
            ([-0.005] * 7 + [0.0] * 2, True, "d = -0.005 counts as >= margin"),
            ([-0.005] * 5 + [0.0] * 2 + [-0.0051] * 2, True, "exactly 7 cells >= margin"),
            ([-0.005] * 4 + [0.0] * 2 + [-0.0051] * 3, False, "6 cells >= margin"),
            ([-0.005] * 7 + [-0.006] * 2, False, "7 cells but mean < margin"),
            ([0.0] * 9, True, "all zero is non-inferior"),
        ]
        for d, expected, why in ni:
            self.assertEqual(AF.judge(d)["NON_INFERIOR"], expected, why)
        with self.assertRaises(ValueError):
            AF.judge([0.1] * 8)
        print(f"\n[judge] {len(cases)} SUPERIOR and {len(ni)} NON_INFERIOR boundary cases checked")

    def test_reading_ties_and_exactly_seven(self):
        """Two set arms tied everywhere; the candidate beats them in 7 cells and ties in 2 (d = 0 there)."""
        arms = FakeArms([2019], ["a", "b"], seed=1)
        arms.mf1["b"] = dict(arms.mf1["a"])                        # a tie in every episode
        tie_cells = {(0, 43), (2, 45)}
        arms.mf1["v"] = {k: arms.mf1["a"][k] + (0.0 if (k[1], k[2]) in tie_cells else 0.03) for k in arms.keys}
        r = AF.reading(arms, "v", ["a", "b"], [2019])["2019"]
        self.assertEqual(r["cells_positive"], 7)
        self.assertEqual(sum(v == 0.0 for v in r["d_by_cell"].values()), 2)
        self.assertTrue(r["SUPERIOR"])
        self.assertEqual(set(r["strongest_by_cell"].values()), {"a"})   # a tie goes to the set's first arm
        arms.mf1["v"] = {k: arms.mf1["a"][k] + (0.0 if (k[1], k[2]) in tie_cells | {(1, 44)} else 0.03)
                         for k in arms.keys}
        r = AF.reading(arms, "v", ["a", "b"], [2019])["2019"]
        self.assertEqual(r["cells_positive"], 6)
        self.assertFalse(r["SUPERIOR"])
        print(f"\n[reading] {len(arms.keys)} episodes, 2 tied arms: 7 cells -> SUPERIOR, 6 cells -> not")

    def test_verdict_three_valued(self):
        """The verdict over four years: a year that was read and fails decides the conjunction; INCOMPLETE years leave
        it open; the branch lists what remains possible."""
        sup = {"SUPERIOR": True, "NON_INFERIOR": True, "mean_d": 0.004}
        ni = {"SUPERIOR": False, "NON_INFERIOR": True, "mean_d": -0.001}
        fail = {"SUPERIOR": False, "NON_INFERIOR": False, "mean_d": -0.01}
        inc = {"state": "INCOMPLETE"}
        years = [2019, 2020, 2021, 2022]
        cases = [  # base years, base+matched years, (branch, possible, primary, non-inferior, secondary)
            ([sup] * 4, [sup] * 4, ("A", ["A"], True, True, True)),
            ([sup, sup, sup, ni], [sup] * 4, ("B", ["B"], False, True, True)),
            ([sup, fail, sup, sup], [sup] * 4, ("C", ["C"], False, False, True)),
            ([sup, sup, sup, inc], [sup] * 4, ("INCOMPLETE", ["A", "B", "C"], "INCOMPLETE", "INCOMPLETE", True)),
            ([sup, ni, sup, inc], [sup, sup, sup, inc], ("INCOMPLETE", ["B", "C"], False, "INCOMPLETE", "INCOMPLETE")),
            ([sup, fail, inc, inc], [sup, fail, inc, inc], ("C", ["C"], False, False, False)),
            ([inc] * 4, [inc] * 4, ("INCOMPLETE", ["A", "B", "C"], "INCOMPLETE", "INCOMPLETE", "INCOMPLETE")),
            ([sup] * 4, [sup, ni, sup, sup], ("A", ["A"], True, True, False)),
        ]
        for base, bm, (branch, possible, primary, non_inferior, secondary) in cases:
            readings = {"base": dict(zip(map(str, years), base)), "base+matched": dict(zip(map(str, years), bm))}
            v = AF.verdict(readings, years)
            got = (v["branch"], v["possible_branches"], v["primary_base_superior_every_year"],
                   v["base_non_inferior_every_year"], v["secondary_base+matched_mean_d_positive_every_year"])
            self.assertEqual(got, (branch, possible, primary, non_inferior, secondary), (base, bm))
            self.assertEqual(v["secondary_interpreted"], primary is True)
            self.assertEqual(v["incomplete_years"]["base"], [y for y, e in zip(years, base) if e is inc])
        self.assertEqual(AF.every_year([True, None, False]), False)
        self.assertEqual(AF.every_year([True, None]), "INCOMPLETE")
        self.assertEqual(AF.every_year([True, True]), True)
        with self.assertRaisesRegex(ValueError, "a conjunction over no year"):
            AF.every_year([])
        print(f"\n[verdict] {len(cases)} combinations of SUPERIOR / NON_INFERIOR / INCOMPLETE years: branch, possible "
              "branches, primary, non-inferiority and secondary as specified")


class TestMissingArms(unittest.TestCase):
    """Missing arms, per year, on made-up episodes."""

    def test_a_missing_arm_makes_only_its_year_incomplete(self):
        arms = FakeArms([2019, 2020], ["v", "a", "b"], seed=21)
        full = {y: AF.reading(arms, "v", ["a", "b"], [y])[str(y)] for y in (2019, 2020)}
        without_b = AF.reading(arms, "v", ["a"], [2020])["2020"]
        arms.drop("b", 2020)
        with self.assertRaisesRegex(SystemExit, r"lack episodes \(set_reading handles missing arms\)"):
            AF.reading(arms, "v", ["a", "b"], [2020])                # the plain reading refuses a missing arm
        r = AF.set_reading(arms, "v", "set", ["a", "b"], [2019, 2020])
        self.assertEqual(r["years"]["2019"], full[2019])
        e = r["years"]["2020"]
        self.assertEqual((e["state"], e["missing"], e["arms_present"]), ("INCOMPLETE", ["b"], 1))
        self.assertEqual(e["reading_without_missing_arms"]["label"], AF.WITHOUT_MISSING_LABEL)
        self.assertEqual(unlabel(e["reading_without_missing_arms"]), without_b)
        self.assertEqual(r["missing_by_year"], {"2019": [], "2020": ["b"]})
        years = {"base": r["years"], "base+matched": r["years"]}
        v = AF.verdict(years, [2019, 2020])
        self.assertEqual(v["base_by_year"]["2020"], "INCOMPLETE")
        self.assertEqual(v["incomplete_years"]["base"], [2020])
        self.assertEqual(v["primary_base_superior_every_year"],
                         False if not full[2019]["SUPERIOR"] else "INCOMPLETE")
        w = AF.verdict({k: AF.without_missing(x) for k, x in years.items()}, [2019, 2020])
        self.assertIn(w["branch"], ("A", "B", "C"))
        # every arm of the set missing: INCOMPLETE without a reading
        arms.drop("a", 2020)
        e = AF.set_reading(arms, "v", "set", ["a", "b"], [2020])["years"]["2020"]
        self.assertEqual((e["state"], e["arms_present"]), ("INCOMPLETE", 0))
        self.assertNotIn("reading_without_missing_arms", e)
        self.assertEqual(AF.sign_tests(arms, "v", ["a", "b"], [2020])["2020"]["state"], "INCOMPLETE")
        self.assertEqual(AF.episode_wins(arms, "v", ["a", "b"], [2020])["2020"]["state"], "INCOMPLETE")
        with self.assertRaisesRegex(SystemExit, "set: a comparison set without arms"):
            AF.set_reading(arms, "v", "set", [], [2019])
        # the candidate lacking a year: that year INCOMPLETE without a reading, the other year untouched
        arms2 = FakeArms([2019, 2020], ["v", "a", "b"], seed=21)
        arms2.drop("v", 2019)
        r2 = AF.set_reading(arms2, "v", "set", ["a", "b"], [2019, 2020])
        self.assertEqual(r2["years"]["2019"]["state"], "INCOMPLETE")
        self.assertNotIn("reading_without_missing_arms", r2["years"]["2019"])
        self.assertEqual(r2["years"]["2020"], full[2020])
        print(f"\n[missing arm] {len(arms.keys)} episodes: b lacking 2020 -> 2019 equal to the full reading, 2020 "
              f"INCOMPLETE with the reading on a alone beside it; every arm lacking -> INCOMPLETE, no reading; v "
              "lacking 2019 -> only 2019 INCOMPLETE")

    def test_sign_tests_and_wins_use_the_arms_present_that_year(self):
        arms = FakeArms([2019, 2020], ["v", "a", "b"], seed=23)
        ref = AF.sign_tests(arms, "v", ["a"], [2020])["2020"]
        ref_w = AF.episode_wins(arms, "v", ["a"], [2020])["2020"]
        full_2019 = AF.sign_tests(arms, "v", ["a", "b"], [2019])["2019"]
        arms.drop("b", 2020)
        got = AF.sign_tests(arms, "v", ["a", "b"], [2019, 2020])
        self.assertEqual(got["2019"], full_2019)
        self.assertEqual((got["2020"]["x17_sign_test"], got["2020"]["unrounded"]),
                         (ref["x17_sign_test"], ref["unrounded"]))
        self.assertEqual((got["2020"]["state"], got["2020"]["base_arms_missing"]), ("INCOMPLETE", ["b"]))
        w = AF.episode_wins(arms, "v", ["a", "b"], [2020])["2020"]
        self.assertEqual((w["episodes"], w["won"], w["min_d"], w["arms_missing"]),
                         (ref_w["episodes"], ref_w["won"], ref_w["min_d"], ["b"]))
        print(f"\n[missing arm] sign test and episode wins of 2020 ({ref['unrounded']['episodes']} episodes) equal "
              "to the ones on the present arm; 2019 untouched")

    def test_bootstrap_leaves_an_unusable_arm_out_of_that_year_only(self):
        """An arm whose 2019 predictions are unusable (-1 rows: reading one would stop the bootstrap): 2019 equals a
        run without the arm (listed, not INCOMPLETE), 2020 a run with it (the draws do not depend on the arms)."""
        args = dict(resamples=40, seed=77)
        arms = FakeArms([2019, 2020], ["v", "a", "b", "o"], seed=31, n=220, shared=("o",))
        with_b = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b", "o"]}, [2019, 2020], **args)
        without_b = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "o"]}, [2019, 2020], **args)
        k2019 = [k for k in arms.keys if k[0].startswith("2019")]
        arms.unusable = {"b": set(k2019)}
        for k in k2019:
            arms._pred[("b", *k)] = np.full(220, -1, np.int8)
        got = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b", "o"]}, [2019, 2020], **args)
        self.assertEqual(got["left_out"], {"2019": {"set": {"missing": [], "predictions_unusable": ["b"]}},
                                           "2020": {"set": {"missing": [], "predictions_unusable": []}}})
        entry = got["years"]["2019"]["brace"]["set"]
        self.assertNotIn("state", entry)
        self.assertEqual(entry["arms_left_out_predictions_unusable"], ["b"])
        self.assertEqual(strip(entry), without_b["years"]["2019"]["brace"]["set"])
        self.assertEqual(got["years"]["2020"], with_b["years"]["2020"])
        self.assertEqual(got["rows"], {"2019": 7, "2020": 10})
        self.assertEqual(got["checked_against_bootstrap_strength"], 2 * AF.CHECKED_RESAMPLES)
        with self.assertRaisesRegex(SystemExit, "outside the classes 0-3"):   # a -1 row can never enter a block
            AF.Block(arms.truth("2019Q1", 43), np.stack([arms.pred("b", "2019Q1", 0, 43)]))
        print(f"\n[bootstrap] b unusable in 2019: 2019 == the run without b (listed, not INCOMPLETE), 2020 == the "
              f"run with b ({args['resamples']} resamples, rows {got['rows']})")

    def test_bootstrap_missing_arm_makes_its_year_incomplete(self):
        args = dict(resamples=30, seed=78)
        arms = FakeArms([2019, 2020], ["v", "a", "b"], seed=33, n=200)
        without_b = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a"]}, [2019, 2020], **args)
        with_b = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b"]}, [2019, 2020], **args)
        arms.drop("b", 2020)
        got = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b"]}, [2019, 2020], **args)
        entry = got["years"]["2020"]["brace"]["set"]
        self.assertEqual((entry["state"], entry["arms_missing"]), ("INCOMPLETE", ["b"]))
        self.assertEqual(strip(entry), without_b["years"]["2020"]["brace"]["set"])
        self.assertEqual(got["years"]["2019"], with_b["years"]["2019"])
        with self.assertRaisesRegex(SystemExit, "bootstrap: a comparison set without arms"):
            AF.bootstrap(arms, {"brace": "v"}, {"set": []}, [2019], **args)
        print("\n[bootstrap] b missing in 2020: 2020 INCOMPLETE and equal to the run without b; 2019 untouched")

    def test_bootstrap_draws_do_not_depend_on_a_missing_candidate_year(self):
        args = dict(resamples=30, seed=5)
        arms = FakeArms([2019, 2020], ["v", "a", "o"], seed=41, n=180, shared=("o",))
        ref = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "o"]}, [2019, 2020], **args)
        arms.drop("v", 2019)
        got = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "o"]}, [2019, 2020], **args)
        self.assertNotIn("2019", got["years"])
        self.assertEqual(got["not_read"]["2019"], {"candidates": ["brace"], "sets": []})
        self.assertEqual(got["years"]["2020"], ref["years"]["2020"])
        print("\n[bootstrap] v lacking 2019: 2019 not read, its draws consumed; 2020 equal to the full run")

    def test_unexplained_arms(self):
        """arms.py's merge: an arm may lack episodes only as graph_free_only's graph arms or in exactly the whole years
        in which an input it reads is declared missing."""
        keys = C.episodes_of([2019, 2020])
        expected = {"x": {"graph": False}, "g": {"graph": True}, "p": {"graph": False}}
        reads = {"x": ["fx"], "g": ["fg"], "p": ["fp"]}
        whole = {k: (np.zeros(1, np.int8), 0.5, 0.5) for k in keys}
        final = {"x": dict(whole), "p": {k: v for k, v in whole.items() if k[0].startswith("2019")}}
        state = AR.completeness(final, expected, keys, [2019, 2020])
        self.assertEqual(state["p"]["years_complete"], [2019])
        cases = [({}, False, ["g", "p"]), ({}, True, ["p"]), ({"fp": [2020]}, True, []),
                 ({"fp": [2019]}, True, ["p"]), ({"fx": [2020]}, True, ["x", "p"]),
                 ({"fp": [2020], "fg": [2019, 2020]}, False, []), ({"fp": [2020], "fx": [2019]}, True, ["x"])]
        for declared, graph_free, want in cases:
            self.assertEqual(AR.unexplained_arms(expected, state, final, keys, declared, graph_free, reads), want,
                             (declared, graph_free))
        final["p"] = {k: v for k, v in whole.items() if k != keys[-1]}             # one episode of 2020, not the year
        state = AR.completeness(final, expected, keys, [2019, 2020])
        self.assertEqual(AR.unexplained_arms(expected, state, final, keys, {"fp": [2020]}, True, reads), ["p"])
        print(f"\n[merge] {len(cases) + 1} cases of arms lacking episodes: only exactly the declared inputs' whole "
              "years or graph-free graph arms pass")


class TestRunMap(unittest.TestCase):
    def test_declared_missing_is_checked(self):
        rm = json.loads((HERE / "runmap_dev.json").read_text(encoding="utf-8"))

        def dm(**years):
            return {k: {"years": v, "reason": "test"} for k, v in years.items()}
        all4 = [2019, 2020, 2021, 2022]
        stand_in = {**rm, "brace": {"mode": "stand_in", "weights": "certified"}}
        graph_free = json.loads((HERE / "runmap_dev_graphfree.json").read_text(encoding="utf-8"))
        extra = {**rm, "files": {**rm["files"], "extra": {"dir": "x", "stem": "x_{y}"}}}
        no_hft = {**rm, "b_plus": {k: v for k, v in rm["b_plus"].items() if k != "hft"}}
        bad = [  # (declaration, the run map it is made on, why it is refused)
            ({"part_c_hs2": [2021]}, rm, "must be"),                          # a bare list of years
            (dm(part_c_hs2=[2021]), rm, "x8_hs2 links to part_c_hs2"),        # x8_hs2 not declared with it
            (dm(part_a=[2021]), rm, "not a declarable input"),
            (dm(**{"b_plus.tgar": [2021]}), rm, "not a declarable input"),     # TGAR: part A reads it
            (dm(**{"b_plus.gnn.GAT": [2023]}), rm, "not distinct years"),
            (dm(**{"b_plus.gnn.GXT": [2020]}), rm, "not a declarable input"),
            (dm(nodes=[]), rm, "not distinct years"),
            (dm(**{"b_plus.hft": [2022, 2022]}), rm, "not distinct years"),
            ({"b_plus.hft": {"years": [2022], "reason": " "}}, rm, "must be"),
            ({"b_plus.hft": {"years": [2022]}}, rm, "must be"),
            ({"b_plus.hft": {"years": [2022], "reason": "x", "extra": 1}}, rm, "must be"),
            (dm(brace=all4), stand_in, "mode run only"),
            (dm(brace_tab=[2020]), rm, r"brace reads brace_tab, declared missing in \[2020\]; declare brace in those years too"),
            (dm(brace=[2019], brace_cpu=[2020], brace_tab=[2020]), rm,                  # brace declared, but not in 2020
             r"brace reads brace_cpu, declared missing in \[2020\]; declare brace in those years too"),
            (dm(brace_cpu=[2020]), rm, "brace_tab links to brace_cpu"),                 # the files' closure first
            (dm(**{"b_plus.gnn.GCN": [2020]}), graph_free, "'b_plus.gnn.GCN' is not read by this run map"),
            (dm(**{"a1g.GAT": [2020]}), graph_free, "'a1g.GAT' is not read by this run map"),
            (dm(part_b_nfa=[2020]), graph_free, "'part_b_nfa' is not read by this run map"),   # part B's graph family
            (dm(extra=[2020]), extra, "'extra' is not read by this run map"),  # a file no family reads
            (dm(**{"b_plus.hft": [2020]}), no_hft, "'b_plus.hft': the run map configures no source"),
        ]
        for declared, base, why in bad:
            with self.assertRaisesRegex(SystemExit, why, msg=str(declared)):
                F.check_declared({**base, "declared_missing": declared})
        good = dm(part_c_hs2=[2021], x8_hs2=[2021], **{"b_plus.gnn.GAT": [2020], "b_plus.hft": [2022]})
        self.assertEqual(F.check_declared({**rm, "declared_missing": good}), DECLARED)
        per_year = dm(**{"a1g.GCN": [2022]}, brace=[2019, 2020], brace_cpu=[2020], brace_tab=[2020])   # a1g and brace per year
        self.assertEqual(F.check_declared({**rm, "declared_missing": per_year}),
                         {"a1g.GCN": [2022], "brace": [2019, 2020], "brace_cpu": [2020], "brace_tab": [2020]})
        all_years = dm(**{"a1g.GCN": all4}, brace=all4, brace_cpu=[2020], brace_tab=[2020])
        self.assertEqual(F.check_declared({**rm, "declared_missing": all_years}),
                         {"a1g.GCN": all4, "brace": all4, "brace_cpu": [2020], "brace_tab": [2020]})
        dmap = json.loads((HERE / "runmap_dev_declared_missing.json").read_text(encoding="utf-8"))
        self.assertEqual(F.check_declared(dmap), DECLARED)
        same = {k: v for k, v in dmap.items() if k not in ("panel", "comment", "declared_missing", "files", "b_plus")}
        self.assertEqual(same, {k: v for k, v in rm.items() if k not in ("panel", "files", "b_plus")})
        moved = sorted(k for k in rm["files"] if rm["files"][k] != dmap["files"][k])
        self.assertEqual(moved, ["part_c_hs2", "x8_hs2"])
        for k in moved:
            self.assertEqual({**dmap["files"][k], "dir": rm["files"][k]["dir"]}, rm["files"][k])
        b_plus = copy.deepcopy(dmap["b_plus"])                  # only GAT's record and HFT's 2021-2022 export moved
        self.assertNotEqual(b_plus["gnn"]["GAT"], rm["b_plus"]["gnn"]["GAT"])
        self.assertNotEqual(b_plus["hft"]["preds"][1], rm["b_plus"]["hft"]["preds"][1])
        b_plus["gnn"]["GAT"], b_plus["hft"]["preds"][1] = rm["b_plus"]["gnn"]["GAT"], rm["b_plus"]["hft"]["preds"][1]
        self.assertEqual(b_plus, rm["b_plus"])
        print(f"\n[declared_missing] {len(bad)} bad declarations refused, each for its own reason; the test run map is "
              f"runmap_dev.json plus {len(good)} declarations, each input read from a scratch copy broken in its year")

    def test_run_map_schema(self):
        maps = ["runmap_dev.json", "runmap_dev_graphfree.json", "runmap_dev_declared_missing.json",
                "runmap_fdic.template.json"]
        for name in maps:
            C.check_runmap_schema(json.loads((HERE / name).read_text(encoding="utf-8")))
        with self.assertRaisesRegex(SystemExit, "placeholders"):       # the template still holds placeholders
            C.load_runmap(HERE / "runmap_fdic.template.json")
        rm = json.loads((HERE / "runmap_fdic.template.json").read_text(encoding="utf-8"))
        self.assertNotIn("declared_missing", rm)
        self.assertEqual(rm["part_b"]["selected_sha256"], AS.SELECTED_SHA256)
        self.assertEqual(rm["brace"]["manifest_sha256"], AS.BRACE_PACKAGE["manifest_sha256"])
        brace_run = "run map brace mode run: dir, manifest"
        breaks = [
            (lambda r: r.update({"unknown_key": 1}), r"\(top level\): missing keys \[\], unknown keys \['unknown_key'\]"),
            (lambda r: r["brace"].pop("tab_file"), brace_run),
            (lambda r: r["brace"].pop("manifest_sha256"), brace_run),
            (lambda r: r["brace"].update({"cpu_file": "no_such_file"}), brace_run),
            (lambda r: r["files"]["comp"]["links"].update({"x": "no_such_file"}),
             "files.comp: links to 'no_such_file', not a file of the run map"),
            (lambda r: r["components"]["TabPFN-hs2"]["o"].update({"file": "x8_hs3"}),
             r"references to files it does not name: \[\('components.TabPFN-hs2.o', 'x8_hs3'\)\]"),
            (lambda r: r.update({"fold_checks": ["brace_cpu", "x8"]}),
             r"references to files it does not name: \[\('fold_checks', 'x8'\)\]"),
            (lambda r: r["components"].pop("Gplain"), r"run map components: \['Gplain'\] differ"),
            (lambda r: r["files"]["part_a"].update({"expects": {}}),
             r"files.part_a: missing keys \[\], unknown keys \['expects'\]"),
            (lambda r: r["brace"].update({"mode": "stand_in"}), "run map brace mode stand_in: weights certified or em"),
            (lambda r: r.pop("a1g"), "a1g is required unless graph_free_only"),
        ]
        for i, (brk, why) in enumerate(breaks):
            r = copy.deepcopy(rm)
            brk(r)
            with self.assertRaisesRegex(SystemExit, why, msg=f"break {i}"):
                C.check_runmap_schema(r)
        print(f"\n[run map] {len(maps)} run maps pass the structure check; {len(breaks)} broken copies of the FDIC "
              "template refused; the template itself refused by load_runmap (placeholders)")

    def test_arms_spec_is_what_the_code_builds(self):
        spec, spec_sha = AS.load()
        self.assertEqual(spec, AS.build())
        self.assertEqual((len(spec["base"]), len(spec["matched"])), (87, 33))
        self.assertEqual(sum(len(m["development_names"]) for m in spec["matched"]), 56)
        self.assertEqual(spec["sets"]["b13"], list(bsr.B))
        self.assertTrue(set(spec["sets"]["b13"]) <= set(spec["sets"]["base"]))
        md = AS.markdown(spec)
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 87 + 33)
        self.assertNotIn("<", md.replace("<br>", ""))
        fixed = {m["name"]: m["fixed"] for m in spec["base"]}
        self.assertEqual(fixed["persistence+R+D100"], "c = 100")
        self.assertEqual(fixed["persistence+R+D*"], "c = 300 (D*)")
        self.assertEqual(fixed["a1g:GAT+R2+D*"], "c = 100 (D*)")
        self.assertEqual(fixed["x13:TabPFN-hs1+U1000"], "U* = U1000")
        with tmpdir() as tmp:                                          # analyze_fdic refuses arms of another spec
            other = Path(tmp) / "arms_spec.json"
            other.write_text(json.dumps({**spec, "about": "another"}), encoding="utf-8")
            arms_file = Path(tmp) / "arms_x.json"                      # a record written against arms_spec.json
            np.savez_compressed(arms_file.with_suffix(".npz"), x=np.zeros(1))
            arms_file.write_text(json.dumps({"arrays_sha256": sha(arms_file.with_suffix(".npz")),
                                             "arms_spec_sha256": spec_sha}), encoding="utf-8")
            with C.patched(AF, "SPEC", other), self.assertRaisesRegex(SystemExit, "another arms_spec"):
                AF.Arms(arms_file)
        print(f"\n[spec] arms_spec.json (sha256 {spec_sha[:12]}) == what the code builds: 87 base arms, 33 matched "
              f"arms under 56 names, B13 within base; {len(rows)} table rows; another spec file refused")

    def test_the_merge_enforces_the_spec(self):
        """arms.check_spec (merge, and run before the years start): the sets, the D* table, part B's selection and
        the brace package's MANIFEST pin must be arms_spec.json's."""
        rm = C.load_runmap(HERE / "runmap_dev.json")
        inputs = C.Inputs()
        sel = F.selected(rm, inputs)
        sel_sha = inputs.sha256(C.resolve(rm["part_b"]["selected"]))
        self.assertEqual(AR.check_spec(rm, sel, sel_sha), AS.load()[1])
        AR.check_spec({**rm, "brace": {"mode": "stand_in", "weights": "em"}}, sel, sel_sha)   # a stand-in has no pin
        other_pin = copy.deepcopy(rm)
        other_pin["brace"]["manifest_sha256"] = "0" * 64
        cases = [(lambda: AR.check_spec(other_pin, sel, sel_sha), "the brace package"),
                 (lambda: AR.check_spec(rm, sel, "0" * 64), "part B's selection")]
        for call, why in cases:
            with self.assertRaisesRegex(SystemExit, why):
                call()
        with C.patched(F, "DEV_D_STAR", {**F.DEV_D_STAR, "v8": {"Prec": "300", "M2r": "300"}}), \
                self.assertRaisesRegex(SystemExit, r"not arms_spec.json's: the D\* table$"):
            AR.check_spec(rm, sel, sel_sha)
        with C.patched(bsr, "B", tuple(bsr.B)[:-1]), \
                self.assertRaisesRegex(SystemExit, "not arms_spec.json's: the comparison sets$"):
            AR.check_spec(rm, sel, sel_sha)
        print(f"\n[spec] the merge's spec check: the dev run map passes; {len(cases) + 2} changed pins refused, each "
              "named")

    def test_arm_inputs_on_the_fdic_template(self):
        """arms_families.arm_inputs (what the merge requires every arm to lack when declared) against a table written
        out here from the FDIC template's files, for every arm of the spec, brace and the report arms."""
        rm = json.loads((HERE / "runmap_fdic.template.json").read_text(encoding="utf-8"))
        spec, _ = AS.load()
        comp = {"SLPT0": set(), "M2_0": {"comp"}, "TR2": {"comp"}, "SLPTr": {"comp"}, "M2r": {"comp"},
                "TabPFN-lag": {"tabpfn_lag", "brace_tab"}, "TabPFN-sl": {"tabpfn_sl", "brace_tab"},
                "TabPFN-hs1": {"part_c_hs1", "brace_tab"}, "TabPFN-hs2": {"part_c_hs2", "x8_hs2"},
                "T2": {"tabpfn_lag", "tabpfn_sl", "brace_tab"}, "SLP0": {"brace_cpu", "nodes", "comp"},
                "SLPr": {"brace_cpu", "nodes", "comp"}, "Gplain": {"part_b_plain", "gplain"}, "TabPFN-hssl": {"brace_tab"}}

        def want_base(name: str, family: str) -> set:
            if family == "b_plus":
                if name in ("persistence", "persistence+R", "support_LR", "P"):
                    return {"nongraph"}
                net = name.split("_")[0].split("+")[0]
                return {"O": {"b_plus.o_fill"}, "TGAR": set(), "HFT": {"b_plus.hft"},
                        "GCN": {"b_plus.gnn.GCN"}, "GAT": {"b_plus.gnn.GAT"}}[net]
            if family == "part_a":
                return set()
            if family == "part_b":
                for prefix, f in (("LGBM+NFA(", "part_b_nfa"), ("LGBM(", "part_b_plain"),
                                  ("TabPFN-sl+", "tabpfn_sl"), ("TabPFN-lag+", "tabpfn_lag")):
                    if name.startswith(prefix):
                        return {f}
            if family == "v8":
                return {"comp"}
            if family in ("part_c", "hs_u"):
                return {"part_c_hs1" if "hs1" in name else "part_c_hs2"}
            if family == "a1g":
                return {f"a1g.{name.split(':')[1].split('+')[0]}"}
            raise AssertionError(name)
        checked = 0
        for m in spec["base"]:
            self.assertEqual(F.arm_inputs(rm, m["name"], m["family"]), want_base(m["name"], m["family"]), m["name"])
            checked += 1
        for m in spec["matched"]:
            label = m["name"].removesuffix("+Wopt10").removesuffix("+BCTS")
            want = set() if label.startswith("A:") else comp[label]
            self.assertEqual(F.arm_inputs(rm, m["name"], "matched"), want, m["name"])
            checked += 1
        self.assertEqual(F.arm_inputs(rm, "brace", "brace"), {"brace"})
        for name in ("v4", "v1", "v2", "v3"):
            self.assertEqual(F.arm_inputs(rm, name, "report"), {"nongraph"})
        checked += 5
        self.assertEqual(checked, 87 + 33 + 5)
        print(f"\n[arm_inputs] {checked} arms of the FDIC template: the declarable inputs each reads, as tabled here")

    def test_reader_families_on_the_fdic_template(self):
        """arms_families.reader_families / last_reader (where a probe stops) against a table written out here from the
        FDIC template; graph-free: no graph input, no part B graph family."""
        rm = json.loads((HERE / "runmap_fdic.template.json").read_text(encoding="utf-8"))
        want = {"nongraph": {"nongraph"}, "comp": {"v8", "matched"}, "gplain": {"matched"},
                "part_b_plain": {"part_b", "matched"}, "part_b_nfa": {"part_b"}, "tabpfn_sl": {"part_b", "matched"},
                "tabpfn_lag": {"part_b", "matched"}, "part_c_hs1": {"part_c", "hs_u", "matched"},
                "part_c_hs2": {"part_c", "hs_u", "matched"}, "x8_hs2": {"matched"}, "brace_cpu": {"brace_run", "matched"},
                "brace_tab": {"brace_run", "matched"}, "b_plus.gnn.GCN": {"graph_evals"}, "b_plus.gnn.GAT": {"graph_evals"},
                "b_plus.hft": {"graph_evals"}, "b_plus.o_fill": {"graph_evals"}, "a1g.HFT": {"a1g"},
                "a1g.GCN": {"a1g"}, "a1g.GAT": {"a1g"}, "nodes": {"matched"}, "brace": {"brace_run"}}
        table = F.reader_families(rm)
        self.assertEqual({k: v for k, v in table.items() if k in F.declarable(rm)}, want)
        self.assertEqual(table["part_a"], {"v8", "matched"})           # not declarable: through comp's link, SLPT0
        last = {k: F.last_reader(rm, k) for k in want}
        self.assertEqual({k for k, v in last.items() if v == "matched"},
                         {"comp", "gplain", "part_b_plain", "tabpfn_sl", "tabpfn_lag", "part_c_hs1", "part_c_hs2",
                          "x8_hs2", "brace_cpu", "brace_tab", "nodes"})
        self.assertEqual({k: v for k, v in last.items() if v != "matched"},
                         {"nongraph": "nongraph", "part_b_nfa": "part_b", "b_plus.gnn.GCN": "graph_evals",
                          "b_plus.gnn.GAT": "graph_evals", "b_plus.hft": "graph_evals", "b_plus.o_fill": "graph_evals",
                          "a1g.HFT": "a1g", "a1g.GCN": "a1g", "a1g.GAT": "a1g", "brace": "brace_run"})
        self.assertIsNone(F.last_reader(rm, "no_such_input"))
        gf = json.loads((HERE / "runmap_dev_graphfree.json").read_text(encoding="utf-8"))
        gf_table = F.reader_families(gf)
        self.assertFalse({k for k in gf_table if k.startswith(("b_plus.", "a1g."))} | ({"part_b_nfa"} & set(gf_table)))
        print(f"\n[readers] {len(want)} declarable inputs of the FDIC template: the families that read each and the last "
              "one (where its probe stops), as tabled here; the graph-free map reads no graph input")


class TestGuards(unittest.TestCase):
    def test_every_arms_command_needs_four_threads(self):
        saved = {v: os.environ.get(v) for v in AR.THREAD_VARIABLES}
        refused = 0
        try:
            for cmd in (["run", "x.json", "--out", "o", "--work", "w"], ["year", "x.json", "--year", "2019",
                                                                         "--work", "w"],
                        ["merge", "x.json", "--out", "o", "--work", "w"]):
                for bad in ("8", None):
                    for v in AR.THREAD_VARIABLES:
                        os.environ[v] = "4"
                    if bad is None:
                        os.environ.pop("MKL_NUM_THREADS")
                    else:
                        os.environ["OMP_NUM_THREADS"] = bad
                    with self.assertRaisesRegex(SystemExit, "to 4 before arms.py"):
                        AR.main(cmd)
                    refused += 1
        finally:
            for v, x in saved.items():
                if x is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = x
        print(f"\n[threads] {refused} arms.py commands refused with a thread variable not 4 (before any file is read)")

    def test_module_lock(self):
        """fdic_common.module_hashes: a module file changed on disk after the process first hashed it stops it."""
        with tmpdir() as tmp:
            root = Path(tmp).resolve()
            probe = root / "fdic_lock_probe.py"
            probe.write_text("X = 1\n", encoding="utf-8")
            sys.path.insert(0, str(root))
            try:
                importlib.import_module("fdic_lock_probe")
                with C.patched(C, "ROOT", root):
                    first = C.module_hashes()
                    self.assertEqual(first["fdic_lock_probe.py"], sha(probe))
                    self.assertEqual(C.module_hashes(), first)
                    probe.write_text("X = 2\n", encoding="utf-8")
                    with self.assertRaisesRegex(SystemExit, "fdic_lock_probe.py changed on disk while this process"):
                        C.module_hashes()
            finally:
                sys.path.remove(str(root))
                sys.modules.pop("fdic_lock_probe", None)
                C._FIRST_SEEN.pop("fdic_lock_probe.py", None)
        print("\n[module lock] a module rewritten after its first hash stops module_hashes")

    def test_merge_refuses_other_code_environment_or_inputs(self):
        """arms.check_parts: every year worker ran the merge's code in its environment, and read the same file where
        two read one."""
        modules, env = {"fdic_eval/arms.py": "1" * 64}, {"python": "3.13.0", "threads": {"OMP_NUM_THREADS": "4"}}
        good = [{"year": y, "modules": dict(modules), "environment": copy.deepcopy(env),
                 "inputs": {"shared.json": "a" * 64, f"only_{y}.npz": "b" * 64}} for y in (2019, 2020)]
        self.assertEqual(AR.check_parts(good, modules, env),
                         {"shared.json": "a" * 64, "only_2019.npz": "b" * 64, "only_2020.npz": "b" * 64})
        cases = [("modules", {"fdic_eval/arms.py": "2" * 64}, r"year 2020 ran other code: \['fdic_eval/arms.py'\]"),
                 ("environment", {**env, "threads": {"OMP_NUM_THREADS": "8"}},
                  r"year 2020 ran in another environment: \['threads'\]"),
                 ("inputs", {"shared.json": "c" * 64}, "shared.json: year 2020 read cccccccccccc, another year read "
                                                       "aaaaaaaaaaaa")]
        for field, value, why in cases:
            parts = copy.deepcopy(good)
            parts[1][field] = value
            with self.assertRaisesRegex(SystemExit, why):
                AR.check_parts(parts, modules, env)
        print(f"\n[merge] {len(cases)} year files refused (other code, another environment, another file under the "
              "same name); the consistent pair passes")

    def test_declared_file_is_never_read(self):
        """Year.file: a (file, year) declared missing is never read (a family that did not check is a code fault)."""
        dm = C.load_runmap(HERE / "runmap_dev_declared_missing.json")
        Y = F.Year(dm, 2021, C.Inputs())
        try:
            for name in ("part_c_hs2", "x8_hs2"):
                with self.assertRaisesRegex(C.CodeFault, f"{name} 2021: declared missing, yet read"):
                    Y.file(name)
            self.assertEqual(Y.file("part_c_hs2", 2020).year, 2020)
        finally:
            for yf in Y.files.values():
                yf.close()
        print("\n[declared] 2 declared (file, 2021) never opened (CodeFault); the same file of 2020 opens")

    def test_probe_rules(self):
        """declared_evidence with made-up probes: each declaration is probed on its year alone with only itself
        withdrawn, up to its last reader family; a failure in a family that reads it is recorded with its site; a
        failure elsewhere, a run-through (read or not) and a code fault stop the run; a1g and brace are declared per
        year: the failing year is recorded, a year that runs through is refused."""
        dm = C.load_runmap(HERE / "runmap_dev_declared_missing.json")
        declared = F.check_declared(dm)
        calls = []

        def failing(family, make=lambda: SystemExit("made-up failure")):
            def probe(trial, year, until):
                calls.append((year, trial["years"], sorted(trial["declared_missing"]),
                              sorted(v["years"] == [year] for v in trial["declared_missing"].values()), until))
                e = make()
                if family is not None:
                    e.add_note(F.FAMILY_NOTE + family)
                raise e
            return probe

        def through(read):
            def probe(trial, year, until):
                calls.append((year, trial["years"], sorted(trial["declared_missing"]),
                              sorted(v["years"] == [year] for v in trial["declared_missing"].values()), until))
                inputs = C.Inputs()
                for p in read:
                    inputs.sha[C.Inputs.name(p)] = "0" * 64
                return inputs
            return probe
        ev = F.declared_evidence(dm, declared, 2021, probe=failing("part_c"))
        # part C hs2 probed once on 2021 alone up to fam_matched, x8_hs2's declaration kept; x8_hs2 (linked) exempt
        self.assertEqual(calls, [(2021, [2021], ["x8_hs2"], [True], "matched")])
        self.assertEqual(sorted(ev), ["part_c_hs2", "x8_hs2"])
        self.assertEqual(ev["part_c_hs2"]["probe"], "fails without the declaration: SystemExit: made-up failure")
        self.assertEqual((ev["part_c_hs2"]["probe_failed_at"]["family"], ev["part_c_hs2"]["probe_until"]),
                         ("part_c", "matched"))
        self.assertEqual(ev["x8_hs2"], {"reason": dm["declared_missing"]["x8_hs2"]["reason"],
                                        "paths": ev["x8_hs2"]["paths"],
                                        "probe": "not probed: its record's query_run_arrays_sha256 names part_c_hs2, "
                                                 "declared missing in 2021"})
        for name in ("part_c_hs2", "x8_hs2"):
            self.assertEqual(set(ev[name]["paths"].values()), {None})             # the copies lack 2021
            self.assertEqual(ev[name]["reason"], dm["declared_missing"][name]["reason"])
        ev = F.declared_evidence(dm, declared, 2021, probe=failing("hs_u", lambda: RuntimeError("did not converge")))
        self.assertEqual(ev["part_c_hs2"]["probe"], "fails without the declaration: RuntimeError: did not converge")
        refused = [
            (failing("part_b"), SystemExit, "fails without the declaration, but in part_b, which does not read "
                                            "part_c_hs2: SystemExit: made-up failure"),
            (failing(None), SystemExit, r"but in no family \(before the families\), which does not read part_c_hs2"),
            (through([]), SystemExit, "part_c_hs2 2021: not read in 2021 with the year's other declarations"),
            (through(F.declared_paths(dm, "part_c_hs2", 2021)), SystemExit,
             "part_c_hs2 2021: the year runs through with part_c_hs2 read"),
            (failing("part_c", lambda: TypeError("a fault of the code")), TypeError, "a fault of the code"),
            (failing("part_c", lambda: C.CodeFault("a guard tripped")), C.CodeFault, "a guard tripped"),
        ]
        for probe, exc, why in refused:
            with self.assertRaisesRegex(exc, why):
                F.declared_evidence(dm, declared, 2021, probe=probe)
        # a1g and brace per year: declared for two years, the probe fails in one and runs through in the other
        rm = C.load_runmap(HERE / "runmap_dev.json")
        a1g = {**rm, "declared_missing": {"a1g.GCN": {"years": [2020, 2021], "reason": "x"}}}
        d = F.check_declared(a1g)
        calls.clear()
        ev = F.declared_evidence(a1g, d, 2021, probe=failing("a1g"))
        self.assertEqual((calls, ev["a1g.GCN"]["probe_failed_at"]["family"]), ([(2021, [2021], [], [], "a1g")], "a1g"))
        with self.assertRaisesRegex(SystemExit, "a1g.GCN 2020: the year runs through with a1g.GCN read"):
            F.declared_evidence(a1g, d, 2020, probe=through(F.declared_paths(a1g, "a1g.GCN", 2020)))
        brace = {**rm, "declared_missing": {"brace": {"years": [2021], "reason": "x"}}}
        calls.clear()
        ev = F.declared_evidence(brace, F.check_declared(brace), 2021, probe=failing("brace_run"))
        self.assertEqual((calls, sorted(ev)), ([(2021, [2021], [], [], "brace_run")], ["brace"]))
        # brace with its stage-1a / 1b files in 2020: brace and brace_tab exempt (they read brace_cpu); brace_cpu probed up to
        # fam_matched (its fold check), brace alone in 2019
        rm9 = {**rm, "declared_missing": {"brace": {"years": [2019, 2020], "reason": "x"},
                                          "brace_cpu": {"years": [2020], "reason": "x"},
                                          "brace_tab": {"years": [2020], "reason": "x"}}}
        calls.clear()
        ebrace = F.declared_evidence(rm9, F.check_declared(rm9), 2020, probe=failing("brace_run"))
        self.assertEqual(calls, [(2020, [2020], ["brace", "brace_tab"], [True, True], "matched")])
        self.assertTrue(ebrace["brace"]["probe"].startswith("not probed: brace reads brace_cpu"))
        self.assertTrue(ebrace["brace_tab"]["probe"].startswith("not probed: its record's cpu_arrays_sha256 names brace_cpu"))
        calls.clear()
        self.assertEqual(sorted(F.declared_evidence(rm9, F.check_declared(rm9), 2019, probe=failing("brace_run"))),
                         ["brace"])
        self.assertEqual(calls, [(2019, [2019], [], [], "brace_run")])
        print(f"\n[probe] made-up probes: failures in a reader family recorded (site, until); {len(refused)} other "
              "outcomes stop the run (a failure outside the readers, before the families, a run-through with and "
              "without a read, a code fault, a CodeFault); a1g and brace per year")

    def test_the_real_probe(self):
        """declared_evidence on runmap_dev_declared_missing.json's broken copies, with the real probe: GAT's 2020
        cells absent (fails in fam_graph_evals, which runs alone after the non-graph family), HFT's 2021-2022 export
        manifest changed (fails in fam_hft)."""
        dm = C.load_runmap(HERE / "runmap_dev_declared_missing.json")
        declared = F.check_declared(dm)
        got = {}
        for year, key, text, at in ((2020, "b_plus.gnn.GAT", "2020: not the year's 36 episodes",
                                     "arms_families.py:fam_graph_evals:"),
                                    (2022, "b_plus.hft", "HFT 2022: 0 exports hold its predictions",
                                     "arms_families.py:fam_hft:")):
            ev = F.declared_evidence(dm, declared, year)
            self.assertEqual(sorted(ev), [key])
            e = ev[key]
            self.assertTrue(all(v is not None for v in e["paths"].values()))
            self.assertTrue(e["probe"].startswith("fails without the declaration: SystemExit: "), e["probe"])
            self.assertIn(text, e["probe"])
            self.assertEqual((e["probe_failed_at"]["family"], e["probe_until"]), ("graph_evals", "graph_evals"))
            self.assertTrue(e["probe_failed_at"]["at"].startswith(at), e["probe_failed_at"])
            got[key] = e["probe_failed_at"]["at"]
        print(f"\n[probe] the real probe up to fam_graph_evals: GAT 2020 and HFT 2022 fail where their copies are "
              f"broken ({got})")

    def test_run_year_families(self):
        """run_year: `until` stops after that family (and must be one); an exception raised in a family carries its
        name; a read reader_families does not give the family is a CodeFault."""
        rm = C.load_runmap(HERE / "runmap_dev.json")
        with self.assertRaisesRegex(C.CodeFault, "run_year: no family 'nope'"):
            F.run_year(rm, 2019, C.Inputs(), (), until="nope")
        Y, out, kept = F.run_year(rm, 2019, C.Inputs(), (), until="nongraph")
        self.assertEqual(set(out.arms), {"persistence", "persistence+R", "support_LR", "P", "v4", "v1", "v2", "v3"})
        self.assertEqual({k: sorted(v, key=str) for k, v in Y.reads.items()},
                         {"part_a": [None], "nongraph": ["nongraph"]})
        table = F.reader_families(rm)
        partial = {k: v for k, v in table.items() if k != "nongraph"}
        with C.patched(F, "reader_families", lambda run_map: partial), \
                self.assertRaisesRegex(C.CodeFault, r"^nongraph: read in the family nongraph, which reader_families "
                                                    r"does not give it \(its readers: \[\]\)"):
            F.run_year(rm, 2019, C.Inputs(), (), until="nongraph")
        site = None
        with tmpdir() as tmp:
            broken = copy.deepcopy(rm)
            broken["files"]["nongraph"]["dir"] = tmp                       # no files there
            try:                                    # (assertRaises would drop the traceback failure_site reads)
                F.run_year(broken, 2019, C.Inputs(), (), until="nongraph")
            except FileNotFoundError as e:
                site = F.failure_site(e)
        self.assertIsNotNone(site, "a missing file must stop the family")
        self.assertEqual(site["family"], "nongraph")
        self.assertTrue(site["at"].startswith("fdic_common.py:sha256_file:"), site)
        print(f"\n[run_year] until=nongraph: {len(out.arms)} arms, reads {sorted(Y.reads)}; a missing table entry is "
              f"a CodeFault; a failure carries its family ({site})")

    def test_tgar_consistency_checks(self):
        """The TGAR evaluation (eval_tgar npz) and the TGAR export (ids, a1g's positive control) must be the ones part
        A read (its record's eval_tgar_sha256, tgar.sha256): another pin, or none, stops each check."""
        rm = C.load_runmap(HERE / "runmap_dev.json")
        Y = F.Year(rm, 2019, C.Inputs())
        try:
            rec = Y.part_a.rec
            ids_path = C.resolve(rm["ids"]["npz"])
            F.check_tgar_export(Y, ids_path, "ids")                          # the true pins pass
            ids = C.load_ids(rm["ids"], C.Inputs())
            good_eval, good_export = rec["eval_tgar_sha256"], rec["tgar"]["sha256"]
            checks = 0
            for bad_eval in ("0" * 64, None):
                rec["eval_tgar_sha256"] = bad_eval
                with self.assertRaisesRegex(SystemExit, "eval_tgar.npz: not the TGAR evaluation part A read"):
                    F.fam_graph_evals(Y, F.Store())
                checks += 1
            rec["eval_tgar_sha256"] = good_eval
            for bad_export in ("0" * 64, None):
                rec["tgar"]["sha256"] = bad_export
                with self.assertRaisesRegex(SystemExit, "^ids .*: not the TGAR export part A read"):
                    F.check_tgar_export(Y, ids_path, "ids")
                with self.assertRaisesRegex(SystemExit, "^a1g tgar_export .*: not the TGAR export part A read"):
                    F.fam_a1g(Y, F.Store(), ids)
                checks += 2
            rec["tgar"]["sha256"] = good_export
        finally:
            for yf in Y.files.values():
                yf.close()
        print(f"\n[TGAR] {checks} wrong or absent pins refused (the evaluation's npz, the export for the bank order "
              "and for a1g); the true pins pass")

    def test_run_and_merge_call_their_checks(self):
        """cmd_run checks the spec before any year starts; cmd_merge checks the year files (check_parts), then the spec
        (check_spec): a sentinel raised from each stops the command there."""
        class Called(Exception):
            pass

        def sentinel(*args, **kwargs):
            raise Called()
        runmap = HERE / "runmap_dev.json"
        rm = C.load_runmap(runmap)
        with tmpdir() as tmp:
            tmp = Path(tmp)
            args = argparse.Namespace(runmap=runmap, out=tmp / "out", work=tmp / "work", jobs=1, reuse=False)
            with C.patched(AR, "check_spec", sentinel), self.assertRaises(Called):
                AR.cmd_run(args)
            self.assertFalse((tmp / "work").exists())                     # no year started
            (tmp / "work").mkdir()
            for y in rm["years"]:
                AR.year_file(tmp / "work", y).write_bytes(pickle.dumps({"year": y, "runmap_sha256": rm["_sha256"]}))
            with C.patched(AR, "check_parts", sentinel), self.assertRaises(Called):
                AR.cmd_merge(args)
            with C.patched(AR, "check_parts", lambda parts, modules, env: {}), \
                    C.patched(AR, "check_spec", sentinel), self.assertRaises(Called):
                AR.cmd_merge(args)
            self.assertFalse((tmp / "out").exists())
        print("\n[commands] cmd_run calls check_spec before the years; cmd_merge calls check_parts, then check_spec")

    def test_hft_unusable_predictions_keep_the_record_values(self):
        """fam_hft: an HFTCRNet (year, arm) the export's manifest marks unusable keeps the eval record's Macro-F1 and
        accuracy without predictions; the merge's completeness lists it as predictions_unusable."""
        rm = C.load_runmap(HERE / "runmap_dev.json")
        with tmpdir() as tmp:
            src = C.resolve(rm["b_plus"]["hft"]["preds"][0])
            copy_npz = Path(tmp) / src.name
            shutil.copyfile(src, copy_npz)
            manifest = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["unusable_year_arm"], [])
            manifest["unusable_year_arm"] = [["2019", "HFT_last"]]
            copy_npz.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
            rm["b_plus"]["hft"]["preds"] = [str(copy_npz), rm["b_plus"]["hft"]["preds"][1]]
            results = {}
            for label, run_map in (("marked", rm), ("original", C.load_runmap(HERE / "runmap_dev.json"))):
                Y = F.Year(run_map, 2019, C.Inputs())
                out = F.Store()
                F.fam_hft(Y, out)
                results[label] = (out, dict(Y.tally["graph"]))
                for yf in Y.files.values():
                    yf.close()
        marked, original = results["marked"][0], results["original"][0]
        keys = C.episodes_of([2019])
        for k in keys:
            self.assertIsNone(marked.arms["HFT_last"][k][0])
            self.assertEqual(marked.arms["HFT_last"][k][1:], original.arms["HFT_last"][k][1:])
            for arm in HFT_ARMS[1:]:
                self.assertTrue(np.array_equal(marked.arms[arm][k][0], original.arms[arm][k][0]))
        self.assertEqual(results["marked"][1]["HFT_predictions_unusable_HFT_last"], 36)
        expected = {n: {"graph": True} for n in HFT_ARMS}
        state = AR.completeness(dict(marked.arms), expected, keys, [2019])
        self.assertEqual(state["HFT_last"]["predictions_unusable"], [C.ep_key(*k) for k in keys])
        self.assertEqual(state["HFT_last"]["missing"], [])
        self.assertEqual(state["HFT+R1"]["predictions_unusable"], [])
        print(f"\n[HFT] (2019, HFT_last) marked unusable: {len(keys)} episodes keep the eval record's values without "
              "predictions (predictions_unusable), the other three arms unchanged")


class TestBootstrapEngine(unittest.TestCase):
    def test_f1_from_conf_equals_macro_f1_rows(self):
        rng = np.random.default_rng(7)
        compared = 0
        for n, a in ((50, 7), (400, 25), (1000, 3)):
            truth = rng.integers(0, 4, size=n)
            truth[truth == 3] = 2                                      # a class absent from the labels
            preds = rng.integers(0, 4, size=(a, n))
            preds[0] = 1                                               # a row predicting one class only
            codes = (truth[None, :] * 4 + preds).astype(np.int64) + 16 * np.arange(a)[:, None]
            conf = np.bincount(codes.ravel(), minlength=16 * a).reshape(a, 4, 4)
            mine, ref = AF.f1_from_conf(conf), BS.macro_f1_rows(truth, preds)
            self.assertTrue(np.array_equal(mine, ref))
            compared += a
        print(f"\n[f1] {compared} rows: f1_from_conf == bootstrap_strength.macro_f1_rows bitwise")

    def test_block_multiplicities_equal_resampled_rows(self):
        rng = np.random.default_rng(11)
        n, a, r = 700, 40, 25
        truth = rng.integers(0, 4, size=n)
        preds = rng.integers(0, 4, size=(a, n)).astype(np.int8)
        preds[5] = preds[3]                                            # duplicate rows share one computation
        block = AF.Block(truth, preds)
        self.assertLess(len(block.uniq), a)
        w = np.empty((n, r), np.float32)
        idxs = []
        for j in range(r):
            idx = rng.integers(0, n, size=n)
            idxs.append(idx)
            w[:, j] = np.bincount(idx, minlength=n)
        fast = block.f1(w)
        for j, idx in enumerate(idxs):
            ref = BS.macro_f1_rows(truth[idx], preds[:, idx].astype(np.int64))
            self.assertTrue(np.array_equal(fast[:, j], ref))
        print(f"\n[block] {a} rows x {r} resamples: multiplicity counts == macro_f1_rows on the resample, bitwise")

    def test_bootstrap_same_seed_twice_identical(self):
        arms = FakeArms([2019, 2020], ["v", "a", "b", "o"], seed=3, n=250, shared=("o",))
        runs = [AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b", "o"]}, [2019, 2020], resamples=60, seed=123)
                for _ in range(2)]
        self.assertEqual(runs[0]["years"], runs[1]["years"])
        self.assertEqual(runs[0]["checked_against_bootstrap_strength"], 2 * AF.CHECKED_RESAMPLES)
        other = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b", "o"]}, [2019, 2020], resamples=60, seed=124)
        self.assertNotEqual(runs[0]["years"], other["years"])
        print(f"\n[bootstrap] {len(arms.keys)} episodes, rows {runs[0]['rows']}, 60 resamples x 2 years: two runs "
              f"identical; {runs[0]['checked_against_bootstrap_strength']} resamples checked against "
              "bootstrap_strength.year_statistic")

    def test_year_statistic_matches_bootstrap_strength_unresampled(self):
        arms = FakeArms([2021], ["v", "a", "b", "o"], seed=5, n=200, shared=("o",))
        r = AF.bootstrap(arms, {"brace": "v"}, {"set": ["a", "b", "o"]}, [2021], resamples=5, seed=9)
        rows = [("v", rs) for rs in C.MODEL_SEEDS] + [(n, rs) for n in ("a", "b") for rs in C.MODEL_SEEDS] + \
            [("o", None)]
        point = {}
        for t in C.quarters_of(2021):
            for s in C.SUPPORT_SEEDS:
                preds = np.stack([arms.pred(n, t, 0 if rs is None else rs, s) for n, rs in rows]).astype(np.int64)
                point[(t, s)] = dict(zip(rows, BS.macro_f1_rows(arms.truth(t, s), preds)))
        ref = BS.year_statistic(point, 2021, "v", set(rows[3:]))
        got = r["years"]["2021"]["brace"]["set"]
        self.assertEqual((got["mean_d"], got["cells_positive"]), ref)
        print(f"\n[year_statistic] unresampled mean d {got['mean_d']:.6f} ({got['cells_positive']}/9) == "
              "bootstrap_strength.year_statistic")


def dev_arms(name: str = "arms_dev.json") -> AF.Arms:
    path = DEV_ARMS.with_name(name)
    if not path.exists():
        raise AssertionError(f"{path} is missing: run arms.py on its run map first")
    return AF.Arms(path)


class TestDevelopment(unittest.TestCase):
    """On the development panel's arms (acceptance A, B, C, D, the always-false self-check, the graph-free and the
    declared-missing runs)."""

    @classmethod
    def setUpClass(cls):
        import positive_control as PC
        cls.PC = PC
        cls.arms = dev_arms()
        cls.dev = PC.development()

    def test_a_every_episode_equals_the_development_dict(self):
        r = self.PC.check_a(self.arms, self.dev)
        for what, v in r["compared_equal"].items():
            print(f"\n[A] {what}: compared {v['compared']}, equal {v['equal']}, max abs diff {v['max_abs_diff']}",
                  end="")
            self.assertEqual(v["compared"], v["equal"], r["first_differences"][:5])
            self.assertEqual(v["max_abs_diff"], 0.0)
            self.assertGreater(v["compared"], 0)
        print()
        self.assertEqual(r["base_arms"], 87)
        self.assertEqual(r["matched_names"], 56)
        self.assertEqual(r["matched_distinct_arms"], 33)
        self.assertEqual(r["compared_equal"]["base_mf1"]["compared"], 87 * 144)
        self.assertEqual(r["compared_equal"]["matched_mf1"]["compared"], 56 * 144)
        self.assertEqual(r["compared_equal"]["stand_in_mf1_acc"]["compared"], 2 * 144)
        self.assertTrue(r["base_names_equal_in_order"])
        self.assertTrue(r["matched_names_covered_equal_to_development"])
        self.assertTrue(r["passed"])

    def test_b_readings_reproduce_x17(self):
        r = self.PC.check_b(self.arms, self.dev)
        for label in ("brace_x25", "brace_em"):
            for set_label in ("base", "base+matched"):
                e = r[label][set_label]
                n = sum(v["equal_every_field"] for v in e["vs_development_criterion"].values())
                print(f"\n[B] {label} vs {set_label}: {n}/4 years equal to analyze_step4a.criterion on the "
                      f"development dict; short {e['short']}", end="")
                self.assertEqual(n, 4)
        print()
        self.assertEqual(r["brace_x25"]["base"]["task_readings_equal"], 4)
        self.assertEqual(r["brace_x25"]["base+matched"]["task_readings_equal"], 4)
        self.assertEqual(r["brace_em"]["base"]["x17_pick_readings_equal"], 4)
        self.assertEqual(r["brace_em"]["base+matched"]["x17_pick_readings_equal"], 4)
        self.assertEqual(r["brace_em"]["x17_pick_sign_test_equal"], 4)
        self.assertEqual(r["brace_x25"]["sign_test_equal_to_development_dict"], 4)
        self.assertTrue(r["passed"])

    def test_c_bootstrap_reproduces_the_record(self):
        r = self.PC.check_c(self.arms)
        print(f"\n[C] {r['values_compared']} recorded values compared, {r['values_equal']} equal; two runs "
              f"bit-identical: {r['two_runs_bit_identical']}; rows by year {r['rows_by_year']}")
        self.assertEqual(r["values_compared"], 4 * 3 * 5)
        self.assertEqual(r["values_compared"], r["values_equal"])
        self.assertTrue(r["two_runs_bit_identical"])
        self.assertTrue(r["passed"])

    def test_d_brace_run_reproduces_its_registered_reading(self):
        r = self.PC.check_d(self.arms, self.dev)
        e = r["episodes"]
        print(f"\n[D] brace run: {e['compared']} episodes, equal {e['equal']}, max abs diff {e['max_abs_diff']}", end="")
        self.assertEqual(e["compared"], 144)
        self.assertEqual(e["equal"], {"mf1": 144, "acc": 144, "pred": 144, "pred_sha256": 144})
        self.assertEqual(e["max_abs_diff"], {"mf1": 0.0, "acc": 0.0})
        for label in ("base", "base+matched"):
            x = r[label]
            print(f"\n[D] vs {label}: short {[v[0] for v in x['short_equal'].values()]}; cells d (4 places) equal "
                  f"{[c['d_rounded_equal'] for c in x['cells'].values()]}/9; strongest same arm "
                  f"{[c['strongest_same_arm'] for c in x['cells'].values()]}, tied "
                  f"{[len(c['strongest_tied']) for c in x['cells'].values()]}", end="")
            self.assertTrue(all(v[2] for v in x["short_equal"].values()))
            self.assertTrue(all(x["unrounded_equal"].values()))
            for c in x["cells"].values():
                self.assertEqual(c["d_rounded_equal"], 9)
                self.assertEqual(c["differs"], [])
                self.assertEqual(c["strongest_same_arm"] + len(c["strongest_tied"]), 9)
        print()
        self.assertTrue(all(r["sign_test_equal"].values()))
        self.assertTrue(all(v["equal"] for v in r["yearly"].values()))
        self.assertTrue(r["diff_vs_x25"]["equal"] and r["diff_vs_x23"]["equal"])
        self.assertEqual(r["diff_vs_x25"]["mine"]["episodes_changed"], 48)
        self.assertTrue(r["passed"])

    def test_always_false_self_check(self):
        """brace replaced by the strongest base arm (per year and over all years): SUPERIOR must not hold."""
        arms, years = self.arms, self.arms.years
        base = arms.sets["base"]
        checked = 0
        for y in years:
            ks = [k for k in arms.keys if int(k[0][:4]) == y]
            strongest = max(base, key=lambda a: float(np.mean([arms.mf1[a][k] for k in ks])))
            for set_label, members in (("base", base), ("base+matched", base + arms.sets["matched"])):
                r = AF.reading(arms, strongest, members, [y])[str(y)]
                self.assertFalse(r["SUPERIOR"], (y, strongest, set_label))
                self.assertLessEqual(max(r["d_by_cell"].values()), 0.0)
                checked += 1
        out = AF.analyze(arms, max(base, key=lambda a: float(np.mean(list(arms.mf1[a].values())))), resamples=None)
        self.assertIs(out["primary_base_superior_every_year"], False)
        self.assertEqual(out["base_superior_years"], 0)
        self.assertNotEqual(out["branch"], "A")
        print(f"\n[self-check] {checked} (year, set) readings with the strongest base arm as brace: none SUPERIOR; "
              f"branch {out['branch']}; {len(arms.keys)} episodes, {len(base)} base arms")

    def test_brace_run_family_on_a_stage2_record(self):
        """arms_families.fam_brace_run on a stage-2 record + arrays written here from the run's 2019 predictions, with a
        stage-1a file (part A's episodes), a stage-1b file and a package manifest: re-scored equal to the record; a
        changed prediction, other stage-1 arrays, a smoke record, a missing hash, another package's manifest or a
        manifest file other than the pinned one must stop it."""
        arms = self.arms
        rm = C.load_runmap(HERE / "runmap_dev.json")
        keys = [k for k in arms.keys if k[0].startswith("2019")]
        with tmpdir() as tmp:
            tmp = Path(tmp)
            manifest_file = tmp / "MANIFEST.sha256"
            manifest_file.write_text(f"{'a' * 64}  run_brace.py\n{'b' * 64}  ./brace_stack.py\n", encoding="utf-8")
            manifest = {"run_brace.py": "a" * 64, "brace_stack.py": "b" * 64}

            def write(stem, arrays, rec):
                np.savez_compressed(tmp / f"{stem}_arrays.npz", **arrays)
                rec["arrays_sha256"] = sha(tmp / f"{stem}_arrays.npz")
                (tmp / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")
                return rec["arrays_sha256"]
            with np.load(C.resolve(rm["files"]["part_a"]["dir"]) / "step4a_2019_arrays.npz") as part_a:
                cpu = {}
                for t in C.quarters_of(2019):
                    truth_all = part_a[f"truth__{t}"].astype(np.int64)
                    for s in C.SUPPORT_SEEDS:
                        cpu[f"support__{t}__{s}"] = part_a[f"support__{t}__{s}"]
                        cpu[f"query__{t}__{s}"] = part_a[f"query__{t}__{s}"]
                        cpu[f"truthq__{t}__{s}"] = truth_all[part_a[f"query__{t}__{s}"]]
            def stage1(cpu_arrays, cpu_extra=None, tab_extra=None) -> dict:
                """Stage 1a and 1b files (record fields overridden by the extras); the stage-2 inputs entry that
                names them."""
                cpu_sha = write("cpu_2019", cpu_arrays, {"year": 2019, "stage": "cpu", "manifest": manifest,
                                                         **(cpu_extra or {})})
                tab_sha = write("tabpfn_2019", {"x": np.arange(3)}, {"year": 2019, "stage": "tabpfn",
                                                                     "cpu_arrays_sha256": cpu_sha,
                                                                     "manifest": manifest, **(tab_extra or {})})
                return {"cpu": cpu_sha, "tabpfn": tab_sha, "data_dir": "x"}
            preds = {f"pred__{C.ep_key(*k)}": arms.pred("brace", *k) for k in keys}
            episodes = {C.ep_key(*k): {"mf1": arms.mf1["brace"][k], "acc": arms.acc["brace"][k],
                                       "pred_sha256": C.pred_sha256(arms.pred("brace", *k))} for k in keys}
            rec = {"stage": "stack", "mode": "frozen", "smoke": False, "years": [2019, 2020, 2021, 2022],
                   "inputs": {"2019": stage1(cpu)}, "episodes": episodes, "manifest": manifest}
            rm["files"]["brace_cpu"] = {"dir": str(tmp), "stem": "cpu_{y}"}
            rm["files"]["brace_tab"] = {"dir": str(tmp), "stem": "tabpfn_{y}", "links": {"cpu_arrays_sha256": "brace_cpu"}}
            rm["brace"] = {"mode": "run", "dir": str(tmp), "stem": "brace_frozen", "cpu_file": "brace_cpu",
                        "tab_file": "brace_tab", "manifest": str(manifest_file), "manifest_sha256": sha(manifest_file)}
            C.check_runmap_schema({k: v for k, v in rm.items() if not k.startswith("_")})
            write("brace_frozen", preds, copy.deepcopy(rec))
            opened = []

            def run(run_map=rm) -> F.Store:
                Y = F.Year(run_map, 2019, C.Inputs())
                opened.append(Y)
                out = F.Store()
                F.fam_brace_run(Y, out)
                return out
            out = run()
            self.assertEqual(len(out.arms["brace"]), 36)
            for k in keys:
                self.assertEqual(out.arms["brace"][k][1:], (arms.mf1["brace"][k], arms.acc["brace"][k]))
                self.assertTrue(np.array_equal(out.arms["brace"][k][0], arms.pred("brace", *k)))
            self.assertEqual(opened[0].tally["episodes_checked"]["brace_cpu"], 12)
            self.assertEqual(opened[0].tally["brace"]["prediction_sha256_vs_record"], 36)
            self.assertEqual(opened[0].tally["brace"]["manifests_checked"], 3)
            k0 = f"pred__{C.ep_key(*keys[0])}"
            changed = dict(preds)
            changed[k0] = changed[k0].copy()
            changed[k0][:25] = (changed[k0][:25] + 1) % 4
            other_inputs = copy.deepcopy(rec)
            other_inputs["inputs"]["2019"]["tabpfn"] = "0" * 64
            smoke = {**copy.deepcopy(rec), "smoke": True}
            no_hash = copy.deepcopy(rec)
            del no_hash["episodes"][C.ep_key(*keys[0])]["pred_sha256"]
            no_inputs = {k: v for k, v in copy.deepcopy(rec).items() if k != "inputs"}
            other_package = {**copy.deepcopy(rec), "manifest": {**manifest, "run_brace.py": "c" * 64}}
            compat = {**copy.deepcopy(rec), "mode": "compat"}
            not_stack = {**copy.deepcopy(rec), "stage": "cpu"}
            three_years = {**copy.deepcopy(rec), "years": [2019, 2020, 2021]}
            bad = [(changed, rec, "re-scored"), (preds, other_inputs, "other stage-1a / 1b arrays"),
                   (preds, smoke, "not a real frozen stage-2 run"), (preds, compat, "not a real frozen stage-2 run"),
                   (preds, not_stack, "not a real frozen stage-2 run"),
                   (preds, three_years, "not a real frozen stage-2 run"),
                   (preds, no_hash, "not the predictions its record hashed"),
                   (preds, no_inputs, "names no inputs"),
                   (preds, other_package, "^brace_frozen 2019: written by another package")]
            for arrays, record, why in bad:
                write("brace_frozen", arrays, copy.deepcopy(record))
                with self.assertRaisesRegex(SystemExit, why):
                    run()
            # stage 1a / 1b that are not the run's: other episodes than part A's, another package, another stage, a
            # stage 1b that read other stage-1a arrays
            other_query = dict(cpu)
            other_query["query__2019Q2__44"] = other_query["query__2019Q2__44"][::-1].copy()
            other_support = dict(cpu)
            other_support["support__2019Q3__45"] = other_support["support__2019Q3__45"][::-1].copy()
            other_truth = dict(cpu)
            other_truth["truthq__2019Q4__43"] = (other_truth["truthq__2019Q4__43"] + 1) % 4
            stage1_bad = [((other_query,), "the query is not part A's"),
                          ((other_support,), "the support is not part A's"),
                          ((other_truth,), "the query labels are not part A's"),
                          ((cpu, {"manifest": {**manifest, "brace_stack.py": "d" * 64}}),
                           "^brace_cpu 2019: written by another package"),
                          ((cpu, None, {"manifest": {"run_brace.py": "a" * 64}}), "^brace_tab 2019: written by another package"),
                          ((cpu, {"stage": "tabpfn"}), "not brace's stage 1a"),
                          ((cpu, None, {"cpu_arrays_sha256": "0" * 64}), "^brace_tab 2019: its cpu_arrays_sha256 is not "
                                                                         "brace_cpu's arrays")]    # Year.file's link check
            for stage1_args, why in stage1_bad:
                moved = {**copy.deepcopy(rec), "inputs": {"2019": stage1(*stage1_args)}}
                write("brace_frozen", preds, moved)
                with self.assertRaisesRegex(SystemExit, why):
                    run()
            unlinked = copy.deepcopy(rm)                               # without the link: fam_brace_run's own check
            del unlinked["files"]["brace_tab"]["links"]
            write("brace_frozen", preds, {**copy.deepcopy(rec),
                                       "inputs": {"2019": stage1(cpu, None, {"cpu_arrays_sha256": "0" * 64})}})
            with self.assertRaisesRegex(SystemExit, "^brace_cpu / brace_tab 2019: not brace's stage 1a / the stage 1b that "
                                                    "read it"):
                run(unlinked)
            rec["inputs"]["2019"] = stage1(cpu)
            write("brace_frozen", preds, copy.deepcopy(rec))
            run()                                                      # the good record passes again
            pinned_elsewhere = copy.deepcopy(rm)
            pinned_elsewhere["brace"]["manifest_sha256"] = "0" * 64
            with self.assertRaisesRegex(SystemExit, "not the registered brace package"):
                run(pinned_elsewhere)
            for Y in opened:
                for yf in Y.files.values():
                    yf.close()
        print(f"\n[brace run] {len(keys)} episodes of a stage-2 record re-scored equal (and hashed); "
              f"{len(bad) + len(stage1_bad) + 2} broken records / stage-1 files / pins stop it, each at its own check")

    def test_graph_free_run_is_the_graph_free_part(self):
        """runmap_dev_graphfree.json (no graph arms, ids from a node file): every arm it computed equals the full
        run's (predictions, Macro-F1, accuracy); the arms it did not compute are exactly the graph ones; every year is
        INCOMPLETE with the reading without the missing arms beside it, equal to the full run's reading on the same
        arms."""
        gf, full = dev_arms("arms_dev_graphfree.json"), self.arms
        graph = gf.rec["graph"]
        from_file = ("v4", "v2", "v3")          # report arms read from the non-graph baselines' file either way
        expected_missing = sorted(n for n, g in graph.items() if g and n not in from_file)
        self.assertEqual(sorted(gf.rec["not_computed"]), expected_missing)
        self.assertEqual(sorted(set(full.mf1) - set(gf.mf1)), expected_missing)
        self.assertEqual(gf.rec["incomplete_arms"], {})
        base_gf = [a for a in gf.sets["base"] if a in gf.mf1]
        matched_gf = [a for a in gf.sets["matched"] if a in gf.mf1]
        self.assertEqual((len(base_gf), len(matched_gf)), (44, 25))
        compared = 0
        for name in gf.order:
            self.assertFalse(graph.get(name, False) and name not in from_file, name)
            for k in gf.keys:
                self.assertEqual((gf.mf1[name][k], gf.acc[name][k]), (full.mf1[name][k], full.acc[name][k]))
                self.assertTrue(np.array_equal(gf.pred(name, *k), full.pred(name, *k)))
                compared += 1
        out = AF.analyze(gf, "brace", resamples=None)
        sets = {"base": gf.sets["base"], "base+matched": gf.sets["base"] + gf.sets["matched"], "b13": gf.sets["b13"]}
        readings = 0
        for label, members in sets.items():
            missing = [a for a in members if a in expected_missing]
            for y in gf.years:
                e = out["readings"][label]["years"][str(y)]
                self.assertEqual((e["state"], e["missing"]), ("INCOMPLETE", missing), (label, y))
                ref = AF.reading(full, "brace", [a for a in members if a not in missing], [y])[str(y)]
                self.assertEqual(unlabel(e["reading_without_missing_arms"]), ref)
                readings += 1
        self.assertEqual((out["branch"], out["possible_branches"]), ("INCOMPLETE", ["A", "B", "C"]))
        self.assertIn(out["without_missing_arms"]["branch"], ("A", "B", "C"))
        print(f"\n[graph-free] {len(gf.order)} arms x {len(gf.keys)} episodes = {compared} equal to the full run; "
              f"{len(gf.rec['not_computed'])} graph arms not computed; base {len(base_gf)}, matched {len(matched_gf)}; "
              f"{readings} INCOMPLETE (set, year) readings, each beside the full run's reading on the present arms")

    def test_declared_missing_run(self):
        """runmap_dev_declared_missing.json: exactly the arms reading a declared input lack exactly the declared
        years (whole years, -1 prediction rows); every other value equals the full run's; the reading is INCOMPLETE
        in exactly the years with a missing arm of the set, the other years equal the full run's; the bootstrap
        leaves the missing arms out of their year only."""
        dm, full = dev_arms("arms_dev_declared.json"), self.arms
        rm = json.loads((HERE / "runmap_dev_declared_missing.json").read_text(encoding="utf-8"))
        self.assertEqual(dm.rec["declared_missing"], DECLARED)
        self.assertEqual(dm.rec["run_map"]["content"]["declared_missing"], rm["declared_missing"])
        evidence = dm.rec["declared_evidence"]
        self.assertEqual({y: sorted(e) for y, e in evidence.items()},
                         {"2019": [], "2020": ["b_plus.gnn.GAT"], "2021": ["part_c_hs2", "x8_hs2"],
                          "2022": ["b_plus.hft"]})
        probes = {  # each declaration's recorded failure (the year run with it withdrawn): text, family, probed until
            ("2020", "b_plus.gnn.GAT"): ("fails without the declaration: SystemExit:", "2020: not the year's 36 episodes",
                                         "graph_evals", "graph_evals"),
            ("2021", "part_c_hs2"): ("fails without the declaration: FileNotFoundError:", "tabpfn_hs2_2021_arrays.npz",
                                     "part_c", "matched"),
            ("2021", "x8_hs2"): ("not probed: its record's query_run_arrays_sha256 names part_c_hs2", "", None, None),
            ("2022", "b_plus.hft"): ("fails without the declaration: SystemExit:", "HFT 2022: 0 exports hold",
                                     "graph_evals", "graph_evals"),
        }
        for (y, key), (start, part, family, until) in probes.items():
            e = evidence[y][key]
            self.assertTrue(e["probe"].startswith(start) and part in e["probe"], (y, key, e["probe"]))
            self.assertEqual(e["reason"], rm["declared_missing"][key]["reason"])
            self.assertEqual((e.get("probe_failed_at", {}).get("family"), e.get("probe_until")), (family, until))
        self.assertEqual(dm.rec["not_computed"], [])
        self.assertEqual(dm.order, full.order)
        lacking = {n: sorted({int(k[:4]) for k in eps}) for n, eps in dm.rec["incomplete_arms"].items()}
        self.assertEqual(lacking, {n: [y] for y, names in DECLARED_EXPECTED.items() for n in names})
        for n, eps in dm.rec["incomplete_arms"].items():
            self.assertEqual(eps, [C.ep_key(*k) for k in dm.keys if int(k[0][:4]) == lacking[n][0]])
        for y in dm.years:
            skipped = set(dm.rec["checks"][str(y)].get("declared_missing_skipped", {}))
            self.assertEqual(skipped, DECLARED_KEYS.get(y, set()), y)
        self.assertEqual(set(dm.rec["checks"]["2020"]["a1g_GAT_vs_B+"]), {"skipped"})
        self.assertEqual(dm.rec["checks"]["2022"]["a1g_HFT_vs_eval"], {"compared": 0, "max_abs_mf1_diff": None})
        compared = refused = 0
        for n in dm.order:
            for k in dm.keys:
                if k in dm.mf1[n]:
                    self.assertEqual((dm.mf1[n][k], dm.acc[n][k]), (full.mf1[n][k], full.acc[n][k]))
                    self.assertTrue(np.array_equal(dm.pred(n, *k), full.pred(n, *k)))
                    compared += 1
                else:
                    with self.assertRaisesRegex(SystemExit, r"no usable predictions \(a -1 row\)"):
                        dm.pred(n, *k)                                       # its -1 row
                    refused += 1
        self.assertEqual(refused, 36 * sum(len(v) for v in DECLARED_EXPECTED.values()))
        out = AF.analyze(dm, "brace", resamples=None)
        ref = AF.analyze(full, "brace", resamples=None)
        self.assertEqual((out["declared_missing"], out["declared_evidence"]), (DECLARED, evidence))
        self.assertEqual((ref["declared_missing"], ref["declared_evidence"]),
                         ({}, {str(y): {} for y in full.years}))
        sets = {"base": dm.sets["base"], "base+matched": dm.sets["base"] + dm.sets["matched"], "b13": dm.sets["b13"]}
        states = {}
        for label, members in sets.items():
            for y in dm.years:
                e = out["readings"][label]["years"][str(y)]
                missing = [a for a in members if a in DECLARED_EXPECTED.get(y, [])]
                if missing:
                    self.assertEqual((e["state"], e["missing"]), ("INCOMPLETE", missing), (label, y))
                    want = AF.reading(full, "brace", [a for a in members if a not in missing], [y])[str(y)]
                    self.assertEqual(unlabel(e["reading_without_missing_arms"]), want)
                else:
                    self.assertEqual(e, ref["readings"][label]["years"][str(y)], (label, y))
                states[f"{label} {y}"] = e["state"]
        self.assertEqual(out["incomplete_years"], {"base": [2020, 2021, 2022], "base+matched": [2020, 2021, 2022],
                                                   "b13": [2022]})
        self.assertEqual(ref["base_by_year"], {str(y): "SUPERIOR" for y in dm.years})   # the full run: branch A
        self.assertEqual(out["base_by_year"], {"2019": "SUPERIOR", "2020": "INCOMPLETE", "2021": "INCOMPLETE",
                                               "2022": "INCOMPLETE"})
        self.assertEqual((out["branch"], out["possible_branches"]), ("INCOMPLETE", ["A", "B", "C"]))
        self.assertEqual(out["primary_base_superior_every_year"], "INCOMPLETE")
        boot = AF.bootstrap(dm, {"brace": "brace"}, {"base": dm.sets["base"]}, dm.years, resamples=20, seed=99)
        booted = 0
        for y in dm.years:
            missing = [a for a in dm.sets["base"] if a in DECLARED_EXPECTED.get(y, [])]
            self.assertEqual(boot["left_out"][str(y)]["base"], {"missing": missing, "predictions_unusable": []})
            want = AF.bootstrap(full, {"brace": "brace"}, {"base": [a for a in full.sets["base"] if a not in missing]},
                                full.years, resamples=20, seed=99)
            self.assertEqual(strip(boot["years"][str(y)]["brace"]["base"]), want["years"][str(y)]["brace"]["base"])
            booted += 1
        print(f"\n[declared] {compared} (arm, episode) values equal to the full run, {refused} missing ones refused; "
              f"readings {states}; bootstrap: {booted} years equal to the full run on the arms present")

    def test_dev_bootstrap_full_sets_deterministic(self):
        arms = self.arms
        sets = {"base": arms.sets["base"], "base+matched": arms.sets["base"] + arms.sets["matched"]}
        runs = [AF.bootstrap(arms, {"brace": "brace"}, sets, arms.years, resamples=20) for _ in range(2)]
        self.assertEqual(runs[0]["years"], runs[1]["years"])
        self.assertEqual(runs[0]["checked_against_bootstrap_strength"], len(arms.years) * AF.CHECKED_RESAMPLES)
        self.assertFalse(any(v for by_set in runs[0]["left_out"].values() for lo in by_set.values()
                             for v in lo.values()))
        print(f"\n[bootstrap dev] rows {runs[0]['rows']}, arms {runs[0]['set_arms']['2019']}, 20 resamples x "
              f"{len(arms.years)} years: two runs identical")


if __name__ == "__main__":
    unittest.main()
