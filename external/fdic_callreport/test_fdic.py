"""Tests of the FDIC build (python -m unittest test_fdic -v, from this directory).

Rule tests run on synthetic arrays. The canary tests read raw/ (about two minutes). The built-data tests read
datasets/ and build_report.json and are skipped until the build has run.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import build as B
import candidates as C
import min_density as md

HERE = Path(__file__).resolve().parent
BUILT = (HERE / "datasets").exists() and (HERE / "build_report.json").exists()


class FlowRules(unittest.TestCase):
    def test_year_to_date_is_decumulated_within_each_year(self):
        ytd = np.array([[1.0, 3.0, 6.0, 10.0, 2.0, 5.0, 9.0, 14.0]])
        np.testing.assert_array_equal(B.quarterly_flow(ytd), [[1, 2, 3, 4, 2, 3, 4, 5]])

    def test_f4_is_the_last_four_quarterly_flows_and_a4_the_mean_stock(self):
        ytd = np.array([[1.0, 3.0, 6.0, 10.0, 2.0, 5.0, 9.0, 14.0]])
        f = B.f4(ytd)
        self.assertTrue(np.isnan(f[0, :3]).all())
        np.testing.assert_array_equal(f[0, 3:], [10, 11, 12, 13, 14])           # e.g. 3+4+2+3 at index 5
        stock = np.array([[4.0, 8.0, 12.0, 16.0, 20.0]])
        np.testing.assert_array_equal(B.a4(stock)[0, 3:], [10, 14])

    def test_a_missing_quarter_makes_f4_missing_for_the_four_windows_that_need_it(self):
        ytd = np.array([[1.0, 3.0, np.nan, 10.0, 2.0, 5.0, 9.0, 14.0]])
        f = B.f4(ytd)
        # flow at 2 and at 3 are missing (3 needs YTD 2), so windows ending at 3..6 are missing; 7 is complete
        self.assertTrue(np.isnan(f[0, 3:7]).all())
        self.assertEqual(f[0, 7], 14.0)


class LabelRules(unittest.TestCase):
    def components(self, n: int, nq: int, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        return {c: rng.normal(size=(n, nq)) for c in ("c1", "c2", "c3", "c4")}

    def test_primary_quartiles_are_equal_sized_and_ordered_by_composite_risk(self):
        n, nq = 22, 8
        comps = self.components(n, nq, 0)
        certs = np.arange(100, 100 + n)
        classes = B.primary_classes(comps, certs)
        for k in range(B.FIRST_FILE_K, nq):
            counts = np.bincount(classes[:, k], minlength=5)[1:]
            self.assertLessEqual(counts.max() - counts.min(), 1)
            composite = np.mean([pd.Series(comps[c][:, k]).rank(pct=True).to_numpy() for c in comps], axis=0)
            for a in range(n):
                for b in range(n):
                    if composite[a] < composite[b]:
                        self.assertLessEqual(classes[a, k], classes[b, k])

    def test_ties_of_the_composite_are_broken_by_cert(self):
        n, nq = 8, 5
        comps = {c: np.zeros((n, nq)) for c in ("c1", "c2", "c3", "c4")}      # every bank tied
        certs = np.array([50, 10, 70, 30, 20, 80, 60, 40])
        classes = B.primary_classes(comps, certs)[:, 4]
        np.testing.assert_array_equal(classes[np.argsort(certs)], [1, 1, 2, 2, 3, 3, 4, 4])

    def test_secondary_cuts_are_fixed_by_2008_and_move_with_the_cycle(self):
        n, nq = 400, 12
        comps = self.components(n, nq, 1)
        for c in comps:
            comps[c][:, 8:] += 1.0                                       # riskier after 2008
        classes, params = B.secondary_classes(comps)
        early = np.bincount(classes[:, 4:8].ravel(), minlength=5)[1:]
        late = np.bincount(classes[:, 8:].ravel(), minlength=5)[1:]
        self.assertLessEqual(early.max() - early.min(), 4)                 # quartiles of 2008 itself
        self.assertGreater(late[3], 2 * late[0])                           # prior shift afterwards
        self.assertEqual(len(params["cuts"]), 3)


class FeatureRules(unittest.TestCase):
    def arrays(self) -> dict[str, np.ndarray]:
        A = {f: np.ones((3, 8)) for f in C.fields_needed() if f not in ("CERT", "REPDTE")}
        return A

    def test_a_ratio_with_a_zero_denominator_or_a_null_term_is_missing(self):
        A = self.arrays()
        A["ASSET"][0, 5] = 0.0
        A["LIAB"][1, 6] = np.nan
        v = B.candidate_values(A, next(c for c in C.CANDIDATES if c.cid == "m_liab_ta"))
        self.assertTrue(np.isnan(v[0, 5]) and np.isnan(v[1, 6]))
        self.assertEqual(v[2, 7], 1.0)

    def test_growth_is_against_four_quarters_back(self):
        A = self.arrays()
        A["ASSET"][0] = [1, 1, 1, 1, 2, 2, 2, 2]
        v = B.candidate_values(A, next(c for c in C.CANDIDATES if c.cid == "m_asset_g"))
        self.assertTrue(np.isnan(v[0, :4]).all())
        np.testing.assert_array_equal(v[0, 4:], [1.0, 1.0, 1.0, 1.0])

    def test_interbank_totals_count_nulls_as_zero(self):
        A = self.arrays()
        for _, f in C.INTERBANK_ASSETS:
            A[f][0] = np.nan
        A["FREPO"][1] = np.nan
        ia = B.interbank(A, C.INTERBANK_ASSETS)
        np.testing.assert_array_equal(ia[0], 0.0)
        np.testing.assert_array_equal(ia[1], len(C.INTERBANK_ASSETS) - 1)


class SelectionCanary(unittest.TestCase):
    """Selection must read real 2008Q1-2010Q4 only: shuffling 2011-2014 changes nothing, changing 2008-2010 does."""

    @classmethod
    def setUpClass(cls):
        df, _ = B.load_raw()
        certs, _ = B.build_panel(df)
        cls.A = B.to_arrays(df, certs)

    def run_select(self, A: dict[str, np.ndarray]) -> list[str]:
        comps = B.label_components(A)
        ia, il = B.interbank(A, C.INTERBANK_ASSETS), B.interbank(A, C.INTERBANK_LIABILITIES)
        fixed = {"c1": comps["c1"], "c2": comps["c2"], "c3": comps["c3"], "c4": comps["c4"],
                 "log_asset": np.log(A["ASSET"]), "ia": np.log1p(ia), "il": np.log1p(il)}
        values = {c.cid: B.candidate_values(A, c) for c in C.CANDIDATES}
        return B.select(values, fixed)[0]

    def test_shuffled_2011_2014_leaves_the_selection_unchanged(self):
        base = self.run_select(self.A)
        rng = np.random.default_rng(0)
        shuffled = {}
        for f, v in self.A.items():
            w = v.copy()
            w[:, 16:] = v[rng.permutation(v.shape[0])][:, 16:]
            shuffled[f] = w
        self.assertEqual(self.run_select(shuffled), base)

    def test_changed_2008_2010_changes_the_selection(self):
        base = self.run_select(self.A)
        changed = {f: v.copy() for f, v in self.A.items()}
        first_kept = next(c for c in C.CANDIDATES if c.cid == base[0])
        field = first_kept.num[0][1]
        n = changed[field].shape[0]
        changed[field][: n // 10, 4:16] = np.nan                     # 10% missing in the selection window
        self.assertNotEqual(self.run_select(changed), base)


@unittest.skipUnless(BUILT, "run build.py first")
class BuiltData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE / "build_report.json").read_text(encoding="utf-8"))
        cls.certs = pd.read_csv(HERE / "cert_map.csv")["CERT"].to_numpy()
        cls.files = [B.file_quarter(k) for k in range(B.FIRST_FILE_K, len(B.REAL))]

    def nodes(self, label: str, q: str) -> pd.DataFrame:
        return pd.read_csv(HERE / "datasets" / label / "nodes" / f"{q}.csv")

    def test_every_hash_in_the_report_matches_the_disk(self):
        for rel, digest in self.report["files_sha256"].items():
            self.assertEqual(hashlib.sha256((HERE / rel).read_bytes()).hexdigest(), digest, rel)

    def test_the_amendment_came_before_any_statistic(self):
        amended = "2026-09-24T16:52:57"
        self.assertGreater(self.report["first_feature_statistic_utc"], amended)
        self.assertGreater(self.report["first_network_statistic_utc"], amended)

    def test_seventy_features_in_the_registered_order_and_no_missing_value(self):
        cols = self.report["columns"]
        self.assertEqual(len(cols), 70)
        self.assertEqual(cols[:7], [name for name, _ in C.FIXED])
        order = [c.cid for c in C.CANDIDATES]
        self.assertEqual([c for c in order if c in cols[7:]], cols[7:])
        for label in ("primary", "secondary"):
            for q in self.files:
                frame = self.nodes(label, q)
                self.assertEqual(list(frame.columns), ["index", *cols, "rank_next_quarter", "srisk_ratio",
                                                       "srisk_value"])
                self.assertTrue(np.isfinite(frame[cols].to_numpy()).all(), f"{label} {q}")
                self.assertTrue(frame[["srisk_ratio", "srisk_value"]].isna().all().all())

    def test_the_formula_baseline_is_persistence(self):
        """The rule applied to file(t-1)'s c1-c4 gives exactly file(t-2)'s rank_next_quarter."""
        checked = 0
        for prev, cur in zip(self.files, self.files[1:]):
            x = self.nodes("primary", cur)
            comps = {c: x[name].to_numpy()[:, None].repeat(B.FIRST_FILE_K + 1, axis=1)
                     for c, name in zip(("c1", "c2", "c3", "c4"), [n for n, _ in C.FIXED[:4]])}
            rule = B.primary_classes(comps, self.certs)[:, B.FIRST_FILE_K]
            label = self.nodes("primary", prev)["rank_next_quarter"].to_numpy()
            np.testing.assert_array_equal(rule, label, err_msg=f"{prev} -> {cur}")
            checked += 1
        self.assertEqual(checked, len(self.files) - 1)

    def test_the_last_file_has_no_label(self):
        for label in ("primary", "secondary"):
            self.assertTrue(self.nodes(label, self.files[-1])["rank_next_quarter"].isna().all())
            self.assertTrue(self.nodes(label, self.files[-2])["rank_next_quarter"].between(1, 4).all())

    def test_edges_are_positive_and_meet_the_row_and_column_sums(self):
        tol = 1e-6
        for k, q in enumerate(self.files):
            edges = pd.read_csv(HERE / "datasets" / "primary" / "edges" / f"edge_{q}.csv")
            other = pd.read_csv(HERE / "datasets" / "secondary" / "edges" / f"edge_{q}.csv")
            pd.testing.assert_frame_equal(edges, other)
            self.assertEqual(list(edges.columns), ["Sourceid", "Targetid", "Weights"])
            self.assertTrue((edges["Weights"] > 0).all())
            self.assertFalse((edges["Sourceid"] == edges["Targetid"]).any())
            x = self.nodes("primary", q)
            a = np.expm1(x["log1p_interbank_assets"].to_numpy())
            l = md.equalise(a, np.expm1(x["log1p_interbank_liabilities"].to_numpy()))
            n = len(a)
            rows = np.bincount(edges["Sourceid"], weights=edges["Weights"], minlength=n)
            cols = np.bincount(edges["Targetid"], weights=edges["Weights"], minlength=n)
            stat = self.report["network"][k]
            met_rows = np.abs(rows - a) <= tol * np.maximum(a, 1.0)
            met_cols = np.abs(cols - l) <= tol * np.maximum(l, 1.0)
            self.assertAlmostEqual(float(met_rows[a > 0].mean()), stat["row_sum_met_share"], places=9)
            self.assertAlmostEqual(float(met_cols[l > 0].mean()), stat["col_sum_met_share"], places=9)
            self.assertTrue(np.all(rows <= a * (1 + tol) + tol))

    def test_the_frozen_loader_reads_every_quarter_and_draws_every_support(self):
        sys.path.insert(0, str(B.FROZEN))
        import core_episode_protocol as cep

        for label in ("primary", "secondary"):
            root = HERE / "datasets" / label
            for q in self.files[1:]:
                loaded = cep.load_quarter(root, q)
                self.assertEqual(loaded["x"].shape, (len(self.certs), 70))
            supports = self.report["frozen_loader"][label]["supports"]
            self.assertEqual(len(supports), 16 * 3)
            ep = cep.make_episode(root, "2021Q3", 44, history=0)
            ys = np.asarray(ep["target"]["y"])[np.asarray(ep["support"])]
            self.assertEqual(np.bincount(ys, minlength=4).tolist(), supports["2021Q3/44"]["per_class"])


if __name__ == "__main__":
    unittest.main()
