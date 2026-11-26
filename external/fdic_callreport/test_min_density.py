"""Tests of min_density.py (python -m unittest test_min_density -v, from this directory)."""
from __future__ import annotations

import unittest

import numpy as np

import min_density as md


def instance(n: int, seed: int, zeros: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.lognormal(3, 1.5, n) * (rng.random(n) > zeros)
    l = rng.lognormal(3, 1.5, n) * (rng.random(n) > zeros)
    return a, md.equalise(a, l)


class Sampler(unittest.TestCase):
    def test_the_draw_distribution_is_q_of_networkriskmeasures(self):
        for seed in range(5):
            a, l = instance(9, seed)
            l[3] = a[5]                                  # a tie ld_j == ad_i: Q = 1 from either side
            s = md.PairSampler(a, l)
            q = md.q_matrix(a, l)
            np.testing.assert_allclose(s.pair_probabilities(len(a)), q / q.sum(), rtol=1e-12, atol=1e-15)
            self.assertAlmostEqual(s.total(), float(q.sum()), delta=1e-9 * q.sum())

    def test_draws_follow_the_pair_probabilities(self):
        a, l = instance(6, 11, zeros=0.2)
        s = md.PairSampler(a, l)
        rng = np.random.default_rng(0)
        counts = np.zeros((6, 6))
        draws = 200_000
        for _ in range(draws):
            i, j = s.draw(rng)
            counts[i, j] += 1
        p = s.pair_probabilities(6)
        self.assertEqual(counts[p == 0].sum(), 0)        # never a pair with a zero deficit
        np.testing.assert_allclose(counts / draws, p, atol=0.004)


class FreeDraws(unittest.TestCase):
    def restricted(self, a: np.ndarray, l: np.ndarray, links: dict) -> np.ndarray:
        q = md.q_matrix(a, l)
        np.fill_diagonal(q, 0.0)
        for i, j in links:
            q[i, j] = 0.0
        return q / q.sum()

    def test_both_branches_draw_from_q_restricted_to_free_pairs(self):
        a, l = instance(6, 21, zeros=0.1)
        links = {(0, 1): 1.0, (2, 3): 1.0, (4, 0): 1.0}
        p = self.restricted(a, l, links)
        s = md.PairSampler(a, l)
        linked = md.as_linked(links)
        for tries in (64, 0):                            # rejection branch; exact branch
            rng = np.random.default_rng(tries)
            counts = np.zeros((6, 6))
            draws = 120_000
            for _ in range(draws):
                i, j = md.draw_free(s, a, l, linked, rng, tries=tries)
                counts[i, j] += 1
            with self.subTest(tries=tries):
                self.assertEqual(counts[p == 0].sum(), 0)
                np.testing.assert_allclose(counts / draws, p, atol=0.005)

    def test_no_free_weight_gives_none(self):
        a = np.array([5.0, 0.0, 0.0])
        l = np.array([5.0, 0.0, 0.0])                    # only the diagonal pair has weight
        s = md.PairSampler(a, l)
        self.assertIsNone(md.draw_free(s, a, l, {}, np.random.default_rng(0)))
        a, l = np.array([5.0, 0.0]), np.array([0.0, 5.0])
        s = md.PairSampler(a, l)
        self.assertIsNone(md.draw_free(s, a, l, md.as_linked({(0, 1): 2.0}), np.random.default_rng(0)))


class Estimate(unittest.TestCase):
    def check(self, a: np.ndarray, l: np.ndarray, res: md.Result) -> None:
        n = len(a)
        rows, cols = np.zeros(n), np.zeros(n)
        for (i, j), x in res.links.items():
            self.assertNotEqual(i, j)
            self.assertGreater(x, 0)
            rows[i] += x
            cols[j] += x
        self.assertTrue(np.all(rows <= a + 1e-9 * max(1.0, a.max())))
        self.assertTrue(np.all(cols <= l + 1e-9 * max(1.0, l.max())))
        self.assertTrue(res.converged)
        np.testing.assert_allclose(rows, a, rtol=1e-9, atol=md.ABS_TOL)

    def test_allocates_everything_without_self_loops_or_overshoot(self):
        for seed in range(4):
            a, l = instance(40, seed)
            res = md.estimate(a, l, seed=seed)
            self.check(a, l, res)
            self.assertGreater(res.accepted, 0)

    def test_same_seed_same_network_other_seed_other_network(self):
        a, l = instance(40, 3)
        first, again, other = (md.estimate(a, l, seed=s) for s in (7, 7, 8))
        self.assertEqual(first.links, again.links)
        self.assertNotEqual(first.links, other.links)

    def test_warm_start_keeps_the_previous_links_it_can(self):
        a, l = instance(40, 5)
        prev = md.estimate(a, l, seed=1)
        same = md.estimate(a, l, seed=2, warm=prev.links)
        self.assertEqual(same.warm_links_kept, len(prev.links))
        # already complete, so nothing is added; amounts agree up to the order of the float subtractions
        self.assertEqual((same.accepted, sorted(same.links)), (0, sorted(prev.links)))
        np.testing.assert_allclose([same.links[k] for k in sorted(prev.links)],
                                   [prev.links[k] for k in sorted(prev.links)], rtol=1e-12)
        shrunk = md.estimate(a * 0.5, l * 0.5, seed=2, warm=prev.links)
        self.check(a * 0.5, l * 0.5, shrunk)
        self.assertGreater(shrunk.warm_links_kept, 0)

    def test_zero_totals_give_an_empty_network(self):
        res = md.estimate(np.zeros(5), np.zeros(5), seed=0)
        self.assertEqual((res.links, res.converged), ({}, True))


if __name__ == "__main__":
    unittest.main()
