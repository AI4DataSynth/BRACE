"""Unit tests for controlled graph rewiring and zero-screen pool definitions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rewire_graph import rewire_relations


def test_rewire_invariants() -> None:
    rng = np.random.default_rng(42)
    n = 400
    # Create a symmetric relation and a directed relation
    u = rng.integers(0, n, size=2500)
    v = rng.integers(0, n, size=2500)
    mask = u != v
    u, v = u[mask], v[mask]
    sym = sp.csr_matrix((np.ones(len(u) * 2), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n))
    sym.sum_duplicates()
    sym.data[:] = 1.0
    sym.setdiag(0.0)
    sym.eliminate_zeros()

    dir_m = sp.csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    dir_m.sum_duplicates()
    dir_m.data[:] = 1.0
    dir_m.setdiag(0.0)
    dir_m.eliminate_zeros()

    rels = {"r_sym": sym, "r_dir": dir_m}

    # 1. rho = 0.0 -> bitwise identical
    r0, m0 = rewire_relations(rels, "toy", 0.0)
    assert (r0["r_sym"] != sym).nnz == 0
    assert (r0["r_dir"] != dir_m).nnz == 0
    assert m0["r_sym"]["empirical_overlap_pct"] == 100.0

    # 2. rho in {0.25, 0.50, 0.75, 1.00} -> monotonically decreasing overlap, exact nnz & symmetry
    prev_ov_sym = 100.0
    prev_ov_dir = 100.0
    for rho in (0.25, 0.50, 0.75, 1.00):
        rr, mm = rewire_relations(rels, "toy", rho)
        assert rr["r_sym"].nnz == sym.nnz
        assert rr["r_dir"].nnz == dir_m.nnz
        assert (rr["r_sym"] != rr["r_sym"].T).nnz == 0
        assert np.all(rr["r_sym"].diagonal() == 0)
        assert np.all(rr["r_dir"].diagonal() == 0)
        assert mm["r_sym"]["empirical_overlap_pct"] < prev_ov_sym
        assert mm["r_dir"]["empirical_overlap_pct"] < prev_ov_dir
        prev_ov_sym = mm["r_sym"]["empirical_overlap_pct"]
        prev_ov_dir = mm["r_dir"]["empirical_overlap_pct"]
    # At rho = 1.00, overlap should be near random density (~3% for ~2400/79800 edges)
    assert prev_ov_sym < 8.0
    assert prev_ov_dir < 6.0

    # 3. Deterministic reproducibility
    rr_a, _ = rewire_relations(rels, "toy", 0.50)
    rr_b, _ = rewire_relations(rels, "toy", 0.50)
    assert (rr_a["r_sym"] != rr_b["r_sym"]).nnz == 0
    assert (rr_a["r_dir"] != rr_b["r_dir"]).nnz == 0
    print("ALL REWIRE INVARIANT TESTS PASSED")


if __name__ == "__main__":
    test_rewire_invariants()
