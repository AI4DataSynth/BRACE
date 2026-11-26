"""Controlled label-free edge-rewiring operators for within-dataset graph perturbation experiments.

Interpolates smoothly between the observed graph G (rho = 0.0) and an independent
Erdos-Renyi graph G(N, |E_r|) per relation (rho = 1.0) while preserving:
  1. Node attributes X and train/val/test splits identically;
  2. Self-loop-free simple-graph structure;
  3. Exact undirected symmetry whenever input relation A_r is symmetric (or directedness otherwise);
  4. Exact edge count |E_r| per relation;
  5. Strict zero access to node labels or split masks.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np
import scipy.sparse as sp


def _clean_binary_no_self(mat: sp.spmatrix) -> sp.csr_matrix:
    csr = mat.tocsr(copy=True).astype(np.float32)
    if csr.shape[0] != csr.shape[1]:
        raise ValueError(f"Adjacency must be square, got {csr.shape}")
    if np.any(csr.diagonal() != 0):
        csr.setdiag(0.0)
    csr.eliminate_zeros()
    if csr.nnz > 0:
        csr.data[:] = 1.0
    csr.sort_indices()
    return csr


def deterministic_rewire_seed(dataset: str, rel_name: str, rho: float, base_seed: int = 20261121) -> int:
    key = f"{dataset}::{rel_name}::rho={rho:.6f}::base={base_seed}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def _sample_distinct_pairs(
    n_nodes: int,
    count: int,
    forbidden_sorted_keys: np.ndarray,
    undirected: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample `count` unique off-diagonal edge keys `u * n_nodes + v` not in `forbidden_sorted_keys`."""
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    max_possible = (n_nodes * (n_nodes - 1)) // 2 if undirected else n_nodes * (n_nodes - 1)
    if len(forbidden_sorted_keys) + count > max_possible:
        raise ValueError(f"Cannot sample {count} new edges with {len(forbidden_sorted_keys)} forbidden out of {max_possible}")

    collected: list[np.ndarray] = []
    have = 0
    seen = forbidden_sorted_keys

    while have < count:
        need = count - have
        batch = max(4096, int(need * 1.25) + 1024)
        u = rng.integers(0, n_nodes, size=batch, dtype=np.int64)
        v = rng.integers(0, n_nodes, size=batch, dtype=np.int64)
        valid = u != v
        u, v = u[valid], v[valid]
        if len(u) == 0:
            continue
        if undirected:
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            keys = lo * n_nodes + hi
        else:
            keys = u * n_nodes + v
        keys = np.unique(keys)
        if len(seen) > 0:
            idx = np.searchsorted(seen, keys)
            idx_clipped = np.minimum(idx, len(seen) - 1)
            collision = (idx < len(seen)) & (seen[idx_clipped] == keys)
            keys = keys[~collision]
        if len(keys) == 0:
            continue
        if len(keys) > need:
            perm = rng.choice(len(keys), size=need, replace=False)
            keys = np.sort(keys[perm])
        collected.append(keys)
        have += len(keys)
        if have < count:
            seen = np.sort(np.concatenate([seen, keys]))

    out = np.concatenate(collected)
    out.sort()
    return out


def rewire_relation_csr(
    mat: sp.spmatrix,
    rho: float,
    seed: int,
) -> tuple[sp.csr_matrix, dict]:
    """Rewire fraction `rho` in [0, 1] of edges in `mat` uniformly without self-loops or multi-edges."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    clean = _clean_binary_no_self(mat)
    n = clean.shape[0]
    is_sym = int((clean != clean.T).nnz) == 0

    if is_sym:
        triu = sp.triu(clean, k=1).tocoo()
        orig_u = triu.row.astype(np.int64)
        orig_v = triu.col.astype(np.int64)
        m_total = len(orig_u)
    else:
        coo = clean.tocoo()
        orig_u = coo.row.astype(np.int64)
        orig_v = coo.col.astype(np.int64)
        m_total = len(orig_u)

    orig_keys = np.sort(orig_u * n + orig_v)

    if rho == 0.0 or m_total == 0:
        return clean.copy(), {
            "nodes": int(n),
            "is_symmetric": bool(is_sym),
            "rho": float(rho),
            "canonical_edges": int(m_total),
            "retained_from_keep_step": int(m_total),
            "resampled_edges": 0,
            "empirical_overlap_pct": 100.0,
            "nnz": int(clean.nnz),
        }

    rng = np.random.default_rng(int(seed))
    m_rewire = int(round(float(rho) * m_total))
    m_keep = m_total - m_rewire

    if m_keep > 0:
        keep_idx = rng.choice(m_total, size=m_keep, replace=False)
        kept_keys = np.sort(orig_keys[keep_idx])
    else:
        kept_keys = np.empty(0, dtype=np.int64)

    new_keys = _sample_distinct_pairs(n, m_rewire, kept_keys, undirected=is_sym, rng=rng)
    all_keys = np.sort(np.concatenate([kept_keys, new_keys]))
    if len(all_keys) != m_total:
        raise RuntimeError(f"Edge count mismatch: {len(all_keys)} != {m_total}")

    u_all = all_keys // n
    v_all = all_keys % n
    if is_sym:
        rows = np.concatenate([u_all, v_all]).astype(np.int32)
        cols = np.concatenate([v_all, u_all]).astype(np.int32)
    else:
        rows = u_all.astype(np.int32)
        cols = v_all.astype(np.int32)
    data = np.ones(len(rows), dtype=np.float32)
    out = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    out.sum_duplicates()
    out.sort_indices()

    # Exact invariants check
    if out.nnz != clean.nnz:
        raise RuntimeError(f"Rewired nnz {out.nnz} != original nnz {clean.nnz}")
    if np.any(out.diagonal() != 0):
        raise RuntimeError("Self-loop introduced during rewiring")
    if is_sym and int((out != out.T).nnz) != 0:
        raise RuntimeError("Symmetry broken during rewiring")

    # Compute exact overlap with original canonical edges
    pos = np.searchsorted(orig_keys, all_keys)
    pos_clip = np.minimum(pos, len(orig_keys) - 1)
    overlap = int(np.sum((pos < len(orig_keys)) & (orig_keys[pos_clip] == all_keys)))

    return out, {
        "nodes": int(n),
        "is_symmetric": bool(is_sym),
        "rho": float(rho),
        "canonical_edges": int(m_total),
        "retained_from_keep_step": int(m_keep),
        "resampled_edges": int(m_rewire),
        "empirical_overlap_edges": overlap,
        "empirical_overlap_pct": round(100.0 * overlap / float(m_total), 4),
        "nnz": int(out.nnz),
    }


def rewire_relations(
    relations: Mapping[str, sp.spmatrix],
    dataset: str,
    rho: float,
    base_seed: int = 20261121,
) -> tuple[dict[str, sp.csr_matrix], dict[str, dict]]:
    out_rels: dict[str, sp.csr_matrix] = {}
    out_meta: dict[str, dict] = {}
    for rname in sorted(relations.keys()):
        r_seed = deterministic_rewire_seed(dataset, rname, rho, base_seed=base_seed)
        rew_mat, meta = rewire_relation_csr(relations[rname], rho=rho, seed=r_seed)
        out_rels[rname] = rew_mat
        out_meta[rname] = meta
    return out_rels, out_meta
