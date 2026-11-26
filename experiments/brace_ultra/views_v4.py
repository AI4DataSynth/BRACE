"""BRACE-Ultra (BRACE-v4) Unified Multi-Scale Spectral-Topological-Relational View Bank.

STRICT GUARANTEES:
1. 100% Label-Free & Mask-Free: View construction NEVER accesses node labels or train/val/test masks.
2. Unified Across All Datasets: Identical 4-view construction (ego, rel_lowpass, spec_wavelet, joint_fusion)
   across Amazon, YelpChi, T-Finance, and T-Social with ZERO per-dataset manual rule switching.
3. Exact Spectral Hygiene:
   - Connected-component nullspace deflation in LapPE so isolated/disconnected nodes never pollute Fiedler modes.
   - Canonical deterministic sign fixing on LapPE eigenvectors.
   - Multi-damping PageRank with exact dangling-node mass conservation and scale-free log(1 + N * p_v) encoding.
   - Fast 3-SpMM monomial basis for degree-3 Beta Wavelets (4x fewer SpMMs than naive BWGNN filter loops).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import scipy.io
import scipy.special
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh

VIEW_NAMES = ("ego", "rel_lowpass", "spec_wavelet", "joint_fusion")
FORBIDDEN_NDATA_KEYS = frozenset({
    "label", "labels", "y", "aux_label",
    "train_mask", "val_mask", "test_mask",
    "train_masks", "val_masks", "test_masks",
})


def array_sha256(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    view = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
    for start in range(0, len(view), 4 << 20):
        h.update(view[start:start + (4 << 20)])
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def beta_wavelet_coeffs(degree: int) -> np.ndarray:
    """Exact polynomial coefficients theta[p, k] for W_{p, C-p}(L) = sum_{k=0}^C theta[p, k] L^k.

    Matches BWGNN / TFM4GAD: W_{p, q}(x) = (x/2)^p (1 - x/2)^q / Beta(p+1, q+1) for p+q=degree.
    Computed analytically via binomial expansion without symbolic overhead.
    """
    c = int(degree)
    if c < 1:
        raise ValueError("Wavelet degree must be >= 1")
    thetas = np.zeros((c + 1, c + 1), dtype=np.float64)
    for p in range(c + 1):
        q = c - p
        inv_beta = 1.0 / float(scipy.special.beta(p + 1, q + 1))
        # (x/2)^p * sum_{j=0}^q C(q, j) (-1)^j (x/2)^j = sum_{j=0}^q C(q, j) (-1)^j 2^{-(p+j)} x^{p+j}
        for j in range(q + 1):
            k = p + j
            thetas[p, k] = inv_beta * scipy.special.comb(q, j, exact=True) * ((-1.0) ** j) * (0.5 ** k)
    return thetas


def canonicalize_eigenvectors(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize columns and enforce deterministic canonical sign (first max-magnitude entry > 0)."""
    out = np.asarray(vecs, dtype=np.float64).copy()
    if out.ndim != 2:
        raise ValueError("Eigenvectors must be 2D [N, k]")
    for j in range(out.shape[1]):
        col = out[:, j]
        norm = float(np.linalg.norm(col))
        if norm > 0.0:
            col = col / norm
            abs_col = np.abs(col)
            max_abs = float(abs_col.max())
            if max_abs > 0.0:
                # Deterministic tie-break: smallest node index within 1e-12 of max magnitude
                pivots = np.flatnonzero(abs_col >= max_abs - 1e-12)
                idx = int(pivots[0])
                if col[idx] < 0.0:
                    col = -col
        out[:, j] = col
    return out


def _clean_incoming_csr(n_nodes: int, mat: sp.spmatrix) -> sp.csr_matrix:
    """Self-loop-free incoming CSR matrix [dst, src] with positive multiplicity preserved."""
    csr = mat.tocsr(copy=True).astype(np.float64)
    if csr.shape != (n_nodes, n_nodes):
        raise ValueError(f"Relation shape {csr.shape} != ({n_nodes}, {n_nodes})")
    if np.any(csr.diagonal() != 0):
        csr.setdiag(0.0)
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def _segmented_max(csr: sp.csr_matrix, values: np.ndarray, edge_block: int = 1 << 20) -> np.ndarray:
    """Exact row-wise maximum over incoming neighbors; isolated rows receive 0.0."""
    val_f32 = np.ascontiguousarray(values, dtype=np.float32)
    is_1d = val_f32.ndim == 1
    if is_1d:
        val_f32 = val_f32[:, None]
    out = np.zeros_like(val_f32, dtype=np.float32)
    row = 0
    n_rows = csr.shape[0]
    while row < n_rows:
        edge_start = int(csr.indptr[row])
        end = int(np.searchsorted(csr.indptr, edge_start + edge_block, side="right") - 1)
        end = min(n_rows, max(row + 1, end))
        starts, stops = csr.indptr[row:end], csr.indptr[row + 1:end + 1]
        nonempty = np.flatnonzero(stops > starts)
        if len(nonempty):
            gathered = val_f32[csr.indices[edge_start:int(csr.indptr[end])]]
            out[row + nonempty] = np.maximum.reduceat(gathered, starts[nonempty] - edge_start, axis=0)
        row = end
    return out[:, 0] if is_1d else out


def compute_pagerank_exact(
    incoming_csr: sp.csr_matrix,
    alpha: float = 0.85,
    max_iter: int = 150,
    tol: float = 1e-7,
) -> np.ndarray:
    """Exact mass-conserving PageRank on incoming CSR (rows=target, cols=source)."""
    n = incoming_csr.shape[0]
    out_deg = np.asarray(incoming_csr.sum(axis=0)).reshape(-1).astype(np.float64)
    dangling = out_deg <= 0.0
    inv_out = np.zeros_like(out_deg)
    np.divide(1.0, out_deg, out=inv_out, where=~dangling)
    p = np.full(n, 1.0 / n, dtype=np.float64)
    base = (1.0 - alpha) / n
    for _ in range(max_iter):
        dangling_mass = float(p[dangling].sum()) if np.any(dangling) else 0.0
        p_next = alpha * (incoming_csr @ (p * inv_out) + dangling_mass / n) + base
        if float(np.abs(p_next - p).sum()) <= tol:
            p = p_next
            break
        p = p_next
    p = np.maximum(p, 0.0)
    p /= p.sum()
    return p


def compute_canonical_lappe(
    a_sym: sp.csr_matrix,
    k: int = 16,
    tol: float = 1e-4,
    use_gpu_spmv: bool = True,
) -> tuple[np.ndarray, dict]:
    """Smallest k non-zero eigenvectors of L_tilde = I - D_tilde^{-1/2} A_tilde D_tilde^{-1/2}
    with exact connected-component nullspace deflation and deterministic canonical sign.
    """
    t0 = time.perf_counter()
    n = a_sym.shape[0]
    n_comp, comp_id = connected_components(a_sym, directed=False)
    comp_id = np.asarray(comp_id, dtype=np.int64)
    sym_deg = np.asarray(a_sym.sum(axis=1)).reshape(-1).astype(np.float64)
    d_tilde = sym_deg + 1.0
    inv_sqrt_d = 1.0 / np.sqrt(d_tilde)

    # Exact orthonormal nullspace basis vectors per connected component: psi_c(v) = sqrt(d_tilde[v] / vol(c))
    comp_vol = np.bincount(comp_id, weights=d_tilde, minlength=n_comp)
    psi_vec = np.sqrt(d_tilde / comp_vol[comp_id])

    k_avail = max(0, n - n_comp)
    k_eff = min(k, k_avail)
    pe = np.zeros((n, k), dtype=np.float32)
    if k_eff == 0:
        return pe, {"k": k, "k_eff": 0, "n_components": int(n_comp), "seconds": time.perf_counter() - t0}

    # Dense exact path for tiny graphs (e.g. unit tests)
    if k_eff >= n - 2 or n <= 64:
        a_tilde = (a_sym + sp.eye(n, format="csr", dtype=np.float64)).toarray()
        m_dense = np.eye(n, dtype=np.float64) + (inv_sqrt_d[:, None] * a_tilde * inv_sqrt_d[None, :])
        for c in range(n_comp):
            mask = comp_id == c
            v = psi_vec[mask]
            m_dense[np.ix_(mask, mask)] -= 2.0 * np.outer(v, v)
        eigvals, eigvecs = np.linalg.eigh(m_dense)
        order = np.argsort(-eigvals)[:k_eff]
        vecs = canonicalize_eigenvectors(eigvecs[:, order])
        pe[:, :k_eff] = vecs.astype(np.float32)
        lam = (2.0 - eigvals[order]).tolist()
        return pe, {"k": k, "k_eff": k_eff, "n_components": int(n_comp), "eigenvalues": lam,
                    "backend": "dense_eigh", "seconds": time.perf_counter() - t0}

    # Optional GPU-accelerated float64 SpMV inside exact ARPACK Lanczos
    gpu_csr = None
    inv_sqrt_gpu = None
    backend = "cpu_eigsh"
    if use_gpu_spmv and n >= 50000:
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= (6 << 30):
                crow = torch.from_numpy(a_sym.indptr.astype(np.int64)).cuda()
                col = torch.from_numpy(a_sym.indices.astype(np.int64)).cuda()
                val = torch.ones(a_sym.nnz, dtype=torch.float64, device="cuda")
                gpu_csr = torch.sparse_csr_tensor(crow, col, val, size=(n, n), dtype=torch.float64, device="cuda")
                inv_sqrt_gpu = torch.from_numpy(inv_sqrt_d).cuda()
                backend = "gpu_spmv_eigsh"
        except Exception:
            gpu_csr = None
            inv_sqrt_gpu = None
            backend = "cpu_eigsh"

    def matvec(x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        if gpu_csr is not None:
            import torch
            with torch.no_grad():
                xg = torch.from_numpy(x64).cuda()
                z = xg * inv_sqrt_gpu
                az = torch.mv(gpu_csr, z) + z  # (A_sym + I) @ z = A_tilde @ z
                mx = xg + inv_sqrt_gpu * az
                out = mx.cpu().numpy()
        else:
            z = x64 * inv_sqrt_d
            az = (a_sym @ z) + z
            out = x64 + inv_sqrt_d * az
        # Deflate exact harmonic nullspace: M_perp x = M x - 2 * P_null x
        coeff = np.bincount(comp_id, weights=psi_vec * x64, minlength=n_comp)
        out = out - 2.0 * (psi_vec * coeff[comp_id])
        return out

    op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.RandomState(0).uniform(-1.0, 1.0, size=n)
    # Orthogonalize v0 against nullspace so Lanczos starts purely in range(L_tilde)
    c0 = np.bincount(comp_id, weights=psi_vec * v0, minlength=n_comp)
    v0 = v0 - psi_vec * c0[comp_id]

    ncv = min(n, max(2 * k_eff + 8, 40))
    eigvals, eigvecs = eigsh(op, k=k_eff, which="LA", tol=tol, v0=v0, ncv=ncv, maxiter=max(2000, 20 * k_eff))

    if gpu_csr is not None:
        import torch
        del gpu_csr, inv_sqrt_gpu
        torch.cuda.empty_cache()

    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    vecs = canonicalize_eigenvectors(eigvecs[:, order])
    pe[:, :k_eff] = vecs.astype(np.float32)
    lam = np.maximum(0.0, 2.0 - eigvals).tolist()
    return pe, {
        "k": k,
        "k_eff": k_eff,
        "n_components": int(n_comp),
        "eigenvalues": lam,
        "backend": backend,
        "seconds": time.perf_counter() - t0,
    }


def _allocate(shape: tuple[int, int], output_dir: Path | None, name: str) -> np.ndarray:
    if output_dir is None:
        return np.empty(shape, dtype=np.float32)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.npy"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing view {path}")
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def build_v4_views(
    features: np.ndarray,
    relations: Mapping[str, sp.spmatrix],
    output_dir: Path | None = None,
    *,
    homo_collapse: bool = False,
    lap_k: int = 16,
    use_gpu_spmv: bool = True,
) -> dict:
    """Construct the 4 unified label-free views: ego, rel_lowpass, spec_wavelet, joint_fusion."""
    t_start = time.perf_counter()
    ego_f32 = np.ascontiguousarray(features, dtype=np.float32)
    if ego_f32.ndim != 2 or not np.isfinite(ego_f32).all():
        raise ValueError("Features must be a finite 2D matrix [N, d]")
    n_nodes, d = ego_f32.shape
    if not relations:
        raise ValueError("At least one relation CSR is required")

    # Sort relations deterministically by canonical relation name
    sorted_rel_names = sorted(relations.keys())
    clean_rels: list[tuple[str, sp.csr_matrix]] = [
        (rname, _clean_incoming_csr(n_nodes, relations[rname])) for rname in sorted_rel_names
    ]

    # Simple directed union (0/1 weights, no self-loops)
    union_dir: sp.csr_matrix | None = None
    for _, mat in clean_rels:
        bin_mat = mat.copy()
        bin_mat.data[:] = 1.0
        union_dir = bin_mat if union_dir is None else union_dir.maximum(bin_mat)
    assert union_dir is not None
    union_dir = union_dir.tocsr()
    union_dir.eliminate_zeros()

    if homo_collapse and len(clean_rels) > 1:
        clean_rels = [("homo_collapsed", union_dir.copy())]

    r_count = len(clean_rels)
    is_multi_rel = r_count > 1

    # Simple symmetric self-loop-free adjacency A_sym
    a_sym = ((union_dir + union_dir.T) > 0).astype(np.float64).tocsr()
    a_sym.setdiag(0.0)
    a_sym.eliminate_zeros()

    x64 = ego_f32.astype(np.float64)

    # ---- 1. Per-relation low-pass & distributional statistics ----
    rel_means = []
    rel_stds = []
    rel_maxs = []
    rel_res = []
    rel_log_in = []
    rel_log_out = []
    rel_meta = []

    for rname, mat in clean_rels:
        in_deg = np.asarray(mat.sum(axis=1)).reshape(-1)
        out_deg = np.asarray(mat.sum(axis=0)).reshape(-1)
        div = np.maximum(in_deg, 1.0)[:, None]
        mu = np.asarray(mat @ x64) / div
        var = np.asarray(mat @ np.square(x64)) / div - np.square(mu)
        std = np.sqrt(np.maximum(var, 0.0))
        mx = _segmented_max(mat, ego_f32)
        res = x64 - mu

        rel_means.append(mu.astype(np.float32))
        rel_stds.append(std.astype(np.float32))
        rel_maxs.append(mx)
        rel_res.append(res.astype(np.float32))
        rel_log_in.append(np.log1p(in_deg).astype(np.float32))
        rel_log_out.append(np.log1p(out_deg).astype(np.float32))
        rel_meta.append({
            "name": rname,
            "edges_no_self": int(mat.nnz),
            "zero_indeg": int((in_deg == 0).sum()),
        })

    # 2-hop incoming mean on simple union
    u_in_deg = np.asarray(union_dir.sum(axis=1)).reshape(-1)
    u_out_deg = np.asarray(union_dir.sum(axis=0)).reshape(-1)
    u_div = np.maximum(u_in_deg, 1.0)[:, None]
    u_hop1 = np.asarray(union_dir @ x64) / u_div
    u_hop2 = (np.asarray(union_dir @ u_hop1) / u_div).astype(np.float32)
    del u_hop1

    # Bidirected self-loop-augmented 1-hop & 2-hop SAGE means: D_tilde^{-1} A_tilde X, (D_tilde^{-1} A_tilde)^2 X
    sym_deg = np.asarray(a_sym.sum(axis=1)).reshape(-1)
    d_tilde = sym_deg + 1.0
    sage1_64 = ((a_sym @ x64) + x64) / d_tilde[:, None]
    sage2_64 = ((a_sym @ sage1_64) + sage1_64) / d_tilde[:, None]
    sage1 = sage1_64.astype(np.float32)
    sage2 = sage2_64.astype(np.float32)
    del sage1_64, sage2_64

    # ---- 2. Global C=3 Beta Wavelet Bank in 3 SpMMs ----
    inv_sqrt_d = 1.0 / np.sqrt(d_tilde)

    def apply_l_tilde(mat_x: np.ndarray) -> np.ndarray:
        scaled = mat_x * inv_sqrt_d[:, None]
        agg = (a_sym @ scaled) + scaled
        return mat_x - agg * inv_sqrt_d[:, None]

    z0 = x64
    z1 = apply_l_tilde(z0)
    z2 = apply_l_tilde(z1)
    z3 = apply_l_tilde(z2)
    theta_c3 = beta_wavelet_coeffs(3)  # (4, 4)
    wavelets_c3 = []
    for p in range(4):
        wp = (
            theta_c3[p, 0] * z0
            + theta_c3[p, 1] * z1
            + theta_c3[p, 2] * z2
            + theta_c3[p, 3] * z3
        ).astype(np.float32)
        wavelets_c3.append(wp)
    del z0, z1, z2, z3

    # ---- 3. Multi-Relational Beta Wavelets (C=2 band/high-pass when R > 1) ----
    rel_wavelets_c2 = []
    if is_multi_rel:
        theta_c2 = beta_wavelet_coeffs(2)  # W_{1,1} and W_{2,0}
        for _, mat in clean_rels:
            a_sym_r = ((mat + mat.T) > 0).astype(np.float64).tocsr()
            a_sym_r.setdiag(0.0)
            a_sym_r.eliminate_zeros()
            deg_r_tilde = np.asarray(a_sym_r.sum(axis=1)).reshape(-1) + 1.0
            inv_sq_r = 1.0 / np.sqrt(deg_r_tilde)

            s0 = x64 * inv_sq_r[:, None]
            zr1 = x64 - ((a_sym_r @ s0) + s0) * inv_sq_r[:, None]
            s1 = zr1 * inv_sq_r[:, None]
            zr2 = zr1 - ((a_sym_r @ s1) + s1) * inv_sq_r[:, None]

            w11 = (theta_c2[1, 0] * x64 + theta_c2[1, 1] * zr1 + theta_c2[1, 2] * zr2).astype(np.float32)
            w20 = (theta_c2[2, 0] * x64 + theta_c2[2, 1] * zr1 + theta_c2[2, 2] * zr2).astype(np.float32)
            rel_wavelets_c2.extend([w11, w20])
            del a_sym_r, zr1, zr2

    # ---- 4. Multi-Scale Structural Topology (topo) ----
    topo_cols: list[np.ndarray] = []

    # 4a. Multi-damping PageRank on bidirected self-loop-augmented graph A_tilde
    a_tilde_csr = (a_sym + sp.eye(n_nodes, format="csr", dtype=np.float64)).tocsr()
    for alpha in (0.50, 0.85, 0.95):
        pr = compute_pagerank_exact(a_tilde_csr, alpha=alpha, max_iter=150, tol=1e-7)
        topo_cols.append(np.log(1e-6 + pr).astype(np.float32))
        topo_cols.append(np.log1p(n_nodes * pr).astype(np.float32))
    del a_tilde_csr

    # Per-relation directed PageRank (alpha=0.85) + relation degree encodings when R > 1
    if is_multi_rel:
        for idx_r, (_, mat) in enumerate(clean_rels):
            pr_r = compute_pagerank_exact(mat, alpha=0.85, max_iter=150, tol=1e-7)
            topo_cols.append(np.log(1e-6 + pr_r).astype(np.float32))
            topo_cols.append(np.log1p(n_nodes * pr_r).astype(np.float32))
        for idx_r in range(r_count):
            topo_cols.append(rel_log_in[idx_r])
            topo_cols.append(rel_log_out[idx_r])

    # 4b. Local ego-topology, neighbor degree statistics, ratios, 2-hop volume, exact RWSE-2, component sizes
    log_sym_deg = np.log1p(sym_deg)
    topo_cols.append(log_sym_deg.astype(np.float32))
    topo_cols.append(np.log1p(u_in_deg).astype(np.float32))
    topo_cols.append(np.log1p(u_out_deg).astype(np.float32))

    sym_div = np.maximum(sym_deg, 1.0)
    nbr_log_deg_mean = np.asarray(a_sym @ log_sym_deg) / sym_div
    nbr_log_deg_var = np.asarray(a_sym @ np.square(log_sym_deg)) / sym_div - np.square(nbr_log_deg_mean)
    nbr_log_deg_std = np.sqrt(np.maximum(nbr_log_deg_var, 0.0))
    nbr_log_deg_max = _segmented_max(a_sym, log_sym_deg.astype(np.float32))

    topo_cols.append(nbr_log_deg_mean.astype(np.float32))
    topo_cols.append(nbr_log_deg_std.astype(np.float32))
    topo_cols.append(nbr_log_deg_max)
    topo_cols.append((log_sym_deg - nbr_log_deg_mean).astype(np.float32))

    two_hop_vol = np.asarray(a_sym @ sym_deg)
    nbr_deg_mean = two_hop_vol / sym_div
    topo_cols.append(np.log1p(sym_deg / (nbr_deg_mean + 1.0)).astype(np.float32))
    topo_cols.append((sym_deg / (sym_deg + nbr_deg_mean + 1.0)).astype(np.float32))
    topo_cols.append(np.log1p(two_hop_vol).astype(np.float32))

    # Exact 2-step random-walk return probability diag(P^2) on A_sym and A_tilde
    inv_sym_deg = np.where(sym_deg > 0.0, 1.0 / np.maximum(sym_deg, 1.0), 0.0)
    rwse2_sym = np.where(sym_deg > 0.0, np.asarray(a_sym @ inv_sym_deg) * inv_sym_deg, 0.0)
    inv_d_tilde = 1.0 / d_tilde
    rwse2_tilde = (np.asarray(a_sym @ inv_d_tilde) + inv_d_tilde) * inv_d_tilde
    topo_cols.append(rwse2_sym.astype(np.float32))
    topo_cols.append(np.log(1e-6 + rwse2_sym).astype(np.float32))
    topo_cols.append(rwse2_tilde.astype(np.float32))

    # Connected component size features
    n_comp_tmp, comp_id_tmp = connected_components(a_sym, directed=False)
    comp_sizes = np.bincount(comp_id_tmp, minlength=n_comp_tmp)[comp_id_tmp].astype(np.float64)
    topo_cols.append(np.log1p(comp_sizes).astype(np.float32))
    topo_cols.append((comp_sizes / float(n_nodes)).astype(np.float32))

    topo_block = np.column_stack(topo_cols).astype(np.float32)

    # ---- 5. Canonical Sign-Fixed LapPE (k=16) + Spectral Energy Norms ----
    lap_pe, lap_meta = compute_canonical_lappe(a_sym, k=lap_k, tol=1e-4, use_gpu_spmv=use_gpu_spmv)
    lap_energy = np.sum(np.square(lap_pe.astype(np.float64)), axis=1)
    lap_block = np.column_stack([
        lap_pe,
        np.sqrt(lap_energy).astype(np.float32),
        np.log(1e-8 + lap_energy).astype(np.float32),
    ]).astype(np.float32)

    del x64, a_sym, union_dir

    # ---- Assemble and materialize the 4 views (as memmaps if output_dir is set) ----
    # 1) ego: [d]
    ego_out = _allocate((n_nodes, d), output_dir, "ego")
    ego_out[:] = ego_f32

    # 2) rel_lowpass: [ego || rel_means || rel_stds || rel_maxs || rel_res || u_hop2 || sage1 || sage2 || rel_log_in/out]
    rel_deg_block = np.column_stack(rel_log_in + rel_log_out).astype(np.float32)
    rel_lp_parts = [ego_f32, *rel_means, *rel_stds, *rel_maxs, *rel_res, u_hop2, sage1, sage2, rel_deg_block]
    rel_lp_width = sum(p.shape[1] for p in rel_lp_parts)
    rel_lp_out = _allocate((n_nodes, rel_lp_width), output_dir, "rel_lowpass")
    col = 0
    for part in rel_lp_parts:
        w = part.shape[1]
        rel_lp_out[:, col:col + w] = part
        col += w

    # 3) spec_wavelet: [ego || wavelets_c3 || rel_wavelets_c2 (if R>1) || topo_block || lap_block]
    spec_parts = [ego_f32, *wavelets_c3, *rel_wavelets_c2, topo_block, lap_block]
    spec_width = sum(p.shape[1] for p in spec_parts)
    spec_out = _allocate((n_nodes, spec_width), output_dir, "spec_wavelet")
    col = 0
    for part in spec_parts:
        w = part.shape[1]
        spec_out[:, col:col + w] = part
        col += w

    # 4) joint_fusion (<= 450 dims): [ego || sage2 || rel_means || rel_res || wavelets_c3 || topo_block || lap_block]
    joint_parts = [ego_f32, sage2, *rel_means, *rel_res, *wavelets_c3, topo_block, lap_block]
    joint_width = sum(p.shape[1] for p in joint_parts)
    if joint_width > 450:
        raise RuntimeError(f"joint_fusion width {joint_width} exceeds compact cap 450")
    joint_out = _allocate((n_nodes, joint_width), output_dir, "joint_fusion")
    col = 0
    for part in joint_parts:
        w = part.shape[1]
        joint_out[:, col:col + w] = part
        col += w

    views = {
        "ego": ego_out,
        "rel_lowpass": rel_lp_out,
        "spec_wavelet": spec_out,
        "joint_fusion": joint_out,
    }
    for name, arr in views.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"View {name} contains non-finite values")
        if isinstance(arr, np.memmap):
            arr.flush()

    metadata = {
        "nodes": int(n_nodes),
        "raw_dim": int(d),
        "relation_count": int(r_count),
        "homo_collapse": bool(homo_collapse),
        "view_dims": {k: int(v.shape[1]) for k, v in views.items()},
        "relations": rel_meta,
        "lappe": lap_meta,
        "labels_accessed": False,
        "masks_accessed": False,
        "build_seconds": round(time.perf_counter() - t_start, 3),
    }
    if output_dir is not None:
        meta_With_sha = {
            **metadata,
            "view_sha256": {k: array_sha256(v) for k, v in views.items()},
        }
        (Path(output_dir) / "metadata.json").write_text(
            json.dumps(meta_With_sha, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        metadata = meta_With_sha
    return {**views, "metadata": metadata}


def load_unlabeled_graph(protocol: str, dataset: str, data_root: Path) -> tuple[np.ndarray, dict[str, sp.csr_matrix], dict]:
    """Load ONLY node features and edge structure; immediately strip and never read labels or masks."""
    data_root = Path(data_root)
    if protocol == "S":
        if dataset in ("amazon", "yelp"):
            fn = "Amazon.mat" if dataset == "amazon" else "YelpChi.mat"
            path = data_root / dataset / fn
            allowed_vars = [
                name for name, _, _ in scipy.io.whosmat(path)
                if name == "features" or name.startswith("net_")
            ]
            raw = scipy.io.loadmat(path, variable_names=allowed_vars)
            x = raw["features"]
            x = x.toarray() if sp.issparse(x) else x
            features = np.asarray(x, dtype=np.float32)
            relations = {
                name: sp.csr_matrix(val, dtype=np.float32).T.tocsr()
                for name, val in sorted(raw.items())
                if name.startswith("net_")
            }
            return features, relations, {"protocol": "S", "dataset": dataset, "path": str(path), "sha256": file_sha256(path),
                                         "labels_accessed": False, "masks_accessed": False}
        from dgl.data.utils import load_graphs
        path = data_root / dataset
        g = load_graphs(str(path))[0][0]
        for k in list(g.ndata.keys()):
            if k in FORBIDDEN_NDATA_KEYS or "label" in k.lower() or "mask" in k.lower():
                g.ndata.pop(k)
        fkey = "feature" if "feature" in g.ndata else "features"
        features = g.ndata.pop(fkey).detach().cpu().numpy().astype(np.float32)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        src, dst = g.edges(order="eid")
        n = g.num_nodes()
        mat = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (dst.numpy(), src.numpy())), shape=(n, n))
        return features, {"homo": mat}, {"protocol": "S", "dataset": dataset, "path": str(path), "sha256": file_sha256(path),
                                         "labels_accessed": False, "masks_accessed": False}

    if protocol == "B":
        from dgl.data.utils import load_graphs
        homo_path = data_root / dataset
        hetero_path = data_root / "hetero" / dataset if dataset in ("amazon", "yelp") else None
        target_path = hetero_path if hetero_path is not None else homo_path
        g = load_graphs(str(target_path))[0][0]
        for k in list(g.ndata.keys()):
            if k in FORBIDDEN_NDATA_KEYS or "label" in k.lower() or "mask" in k.lower():
                g.ndata.pop(k)
        fkey = "feature" if "feature" in g.ndata else "features"
        features = g.ndata.pop(fkey).detach().cpu().numpy().astype(np.float32)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        n = g.num_nodes()
        relations = {}
        for etype in sorted(g.canonical_etypes):
            src, dst = g.edges(etype=etype, order="eid")
            rname = "::".join(etype) if dataset in ("amazon", "yelp") else "homo"
            relations[rname] = sp.csr_matrix(
                (np.ones(len(src), dtype=np.float32), (dst.numpy(), src.numpy())), shape=(n, n)
            )
        return features, relations, {"protocol": "B", "dataset": dataset, "path": str(target_path), "sha256": file_sha256(target_path),
                                     "labels_accessed": False, "masks_accessed": False}

    raise ValueError(f"Unsupported protocol: {protocol}")
