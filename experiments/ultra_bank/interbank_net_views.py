"""TFM4GAD-Inspired Interbank Spectral-Topological Contagion Views (`net_sl` & `net_hssl`).

STRICT INVARIANTS:
1. ZERO `2023` & ZERO `FDIC` access (`SEALED_FROM = '2023Q1'`; any path containing '2023' or 'fdic' is blocked).
2. Strict Causality (`QuarterGuard`): When building rows for target quarter `q`, ONLY quarters `<= q - 1`
   (`X_{q-1}`, `Y_{q-1}`, `X_{q-2}`, `Y_{q-2}`, `E_{q-1}`, `E_{q-2}`) and strictly past-fitted out-of-sample
   log-posteriors (`P0`, `Prec`, `LGBM47` at target `t`) may be read. Query labels `Y_t[query]` are NEVER read.
3. Domain & TFM4GAD Spectral Synthesis (preserving full 74-col `sl_rows = [MinMax(X_{q-1}), onehot(Y_{q-1})]`):
   - Structural centrality (22 cols): `log1p` weighted/unweighted in/out degrees, isolate flag, net lending share,
     exposure-to-equity vulnerability, dynamic exposure shifts, multi-damping PageRank (`alpha in {0.85, 0.50}` on
     lending & borrowing directions), counterparty HHI concentration, Canonical `LapPE` (`k=8`).
   - Counterparty credit & financial aggregation (26 cols): 1-hop exposure-weighted counterparty mean of
     `[MinMax(X_{q-1}), onehot(Y_{q-1})]` + outlier-proof rank-CAMELS channels, directional lending/borrowing
     counterparty ratings, ego & counterparty rating upgrade/downgrade momentum `onehot(Y_{q-1}) - onehot(Y_{q-2})`,
     and ego-minus-counterparty heterophily residual.
    - Beta Wavelet band-pass filters (`C=2`: `W_{0,2}(L), W_{1,1}(L), W_{2,0}(L)`) on key CAMELS + lagged-rating
     signals (12 cols) and (in `net_sl`) directional counterparty means + band-pass/high-pass Beta Wavelets on pooled
     `P0`/`Prec`/`LGBM47` log-posteriors (16 cols, omitting raw ego `lp0/lprec/lp47` columns).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.stats import rankdata
from sklearn.preprocessing import MinMaxScaler

SEALED_FROM = "2023Q1"
EXCLUDED_NODE_COLS = {"index", "rank_next_quarter", "srisk_ratio", "srisk_value"}
EYE4 = np.eye(4, dtype=np.float64)

CAMELS_2_CORE_COLS: tuple[str, ...] = (
    "Tier_1_Ratio",
    "Impaired_loans_/_Gross_customer_loans_&_advances",
)


def assert_allowed_path(path: Path | str) -> Path:
    p = Path(path)
    low = str(p).lower()
    if "2023" in low or "fdic" in low:
        raise RuntimeError(f"FORBIDDEN PATH ACCESS BLOCKED: {p}")
    return p


def assert_allowed_quarter(quarter: str) -> str:
    if len(quarter) != 6 or quarter[4] != "Q" or quarter >= SEALED_FROM or "2023" in quarter:
        raise RuntimeError(f"FORBIDDEN QUARTER BLOCKED: {quarter}")
    return quarter


def previous_quarter(quarter: str) -> str:
    year, q = map(int, quarter.split("Q"))
    return f"{year}Q{q - 1}" if q > 1 else f"{year - 1}Q4"


def cross_sectional_rank_scale(x: np.ndarray) -> np.ndarray:
    """Outlier-proof empirical rank-percentile scaling to [-1, 1] per column across all 4,548 banks (zero labels)."""
    n, d = x.shape
    if n <= 1:
        return np.zeros_like(x, dtype=np.float64)
    out = np.empty((n, d), dtype=np.float64)
    denom = float(n - 1)
    for j in range(d):
        r = rankdata(x[:, j], method="average") - 1.0
        out[:, j] = 2.0 * (r / denom) - 1.0
    return out


class BankPanelSource(Protocol):
    ids: np.ndarray
    features: list[str]

    def x(self, quarter: str) -> np.ndarray: ...
    def y(self, quarter: str) -> np.ndarray: ...
    def edges(self, quarter: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


class CausalBankPanel:
    """Strictly 2016Q1-2022Q4 node & dynamic interbank exposure edge loader."""

    def __init__(self, data_dir: Path):
        self.root = assert_allowed_path(data_dir)
        self._x: dict[str, np.ndarray] = {}
        self._y: dict[str, np.ndarray] = {}
        self._edges: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        base_df = pd.read_csv(assert_allowed_path(self.root / "nodes" / "2016Q2.csv")).set_index("index")
        if not base_df.index.is_unique:
            raise ValueError("Duplicate bank IDs in 2016Q2.csv")
        self.ids = base_df.index.to_numpy(dtype=np.int64)
        if not np.array_equal(self.ids, np.arange(len(self.ids), dtype=np.int64)):
            raise ValueError("Expected contiguous 0..N-1 bank IDs")
        self.features = [c for c in base_df.columns if c not in EXCLUDED_NODE_COLS]
        if len(self.features) != 70:
            raise ValueError(f"Expected 70 financial features, got {len(self.features)}")

    def x(self, quarter: str) -> np.ndarray:
        assert_allowed_quarter(quarter)
        if quarter not in self._x:
            p = assert_allowed_path(self.root / "nodes" / f"{quarter}.csv")
            df = pd.read_csv(p, usecols=["index", *self.features]).set_index("index").loc[self.ids]
            arr = df[self.features].fillna(0.0).to_numpy(dtype=np.float64)
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite features in {quarter}")
            self._x[quarter] = arr
        return self._x[quarter]

    def y(self, quarter: str) -> np.ndarray:
        """Released rating Y_quarter at `quarter` (stored as rank_next_quarter - 1 in nodes/{quarter-1}.csv)."""
        assert_allowed_quarter(quarter)
        if quarter not in self._y:
            lbl_q = assert_allowed_quarter(previous_quarter(quarter))
            p = assert_allowed_path(self.root / "nodes" / f"{lbl_q}.csv")
            df = pd.read_csv(p).set_index("index").loc[self.ids]
            raw = df["rank_next_quarter"].to_numpy(dtype=np.float64)
            if not np.isin(raw, [1, 2, 3, 4]).all():
                raise ValueError(f"Invalid rating values in {lbl_q}")
            self._y[quarter] = raw.astype(np.int64) - 1
        return self._y[quarter]

    def edges(self, quarter: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Directed exposure edges (src, dst, weight) at `quarter` from edges/edge_{quarter}.csv."""
        assert_allowed_quarter(quarter)
        if quarter not in self._edges:
            p = assert_allowed_path(self.root / "edges" / f"edge_{quarter}.csv")
            df = pd.read_csv(p, usecols=["Sourceid", "Targetid", "Weights"])
            u = df["Sourceid"].to_numpy(dtype=np.int64)
            v = df["Targetid"].to_numpy(dtype=np.int64)
            w = df["Weights"].to_numpy(dtype=np.float64)
            n = len(self.ids)
            if (u < 0).any() or (v < 0).any() or (u >= n).any() or (v >= n).any():
                raise ValueError(f"Edge endpoint out of universe in {quarter}")
            if not np.isfinite(w).all():
                raise ValueError(f"Non-finite edge weights in {quarter}")
            self._edges[quarter] = (u, v, w)
        return self._edges[quarter]


class QuarterGuard:
    """Hard causal barrier: refuses ANY access to X_tau, Y_tau, or E_tau for tau >= limit."""

    def __init__(self, panel: BankPanelSource, limit: str):
        assert_allowed_quarter(limit)
        self.panel = panel
        self.limit = limit
        self.ids = panel.ids
        self.features = panel.features

    def x(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"CAUSAL VIOLATION: read X_{quarter} while building target {self.limit}")
        return self.panel.x(quarter)

    def y(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"CAUSAL VIOLATION: read Y_{quarter} while building target {self.limit}")
        return self.panel.y(quarter)

    def edges(self, quarter: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if quarter >= self.limit:
            raise RuntimeError(f"CAUSAL VIOLATION: read E_{quarter} while building target {self.limit}")
        return self.panel.edges(quarter)


class PoisonedFuturePanel:
    """Canary wrapper corrupting ALL X_tau, Y_tau, E_tau for tau >= limit (must leave outputs bit-identical)."""

    def __init__(self, panel: BankPanelSource, limit: str):
        self.panel = panel
        self.limit = limit
        self.ids = panel.ids
        self.features = panel.features

    def x(self, quarter: str) -> np.ndarray:
        arr = self.panel.x(quarter)
        if quarter >= self.limit:
            return arr * -7.5 + 999.0
        return arr

    def y(self, quarter: str) -> np.ndarray:
        arr = self.panel.y(quarter)
        if quarter >= self.limit:
            return (arr + 2) % 4
        return arr

    def edges(self, quarter: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v, w = self.panel.edges(quarter)
        if quarter >= self.limit:
            rng = np.random.RandomState(777)
            return rng.permutation(u), rng.permutation(v), w * -13.0 + 1e6
        return u, v, w


@dataclass
class QuarterGraphOperators:
    quarter: str
    deg_out_unw: np.ndarray
    deg_in_unw: np.ndarray
    deg_bi_unw: np.ndarray
    w_out_pos: np.ndarray
    w_in_pos: np.ndarray
    p_lend: sp.csr_matrix
    p_borrow: sp.csr_matrix
    p_bi: sp.csr_matrix
    p_unw: sp.csr_matrix
    lap_norm: sp.csr_matrix
    structural_24: np.ndarray  # Static-quarter centrality + PageRank + HHI + Canonical LapPE(8)


def _row_normalize(mat: sp.csr_matrix) -> sp.csr_matrix:
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1e-30), 0.0)
    return sp.diags(inv) @ mat


def _pagerank(trans_out: sp.csr_matrix, alpha: float, tol: float = 1e-9, max_iter: int = 200) -> np.ndarray:
    """Power-iteration PageRank on row-stochastic transition matrix `trans_out` (with dangling-node teleport)."""
    n = trans_out.shape[0]
    row_sums = np.asarray(trans_out.sum(axis=1)).ravel()
    dangling = (row_sums <= 0.0).astype(np.float64)
    pv = np.full(n, 1.0 / n, dtype=np.float64)
    base = (1.0 - alpha) / n
    mt = trans_out.T.tocsr()
    for _ in range(max_iter):
        dang_mass = alpha * float(pv @ dangling) / n
        nxt = alpha * (mt @ pv) + base + dang_mass
        if float(np.abs(nxt - pv).sum()) < tol:
            pv = nxt
            break
        pv = nxt
    return np.log(1e-6 + pv)


def _hhi_and_max(p_mat: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise Herfindahl-Hirschman Index sum_j p_ij^2 and max single-counterparty share max_j p_ij."""
    sq = p_mat.copy()
    sq.data = sq.data ** 2
    hhi = np.asarray(sq.sum(axis=1)).ravel()
    n = p_mat.shape[0]
    mx = np.zeros(n, dtype=np.float64)
    indptr = p_mat.indptr
    data = p_mat.data
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            mx[i] = float(data[s:e].max())
    return hhi, mx


def _canonical_lap_pe(lap_norm: sp.csr_matrix, k: int = 8) -> np.ndarray:
    """Deterministic Canonical LapPE(k) on L = I - D^-1/2 A_log D^-1/2."""
    n = lap_norm.shape[0]
    m_op = sp.csr_matrix(2.0 * sp.eye(n, format="csr") - lap_norm)
    v0 = np.linspace(0.1, 1.0, n, dtype=np.float64)
    evals, evecs = eigsh(m_op, k=k + 4, which="LA", tol=1e-7, v0=v0)
    order = np.argsort(-evals)
    l_evals = 2.0 - evals[order]
    vecs = evecs[:, order]
    nontrivial = [idx for idx, lv in enumerate(l_evals) if lv > 1e-6][:k]
    if len(nontrivial) != k:
        raise RuntimeError(f"Expected {k} nontrivial LapPE modes, found {len(nontrivial)}")
    pe = vecs[:, nontrivial].copy()
    for j in range(k):
        col = pe[:, j]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            pe[:, j] = -col
    return pe


def beta_wavelet_filter_bank(lap_norm: sp.csr_matrix, signals: np.ndarray) -> np.ndarray:
    """Exact C=2 BWGNN / TFM4GAD Beta Wavelet polynomial filter bank on normalized Laplacian `lap_norm`."""
    z0 = np.asarray(signals, dtype=np.float64)
    lz = lap_norm @ z0
    l2z = lap_norm @ lz
    w02 = 3.0 * z0 - 3.0 * lz + 0.75 * l2z
    w11 = 3.0 * lz - 1.5 * l2z
    w20 = 0.75 * l2z
    return np.hstack([w02, w11, w20])


def build_graph_operators(panel: BankPanelSource, graph_quarter: str) -> QuarterGraphOperators:
    """Build directed/bidirected exposure operators and structural/spectral centrality at `graph_quarter`."""
    n = len(panel.ids)
    u_raw, v_raw, w_raw = panel.edges(graph_quarter)
    keep = u_raw != v_raw
    u, v, w = u_raw[keep], v_raw[keep], w_raw[keep]

    a_signed = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    a_signed.sum_duplicates()
    coo = a_signed.tocoo()
    du, dv, dw = coo.row, coo.col, coo.data

    a_dir_unw = sp.csr_matrix((np.ones_like(dw), (du, dv)), shape=(n, n), dtype=np.float64)
    a_bi_unw = ((a_dir_unw + a_dir_unw.T) > 0).astype(np.float64).tocsr()

    deg_out_unw = np.asarray(a_dir_unw.sum(axis=1)).ravel()
    deg_in_unw = np.asarray(a_dir_unw.sum(axis=0)).ravel()
    deg_bi_unw = np.asarray(a_bi_unw.sum(axis=1)).ravel()

    pos_mask = dw > 0.0
    w_lend = sp.csr_matrix((dw[pos_mask], (du[pos_mask], dv[pos_mask])), shape=(n, n), dtype=np.float64)
    w_borrow = w_lend.T.tocsr()
    w_bi = (w_lend + w_borrow).tocsr()

    w_out_pos = np.asarray(w_lend.sum(axis=1)).ravel()
    w_in_pos = np.asarray(w_borrow.sum(axis=1)).ravel()

    p_lend = _row_normalize(w_lend)
    p_borrow = _row_normalize(w_borrow)
    p_bi = _row_normalize(w_bi)
    p_unw = _row_normalize(a_bi_unw)

    a_log_dir = sp.csr_matrix((np.log1p(np.abs(dw)), (du, dv)), shape=(n, n), dtype=np.float64)
    a_log_sym = (a_log_dir + a_log_dir.T).tocsr()
    deg_log = np.asarray(a_log_sym.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg_log > 0.0, 1.0 / np.sqrt(np.maximum(deg_log, 1e-30)), 0.0)
    d_inv_sqrt = sp.diags(inv_sqrt)
    lap_norm = (sp.eye(n, format="csr") - d_inv_sqrt @ a_log_sym @ d_inv_sqrt).tocsr()

    pr_cols = [
        _pagerank(p_lend, 0.85),
        _pagerank(p_lend, 0.50),
        _pagerank(p_borrow, 0.85),
        _pagerank(p_borrow, 0.50),
    ]

    hhi_lend, max_lend = _hhi_and_max(p_lend)
    hhi_borrow, max_borrow = _hhi_and_max(p_borrow)
    lap_pe = _canonical_lap_pe(lap_norm, k=8)

    w_tot_pos = w_out_pos + w_in_pos
    net_lend_ratio = (w_out_pos - w_in_pos) / (w_tot_pos + 1.0)
    structural_24 = np.column_stack([
        np.log1p(deg_out_unw),
        np.log1p(deg_in_unw),
        np.log1p(deg_bi_unw),
        (deg_bi_unw == 0.0).astype(np.float64),
        np.log1p(w_out_pos),
        np.log1p(w_in_pos),
        np.log1p(w_tot_pos),
        net_lend_ratio,
        *pr_cols,
        hhi_lend,
        hhi_borrow,
        max_lend,
        max_borrow,
        lap_pe,
    ])
    assert structural_24.shape == (n, 24)

    return QuarterGraphOperators(
        quarter=graph_quarter,
        deg_out_unw=deg_out_unw,
        deg_in_unw=deg_in_unw,
        deg_bi_unw=deg_bi_unw,
        w_out_pos=w_out_pos,
        w_in_pos=w_in_pos,
        p_lend=p_lend,
        p_borrow=p_borrow,
        p_bi=p_bi,
        p_unw=p_unw,
        lap_norm=lap_norm,
        structural_24=structural_24,
    )


class InterbankNetViewBuilder:
    """Cached, strictly causal builder for `net_sl` (150 cols) and `net_hssl` (135 cols) tabular-graph views."""

    def __init__(self, panel: BankPanelSource):
        self.panel = panel
        self._op_cache: dict[str, QuarterGraphOperators] = {}
        feat_idx = {name: i for i, name in enumerate(panel.features)}
        self.idx_core2 = np.array([feat_idx[c] for c in CAMELS_2_CORE_COLS], dtype=np.int64)
        self.idx_equity = feat_idx["Equity"]

    def _ops(self, guarded: QuarterGuard, graph_q: str) -> QuarterGraphOperators:
        _ = guarded.edges(graph_q)
        if isinstance(guarded.panel, PoisonedFuturePanel):
            return build_graph_operators(guarded, graph_q)
        if graph_q not in self._op_cache:
            self._op_cache[graph_q] = build_graph_operators(guarded, graph_q)
        return self._op_cache[graph_q]

    def build_quarter_base_rows(self, target_q: str) -> np.ndarray:
        """Build strictly causal interbank spectral-contagion rows for target quarter `target_q` (134 cols).

        Layout:
        - [0:74]    Exact BRACE `sl_rows` = `[MinMax(X_{q-1}) (70), onehot(Y_{q-1}) (4)]`
        - [74:96]   Structural Centrality (22 cols): unweighted/weighted degrees, isolate, net lending,
                    4 multi-damping PageRanks, HHI_lend, HHI_borrow, Canonical LapPE(8), exposure/equity, dyn shifts
        - [96:122]  Counterparty Credit & Financial Aggregation (26 cols):
                    MinMax counterparty mean/residual summary (2) + rank-CAMELS2 counterparty mean/residual (4) +
                    directional P_lend/P_borrow rating means (8) + rating heterophily residual (4) +
                    directional P_lend/P_borrow rating upgrade/downgrade momentum (8)
        - [122:134] C=2 Beta Wavelet Filter Bank (12 cols): W_{0,2}, W_{1,1}, W_{2,0} on [y_ord, dy_ord, Tier1, NPL]
        """
        assert_allowed_quarter(target_q)
        guarded = QuarterGuard(self.panel, limit=target_q)
        s = previous_quarter(target_q)
        s2 = previous_quarter(s)

        x_s_raw = guarded.x(s)
        _ = guarded.x(s2)
        y_s = guarded.y(s)
        y_s2 = guarded.y(s2)

        ops_s = self._ops(guarded, s)
        ops_s2 = self._ops(guarded, s2)

        x_mm = MinMaxScaler().fit_transform(x_s_raw)
        x_rank = cross_sectional_rank_scale(x_s_raw)
        y_oh = EYE4[y_s]
        dy_oh = y_oh - EYE4[y_s2]
        sl_base_74 = np.hstack([x_mm, y_oh])

        # Structural Centrality (22 cols)
        # Keep cols [0,1,3,4,5,7] (deg_out, deg_in, isolate, w_out, w_in, net_lend = 6) + pr4 (8:12 = 4) + hhi2 (12:14 = 2) + lap_pe8 (16:24 = 8) = 20 + 2 dyn/eq = 22
        equity_pos = np.maximum(x_s_raw[:, self.idx_equity], 0.0)
        ib_exp_to_eq = np.log1p(ops_s.w_out_pos / (equity_pos + 1.0))[:, None]
        dyn_w_shift = ((np.log1p(ops_s.w_out_pos) - np.log1p(ops_s2.w_out_pos)) +
                       (np.log1p(ops_s.w_in_pos) - np.log1p(ops_s2.w_in_pos)))[:, None] * 0.5
        structural_22 = np.hstack([
            ops_s.structural_24[:, [0, 1, 3, 4, 5, 7]],
            ops_s.structural_24[:, 8:14],
            ops_s.structural_24[:, 16:24],
            ib_exp_to_eq,
            dyn_w_shift,
        ])
        assert structural_22.shape[1] == 22

        # Counterparty Credit & Financial Aggregation (26 cols)
        has_bi = (ops_s.w_out_pos + ops_s.w_in_pos > 0.0)[:, None]
        cpty_xmm_all = ops_s.p_bi @ x_mm
        res_xmm_all = np.where(has_bi, x_mm - cpty_xmm_all, 0.0)
        cpty_xmm_summary2 = np.column_stack([
            cpty_xmm_all.mean(axis=1),
            np.sqrt((res_xmm_all ** 2).mean(axis=1)),
        ])

        x_r2 = x_rank[:, self.idx_core2]
        cpty_r2 = ops_s.p_bi @ x_r2
        res_r2 = np.where(has_bi, x_r2 - cpty_r2, 0.0)

        cpty_y_lend = ops_s.p_lend @ y_oh
        cpty_y_borrow = ops_s.p_borrow @ y_oh
        cpty_y_bi = ops_s.p_bi @ y_oh
        res_y_bi = np.where(has_bi, y_oh - cpty_y_bi, 0.0)
        cpty_dy_lend = ops_s.p_lend @ dy_oh
        cpty_dy_borrow = ops_s.p_borrow @ dy_oh

        cpty_block_26 = np.hstack([
            cpty_xmm_summary2,
            cpty_r2,
            res_r2,
            cpty_y_lend,
            cpty_y_borrow,
            res_y_bi,
            cpty_dy_lend,
            cpty_dy_borrow,
        ])
        assert cpty_block_26.shape[1] == 26

        # C=2 Beta Wavelet Filter Bank on [y_ord, dy_ord, Tier1_rank, NPL_rank] (4 * 3 = 12 cols)
        z_panel = np.column_stack([y_s / 3.0, (y_s - y_s2) / 3.0, x_r2])
        wavelet_panel_12 = beta_wavelet_filter_bank(ops_s.lap_norm, z_panel)
        assert wavelet_panel_12.shape[1] == 12

        out = np.hstack([sl_base_74, structural_22, cpty_block_26, wavelet_panel_12]).astype(np.float32)
        assert out.shape[1] == 134
        if not np.isfinite(out).all():
            raise RuntimeError(f"Non-finite network view features generated at {target_q}")
        return out

    def net_sl_inputs(
        self,
        target_q: str,
        p0: np.ndarray,
        prec: np.ndarray,
        p47: np.ndarray,
        *,
        include_posteriors: bool = True,
    ) -> np.ndarray:
        """Build `net_sl` rows at target quarter `target_q` (134 base cols + 16 directional/wavelet log-posterior cols = 150 cols).

        Appends 1-hop directional counterparty means (`P_lend @ lmean`, `P_borrow @ lmean`) and C=2 band-pass/high-pass
        Beta Wavelets (`W_{1,1}(L) lmean`, `W_{2,0}(L) lmean`, which include the Laplacian diagonal ego contribution)
        while omitting raw ego `lp0/lprec/lp47` columns.
        """
        assert_allowed_quarter(target_q)
        base = self.build_quarter_base_rows(target_q)
        if not include_posteriors:
            return base

        guarded = QuarterGuard(self.panel, limit=target_q)
        s = previous_quarter(target_q)
        ops_s = self._ops(guarded, s)

        lp0 = np.log(np.clip(np.asarray(p0, dtype=np.float64), 1e-6, 1.0))
        lprec = np.log(np.clip(np.asarray(prec, dtype=np.float64), 1e-6, 1.0))
        lp47 = np.log(np.clip(np.asarray(p47, dtype=np.float64), 1e-6, 1.0))
        lmean = (lp0 + lprec + lp47) / 3.0

        wav_lp = beta_wavelet_filter_bank(ops_s.lap_norm, lmean)  # w02 (0:4), w11 (4:8), w20 (8:12)
        out = np.hstack([
            base.astype(np.float64),
            ops_s.p_lend @ lmean,
            ops_s.p_borrow @ lmean,
            wav_lp[:, 4:],
        ]).astype(np.float32)
        assert out.shape[1] == 150
        if not np.isfinite(out).all():
            raise RuntimeError(f"Non-finite net_sl features at {target_q}")
        return out

    def net_hssl_inputs(self, target_q: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build `net_hssl` (target rows at `t` with flag 1, history rows at `t-1` with flag 0, and `Y_{t-1}`; 135 cols)."""
        assert_allowed_quarter(target_q)
        guarded = QuarterGuard(self.panel, limit=target_q)
        hist_q = previous_quarter(target_q)
        if hist_q >= target_q:
            raise RuntimeError(f"History quarter {hist_q} is not strictly before {target_q}")

        x_t = self.build_quarter_base_rows(target_q)
        x_h = self.build_quarter_base_rows(hist_q)
        y_h = guarded.y(hist_q).copy()
        if (y_h < 0).any():
            raise RuntimeError(f"Hidden label encountered in history quarter {hist_q}")

        x_t_flagged = np.hstack([x_t, np.ones((len(x_t), 1), dtype=np.float32)])
        x_h_flagged = np.hstack([x_h, np.zeros((len(x_h), 1), dtype=np.float32)])
        return x_t_flagged, x_h_flagged, y_h
