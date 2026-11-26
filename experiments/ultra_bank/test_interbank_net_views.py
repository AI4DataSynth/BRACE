"""Unit & Canary Tests for `interbank_net_views.py` (Causality, Zero-Leakage, Spectral Math, Pure LF)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

for _tv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_tv] = "1"

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold

WORKSPACE = Path(os.environ.get("BRACE_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = WORKSPACE / "followup" / "brace_v4_bank"
FROZEN_DIR = WORKSPACE / "interbank-rating" / "frozen" / "BRACE26_20260929"
DATA_DIR = WORKSPACE / "followup" / "data" / "interbank_2016_2022"
CPU_DIR = WORKSPACE / "interbank-rating" / "results" / "raw" / "runs" / "brace_dev_20260925_170858" / "out"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(FROZEN_DIR))

import brace_stack as K  # noqa: E402
from interbank_net_views import (  # noqa: E402
    CausalBankPanel,
    InterbankNetViewBuilder,
    PoisonedFuturePanel,
    QuarterGuard,
    assert_allowed_path,
    assert_allowed_quarter,
    beta_wavelet_filter_bank,
    build_graph_operators,
)
from run_cpu_net_lr import fit_r2_scaled, oof_and_query  # noqa: E402


def test_forbidden_paths_and_quarters() -> None:
    for bad_q in ("2023Q1", "2023Q4", "2024Q1", "bad"):
        try:
            assert_allowed_quarter(bad_q)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Failed to block forbidden quarter {bad_q}")

    for bad_p in ("results/holdout2023/x.npz", "interbank-rating/fdic_eval/a.py", "BRACE_2023"):
        try:
            assert_allowed_path(bad_p)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Failed to block forbidden path {bad_p}")


def test_quarter_guard_hard_barrier(panel: CausalBankPanel) -> None:
    g = QuarterGuard(panel, "2020Q2")
    _ = g.x("2020Q1")
    _ = g.y("2020Q1")
    _ = g.edges("2020Q1")
    for fn in (g.x, g.y, g.edges):
        for q in ("2020Q2", "2020Q3", "2022Q4"):
            try:
                fn(q)
            except RuntimeError as exc:
                assert "CAUSAL VIOLATION" in str(exc)
            else:
                raise AssertionError(f"QuarterGuard failed to block {fn.__name__}({q})")


def test_x_usecols_never_parses_rank_next_quarter(panel: CausalBankPanel) -> None:
    """Verify CausalBankPanel.x('2018Q4') ignores rank_next_quarter (Y_2019Q1) even if corrupted on disk."""
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "nodes").mkdir()
        df_base = pd.read_csv(DATA_DIR / "nodes" / "2016Q2.csv")
        df_base.to_csv(tdir / "nodes" / "2016Q2.csv", index=False)

        df_18q4 = pd.read_csv(DATA_DIR / "nodes" / "2018Q4.csv")
        df_18q4["rank_next_quarter"] = "CORRUPTED_NON_NUMERIC_QUERY_LABEL"
        df_18q4.to_csv(tdir / "nodes" / "2018Q4.csv", index=False)

        tmp_panel = CausalBankPanel(tdir)
        x_clean = panel.x("2018Q4")
        x_from_corrupted_label_file = tmp_panel.x("2018Q4")
        assert np.array_equal(x_clean, x_from_corrupted_label_file), "x() leaked rank_next_quarter!"


def test_beta_wavelet_partition_of_unity(panel: CausalBankPanel) -> None:
    ops = build_graph_operators(panel, "2018Q4")
    rng = np.random.RandomState(42)
    z = rng.randn(len(panel.ids), 6)
    wav = beta_wavelet_filter_bank(ops.lap_norm, z)
    assert wav.shape == (len(panel.ids), 18)
    w02, w11, w20 = wav[:, :6], wav[:, 6:12], wav[:, 12:18]
    reconstructed = (w02 + w11 + w20) / 3.0
    err = float(np.abs(reconstructed - z).max())
    assert err < 1e-12, f"Beta wavelet partition-of-unity error {err} >= 1e-12"


def test_canonical_lappe_determinism_and_synthetic_graph(panel: CausalBankPanel) -> None:
    ops1 = build_graph_operators(panel, "2019Q3")
    ops2 = build_graph_operators(panel, "2019Q3")
    assert np.array_equal(ops1.structural_24, ops2.structural_24), "Graph operators not bit-identical on repeat"
    lap_pe = ops1.structural_24[:, -8:]
    for j in range(8):
        col = lap_pe[:, j]
        piv = int(np.argmax(np.abs(col)))
        assert col[piv] > 0.0, f"LapPE col {j} violated canonical positive sign"

    u = np.array([0, 0, 0, 1, 2, 3, 4], dtype=np.int64)
    v = np.array([0, 1, 1, 2, 3, 4, 0], dtype=np.int64)
    w = np.array([999.0, 10.0, 30.0, 20.0, -5.0, 15.0, 25.0], dtype=np.float64)
    keep = u != v
    a = sp.csr_matrix((w[keep], (u[keep], v[keep])), shape=(6, 6))
    a.sum_duplicates()
    assert a[0, 0] == 0.0 and a[0, 1] == 40.0 and a.getrow(5).nnz == 0


def test_poisoned_future_and_end_to_end_query_label_canary(panel: CausalBankPanel) -> None:
    with np.load(CPU_DIR / "cpu_2019_arrays.npz") as z19, np.load(CPU_DIR / "cpu_2022_arrays.npz") as z22:
        p19 = (z19["p0__2019Q1__0"], z19["prec__2019Q1__0"], z19["p47__2019Q1__0"])
        p22 = (z22["p0__2022Q4__0"], z22["prec__2022Q4__0"], z22["p47__2022Q4__0"])
        sup19 = z19["support__2019Q1__43"].astype(np.int64)
        qry19 = z19["query__2019Q1__43"].astype(np.int64)
        q_slpr = z19["q__SLPr__2019Q1__0__43"]
        o_slpr = z19["o__SLPr__2019Q1__0__43"]

    clean_builder = InterbankNetViewBuilder(panel)
    for target_q, posts in (("2019Q1", p19), ("2022Q4", p22)):
        poisoned_panel = PoisonedFuturePanel(panel, limit=target_q)
        poison_builder = InterbankNetViewBuilder(poisoned_panel)

        sl_clean = clean_builder.net_sl_inputs(target_q, *posts)
        sl_poison = poison_builder.net_sl_inputs(target_q, *posts)
        assert np.array_equal(sl_clean, sl_poison), f"CANARY FAILED: net_sl changed at {target_q}!"

        xt_c, xh_c, yh_c = clean_builder.net_hssl_inputs(target_q)
        xt_p, xh_p, yh_p = poison_builder.net_hssl_inputs(target_q)
        assert np.array_equal(xt_c, xt_p), f"CANARY FAILED: net_hssl target rows changed at {target_q}!"
        assert np.array_equal(xh_c, xh_p), f"CANARY FAILED: net_hssl history rows changed at {target_q}!"
        assert np.array_equal(yh_c, yh_p), f"CANARY FAILED: net_hssl history labels changed at {target_q}!"
        print(
            f"Canary {target_q} PASSED: net_sl={sl_clean.shape}, "
            f"net_hssl_t={xt_c.shape}, net_hssl_h={xh_c.shape}"
        )

    # End-to-end query Y_t corruption test through 5-fold OOF + frozen stack_episode!
    x_net = clean_builder.net_sl_inputs("2019Q1", *p19).astype(np.float64)[:, -24:]
    y_true_all = panel.y("2019Q1").copy()
    y_scram_all = y_true_all.copy()
    y_scram_all[qry19] = (y_scram_all[qry19] + 2) % 4  # corrupt ALL 4,148 query labels!

    def run_pipeline(y_full_episode: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        visible = y_full_episode.copy()
        visible[qry19] = -1
        ys_ep = visible[sup19]
        split = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ys_ep)), ys_ep))
        q_post, o_post = oof_and_query(fit_r2_scaled, x_net, sup19, qry19, ys_ep, split)
        stacked = K.stack_episode([q_slpr, q_post], [o_slpr, o_post], ys_ep, None, None, "frozen")
        return q_post, o_post, stacked["pred"]

    qp_a, op_a, pred_a = run_pipeline(y_true_all)
    qp_b, op_b, pred_b = run_pipeline(y_scram_all)
    assert np.array_equal(qp_a, qp_b) and np.array_equal(op_a, op_b) and np.array_equal(pred_a, pred_b), (
        "END-TO-END QUERY LABEL CANARY FAILED!"
    )
    print("End-to-end query label corruption canary (5-fold OOF + stack_episode) PASSED!")


def test_pure_lf_line_endings() -> None:
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.suffix in {".py", ".md", ".json", ".txt"}:
            raw = p.read_bytes()
            assert b"\r\n" not in raw, f"CRLF detected in {p}"


def main() -> None:
    test_forbidden_paths_and_quarters()
    panel = CausalBankPanel(DATA_DIR)
    test_quarter_guard_hard_barrier(panel)
    test_x_usecols_never_parses_rank_next_quarter(panel)
    test_beta_wavelet_partition_of_unity(panel)
    test_canonical_lappe_determinism_and_synthetic_graph(panel)
    test_poisoned_future_and_end_to_end_query_label_canary(panel)
    test_pure_lf_line_endings()
    print("ALL UNIT & CANARY TESTS PASSED!")


if __name__ == "__main__":
    main()
