"""CPU Linear-Network Control (`NetSLPr` & `NetR2`) on 2019-2022 Dev Episodes (144 episodes).

Matches `brace_components.py` (`sl_model` unscaled balanced LR + `r2_model` scaled LR) augmented with
our Interbank Spectral-Topological Contagion features, with exact 5-fold StratifiedKFold(5, seed=0) OOF.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _tv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_tv] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

WORKSPACE = Path(os.environ.get("BRACE_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = WORKSPACE / "followup" / "brace_v4_bank"
CACHE_DIR = OUT_DIR / "outputs"
DATA_DIR = WORKSPACE / "followup" / "data" / "interbank_2016_2022"
CPU_DIR = WORKSPACE / "interbank-rating" / "results" / "raw" / "runs" / "brace_dev_20260925_170858" / "out"
FROZEN_DIR = WORKSPACE / "interbank-rating" / "frozen" / "BRACE26_20260929"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(FROZEN_DIR))

import brace_stack as K  # noqa: E402
from interbank_net_views import (  # noqa: E402
    CausalBankPanel,
    InterbankNetViewBuilder,
    assert_allowed_path,
)

YEARS = (2019, 2020, 2021, 2022)
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)


def fit_sl_unscaled(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, c_reg: float = 1.0) -> np.ndarray:
    """Exact BRACE `sl_model` convention: unscaled LR(class_weight='balanced', tol=1e-10)."""
    if (y_tr < 0).any():
        raise RuntimeError("Hidden label reached linear fit")
    clf = LogisticRegression(C=c_reg, max_iter=100000, tol=1e-10, class_weight="balanced")
    clf.fit(x_tr, y_tr)
    if int(clf.n_iter_.max()) >= 100000:
        raise RuntimeError("LogisticRegression hit iteration cap")
    return clf.predict_proba(x_te).astype(np.float64)


def fit_r2_scaled(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, c_reg: float = 0.5) -> np.ndarray:
    """BRACE `r2_model` convention: StandardScaler + LR(tol=1e-10) on compact posterior + counterparty-rating inputs."""
    if (y_tr < 0).any():
        raise RuntimeError("Hidden label reached linear fit")
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=c_reg, max_iter=100000, tol=1e-10)
    clf.fit(sc.transform(x_tr), y_tr)
    if int(clf.n_iter_.max()) >= 100000:
        raise RuntimeError("LogisticRegression hit iteration cap")
    return clf.predict_proba(sc.transform(x_te)).astype(np.float64)


def oof_and_query(fn, x_all: np.ndarray, support: np.ndarray, query: np.ndarray, ys: np.ndarray, split) -> tuple[np.ndarray, np.ndarray]:
    xs = x_all[support]
    q_post = fn(xs, ys, x_all[query])
    o_post = np.zeros((len(ys), 4), dtype=np.float64)
    for tr, te in split:
        o_post[te] = fn(xs[tr], ys[tr], xs[te])
    return q_post, o_post


def sha256_file(path: Path) -> str:
    assert_allowed_path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel = CausalBankPanel(DATA_DIR)
    builder = InterbankNetViewBuilder(panel)

    standalone_scores: dict[str, dict[str, list[float]]] = {
        "NetSLPr": {str(y): [] for y in YEARS},
        "NetR2": {str(y): [] for y in YEARS},
    }

    for year in YEARS:
        p_cpu = assert_allowed_path(CPU_DIR / f"cpu_{year}_arrays.npz")
        with np.load(p_cpu) as z:
            cpu = {
                k: z[k]
                for k in z.files
                if k.startswith(("support__", "query__", "ys__", "fold__", "p0__", "prec__", "p47__"))
            }
            truth_by_ep = {k: z[k] for k in z.files if k.startswith("truthq__")}

        arrays: dict[str, np.ndarray] = {}
        for q_idx in (1, 2, 3, 4):
            qtr = f"{year}Q{q_idx}"
            base_rows = builder.build_quarter_base_rows(qtr).astype(np.float64)
            # In base_rows (134 cols):
            # [0:74] is exact sl_rows [MinMax(X_{q-1}), onehot(Y_{q-1})], [70:74] is onehot(Y_{q-1}),
            # [74:96] is structural_22, [102:110] is cpty_y_lend/borrow (8 cols)
            x_sl_by_rs = {}
            x_r2_by_rs = {}
            for rs in MODEL_SEEDS:
                full_150 = builder.net_sl_inputs(
                    qtr,
                    cpu[f"p0__{qtr}__{rs}"],
                    cpu[f"prec__{qtr}__{rs}"],
                    cpu[f"p47__{qtr}__{rs}"],
                    include_posteriors=True,
                ).astype(np.float64)
                lp_prec = np.log(np.clip(np.asarray(cpu[f"prec__{qtr}__{rs}"], dtype=np.float64), 1e-6, 1.0))
                lp_47 = np.log(np.clip(np.asarray(cpu[f"p47__{qtr}__{rs}"], dtype=np.float64), 1e-6, 1.0))
                sl_scaled = np.hstack([full_150, lp_prec])
                sl_scaled[:, 74:96] *= 0.1
                x_sl_by_rs[rs] = sl_scaled
                wav_lp_bh = full_150[:, 142:150]
                x_r2_by_rs[rs] = np.hstack([lp_prec, lp_47, base_rows[:, 70:74], base_rows[:, 102:110], wav_lp_bh])

            for s in SUPPORT_SEEDS:
                sup = cpu[f"support__{qtr}__{s}"].astype(np.int64)
                qry = cpu[f"query__{qtr}__{s}"].astype(np.int64)
                ys = cpu[f"ys__{qtr}__{s}"].astype(np.int64)
                fold = cpu[f"fold__{qtr}__{s}"].astype(np.int64)

                split = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ys)), ys))
                for k, (_, te) in enumerate(split):
                    if not np.array_equal(fold[te], np.full(len(te), k)):
                        raise RuntimeError(f"Fold mismatch at {qtr}/{s}")

                for rs in MODEL_SEEDS:
                    key = f"{qtr}__{rs}__{s}"
                    q_sl, o_sl = oof_and_query(fit_sl_unscaled, x_sl_by_rs[rs], sup, qry, ys, split)
                    q_r2, o_r2 = oof_and_query(fit_r2_scaled, x_r2_by_rs[rs], sup, qry, ys, split)
                    arrays[f"q__NetSLPr__{key}"], arrays[f"o__NetSLPr__{key}"] = q_sl, o_sl
                    arrays[f"q__NetR2__{key}"], arrays[f"o__NetR2__{key}"] = q_r2, o_r2

                    for cname, qp, op in (("NetSLPr", q_sl, o_sl), ("NetR2", q_r2, o_r2)):
                        cal, _ = K.bcts_exact(qp, op, ys)
                        pred, _ = K.wopt(cal)
                        truth = truth_by_ep[f"truthq__{qtr}__{s}"].astype(np.int64)
                        standalone_scores[cname][str(year)].append(K.macro_f1(pred, truth))

        out_npz = CACHE_DIR / f"cpu_net_lr_{year}_arrays.npz"
        np.savez_compressed(out_npz, **arrays)
        rec = {
            "year": year,
            "components": ["NetSLPr", "NetR2"],
            "arrays_sha256": sha256_file(out_npz),
        }
        (CACHE_DIR / f"cpu_net_lr_{year}.json").write_text(
            json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"Saved cpu_net_lr_{year} ({len(arrays)} arrays)")

    for cname, by_yr in standalone_scores.items():
        yr_means = {y: float(np.mean(v)) for y, v in by_yr.items()}
        m4 = sum(yr_means.values()) / 4.0
        print(
            f"Standalone {cname} (BCTS+Wopt10): 4yr MF1={m4:.4f} | "
            + ", ".join(f"{y}: {yr_means[y]:.4f}" for y in sorted(yr_means))
        )
    print(f"Done in {time.monotonic() - t0:.2f}s")


if __name__ == "__main__":
    main()
