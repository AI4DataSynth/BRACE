"""SOTA v1: SL+P+I2b and the arms reported beside it.

One episode cell (one target quarter, one HGB seed, one support seed):
  SL+P      LogisticRegression(C=1, class_weight balanced, lbfgs, max_iter 5000), unscaled, on
            [MinMax(X_(t-1)) over every bank of the quarter, onehot Y_(t-1), log p_P], fitted on the support;
  SL+P+I2b  SL+P's query posteriors -> EM re-estimate of the query's class prior (training prior uniform,
            which is what the balanced class weights make it) -> expected-macro-F1 coordinate-ascent decoding.
Reported beside it: the four baselines, M2 (P + R2) and M2+I2b (EM with the support's class frequencies).
Labels are read only through `visible` (query rows are -1); the decoding sees query posteriors only.
Every call below is the one vehicle16 made, so the package reproduces vehicle16's record to the bit.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import mainline_m1 as m
from decoding import em_prior, f1_decode

MAIN = "SL+P+I2b"
ARMS = ("persistence", "persistence+R", "support_LR", "P", "M2", "SL+P", "M2+I2b", "SL+P+I2b")
UNIFORM = np.full(4, 0.25)


def r2_posteriors(r_in: np.ndarray, ys: np.ndarray, support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """mainline_m1.fit_lr's R2 model (StandardScaler + LR(C=1, lbfgs, max_iter 5000)), its query posteriors."""
    x = r_in[support]
    if (ys < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(x), ys, sample_weight=None)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf.predict_proba(scaler.transform(r_in[query]))


def slp_posteriors(sl: np.ndarray, ys: np.ndarray, support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """mainline_m1.fit_lr(balanced=True, scale=False)'s model, its query posteriors."""
    if (ys < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(sl[support], ys)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf.predict_proba(sl[query])


def predict_cell(lp: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray,
                 support: np.ndarray, query: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Every arm's query prediction for one cell, and the decoding diagnostics."""
    ys = visible[support]
    onehot = m.EYE[prev]
    base = m.predict_cell(lp, prev, x_mm, visible, support, query, "R2")
    preds = {"M2": base.pop("M1"), **base}
    post = r2_posteriors(np.hstack([lp, onehot]), ys, support, query)
    if not np.array_equal(post.argmax(axis=1), preds["M2"]):
        raise RuntimeError("R2's posteriors do not give M2's predictions")
    _, post_em, it_m2, conv_m2 = em_prior(post, np.bincount(ys, minlength=4) / len(ys))
    preds["M2+I2b"], w_m2 = f1_decode(post_em)
    sl = np.hstack([x_mm, onehot, lp])
    preds["SL+P"] = m.fit_lr(sl[support], ys, balanced=True, scale=False)(sl[query])
    post_slp = slp_posteriors(sl, ys, support, query)
    if not np.array_equal(post_slp.argmax(axis=1), preds["SL+P"]):
        raise RuntimeError("SL+P's posteriors do not give SL+P's predictions")
    prior_slp, post_slp_em, it_slp, conv_slp = em_prior(post_slp, UNIFORM)
    preds["SL+P+I2b"], w_slp = f1_decode(post_slp_em)
    diagnostics = {"support_size": int(len(support)),
                   "M2+I2b": {"em_iterations": it_m2, "em_converged": conv_m2, "weights": w_m2.tolist()},
                   "SL+P+I2b": {"em_iterations": it_slp, "em_converged": conv_slp, "weights": w_slp.tolist(),
                                "em_prior": prior_slp.tolist()}}
    return preds, diagnostics
