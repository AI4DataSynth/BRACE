"""SOTA v2: SL+PT+I2b, with SOTA v1's arms beside it.

One episode cell (target quarter t, HGB seed i, support seed s):
  SL+PT      LogisticRegression(C=1, class_weight balanced, lbfgs, max_iter 5000), unscaled, on
             [MinMax(X_(t-1)) over every bank of the quarter, onehot Y_(t-1), log p_P of HGB seed i,
              lp_T = log(clip(exp(logp), 1e-6, 1)) of the TGAR protocol run of seed 1234+i for target t, epoch 2000],
             fitted on the support;
  SL+PT+I2b  SL+PT's query posteriors -> EM re-estimate of the query's class prior (training prior uniform)
             -> expected-macro-F1 coordinate-ascent decoding.
Beside them, every arm of SOTA v1 (sota_method.predict_cell, unchanged). Labels are read only through `visible`
(query rows are -1). Every call below is the one vehicle18 made (its PT branch), so the package reproduces
vehicle18's SL+PT and SL+PT+I2b to the bit, and vehicle16's v1 arms.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

import mainline_m1 as m
import sota_method
from decoding import em_prior, f1_decode

MAIN = "SL+PT+I2b"
V2_ARMS = ("SL+PT", "SL+PT+I2b")
ARMS = sota_method.ARMS + V2_ARMS
TGAR_SEED = {0: 1234, 1: 1235, 2: 1236}
"""TGAR protocol seed paired with each HGB model seed."""


def tgar_input(logp: np.ndarray) -> np.ndarray:
    """lp_T = log(clip(exp(logp), 1e-6, 1)), as P's log-probabilities are clipped."""
    return np.log(np.clip(np.exp(logp.astype(np.float64)), 1e-6, 1.0))


def sl_fit(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """The SL model: LR(C=1, balanced, lbfgs, max_iter 5000), unscaled; non-convergence is an error."""
    if (y < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(x, y)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf


def predict_cell(lp: np.ndarray, logp_tgar: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray,
                 support: np.ndarray, query: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Every arm's query prediction for one cell (v1's and v2's), and the decoding diagnostics."""
    preds, diagnostics = sota_method.predict_cell(lp, prev, x_mm, visible, support, query)
    ys = visible[support]
    sl = np.hstack([x_mm, m.EYE[prev], lp, tgar_input(logp_tgar)])
    post = sl_fit(sl[support], ys).predict_proba(sl[query])
    prior, post_em, iterations, converged = em_prior(post, sota_method.UNIFORM)
    preds["SL+PT"] = post.argmax(axis=1)
    preds["SL+PT+I2b"], weights = f1_decode(post_em)
    diagnostics["SL+PT+I2b"] = {"em_iterations": iterations, "em_converged": converged,
                                "weights": weights.tolist(), "em_prior": prior.tolist()}
    return preds, diagnostics
