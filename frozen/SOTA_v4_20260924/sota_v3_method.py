"""SOTA v3: SL+PT+I2b-D, SOTA v2 with MAP-EM.

One episode cell (target quarter t, HGB seed i, support seed s):
  SL+PT        as in SOTA v2 (sota_v2_method): LogisticRegression(C=1, class_weight balanced, lbfgs,
               max_iter 5000), unscaled, on [MinMax(X_(t-1)) over every bank of the quarter, onehot Y_(t-1),
               log p_P of HGB seed i, lp_T of the TGAR protocol run of seed 1234+i, epoch 2000], fitted on the support;
  SL+PT+I2b-D  SL+PT's query posteriors -> MAP-EM re-estimate of the query's class prior (training prior uniform;
               the M-step adds 100 pseudo-counts to every class) -> expected-macro-F1 coordinate-ascent decoding.
Beside it, every arm of SOTA v2 (sota_v2_method.predict_cell, unchanged): SOTA v1's arms, SL+PT and SL+PT+I2b.
SL+PT's posteriors are refitted here with the same call; their argmax must equal SOTA v2's SL+PT prediction.
Labels are read only through `visible` (query rows are -1). Every call below is the one vehicle18 made (its PT
branch), so the package reproduces vehicle18's SL+PT+I2b-D to the bit.
"""
from __future__ import annotations

import numpy as np

import mainline_m1 as m
import sota_method
import sota_v2_method as v2
from decoding import f1_decode

MAIN = "SL+PT+I2b-D"
V3_ARMS = ("SL+PT", "SL+PT+I2b", "SL+PT+I2b-D")
ARMS = v2.ARMS + ("SL+PT+I2b-D",)
PSEUDO_COUNT = 100.0
"""Pseudo-counts added to every class in MAP-EM's M-step, the same in every cell."""
TGAR_SEED = v2.TGAR_SEED


def em_prior_dirichlet(post: np.ndarray, prior: np.ndarray, alpha: np.ndarray, max_iter: int = 1000,
                       tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """decoding.em_prior's loop with `alpha` pseudo-counts added to every class in the M-step (MAP-EM)."""
    pi = prior.astype(np.float64).copy()
    adjusted = post
    for n in range(1, max_iter + 1):
        w = post * (pi / prior)
        adjusted = w / w.sum(axis=1, keepdims=True)
        new = (adjusted.sum(axis=0) + alpha) / (adjusted.shape[0] + alpha.sum())
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            return pi, adjusted, n, True
    return pi, adjusted, max_iter, False


def predict_cell(lp: np.ndarray, logp_tgar: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray,
                 support: np.ndarray, query: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Every arm's query prediction for one cell (v1's, v2's and v3's), and the decoding diagnostics."""
    preds, diagnostics = v2.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
    ys = visible[support]
    sl = np.hstack([x_mm, m.EYE[prev], lp, v2.tgar_input(logp_tgar)])
    post = v2.sl_fit(sl[support], ys).predict_proba(sl[query])
    if not np.array_equal(post.argmax(axis=1), preds["SL+PT"]):
        raise RuntimeError("the refitted SL+PT posteriors do not give SOTA v2's SL+PT prediction")
    alpha = np.full(len(sota_method.UNIFORM), PSEUDO_COUNT)
    prior, post_map, iterations, converged = em_prior_dirichlet(post, sota_method.UNIFORM, alpha)
    preds["SL+PT+I2b-D"], weights = f1_decode(post_map)
    diagnostics["SL+PT+I2b-D"] = {"em_iterations": iterations, "em_converged": converged,
                                  "weights": weights.tolist(), "em_prior": prior.tolist(),
                                  "support_per_class": np.bincount(ys, minlength=len(alpha)).tolist()}
    return preds, diagnostics
