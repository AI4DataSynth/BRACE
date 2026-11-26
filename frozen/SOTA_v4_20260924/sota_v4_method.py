"""SOTA v4: SL+PT+D, SOTA v3 without its decoding step.

One episode cell (target quarter t, HGB seed i, support seed s):
  SL+PT     as in SOTA v2 and v3: LogisticRegression(C=1, class_weight balanced, lbfgs, max_iter 5000), unscaled,
            on [MinMax(X_(t-1)) over every bank of the quarter, onehot Y_(t-1), log p_P of HGB seed i, lp_T of the
            TGAR protocol run of seed 1234+i, epoch 2000], fitted on the support;
  SL+PT+D   SL+PT's query posteriors -> MAP-EM re-estimate of the query's class prior (training prior uniform;
            the M-step adds 100 pseudo-counts to every class) -> argmax of the adjusted posteriors.
  SL+P+D    the fallback where TGAR cannot run: the same with lp_T left out of the SL input, i.e. SL+P's
            posteriors -> MAP-EM (100) -> argmax. Reported beside the main arm so that its call chain is frozen
            and reproduced before any dataset needs it.
SOTA v3 (SL+PT+I2b-D) decodes the same adjusted posteriors with expected-macro-F1 coordinate ascent; v4 takes
their argmax instead. Beside it, every arm of SOTA v3 (sota_v3_method.predict_cell, unchanged): SOTA v1's and v2's
arms and SL+PT+I2b-D. SL+PT's posteriors are refitted here with the same call; their argmax must equal SL+PT's
prediction, and their MAP-EM prior must equal the one SL+PT+I2b-D reports. Labels are read only through `visible`
(query rows are -1). The calls are the ones vehicle19 made for its arm abl-F1 and vehicle20 for its arm v4-abl-T,
so the package reproduces both to the bit.
"""
from __future__ import annotations

import numpy as np

import mainline_m1 as m
import sota_method
import sota_v2_method as v2
import sota_v3_method as v3

MAIN = "SL+PT+D"
FALLBACK = "SL+P+D"
ARMS = v3.ARMS + (MAIN, FALLBACK)
PSEUDO_COUNT = v3.PSEUDO_COUNT
TGAR_SEED = v3.TGAR_SEED


def map_argmax(post: np.ndarray) -> tuple[np.ndarray, dict]:
    """v4's decision step on query posteriors: MAP-EM (uniform training prior, PSEUDO_COUNT per class), then argmax."""
    alpha = np.full(len(sota_method.UNIFORM), PSEUDO_COUNT)
    prior, adjusted, iterations, converged = v3.em_prior_dirichlet(post, sota_method.UNIFORM, alpha)
    return adjusted.argmax(axis=1), {"em_iterations": iterations, "em_converged": converged,
                                     "em_prior": prior.tolist()}


def predict_fallback(lp: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray, support: np.ndarray,
                     query: np.ndarray) -> tuple[np.ndarray, dict]:
    """SL+P+D, the fallback where TGAR cannot run: the SL model on [MinMax(X_(t-1)), onehot Y_(t-1), log p_P],
    fitted on the support, then map_argmax. It takes no TGAR input at all."""
    ys = visible[support]
    sl = np.hstack([x_mm, m.EYE[prev], lp])
    return map_argmax(v2.sl_fit(sl[support], ys).predict_proba(sl[query]))


def predict_cell(lp: np.ndarray, logp_tgar: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray,
                 support: np.ndarray, query: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Every arm's query prediction for one cell (v1's, v2's, v3's, v4's and its fallback), and the diagnostics."""
    preds, diagnostics = v3.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
    ys = visible[support]
    sl = np.hstack([x_mm, m.EYE[prev], lp, v2.tgar_input(logp_tgar)])
    post = v2.sl_fit(sl[support], ys).predict_proba(sl[query])
    if not np.array_equal(post.argmax(axis=1), preds["SL+PT"]):
        raise RuntimeError("the refitted SL+PT posteriors do not give SOTA v2's SL+PT prediction")
    preds[MAIN], diag = map_argmax(post)
    if diag["em_prior"] != diagnostics["SL+PT+I2b-D"]["em_prior"]:
        raise RuntimeError("MAP-EM on the refitted posteriors gives a prior other than SOTA v3's")
    diagnostics[MAIN] = {**diag, "support_per_class": np.bincount(ys, minlength=len(sota_method.UNIFORM)).tolist()}
    preds[FALLBACK], diagnostics[FALLBACK] = predict_fallback(lp, prev, x_mm, visible, support, query)
    return preds, diagnostics
