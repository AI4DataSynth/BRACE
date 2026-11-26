"""The I2b decoding of SOTA v1: EM prior re-estimation and expected-macro-F1 decoding.

Nothing here reads a label: both functions see only posteriors of the query rows.
"""
from __future__ import annotations

import numpy as np

F1_GRID = np.linspace(-2.0, 2.0, 41)


# ---------------------------------------------------------------- decoding (I2) ----------
def em_prior(post: np.ndarray, prior: np.ndarray, max_iter: int = 1000, tol: float = 1e-10):
    """Saerens-Latinne-Decaestecker EM: re-estimate the class prior of the rows of `post`
    (posteriors under training prior `prior`) and return
    (prior, re-weighted posteriors, iterations, converged)."""
    pi = prior.astype(np.float64).copy()
    adjusted = post
    for n in range(1, max_iter + 1):
        w = post * (pi / prior)
        adjusted = w / w.sum(axis=1, keepdims=True)
        new = adjusted.mean(axis=0)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            return pi, adjusted, n, True
    return pi, adjusted, max_iter, False


def expected_macro_f1(post: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 of `pred` in expectation under `post` (plug-in: E[TP], E[positives])."""
    scores = []
    for c in range(post.shape[1]):
        chosen = pred == c
        denom = post[:, c].sum() + chosen.sum()
        scores.append(2.0 * post[chosen, c].sum() / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def f1_decode(post: np.ndarray, sweeps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Class log-weights (class 0 fixed) chosen by coordinate ascent on the expected macro-F1 of
    argmax(log post + w). Uses no label: the query's own posteriors only."""
    logp = np.log(np.clip(post, 1e-12, 1.0))
    weights = np.zeros(post.shape[1])
    best = expected_macro_f1(post, (logp + weights).argmax(axis=1))
    for _ in range(sweeps):
        for c in range(1, post.shape[1]):
            for g in F1_GRID:
                trial = weights.copy()
                trial[c] = g
                value = expected_macro_f1(post, (logp + trial).argmax(axis=1))
                if value > best + 1e-12:
                    best, weights = value, trial
    return (logp + weights).argmax(axis=1), weights
