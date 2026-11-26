"""BRACE certified mixture, calibration, and logistic regression primitives.

Functions are copied from frozen/BRACE_2023_20260928. Only the two
class-count literals in balanced and bcts_exact are parameterized.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

EPS = 1e-12
KKT_TOL, KKT_CERT = 1e-9, 1e-7
BCTS_GTOL, BCTS_FTOL, BCTS_MAXITER, BCTS_CERT = 1e-10, 1e-15, 15000, 1e-6
TOL_FROZEN, MAX_ITER_FROZEN, MAX_ITER_COMPAT = 1e-10, 100000, 5000


def balanced(y: np.ndarray, k: int = 4) -> np.ndarray:
    """explore_x18_lastq_weights.balanced: 1 / (the row's class count)."""
    return 1.0 / np.bincount(y, minlength=k)[y]


def _objective(own: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
    return float(np.log(w @ own) @ r)


def _newton_direction(own: np.ndarray, r: np.ndarray, w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """mixture_weights.newton_direction: argmax_d g_s.d + d.H_ss.d / 2 subject to sum(d) = 0, d = 0 off s."""
    m = w @ own
    g = own[s] @ (r / m)
    a = own[s] / m
    h = -(a * r) @ a.T - 1e-13 * np.eye(len(s))
    kkt = np.zeros((len(s) + 1, len(s) + 1))
    kkt[:-1, :-1], kkt[:-1, -1], kkt[-1, :-1] = h, 1.0, 1.0
    d = np.zeros(len(w))
    d[s] = np.linalg.solve(kkt, np.concatenate([-g, [0.0]]))[:-1]
    return d


def _solve(own: np.ndarray, r: np.ndarray, max_iter: int = 1000) -> tuple[np.ndarray, dict]:
    """mixture_weights.solve: active-set Newton from equal weights; refuses to return without a KKT point."""
    k = own.shape[0]
    w = np.full(k, 1.0 / k)
    support = np.ones(k, dtype=bool)
    value = _objective(own, r, w)
    for _ in range(max_iter):
        s = np.flatnonzero(support)
        d = _newton_direction(own, r, w, s)
        step_small = np.abs(d).max() < 1e-14
        if not step_small:
            neg = np.flatnonzero(d < 0)
            ratios = -w[neg] / d[neg] if len(neg) else np.array([np.inf])
            j = int(np.argmin(ratios))
            t_max = float(ratios[j])
            t = min(1.0, t_max)
            while True:
                cand = np.clip(w + t * d, 0.0, None)
                if t == t_max:
                    cand[neg[j]] = 0.0
                new_value = _objective(own, r, cand / cand.sum())
                if new_value >= value or t < 1e-14:
                    break
                t /= 2.0
            gained = new_value - value
            if t == t_max:
                support[neg[j]] = False
            w, value = cand / cand.sum(), new_value
            if gained > 1e-15 or t == t_max:
                continue
        m = w @ own
        g = own @ (r / m)
        viol = np.where(support, -np.inf, g - 1.0)
        j = int(np.argmax(viol))
        if viol[j] > KKT_TOL:
            support[j] = True
            continue
        break
    m = w @ own
    g = own @ (r / m)
    cert = {"solver": "certified", "kkt_support": float(np.abs(g[support] - 1.0).max()),
            "kkt_rest": float((g[~support] - 1.0).max()) if (~support).any() else None,
            "objective": _objective(own, r, w), "support_size": int(support.sum())}
    if cert["kkt_support"] > KKT_CERT or (cert["kkt_rest"] is not None and cert["kkt_rest"] > KKT_CERT):
        raise RuntimeError(f"mixture weights: no KKT point reached {cert}")
    return w, cert


def certified_weights(oofs: list, ys: np.ndarray, row_w: np.ndarray) -> tuple[list[float], dict]:
    """mixture_weights.weights: weights_weighted's problem (the same clipping at 1e-12) with a KKT certificate."""
    own = np.clip(np.stack([np.asarray(p, np.float64)[np.arange(len(ys)), ys] for p in oofs]), 1e-12, None)
    w, cert = _solve(own, row_w / row_w.sum())
    return w.tolist(), cert


def bcts_nll_grad(theta: np.ndarray, logp: np.ndarray, ys: np.ndarray) -> tuple[float, np.ndarray]:
    """The BCTS objective (mean NLL of softmax(logp * exp(theta_0) + [0, theta_1..3])) and its exact gradient."""
    n = len(ys)
    inv_t = np.exp(theta[0])
    b = np.concatenate([[0.0], theta[1:]])
    ls = log_softmax(logp * inv_t + b, axis=1)
    g_z = np.exp(ls)
    g_z[np.arange(n), ys] -= 1.0
    g_z /= n
    grad = np.concatenate([[float((g_z * logp).sum() * inv_t)], g_z.sum(axis=0)[1:]])
    return float(-ls[np.arange(n), ys].mean()), grad


def bcts_exact(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray, k: int = 4) -> tuple[np.ndarray, dict]:
    """BCTS solved to the end: the same objective and parametrisation, L-BFGS-B with the exact gradient, gtol 1e-10,
    ftol 1e-15; refuses a final gradient above 1e-6 (max abs)."""
    logp = np.log(np.clip(post_o, EPS, 1.0))
    res = minimize(bcts_nll_grad, np.zeros(k), args=(logp, ys), jac=True, method="L-BFGS-B",
                   options={"gtol": BCTS_GTOL, "ftol": BCTS_FTOL, "maxiter": BCTS_MAXITER})
    grad = float(np.abs(bcts_nll_grad(res.x, logp, ys)[1]).max())
    if not np.isfinite(grad) or grad > BCTS_CERT:
        raise RuntimeError(f"BCTS: final gradient {grad} above {BCTS_CERT} ({res.message})")
    temp, b = float(np.exp(-res.x[0])), np.concatenate([[0.0], res.x[1:]])
    cal = np.exp(log_softmax(np.log(np.clip(post_q, EPS, 1.0)) / temp + b, axis=1))
    return cal, {"solver": "exact", "temperature": temp, "bias": b.tolist(), "nit": int(res.nit), "grad": grad,
                 "message": str(res.message)}


def _lr(mode: str, **kw) -> LogisticRegression:
    if mode == "frozen":
        return LogisticRegression(C=1.0, max_iter=MAX_ITER_FROZEN, tol=TOL_FROZEN, **kw)
    if mode == "compat":
        return LogisticRegression(C=1.0, max_iter=MAX_ITER_COMPAT, **kw)
    raise ValueError(mode)
