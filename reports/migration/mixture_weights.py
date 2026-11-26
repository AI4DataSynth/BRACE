"""Mixture weights with a certificate: maximise F(w) = sum_i r_i log(sum_k w_k a_ik) over the simplex (r >= 0, sum r = 1,
a_ik > 0 the component k's probability of row i's label). F is concave; at the maximum the KKT conditions hold with
multiplier 1: g_k = sum_i r_i a_ik / m_i equals 1 where w_k > 0 and is at most 1 where w_k = 0 (m_i = sum_k w_k a_ik).

solve() is an active-set Newton method on the faces of the simplex, from equal weights: a Newton step on the current
support (the equality-constrained quadratic model), cut at the boundary (the blocking coordinate leaves the support)
and halved until F does not decrease; when the step vanishes, the dropped coordinate that violates the KKT conditions
most comes back. It returns the weights and the certificate (max |g_k - 1| on the support, max (g_k - 1) off it, F,
the support size) and refuses to return without a KKT point. EM for mixture weights (explore_x18_lastq_weights.
weights_weighted) reaches the same maximum only in the limit; near a boundary maximum its steps become tiny.
"""
from __future__ import annotations

import numpy as np

KKT_TOL = 1e-9


def objective(own: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
    return float(np.log(w @ own) @ r)


def newton_direction(own: np.ndarray, r: np.ndarray, w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """argmax_d g_s.d + d.H_ss.d / 2 subject to sum(d) = 0, d = 0 off the support s."""
    m = w @ own
    g = own[s] @ (r / m)
    a = own[s] / m
    h = -(a * r) @ a.T - 1e-13 * np.eye(len(s))
    kkt = np.zeros((len(s) + 1, len(s) + 1))
    kkt[:-1, :-1], kkt[:-1, -1], kkt[-1, :-1] = h, 1.0, 1.0
    d = np.zeros(len(w))
    d[s] = np.linalg.solve(kkt, np.concatenate([-g, [0.0]]))[:-1]
    return d


def solve(own: np.ndarray, r: np.ndarray, max_iter: int = 1000) -> tuple[np.ndarray, dict]:
    """own: (k, n) probabilities of each row's label under each component (> 0); r: (n,) row weights summing to 1."""
    k = own.shape[0]
    w = np.full(k, 1.0 / k)
    support = np.ones(k, dtype=bool)
    value = objective(own, r, w)
    for _ in range(max_iter):
        s = np.flatnonzero(support)
        d = newton_direction(own, r, w, s)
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
                new_value = objective(own, r, cand / cand.sum())
                if new_value >= value or t < 1e-14:
                    break
                t /= 2.0
            gained = new_value - value
            if t == t_max:
                support[neg[j]] = False
            w, value = cand / cand.sum(), new_value
            if gained > 1e-15 or t == t_max:
                continue
        # the step vanished (or gains nothing): a KKT point on this face; re-admit a violating coordinate if any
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
    cert = {"kkt_support": float(np.abs(g[support] - 1.0).max()),
            "kkt_rest": float((g[~support] - 1.0).max()) if (~support).any() else None,
            "objective": objective(own, r, w), "support_size": int(support.sum())}
    if cert["kkt_support"] > 1e-7 or (cert["kkt_rest"] is not None and cert["kkt_rest"] > 1e-7):
        raise RuntimeError(f"mixture weights: no KKT point reached {cert}")
    return w, cert


def weights(oofs: list, ys: np.ndarray, row_w: np.ndarray) -> tuple[list[float], dict]:
    """explore_x18_lastq_weights.weights_weighted's problem (the same clipping at 1e-12), solved with a certificate."""
    own = np.clip(np.stack([np.asarray(p, np.float64)[np.arange(len(ys)), ys] for p in oofs]), 1e-12, None)
    w, cert = solve(own, row_w / row_w.sum())
    return w.tolist(), cert
