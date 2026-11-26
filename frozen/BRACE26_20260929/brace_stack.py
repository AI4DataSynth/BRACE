"""SOTA brace stacking and decoding.

For one episode: the component posteriors on the query and on the support (out of fold) -> mixture weights ("both"
rows) -> the linear mixture -> BCTS -> Wopt10 -> the query prediction. Each function names the development function
it is copied from. Mode "frozen" uses `certified_weights` and `bcts_exact`; mode "compat" (reproduction checks only)
uses the development BCTS `bcts_fd` with the certified weights, as in X25, and `em_weights` is kept for a unit test.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

C_ORDER = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0, float("inf"))   # analyze_step4a.C_ORDER (ties -> the later, larger c)
EM_TOL, EM_MAX_ITER = 1e-10, 1000                                  # analyze_step4a
EPS = 1e-12                                                        # explore_x6_calibration.EPS
STEPS = np.round(np.arange(-1.5, 1.5 + 1e-9, 0.05), 10)          # explore_x15_decoders
MAX_SWEEPS = 30                                                    # explore_x15_decoders
C_REF = 10.0                                                       # Wopt10
KKT_TOL, KKT_CERT = 1e-9, 1e-7                                     # mixture_weights
BCTS_GTOL, BCTS_FTOL, BCTS_MAXITER, BCTS_CERT = 1e-10, 1e-15, 15000, 1e-6   # bcts_exact
MODES = ("frozen", "compat")


# ------------------------------------------------------------------------------------------ scoring
def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    """build_strength_report.macro_f1 (explicit left-to-right sum: Python >= 3.12's sum() is compensated)."""
    total = 0.0
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * p * r / (p + r) if p + r else 0.0
    return total / k


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    """analyze_step4a.accuracy."""
    return float((pred == truth).mean())


# ------------------------------------------------------------------------------------------ mixture weights
def balanced(y: np.ndarray) -> np.ndarray:
    """explore_x18_lastq_weights.balanced: 1 / (the row's class count)."""
    return 1.0 / np.bincount(y, minlength=4)[y]


def em_weights(oofs: list, ys: np.ndarray, row_w: np.ndarray, max_iter: int = 20000) -> tuple[list[float], dict]:
    """explore_x18_lastq_weights.weights_weighted (the development EM), with its stop recorded; unit tests only."""
    own = np.clip(np.stack([np.asarray(p, np.float64)[np.arange(len(ys)), ys] for p in oofs]), 1e-12, None)
    r = row_w / row_w.sum()
    w = np.full(len(oofs), 1.0 / len(oofs))
    mixed = w @ own
    value = float(np.log(mixed) @ r)
    for it in range(max_iter):
        w = w * ((own / mixed) @ r)
        w = w / w.sum()
        mixed = w @ own
        new_value = float(np.log(mixed) @ r)
        if new_value - value <= 1e-13:
            return w.tolist(), {"solver": "em", "iterations": it + 1, "at_cap": False}
        value = new_value
    return w.tolist(), {"solver": "em", "iterations": max_iter, "at_cap": True}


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


def weight_problem(oofs: list, ys: np.ndarray, prev_posts: list | None, prev_y: np.ndarray | None
                   ) -> tuple[list, np.ndarray, np.ndarray]:
    """The "both" rows (explore_x23_stack_hssl / explore_x25_certified_hssl): the support's out-of-fold rows and the
    t-1 episode's query rows (their Y_(t-1)), each set class-balanced and normalised to one half; without a t-1
    episode (the run's first target quarter) the out-of-fold rows alone with unit weights."""
    if prev_posts is None:
        return oofs, ys, np.ones(len(ys))
    w_s, w_p = balanced(ys), balanced(prev_y)
    return ([np.vstack([a, b]) for a, b in zip(oofs, prev_posts)], np.concatenate([ys, prev_y]),
            np.concatenate([w_s / w_s.sum(), w_p / w_p.sum()]))


# ------------------------------------------------------------------------------------------ BCTS
def bcts_fd(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, dict]:
    """explore_x6_calibration.fit_calibration('BCTS') + explore_x14_stack_hs.bcts (the development solver: L-BFGS-B
    with finite-difference gradients and scipy's default tolerances; compat only)."""
    logp = np.log(np.clip(post_o, EPS, 1.0))

    def nll(theta: np.ndarray) -> float:
        inv_t = np.exp(theta[0])
        b = np.concatenate([[0.0], theta[1:]])
        return float(-log_softmax(logp * inv_t + b, axis=1)[np.arange(len(ys)), ys].mean())

    res = minimize(nll, np.zeros(4), method="L-BFGS-B")
    temp, b = float(np.exp(-res.x[0])), np.concatenate([[0.0], res.x[1:]])
    cal = np.exp(log_softmax(np.log(np.clip(post_q, EPS, 1.0)) / temp + b, axis=1))
    return cal, {"solver": "fd", "temperature": temp, "bias": b.tolist(), "nit": int(res.nit)}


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


def bcts_exact(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, dict]:
    """BCTS solved to the end: the same objective and parametrisation, L-BFGS-B with the exact gradient, gtol 1e-10,
    ftol 1e-15; refuses a final gradient above 1e-6 (max abs)."""
    logp = np.log(np.clip(post_o, EPS, 1.0))
    res = minimize(bcts_nll_grad, np.zeros(4), args=(logp, ys), jac=True, method="L-BFGS-B",
                   options={"gtol": BCTS_GTOL, "ftol": BCTS_FTOL, "maxiter": BCTS_MAXITER})
    grad = float(np.abs(bcts_nll_grad(res.x, logp, ys)[1]).max())
    if not np.isfinite(grad) or grad > BCTS_CERT:
        raise RuntimeError(f"BCTS: final gradient {grad} above {BCTS_CERT} ({res.message})")
    temp, b = float(np.exp(-res.x[0])), np.concatenate([[0.0], res.x[1:]])
    cal = np.exp(log_softmax(np.log(np.clip(post_q, EPS, 1.0)) / temp + b, axis=1))
    return cal, {"solver": "exact", "temperature": temp, "bias": b.tolist(), "nit": int(res.nit), "grad": grad,
                 "message": str(res.message)}


# ------------------------------------------------------------------------------------------ Wopt10
def map_em(post: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """analyze_step4a.map_em: EM for the query's class prior (source prior uniform), c pseudo-counts per class; returns
    the prior and the posteriors re-weighted by it (c = inf keeps the uniform prior)."""
    q = np.full(4, 0.25)
    if c == float("inf"):
        return q, post
    n = len(post)
    for _ in range(EM_MAX_ITER):
        w = post * (q / 0.25)
        w = w / w.sum(axis=1, keepdims=True)
        new = (w.sum(axis=0) + c) / (n + 4 * c)
        moved = float(np.abs(new - q).max())
        q = new
        if moved < EM_TOL:
            break
    w = post * (q / 0.25)
    return q, w / w.sum(axis=1, keepdims=True)


def expected_macro_f1(pred: np.ndarray, ref: np.ndarray) -> float:
    """explore_x9_adaptive_c.expected_macro_f1."""
    onehot = np.eye(4)[pred]
    tp = (ref * onehot).sum(axis=0)
    return float(np.mean(2 * tp / (ref.sum(axis=0) + onehot.sum(axis=0) + 1e-12)))


def expected_mf1_counts(pred: np.ndarray, ref: np.ndarray, ref_sum: np.ndarray) -> float:
    """explore_x15_decoders.expected_mf1_counts."""
    n_pred = np.bincount(pred, minlength=4).astype(np.float64)
    tp = np.bincount(pred, weights=ref[np.arange(len(pred)), pred], minlength=4)
    return float(np.mean(2 * tp / (ref_sum + n_pred + 1e-12)))


def weight_opt(cal: np.ndarray, ref: np.ndarray, w0: np.ndarray) -> np.ndarray:
    """explore_x15_decoders.weight_opt: coordinate ascent on the four class log-weights."""
    logp, ref_sum = np.log(np.clip(cal, 1e-300, None)), ref.sum(axis=0)
    logw = np.log(w0)
    best = expected_mf1_counts((logp + logw).argmax(1), ref, ref_sum)
    for _ in range(MAX_SWEEPS):
        moved = False
        for k in range(4):
            vals = []
            for step in STEPS:
                trial = logw.copy()
                trial[k] += step
                vals.append(expected_mf1_counts((logp + trial).argmax(1), ref, ref_sum))
            j = int(np.argmax(vals))
            if vals[j] > best + 1e-12:
                best, logw[k], moved = vals[j], logw[k] + STEPS[j], True
        if not moved:
            break
    return (logp + logw).argmax(1)


def wopt(cal: np.ndarray, c_ref: float = C_REF) -> tuple[np.ndarray, float]:
    """explore_x15_decoders.decoders' Wopt<c_ref> path: the c of C_ORDER whose MAP-EM argmax has the highest expected
    Macro-F1 under ref = MAP-EM(c_ref) (ties -> the larger c), then weight_opt from that c's prior / 0.25."""
    preds = {c: map_em(cal, c)[1].argmax(1) for c in C_ORDER}
    _, ref = map_em(cal, c_ref)
    score = {c: expected_macro_f1(pred, ref) for c, pred in preds.items()}
    best = max(score.values())
    chosen = [c for c in C_ORDER if score[c] == best][-1]
    return weight_opt(cal, ref, map_em(cal, chosen)[0] / 0.25), chosen


# ------------------------------------------------------------------------------------------ one episode
def stack_episode(q_posts: list, o_posts: list, ys: np.ndarray, prev_posts: list | None, prev_y: np.ndarray | None,
                  mode: str) -> dict:
    """brace on one episode: weights, mixture (explore_x23 / x25's expression, summed in component order), BCTS,
    Wopt10. Mode "frozen" uses bcts_exact; "compat" the development BCTS (bcts_fd) with the certified weights (X25)."""
    if mode not in MODES:
        raise ValueError(mode)
    if (ys < 0).any() or (prev_y is not None and (prev_y < 0).any()):
        raise ValueError("a hidden label reached the stacking")
    oofs, y_rows, row_w = weight_problem(o_posts, ys, prev_posts, prev_y)
    w, w_cert = certified_weights(oofs, y_rows, row_w)
    post_q = sum(wj * q for wj, q in zip(w, q_posts))
    post_o = sum(wj * o for wj, o in zip(w, o_posts))
    cal, b_cert = (bcts_exact if mode == "frozen" else bcts_fd)(post_q, post_o, ys)
    pred, chosen = wopt(cal)
    return {"pred": pred, "weights": w, "weights_certificate": w_cert, "bcts": b_cert, "chosen_c": chosen,
            "both_rows": prev_posts is not None}
