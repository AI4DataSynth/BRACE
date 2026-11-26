"""BRACE-Ultra (BRACE-v4) KKT-Certified Mixture & Exact BCTS Stage-2 Solver.

Implements exact active-set Newton simplex optimization (`certified_weights`, KKT <= 1e-7)
and exact L-BFGS-B Bias-Corrected Temperature Scaling (`bcts_exact`, grad <= 1e-6),
supporting BOTH fair-protocol evaluation modes:
  1. Train-Only (`y_val=None`): Strictly uses `train` labels ONLY (100-label budget on Protocol B).
  2. Train+Val (`C0-Aligned`): Uses 50%/50% balanced `train_oof + val` for weights and `val` for Macro-F1 threshold.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.model_selection import StratifiedKFold

from metrics_v4 import find_threshold, score_all

EPS = 1e-12
KKT_TOL, KKT_CERT = 1e-9, 1e-7
BCTS_GTOL, BCTS_FTOL, BCTS_MAXITER, BCTS_CERT = 1e-10, 1e-15, 15000, 1e-6


def balanced(y: np.ndarray, k: int = 2) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.int64)
    return 1.0 / np.bincount(y_arr, minlength=k)[y_arr]


def row_weights(y: np.ndarray) -> np.ndarray:
    w = balanced(y, k=2)
    return w / w.sum()


def _objective(own: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
    return float(np.log(w @ own) @ r)


def _newton_direction(own: np.ndarray, r: np.ndarray, w: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = w @ own
    g = own[s] @ (r / m)
    a = own[s] / m
    h = -(a * r) @ a.T - 1e-13 * np.eye(len(s))
    kkt = np.zeros((len(s) + 1, len(s) + 1))
    kkt[:-1, :-1], kkt[:-1, -1], kkt[-1, :-1] = h, 1.0, 1.0
    d = np.zeros(len(w))
    d[s] = np.linalg.solve(kkt, np.concatenate([-g, [0.0]]))[:-1]
    return d


def _solve_simplex(own: np.ndarray, r: np.ndarray, max_iter: int = 1000) -> tuple[np.ndarray, dict]:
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
    kkt_sup = float(np.abs(g[support] - 1.0).max())
    kkt_rst = float((g[~support] - 1.0).max()) if (~support).any() else None
    max_kkt = max(kkt_sup, max(0.0, kkt_rst) if kkt_rst is not None else 0.0)
    cert = {
        "solver": "certified",
        "kkt_support": kkt_sup,
        "kkt_rest": kkt_rst,
        "max_kkt_residual": max_kkt,
        "objective": _objective(own, r, w),
        "support_size": int(support.sum()),
    }
    if cert["kkt_support"] > KKT_CERT or (cert["kkt_rest"] is not None and cert["kkt_rest"] > KKT_CERT):
        raise RuntimeError(f"mixture weights: no KKT point reached {cert}")
    return w, cert


def certified_weights(oofs: list[np.ndarray] | np.ndarray, ys: np.ndarray, row_w: np.ndarray) -> tuple[list[float], dict]:
    ys_arr = np.asarray(ys, dtype=np.int64)
    own = np.clip(np.stack([np.asarray(p, np.float64)[np.arange(len(ys_arr)), ys_arr] for p in oofs]), EPS, None)
    w, cert = _solve_simplex(own, row_w / row_w.sum())
    return w.tolist(), cert


def bcts_nll_grad(theta: np.ndarray, logp: np.ndarray, ys: np.ndarray) -> tuple[float, np.ndarray]:
    n = len(ys)
    inv_t = np.exp(theta[0])
    b = np.concatenate([[0.0], theta[1:]])
    ls = log_softmax(logp * inv_t + b, axis=1)
    g_z = np.exp(ls)
    g_z[np.arange(n), ys] -= 1.0
    g_z /= n
    grad = np.concatenate([[float((g_z * logp).sum() * inv_t)], g_z.sum(axis=0)[1:]])
    return float(-ls[np.arange(n), ys].mean()), grad


def bcts_exact(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray, k: int = 2) -> tuple[np.ndarray, dict]:
    ys_arr = np.asarray(ys, dtype=np.int64)
    logp = np.log(np.clip(post_o, EPS, 1.0))
    # Box bound theta_0 in [-10, log(10)] (T in [0.1, e^10]) prevents T -> 0+ float64 saturation to 1.0
    # when small-sample OOF happens to be linearly separable, while leaving interior solutions untouched.
    max_theta0 = float(np.log(10.0))
    bounds = [(-10.0, max_theta0)] + [(None, None)] * (k - 1)
    res = minimize(
        bcts_nll_grad,
        np.zeros(k),
        args=(logp, ys_arr),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"gtol": BCTS_GTOL, "ftol": BCTS_FTOL, "maxiter": BCTS_MAXITER},
    )
    raw_grad_vec = bcts_nll_grad(res.x, logp, ys_arr)[1]
    # Check projected gradient optimality on theta_0 (at upper/lower bound, gradient points outward) and exact bias grad
    at_upper = res.x[0] >= max_theta0 - 1e-12 and raw_grad_vec[0] <= BCTS_CERT
    at_lower = res.x[0] <= -10.0 + 1e-12 and raw_grad_vec[0] >= -BCTS_CERT
    proj_g0 = 0.0 if (at_upper or at_lower) else float(abs(raw_grad_vec[0]))
    grad = float(max(proj_g0, float(np.abs(raw_grad_vec[1:]).max())))
    if not np.isfinite(grad) or grad > BCTS_CERT:
        raise RuntimeError(f"BCTS: final projected gradient {grad} above {BCTS_CERT} ({res.message})")
    temp = float(np.exp(-res.x[0]))
    b = np.concatenate([[0.0], res.x[1:]])
    cal = np.exp(log_softmax(np.log(np.clip(post_q, EPS, 1.0)) / temp + b, axis=1))
    return cal, {
        "solver": "exact_bounded" if (at_upper or at_lower) else "exact",
        "temperature": temp,
        "bias": b.tolist(),
        "nit": int(res.nit),
        "grad": grad,
        "raw_grad_theta0": float(raw_grad_vec[0]),
        "bound_active": bool(at_upper or at_lower),
        "message": str(res.message),
    }


def apply_bcts(post: np.ndarray, bcts_params: dict) -> np.ndarray:
    return np.exp(
        log_softmax(
            np.log(np.clip(post, EPS, 1.0)) / bcts_params["temperature"] + np.asarray(bcts_params["bias"]),
            axis=1,
        )
    )


def mixture_rows(oof: np.ndarray, val: np.ndarray | None, y_train: np.ndarray, y_val: np.ndarray | None = None):
    if y_val is None:
        return oof, y_train, row_weights(y_train)
    assert val is not None
    return (
        np.concatenate((oof, val), axis=1),
        np.concatenate((y_train, y_val)),
        np.concatenate((row_weights(y_train) / 2.0, row_weights(y_val) / 2.0)),
    )


def solve_weights_and_bcts(
    oof: np.ndarray,
    y_train: np.ndarray,
    component_names: list[str] | tuple[str, ...],
    val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    *,
    uniform_weights: bool = False,
    use_bcts: bool = True,
) -> dict:
    """Fit mixture weights and BCTS parameters WITHOUT touching test posteriors or test labels."""
    m = len(component_names)
    if oof.shape[0] != m:
        raise ValueError(f"oof shape {oof.shape} mismatch with {m} components")
    if uniform_weights:
        weights = [1.0 / m] * m
        cert = {"solver": "uniform", "kkt_support": 0.0, "kkt_rest": None, "max_kkt_residual": 0.0, "support_size": m}
        fit_rows = len(y_train)
        fit_source = "uniform"
    else:
        fit_posts, fit_labels, fit_w = mixture_rows(oof, val, y_train, y_val)
        weights, cert = certified_weights(fit_posts, fit_labels, fit_w)
        fit_rows = int(len(fit_labels))
        fit_source = "train_oof" if y_val is None else "train_oof+val"

    w_arr = np.asarray(weights, dtype=np.float64)
    mixed_oof = np.tensordot(w_arr, oof, axes=1)
    if use_bcts:
        cal_oof, bcts_info = bcts_exact(mixed_oof, mixed_oof, y_train, k=2)
    else:
        cal_oof = mixed_oof
        bcts_info = {"solver": "identity", "temperature": 1.0, "bias": [0.0, 0.0], "nit": 0, "grad": 0.0}

    cal_val = None
    if val is not None:
        mixed_val = np.tensordot(w_arr, val, axes=1)
        cal_val = apply_bcts(mixed_val, bcts_info) if use_bcts else mixed_val

    if y_val is None:
        threshold = find_threshold(y_train, cal_oof[:, 1])
        threshold_source = "train_oof"
    else:
        assert cal_val is not None
        threshold = find_threshold(y_val, cal_val[:, 1])
        threshold_source = "val"

    active_indices = [i for i, w in enumerate(weights) if w > 0.0]
    return {
        "components": list(component_names),
        "weights": weights,
        "active_indices": active_indices,
        "active_components": [component_names[i] for i in active_indices],
        "certificate": cert,
        "bcts": bcts_info,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "weight_fit_rows": fit_rows,
        "weight_fit_source": fit_source,
        "bcts_fit_rows": int(len(y_train)),
        "bcts_fit_source": "train_oof" if use_bcts else "none",
        "cal_oof_p1": cal_oof[:, 1],
        "cal_val_p1": cal_val[:, 1] if cal_val is not None else None,
    }


def predict_from_fit(
    fit_state: dict,
    test_posteriors_by_idx: dict[int, np.ndarray] | np.ndarray,
    n_test: int,
) -> np.ndarray:
    """Apply fitted mixture weights and BCTS to test posteriors (supports exact KKT active-support dict!)."""
    weights = fit_state["weights"]
    mixed_test = np.zeros((n_test, 2), dtype=np.float64)
    for idx in fit_state["active_indices"]:
        w = float(weights[idx])
        if w > 0.0:
            mixed_test += w * np.asarray(test_posteriors_by_idx[idx], dtype=np.float64)
    # Normalize against tiny floating drift (~1e-16)
    mixed_test = np.clip(mixed_test, EPS, 1.0)
    mixed_test /= mixed_test.sum(axis=1, keepdims=True)
    if fit_state["bcts"]["solver"] == "identity":
        return mixed_test[:, 1]
    return apply_bcts(mixed_test, fit_state["bcts"])[:, 1]


def evaluate_s_dev_crossfit(
    oof: np.ndarray,
    val_post: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    component_names: list[str] | tuple[str, ...],
    seed: int,
    val_node_ids: np.ndarray | None = None,
    *,
    uniform_weights: bool = False,
    use_bcts: bool = True,
) -> dict:
    """Protocol S development evaluation (NEVER reads test labels!):
    1. `train_val_2fold`: Exact 2-fold validation cross-fitting as in `gad_v3/stage2.py`.
    2. `train_only`: Strictly uses `y_train` OOF for weights, BCTS, and threshold, scored on `y_val`.
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    if np.any(y_train < 0) or np.any(y_val < 0):
        raise ValueError("Development evaluation received a masked (-1) label")

    # Mode 1: Train-Only evaluated on validation set (0 val labels used in fitting!)
    fit_to = solve_weights_and_bcts(
        oof, y_train, component_names, val=None, y_val=None,
        uniform_weights=uniform_weights, use_bcts=use_bcts,
    )
    p_val_to = predict_from_fit(fit_to, val_post, len(y_val))
    metrics_to = score_all(y_val, p_val_to, fit_to["threshold"], val_node_ids)

    # Mode 2: 2-fold validation cross-fitting (`gad_v3/stage2.py` exact protocol)
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    fold_metrics = []
    max_kkt = float(fit_to["certificate"]["max_kkt_residual"])
    max_bcts = float(fit_to["bcts"]["grad"])
    mean_w = np.zeros(len(component_names), dtype=np.float64)

    for fit_idx, held_idx in splitter.split(np.zeros(len(y_val)), y_val):
        st = solve_weights_and_bcts(
            oof, y_train, component_names,
            val=val_post[:, fit_idx], y_val=y_val[fit_idx],
            uniform_weights=uniform_weights, use_bcts=use_bcts,
        )
        p_held = predict_from_fit(st, val_post[:, held_idx], len(held_idx))
        held_nids = val_node_ids[held_idx] if val_node_ids is not None else None
        m_held = score_all(y_val[held_idx], p_held, st["threshold"], held_nids)
        fold_metrics.append(m_held)
        max_kkt = max(max_kkt, float(st["certificate"]["max_kkt_residual"]))
        max_bcts = max(max_bcts, float(st["bcts"]["grad"]))
        mean_w += np.asarray(st["weights"], dtype=np.float64) / 2.0

    cf_avg = {
        k: float(np.mean([fm[k] for fm in fold_metrics]))
        for k in ("auroc", "auprc", "macro_f1", "rec_at_k")
    }
    return {
        "train_val_2fold": {
            "dev_score": float((cf_avg["auroc"] + cf_avg["macro_f1"]) / 2.0),
            "composite_3": float((cf_avg["auroc"] + cf_avg["auprc"] + cf_avg["macro_f1"]) / 3.0),
            "metrics": cf_avg,
            "mean_weights": dict(zip(component_names, mean_w.tolist())),
        },
        "train_only_on_val": {
            "dev_score": float((metrics_to["auroc"] + metrics_to["macro_f1"]) / 2.0),
            "composite_3": float((metrics_to["auroc"] + metrics_to["auprc"] + metrics_to["macro_f1"]) / 3.0),
            "metrics": metrics_to,
            "weights": dict(zip(component_names, fit_to["weights"])),
            "support_size": fit_to["certificate"]["support_size"],
        },
        "max_kkt_residual": max_kkt,
        "max_bcts_grad": max_bcts,
    }
