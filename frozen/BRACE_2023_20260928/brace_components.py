"""SOTA brace CPU components.

History models per model seed rs (P0 per year, Prec per target quarter, LightGBM configuration 47 per year) and, per
episode (t, rs, s), the five LR-based components on the query and on the support out of fold: SLP0, SLPr (SL on
[MinMax X_(t-1), onehot Y_(t-1), log p]), M2_0, M2r, Gplain (R2 on [log p, onehot Y_(t-1)]). Each function names the
development function it is copied from. Mode "frozen" fits every LogisticRegression with tol 1e-10 and max_iter 100000
and refuses one that stops at the cap; mode "compat" is the development call (sklearn's default tol, max_iter 5000),
used only by the reproduction checks.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import mainline_m1 as m

WINDOW, HALF_LIFE = 12, 4.0                 # step_v8 (Prec)
FOLDS, FOLD_SEED = 5, 0                     # step_v7.folds
SEALED_FROM = "2024Q1"                      # 2023 is the last year read
YEARS = (2019, 2020, 2021, 2022, 2023)
LGB_MAX_ROUNDS, LGB_PATIENCE, LGB_THREADS = 5000, 100, 4   # step4b_common / step4b_lgbm
LGB_FIRST_TARGET = "2017Q2"                 # step4b_common.FIRST_TARGET
CONFIG_47 = {"index": 47, "num_leaves": 60, "learning_rate": 0.009074310238971968, "min_child_samples": 9,
             "feature_fraction": 0.515046049963391, "bagging_fraction": 0.9268108935031623,
             "lambda_l1": 0.0011590944965989567, "lambda_l2": 0.0008289122800765932, "extra_trees": False,
             "window": 8, "decay": 0.8, "variant": "base"}
"""step4b_common.sample_configs()[47]: the plain LightGBM configuration chosen in part B."""
TOL_FROZEN, MAX_ITER_FROZEN, MAX_ITER_COMPAT = 1e-10, 100000, 5000
LR_COMPONENTS = ("SLP0", "SLPr", "M2_0", "M2r", "Gplain")
MODES = ("frozen", "compat")


def check_year(year: int) -> None:
    if year not in YEARS:
        raise SystemExit(f"{year}: brace's runner takes the years 2019-2023 only")


def check_quarter(t: str) -> None:
    if t >= SEALED_FROM:
        raise SystemExit(f"{t}: quarters from {SEALED_FROM} on are not read")


# ------------------------------------------------------------------------------------------ LR models
def _lr(mode: str, **kw) -> LogisticRegression:
    if mode == "frozen":
        return LogisticRegression(C=1.0, max_iter=MAX_ITER_FROZEN, tol=TOL_FROZEN, **kw)
    if mode == "compat":
        return LogisticRegression(C=1.0, max_iter=MAX_ITER_COMPAT, **kw)
    raise ValueError(mode)


def _converged(clf: LogisticRegression, mode: str, stats: dict | None) -> None:
    n = int(clf.n_iter_.max())
    cap = MAX_ITER_FROZEN if mode == "frozen" else MAX_ITER_COMPAT
    if stats is not None:
        stats["fits"] = stats.get("fits", 0) + 1
        stats["max_iter_seen"] = max(stats.get("max_iter_seen", 0), n)
    if mode == "frozen" and n >= cap:
        raise RuntimeError(f"LogisticRegression stopped at its cap ({n})")


def sl_model(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, mode: str,
             stats: dict | None = None) -> np.ndarray:
    """analyze_v8.sl_model: LR(C=1, class_weight balanced, lbfgs), unscaled."""
    if (y_train < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    clf = _lr(mode, class_weight="balanced").fit(x_train, y_train)
    _converged(clf, mode, stats)
    return clf.predict_proba(x_test)


def r2_model(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, mode: str,
             stats: dict | None = None) -> np.ndarray:
    """sota_method.r2_posteriors / analyze_v7.scaled_lr: StandardScaler + LR(C=1, lbfgs)."""
    if (y_train < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    scaler = StandardScaler().fit(x_train)
    clf = _lr(mode).fit(scaler.transform(x_train), y_train, sample_weight=None)
    _converged(clf, mode, stats)
    return clf.predict_proba(scaler.transform(x_test))


def folds(ys: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """step_v7.folds: the episode's one split of the support, shared by every component."""
    if (ys < 0).any():
        raise ValueError("a split received a hidden (query) label")
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(ys)), ys))


def out_of_fold(model, x_support: np.ndarray, ys: np.ndarray, split, mode: str, stats: dict | None) -> np.ndarray:
    """analyze_v8.own_oof / step_v7.out_of_fold: fold k's rows predicted by the model fitted on the other folds."""
    out = np.zeros((len(ys), 4))
    for train, test in split:
        out[test] = model(x_support[train], ys[train], x_support[test], mode, stats)
    return out


# ------------------------------------------------------------------------------------------ history models
class Guard:
    """step_v8.Guard: frames, refusing every feature or label of quarter `limit` or later."""

    def __init__(self, frames, limit: str):
        self.frames, self.limit, self.ids = frames, limit, frames.ids

    def x(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"features of {quarter} read while predicting {self.limit}")
        return self.frames.x(quarter)

    def y(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"labels of {quarter} read while predicting {self.limit}")
        return self.frames.y(quarter)


def back(t: str, k: int) -> str:
    for _ in range(k):
        t = m.previous_quarter(t)
    return t


def rolling_quarters(t: str) -> list[str]:
    """step_v8.rolling_quarters: the WINDOW target quarters ending at t-1, clipped at FIRST_TARGET."""
    out = [q for q in (back(t, k) for k in range(WINDOW, 0, -1)) if q >= m.FIRST_TARGET]
    if not out or max(out) >= t:
        raise RuntimeError(f"bad window for {t}: {out}")
    return out


def fit_p0(frames, year: int, seed: int) -> HistGradientBoostingClassifier:
    """The frozen P (part A's P, v7 tier 1's P0): mainline_m1.fit_p on training_quarters(year, 'last3'), inputs lag."""
    return m.fit_p(frames, m.training_quarters(year, "last3"), "lag", seed)


def fit_rec(frames, t: str, seed: int) -> HistGradientBoostingClassifier:
    """step_v8.fit_rec: Prec at target quarter t (frames must be Guard(..., t))."""
    if not (isinstance(frames, Guard) and frames.limit == t):
        raise RuntimeError(f"Prec at {t} must read the data through Guard(frames, {t})")
    quarters = rolling_quarters(t)
    y = np.concatenate([frames.y(q) for q in quarters])
    weight = (len(y) / (4 * np.bincount(y, minlength=4)))[y]
    ages = np.concatenate([np.full(len(frames.ids), m.ALL_QUARTERS.index(back(t, 1)) - m.ALL_QUARTERS.index(q))
                           for q in quarters])
    weight = weight * 0.5 ** (ages / HALF_LIFE)
    x = np.vstack([m.p_inputs(frames, q, "lag") for q in quarters])
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed).fit(
        x, y, sample_weight=weight)


def lgb_all_quarters() -> list[str]:
    """step4b_common.all_quarters."""
    return [f"{y}Q{q}" for y in range(2016, 2024) for q in (1, 2, 3, 4)]


def lgb_window_quarters(year: int, window) -> list[str]:
    """step4b_common.window_quarters: the `window` most recent target quarters up to (year-1)Q4."""
    last = f"{year - 1}Q4"
    out = [q for q in lgb_all_quarters() if LGB_FIRST_TARGET <= q <= last]
    if window != "all":
        out = out[-int(window):]
    if not out or out[-1] >= f"{year}Q1":
        raise ValueError(f"bad window for {year}: {out}")
    return out


def lgb_sample_weights(y: np.ndarray, age: np.ndarray, decay: float) -> np.ndarray:
    """step4b_common.sample_weights: decay ** age, rescaled per class to equal class totals."""
    w = decay ** age.astype(np.float64)
    totals = np.bincount(y, weights=w, minlength=4)
    if (totals <= 0).any():
        raise ValueError("a class is absent from the training rows")
    return w * (w.sum() / (4.0 * totals))[y]


def lgb_params(cfg: dict, seed: int) -> dict:
    """step4b_lgbm.lgb_params."""
    return {"objective": "multiclass", "num_class": 4, "learning_rate": cfg["learning_rate"],
            "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_child_samples"],
            "feature_fraction": cfg["feature_fraction"], "bagging_fraction": cfg["bagging_fraction"],
            "bagging_freq": 1 if cfg["bagging_fraction"] < 1.0 else 0, "lambda_l1": cfg["lambda_l1"],
            "lambda_l2": cfg["lambda_l2"], "extra_trees": cfg["extra_trees"], "num_threads": LGB_THREADS,
            "deterministic": True, "force_row_wise": True, "seed": seed, "verbose": -1}


def fit_lgbm(lgb, frames, year: int, seed: int, cfg: dict = CONFIG_47):
    """step4b_lgbm.fit for the plain family (no neighbour features): early stopping on the window's last quarter,
    then a refit on the whole window with the best round count. Returns (booster, rounds, window)."""
    quarters = lgb_window_quarters(year, cfg["window"])
    xs = [m.p_inputs(frames, q, cfg["variant"]) for q in quarters]
    x = np.vstack(xs)
    y = np.concatenate([frames.y(q) for q in quarters])
    age = np.concatenate([np.full(len(xq), len(quarters) - 1 - k) for k, xq in enumerate(xs)])
    params = lgb_params(cfg, seed)
    va = age == 0
    tr = ~va
    dtr = lgb.Dataset(x[tr], y[tr], weight=lgb_sample_weights(y[tr], age[tr], cfg["decay"]), free_raw_data=True)
    dva = lgb.Dataset(x[va], y[va], weight=lgb_sample_weights(y[va], age[va], 1.0), reference=dtr)
    probe = lgb.train(params, dtr, num_boost_round=LGB_MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(LGB_PATIENCE, verbose=False)])
    rounds = max(int(probe.best_iteration), 1)
    full = lgb.Dataset(x, y, weight=lgb_sample_weights(y, age, cfg["decay"]), free_raw_data=True)
    return lgb.train(params, full, num_boost_round=rounds), rounds, quarters


# ------------------------------------------------------------------------------------------ one episode
def lr_components(p0: np.ndarray, prec: np.ndarray, p47: np.ndarray, x_mm: np.ndarray, prev: np.ndarray,
                  support: np.ndarray, query: np.ndarray, ys: np.ndarray, split, mode: str,
                  stats: dict | None = None) -> tuple[dict, dict]:
    """The five LR-based components' query and out-of-fold posteriors (explore_x21.build, step_v8 tiers 1 and 2):
    SLP0 / SLPr = SL on [x_mm, onehot Y_(t-1), log clip(p, 1e-6)]; M2_0 / M2r / Gplain = R2 on [log clip(p, 1e-6),
    onehot Y_(t-1)] for p = P0 / Prec / LightGBM 47 (every bank's posteriors)."""
    if mode not in MODES:
        raise ValueError(mode)
    onehot = np.eye(4)[prev]
    q, o = {}, {}
    for name, p_all in (("SLP0", p0), ("SLPr", prec)):
        sl = np.hstack([x_mm, onehot, np.log(np.clip(np.asarray(p_all, np.float64), 1e-6, 1.0))])
        q[name] = sl_model(sl[support], ys, sl[query], mode, stats)
        o[name] = out_of_fold(sl_model, sl[support], ys, split, mode, stats)
    for name, p_all in (("M2_0", p0), ("M2r", prec), ("Gplain", p47)):
        r_in = np.hstack([np.log(np.clip(np.asarray(p_all, np.float64), 1e-6, 1.0)), onehot])
        q[name] = r2_model(r_in[support], ys, r_in[query], mode, stats)
        o[name] = out_of_fold(r2_model, r_in[support], ys, split, mode, stats)
    return q, o


def minmax_prev(frames, t: str) -> np.ndarray:
    """MinMaxScaler fitted and applied on X_(t-1) over every bank (float64), explore_x21.build's x_mm."""
    return MinMaxScaler().fit_transform(frames.x(m.previous_quarter(t)))
