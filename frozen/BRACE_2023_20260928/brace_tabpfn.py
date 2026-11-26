"""SOTA brace TabPFN components.

TabPFN v2: tabpfn 2.0.9 with scikit-learn 1.6.1, the pinned v2 checkpoint, n_estimators 4 (the library default),
random_state = the model seed rs, device cuda, n_jobs 4. Per episode and rs, each structure gives query posteriors
(context: history rows if any + the whole support) and out-of-fold posteriors on the support (fold k predicted from
history + the support outside fold k, on the CPU stage's saved split):
   lag   support rows of P's inputs [X_(t-1), onehot Y_(t-1), X_(t-1) - X_(t-2), onehot Y_(t-2)]
         (step4b_tabpfn / explore_x2_tabpfn_oof);
   sl    support rows of [MinMax X_(t-1), onehot Y_(t-1)] (the same two scripts);
   hs1   every bank's lag row for target quarter t-1 (label Y_(t-1), column 0) + the support's lag rows (column 1);
         the query's rows carry column 1 (step4c_tabpfn_hs / explore_x8_tabpfn_ctx_oof);
   hssl  hs1's construction with the sl rows (explore_x22_tabpfn_hssl).
Context rows are stacked history first, then the support in the episode's order, as the source scripts stack them;
no label of quarter t other than the support's is read.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler

import mainline_m1 as m

STRUCTURES = ("lag", "sl", "hs1", "hssl")
N_ESTIMATORS, THREADS = 4, 4
CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
TABPFN_VERSION, SKLEARN_VERSION = "2.0.9", "1.6.1"


def sl_rows(frames, q: str) -> np.ndarray:
    """explore_x22_tabpfn_hssl.sl_rows / step4b_tabpfn's "sl": [MinMax X_(q-1) over every bank, onehot Y_(q-1)]."""
    prev_q = m.previous_quarter(q)
    return np.hstack([MinMaxScaler().fit_transform(frames.x(prev_q)), m.EYE[frames.y(prev_q)]])


def inputs(frames, t: str, structure: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(every bank's rows of quarter t [+ column 1], the history rows [+ column 0] or None, their labels or None)."""
    if structure == "lag":
        return m.p_inputs(frames, t, "lag"), None, None
    if structure == "sl":
        return sl_rows(frames, t), None, None
    q = m.previous_quarter(t)
    if q >= t:
        raise RuntimeError(f"history quarter {q} is not before {t}")
    if structure == "hs1":
        x_t, x_h = m.p_inputs(frames, t, "lag"), m.p_inputs(frames, q, "lag")
    elif structure == "hssl":
        x_t, x_h = sl_rows(frames, t), sl_rows(frames, q)
    else:
        raise ValueError(structure)
    y_h = frames.y(q)
    if (y_h < 0).any():
        raise RuntimeError(f"{t}: a history label is hidden")
    return (np.hstack([x_t, np.ones((len(x_t), 1))]), np.hstack([x_h, np.zeros((len(x_h), 1))]), y_h)


def model(ckpt: str, rs: int):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(model_path=ckpt, device="cuda", random_state=rs, n_jobs=THREADS,
                            n_estimators=N_ESTIMATORS)


def _context(x_h, y_h, xs, ys, rows):
    if x_h is None:
        return xs[rows], ys[rows]
    return np.vstack([x_h, xs[rows]]), np.concatenate([y_h, ys[rows]])


def _fit(ckpt: str, rs: int, x: np.ndarray, y: np.ndarray, where: str):
    clf = model(ckpt, rs).fit(x, y)
    if list(clf.classes_) != [0, 1, 2, 3]:
        raise RuntimeError(f"{where}: classes {clf.classes_}")
    return clf


def query_and_oof(ckpt: str, rs: int, x_t: np.ndarray, x_h, y_h, support: np.ndarray, query: np.ndarray,
                  ys: np.ndarray, split, where: str) -> tuple[np.ndarray, np.ndarray]:
    """The structure's query posteriors and out-of-fold posteriors for one episode and model seed."""
    if (ys < 0).any():
        raise RuntimeError("the context received a hidden (query) label")
    xs = x_t[support]
    clf = _fit(ckpt, rs, *_context(x_h, y_h, xs, ys, np.arange(len(ys))), where)
    post = clf.predict_proba(x_t[query]).astype(np.float64)
    oof = np.zeros((len(ys), 4))
    for k, (train, test) in enumerate(split):
        clf = _fit(ckpt, rs, *_context(x_h, y_h, xs, ys, train), f"{where}/fold {k}")
        oof[test] = clf.predict_proba(xs[test]).astype(np.float64)
    return post, oof


def repeat_difference(ckpt: str, rs: int, x_t: np.ndarray, x_h, y_h, support: np.ndarray, query: np.ndarray,
                      ys: np.ndarray, post: np.ndarray) -> float:
    """The largest difference of a repeated query prediction (the GPU's own repeat noise, recorded per structure)."""
    clf = _fit(ckpt, rs, *_context(x_h, y_h, x_t[support], ys, np.arange(len(ys))), "repeat")
    return float(np.abs(clf.predict_proba(x_t[query]).astype(np.float64) - post).max())
