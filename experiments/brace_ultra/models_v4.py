"""BRACE-Ultra (BRACE-v4) Unified Stage-1 Component Pool & Positive-Anchored Context Bagging.

Supports:
- TabPFN-v2 (`ModelVersion.V2`)
- TabPFN-v2.5 (`ModelVersion.V2_5`)
- LimiX-16M (`LimiXClassifierAdapter`)
- MinMax-scaled L2 LogisticRegression (`C=1.0`, `class_weight=None`, unsupervised view bounds)
- Balanced-Subsample ExtraTrees (`n_estimators=500`, `max_features="sqrt"`)
- Optional Positive-Anchored Stratified Context Rebalancing (`PACB`) with exact Bayes prior-shift log-odds restoration.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-12


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    family: str       # "TabPFNv2", "TabPFNv25", "LimiX16M", "LR", "ET"
    view: str         # "ego", "rel_lowpass", "spec_wavelet", "joint_fusion"
    pacb: bool = False
    n_estimators: int = 8


class UnsupervisedMinMaxLR:
    """LogisticRegression on global label-free MinMax-scaled features (zero extra disk memmap needed)."""

    def __init__(self, data_min: np.ndarray, data_max: np.ndarray):
        self.data_min = np.asarray(data_min, dtype=np.float64)
        span = np.asarray(data_max, dtype=np.float64) - self.data_min
        self.scale = np.zeros_like(span)
        np.divide(1.0, span, out=self.scale, where=span > 0.0)
        self.clf = LogisticRegression(C=1.0, max_iter=100000, tol=1e-10, class_weight=None)
        self.classes_: np.ndarray | None = None

    def _transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.data_min) * self.scale

    def fit(self, x: np.ndarray, y: np.ndarray) -> "UnsupervisedMinMaxLR":
        self.clf.fit(self._transform(x), y)
        self.classes_ = self.clf.classes_
        if int(np.max(self.clf.n_iter_)) >= 100000:
            raise RuntimeError("LogisticRegression hit max_iter=100000 cap")
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._transform(x)).astype(np.float64)


class PositiveAnchoredBaggedClassifier:
    """Positive-Anchored Stratified Context Bagging (PACB) for skewed in-context learning.

    Purely data-driven (ZERO per-dataset manual rules):
    When observed positive ratio pi_fit < pos_threshold (default 0.08), partitions negatives into B disjoint
    bags so each bag paired with ALL positives has ~target_pos_density (default 0.14), averages Bayes
    prior-corrected posteriors across bags so output probabilities remain calibrated to the true prior pi_fit.
    When pi_fit >= pos_threshold, fits a single unbagged model identically.
    """

    def __init__(
        self,
        base_builder: Callable[[int], object],
        seed: int,
        pos_threshold: float = 0.08,
        target_pos_density: float = 0.14,
        max_bags: int = 5,
    ):
        self.base_builder = base_builder
        self.seed = int(seed)
        self.pos_threshold = float(pos_threshold)
        self.target_pos_density = float(target_pos_density)
        self.max_bags = int(max_bags)
        self.models: list[object] = []
        self.log_odds_shifts: list[float] = []
        self.classes_: np.ndarray | None = None
        self.n_bags: int = 1

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PositiveAnchoredBaggedClassifier":
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        pos_idx = np.flatnonzero(y_arr == 1)
        neg_idx = np.flatnonzero(y_arr == 0)
        n1, n0 = len(pos_idx), len(neg_idx)
        if n1 == 0 or n0 == 0:
            raise ValueError("Both classes required in fit")
        pi_fit = n1 / float(n1 + n0)
        self.classes_ = np.array([0, 1], dtype=np.int64)

        if pi_fit >= self.pos_threshold:
            m = self.base_builder(self.seed).fit(x_arr, y_arr)
            self.models = [m]
            self.log_odds_shifts = [0.0]
            self.n_bags = 1
            return self

        # Compute number of disjoint negative bags to reach ~target_pos_density
        ideal_neg_per_bag = max(n1, int(round(n1 * (1.0 - self.target_pos_density) / self.target_pos_density)))
        b_count = min(self.max_bags, max(2, int(round(n0 / float(ideal_neg_per_bag)))))
        rng = np.random.RandomState(self.seed + 7919)
        perm_neg = rng.permutation(neg_idx)
        neg_bags = np.array_split(perm_neg, b_count)

        true_log_odds = float(np.log(pi_fit / (1.0 - pi_fit)))
        self.models = []
        self.log_odds_shifts = []
        for b_idx, n_bag in enumerate(neg_bags):
            bag_rows = np.concatenate([pos_idx, n_bag])
            # Shuffle deterministically so class order does not bias positional preprocessing
            bag_rows = rng.permutation(bag_rows)
            m = self.base_builder(self.seed + 101 * b_idx).fit(x_arr[bag_rows], y_arr[bag_rows])
            pi_bag = n1 / float(n1 + len(n_bag))
            bag_log_odds = float(np.log(pi_bag / (1.0 - pi_bag)))
            self.models.append(m)
            self.log_odds_shifts.append(true_log_odds - bag_log_odds)
        self.n_bags = len(self.models)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_q = np.ascontiguousarray(x, dtype=np.float32)
        if self.n_bags == 1:
            return np.asarray(self.models[0].predict_proba(x_q), dtype=np.float64)
        p1_sum = np.zeros(len(x_q), dtype=np.float64)
        for m, shift in zip(self.models, self.log_odds_shifts):
            raw_p1 = np.clip(np.asarray(m.predict_proba(x_q), dtype=np.float64)[:, 1], EPS, 1.0 - EPS)
            adj_p1 = expit(logit(raw_p1) + shift)
            p1_sum += adj_p1
        p1 = p1_sum / float(self.n_bags)
        return np.column_stack([1.0 - p1, p1])


def compute_view_bounds(view: np.ndarray, block_rows: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact global column min and max without labels and with O(block_rows) RAM."""
    n = view.shape[0]
    d_min = np.full(view.shape[1], np.inf, dtype=np.float64)
    d_max = np.full(view.shape[1], -np.inf, dtype=np.float64)
    for s in range(0, n, block_rows):
        blk = np.asarray(view[s:s + block_rows], dtype=np.float64)
        d_min = np.minimum(d_min, blk.min(axis=0))
        d_max = np.maximum(d_max, blk.max(axis=0))
    return d_min, d_max


def build_estimator(
    spec: ComponentSpec,
    seed: int,
    assets: dict,
    view_bounds: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Instantiate a Stage-1 estimator for `spec`."""
    def _single(sub_seed: int):
        if spec.family == "LR":
            if view_bounds is None:
                raise ValueError("LR requires unsupervised view_bounds (min, max)")
            return UnsupervisedMinMaxLR(view_bounds[0], view_bounds[1])
        if spec.family == "ET":
            return ExtraTreesClassifier(
                n_estimators=500,
                max_features="sqrt",
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                random_state=sub_seed,
                n_jobs=assets.get("cpu_threads", 8),
            )
        if spec.family in ("TabPFNv2", "TabPFNv25"):
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            ver = ModelVersion.V2 if spec.family == "TabPFNv2" else ModelVersion.V2_5
            ckpt = assets["ckpt_v2"] if spec.family == "TabPFNv2" else assets["ckpt_v25"]
            return TabPFNClassifier.create_default_for_version(
                ver,
                model_path=str(ckpt),
                device=assets.get("device", "cuda"),
                random_state=sub_seed,
                n_estimators=spec.n_estimators,
                ignore_pretraining_limits=True,
            )
        if spec.family == "LimiX16M":
            repo_limix = Path(__file__).resolve().parents[1] / "limix"
            for cand_dir in (assets["shared_dir"], repo_limix):
                if Path(cand_dir).is_dir() and str(cand_dir) not in sys.path:
                    sys.path.insert(0, str(cand_dir))
            from limix_wrapper import LimiXClassifierAdapter, get_predictor
            pred = get_predictor(
                assets["limix_repo"],
                assets["ckpt_limix"],
                assets["limix_config"],
                device=assets.get("device", "cuda"),
            )
            return LimiXClassifierAdapter(pred, random_state=sub_seed)
        raise ValueError(f"Unknown component family: {spec.family}")

    if spec.pacb:
        return PositiveAnchoredBaggedClassifier(_single, seed=seed)
    return _single(seed)


def make_oof_folds(y_train: np.ndarray, seed: int, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    y_arr = np.asarray(y_train, dtype=np.int64)
    if np.bincount(y_arr, minlength=2).min() < n_splits:
        raise ValueError(f"Each class requires >= {n_splits} training examples, got {np.bincount(y_arr).tolist()}")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_arr)), y_arr))


def predict_in_chunks(model, view: np.ndarray, node_ids: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    ids = np.asarray(node_ids, dtype=np.int64)
    out = np.empty((len(ids), 2), dtype=np.float64)
    for start in range(0, len(ids), chunk_size):
        sub_ids = ids[start:start + chunk_size]
        x_blk = np.ascontiguousarray(view[sub_ids], dtype=np.float32)
        probs = np.asarray(model.predict_proba(x_blk), dtype=np.float64)
        out[start:start + len(sub_ids)] = probs
    if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Invalid component posterior probabilities")
    out = np.clip(out, 0.0, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def fit_oof_and_val(
    spec: ComponentSpec,
    view: np.ndarray,
    train_ids: np.ndarray,
    y_train: np.ndarray,
    val_ids: np.ndarray,
    seed: int,
    assets: dict,
    view_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    chunk_size: int = 2048,
    also_test_ids: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit 5-fold OOF on `train_ids`, full-fit on `train_ids`, and predict `val_ids` (and optionally `also_test_ids`)."""
    t0 = time.perf_counter()
    folds = make_oof_folds(y_train, seed)
    oof = np.empty((len(train_ids), 2), dtype=np.float64)
    x_train_all = np.ascontiguousarray(view[train_ids], dtype=np.float32)

    t_oof0 = time.perf_counter()
    for fit_pos, held_pos in folds:
        clf = build_estimator(spec, seed, assets, view_bounds=view_bounds)
        clf.fit(x_train_all[fit_pos], y_train[fit_pos])
        oof[held_pos] = np.asarray(clf.predict_proba(x_train_all[held_pos]), dtype=np.float64)
        del clf
    oof = np.clip(oof, 0.0, 1.0)
    oof /= oof.sum(axis=1, keepdims=True)
    oof_sec = time.perf_counter() - t_oof0

    t_full0 = time.perf_counter()
    full_clf = build_estimator(spec, seed, assets, view_bounds=view_bounds)
    full_clf.fit(x_train_all, y_train)
    fit_sec = time.perf_counter() - t_full0

    t_val0 = time.perf_counter()
    val_post = predict_in_chunks(full_clf, view, val_ids, chunk_size=chunk_size) if len(val_ids) else np.empty((0, 2), dtype=np.float64)
    val_sec = time.perf_counter() - t_val0

    arrays = {"oof": oof, "val": val_post}
    test_sec = 0.0
    if also_test_ids is not None:
        t_te0 = time.perf_counter()
        arrays["test"] = predict_in_chunks(full_clf, view, also_test_ids, chunk_size=chunk_size)
        test_sec = time.perf_counter() - t_te0

    del full_clf
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    meta = {
        "component": spec.name,
        "family": spec.family,
        "view": spec.view,
        "pacb": spec.pacb,
        "n_estimators": spec.n_estimators,
        "oof_seconds": round(oof_sec, 3),
        "fit_seconds": round(fit_sec, 3),
        "val_seconds": round(val_sec, 3),
        "test_seconds": round(test_sec, 3),
        "total_seconds": round(time.perf_counter() - t0, 3),
    }
    return arrays, meta
