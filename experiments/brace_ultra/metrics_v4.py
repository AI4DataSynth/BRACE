"""Metrics and summary statistics for BRACE-Ultra (BRACE-v4).

Strictly aligned with `interbank-rating/experiments/gad/metrics.py` and `gad_v3/wrapup/verify_second.py`.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def find_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Return the first threshold on np.linspace(0.05, 0.95, 19) maximizing Macro-F1."""
    labels = np.asarray(y)
    probs = np.asarray(p)
    best_f1, best_threshold = -1.0, -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        predictions = np.zeros_like(labels)
        predictions[probs > threshold] = 1
        macro_f1 = f1_score(labels, predictions, average="macro")
        if macro_f1 > best_f1:
            best_f1, best_threshold = float(macro_f1), float(threshold)
    return float(best_threshold)


def rec_at_k(y: np.ndarray, p: np.ndarray, node_ids: np.ndarray | None = None) -> tuple[float, int]:
    """Exact Recall@K (K = number of positive labels), tie-broken by ascending node_id."""
    labels = np.asarray(y).reshape(-1)
    probs = np.asarray(p, dtype=np.float64).reshape(-1)
    k = int(np.count_nonzero(labels == 1))
    if k <= 0:
        raise ValueError("Rec@K requires at least one positive label")
    if node_ids is None:
        node_ids = np.arange(len(labels), dtype=np.int64)
    else:
        node_ids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    order = np.lexsort((node_ids, -probs))
    return float(np.count_nonzero(labels[order[:k]] == 1) / k), k


def score_all(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    node_ids: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute AUROC, AUPRC, Macro-F1, and Rec@K in [0, 1]."""
    labels = np.asarray(y).reshape(-1)
    probs = np.asarray(p, dtype=np.float64).reshape(-1)
    rk, k = rec_at_k(labels, probs, node_ids)
    return {
        "auroc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "macro_f1": float(f1_score(labels, (probs > threshold).astype(int), average="macro")),
        "rec_at_k": rk,
        "k": k,
    }


def summarize_seeds(seed_metrics: list[dict[str, float | int]]) -> dict[str, dict[str, float | int]]:
    """Aggregate metrics across seeds reporting mean, std_ddof0, and std_ddof1 (both 0-1 and percent)."""
    if not seed_metrics:
        raise ValueError("Empty seed_metrics")
    out: dict[str, dict[str, float | int]] = {}
    for key in ("auroc", "auprc", "macro_f1", "rec_at_k"):
        vals = np.asarray([float(m[key]) for m in seed_metrics], dtype=np.float64)
        n = len(vals)
        mean = float(np.mean(vals))
        sd0 = float(np.std(vals, ddof=0))
        sd1 = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        out[key] = {
            "n": n,
            "mean": mean,
            "std_ddof0": sd0,
            "std_ddof1": sd1,
            "mean_pct": round(mean * 100.0, 4),
            "std_ddof0_pct": round(sd0 * 100.0, 4),
            "std_ddof1_pct": round(sd1 * 100.0, 4),
        }
    return out
