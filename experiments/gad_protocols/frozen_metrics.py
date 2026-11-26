"""Validation threshold selection and binary anomaly detection metrics."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def find_threshold(y, p):
    """Return the first threshold attaining the largest validation macro F1."""
    labels = np.asarray(y)
    probs = np.asarray(p)
    best_f1, best_threshold = -1.0, -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        predictions = np.zeros_like(labels)
        predictions[probs > threshold] = 1
        macro_f1 = f1_score(labels, predictions, average="macro")
        if macro_f1 > best_f1:
            best_f1, best_threshold = macro_f1, threshold
    return float(best_threshold)


def score(y, p, threshold):
    """Score probabilities in [0, 1] using a threshold selected on validation data."""
    labels = np.asarray(y)
    probs = np.asarray(p)
    return {
        "auroc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "macro_f1": float(f1_score(labels, (probs > threshold).astype(int), average="macro")),
    }
