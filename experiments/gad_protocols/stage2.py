"""Apply the unchanged v2 second stage on permitted development rows."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import frozen_stage2 as frozen
from .frozen_metrics import find_threshold, score


def combine(oof, query, y_fit, components, selection=None, y_selection=None):
    """Only the component list changes in the frozen implementation."""
    frozen.COMPONENTS = tuple(components)
    selection = query[:, :0] if selection is None else selection
    if y_selection is None:
        probability, _, record = frozen.combine(oof, query, query[:, :0], y_fit)
    else:
        # The first return is for selection rows; the second is for query rows.
        _, probability, record = frozen.combine(
            oof, selection, query, y_fit, y_val=y_selection
        )
    return probability, record


def evaluate_development(protocol, oof, posterior, y_fit, y_development, components, seed):
    """S: validation cross-fitting; G: calibration selection and scoring."""
    y_development = np.asarray(y_development)
    if np.any(y_development < 0) or np.any(np.asarray(y_fit) < 0):
        raise ValueError("Development evaluation received a hidden label")
    if protocol == "G":
        probability, mixture = combine(oof, posterior, y_fit, components)
        threshold = find_threshold(y_development, probability)
        metrics = score(y_development, probability, threshold)
        return {"score": (metrics["auroc"] + metrics["macro_f1"]) / 2,
                "metrics": metrics, "threshold": threshold, "mixture": mixture,
                "score_rows": len(y_development), "score_source": "calibration"}, probability
    if protocol != "S":
        raise ValueError(protocol)
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    probability = np.empty(len(y_development), dtype=np.float64)
    folds = []
    for fit, held in splitter.split(np.zeros(len(y_development)), y_development):
        frozen.COMPONENTS = tuple(components)
        selection_probability, held_probability, mixture = frozen.combine(
            oof, posterior[:, fit], posterior[:, held], y_fit, y_val=y_development[fit]
        )
        threshold = find_threshold(y_development[fit], selection_probability)
        metrics = score(y_development[held], held_probability, threshold)
        probability[held] = held_probability
        folds.append({"fit_rows": len(fit), "score_rows": len(held),
                      "fit_index": fit.tolist(), "score_index": held.tolist(),
                      "threshold": threshold, "metrics": metrics, "mixture": mixture})
    metrics = {key: float(np.mean([fold["metrics"][key] for fold in folds]))
               for key in ("auroc", "auprc", "macro_f1")}
    return {"score": (metrics["auroc"] + metrics["macro_f1"]) / 2,
            "metrics": metrics, "folds": folds, "score_rows": len(y_development),
            "score_source": "validation_two_fold"}, probability
