"""Unchanged v2 second-stage functions; component names are supplied by the caller."""
import numpy as np
from scipy.special import log_softmax
from .frozen_core import EPS, balanced, bcts_exact, certified_weights
COMPONENTS = ()

def row_weights(y_train):
    weights = balanced(y_train, k=2)
    return weights / weights.sum()


def apply_bcts(post, parameters):
    return np.exp(log_softmax(np.log(np.clip(post, EPS, 1.0)) / parameters["temperature"]
                             + np.asarray(parameters["bias"]), axis=1))


def mixture_rows(oof, val, y_train, y_val=None):
    """D11: each class-balanced half has mass 1/2 in v2."""
    if y_val is None:
        return oof, y_train, row_weights(y_train)
    return (np.concatenate((oof, val), axis=1), np.concatenate((y_train, y_val)),
            np.concatenate((row_weights(y_train) / 2, row_weights(y_val) / 2)))


def combine(oof, val, test, y_train, selected=None, y_val=None):
    indices = list(range(len(oof))) if selected is None else selected
    chosen_oof = oof[indices]
    fit_posts, fit_labels, fit_weights = mixture_rows(chosen_oof, val[indices], y_train, y_val)
    weights, certificate = certified_weights(list(fit_posts), fit_labels, fit_weights)
    mixed_oof = np.tensordot(weights, chosen_oof, axes=1)
    mixed_val = np.tensordot(weights, val[indices], axes=1)
    mixed_test = np.tensordot(weights, test[indices], axes=1)
    calibrated_val, calibration = bcts_exact(mixed_val, mixed_oof, y_train, k=2)
    calibrated_test = apply_bcts(mixed_test, calibration)
    return calibrated_val[:, 1], calibrated_test[:, 1], {
        "components": [COMPONENTS[i] for i in indices], "weights": weights,
        "certificate": certificate, "bcts": calibration,
        "weight_fit_rows": len(fit_labels), "bcts_fit_rows": len(y_train),
        "bcts_fit_source": "train_oof", "weight_fit_source": "train_oof" if y_val is None else "train_oof+val"}
