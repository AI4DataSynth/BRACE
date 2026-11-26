"""Offline graph loading and label boundaries for the two fixed protocols."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
G_SPLIT = {"train_ratio": 0.01, "val_ratio": 0.495, "test_ratio": 0.495, "seed": 42}


@dataclass
class DevelopmentData:
    features: np.ndarray
    relations: dict[str, sp.csr_matrix]
    labels: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    fit: np.ndarray
    calibration: np.ndarray
    metadata: dict

    @property
    def dataset(self):
        return self.metadata["dataset"]

    @property
    def protocol(self):
        return self.metadata["protocol"]


def normalize_labels(raw) -> np.ndarray:
    """SignGAD: one-hot argmax precedes binary conversion, including ties."""
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    labels = np.asarray(raw)
    if labels.ndim == 2 and labels.shape[0] > 1 and labels.shape[1] > 1:
        labels = np.argmax(labels, axis=1)
    else:
        labels = labels.reshape(-1)
    return (labels > 0).astype(np.int64)


def create_g_masks(labels, split_config=None):
    config = G_SPLIT if split_config is None else split_config
    indices = np.arange(labels.shape[0])
    train_idx, temp_idx, _, y_temp = train_test_split(
        indices, labels, train_size=float(config["train_ratio"]), stratify=labels,
        random_state=int(config["seed"]))
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=float(config["val_ratio"]) / (1.0 - float(config["train_ratio"])),
        stratify=y_temp, random_state=int(config["seed"]))
    masks = [np.zeros(labels.shape[0], dtype=bool) for _ in range(3)]
    for mask, ids in zip(masks, (train_idx, val_idx, test_idx)):
        mask[ids] = True
    return tuple(masks)


def make_indices(labels, dataset, protocol, existing_masks=None):
    """Create fixed data indices; model seeds never alter a protocol's split."""
    if protocol == "G":
        masks = create_g_masks(labels) if existing_masks is None else existing_masks
        train, val, test = (np.flatnonzero(mask) for mask in masks)
        refit, calibration = train_test_split(
            val, train_size=0.5, stratify=labels[val], random_state=59)
        fit_mask = masks[0].copy()
        fit_mask[refit] = True
        calibration_mask = np.zeros_like(masks[1], dtype=bool)
        calibration_mask[calibration] = True
        return train, val, test, np.flatnonzero(fit_mask), np.flatnonzero(calibration_mask)
    if protocol != "S":
        raise ValueError(f"Unknown protocol {protocol}")
    ids = np.arange(3305, len(labels)) if dataset == "amazon" else np.arange(len(labels))
    train, rest = train_test_split(
        ids, stratify=labels[ids], train_size=0.0001 if dataset == "tsocial" else 0.01,
        random_state=2, shuffle=True)
    val, test = train_test_split(rest, stratify=labels[rest], test_size=0.67,
                                 random_state=2, shuffle=True)
    return train, val, test, train.copy(), val.copy()


def dataset_file(data_dir, dataset):
    root = Path(data_dir)
    if root.is_file():
        return root
    filename = {"amazon": "Amazon.mat", "yelp": "YelpChi.mat",
                "tfinance": "tfinance", "tsocial": "tsocial"}[dataset]
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one local {filename}, found {len(matches)}")
    return matches[0]


def _read_raw(path, dataset):
    """Private loading boundary. Raw labels never escape a development loader."""
    if dataset in ("amazon", "yelp"):
        raw = scipy.io.loadmat(path)
        x = raw["features"]
        x = x.toarray() if sp.issparse(x) else x
        features = np.asarray(x, dtype=np.float32)
        labels = normalize_labels(raw["label"])
        relations = {name: sp.csr_matrix(value, dtype=np.float32).T.tocsr()
                     for name, value in raw.items() if name.startswith("net_")}
        if not relations:
            raise ValueError("Expected relation matrices with net_ names")
        return features, labels, dict(sorted(relations.items())), None
    from dgl.data.utils import load_graphs

    graphs, _ = load_graphs(str(path))
    graph = graphs[0]
    feature_key = "feature" if "feature" in graph.ndata else "features"
    features = graph.ndata[feature_key].numpy().astype(np.float32)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    labels = normalize_labels(graph.ndata["label"])
    mask_keys = ("train_mask", "val_mask", "test_mask")
    masks = tuple(graph.ndata[key].numpy().reshape(-1).astype(bool)
                  for key in mask_keys) if all(key in graph.ndata for key in mask_keys) else None
    src, dst = graph.edges(order="eid")
    n = graph.num_nodes()
    adjacency = sp.csr_matrix((np.ones(len(src), dtype=np.float32),
                               (dst.numpy(), src.numpy())), shape=(n, n))
    # The DGL object is deliberately not retained, including any node label aliases.
    for key in list(graph.ndata):
        graph.ndata.pop(key)
    return features, labels, {"homo": adjacency}, masks


def _load(data_dir, dataset, protocol, *, development):
    if dataset not in DATASETS or protocol not in ("S", "G"):
        raise ValueError((dataset, protocol))
    path = dataset_file(data_dir, dataset)
    features, labels, relations, existing = _read_raw(path, dataset)
    if protocol == "S" and dataset == "tfinance":
        labels[27028] = 0
    train, val, test, fit, calibration = make_indices(
        labels, dataset, protocol, existing if protocol == "G" else None)
    metadata = {"dataset": dataset, "protocol": protocol, "source_filename": path.name,
                "nodes": len(features), "feature_dim": features.shape[1],
                "relations": list(relations), "development": development,
                "split_seed": 42 if protocol == "G" else 2,
                "refit_split_seed": 59 if protocol == "G" else None,
                "used_existing_masks": protocol == "G" and existing is not None}
    if development:
        visible = np.zeros(len(labels), dtype=bool)
        visible[fit] = True
        visible[calibration] = True
        labels[~visible] = -1
    return DevelopmentData(features, relations, labels, train, val, test, fit, calibration, metadata)


def load_development(data_dir, dataset, protocol):
    return _load(data_dir, dataset, protocol, development=True)


def load_formal(data_dir, dataset, protocol):
    """Explicit evaluation boundary; never used by the development entry point."""
    return _load(data_dir, dataset, protocol, development=False)
