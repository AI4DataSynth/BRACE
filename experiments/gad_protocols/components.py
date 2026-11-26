"""The six fixed candidate recipes and their first-stage estimators."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
from pathlib import Path
from types import MappingProxyType

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

from .frozen_core import _lr

CHECKPOINT_SHA256 = MappingProxyType({
    "v2": "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f",
    "2.6": "0578fa56f97e11024e31735aaec2c4e7332584b7730242fbaf6c0bbd0299206a",
})
EXPECTED_VERSIONS = MappingProxyType({
    "v2": {"tabpfn": "2.0.9", "scikit-learn": "1.6.1", "torch": "2.6.0+cu124"},
    "2.6": {"tabpfn": "9.0.0", "scikit-learn": "1.9.0"},
})
CONTEXT_CAP = 10000
MIXTURE_CAP = 20000


@dataclass(frozen=True)
class Component:
    name: str
    kind: str
    view: str
    version: str | None = None


def _base(version, view):
    return (Component(f"TabPFN-{version}-ego", "TabPFN", "ego", version),
            Component(f"TabPFN-{version}-{view}", "TabPFN", view, version),
            Component("LR-ego", "LR", "ego"), Component(f"LR-{view}", "LR", view))


_c0, _c1, _c2 = _base("v2", "graph"), _base("2.6", "graph"), _base("2.6", "graph+")
_c3 = _c2 + (Component("ExtraTrees-graph+", "ExtraTrees", "graph+"),)
_c4 = _base("2.6", "graph+label") + (Component("ExtraTrees-graph+label", "ExtraTrees", "graph+label"),)
CANDIDATES = MappingProxyType({"C0": _c0, "C1": _c1, "C2": _c2, "C3": _c3,
                               "C4": _c4, "C5": _c4 + (Component("ExtraTrees-ego", "ExtraTrees", "ego"),)})


def stratified_cap(ids, labels, cap, seed):
    """Sample only when necessary, stratified with a fixed run seed."""
    ids = np.asarray(ids, dtype=np.int64)
    if cap < 2:
        raise ValueError("Cap must retain both classes")
    visible = np.asarray(labels)[ids]
    if not np.isin(visible, [0, 1]).all() or len(np.unique(visible)) != 2:
        raise ValueError("Sampling requires two observed classes")
    if len(ids) <= cap:
        return ids.copy()
    selected, _ = train_test_split(ids, train_size=int(cap), stratify=visible, random_state=seed)
    return selected


def validate_environment(version, checkpoint):
    """Refuse a version/checkpoint substitution before model construction."""
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS[version]}
    for name, expected in EXPECTED_VERSIONS[version].items():
        if versions[name] != expected:
            raise RuntimeError(f"{name}: {versions[name]} != {expected}")
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != CHECKPOINT_SHA256[version]:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: {actual}")
    return {"versions": versions, "checkpoint_sha256": actual}


def make_component(component, seed, checkpoint=None):
    if component.kind == "LR":
        return _lr("frozen", class_weight=None)
    if component.kind == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                                    class_weight="balanced_subsample", random_state=seed, n_jobs=4)
    if component.kind != "TabPFN":
        raise ValueError(component.kind)
    validate_environment(component.version, checkpoint)
    from tabpfn import TabPFNClassifier
    if component.version == "v2":
        import torch
        return TabPFNClassifier(model_path=str(checkpoint), device="cuda", random_state=seed,
                                n_jobs=4, n_estimators=4, inference_precision=torch.float32)
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_6, model_path=str(checkpoint), device="cuda", random_state=seed)
