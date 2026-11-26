"""Wrapper exposing LimiX-16M with a sklearn-like classifier interface."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

_PREDICTOR_CACHE: dict[tuple[str, str, str, str], object] = {}


def ensure_dist_env(port: str = "29500") -> None:
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", str(port))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_limix(repo_dir: Path, config_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ensure_dist_env()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    import inference.predictor as pred_mod

    LimiXPredictor = pred_mod.LimiXPredictor
    pred_cls = (
        pred_mod.get_predictor_version("1.0")
        if not isinstance(LimiXPredictor, type) and hasattr(pred_mod, "get_predictor_version")
        else LimiXPredictor
    )
    init_sig = str(inspect.signature(pred_cls.__init__))
    predict_sig = str(inspect.signature(pred_cls.predict))
    src = inspect.getsource(pred_cls)
    return {
        "config": config,
        "config_sha256": sha256_file(config_path),
        "init_signature": init_sig,
        "predict_signature": predict_sig,
        "predictor_source_lines": src.splitlines()[:120],
    }


def get_predictor(repo_dir: Path, model_path: Path, config_path: Path, device: str = "cuda"):
    ensure_dist_env()
    repo_dir = Path(repo_dir).resolve()
    model_path = Path(model_path).resolve()
    config_path = Path(config_path).resolve()
    key = (str(repo_dir), str(model_path), str(config_path), str(device))
    if key in _PREDICTOR_CACHE:
        return _PREDICTOR_CACHE[key]
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    import torch
    from inference.predictor import LimiXPredictor

    dev = torch.device(device)
    predictor = LimiXPredictor(
        device=dev,
        model_path=str(model_path),
        inference_config=str(config_path),
    )
    predictor._limix_raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    _PREDICTOR_CACHE[key] = predictor
    return predictor


class LimiXClassifierAdapter:
    """Stateless-context wrapper matching fit(x, y) / predict_proba(x_test)."""

    def __init__(self, predictor, random_state: int = 0):
        self.predictor = predictor
        self.random_state = int(random_state)
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LimiXClassifierAdapter":
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        if x_arr.ndim != 2 or len(x_arr) != len(y_arr) or len(x_arr) == 0:
            raise ValueError(f"Invalid fit shapes: x={x_arr.shape}, y={y_arr.shape}")
        if not np.isfinite(x_arr).all():
            raise ValueError("Non-finite values in x_train")
        classes = np.unique(y_arr)
        expected = np.arange(len(classes), dtype=np.int64)
        if not np.array_equal(classes, expected):
            raise ValueError(f"Expected contiguous 0..K-1 classes, got {classes.tolist()}")
        self.x_train = x_arr
        self.y_train = y_arr.copy()
        self.classes_ = classes
        return self

    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        if self.x_train is None or self.y_train is None or self.classes_ is None:
            raise RuntimeError("Classifier must be fitted before predict_proba")
        import torch

        x_q = np.ascontiguousarray(x_test, dtype=np.float32)
        if x_q.ndim != 2 or x_q.shape[1] != self.x_train.shape[1]:
            raise ValueError(f"Invalid x_test shape {x_q.shape} for train {self.x_train.shape}")
        if not np.isfinite(x_q).all():
            raise ValueError("Non-finite values in x_test")

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        if hasattr(self.predictor, "set_inference_config"):
            raw_cfg = getattr(self.predictor, "_limix_raw_config", getattr(self.predictor, "inference_config", None))
            if raw_cfg is not None:
                self.predictor.set_inference_config(copy.deepcopy(raw_cfg), seed=self.random_state)
        elif hasattr(self.predictor, "seed"):
            self.predictor.seed = self.random_state

        with torch.no_grad():
            raw = self.predictor.predict(self.x_train, self.y_train, x_q, task_type="Classification")
        if isinstance(raw, tuple):
            raw = raw[0]
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().numpy()
        probs = np.asarray(raw, dtype=np.float64)
        n_classes = len(self.classes_)
        if probs.shape != (len(x_q), n_classes):
            raise RuntimeError(f"Unexpected LimiX output shape {probs.shape} != ({len(x_q)}, {n_classes})")
        if not np.isfinite(probs).all():
            raise RuntimeError("LimiX returned non-finite probabilities")
        min_val = float(probs.min())
        if min_val < -1e-5:
            raise RuntimeError(f"LimiX returned negative probability {min_val}")
        probs = np.clip(probs, 0.0, None)
        row_sums = probs.sum(axis=1)
        max_sum_err = float(np.abs(row_sums - 1.0).max())
        if max_sum_err > 1e-2 or float(row_sums.min()) <= 0.0:
            raise RuntimeError(f"LimiX probability row sum error {max_sum_err}")
        probs /= row_sums[:, None]
        return probs
