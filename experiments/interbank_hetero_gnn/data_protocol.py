"""Interbank data loaders, SHA256 verification, and episode protocol helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LAST_READABLE = "2023Q3"
ID_OFFSET = 24271
EXCLUDED = {"index", "rank_next_quarter", "srisk_ratio", "srisk_value"}
EYE = np.eye(4, dtype=np.float32)
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
TGAR_SEED = dict(zip(MODEL_SEEDS, (1234, 1235, 1236)))
FIRST_TARGET = "2017Q2"
ALL_QUARTERS = tuple(f"{y}Q{q}" for y in range(2016, 2024) for q in (1, 2, 3, 4))
DEV_YEARS = (2019, 2020, 2021, 2022)
EVAL_YEARS = (2019, 2020, 2021, 2022, 2023)


def assert_allowed_path(path: Path | str) -> Path:
    p = Path(path)
    if "fdic" in str(p).lower():
        raise PermissionError(f"path {p} is outside allowed scope")
    return p


def sha256_file(path: Path) -> str:
    p = assert_allowed_path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quarter_index(q: str) -> int:
    if len(q) != 6 or q[4] != "Q" or q[5] not in "1234":
        raise ValueError(f"not a quarter: {q!r}")
    return int(q[:4]) * 4 + int(q[5]) - 1


def shift(q: str, k: int) -> str:
    i = quarter_index(q) + k
    return f"{i // 4}Q{i % 4 + 1}"


def previous_quarter(q: str) -> str:
    return shift(q, -1)


def quarters_of(year: int) -> list[str]:
    return [f"{year}Q{q}" for q in (1, 2, 3, 4)]


def check_readable(q: str) -> None:
    if quarter_index(q) > quarter_index(LAST_READABLE):
        raise PermissionError(f"file {q} is after {LAST_READABLE}")


def verify_dataset_sha256(data_dir: Path, sha256_path: Path) -> dict[str, str]:
    data_dir = assert_allowed_path(data_dir)
    sha256_path = assert_allowed_path(sha256_path)
    expected: dict[str, str] = {}
    for line in sha256_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split()
            expected[rel] = digest
    verified: dict[str, str] = {}
    for rel, digest in sorted(expected.items()):
        q = Path(rel).stem.removeprefix("edge_")
        if quarter_index(q) > quarter_index(LAST_READABLE):
            continue
        got = sha256_file(data_dir / rel)
        if got != digest:
            raise RuntimeError(f"SHA256 mismatch on {rel}: got {got}, expected {digest}")
        verified[rel] = got
    if len(verified) != 62:
        raise RuntimeError(f"expected 62 readable CSV files <= {LAST_READABLE}, verified {len(verified)}")
    return verified


def plan(run: str) -> dict[str, str]:
    first, second = shift(run, -2), shift(run, -1)
    check_readable(first)
    check_readable(second)
    return {"train_file": first, "test_file": second}


def read_lines(path: Path) -> list[str]:
    p = assert_allowed_path(path)
    with p.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    return [line.strip("\n") for line in lines[1:]]


def node_rows(root: Path, q: str) -> list[list[str]]:
    check_readable(q)
    return [line.split(",") for line in read_lines(assert_allowed_path(root) / "nodes" / f"{q}.csv")]


def features_of(info: list[str]) -> list[float]:
    return [float(v) for v in (info[1:-3] if len(info) > 72 else info[1:-1])]


def label_of(info: list[str]) -> str:
    raw = info[-3] if len(info) > 72 else info[-1]
    return raw[:-2] if raw.endswith(".0") and raw[:-2].isdigit() else raw


def load_pair(root: Path, run: str, mode: str = "protocol") -> dict:
    root = assert_allowed_path(root)
    if mode not in ("protocol", "native"):
        raise ValueError(mode)
    p = plan(run)
    first, second = node_rows(root, p["train_file"]), node_rows(root, p["test_file"])
    index: dict[str, int] = {}
    features: list[list[float]] = []
    for info in first:
        index[info[0]] = len(index)
        features.append(features_of(info))
    for info in second:
        index[str(int(info[0]) + ID_OFFSET)] = len(index)
        features.append(features_of(info))
    if not all(0 <= int(info[0]) < ID_OFFSET for info in first + second):
        raise ValueError(f"run {run}: bank id outside [0, {ID_OFFSET})")
    if len(index) != len(first) + len(second):
        raise ValueError(f"run {run}: repeated bank id")
    if mode == "protocol":
        label_to_index = {str(k + 1): k for k in range(4)}
        labels = [label_to_index[label_of(info)] for info in first] + [-1] * len(second)
    else:
        label_to_index = {}
        labels = []
        for info in first + second:
            label_to_index.setdefault(label_of(info), len(label_to_index))
            labels.append(label_to_index[label_of(info)])
    edges: list[list[int]] = []
    for q, offset in ((p["train_file"], 0), (p["test_file"], ID_OFFSET)):
        for line in read_lines(root / "edges" / f"edge_{q}.csv"):
            start, end, _weight = line.split(",")
            if offset:
                start, end = str(int(start) + offset), str(int(end) + offset)
            elif max(int(start), int(end)) >= ID_OFFSET:
                raise ValueError(f"run {run}: edge of {q} names bank id >= {ID_OFFSET}")
            if start in index and end in index:
                edges.append([index[start], index[end]])
                edges.append([index[end], index[start]])
    return {
        "plan": p,
        "label_to_index": label_to_index,
        "n_train": len(first),
        "n_test": len(second),
        "train_ids": [info[0] for info in first],
        "test_ids": [info[0] for info in second],
        "labels": torch.LongTensor(labels),
        "features": torch.FloatTensor(features),
        "edge_index": torch.LongTensor(edges),
    }


def file_labels(root: Path, q: str) -> list[int]:
    return [int(label_of(info)) - 1 for info in node_rows(assert_allowed_path(root), q)]


def load_quarter_features(root: Path, quarter: str, ids: np.ndarray | None = None) -> dict:
    root = assert_allowed_path(root)
    check_readable(quarter)
    frame = pd.read_csv(root / "nodes" / f"{quarter}.csv").set_index("index")
    if not frame.index.is_unique:
        raise ValueError(f"duplicate bank index in {quarter}")
    ids_arr = frame.index.to_numpy() if ids is None else np.asarray(ids)
    if set(ids_arr) != set(frame.index):
        raise ValueError(f"bank universe changed in {quarter}")
    frame = frame.loc[ids_arr]
    feat_cols = [c for c in frame.columns if c not in EXCLUDED]
    if len(feat_cols) != 70:
        raise ValueError(f"expected 70 features in {quarter}, found {len(feat_cols)}")
    x = frame[feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite features in {quarter}")
    return {"quarter": quarter, "ids": ids_arr, "x": x, "features": feat_cols}


def load_quarter_graph(root: Path, quarter: str, ids: np.ndarray | None = None) -> dict:
    """Features X_quarter and undirected edge_index E_quarter from file(quarter), without opening file(quarter+1)."""
    root = assert_allowed_path(root)
    check_readable(quarter)
    feat_info = load_quarter_features(root, quarter, ids)
    ids_arr = feat_info["ids"]
    edges = pd.read_csv(root / "edges" / f"edge_{quarter}.csv")
    positions = {int(bank_id): idx for idx, bank_id in enumerate(ids_arr)}
    pairs = [(positions[int(s)], positions[int(t)]) for s, t in zip(edges.Sourceid, edges.Targetid)]
    edge_index = np.asarray([e for s, t in pairs for e in ((s, t), (t, s))], dtype=np.int64).T
    return {
        "quarter": quarter,
        "ids": ids_arr,
        "x": feat_info["x"],
        "edge_index": edge_index,
        "features": feat_info["features"],
    }


def fewshot_indices(
    labels: np.ndarray, shot_num: int = 100, seed: int = 43, train_ratio: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(len(labels))
    candidate = permutation[: int(len(labels) * train_ratio)]
    held_half = permutation[int(len(labels) * train_ratio) :]
    by_class = [np.flatnonzero(labels[candidate] == c) for c in range(4)]
    count = min(shot_num, min(map(len, by_class)))
    if count == 0:
        raise ValueError("cannot construct nonempty four-class support")
    selected, remaining = [], []
    for positions in by_class:
        positions = rng.permutation(positions)
        selected.extend(candidate[positions[:count]].tolist())
        remaining.extend(candidate[positions[count:]].tolist())
    remaining.extend(held_half.tolist())
    return tuple(np.asarray(v, dtype=np.int64) for v in (selected, remaining, held_half))


class Frames:
    """Raw CSV features (float64) and released labels per quarter in canonical bank order."""

    def __init__(self, root: Path):
        self.root = assert_allowed_path(root)
        self._x: dict[str, np.ndarray] = {}
        self._y: dict[str, np.ndarray] = {}
        self.ids = load_quarter_features(self.root, "2016Q2")["ids"]

    def x(self, quarter: str) -> np.ndarray:
        if quarter not in self._x:
            self._x[quarter] = load_quarter_features(self.root, quarter, self.ids)["x"].astype(np.float64)
        return self._x[quarter]

    def y(self, quarter: str) -> np.ndarray:
        """Y_quarter, stored as rank_next_quarter in file(quarter - 1)."""
        if quarter not in self._y:
            label_q = previous_quarter(quarter)
            check_readable(label_q)
            df = pd.read_csv(self.root / "nodes" / f"{label_q}.csv").set_index("index")
            raw_y = df.loc[self.ids, "rank_next_quarter"].to_numpy(dtype=np.float64)
            if not np.isin(raw_y, [1, 2, 3, 4]).all():
                raise ValueError(f"unexpected labels in {label_q}")
            self._y[quarter] = raw_y.astype(np.int64) - 1
        return self._y[quarter]


def training_quarters(year: int, window: str = "last3") -> list[str]:
    last = previous_quarter(f"{year}Q1")
    first = FIRST_TARGET if window == "all" else max(f"{year - 3}Q1", FIRST_TARGET)
    out = [q for q in ALL_QUARTERS if first <= q <= last]
    if not out:
        raise ValueError(f"empty training window for {year}/{window}")
    return out


def p_inputs(frames: Frames, t: str, variant: str = "lag") -> np.ndarray:
    s, s2 = previous_quarter(t), previous_quarter(previous_quarter(t))
    parts = [frames.x(s), EYE[frames.y(s)]]
    if variant == "lag":
        parts += [frames.x(s) - frames.x(s2), EYE[frames.y(s2)]]
    elif variant != "base":
        raise ValueError(variant)
    return np.hstack(parts).astype(np.float32)


def fit_p(frames: Frames, quarters: list[str], variant: str, seed: int):
    y = np.concatenate([frames.y(q) for q in quarters])
    weight = (len(y) / (4 * np.bincount(y, minlength=4)))[y]
    x = np.vstack([p_inputs(frames, q, variant) for q in quarters])
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed).fit(
        x, y, sample_weight=weight
    )


def fit_lr(x: np.ndarray, y: np.ndarray, *, balanced: bool = False, scale: bool = True):
    if (y < 0).any():
        raise ValueError("fit_lr received a hidden query label")
    scaler = StandardScaler().fit(x) if scale else None

    def tf(z: np.ndarray) -> np.ndarray:
        return scaler.transform(z) if scaler is not None else z

    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced" if balanced else None)
    clf.fit(tf(x), y)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return lambda z: clf.predict(tf(z))


def predict_cell(
    logp: np.ndarray,
    prev: np.ndarray,
    x_mm: np.ndarray,
    visible: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    recal: str = "R1",
    extras: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    onehot = EYE[prev]
    ys = visible[support]
    r_in = logp if recal == "R1" else np.hstack([logp, onehot])
    sl = np.hstack([x_mm, onehot])
    out = {
        "persistence": prev[query],
        "persistence+R": fit_lr(onehot[support], ys)(onehot[query]),
        "support_LR": fit_lr(sl[support], ys, balanced=True, scale=False)(sl[query]),
        "P": logp[query].argmax(1),
        "M1": fit_lr(r_in[support], ys)(r_in[query]),
    }
    for arm, extra in (extras or {}).items():
        both = np.hstack([r_in, extra])
        out[arm] = fit_lr(both[support], ys)(both[query])
    return out


def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    scores = []
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(scores) / k


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return int((pred == truth).sum()) / int(truth.size)
