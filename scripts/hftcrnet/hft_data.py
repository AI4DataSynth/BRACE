"""Data for the HFTCRNet port: upstream's parsing (upstream/utils.py) with the label file chosen.

Upstream `load_data_for_quarter(q)` reads features and edges of file(q) but the label and SRISK of
file(q+1). Our protocol's target t is Y_t = file(t-1).rank_next_quarter, and every bank sees the
features and edges of files <= t-1. The port therefore has two alignments:

  protocol  a window ending at file(q) is labelled by file(q) itself (= Y_(q+1)); the model for
            target t trains on files [t-8, t-2] labelled by file(t-2) and predicts from files
            [t-7, t-1]. Nothing of the predicted window's label is read.
  native    upstream's: labelled by file(q+1). Used only to reproduce the official table.

Files after LAST_READABLE are refused.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

LAST_READABLE = "2023Q3"   # file 2023Q3 labels the last target, 2023Q4
STEPS = 7
"""run.sh: time_steps=7."""


def quarter_index(q: str) -> int:
    if len(q) != 6 or q[4] != "Q" or q[5] not in "1234":
        raise ValueError(f"not a quarter: {q!r}")
    return int(q[:4]) * 4 + int(q[5]) - 1


def shift(q: str, k: int) -> str:
    i = quarter_index(q) + k
    return f"{i // 4}Q{i % 4 + 1}"


def check_readable(q: str) -> None:
    if quarter_index(q) > quarter_index(LAST_READABLE):
        raise PermissionError(f"file {q} is after {LAST_READABLE}")


def read_rows(path: Path) -> list[list[str]]:
    """Upstream's reader: skip the header line, strip the newline, split on commas."""
    with open(path, "r") as f:
        lines = f.readlines()
    return [line.strip("\n").split(",") for line in lines[1:]]


def scale_features(features: torch.Tensor, scaling: str = "power") -> torch.Tensor:
    """Upstream: z-score over every bank of the quarter, then sign * |x| ** 1.2."""
    features = (features - features.mean(dim=0, keepdims=True)) / features.std(dim=0, keepdims=True)
    if scaling == "power":
        features = torch.sign(features) * torch.abs(features) ** 1.2
    elif scaling == "minmax":
        fmin = features.min(dim=0, keepdims=True).values
        fmax = features.max(dim=0, keepdims=True).values
        features = (features - fmin) / (fmax - fmin)
    return features


def load_file(root: Path, q: str) -> dict:
    """Scaled features [N, 70] and the undirected edge index [2, 2E] of file(q), as upstream."""
    check_readable(q)
    rows = read_rows(root / "nodes" / f"{q}.csv")
    index = {}
    for r in rows:
        index[r[0]] = len(index)
    # 74-column files: index, 70 features, label, 2 SRISK; the 72-column files (2023Q2, 2023Q3) lack the SRISK pair
    features = torch.FloatTensor([[float(v) for v in (r[1:-3] if len(r) > 72 else r[1:-1])] for r in rows])
    edge_index = []
    for start, end, _weight in read_rows(root / "edges" / f"edge_{q}.csv"):
        if start in index and end in index:
            edge_index.append([index[start], index[end]])
            edge_index.append([index[end], index[start]])
    return {"ids": [r[0] for r in rows], "features": scale_features(features),
            "edge_index": torch.LongTensor(edge_index).t().contiguous()}


def load_labels(root: Path, q: str) -> dict:
    """rank_next_quarter - 1 and SRISK of file(q), parsed as upstream parses its Target file."""
    check_readable(q)
    labels, sriskrs, sriskvs, masks = [], [], [], []
    for r in read_rows(root / "nodes" / f"{q}.csv"):
        label, sriskr, sriskv = r[-3:] if len(r) > 72 else (r[-1], "", "")      # 72 columns: no SRISK (masked)
        sriskr = float(sriskr) if sriskr != "" else np.nan
        sriskv = float(sriskv) if sriskv != "" else np.nan
        labels.append(int(label[:-2] if label.endswith(".0") and label[:-2].isdigit() else label) - 1)   # "3.0" (FDIC) = "3"
        sriskrs.append(sriskr)
        sriskvs.append(sriskv)
        masks.append(0 if np.isnan(sriskr) else 1)
    sriskrs, sriskvs, masks = torch.FloatTensor(sriskrs), torch.FloatTensor(sriskvs), torch.LongTensor(masks)
    sriskrs = sriskrs / 100
    sriskvs = (sriskvs - sriskvs[masks == 1].mean()) / sriskvs[masks == 1].std()
    return {"labels": torch.LongTensor(labels), "sriskr": sriskrs, "sriskv": sriskvs, "mask": masks}


def window_files(last: str, steps: int = STEPS) -> list[str]:
    return [shift(last, k) for k in range(-(steps - 1), 1)]


def load_window(root: Path, last: str, steps: int = STEPS) -> dict:
    """X [N, steps, 70] and the per-step edge indices for the files ending at `last`."""
    per = [load_file(root, q) for q in window_files(last, steps)]
    if any(p["ids"] != per[0]["ids"] for p in per):
        raise RuntimeError("the node files of the window disagree on the row order")
    return {"ids": per[0]["ids"], "x": torch.stack([p["features"] for p in per], dim=1),
            "edges": [p["edge_index"] for p in per], "files": window_files(last, steps)}


def plan(target: str, mode: str) -> dict:
    """Files of the training and prediction windows and their label files.

    protocol: our target t -> train [t-8, t-2] labelled by file(t-2), predict [t-7, t-1], no label.
    native:   official column T -> run.sh: train [T-8, T-2] labelled by file(T-1), test [T-7, T-1]
              labelled by file(T)."""
    train_last, test_last = shift(target, -2), shift(target, -1)
    if mode == "protocol":
        return {"train_last": train_last, "train_label": train_last, "test_last": test_last, "test_label": None}
    if mode == "native":
        return {"train_last": train_last, "train_label": shift(train_last, 1), "test_last": test_last,
                "test_label": shift(test_last, 1)}
    raise ValueError(mode)
