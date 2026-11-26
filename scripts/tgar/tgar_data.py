"""Data for the TGAR port: upstream's parsing (upstream/utils.py `load_data`) with the labels chosen.

Upstream's run (Y, Q) = T builds one graph from file(T-2) (first half, training) and file(T-1) (second half, test,
ids shifted by 24271) with the two edge lists kept apart, so the graph is two disjoint copies. Every node carries
its own file's rank_next_quarter.

  protocol  our target t is upstream's run t. The first half is labelled by file(t-2) (= Y_(t-1), known at t);
            the second half's label (file(t-1), = Y_t) is never read: its `y` is -1, so any loss that reached
            a test node would fail. Classes are rank - 1 (0..3), as in the frames.
  native    upstream's labels for both halves and upstream's `label_to_index` (order of first appearance).
            Tests only: shows that the port trains exactly as train.py does.

Files after LAST_READABLE are refused.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

LAST_READABLE = "2023Q3"   # file 2023Q3 labels the last target, 2023Q4
ID_OFFSET = 24271
"""utils.load_data shifts second-file ids by this before matching edges; the halves stay apart only while every
bank id is below it, which load_pair checks."""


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


def plan(run: str) -> dict:
    """utils.load_data's files for run T: content1 = file(T-2), content2 = file(T-1)."""
    first, second = shift(run, -2), shift(run, -1)
    check_readable(first)
    check_readable(second)
    return {"train_file": first, "test_file": second}


def read_lines(path: Path) -> list[str]:
    """Upstream's reader: every line after the header, newline stripped."""
    with open(path, "r") as f:
        lines = f.readlines()
    return [line.strip("\n") for line in lines[1:]]


def node_rows(root: Path, q: str) -> list[list[str]]:
    check_readable(q)
    return [line.split(",") for line in read_lines(root / "nodes" / f"{q}.csv")]


def features_of(info: list[str]) -> list[float]:
    """utils.load_data: node_info[1:-3] for the 74-column files, node_info[1:-1] otherwise."""
    return [float(v) for v in (info[1:-3] if len(info) > 72 else info[1:-1])]


def label_of(info: list[str]) -> str:
    """The label field as upstream's integer string: a float label ("3.0", FDIC panel) reads as "3"."""
    raw = info[-3] if len(info) > 72 else info[-1]
    return raw[:-2] if raw.endswith(".0") and raw[:-2].isdigit() else raw


def load_pair(root: Path, run: str, mode: str) -> dict:
    """Features [2N, F], edge list [E, 2] (as load_data returns it) and labels [2N] for run `run`."""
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
        raise ValueError(f"run {run}: a bank id outside [0, {ID_OFFSET}); upstream keeps the two halves apart by "
                         f"shifting the second file's ids by {ID_OFFSET}")
    if len(index) != len(first) + len(second):
        raise ValueError(f"run {run}: a bank id repeats within a file")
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
            elif max(int(start), int(end)) >= ID_OFFSET:      # would be matched to a bank of the second half
                raise ValueError(f"run {run}: an edge of file {q} names a bank id >= {ID_OFFSET}")
            if start in index and end in index:
                edges.append([index[start], index[end]])
                edges.append([index[end], index[start]])
    return {"plan": p, "label_to_index": label_to_index, "n_train": len(first), "n_test": len(second),
            "train_ids": [info[0] for info in first], "test_ids": [info[0] for info in second],
            "labels": torch.LongTensor(labels), "features": torch.FloatTensor(features),
            "edge_index": torch.LongTensor(edges)}


def file_labels(root: Path, q: str) -> list[int]:
    """rank_next_quarter - 1 of file(q) in file order (= Y_(q+1) in the frames' coding)."""
    return [int(label_of(info)) - 1 for info in node_rows(root, q)]


def readable_view(root: Path, dest: Path) -> Path:
    """A `datasets` directory under `dest` with symlinks to the files <= LAST_READABLE only, for
    running upstream train.py unchanged (it opens datasets/... relative to its working directory)."""
    view = dest / "datasets"
    (view / "nodes").mkdir(parents=True)
    (view / "edges").mkdir()
    for src in sorted((root / "nodes").glob("*.csv")):
        if quarter_index(src.stem) <= quarter_index(LAST_READABLE):
            os.symlink(src.resolve(), view / "nodes" / src.name)
            edge = root / "edges" / f"edge_{src.stem}.csv"
            os.symlink(edge.resolve(), view / "edges" / edge.name)
    return view
