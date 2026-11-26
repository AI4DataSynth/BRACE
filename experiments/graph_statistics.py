"""Properties of the interbank graphs that bear on whether they can help rating prediction.

    python experiments/graph_statistics.py --data-dir data/interbank

For target quarter t the graph is file t-1's edge list, the latest one available when Y_t is predicted, taken as
undirected without duplicates or self-loops. Y_t is file t-1's rank_next_quarter and Y_(t-1) is file t-2's. Per
target quarter: edge homophily against the chance level, adjusted homophily and label informativeness (Platonov et
al., 2023), how often a bank keeps its rating and how often its neighbours' majority rating is right, the edge-set
overlap with the previous file, and how closely each bank's out- and in-strength follow its interbank assets and
liabilities in files t-2, t-1 and t. Writes results/graph/graph_statistics.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "graph"
TARGETS = [f"{y}Q{q}" for y in range(2019, 2024) for q in (1, 2, 3, 4)]
CLASSES = 4


def previous_quarter(t: str) -> str:
    y, q = int(t[:4]), int(t[-1])
    return f"{y - 1}Q4" if q == 1 else f"{y}Q{q - 1}"


def next_quarter(t: str) -> str:
    y, q = int(t[:4]), int(t[-1])
    return f"{y + 1}Q1" if q == 4 else f"{y}Q{q + 1}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nodes(data_dir: Path, q: str) -> pd.DataFrame:
    frame = pd.read_csv(data_dir / "nodes" / f"{q}.csv")
    if not np.array_equal(frame["index"].to_numpy(), np.arange(len(frame))):
        raise SystemExit(f"nodes/{q}.csv: index is not 0..n-1 in order")
    return frame


def labels(data_dir: Path, file_q: str) -> np.ndarray:
    """Y_(file_q + 1): file_q's rank_next_quarter as classes 0-3."""
    return nodes(data_dir, file_q)["rank_next_quarter"].to_numpy(np.int64) - 1


def edges(data_dir: Path, q: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / "edges" / f"edge_{q}.csv")


def undirected(e: pd.DataFrame) -> np.ndarray:
    """Unique undirected pairs (u < v) without self-loops."""
    a, b = e["Sourceid"].to_numpy(np.int64), e["Targetid"].to_numpy(np.int64)
    keep = a != b
    pairs = np.stack([np.minimum(a, b)[keep], np.maximum(a, b)[keep]], axis=1)
    return np.unique(pairs, axis=0)


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def label_structure(pairs: np.ndarray, y: np.ndarray) -> dict:
    """Edge homophily, its chance level, adjusted homophily and edge label informativeness."""
    u, v = pairs[:, 0], pairs[:, 1]
    share = np.bincount(y, minlength=CLASSES) / len(y)
    degree = np.bincount(np.concatenate([u, v]), minlength=len(y))
    weighted = np.bincount(y, weights=degree, minlength=CLASSES) / degree.sum()
    h = float((y[u] == y[v]).mean())
    joint = np.zeros((CLASSES, CLASSES))
    np.add.at(joint, (y[u], y[v]), 1.0)
    joint = (joint + joint.T) / (2 * len(u))
    return {"edge_homophily": h, "chance": float((share ** 2).sum()),
            "adjusted_homophily": float((h - (weighted ** 2).sum()) / (1 - (weighted ** 2).sum())),
            "label_informativeness": 2.0 - entropy(joint.ravel()) / entropy(weighted)}


def neighbour_majority(pairs: np.ndarray, y_prev: np.ndarray, y: np.ndarray) -> dict:
    """On banks with at least one neighbour: accuracy of the neighbours' majority Y_(t-1) (ties to the lower class)
    and of the bank's own Y_(t-1)."""
    counts = np.zeros((len(y), CLASSES))
    np.add.at(counts, (pairs[:, 0], y_prev[pairs[:, 1]]), 1.0)
    np.add.at(counts, (pairs[:, 1], y_prev[pairs[:, 0]]), 1.0)
    has = counts.sum(axis=1) > 0
    return {"banks_with_neighbours": int(has.sum()),
            "neighbour_majority_acc": float((counts[has].argmax(axis=1) == y[has]).mean()),
            "own_previous_acc": float((y_prev[has] == y[has]).mean())}


def strength_fit(e: pd.DataFrame, data_dir: Path, files: list[str]) -> dict:
    """Pearson correlation of out-strength with Interbank_assets and in-strength with Interbank_liabilities, per
    node file."""
    out = {}
    for q in files:
        frame = nodes(data_dir, q)
        n = len(frame)
        s_out = np.bincount(e["Sourceid"], weights=e["Weights"], minlength=n)
        s_in = np.bincount(e["Targetid"], weights=e["Weights"], minlength=n)
        assets = frame["Interbank_assets"].fillna(0.0).to_numpy()
        liabilities = frame["Interbank_liabilities"].fillna(0.0).to_numpy()
        out[q] = {"out_vs_assets": float(np.corrcoef(s_out, assets)[0, 1]),
                  "in_vs_liabilities": float(np.corrcoef(s_in, liabilities)[0, 1])}
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "interbank")
    args = p.parse_args(argv)
    path = OUT / "graph_statistics.json"
    if path.exists():
        raise SystemExit(f"{path}: a record is never overwritten")
    per_target, read = {}, set()
    for t in TARGETS:
        g, g_prev = previous_quarter(t), previous_quarter(previous_quarter(t))
        y, y_prev = labels(args.data_dir, g), labels(args.data_dir, g_prev)
        e = edges(args.data_dir, g)
        pairs = undirected(e)
        prev_pairs = undirected(edges(args.data_dir, g_prev))
        common = len(np.intersect1d(pairs[:, 0] * len(y) + pairs[:, 1], prev_pairs[:, 0] * len(y) + prev_pairs[:, 1]))
        files = [g_prev, g] + ([t] if t != "2023Q4" else [])
        read |= {f"edges/edge_{g}.csv", f"edges/edge_{g_prev}.csv"} | {f"nodes/{q}.csv" for q in files}
        per_target[t] = {
            "graph_file": g, "edges": int(len(pairs)),
            "isolated": int(len(y) - len(np.unique(pairs))),
            "negative_weights": int((e["Weights"] < 0).sum()),
            "kept_rating": float((y == y_prev).mean()),
            "class_shares": (np.bincount(y, minlength=CLASSES) / len(y)).tolist(),
            "y_t": label_structure(pairs, y), "y_prev": label_structure(pairs, y_prev),
            "neighbours": neighbour_majority(pairs, y_prev, y),
            "jaccard_with_previous_file": common / (len(pairs) + len(prev_pairs) - common),
            "strength": strength_fit(e, args.data_dir, files),
        }
    record = {"targets": per_target,
              "files_sha256": {f: sha256_file(args.data_dir / f) for f in sorted(read)},
              "code": {"experiments/graph_statistics.py": sha256_file(Path(__file__))}}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(path.relative_to(ROOT)), "targets": len(per_target)}))


if __name__ == "__main__":
    main()
