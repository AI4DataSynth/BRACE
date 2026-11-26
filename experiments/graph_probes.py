"""Two probes of whether the interbank graph adds information at prediction time.

    python experiments/graph_probes.py --data-dir data/interbank [--workers 4]

Neighbour labels: a multinomial LR fitted on the support with onehot Y_(t-1) (A), or with A plus the mean onehot
Y_(t-1) of the bank's neighbours and an isolated-bank flag (B), scored on the query. Correct and Smooth (Huang et al.,
2021) on BRACE: support residuals of the calibrated out-of-fold mixture are propagated (correct), then the corrected
posteriors with the support labels clamped are propagated (smooth), each for 50 steps over the symmetrically
normalised adjacency of file t-1's graph, and the query rows are decoded with Wopt10. The propagation weights are
chosen on the development years only. Episodes and component posteriors come from the stored runs (stage2_ablation's
RUNS); BRACE must be reproduced on every episode before anything is scored. Writes results/graph/graph_probes.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage2_ablation as A  # noqa: E402

K = A.K
ROOT, COMPONENTS, RUNS = A.ROOT, A.COMPONENTS, A.RUNS
OUT = ROOT / "results" / "graph"
ALPHA_CORRECT = (0.0, 0.5, 0.9)
ALPHA_SMOOTH = (0.0, 0.2, 0.5, 0.8)
STEPS = 50
CLASSES = 4
DEV_YEARS = ("2019", "2020", "2021", "2022")

_DATA = A._DATA          # shared with stage2_ablation.episode_inputs
_GRAPH: dict = {}


def settings() -> list[str]:
    return [f"{a}_{b}" for a in ALPHA_CORRECT for b in ALPHA_SMOOTH]


def graph(data_dir: Path, file_q: str, prev: np.ndarray) -> tuple:
    """File file_q's undirected graph: the normalised adjacency, and per bank the mean onehot Y_(t-1) of its
    neighbours and an isolated flag."""
    e = pd.read_csv(data_dir / "edges" / f"edge_{file_q}.csv")
    a, b = e["Sourceid"].to_numpy(np.int64), e["Targetid"].to_numpy(np.int64)
    keep = a != b
    pairs = np.unique(np.stack([np.minimum(a, b)[keep], np.maximum(a, b)[keep]], axis=1), axis=0)
    n = len(prev)
    rows, cols = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    adj = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.where(degree > 0, 1.0 / np.sqrt(np.where(degree > 0, degree, 1.0)), 0.0)
    norm = sparse.diags(inv) @ adj @ sparse.diags(inv)
    counts = adj @ np.eye(CLASSES)[prev]
    mean = np.where(degree[:, None] > 0, counts / np.where(degree > 0, degree, 1.0)[:, None], 0.0)
    return norm.tocsr(), mean, (degree == 0).astype(np.float64)[:, None]


def load(run: str, data_dir: str) -> None:
    """Worker initializer: the run's arrays and, per scored quarter, file t-1's graph."""
    base = ROOT / RUNS[run][0]
    data = {}
    for y in RUNS[run][1]:
        for kind in ("cpu", "tabpfn"):
            with np.load(base / f"{kind}_{y}_arrays.npz") as z:
                keep = ("q", "o", "ys", "truthq", "query", "support", "prev")
                data.update({k: z[k] for k in z.files if k.split("__")[0] in keep})
    with np.load(base / "brace_frozen_arrays.npz") as z:
        data.update({k: z[k] for k in z.files})
    graphs = {}
    for y in RUNS[run][2]:
        for q in (1, 2, 3, 4):
            t = f"{y}Q{q}"
            g = A.previous_quarter(t)
            prev = data[f"prev__{t}"].astype(np.int64)
            file_labels = pd.read_csv(Path(data_dir) / "nodes" / f"{A.previous_quarter(g)}.csv")["rank_next_quarter"]
            if not np.array_equal(prev, file_labels.to_numpy(np.int64) - 1):
                raise RuntimeError(f"{t}: the run's Y_(t-1) is not nodes/{A.previous_quarter(g)}.csv's")
            graphs[t] = graph(Path(data_dir), g, prev)
    _DATA.clear()
    _DATA.update(data)
    _GRAPH.clear()
    _GRAPH.update(graphs)


def brace_posteriors(key: str) -> tuple:
    """BRACE's calibrated query posteriors and calibrated out-of-fold support posteriors for one episode, and
    whether Wopt10 on them gives the stored prediction."""
    q_posts, o_posts, ys, prev_posts, prev_y, _ = A.episode_inputs(key)
    w = K.certified_weights(*K.weight_problem(o_posts, ys, prev_posts, prev_y))[0]
    post_q = sum(wj * x for wj, x in zip(w, q_posts))
    post_o = sum(wj * x for wj, x in zip(w, o_posts))
    cal_q, cert = K.bcts_exact(post_q, post_o, ys)
    cal_o = np.exp(log_softmax(np.log(np.clip(post_o, K.EPS, 1.0)) / cert["temperature"] + np.asarray(cert["bias"]),
                               axis=1))
    same = bool(np.array_equal(K.wopt(cal_q)[0].astype(np.int8), _DATA[f"pred__{key}"]))
    return cal_q, cal_o, same


def correct_and_smooth(norm, support, query, ys, cal_q, cal_o) -> dict:
    n = norm.shape[0]
    onehot = np.eye(CLASSES)[ys]
    base = np.zeros((n, CLASSES))
    base[query], base[support] = cal_q, cal_o
    e0 = np.zeros((n, CLASSES))
    e0[support] = onehot - cal_o
    out = {}
    for a1 in ALPHA_CORRECT:
        e = e0.copy()
        for _ in range(STEPS):
            e = (1 - a1) * e0 + a1 * (norm @ e)
        g0 = base + e
        g0[support] = onehot
        for a2 in ALPHA_SMOOTH:
            g = g0.copy()
            for _ in range(STEPS):
                g = (1 - a2) * g0 + a2 * (norm @ g)
            post = np.clip(g[query], 1e-12, None)
            out[f"{a1}_{a2}"] = K.wopt(post / post.sum(axis=1, keepdims=True))[0]
    return out


def neighbour_probe(prev, mean, isolated, support, query, ys) -> dict:
    xa = np.eye(CLASSES)[prev]
    xb = np.hstack([xa, mean, isolated])
    out = {}
    for name, x in (("A", xa), ("B", xb)):
        clf = LogisticRegression(C=1.0, tol=1e-10, max_iter=100000).fit(x[support], ys)
        out[name] = clf.classes_[clf.predict_proba(x[query]).argmax(axis=1)]
    return out


def episode(key: str) -> tuple[str, bool, dict]:
    t, rs, s = key.split("__")
    d = _DATA
    support, query = d[f"support__{t}__{s}"], d[f"query__{t}__{s}"]
    ys, truth = d[f"ys__{t}__{s}"].astype(np.int64), d[f"truthq__{t}__{s}"].astype(np.int64)
    norm, mean, isolated = _GRAPH[t]
    cal_q, cal_o, same = brace_posteriors(key)
    preds = {f"cs_{k}": v for k, v in correct_and_smooth(norm, support, query, ys, cal_q, cal_o).items()}
    if rs == "0":
        preds.update({f"probe_{k}": v for k, v in neighbour_probe(d[f"prev__{t}"].astype(np.int64), mean, isolated,
                                                                     support, query, ys).items()})
    return key, same, {k: [K.macro_f1(v, truth), K.accuracy(v, truth)] for k, v in preds.items()}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_means(scores: dict, year: str, name: str, i: int, by: str) -> dict:
    """Per cell (rs__s, or s alone for the probes), the mean over the year's quarters."""
    acc: dict = {}
    for key in sorted(scores):
        t, rs, s = key.split("__")
        if t.startswith(year) and name in scores[key]:
            acc.setdefault(s if by == "s" else f"{rs}__{s}", []).append(scores[key][name][i])
    return {c: A.mean(v) for c, v in acc.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "interbank")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    path = OUT / "graph_probes.json"
    if path.exists():
        raise SystemExit(f"{path}: a record is never overwritten")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    started = time.monotonic()
    inputs = {run: A.check_run(run) for run in RUNS}
    keys = {run: inputs[run].pop("episodes") for run in RUNS}
    scores, wrong = {}, []
    for run in RUNS:
        with ProcessPoolExecutor(args.workers, initializer=load, initargs=(run, str(args.data_dir))) as pool:
            for key, same, sc in pool.map(episode, keys[run]):
                scores[key] = sc
                if not same:
                    wrong.append(key)
    if wrong:
        raise SystemExit(f"BRACE is not reproduced on {len(wrong)} episodes, e.g. {wrong[:5]}; nothing is written")

    dev = [k for k in sorted(scores) if k[:4] in DEV_YEARS]
    dev_mf1 = {c: A.mean([scores[k][f"cs_{c}"][0] for k in dev]) for c in settings()}
    chosen = max(settings(), key=lambda c: dev_mf1[c])
    years = sorted({k[:4] for k in scores})
    yearly = {y: {name: [A.mean([scores[k][name][i] for k in sorted(scores) if k.startswith(y) and name in scores[k]])
                         for i in (0, 1)]
                  for name in [f"cs_{c}" for c in settings()] + ["probe_A", "probe_B"]} for y in years}
    versus = {}
    for y in years:
        versus[y] = {}
        for name, ref, by in ((f"cs_{chosen}", "cs_0.0_0.0", "rs__s"), ("probe_B", "probe_A", "s")):
            row = {}
            for i, metric in ((0, "mf1"), (1, "acc")):
                a, b = cell_means(scores, y, name, i, by), cell_means(scores, y, ref, i, by)
                d = [a[c] - b[c] for c in sorted(b)]
                row[metric] = {"mean_d": A.mean(d), "cells_above": sum(x > 0 for x in d),
                               "cells_below": sum(x < 0 for x in d), "cells": len(d)}
            versus[y][f"{name} - {ref}"] = row
    targets = {k.split("__")[0] for k in scores}
    files = sorted({f"edges/edge_{A.previous_quarter(t)}.csv" for t in targets}
                   | {f"nodes/{A.previous_quarter(A.previous_quarter(t))}.csv" for t in targets})
    record = {"settings": settings(), "steps": STEPS, "chosen_on_development_years": chosen,
              "development_mf1_by_setting": dev_mf1, "yearly": yearly, "versus": versus,
              "reproduced": {run: len(keys[run]) for run in RUNS}, "episodes": scores,
              "inputs": inputs, "graph_files_sha256": {f: sha256_file(args.data_dir / f) for f in files},
              "code": {"experiments/graph_probes.py": sha256_file(Path(__file__)),
                       "experiments/stage2_ablation.py": sha256_file(HERE / "stage2_ablation.py")},
              "seconds": round(time.monotonic() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(path.relative_to(ROOT)), "chosen": chosen, "seconds": record["seconds"]}))


if __name__ == "__main__":
    main()
