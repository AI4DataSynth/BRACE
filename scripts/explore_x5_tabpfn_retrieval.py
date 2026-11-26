"""Exploration X5 (development years 2019-2022): TabPFN v2 with a history context retrieved from earlier quarters.

  PYTHONPATH=<staging>/site_sklearn161:<staging>/site_tabpfn209 CUDA_VISIBLE_DEVICES=<free gpu> \\
      .venv/bin/python scripts/explore_x5_tabpfn_retrieval.py --variant rbal --year 2019 \\
      --ckpt <staging>/weights/tabpfn-v2-classifier.ckpt --data-dir upstream/interbank/datasets \\
      --part-a runs/step4a_<ts>/out --output-dir runs/explore_x5_<ts>/out

TabPFN as in part C (tabpfn 2.0.9, sklearn 1.6.1, the pinned v2 checkpoint, library defaults, random_state = the
model seed), on P's "lag" inputs plus a column that is 1 for rows of quarter t and 0 for history rows. The history
budget is hs2's size (2 x the number of banks), chosen from the target quarters t-1 ... max(2017Q2, t-8):
   rbal  class-balanced: equal shares per class, a short class's remainder going to the others (water-filling),
         each class's rows taken most recent quarter first;
   rsub  a uniform draw without replacement from the whole pool, numpy default_rng(SUB_SEED + 4 * year + quarter
         of t), the same for every support seed and model seed of the quarter.
Within a quarter rows keep the bank order. No transitions-first variant: rows whose label changed are 15-69% of a
development quarter's banks, so such a context would hold nothing else. The support's rows for t (label Y_t)
complete the context; the query's rows are predicted. MAP-EM(c) as in part C, with the context's class shares as the
source prior (sota_v3_method.em_prior_dirichlet, c pseudo-counts per class; c = infinity is the plain argmax). History
rows read features and labels of quarters before t only; the support's labels are the only labels of quarter t.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step4b_common as C  # noqa: E402

CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
TABPFN_VERSION, SKLEARN_VERSION = "2.0.9", "1.6.1"
THREADS = 4
DEPTH = 8
VARIANTS = ("rbal", "rsub")
SUB_SEED = 20260925


def history_pool(m, frames, t: str) -> dict:
    """Every bank's lag inputs, label and changed flag for quarters t-1 ... max(2017Q2, t-DEPTH), newest first."""
    quarters, q = [], t
    for _ in range(DEPTH):
        q = m.previous_quarter(q)
        if q < C.FIRST_TARGET:
            break
        if q >= t:
            raise RuntimeError(f"history quarter {q} is not before {t}")
        quarters.append(q)
    xs, ys, changed, rank = [], [], [], []
    for r, q in enumerate(quarters):
        x, y = m.p_inputs(frames, q, "lag"), frames.y(q)
        xs.append(x)
        ys.append(y)
        changed.append(y != frames.y(m.previous_quarter(q)))
        rank.append(np.full(len(y), r))
    return {"t": t, "quarters": quarters, "x": np.vstack(xs), "y": np.concatenate(ys),
            "changed": np.concatenate(changed), "rank": np.concatenate(rank)}


def balanced_counts(available: np.ndarray, budget: int) -> np.ndarray:
    """Rows per class: equal shares of `budget`, a class's unused share going to the classes with rows left."""
    take = np.zeros(len(available), np.int64)
    left = min(budget, int(available.sum()))
    while left > 0:
        room = available - take
        open_classes = np.flatnonzero(room > 0)
        share = left // len(open_classes)
        if share == 0:
            take[open_classes[:left]] += 1
            break
        add = np.minimum(room[open_classes], share)
        take[open_classes] += add
        left -= int(add.sum())
    return take


def choose(pool: dict, variant: str, budget: int) -> np.ndarray:
    """Indices into the pool (pool order = most recent quarter first, bank order within a quarter)."""
    if variant == "rbal":
        counts = balanced_counts(np.bincount(pool["y"], minlength=4), budget)
        picked = [np.flatnonzero(pool["y"] == k)[:counts[k]] for k in range(4)]
        return np.sort(np.concatenate(picked))
    if variant == "rsub":
        rng = np.random.default_rng(SUB_SEED + int(pool["t"][:4]) * 4 + int(pool["t"][-1]))
        return np.sort(rng.choice(len(pool["y"]), size=min(budget, len(pool["y"])), replace=False))
    raise ValueError(variant)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    C.F.check_year(args.year)
    for var in C.F.THREAD_VARIABLES:
        if os.environ.get(var) != str(THREADS):
            raise SystemExit(f"{var} must be {THREADS}")
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_gpus.isdigit():
        raise SystemExit("CUDA_VISIBLE_DEVICES must name exactly one GPU (a free one chosen at launch)")
    import sklearn
    import tabpfn
    import torch
    from importlib.metadata import version
    from tabpfn import TabPFNClassifier
    if (version("tabpfn"), sklearn.__version__) != (TABPFN_VERSION, SKLEARN_VERSION):
        raise SystemExit(f"tabpfn {version('tabpfn')} / sklearn {sklearn.__version__}: not the pinned versions")
    if C.sha256_file(args.ckpt) != CKPT_SHA256:
        raise SystemExit(f"{args.ckpt}: not the pinned checkpoint")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("no single CUDA device visible")
    torch.set_num_threads(THREADS)
    m, _, _, v3 = C.frozen()
    stem = args.output_dir / f"x5_{args.variant}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    data_before = C.F.data_files(args.data_dir, args.year)
    frames = m.Frames(args.data_dir)
    with np.load(args.part_a / f"step4a_{args.year}_arrays.npz") as z:
        part_a = {k: z[k] for k in z.files if k.startswith(("support__", "query__"))}
    arm = f"TabPFN-{args.variant}"
    budget = 2 * len(frames.ids)
    cells, arrays, contexts = [], {}, {}
    repeat_max_abs_diff = None
    for t in m.quarters_of(args.year):
        x_t = m.p_inputs(frames, t, "lag")
        pool = history_pool(m, frames, t)
        rows = choose(pool, args.variant, budget)
        x_hist = np.hstack([pool["x"][rows], np.zeros((len(rows), 1))])
        y_hist = pool["y"][rows]
        contexts[t] = {"pool_quarters": pool["quarters"], "rows": int(len(rows)),
                       "per_class": np.bincount(y_hist, minlength=4).tolist(),
                       "per_quarter": np.bincount(pool["rank"][rows], minlength=len(pool["quarters"])).tolist(),
                       "changed": int(pool["changed"][rows].sum()), "pool_changed": int(pool["changed"].sum()),
                       "pool_per_class": np.bincount(pool["y"], minlength=4).tolist()}
        for s in m.SUPPORT_SEEDS:
            support, query = C.episode(m, args.data_dir, frames, t, s, part_a)
            ys = C.visible_labels(frames, t, query)[support]
            if (ys < 0).any():
                raise RuntimeError("the context received a hidden (query) label")
            truth = frames.y(t)[query]
            x_ctx = np.vstack([x_hist, np.hstack([x_t[support], np.ones((len(support), 1))])])
            y_ctx = np.concatenate([y_hist, ys])
            source = np.bincount(y_ctx, minlength=4) / len(y_ctx)
            x_query = np.hstack([x_t[query], np.ones((len(query), 1))])
            for rs in m.MODEL_SEEDS:
                t0 = time.monotonic()
                clf = TabPFNClassifier(model_path=str(args.ckpt), device="cuda", random_state=rs, n_jobs=THREADS)
                clf.fit(x_ctx, y_ctx)
                if list(clf.classes_) != [0, 1, 2, 3]:
                    raise RuntimeError(f"{t}/{s}/{rs}: classes {clf.classes_}")
                post = clf.predict_proba(x_query).astype(np.float64)
                if repeat_max_abs_diff is None:
                    again = TabPFNClassifier(model_path=str(args.ckpt), device="cuda", random_state=rs,
                                             n_jobs=THREADS).fit(x_ctx, y_ctx).predict_proba(x_query)
                    repeat_max_abs_diff = float(np.abs(again.astype(np.float64) - post).max())
                seconds = round(time.monotonic() - t0, 1)
                scores = {}
                for c in (*C.CS, float("inf")):
                    name = f"{arm}+D{C.c_name(c)}"
                    if c == float("inf"):
                        pred = post.argmax(axis=1)
                    else:
                        _, adjusted, _, _ = v3.em_prior_dirichlet(post, source, np.full(4, c))
                        pred = adjusted.argmax(axis=1)
                    scores[name] = list(C.score(m, pred, truth))
                    arrays[f"pred__{name}__{t}__{rs}__{s}"] = pred.astype(np.int8)
                arrays[f"post__{arm}__{t}__{rs}__{s}"] = post
                cells.append({"quarter": t, "model_seed": rs, "support_seed": s, "seconds": seconds,
                              "context_rows": int(len(y_ctx)), "source_prior": source.tolist(), "scores": scores})
                print(json.dumps({"year": args.year, "quarter": t, "support_seed": s, "model_seed": rs,
                                  "context_rows": int(len(y_ctx)), "seconds": seconds}), flush=True)
            arrays[f"support__{t}__{s}"], arrays[f"query__{t}__{s}"] = support, query
    record = {"arm": arm, "variant": args.variant, "depth": DEPTH, "budget": budget, "year": args.year,
              "contexts": contexts, "cells": cells,
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "common_sha256": C.sha256_file(Path(C.__file__)), "ckpt_sha256": CKPT_SHA256,
              "tabpfn": version("tabpfn"), "tabpfn_file": tabpfn.__file__, "torch": torch.__version__,
              "sklearn_file": sklearn.__file__, "device": torch.cuda.get_device_name(0),
              "cuda_visible_devices": visible_gpus, "repeat_max_abs_diff": repeat_max_abs_diff,
              "environment": C.F.environment(), "started_at_utc": started_at,
              "seconds": round(time.monotonic() - started, 1)}
    record["data"] = C.F.data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = C.sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(stem), "cells": len(cells), "seconds": record["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
