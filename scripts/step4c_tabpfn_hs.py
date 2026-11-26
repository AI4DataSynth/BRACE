"""Baseline completion part C: TabPFN v2 with history in the context ("H+S"). Development years 2019-2022 only.

  PYTHONPATH=<staging>/site_sklearn161:<staging>/site_tabpfn209 CUDA_VISIBLE_DEVICES=<free gpu> \\
      .venv/bin/python scripts/step4c_tabpfn_hs.py --structure hs1 --year 2019 \\
      --ckpt <staging>/weights/tabpfn-v2-classifier.ckpt --data-dir upstream/interbank/datasets \\
      --part-a runs/step4a_<ts>/out --output-dir runs/step4c_<ts>/out --registration <rule.txt>

TabPFN as part B's step4b_tabpfn.py runs it (tabpfn 2.0.9, sklearn 1.6.1, the pinned v2 checkpoint, library defaults,
random_state = the model seed rs, P's "lag" inputs [X_(q-1), onehot Y_(q-1), X_(q-1) - X_(q-2), onehot Y_(q-2)] for a
target quarter q), with every bank's latest transitions added to the context. Per episode (quarter t, support seed s)
and rs, the context is
   hs1  every bank's row for target quarter t-1 (label Y_(t-1)) and the support's rows for t (label Y_t);
   hs2  the same with every bank's rows for t-2 (label Y_(t-2)) as well;
each row with one more column, 1 for the rows of quarter t and 0 for the history rows; the query's rows (quarter t,
column 1) are predicted. The history rows read features and labels of quarters before t only (every bank's Y_(t-1)
is public under the protocol); the support's labels are the only labels of quarter t. The context's classes are not
balanced, so MAP-EM(c) takes the context's class shares as the source prior (sota_v3_method.em_prior_dirichlet with
c pseudo-counts per class; c = infinity is the plain argmax). The query posteriors, every arm's predictions and each
cell's source prior are saved.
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
HISTORY = {"hs1": 1, "hs2": 2}


def back(m, t: str, k: int) -> str:
    for _ in range(k):
        t = m.previous_quarter(t)
    return t


def context_rows(m, frames, t: str, depth: int, support: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The history rows (every bank, target quarters t-1 ... t-depth, column 0) and the support's rows (column 1)."""
    xs, ls = [], []
    for k in range(1, depth + 1):
        q = back(m, t, k)
        if q >= t:
            raise RuntimeError(f"history quarter {q} is not before {t}")
        x = m.p_inputs(frames, q, "lag")
        xs.append(np.hstack([x, np.zeros((len(x), 1))]))
        ls.append(frames.y(q))
    x_t = m.p_inputs(frames, t, "lag")
    xs.append(np.hstack([x_t[support], np.ones((len(support), 1))]))
    ls.append(ys)
    return np.vstack(xs), np.concatenate(ls)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--structure", choices=tuple(HISTORY), required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--registration", type=Path, required=True, help="the rule file (its sha256 is recorded)")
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
    stem = args.output_dir / f"tabpfn_{args.structure}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    data_before = C.F.data_files(args.data_dir, args.year)
    frames = m.Frames(args.data_dir)
    with np.load(args.part_a / f"step4a_{args.year}_arrays.npz") as z:
        part_a = {k: z[k] for k in z.files if k.startswith(("support__", "query__"))}
    arm = f"TabPFN-{args.structure}"
    depth = HISTORY[args.structure]
    cells, arrays = [], {}
    repeat_max_abs_diff = None
    for t in m.quarters_of(args.year):
        x_t = m.p_inputs(frames, t, "lag")
        for s in m.SUPPORT_SEEDS:
            support, query = C.episode(m, args.data_dir, frames, t, s, part_a)
            ys = C.visible_labels(frames, t, query)[support]
            if (ys < 0).any():
                raise RuntimeError("the context received a hidden (query) label")
            truth = frames.y(t)[query]
            x_ctx, y_ctx = context_rows(m, frames, t, depth, support, ys)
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
                scores, priors = {}, {}
                for c in (*C.CS, float("inf")):
                    name = f"{arm}+D{C.c_name(c)}"
                    if c == float("inf"):
                        pred = post.argmax(axis=1)
                    else:
                        prior, adjusted, _, _ = v3.em_prior_dirichlet(post, source, np.full(4, c))
                        pred = adjusted.argmax(axis=1)
                        priors[C.c_name(c)] = prior.tolist()
                    scores[name] = list(C.score(m, pred, truth))
                    arrays[f"pred__{name}__{t}__{rs}__{s}"] = pred.astype(np.int8)
                arrays[f"post__{arm}__{t}__{rs}__{s}"] = post
                cells.append({"quarter": t, "model_seed": rs, "support_seed": s, "seconds": seconds,
                              "context_rows": int(len(y_ctx)), "source_prior": source.tolist(),
                              "em_priors": priors, "scores": scores})
                print(json.dumps({"year": args.year, "quarter": t, "support_seed": s, "model_seed": rs,
                                  "context_rows": int(len(y_ctx)), "seconds": seconds}), flush=True)
            arrays[f"support__{t}__{s}"], arrays[f"query__{t}__{s}"] = support, query
    record = {"arm": arm, "structure": args.structure, "history_quarters": depth, "year": args.year, "cells": cells,
              "registration_sha256": C.sha256_file(args.registration),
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
