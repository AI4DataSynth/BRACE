"""Exploration X8 (development years 2019-2022): out-of-fold posteriors on the support for TabPFN with a history
context (part C's hs1 / hs2, X5's rbal / rsub), so that they can enter the support super learner.

  PYTHONPATH=<staging>/site_sklearn161:<staging>/site_tabpfn209 CUDA_VISIBLE_DEVICES=<free gpu> \\
      .venv/bin/python scripts/explore_x8_tabpfn_ctx_oof.py --structure hs2 --year 2019 \\
      --ckpt <staging>/weights/tabpfn-v2-classifier.ckpt --data-dir upstream/interbank/datasets \\
      --part-a runs/step4a_<ts>/out --query-run <part C's or X5's out dir> --output-dir <out dir>

Per episode (t, s), model seed rs and fold k of step_v7's split of the support (StratifiedKFold(5, shuffle,
random_state 0) on Y_t of the support): the context is the structure's history rows (built by part C's or X5's own
functions, column 0) and the support rows outside fold k (column 1); fold k's rows are predicted. Saved: the
out-of-fold posteriors, the fold of every support row and each fold's context class shares (the source prior that
balances the posteriors). The first cell's full-support query posteriors are recomputed and compared with the saved
ones of the part-C / X5 run (same context, so they must agree).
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
import explore_x5_tabpfn_retrieval as X5  # noqa: E402
import step4b_common as C  # noqa: E402
import step4c_tabpfn_hs as H  # noqa: E402

CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
TABPFN_VERSION, SKLEARN_VERSION = "2.0.9", "1.6.1"
THREADS = 4
FOLDS, FOLD_SEED = 5, 0
STRUCTURES = ("hs1", "hs2", "rbal", "rsub")
QUERY_STEMS = {"hs1": "tabpfn_hs1", "hs2": "tabpfn_hs2", "rbal": "x5_rbal", "rsub": "x5_rsub"}


def history(m, frames, t: str, structure: str) -> tuple[np.ndarray, np.ndarray]:
    """The structure's history rows with column 0, and their labels (part C's / X5's own construction)."""
    if structure in H.HISTORY:
        xs, ls = [], []
        for k in range(1, H.HISTORY[structure] + 1):
            q = H.back(m, t, k)
            if q >= t:
                raise RuntimeError(f"history quarter {q} is not before {t}")
            x = m.p_inputs(frames, q, "lag")
            xs.append(np.hstack([x, np.zeros((len(x), 1))]))
            ls.append(frames.y(q))
        return np.vstack(xs), np.concatenate(ls)
    pool = X5.history_pool(m, frames, t)
    rows = X5.choose(pool, structure, 2 * len(frames.ids))
    return np.hstack([pool["x"][rows], np.zeros((len(rows), 1))]), pool["y"][rows]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--structure", choices=STRUCTURES, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--query-run", type=Path, required=True, help="part C's or X5's out dir (its saved posteriors)")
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
    from sklearn.model_selection import StratifiedKFold
    from tabpfn import TabPFNClassifier
    if (version("tabpfn"), sklearn.__version__) != (TABPFN_VERSION, SKLEARN_VERSION):
        raise SystemExit(f"tabpfn {version('tabpfn')} / sklearn {sklearn.__version__}: not the pinned versions")
    if C.sha256_file(args.ckpt) != CKPT_SHA256:
        raise SystemExit(f"{args.ckpt}: not the pinned checkpoint")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("no single CUDA device visible")
    torch.set_num_threads(THREADS)
    m, _, _, _ = C.frozen()
    stem = args.output_dir / f"x8_{args.structure}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at, started = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.monotonic()
    data_before = C.F.data_files(args.data_dir, args.year)
    frames = m.Frames(args.data_dir)
    with np.load(args.part_a / f"step4a_{args.year}_arrays.npz") as z:
        part_a = {k: z[k] for k in z.files if k.startswith(("support__", "query__"))}
    q_stem = args.query_run / f"{QUERY_STEMS[args.structure]}_{args.year}"
    q_rec = json.loads(Path(f"{q_stem}.json").read_text(encoding="utf-8"))
    if C.sha256_file(Path(f"{q_stem}_arrays.npz")) != q_rec["arrays_sha256"]:
        raise SystemExit(f"{q_stem}: not the arrays its record names")
    saved_query = np.load(f"{q_stem}_arrays.npz")
    arm = f"TabPFN-{args.structure}"

    def model(rs: int):
        return TabPFNClassifier(model_path=str(args.ckpt), device="cuda", random_state=rs, n_jobs=THREADS)

    arrays, cells = {}, []
    query_vs_saved = None
    for t in m.quarters_of(args.year):
        x_t = np.hstack([m.p_inputs(frames, t, "lag"), np.ones((len(frames.ids), 1))])
        x_hist, y_hist = history(m, frames, t, args.structure)
        for s in m.SUPPORT_SEEDS:
            support, query = C.episode(m, args.data_dir, frames, t, s, part_a)
            ys = C.visible_labels(frames, t, query)[support]
            if (ys < 0).any():
                raise RuntimeError("the context received a hidden (query) label")
            split = list(StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(ys)), ys))
            fold = np.full(len(ys), -1, dtype=np.int8)
            for k, (_, test) in enumerate(split):
                fold[test] = k
            arrays[f"fold__{t}__{s}"] = fold
            xs = x_t[support]
            sources = np.zeros((FOLDS, 4))
            for k, (train, _) in enumerate(split):
                sources[k] = np.bincount(np.concatenate([y_hist, ys[train]]), minlength=4) / (len(y_hist) + len(train))
            arrays[f"fold_source__{t}__{s}"] = sources
            for rs in m.MODEL_SEEDS:
                t0 = time.monotonic()
                oof = np.zeros((len(ys), 4))
                for k, (train, test) in enumerate(split):
                    clf = model(rs).fit(np.vstack([x_hist, xs[train]]), np.concatenate([y_hist, ys[train]]))
                    if list(clf.classes_) != [0, 1, 2, 3]:
                        raise RuntimeError(f"{t}/{s}/{rs}/fold {k}: classes {clf.classes_}")
                    oof[test] = clf.predict_proba(xs[test]).astype(np.float64)
                if query_vs_saved is None:
                    full = model(rs).fit(np.vstack([x_hist, xs]), np.concatenate([y_hist, ys]))
                    post = full.predict_proba(x_t[query]).astype(np.float64)
                    query_vs_saved = float(np.abs(post - saved_query[f"post__{arm}__{t}__{rs}__{s}"]).max())
                arrays[f"oof__{arm}__{t}__{rs}__{s}"] = oof
                cells.append({"quarter": t, "model_seed": rs, "support_seed": s,
                              "seconds": round(time.monotonic() - t0, 1)})
                print(json.dumps({"year": args.year, "quarter": t, "support_seed": s, "model_seed": rs,
                                  "seconds": cells[-1]["seconds"]}), flush=True)
    record = {"what": "exploration X8: out-of-fold posteriors on the support, TabPFN with a history context",
              "arm": arm, "structure": args.structure, "year": args.year, "cells": cells,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "common_sha256": C.sha256_file(Path(C.__file__)), "ckpt_sha256": CKPT_SHA256,
              "part_c_runner_sha256": C.sha256_file(Path(H.__file__)),
              "x5_runner_sha256": C.sha256_file(Path(X5.__file__)),
              "tabpfn": version("tabpfn"), "sklearn": sklearn.__version__, "torch": torch.__version__,
              "tabpfn_file": tabpfn.__file__, "device": torch.cuda.get_device_name(0),
              "cuda_visible_devices": visible_gpus, "first_query_vs_saved_max_abs_diff": query_vs_saved,
              "query_run_arrays_sha256": q_rec["arrays_sha256"], "environment": C.F.environment(),
              "started_at_utc": started_at, "seconds": round(time.monotonic() - started, 1)}
    record["data"] = C.F.data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = C.sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(stem), "cells": len(cells), "seconds": record["seconds"],
                      "first_query_vs_saved": query_vs_saved}), flush=True)


if __name__ == "__main__":
    main()
