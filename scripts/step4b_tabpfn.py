"""Baseline completion part B: TabPFN v2 (S), in-context on the support only. Development years 2019-2022 only.

  PYTHONPATH=<staging>/site_sklearn161:<staging>/site_tabpfn209 .venv/bin/python scripts/step4b_tabpfn.py \\
      --structure sl --year 2019 --ckpt <staging>/weights/tabpfn-v2-classifier.ckpt \\
      --data-dir upstream/interbank/datasets --part-a runs/step4a_<ts>/out --output-dir runs/step4b_<ts>

tabpfn 2.0.9 (the TabPFN v2 package line; it needs scikit-learn < 1.7, so this process alone runs with scikit-learn
1.6.1 from its own staging directory ahead of the environment's), the v2 classifier checkpoint pinned by sha256,
library defaults, one free GPU (CUDA_VISIBLE_DEVICES names exactly one; on the CPU a cell takes about 9 minutes, on
an A800 GPU about 3 seconds). GPU inference is not guaranteed to repeat to the bit: the first
cell of each run is predicted twice and the largest posterior difference recorded; the saved posteriors are the
record. Per episode (quarter t, support seed s) and rs in (0, 1, 2) (TabPFN's random_state): the
context is the support's rows with their labels, the query is predicted; structure "sl" = [MinMax X_(t-1) over every
bank, onehot Y_(t-1)] (support_LR's and SL's input), structure "lag" = P's inputs [X_(t-1), onehot Y_(t-1),
X_(t-1) - X_(t-2), onehot Y_(t-2)]. Arms: argmax and MAP-EM(c), c in {0, 10, 30, 100, 300, 1000} (the context is
class-balanced, so the source prior is uniform). The query posteriors and every arm's predictions are saved.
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
STRUCTURES = ("sl", "lag")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--structure", choices=STRUCTURES, required=True)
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
        raise SystemExit("CUDA_VISIBLE_DEVICES must name exactly one GPU (the free one chosen at launch)")
    import sklearn
    import tabpfn
    import torch
    from sklearn.preprocessing import MinMaxScaler
    from tabpfn import TabPFNClassifier
    from importlib.metadata import version
    if (version("tabpfn"), sklearn.__version__) != (TABPFN_VERSION, SKLEARN_VERSION):
        raise SystemExit(f"tabpfn {version('tabpfn')} / sklearn {sklearn.__version__}: not the pinned versions")
    if C.sha256_file(args.ckpt) != CKPT_SHA256:
        raise SystemExit(f"{args.ckpt}: not the pinned checkpoint")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("no single CUDA device visible")
    torch.set_num_threads(THREADS)
    repeat_max_abs_diff = None
    m, _, _, v3 = C.frozen()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"tabpfn_{args.structure}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    data_before = C.F.data_files(args.data_dir, args.year)
    frames = m.Frames(args.data_dir)
    with np.load(args.part_a / f"step4a_{args.year}_arrays.npz") as z:
        part_a = {k: z[k] for k in z.files if k.startswith(("support__", "query__"))}
    cells, arrays = [], {}
    arm = f"TabPFN-{args.structure}"
    for t in m.quarters_of(args.year):
        prev_q = m.previous_quarter(t)
        prev = frames.y(prev_q)
        if args.structure == "sl":
            x = np.hstack([MinMaxScaler().fit_transform(frames.x(prev_q)), m.EYE[prev]])
        else:
            x = m.p_inputs(frames, t, "lag")
        for s in m.SUPPORT_SEEDS:
            support, query = C.episode(m, args.data_dir, frames, t, s, part_a)
            ys = C.visible_labels(frames, t, query)[support]
            if (ys < 0).any():
                raise RuntimeError("the context received a hidden (query) label")
            truth = frames.y(t)[query]
            for rs in m.MODEL_SEEDS:
                t0 = time.monotonic()
                clf = TabPFNClassifier(model_path=str(args.ckpt), device="cuda", random_state=rs, n_jobs=THREADS)
                clf.fit(x[support], ys)
                if list(clf.classes_) != [0, 1, 2, 3]:
                    raise RuntimeError(f"{t}/{s}/{rs}: classes {clf.classes_}")
                post = clf.predict_proba(x[query]).astype(np.float64)
                if repeat_max_abs_diff is None:
                    again = TabPFNClassifier(model_path=str(args.ckpt), device="cuda", random_state=rs,
                                             n_jobs=THREADS).fit(x[support], ys).predict_proba(x[query])
                    repeat_max_abs_diff = float(np.abs(again.astype(np.float64) - post).max())
                seconds = round(time.monotonic() - t0, 1)
                scores = {}
                for c in (*C.CS, float("inf")):
                    name = f"{arm}+D{C.c_name(c)}"
                    pred = C.map_em(v3, post, c)[1]
                    scores[name] = list(C.score(m, pred, truth))
                    arrays[f"pred__{name}__{t}__{rs}__{s}"] = pred.astype(np.int8)
                arrays[f"post__{arm}__{t}__{rs}__{s}"] = post
                cells.append({"quarter": t, "model_seed": rs, "support_seed": s, "seconds": seconds,
                              "support_per_class": np.bincount(ys, minlength=4).tolist(), "scores": scores})
                print(json.dumps({"year": args.year, "quarter": t, "support_seed": s, "model_seed": rs,
                                  "seconds": seconds}), flush=True)
            arrays[f"support__{t}__{s}"], arrays[f"query__{t}__{s}"] = support, query
    record = {"arm": arm, "structure": args.structure, "year": args.year, "cells": cells,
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
