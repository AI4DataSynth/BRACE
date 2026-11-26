"""Self-check of tabpfn_graph.py on the nine 2019Q1 episodes, run before the formal run.

    python experiments/tabpfn_graph_selfcheck.py --project . --data-dir data/interbank --cpu-dir <development run out>
        --weights <tabpfn-v2-classifier.ckpt> --arms-dir results/dev --output <dir>/selfcheck_2019Q1.json

Without the graph columns the posteriors must match the stored ones of TabPFN v2 with lag inputs within
max(4 x repeat noise, 1e-6), and their argmax the stored predictions of that arm; a fold assignment changed on purpose
must be refused. The graph posteriors of one episode are saved next to the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--arms-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "experiments"))
    import tabpfn_graph as G

    gpu = G.check_environment(args.weights)
    quarter, rs, seed = "2019Q1", 0, 43
    cpu = G.load_cpu(args.cpu_dir, 2019)
    frames = G.M.Frames(args.data_dir)
    lag, _, _ = G.T.inputs(frames, quarter, "lag")
    rows, _ = G.graph_rows(args.data_dir, frames, quarter, lag)
    support, query, ys, fold, _ = G.episode(cpu, quarter, seed, len(frames.ids))
    key = f"{quarter}__{rs}__{seed}"
    pilot_path = args.output.with_name(args.output.stem + "_arrays.npz")
    if args.output.exists() or pilot_path.exists():
        raise SystemExit("refusing to overwrite self-check outputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    broken_fold = fold.copy()
    broken_fold[0] = (broken_fold[0] + 1) % 5
    try:
        G.split_for(ys, broken_fold)
    except RuntimeError:
        print("corrupted fold rejected", flush=True)
    else:
        raise RuntimeError("corrupted fold passed the archived split check")
    direct_zero = np.hstack([lag, np.zeros((len(lag), rows.shape[1] - lag.shape[1]), dtype=lag.dtype)])
    graph_zero = rows.copy()
    graph_zero[:, lag.shape[1]:] = 0
    if not np.array_equal(direct_zero, graph_zero):
        raise RuntimeError("zero-column inputs differ")
    q0, o0 = G.infer(args.weights, rs, direct_zero, support, query, ys, fold, "zero-direct")
    q1, o1 = G.infer(args.weights, rs, direct_zero, support, query, ys, fold, "zero-repeat")
    q2, o2 = G.infer(args.weights, rs, graph_zero, support, query, ys, fold, "zero-graph")
    zero_noise = max(float(np.abs(q0 - q1).max()), float(np.abs(o0 - o1).max()))
    zero_difference = max(float(np.abs(q0 - q2).max()), float(np.abs(o0 - o2).max()))
    zero_tolerance = max(4 * zero_noise, 1e-6)
    if zero_difference > zero_tolerance:
        raise RuntimeError(f"zero-column difference {zero_difference} > {zero_tolerance}")

    base_q, base_o = G.infer(args.weights, rs, lag, support, query, ys, fold, "base-direct")
    again_q, again_o = G.infer(args.weights, rs, lag, support, query, ys, fold, "base-repeat")
    base_noise = max(float(np.abs(base_q - again_q).max()), float(np.abs(base_o - again_o).max()))
    base_tolerance = max(4 * base_noise, 1e-6)
    with np.load(args.cpu_dir / "tabpfn_2019_arrays.npz") as z:
        archived = {name: z[name] for name in z.files if name.startswith(("q__TabPFN-lag__2019Q1__",
                                                                      "o__TabPFN-lag__2019Q1__"))}
    archive_q = archived[f"q__TabPFN-lag__{key}"]
    archive_o = archived[f"o__TabPFN-lag__{key}"]
    archive_difference = max(float(np.abs(base_q - archive_q).max()),
                             float(np.abs(base_o - archive_o).max()))
    if archive_difference > base_tolerance:
        raise RuntimeError(f"archive difference {archive_difference} > {base_tolerance}")
    order = json.loads((args.arms_dir / "arms_dev.json").read_text(encoding="utf-8"))["arm_order"]
    with np.load(args.arms_dir / "arms_dev.npz") as z:
        arms = {name: z[name] for name in z.files if name.startswith("pred__2019Q1__")}
    arm = arms[f"pred__{key}"][order.index("TabPFN-lag+Dinf")]
    mismatches = int(np.count_nonzero(base_q.argmax(axis=1) != arm))
    if mismatches:
        raise RuntimeError(f"Dinf differs from archived arm on {mismatches} banks")
    checks = [{"key": key, "repeat_noise": base_noise, "archive_difference": archive_difference,
               "tolerance": base_tolerance, "dinf_mismatches": mismatches}]
    for other_seed in G.M.SUPPORT_SEEDS:
        s, q, labels, folds, _ = G.episode(cpu, quarter, other_seed, len(frames.ids))
        for other_rs in G.M.MODEL_SEEDS:
            other_key = f"{quarter}__{other_rs}__{other_seed}"
            if other_key == key:
                continue
            post, oof = G.infer(args.weights, other_rs, lag, s, q, labels, folds, f"base/{other_key}")
            post_again, oof_again = G.infer(args.weights, other_rs, lag, s, q, labels, folds,
                                            f"base-repeat/{other_key}")
            noise = max(float(np.abs(post - post_again).max()), float(np.abs(oof - oof_again).max()))
            difference = max(float(np.abs(post - archived[f"q__TabPFN-lag__{other_key}"]).max()),
                             float(np.abs(oof - archived[f"o__TabPFN-lag__{other_key}"]).max()))
            tolerance = max(4 * noise, 1e-6)
            errors = int(np.count_nonzero(post.argmax(axis=1) !=
                                          arms[f"pred__{other_key}"][order.index("TabPFN-lag+Dinf")]))
            if difference > tolerance or errors:
                raise RuntimeError(f"{other_key}: archive difference {difference} > {tolerance}, "
                                   f"Dinf mismatches {errors}")
            checks.append({"key": other_key, "repeat_noise": noise, "archive_difference": difference,
                           "tolerance": tolerance, "dinf_mismatches": errors})
            print(json.dumps(checks[-1]), flush=True)
    graph_q, graph_o = G.infer(args.weights, rs, rows, support, query, ys, fold, "graph-pilot")
    np.savez_compressed(pilot_path, **{f"q__TabPFN-graph__{key}": graph_q,
                                       f"o__TabPFN-graph__{key}": graph_o})
    report = {"quarter": quarter, "model_seed": rs, "support_seed": seed, "gpu_index": gpu,
              "support": len(support), "query": len(query), "lag_columns": lag.shape[1],
              "graph_columns": rows.shape[1] - lag.shape[1],
              "zero_repeat_noise": zero_noise, "zero_difference": zero_difference,
              "zero_tolerance": zero_tolerance, "base_repeat_noise": base_noise,
              "archive_difference": archive_difference, "base_tolerance": base_tolerance,
              "dinf_mismatches": mismatches, "archive_cells": checks,
              "pilot_arrays_sha256": G.sha256(pilot_path)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selfcheck": "passed", **report}), flush=True)


if __name__ == "__main__":
    main()
