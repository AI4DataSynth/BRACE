"""Compare one quarter of package inference with the archived C3 series run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent / "package"
sys.path.insert(0, str(PACKAGE))
import run_brace as R  # noqa: E402
import brace_tabpfn as T  # noqa: E402

STRUCTURES = ("lag", "sl", "hs1")


def compare(got: dict, again: dict, reference: dict) -> tuple[list[dict], float, float]:
    rows = []
    max_noise = max_difference = 0.0
    for structure in STRUCTURES:
        for s in R.m.SUPPORT_SEEDS:
            for rs in R.m.MODEL_SEEDS:
                key = f"2019Q1__{rs}__{s}"
                own = f"TabPFN-{structure}__{key}"
                earlier = f"{structure}__{key}"
                noise = difference = 0.0
                for prefix in ("q", "o"):
                    a, b, ref = got[f"{prefix}__{own}"], again[f"{prefix}__{own}"], reference[f"{prefix}__{earlier}"]
                    if a.shape != b.shape or a.shape != ref.shape:
                        raise RuntimeError(f"{own}: posterior shape differs")
                    noise = max(noise, float(np.abs(a - b).max()))
                    difference = max(difference, float(np.abs(a - ref).max()))
                tolerance = max(4 * noise, 1e-6)
                if difference > tolerance:
                    raise RuntimeError(f"{own}: posterior difference {difference} > {tolerance}")
                rows.append({"structure": structure, "episode": key, "noise": noise, "difference": difference,
                             "tolerance": tolerance})
                max_noise, max_difference = max(max_noise, noise), max(max_difference, difference)
    return rows, max_noise, max_difference


def run(args) -> dict:
    R.check_manifest()
    R.check_threads()
    R.check_priority()
    import torch
    torch.set_num_threads(R.THREADS)
    if torch.get_num_threads() != R.THREADS:
        raise RuntimeError("torch thread setting differs from the frozen runner")
    if R.sha256_file(args.ckpt) != T.CKPT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    cpu_rec, cpu = R.load_record(args.cpu_dir / "cpu_2019")
    R.same_package({"cpu_2019": cpu_rec}, R.check_manifest())
    reference_record = json.loads(args.reference.with_suffix(".json").read_text(encoding="utf-8"))
    if reference_record["candidate"] != "C3" or reference_record["weight_sha256"] != T.CKPT_SHA256:
        raise SystemExit("reference candidate or checkpoint mismatch")
    if reference_record["input_sha256"]["cpu_2019_arrays.npz"] != cpu_rec["arrays_sha256"]:
        raise SystemExit("reference episode source mismatch")
    if R.sha256_file(args.reference.parent / f"{args.reference.name}_arrays.npz") != reference_record["arrays_sha256"]:
        raise SystemExit("reference posterior hash mismatch")
    with np.load(args.reference.parent / f"{args.reference.name}_arrays.npz") as saved:
        reference = {key: saved[key] for key in saved.files if "__2019Q1__" in key and key.startswith(("q__", "o__"))}
    mutated_cpu = dict(cpu)
    fold_key = "fold__2019Q1__43"
    mutated_cpu[fold_key] = cpu[fold_key].copy()
    mutated_cpu[fold_key][0] = (int(mutated_cpu[fold_key][0]) + 1) % R.V.FOLDS
    try:
        R.tabpfn_stage(args.data_dir, 2019, mutated_cpu, str(args.ckpt), STRUCTURES,
                       log=lambda _: None, quarters=("2019Q1",))
    except RuntimeError as exc:
        if "split differs" not in str(exc):
            raise
        fold_mutant = str(exc)
    else:
        raise RuntimeError("fold mutant passed")
    outputs = []
    for _ in range(2):
        arrays, cells, repeat = R.tabpfn_stage(args.data_dir, 2019, cpu, str(args.ckpt), STRUCTURES,
                                                log=lambda row: print(row, flush=True), quarters=("2019Q1",))
        if len(cells) != 27:
            raise RuntimeError(f"expected 27 cells, got {len(cells)}")
        outputs.append((arrays, repeat))
    rows, max_noise, max_difference = compare(outputs[0][0], outputs[1][0], reference)
    mutant_reference = dict(reference)
    mutant_key = "q__lag__2019Q1__0__43"
    mutant_reference[mutant_key] = reference[mutant_key].copy()
    mutant_reference[mutant_key][0, 0] += 0.01
    try:
        compare(outputs[0][0], outputs[1][0], mutant_reference)
    except RuntimeError as exc:
        if "posterior difference" not in str(exc):
            raise
        posterior_mutant = str(exc)
    else:
        raise RuntimeError("posterior mutant passed")
    result = {"status": "passed", "quarter": "2019Q1", "episodes": 9, "cells": len(rows),
              "threads": {"OMP": R.THREADS, "OpenBLAS": R.THREADS, "MKL": R.THREADS,
                          "torch": torch.get_num_threads()},
              "max_noise": max_noise, "max_difference": max_difference,
              "fold_mutant": fold_mutant, "posterior_mutant": posterior_mutant,
              "repeat": [outputs[0][1], outputs[1][1]], "comparisons": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    result = run(parser.parse_args())
    print(json.dumps({key: result[key] for key in ("status", "episodes", "cells", "max_noise", "max_difference",
                                                  "fold_mutant", "posterior_mutant")}), flush=True)


if __name__ == "__main__":
    main()
