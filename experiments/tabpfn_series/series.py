"""Run the declared classifier series on the archived development episodes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

YEARS = (2019, 2020, 2021, 2022)
VERSIONS = {"C1": "v2.5", "C2": "v2.5", "C3": "v2.6", "C4": "v3", "C5": "v3.5"}
C1_SHA256 = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"


def source(code_dir: Path):
    sys.path.insert(0, str(code_dir / "experiments"))
    import new_tfm

    return new_tfm


def candidate_identity(candidate: str, weights: Path, manifest: Path, source_module) -> tuple[str, str]:
    if candidate not in VERSIONS:
        raise ValueError(f"unknown candidate: {candidate}")
    expected = C1_SHA256 if candidate == "C1" else json.loads(manifest.read_text(encoding="utf-8"))[
        "candidates"][candidate]["sha256"]
    actual = source_module.sha256(weights)
    if actual != expected:
        raise ValueError(f"{candidate}: weight sha256 mismatch: {actual} != {expected}")
    from tabpfn.model_loading import resolve_model_version

    reported = resolve_model_version(str(weights)).value
    if reported != VERSIONS[candidate]:
        raise ValueError(f"{candidate}: package reports {reported}, expected {VERSIONS[candidate]}")
    if candidate != "C1":
        entry = json.loads(manifest.read_text(encoding="utf-8"))["candidates"][candidate]
        if (entry["model_version"], entry["filename"], entry["status"]) != (
                reported, weights.name, "verified"):
            raise ValueError(f"{candidate}: weight manifest identity mismatch")
    return actual, reported


def install_classifier(source_module, candidate: str, weights: Path):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import resolve_model_version

    requested = ModelVersion(VERSIONS[candidate])
    seen = set()

    def classifier(model: str, weight_path: Path, rs: int):
        if model != candidate or weight_path != weights:
            raise ValueError("candidate or weight path changed during inference")
        clf = TabPFNClassifier.create_default_for_version(
            requested, model_path=str(weight_path), device="cuda", random_state=rs)
        reported = resolve_model_version(clf.model_path).value
        if reported != requested.value:
            raise ValueError(f"classifier reports {reported}, expected {requested.value}")
        seen.add(reported)
        return clf

    source_module.classifier = classifier
    return seen


def load_cpu(cpu_dir: Path, year: int, quarter: str | None = None) -> dict:
    with np.load(cpu_dir / f"cpu_{year}_arrays.npz") as saved:
        return {key: saved[key] for key in saved.files if key.startswith(("support__", "query__", "ys__", "fold__"))
                and (quarter is None or f"__{quarter}__" in key)}


def infer_quarters(source_module, candidate: str, weights: Path, data_dir: Path, cpu: dict,
                   quarters: tuple[str, ...], repeat: bool = False) -> tuple[dict, list[dict]]:
    frames = source_module.M.Frames(data_dir)
    arrays, cells = {}, []
    for quarter in quarters:
        rows = {st: source_module.T.inputs(frames, quarter, st) for st in source_module.STRUCTURES}
        for support_seed in source_module.SUPPORT_SEEDS:
            support, query, ys, fold = source_module.episode(cpu, quarter, support_seed, len(frames.ids))
            for structure, inputs in rows.items():
                for model_seed in source_module.MODEL_SEEDS:
                    started = time.monotonic()
                    key = f"{structure}__{quarter}__{model_seed}__{support_seed}"
                    post, oof = source_module.infer(
                        candidate, weights, model_seed, inputs, support, query, ys, fold, key)
                    arrays[f"q__{key}"], arrays[f"o__{key}"] = post, oof
                    if not repeat:
                        for decoder, prediction in source_module.decode(post, oof, ys).items():
                            arrays[f"pred__{structure}__{decoder}__{quarter}__{model_seed}__{support_seed}"] = (
                                prediction.astype(np.int8))
                    cells.append({"structure": structure, "quarter": quarter, "model_seed": model_seed,
                                  "support_seed": support_seed, "seconds": round(time.monotonic() - started, 3)})
                    print(json.dumps(cells[-1]), flush=True)
    return arrays, cells


def check_reference(first: dict, second: dict, reference: dict) -> list[dict]:
    comparisons = []
    for key in sorted(k for k in first if k.startswith("q__")):
        suffix = key[3:]
        noise = difference = 0.0
        for prefix in ("q__", "o__"):
            name = prefix + suffix
            own, again, archived = first[name], second[name], reference[name]
            if own.shape != again.shape or own.shape != archived.shape:
                raise ValueError(f"{name}: posterior shape differs")
            noise = max(noise, float(np.abs(own - again).max()))
            difference = max(difference, float(np.abs(own - archived).max()))
        tolerance = max(4 * noise, 1e-6)
        if difference > tolerance:
            raise ValueError(f"{suffix}: posterior difference {difference} > {tolerance}")
        comparisons.append({"episode": suffix, "noise": noise, "difference": difference, "tolerance": tolerance})
    if len(comparisons) != 27:
        raise ValueError(f"expected 27 structure/seed cells, got {len(comparisons)}")
    return comparisons


def check_noise(first: dict, second: dict) -> list[dict]:
    checks = []
    for key in sorted(k for k in first if k.startswith("q__")):
        suffix = key[3:]
        noise = max(float(np.abs(first[p + suffix] - second[p + suffix]).max()) for p in ("q__", "o__"))
        checks.append({"episode": suffix, "noise": noise})
    if len(checks) != 27:
        raise ValueError(f"expected 27 structure/seed cells, got {len(checks)}")
    return checks


def run(args: argparse.Namespace) -> None:
    if args.year not in YEARS:
        raise SystemExit(f"year must be one of {YEARS}")
    if args.command == "run" and args.candidate == "C1":
        raise SystemExit("C1 is an archived candidate")
    if args.command == "selfcheck" and args.year != 2019:
        raise SystemExit("selfcheck uses 2019Q1")
    source_module = source(args.e6_code_dir)
    gpu = source_module.check_environment()
    if version("tabpfn") != "9.0.0":
        raise RuntimeError(f"expected tabpfn 9.0.0, got {version('tabpfn')}")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    weight_sha, model_version = candidate_identity(args.candidate, args.weights, args.manifest, source_module)
    seen = install_classifier(source_module, args.candidate, args.weights)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    cpu = load_cpu(args.cpu_dir, args.year, "2019Q1" if args.command == "selfcheck" else None)
    if args.command == "selfcheck":
        output = args.output_dir / f"selfcheck_{args.candidate}_2019Q1.json"
        if output.exists():
            raise FileExistsError(output)
        first, _ = infer_quarters(source_module, args.candidate, args.weights, args.data_dir, cpu, ("2019Q1",), True)
        second, _ = infer_quarters(source_module, args.candidate, args.weights, args.data_dir, cpu, ("2019Q1",), True)
        if args.candidate == "C1":
            reference_record = json.loads(args.reference.with_suffix(".json").read_text(encoding="utf-8"))
            reference_path = args.reference.parent / f"{args.reference.name}_arrays.npz"
            if source_module.sha256(reference_path) != reference_record["arrays_sha256"]:
                raise ValueError("reference array sha256 mismatch")
            with np.load(reference_path) as saved:
                reference = {key: saved[key] for key in saved.files if "__2019Q1__" in key and
                             key.startswith(("q__", "o__"))}
            checks = check_reference(first, second, reference)
            mutant = dict(reference)
            name = "q__lag__2019Q1__0__43"
            mutant[name] = mutant[name].copy()
            mutant[name][0, 0] += 0.01
            try:
                check_reference(first, second, mutant)
            except ValueError as exc:
                mutant_result = str(exc)
            else:
                raise RuntimeError("posterior mutant was not rejected")
        else:
            checks = check_noise(first, second)
            mutant_result = None
        record = {"candidate": args.candidate, "quarter": "2019Q1", "cells": checks,
                  "max_noise": max(row["noise"] for row in checks),
                  "max_difference": max((row.get("difference", 0.0) for row in checks), default=0.0),
                  "weight_sha256": weight_sha, "model_version": model_version,
                  "package_version": version("tabpfn"), "gpu_index": gpu, "mutant_result": mutant_result,
                  "seconds": round(time.monotonic() - started, 3)}
        output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"selfcheck": "passed", "candidate": args.candidate,
                          "cells": len(checks), "max_noise": record["max_noise"],
                          "max_difference": record["max_difference"]}), flush=True)
    else:
        stem = args.output_dir / f"series_{args.candidate}_{args.year}"
        record_path = stem.with_suffix(".json")
        array_path = stem.parent / f"{stem.name}_arrays.npz"
        if record_path.exists() or array_path.exists():
            raise FileExistsError(stem)
        arrays, cells = infer_quarters(source_module, args.candidate, args.weights, args.data_dir, cpu,
                                      tuple(source_module.M.quarters_of(args.year)))
        np.savez_compressed(array_path, **arrays)
        record = {"candidate": args.candidate, "year": args.year, "structures": list(source_module.STRUCTURES),
                  "decoders": ["Dinf", "BCTS+Wopt10"], "cells": cells, "episodes": 36,
                  "input_sha256": {f"cpu_{args.year}_arrays.npz": source_module.sha256(
                      args.cpu_dir / f"cpu_{args.year}_arrays.npz"),
                      **source_module.source_hashes(args.data_dir, args.year)},
                  "code_sha256": {"series.py": source_module.sha256(Path(__file__)),
                                  "new_tfm.py": source_module.sha256(args.e6_code_dir / "experiments/new_tfm.py")},
                  "weight_sha256": weight_sha, "weight_file": args.weights.name,
                  "model_version": model_version, "environment": source_module.record_environment("tabpfn25", gpu),
                  "started_at_utc": started_at, "seconds": round(time.monotonic() - started, 3),
                  "arrays_sha256": source_module.sha256(array_path)}
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"written": stem.name, "cells": len(cells), "seconds": record["seconds"]}), flush=True)
    if seen != {model_version}:
        raise RuntimeError(f"classifier versions observed: {seen}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("selfcheck", "run"))
    parser.add_argument("--candidate", choices=tuple(VERSIONS), required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--e6-code-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "selfcheck" and args.candidate == "C1" and args.reference is None:
        parser.error("C1 selfcheck requires --reference")
    run(args)


if __name__ == "__main__":
    main()
