"""Verify a completed BRACE-2.6 run and publish deidentified development records."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "4"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "package"))
import run_brace as R  # noqa: E402
import brace_tabpfn as T  # noqa: E402
import summarize_dev as S  # noqa: E402
from weight_check import check_record_weight, load_expected_weights  # noqa: E402

RESULTS = HERE / "results"
FORMAL = RESULTS / "formal_deid"
PULLED = HERE / "pulled"
ENVIRONMENT_FIELDS = ("python", "numpy", "scipy", "sklearn", "platform", "threads", "smoke")
STACK_FIELDS = ("stage", "mode", "years", "components", "episodes", "yearly", "manifest",
                "max_kkt_support", "max_bcts_grad", "fallback_episodes", "smoke",
                "started_at_utc", "seconds", "arrays_sha256")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pull(pulled: Path) -> dict[str, str]:
    pulled = pulled.resolve()
    if not pulled.is_relative_to(PULLED.resolve()) or pulled == PULLED.resolve():
        raise SystemExit("pulled directory must be inside brace26/pulled")
    if not (pulled / "results" / "all.done").is_file() or (pulled / "failed.txt").exists():
        raise SystemExit("the remote run is not completed successfully")
    manifest = pulled / "SHA256SUMS_SERVER"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit("the transfer manifest is empty")
    checked = {}
    for line in lines:
        try:
            expected, filename = line.split("  ", 1)
        except ValueError as exc:
            raise SystemExit("malformed transfer manifest") from exc
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise SystemExit("invalid transfer sha256")
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in ("output_final", "results", "logs"):
            raise SystemExit(f"unsafe transfer path: {filename}")
        if filename in checked:
            raise SystemExit(f"duplicate transfer path: {filename}")
        file = (pulled / relative).resolve()
        if not file.is_relative_to(pulled) or not file.is_file() or sha256_file(file) != expected:
            raise SystemExit(f"transfer hash mismatch: {filename}")
        checked[filename] = expected
    if "results/all.done" not in checked:
        raise SystemExit("completion sentinel is absent from the transfer manifest")
    return checked


def load_sources(output: Path, server_record: dict) -> dict:
    manifest = R.check_manifest()
    R.same_package({"brace_frozen": server_record}, manifest)
    expected = load_expected_weights()
    components = {}
    records = {}
    for year in R.YEARS:
        cpu_record, cpu = R.load_record(output / f"cpu_{year}")
        tab_record, tab = R.load_record(output / f"tabpfn_{year}")
        if cpu_record.get("stage") != "cpu" or cpu_record.get("year") != year:
            raise SystemExit(f"cpu_{year}: record identity mismatch")
        if tab_record.get("stage") != "tabpfn" or tab_record.get("year") != year:
            raise SystemExit(f"tabpfn_{year}: record identity mismatch")
        check_record_weight(tab_record, "v26", expected)
        if tab_record["cpu_arrays_sha256"] != cpu_record["arrays_sha256"] or tab_record["data"] != cpu_record["data"]:
            raise SystemExit(f"{year}: TabPFN and CPU sources differ")
        if sorted(tab_record["structures"]) != sorted(T.STRUCTURES):
            raise SystemExit(f"{year}: TabPFN record lacks a structure")
        if server_record["inputs"][str(year)]["cpu"] != cpu_record["arrays_sha256"] or server_record["inputs"][str(year)]["tabpfn"] != tab_record["arrays_sha256"]:
            raise SystemExit(f"{year}: stack input hashes differ from their records")
        records[f"cpu_{year}"] = cpu_record
        records[f"tabpfn_{year}"] = tab_record
        components.update(cpu)
        components.update(tab)
    R.same_package(records, manifest)
    R.one_panel(records)
    if any(rec["environment"]["smoke"] for rec in records.values()) or server_record.get("smoke"):
        raise SystemExit("formal output cannot contain smoke runs")
    return components


def compare_predictions(local: dict, server_file: Path, server_record: dict) -> dict:
    if sha256_file(server_file) != server_record.get("arrays_sha256"):
        raise SystemExit("server stack array hash mismatch")
    expected = {f"pred__{key}" for key in server_record["episodes"]}
    if len(expected) != 144 or set(local) != expected:
        raise SystemExit("local stack does not contain exactly 144 development predictions")
    mismatches = []
    with np.load(server_file) as saved:
        if set(saved.files) != expected:
            raise SystemExit("server stack does not contain exactly 144 development predictions")
        for key in sorted(expected):
            own, remote = local[key], saved[key]
            if own.dtype != remote.dtype or own.shape != remote.shape or own.tobytes(order="C") != remote.tobytes(order="C"):
                mismatches.append(key)
    if mismatches:
        raise SystemExit(f"local stack differs from server in {len(mismatches)} predictions: {mismatches[:5]}")
    return {"status": "passed", "predictions_exact": len(expected), "prediction_mismatches": 0,
            "server_arrays_sha256": server_record["arrays_sha256"]}


def deidentify(record: dict) -> dict:
    if record.get("stage") != "stack" or record.get("mode") != "frozen" or record.get("years") != R.YEARS:
        raise SystemExit("expected a frozen stack for 2019-2022")
    clean = {key: record[key] for key in STACK_FIELDS}
    clean["inputs"] = {str(year): {"cpu": record["inputs"][str(year)]["cpu"],
                                  "tabpfn": record["inputs"][str(year)]["tabpfn"],
                                  "data_dir": "data/interbank"} for year in R.YEARS}
    clean["environment"] = {key: record["environment"][key] for key in ENVIRONMENT_FIELDS}

    def inspect(value):
        if isinstance(value, dict):
            if set(value) & {"host", "hostname", "user", "username"}:
                raise SystemExit("identity field in formal record")
            for member in value.values():
                inspect(member)
        elif isinstance(value, list):
            for member in value:
                inspect(member)
        elif isinstance(value, str):
            if value.startswith(("/", "\\")) or re.search(r"[A-Za-z]:[\\/]", value):
                raise SystemExit("absolute path in formal record")

    inspect(clean)
    return clean


def finalize(pulled: Path) -> dict:
    checked = verify_pull(pulled)
    output = pulled.resolve() / "output_final"
    server_file = output / "brace_frozen_arrays.npz"
    server_json = output / "brace_frozen.json"
    server_record = json.loads(server_json.read_text(encoding="utf-8"))
    if server_record.get("stage") != "stack" or server_record.get("mode") != "frozen" or server_record.get("years") != R.YEARS:
        raise SystemExit("server output is not the full frozen development stack")
    if sha256_file(server_file) != server_record.get("arrays_sha256"):
        raise SystemExit("server stack array hash mismatch")
    if json.loads((pulled / "results" / "series_full_comparison.json").read_text(encoding="utf-8")).get("status") != "passed":
        raise SystemExit("full C3 comparison did not pass")
    if json.loads((pulled / "results" / "selfcheck_gpu.json").read_text(encoding="utf-8")).get("status") != "passed":
        raise SystemExit("GPU self-check did not pass")
    for destination in (FORMAL / "brace_frozen.json", FORMAL / "brace_frozen_arrays.npz",
                        RESULTS / "local_stack_comparison.json", RESULTS / "dev_summary.json"):
        if destination.exists():
            raise SystemExit(f"output already exists: {destination}")

    components = load_sources(output, server_record)
    local, episodes, yearly = R.stack_stage(components, R.YEARS, "frozen")
    comparison = compare_predictions(local, server_file, server_record)
    if set(episodes) != set(server_record["episodes"]) or set(yearly) != set(server_record["yearly"]):
        raise SystemExit("local stack episode coverage differs")
    comparison.update({"years": R.YEARS, "transfer_files_verified": len(checked),
                       "transfer_manifest_sha256": sha256_file(pulled / "SHA256SUMS_SERVER"),
                       "server_record_sha256": sha256_file(server_json)})
    clean_record = deidentify(server_record)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".finalize_", dir=RESULTS) as temporary:
        temp = Path(temporary)
        clean_file = temp / "brace_frozen.json"
        clean_arrays = temp / "brace_frozen_arrays.npz"
        shutil.copyfile(server_file, clean_arrays)
        if sha256_file(clean_arrays) != server_record["arrays_sha256"]:
            raise SystemExit("formal array copy differs from server")
        clean_file.write_text(json.dumps(clean_record, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8", newline="\n")
        summary = S.summarize(clean_arrays, {"v26": output})
        if summary["stack"]["arrays_sha256"] != comparison["server_arrays_sha256"]:
            raise SystemExit("summary read a different stack array")
        comparison_file = temp / "local_stack_comparison.json"
        summary_file = temp / "dev_summary.json"
        comparison_file.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8", newline="\n")
        summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        FORMAL.mkdir(parents=True, exist_ok=True)
        clean_arrays.replace(FORMAL / clean_arrays.name)
        clean_file.replace(FORMAL / clean_file.name)
        comparison_file.replace(RESULTS / comparison_file.name)
        summary_file.replace(RESULTS / summary_file.name)
    return {"status": "passed", "predictions_exact": comparison["predictions_exact"],
            "yearly_macro_f1": {year: value["macro_f1"] for year, value in summary["yearly"].items()},
            "four_year_mean_difference_vs_brace25": summary["four_year_mean_difference_vs_brace25"],
            "worst_year_difference_vs_brace25": summary["worst_year_difference_vs_brace25"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pulled-dir", type=Path, required=True)
    print(json.dumps(finalize(parser.parse_args().pulled_dir)))


if __name__ == "__main__":
    main()
