"""Import the pinned development CPU arrays, or the earlier posterior arrays for a stack check."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent / "package"
sys.path.insert(0, str(PACKAGE))
import run_brace as R  # noqa: E402

def import_record(source: Path, output: Path, stage: str, year: int) -> dict:
    R.V.check_year(year)
    if stage not in ("cpu", "tabpfn"):
        raise ValueError(stage)
    src = source / f"{stage}_{year}"
    dst = output / f"{stage}_{year}"
    R.fresh(dst)
    original_record = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    src_arrays = src.parent / f"{src.name}_arrays.npz"
    if original_record["stage"] != stage or original_record["year"] != year:
        raise SystemExit(f"{stage}_{year}: incorrect source record")
    if R.sha256_file(src_arrays) != original_record["arrays_sha256"]:
        raise SystemExit(f"{stage}_{year}: source array hash mismatch")
    record_hash = R.sha256_file(src.with_suffix(".json"))
    if stage == "cpu":
        allowed_records = (R.CPU_ARCHIVE_HASHES[year][0], R.CPU_SERVER_RECORD_HASHES[year])
        if (record_hash not in allowed_records or original_record["arrays_sha256"] != R.CPU_ARCHIVE_HASHES[year][1]):
            raise SystemExit(f"cpu_{year}: source differs from the pinned development archive")
    output.mkdir(parents=True, exist_ok=True)
    dst_arrays = dst.parent / f"{dst.name}_arrays.npz"
    shutil.copyfile(src_arrays, dst_arrays)
    if R.sha256_file(dst_arrays) != original_record["arrays_sha256"]:
        raise SystemExit(f"{stage}_{year}: copied array hash mismatch")
    record = dict(original_record)
    record["manifest"] = R.check_manifest()
    record["origin"] = {"record_sha256": record_hash, "arrays_sha256": original_record["arrays_sha256"],
                        "archive": "brace_dev_20260925_170858"}
    dst.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record["origin"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("cpu", "tabpfn"), required=True)
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(import_record(args.source_dir, args.output_dir, args.stage, args.year)))


if __name__ == "__main__":
    main()
