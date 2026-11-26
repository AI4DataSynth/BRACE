"""Compare all development-year TabPFN-2.6 posteriors with series C3."""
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


def compare(args) -> dict:
    R.check_manifest()
    noise = json.loads(args.selfcheck.read_text(encoding="utf-8"))
    if noise["status"] != "passed" or noise["cells"] != 27:
        raise SystemExit("the quarter self-check did not pass")
    tolerance = max(4 * noise["max_noise"], 1e-6)
    yearly = {}
    for year in R.YEARS:
        own_rec, own = R.load_record(args.output_dir / f"tabpfn_{year}")
        R.same_package({f"tabpfn_{year}": own_rec}, R.check_manifest())
        if own_rec["ckpt_sha256"] != T.CKPT_SHA256:
            raise SystemExit(f"{year}: checkpoint mismatch")
        stem = args.reference_dir / f"series_C3_{year}"
        ref_rec = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        if ref_rec["candidate"] != "C3" or ref_rec["year"] != year:
            raise SystemExit(f"{year}: reference identity mismatch")
        ref_file = stem.parent / f"{stem.name}_arrays.npz"
        if R.sha256_file(ref_file) != ref_rec["arrays_sha256"] or ref_rec["weight_sha256"] != T.CKPT_SHA256:
            raise SystemExit(f"{year}: reference mismatch")
        if ref_rec["input_sha256"][f"cpu_{year}_arrays.npz"] != own_rec["cpu_arrays_sha256"]:
            raise SystemExit(f"{year}: episode source mismatch")
        compared, max_diff = 0, 0.0
        with np.load(ref_file) as reference:
            for quarter in R.m.quarters_of(year):
                for structure in STRUCTURES:
                    for support_seed in R.m.SUPPORT_SEEDS:
                        for model_seed in R.m.MODEL_SEEDS:
                            key = f"{quarter}__{model_seed}__{support_seed}"
                            for prefix in ("q", "o"):
                                a = own[f"{prefix}__TabPFN-{structure}__{key}"]
                                b = reference[f"{prefix}__{structure}__{key}"]
                                if a.shape != b.shape:
                                    raise RuntimeError(f"{structure}/{key}: shape mismatch")
                                difference = float(np.abs(a - b).max())
                                if difference > tolerance:
                                    raise RuntimeError(
                                        f"{structure}/{key}: posterior difference {difference} > {tolerance}")
                                compared += 1
                                max_diff = max(max_diff, difference)
        if compared != 216:
            raise RuntimeError(f"{year}: compared {compared} posterior arrays, expected 216")
        yearly[str(year)] = {"arrays": compared, "max_difference": max_diff}
    result = {"status": "passed", "years": R.YEARS, "structures": STRUCTURES,
              "tolerance": tolerance, "selfcheck_max_noise": noise["max_noise"], "yearly": yearly}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit("comparison record already exists")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--selfcheck", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    result = compare(parser.parse_args())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
