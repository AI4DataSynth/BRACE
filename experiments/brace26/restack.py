"""Run the frozen stack on selected CPU and earlier or newer tabular posteriors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent / "package"
sys.path.insert(0, str(PACKAGE))
import run_brace as R  # noqa: E402
import brace_tabpfn as T  # noqa: E402
from weight_check import check_record_weight, load_expected_weights  # noqa: E402

CPU_NAMES = ("SLP0", "SLPr", "M2_0", "M2r", "Gplain")


def requested(spec: str) -> tuple[str, ...]:
    names = []
    for item in spec.split(","):
        if item in CPU_NAMES:
            names.append(item)
            continue
        version, sep, structure = item.partition(":")
        if not sep or version not in ("v2", "v25", "v26") or structure not in T.STRUCTURES:
            raise SystemExit(f"invalid component: {item}")
        names.append(f"TabPFN-{version}-{structure}")
    if len(set(names)) != len(names) or not names:
        raise SystemExit("components must be nonempty and unique")
    return tuple(names)


def run(args) -> dict:
    R.check_manifest()
    R.check_threads()
    R.check_priority()
    components = requested(args.components)
    expected = load_expected_weights()
    R.fresh(args.output)
    comp: dict = {}
    inputs = {}
    for year in R.YEARS:
        cpu_rec, cpu = R.load_record(args.cpu_dir / f"cpu_{year}")
        R.same_package({f"cpu_{year}": cpu_rec}, R.check_manifest())
        comp.update(cpu)
        inputs[f"cpu_{year}"] = cpu_rec["arrays_sha256"]
        for version, directory in (("v2", args.v2_dir), ("v25", args.v25_dir),
                                   ("v26", args.v26_dir)):
            if not any(name.startswith(f"TabPFN-{version}-") for name in components):
                continue
            if directory is None:
                raise SystemExit(f"{version}: source directory is required")
            rec, arrays = R.load_record(directory / f"tabpfn_{year}")
            check_record_weight(rec, version, expected)
            if rec["cpu_arrays_sha256"] != cpu_rec["arrays_sha256"]:
                raise SystemExit(f"{version}/{year}: CPU source mismatch")
            if version == "v26":
                R.same_package({f"tabpfn_{year}": rec}, R.check_manifest())
            if rec["data"] != cpu_rec["data"]:
                raise SystemExit(f"{version}/{year}: panel mismatch")
            for key, value in arrays.items():
                for structure in T.STRUCTURES:
                    marker = f"__TabPFN-{structure}__"
                    if marker in key:
                        comp[key.replace(marker, f"__TabPFN-{version}-{structure}__")] = value
            inputs[f"{version}_{year}"] = rec["arrays_sha256"]
    arrays, episodes, yearly = R.stack_stage(comp, R.YEARS, "frozen", components)
    record = {"stage": "restack", "mode": "frozen", "years": R.YEARS, "components": components,
              "inputs": inputs, "weight_sources": expected, "episodes": episodes, "yearly": yearly,
              "manifest": R.check_manifest(),
              "environment": R.environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    R.write_record(args.output, record, arrays)
    return {"written": str(args.output.name), "episodes": len(episodes), "components": components}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path)
    parser.add_argument("--v25-dir", type=Path)
    parser.add_argument("--v26-dir", type=Path)
    parser.add_argument("--components", required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
