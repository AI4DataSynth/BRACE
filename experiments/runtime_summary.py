"""Wall-clock seconds recorded by the producers of the 2023 run, per year.

All producers of that run ran on one server: GPU stages on an NVIDIA A800 80GB, CPU stages with 4 BLAS/OpenMP
threads. Only the `seconds` fields already in the records are used. The graph models and LightGBM did not record
their time.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "results/raw/runs/fdic_y2023_20260928_023517/pulled"
YEARS = (2019, 2020, 2021, 2022, 2023)
PRODUCERS = (
    ("BRACE, CPU components", "brace/out/cpu_{year}.json"),
    ("BRACE, TabPFN components", "brace/out/tabpfn_{year}.json"),
    ("TabPFN v2, lag", "main/part_b/tabpfn_lag_{year}.json"),
    ("TabPFN v2, sl", "main/part_b/tabpfn_sl_{year}.json"),
    ("TabPFN v2, hs1", "main/part_c/tabpfn_hs1_{year}.json"),
    ("TabPFN v2, hs2", "main/part_c/tabpfn_hs2_{year}.json"),
    ("support-set and pooled models", "main/part_a/step4a_{year}.json"),
    ("v4", "main/v4/sota_v4_frozen_{year}.json"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--output", default="results/ablation/runtime.json")
    args = parser.parse_args()
    run = ROOT / args.run

    rows = {}
    for name, pattern in PRODUCERS:
        rows[name] = {}
        for year in YEARS:
            record = read(run / pattern.format(year=year))
            rows[name][str(year)] = {"seconds": record["seconds"], "device": record.get("device", "cpu")}
    stack = read(run / "brace/out/brace_frozen.json")
    threads = read(run / "brace/out/cpu_2019.json")["environment"]["threads"]
    out = {
        "run": args.run,
        "producers": rows,
        "brace_stacking": {"seconds": stack["seconds"], "episodes": len(stack["episodes"])},
        "cpu_threads": threads,
    }
    path = ROOT / args.output
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")

    print("producer | " + " | ".join(str(y) for y in YEARS) + " | device")
    for name, by_year in rows.items():
        cells = " | ".join(f"{by_year[str(y)]['seconds']:.0f}" for y in YEARS)
        print(f"{name} | {cells} | {by_year['2019']['device']}")
    print(f"BRACE stacking: {stack['seconds']:.1f} s for {len(stack['episodes'])} episodes")


if __name__ == "__main__":
    main()
