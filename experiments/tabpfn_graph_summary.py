"""TabPFN v2 with graph columns (tabpfn_graph.py) against the archived lag component on the development years.

    python experiments/tabpfn_graph_summary.py --run-dir <tabpfn_graph output> --output <file>

Both arms are decoded with tabpfn_graph.decode. A cell is one (model seed, support seed) pair averaged over the
quarters; the difference is graph minus lag per cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tabpfn_graph as G

DECODERS = ("Dinf", "BCTS+Wopt10")


def mean(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def score(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    return {"macro_f1": G.K.macro_f1(pred, truth), "accuracy": G.K.accuracy(pred, truth)}


def evaluate(year: int, graph: dict[str, np.ndarray], cpu_dir: Path, arms_dir: Path,
             keys: list[tuple[str, int, int]]) -> dict:
    G.check_year(year)
    cpu = G.load_cpu(cpu_dir, year)
    with np.load(cpu_dir / f"tabpfn_{year}_arrays.npz") as archive:
        baseline = {name: archive[name] for quarter, rs, seed in keys
                    for name in (f"q__TabPFN-lag__{quarter}__{rs}__{seed}",
                                 f"o__TabPFN-lag__{quarter}__{rs}__{seed}")}
    order = json.loads((arms_dir / "arms_dev.json").read_text(encoding="utf-8"))["arm_order"]
    row = order.index("TabPFN-lag+Dinf")
    all_scores = {decoder: {group: {} for group in ("graph", "baseline")} for decoder in DECODERS}
    with np.load(arms_dir / "arms_dev.npz") as arms:
        for quarter, rs, seed in keys:
            key = f"{quarter}__{rs}__{seed}"
            ys = cpu[f"ys__{quarter}__{seed}"].astype(np.int64)
            truth = cpu[f"truthq__{quarter}__{seed}"].astype(np.int64)
            q = graph[f"q__TabPFN-graph__{key}"]
            o = graph[f"o__TabPFN-graph__{key}"]
            bq = baseline[f"q__TabPFN-lag__{key}"]
            bo = baseline[f"o__TabPFN-lag__{key}"]
            if q.shape != bq.shape or o.shape != bo.shape:
                raise RuntimeError(f"{key}: graph and baseline posterior shapes differ")
            graph_pred, base_pred = G.decode(q, o, ys), G.decode(bq, bo, ys)
            if not np.array_equal(base_pred["Dinf"], arms[f"pred__{key}"][row]):
                raise RuntimeError(f"{key}: archived Dinf prediction differs from arm")
            for decoder in DECODERS:
                all_scores[decoder]["graph"][key] = score(graph_pred[decoder], truth)
                all_scores[decoder]["baseline"][key] = score(base_pred[decoder], truth)
                saved = graph.get(f"pred__{decoder}__{key}")
                if saved is not None and not np.array_equal(saved, graph_pred[decoder]):
                    raise RuntimeError(f"{key}: saved graph prediction differs from decoded posterior")
    result = {"episodes": len(keys), "decoders": {}}
    for decoder in DECODERS:
        scores = all_scores[decoder]
        metric = {}
        for group in ("graph", "baseline"):
            metric[group] = {name: mean([scores[group][f"{q}__{rs}__{s}"][name] for q, rs, s in keys])
                             for name in ("macro_f1", "accuracy")}
        cells = {}
        for rs, seed in sorted({(rs, seed) for _, rs, seed in keys}):
            relevant = [f"{q}__{r}__{s}" for q, r, s in keys if (r, s) == (rs, seed)]
            cells[f"{rs}/{seed}"] = mean([scores["graph"][key]["macro_f1"] - scores["baseline"][key]["macro_f1"]
                                          for key in relevant])
        metric["graph_minus_baseline"] = {"macro_f1_by_cell": cells,
                                           "macro_f1_mean": mean(list(cells.values())),
                                           "accuracy": metric["graph"]["accuracy"]
                                           - metric["baseline"]["accuracy"]}
        result["decoders"][decoder] = metric
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cpu-dir", type=Path, default=G.ARCHIVE)
    parser.add_argument("--arms-dir", type=Path, default=G.ROOT / "results" / "dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-arrays", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite summary")
    if args.pilot_arrays:
        with np.load(args.pilot_arrays) as archive:
            graph = {name: archive[name] for name in archive.files}
        summary = {"mode": "pilot", "years": {"2019": evaluate(
            2019, graph, args.cpu_dir, args.arms_dir, [("2019Q1", 0, 43)])}}
    else:
        if args.run_dir is None:
            raise SystemExit("--run-dir is required for the full summary")
        years = {}
        for year in G.YEARS:
            stem = args.run_dir / f"tabpfn_graph_{year}"
            record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            array_path = Path(f"{stem}_arrays.npz")
            if record["year"] != year or record["episodes"] != 36 or G.sha256(array_path) != record["arrays_sha256"]:
                raise RuntimeError(f"{year}: run record is incomplete or has a different checksum")
            with np.load(array_path) as archive:
                graph = {name: archive[name] for name in archive.files}
            keys = [(q, rs, seed) for q in G.M.quarters_of(year)
                    for rs in G.M.MODEL_SEEDS for seed in G.M.SUPPORT_SEEDS]
            years[str(year)] = evaluate(year, graph, args.cpu_dir, args.arms_dir, keys)
        summary = {"mode": "formal", "years": years, "episodes": 144}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": args.output.name, "mode": summary["mode"],
                      "episodes": sum(x["episodes"] for x in summary["years"].values())}), flush=True)


if __name__ == "__main__":
    main()
