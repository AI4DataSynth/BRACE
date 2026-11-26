"""Read-only pre-check of the FDIC data roots before any method runs on them. The ports (scripts/tgar,
scripts/hftcrnet) raise on some input problems and silently drop others, so the layout they assume is checked here
first.

Per data root (primary, secondary) and file quarter 2016Q1..2022Q4:
  1. the header is exactly index, the 70 feature columns, rank_next_quarter, srisk_ratio, srisk_value (the same list
     in every file);
  2. index is 0..n-1 in file order, with the same n in every quarter;
  3. every feature is finite and no feature column is constant within a quarter;
  4. the SRISK columns exist (blank is allowed; the count of non-blank values is reported);
  5. the edge file has exactly Sourceid,Targetid,Weights, is non-empty, every id is an integer in [0, n), every
     weight finite and > 0; self-loops and duplicate pairs are counted.
Across the two roots: the feature columns and the edge files are identical (only the label differs).

The label column is never parsed: every node file is read with usecols excluding rank_next_quarter. No quarter
after file 2022Q4 exists in these roots. Writes precheck_ports.json beside this file.

    python external/fdic_callreport/precheck_ports.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOTS = {"primary": HERE / "datasets" / "primary", "secondary": HERE / "datasets" / "secondary"}
QUARTERS = [f"{y}Q{q}" for y in range(2016, 2023) for q in range(1, 5)]
LABEL = "rank_next_quarter"
TAIL = [LABEL, "srisk_ratio", "srisk_value"]
N_FEATURES = 70


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return f.readline().rstrip("\r\n").split(",")


def check_nodes(path: Path, columns: list[str]) -> tuple[dict, np.ndarray]:
    cols = header(path)
    problems = []
    if cols != columns:
        problems.append("header differs from the first file's")
    if cols[0] != "index" or cols[-3:] != TAIL or len(cols) != 1 + N_FEATURES + 3:
        problems.append(f"layout: {len(cols)} columns, first {cols[0]!r}, last three {cols[-3:]}")
    keep = [c for c in cols if c != LABEL]
    frame = pd.read_csv(path, usecols=keep)
    index = frame["index"].to_numpy()
    n = len(index)
    if not np.array_equal(index, np.arange(n)):
        problems.append("index is not 0..n-1 in file order")
    features = frame[cols[1:1 + N_FEATURES]].to_numpy(dtype=np.float64)
    nonfinite = int((~np.isfinite(features)).sum())
    if nonfinite:
        problems.append(f"{nonfinite} non-finite feature values")
    spread = np.nanmax(features, axis=0) - np.nanmin(features, axis=0)
    constant = [cols[1 + j] for j in np.flatnonzero(spread == 0)]
    if constant:
        problems.append(f"constant feature columns: {constant}")
    srisk = {c: int(frame[c].notna().sum()) for c in ("srisk_ratio", "srisk_value")}
    return {"n": n, "nonfinite_features": nonfinite, "constant_columns": constant, "srisk_non_blank": srisk,
            "problems": problems}, features


def check_edges(path: Path, n: int) -> tuple[dict, str]:
    problems = []
    cols = header(path)
    if cols != ["Sourceid", "Targetid", "Weights"]:
        problems.append(f"edge header {cols}")
    frame = pd.read_csv(path)
    m = len(frame)
    if m == 0:
        problems.append("no edges")
        return {"edges": 0, "problems": problems}, sha256(path)
    ids = frame[["Sourceid", "Targetid"]].to_numpy()
    if not np.issubdtype(ids.dtype, np.integer):
        problems.append(f"ids are {ids.dtype}, not integers")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= n:
        problems.append(f"ids outside [0, {n}): min {lo}, max {hi}")
    w = frame["Weights"].to_numpy(dtype=np.float64)
    bad_w = int((~np.isfinite(w) | (w <= 0)).sum())
    if bad_w:
        problems.append(f"{bad_w} weights not finite and > 0")
    self_loops = int((ids[:, 0] == ids[:, 1]).sum())
    duplicates = int(m - len(np.unique(ids, axis=0)))
    touched = int(len(np.unique(ids)))
    return {"edges": m, "id_min": lo, "id_max": hi, "banks_touched": touched, "self_loops": self_loops,
            "duplicate_pairs": duplicates, "nonpositive_or_nonfinite_weights": bad_w, "problems": problems}, sha256(path)


def main() -> None:
    report: dict = {"quarters": QUARTERS, "roots": {}}
    features_by_root: dict = {}
    edge_hash_by_root: dict = {}
    for name, root in ROOTS.items():
        present = sorted(p.stem for p in (root / "nodes").glob("*.csv"))
        if present != QUARTERS:
            raise SystemExit(f"{name}: node files {present[:3]}...{present[-3:]} are not exactly 2016Q1..2022Q4")
        columns = header(root / "nodes" / f"{QUARTERS[0]}.csv")
        per_quarter, ns = {}, set()
        for q in QUARTERS:
            nodes, features = check_nodes(root / "nodes" / f"{q}.csv", columns)
            edges, edge_hash = check_edges(root / "edges" / f"edge_{q}.csv", nodes["n"])
            per_quarter[q] = {"nodes": nodes, "edges": edges}
            ns.add(nodes["n"])
            features_by_root.setdefault(name, {})[q] = features
            edge_hash_by_root.setdefault(name, {})[q] = edge_hash
        problems = [f"{q} nodes: {p}" for q in QUARTERS for p in per_quarter[q]["nodes"]["problems"]]
        problems += [f"{q} edges: {p}" for q in QUARTERS for p in per_quarter[q]["edges"]["problems"]]
        if len(ns) != 1:
            problems.append(f"bank counts differ across quarters: {sorted(ns)}")
        report["roots"][name] = {"feature_columns": columns[1:1 + N_FEATURES], "n": sorted(ns),
                                 "per_quarter": per_quarter, "problems": problems}
    same_features = all(np.array_equal(features_by_root["primary"][q], features_by_root["secondary"][q],
                                       equal_nan=True) for q in QUARTERS)
    same_edges = all(edge_hash_by_root["primary"][q] == edge_hash_by_root["secondary"][q] for q in QUARTERS)
    same_columns = report["roots"]["primary"]["feature_columns"] == report["roots"]["secondary"]["feature_columns"]
    report["across_roots"] = {"same_feature_columns": same_columns, "same_feature_values": same_features,
                              "same_edge_files": same_edges}
    all_problems = [f"{name}: {p}" for name in ROOTS for p in report["roots"][name]["problems"]]
    if not (same_features and same_edges and same_columns):
        all_problems.append("the two roots differ outside the label")
    report["passed"] = not all_problems
    report["problems"] = all_problems
    (HERE / "precheck_ports.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    edges = [report["roots"]["primary"]["per_quarter"][q]["edges"] for q in QUARTERS]
    print(json.dumps({"passed": report["passed"], "problems": all_problems, "n": report["roots"]["primary"]["n"],
                      "edges_min_max": [min(e["edges"] for e in edges), max(e["edges"] for e in edges)],
                      "self_loops_total": sum(e.get("self_loops", 0) for e in edges),
                      "duplicate_pairs_total": sum(e.get("duplicate_pairs", 0) for e in edges),
                      "across_roots": report["across_roots"]}, indent=1))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
