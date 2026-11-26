"""Label-free checks of the built panel: bank count, rows and columns per file, finite features, edge files, hashes.

The rank_next_quarter column is never read (usecols excludes it) and sealed/ is not opened.
    python check_label_free.py [--root DIR] [--output FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TAIL = ["rank_next_quarter", "srisk_ratio", "srisk_value"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root: Path) -> dict:
    report = json.loads((root / "build_report.json").read_text(encoding="utf-8"))
    columns = report["columns"]
    n = len(pd.read_csv(root / "cert_map.csv"))
    quarters = pd.read_csv(root / "quarter_map.csv")
    failures: list[str] = []
    out: dict = {"banks": n, "file_quarters": len(quarters), "columns": len(columns)}

    listed = report["files_sha256"]
    wrong = [name for name, digest in listed.items() if sha256(root / name) != digest]
    out["hashes_checked"], out["hash_mismatches"] = len(listed), wrong
    failures += [f"sha256 mismatch: {name}" for name in wrong]

    digests: dict[str, dict[str, str]] = {}
    for name in ("primary", "secondary"):
        nodes = sorted((root / "datasets" / name / "nodes").glob("*.csv"))
        edges = sorted((root / "datasets" / name / "edges").glob("edge_*.csv"))
        if len(nodes) != len(quarters) or len(edges) != len(quarters):
            failures.append(f"{name}: {len(nodes)} node and {len(edges)} edge files for {len(quarters)} quarters")
        per_file = {}
        for path in nodes:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            if header != ["index", *columns, *TAIL]:
                failures.append(f"{name}/{path.name}: unexpected header")
                continue
            frame = pd.read_csv(path, usecols=["index", *columns])
            x = frame[columns].to_numpy(dtype=np.float64)
            ok = (len(frame) == n and np.array_equal(frame["index"].to_numpy(), np.arange(n))
                  and bool(np.isfinite(x).all()))
            if not ok:
                failures.append(f"{name}/{path.name}: rows {len(frame)}, finite {bool(np.isfinite(x).all())}")
            digests.setdefault(path.name, {})[name] = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            per_file[path.stem] = {"rows": len(frame), "feature_columns": x.shape[1]}
        edge_stats = {}
        for path in edges:
            e = pd.read_csv(path)
            src, dst, w = (e[c].to_numpy() for c in ("Sourceid", "Targetid", "Weights"))
            ok = (list(e.columns) == ["Sourceid", "Targetid", "Weights"] and len(e) > 0
                  and src.min() >= 0 and dst.min() >= 0 and max(src.max(), dst.max()) < n
                  and not np.any(src == dst) and bool(np.isfinite(w).all()) and bool((w > 0).all()))
            if not ok:
                failures.append(f"{name}/{path.name}: invalid edges")
            edge_stats[path.stem] = {"edges": len(e), "banks_with_edges": int(np.unique(np.r_[src, dst]).size)}
        out[name] = {"node_files": per_file, "edge_files": edge_stats}

    same_features = all(len(set(d.values())) == 1 and len(d) == 2 for d in digests.values())
    same_edges = all(sha256(root / "datasets/primary/edges" / p.name) == sha256(p)
                     for p in (root / "datasets/secondary/edges").glob("edge_*.csv"))
    out["primary_secondary_same_features"], out["primary_secondary_same_edges"] = same_features, same_edges
    if not (same_features and same_edges):
        failures.append("primary and secondary differ outside the label column")
    out["network"] = [{k: r[k] for k in ("quarter", "file", "edges", "iterations", "converged")}
                      for r in report.get("network", [])]
    out["panel_steps"] = report["panel_steps"]
    out["frozen_loader"] = report.get("frozen_loader")
    out["failures"] = failures
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, help="default: ROOT/label_free_check.json")
    args = parser.parse_args()
    result = main(args.root.resolve())
    (args.output or args.root / "label_free_check.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"banks {result['banks']}, file quarters {result['file_quarters']}, hashes {result['hashes_checked']}, "
          f"failures {len(result['failures'])}")
    for line in result["failures"]:
        print("FAIL", line)
