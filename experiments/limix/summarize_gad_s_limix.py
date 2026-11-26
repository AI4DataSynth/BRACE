"""Local verification and summary for Protocol S LimiX-16M GAD results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "interbank-rating"
sys.path.insert(0, str(PROJECT))
from experiments.gad.metrics import find_threshold, score  # noqa: E402

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
METRIC_NAMES = ("auroc", "auprc", "macro_f1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_run(run_dir: Path, split_dir: Path, dataset: str, seed: int) -> dict:
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    npz_path = run_dir / "pred.npz"
    if rec.get("status") != "completed" or sha256_file(npz_path) != rec.get("pred_sha256"):
        raise RuntimeError(f"{dataset}/{seed}: incomplete or hash mismatch")
    with np.load(split_dir / f"{dataset}.npz") as sp:
        y_all = sp["label"]
        val_id = sp["val"]
        test_id = sp["test"]
    with np.load(npz_path) as arr:
        if not (np.array_equal(arr["val_node_id"], val_id) and np.array_equal(arr["test_node_id"], test_id)):
            raise RuntimeError(f"{dataset}/{seed}: split node IDs differ from pinned S split")
        y_val = y_all[val_id]
        y_test = y_all[test_id]
        arms = {}
        arm_map = {
            "BRACE-LimiX-v2": ("v2_val_p1", "v2_test_p1", "BRACE-v2"),
            "BRACE-LimiX-v1": ("v1_val_p1", "v1_test_p1", "BRACE-v1"),
            "BRACE-LimiX-ego": ("v2_val_components", "v2_test_components", "BRACE-v2-ego"),
            "LimiX-ego": ("val_components", "test_components", "TabPFN-ego"),
            "LimiX-graph": ("val_components", "test_components", "TabPFN-graph"),
            "LR-ego-v1": ("v1_val_components", "v1_test_components", "LR-ego"),
            "LR-graph-v1": ("v1_val_components", "v1_test_components", "LR-graph"),
            "LR-ego-v2": ("v2_val_components", "v2_test_components", "LR-v2-ego"),
            "LR-graph-v2": ("v2_val_components", "v2_test_components", "LR-v2-graph"),
        }
        for alias, (vk, tk, rec_key) in arm_map.items():
            if alias == "BRACE-LimiX-ego":
                vp, tp = arr["v2_ego_val_p1"], arr["v2_ego_test_p1"]
            elif vk.endswith("_components"):
                idx = 0 if "ego" in alias else 1
                if alias.startswith("LR"):
                    idx += 2
                vp, tp = arr[vk][idx], arr[tk][idx]
            else:
                vp, tp = arr[vk], arr[tk]
            th = find_threshold(y_val, vp)
            sc = score(y_test, tp, th)
            if rec_key in rec["evaluation"]:
                for m in METRIC_NAMES:
                    if abs(sc[m] - rec["evaluation"][rec_key]["test"][m]) > 1e-12:
                        raise RuntimeError(f"{dataset}/{seed}/{alias}/{m}: metric mismatch")
            arms[alias] = {"threshold": th, "test": sc}
    return {"dataset": dataset, "seed": seed, "seconds": rec["seconds"], "arms": arms}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gad-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    cells = {}
    for ds in DATASETS:
        ds_rows = [verify_run(args.gad_dir / ds / f"seed_{s}", args.split_dir, ds, s) for s in range(5)]
        rows.extend(ds_rows)
        cells[ds] = {}
        for arm in ds_rows[0]["arms"]:
            cells[ds][arm] = {}
            for m in METRIC_NAMES:
                vals = np.array([r["arms"][arm]["test"][m] for r in ds_rows], dtype=np.float64)
                cells[ds][arm][m] = {
                    "n": len(vals),
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)),
                }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"datasets": list(DATASETS), "seeds": [0, 1, 2, 3, 4], "cells": cells, "runs": rows}
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("Dataset | Arm | AUROC | AUPRC | Macro-F1")
    for ds in DATASETS:
        for arm in ("BRACE-LimiX-v2", "BRACE-LimiX-v1", "LimiX-ego", "LimiX-graph"):
            st = cells[ds][arm]
            print(
                f"{ds:8s} | {arm:15s} | "
                f"{st['auroc']['mean']:.4f}+-{st['auroc']['std']:.4f} | "
                f"{st['auprc']['mean']:.4f}+-{st['auprc']['std']:.4f} | "
                f"{st['macro_f1']['mean']:.4f}+-{st['macro_f1']['std']:.4f}"
            )


if __name__ == "__main__":
    main()
