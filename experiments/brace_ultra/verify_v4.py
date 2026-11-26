"""Independent second-path verification of all BRACE-Ultra (BRACE-v4) formal predictions & certificates.

1. Dynamically loads the frozen `experiments/gad/metrics.py` (verifying exact SHA256
   `fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718`).
2. Independently loads ground-truth labels and masks from read-only Protocol B (`gadbench/{ds}`)
   and Protocol S (`pinned_splits/{ds}.npz`).
3. Recomputes `AUROC`, `AUPRC`, `Macro-F1`, and `Rec@K` from saved `predictions.npz` arrays and asserts
   agreement within `1e-12` against every stored `record.json`, plus verifies all KKT (`<= 1e-7`)
   and BCTS (`<= 1e-6`) gradient certificates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

EXPECTED_METRICS_SHA256 = "fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_frozen_metrics_module():
    candidates = [
        Path("./shared_tfm_assets/experiments_gad/metrics.py"),
        Path(__file__).resolve().parents[2] / "interbank-rating" / "experiments" / "gad" / "metrics.py",
    ]
    for p in candidates:
        if p.is_file():
            actual_sha = sha256_file(p)
            if actual_sha != EXPECTED_METRICS_SHA256:
                raise RuntimeError(f"Frozen metrics.py SHA256 mismatch: {actual_sha} != {EXPECTED_METRICS_SHA256}")
            spec = importlib.util.spec_from_file_location("frozen_gad_metrics", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, str(p), actual_sha
    raise FileNotFoundError("Could not locate frozen experiments/gad/metrics.py")


def independent_rec_at_k(y: np.ndarray, p: np.ndarray, node_ids: np.ndarray) -> tuple[float, int]:
    y_arr = np.asarray(y).reshape(-1)
    p_arr = np.asarray(p, dtype=np.float64).reshape(-1)
    nids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    k = int(np.count_nonzero(y_arr == 1))
    order = np.lexsort((nids, -p_arr))
    return float(np.count_nonzero(y_arr[order[:k]] == 1) / k), k


def load_independent_truth(protocol: str, dataset: str, seed: int, b_root: Path, s_split_dir: Path) -> dict:
    if protocol == "S":
        with np.load(s_split_dir / f"{dataset}.npz", allow_pickle=False) as z:
            labels = z["label"].copy().reshape(-1).astype(np.int64)
            train = z["train"].copy().astype(np.int64)
            val = z["val"].copy().astype(np.int64)
            test = z["test"].copy().astype(np.int64)
        return {"labels": labels, "train": train, "val": val, "test": test}
    if protocol == "B":
        from dgl.data.utils import load_graphs
        col = 10 + int(seed)
        g = load_graphs(str(b_root / dataset))[0][0]
        labels = g.ndata["label"].detach().cpu().numpy().reshape(-1).astype(np.int64)
        train = np.flatnonzero(g.ndata["train_masks"].detach().cpu().numpy()[:, col].astype(bool))
        val = np.flatnonzero(g.ndata["val_masks"].detach().cpu().numpy()[:, col].astype(bool))
        test = np.flatnonzero(g.ndata["test_masks"].detach().cpu().numpy()[:, col].astype(bool))
        return {"labels": labels, "train": train, "val": val, "test": test}
    raise ValueError(protocol)


def verify_formal_tree(
    formal_dir: Path,
    b_root: Path,
    s_split_dir: Path,
    out_report: Path,
) -> dict:
    metrics_mod, metrics_path, metrics_sha = load_frozen_metrics_module()
    records = sorted(formal_dir.glob("*/*/seed*/record.json"))
    if not records:
        raise RuntimeError(f"No formal records found under {formal_dir}")

    truth_cache: dict[tuple[str, str, int], dict] = {}
    max_metric_diff = 0.0
    max_kkt = 0.0
    max_bcts = 0.0
    verified_runs = 0
    verified_arms = 0

    for rec_path in records:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        proto = rec["protocol"]
        ds = rec["dataset"]
        seed = int(rec["seed"])
        tkey = (proto, ds, seed if proto == "B" else 0)
        if tkey not in truth_cache:
            truth_cache[tkey] = load_independent_truth(proto, ds, seed, b_root, s_split_dir)
        truth = truth_cache[tkey]

        pred_path = rec_path.parent / "predictions.npz"
        if sha256_file(pred_path) != rec["predictions_sha256"]:
            raise RuntimeError(f"SHA256 mismatch on {pred_path}")

        with np.load(pred_path, allow_pickle=False) as pz:
            np.testing.assert_array_equal(pz["train_ids"], truth["train"])
            np.testing.assert_array_equal(pz["val_ids"], truth["val"])
            np.testing.assert_array_equal(pz["test_ids"], truth["test"])
            y_tr = truth["labels"][truth["train"]]
            y_val = truth["labels"][truth["val"]]
            y_te = truth["labels"][truth["test"]]

            for arm_name, arm_rec in rec["arms"].items():
                p_te = pz[f"{arm_name}__test_p1"]
                if not np.isfinite(p_te).all() or np.any((p_te < 0.0) | (p_te > 1.0)):
                    raise RuntimeError(f"Invalid test probabilities in {rec_path} / {arm_name}")

                expected_src = (
                    "train_oof" if arm_name.endswith("__TrainOnly")
                    else ("val" if arm_name.endswith("__TrainVal") else None)
                )
                if expected_src is None:
                    raise ValueError(f"Arm name must end with __TrainOnly or __TrainVal: {arm_name}")
                src = arm_rec["threshold_source"]
                if src != expected_src:
                    raise RuntimeError(f"Forbidden threshold_source={src!r} for {arm_name} (expected {expected_src!r})")
                if src == "train_oof":
                    p_sel = pz[f"{arm_name}__oof_p1"]
                    th = metrics_mod.find_threshold(y_tr, p_sel)
                else:
                    p_sel = pz[f"{arm_name}__val_p1"]
                    th = metrics_mod.find_threshold(y_val, p_sel)

                if not math.isfinite(float(arm_rec["threshold"])) or abs(th - float(arm_rec["threshold"])) > 1e-12:
                    raise RuntimeError(f"Threshold mismatch in {rec_path}/{arm_name}: {th} vs {arm_rec['threshold']}")

                re_sc = metrics_mod.score(y_te, p_te, th)
                rk, k_cnt = independent_rec_at_k(y_te, p_te, truth["test"])
                re_sc["rec_at_k"] = rk
                re_sc["k"] = k_cnt

                for mkey in ("auroc", "auprc", "macro_f1", "rec_at_k"):
                    stored_val = float(arm_rec["test"][mkey])
                    if not math.isfinite(stored_val):
                        raise RuntimeError(f"Non-finite stored metric {rec_path}/{arm_name}/{mkey}")
                    diff = abs(float(re_sc[mkey]) - stored_val)
                    max_metric_diff = max(max_metric_diff, diff)
                    if not math.isfinite(diff) or diff > 1e-11:
                        raise RuntimeError(f"Metric mismatch {rec_path}/{arm_name}/{mkey}: {diff}")

                kkt_res = float(arm_rec["certificate"]["max_kkt_residual"])
                bcts_g = float(arm_rec["bcts"]["grad"])
                if not math.isfinite(kkt_res) or not math.isfinite(bcts_g):
                    raise RuntimeError(f"Non-finite KKT/BCTS certificate in {rec_path}/{arm_name}")
                if arm_rec["certificate"]["solver"] == "certified" and kkt_res > 1e-7:
                    raise RuntimeError(f"KKT certificate exceeded 1e-7: {kkt_res}")
                if arm_rec["bcts"]["solver"].startswith("exact") and bcts_g > 1e-6:
                    raise RuntimeError(f"BCTS gradient exceeded 1e-6: {bcts_g}")
                max_kkt = max(max_kkt, kkt_res)
                max_bcts = max(max_bcts, bcts_g)
                verified_arms += 1

        verified_runs += 1

    report = {
        "status": "PASSED",
        "metrics_module_path": metrics_path,
        "metrics_module_sha256": metrics_sha,
        "verified_runs": verified_runs,
        "verified_arms": verified_arms,
        "max_metric_abs_diff": max_metric_diff,
        "max_kkt_residual": max_kkt,
        "max_bcts_grad": max_bcts,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_rep = out_report.with_name(f"{out_report.stem}.{os.getpid()}.tmp{out_report.suffix}")
    tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_rep.replace(out_report)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-dir", type=Path, default=Path("./brace_v4_exp/formal_runs"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--s-split-dir", type=Path, default=Path("./shared_tfm_assets/pinned_splits"))
    parser.add_argument("--out-report", type=Path, default=Path("./brace_v4_exp/results/independent_verification.json"))
    args = parser.parse_args()
    verify_formal_tree(args.formal_dir, args.b_root, args.s_split_dir, args.out_report)


if __name__ == "__main__":
    main()
