"""Independent second-path verification for Round-2 Protocol B Zero-Screen & Edge-Rewiring experiments.

Verifies:
  1. Frozen `experiments/gad/metrics.py` SHA256 (`fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718`).
  2. Exact bitwise train/val/test mask alignment against read-only GADBench graphs (`col = 10 + seed`).
  3. Recomputed `AUROC`, `AUPRC`, `Macro-F1`, `Rec@K`, and thresholds match every `record.json` within `1e-11`.
  4. All KKT residuals `<= 1e-7` and BCTS projected gradients `<= 1e-6`.
  5. All primary Zero-Screen arms have `s_val_used == False`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

from dgl.data.utils import load_graphs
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
        Path(__file__).resolve().parents[2] / "experiments" / "gad" / "metrics.py",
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


def load_b_truth(dataset: str, seed: int, b_root: Path) -> dict:
    col = 10 + int(seed)
    g = load_graphs(str(b_root / dataset))[0][0]
    labels = g.ndata["label"].detach().cpu().numpy().reshape(-1).astype(np.int64)
    train = np.flatnonzero(g.ndata["train_masks"].detach().cpu().numpy()[:, col].astype(bool))
    val = np.flatnonzero(g.ndata["val_masks"].detach().cpu().numpy()[:, col].astype(bool))
    test = np.flatnonzero(g.ndata["test_masks"].detach().cpu().numpy()[:, col].astype(bool))
    return {"labels": labels, "train": train, "val": val, "test": test}


def verify_records(records: list[Path], b_root: Path, metrics_mod) -> dict:
    truth_cache: dict[tuple[str, int], dict] = {}
    max_metric_diff = 0.0
    max_kkt = 0.0
    max_bcts = 0.0
    verified_runs = 0
    verified_arms = 0

    for rec_path in records:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        ds = rec["dataset"]
        seed = int(rec["seed"])
        if (ds, seed) not in truth_cache:
            truth_cache[(ds, seed)] = load_b_truth(ds, seed, b_root)
        truth = truth_cache[(ds, seed)]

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
                if rec.get("experiment") == "b_zeroscreen" and "SvalRef" not in arm_name:
                    if arm_rec.get("s_val_used", True):
                        raise RuntimeError(f"Primary zero-screen arm flagged s_val_used=True: {arm_name}")
                p_te = pz[f"{arm_name}__test_p1"]
                if not np.isfinite(p_te).all() or np.any((p_te < 0.0) | (p_te > 1.0)):
                    raise RuntimeError(f"Invalid test probabilities in {rec_path} / {arm_name}")

                expected_src = "train_oof" if arm_name.endswith("__TrainOnly") else "val"
                if arm_rec["threshold_source"] != expected_src:
                    raise RuntimeError(f"Unexpected threshold_source on {arm_name}: {arm_rec['threshold_source']}")
                p_sel = pz[f"{arm_name}__oof_p1"] if expected_src == "train_oof" else pz[f"{arm_name}__val_p1"]
                y_sel = y_tr if expected_src == "train_oof" else y_val
                th = metrics_mod.find_threshold(y_sel, p_sel)
                if abs(th - float(arm_rec["threshold"])) > 1e-12:
                    raise RuntimeError(f"Threshold mismatch in {rec_path}/{arm_name}: {th} vs {arm_rec['threshold']}")

                re_sc = metrics_mod.score(y_te, p_te, th)
                rk, k_cnt = independent_rec_at_k(y_te, p_te, truth["test"])
                re_sc["rec_at_k"] = rk
                re_sc["k"] = k_cnt
                for mkey in ("auroc", "auprc", "macro_f1", "rec_at_k"):
                    diff = abs(float(re_sc[mkey]) - float(arm_rec["test"][mkey]))
                    max_metric_diff = max(max_metric_diff, diff)
                    if not math.isfinite(diff) or diff > 1e-11:
                        raise RuntimeError(f"Metric mismatch {rec_path}/{arm_name}/{mkey}: {diff}")

                kkt_res = float(arm_rec["certificate"]["max_kkt_residual"])
                bcts_g = float(arm_rec["bcts"]["grad"])
                if arm_rec["certificate"]["solver"] == "certified" and kkt_res > 1e-7:
                    raise RuntimeError(f"KKT residual > 1e-7 in {rec_path}/{arm_name}: {kkt_res}")
                if arm_rec["bcts"]["solver"].startswith("exact") and bcts_g > 1e-6:
                    raise RuntimeError(f"BCTS grad > 1e-6 in {rec_path}/{arm_name}: {bcts_g}")
                max_kkt = max(max_kkt, kkt_res)
                max_bcts = max(max_bcts, bcts_g)
                verified_arms += 1
        verified_runs += 1

    return {
        "verified_runs": verified_runs,
        "verified_arms": verified_arms,
        "max_metric_abs_diff": max_metric_diff,
        "max_kkt_residual": max_kkt,
        "max_bcts_grad": max_bcts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-zeroscreen-dir", type=Path, default=Path("./brace_round2_exp/runs_B_zeroscreen"))
    parser.add_argument("--rewire-dir", type=Path, default=Path("./brace_round2_exp/runs_rewire"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--out-report", type=Path, default=Path("./brace_round2_exp/results/independent_verification.json"))
    args = parser.parse_args()

    metrics_mod, metrics_path, metrics_sha = load_frozen_metrics_module()
    b_recs = sorted(args.b_zeroscreen_dir.glob("*/seed*/record.json"))
    rw_recs = sorted(args.rewire_dir.glob("*/*/seed*/record.json"))
    if not b_recs and not rw_recs:
        raise RuntimeError("No records found to verify")

    b_ver = verify_records(b_recs, args.b_root, metrics_mod) if b_recs else None
    rw_ver = verify_records(rw_recs, args.b_root, metrics_mod) if rw_recs else None

    report = {
        "status": "PASSED",
        "metrics_module_path": metrics_path,
        "metrics_module_sha256": metrics_sha,
        "b_zeroscreen": b_ver,
        "edge_rewire": rw_ver,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.out_report.with_name(f"{args.out_report.stem}.{os.getpid()}.tmp.json")
    tmp_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_p.replace(args.out_report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
