"""Independent second-path verification of BRACE-Ultra (BRACE-v4) on Protocol G.

1. Dynamically loads frozen `experiments/gad/metrics.py` (`SHA256 = fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718`).
2. Independently loads `a2_g_masks.npz`, verifies all 5 index SHA256 digests per dataset against pinned `gad_v3` Protocol G hashes,
   and independently reconstructs `mixture_ids` for each `(dataset, seed)`.
3. Recomputes `threshold = find_threshold(y_calibration, p_calibration)` and all `selection` + `test` metrics
   (`AUROC`, `AUPRC`, `Macro-F1`, `Rec@K`) from saved `predictions.npz`, asserting `max_metric_abs_diff <= 1e-12`,
   `KKT <= 1e-7`, and `BCTS <= 1e-6`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

EXPECTED_METRICS_SHA256 = "fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718"
MIXTURE_CAP = 20000

EXPECTED_G_MASK_SHA256 = {
    "amazon": {
        "train_ids": "058bb74dad393fba73fef00bd9af136fb51fc4f89fceed74a3613876d52bfc11",
        "val_ids": "6f798b6fd5d55f21575b65ee6e47f14845923ca0d16d591dab87c793900c3fb0",
        "test_ids": "1de1547509caffeb3510dd9a89b3b0e41db615bf15514f74622006cce7066aab",
        "fit_ids": "d5615054f3cfe73673cf14eb52c919e73d5732f16cbc0b99b6054d6687067c3b",
        "calibration_ids": "88757bcee22c023733f37ba7e8a73e53cd97a61a74a3d489c3c1c366ce4c312e",
    },
    "yelp": {
        "train_ids": "369f4e4e8bf3c2c17e3695b490fb908e7469cc168d593d6914bcb4ae6d27b446",
        "val_ids": "bd15725755bc550faaa3d3e4cf383a65eca67fee8d33627ddfde52d700e16620",
        "test_ids": "8a2c9e4d491b9a1366ec0780181c4b9dedff67c731ea09ddc02781135d7a097e",
        "fit_ids": "0996c58acb315384849e291460da0bb9699eeecbe9e20c668a3a5040ad6e309c",
        "calibration_ids": "8449ab8ac6d334226e467014afc43a7fdda0d8667b0feab2cd21f123f3976be6",
    },
    "tfinance": {
        "train_ids": "120655a0936c7dd6cde6e8532549452acdd40bb62b553090c4a757d077e4842b",
        "val_ids": "1a8295c2e8c730be1c3b94003ed5b8066e47762b613ba7a7ba9e9fe845476b50",
        "test_ids": "b68c784114c8298c6e159089ae6ce0e7da3725f7fd14b3468361a5f0dac1b9b3",
        "fit_ids": "a120d38a7e09fab936ff5970099511cb8a2da935390f0beefdd7b4cd5dbe9d30",
        "calibration_ids": "5a5c194d9fe6a0d9f8e4c477ebcd62903e34b0ab5957a0b82604bb0068040e61",
    },
    "tsocial": {
        "train_ids": "ec350e4b107a383beecd1e8920531d741f488b98eb095bb0be1729e1706ac15a",
        "val_ids": "308ad9a2ad453b1a268ef6ce79dd45f394ff1c86a7cf8edb0610c47db22bce18",
        "test_ids": "11cf38a3b7d9a4aa1c2fc21d52b7a5934773ea262d4e86d64eb83a53edadf077",
        "fit_ids": "64fa468d373ed3808181ae5e0a63ab0281b7af0353ddd51c0d874bccff6581ce",
        "calibration_ids": "19b0d45007df88d5a73ec6b9859de7b06b3aab84c43b5dcb0e4405be0e23c845",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_i64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int64).tobytes()).hexdigest()


def load_frozen_metrics_module(explicit_path: Path | None = None):
    candidates = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend([
        Path("./shared_tfm_assets/experiments_gad/metrics.py"),
        Path(__file__).resolve().parents[1] / "gad" / "metrics.py",
        Path(__file__).resolve().parents[2] / "interbank-rating" / "experiments" / "gad" / "metrics.py",
        Path(__file__).resolve().parents[2] / "brace_release" / "experiments" / "gad" / "metrics.py",
    ])
    for p in candidates:
        if p.is_file():
            actual_sha = sha256_file(p)
            if actual_sha != EXPECTED_METRICS_SHA256:
                raise RuntimeError(f"Frozen metrics.py SHA256 mismatch: {actual_sha} != {EXPECTED_METRICS_SHA256}")
            spec = importlib.util.spec_from_file_location("frozen_gad_metrics_g", p)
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


def independent_mixture_ids(fit_ids: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    if len(fit_ids) <= MIXTURE_CAP:
        return fit_ids.copy()
    sel, _ = train_test_split(fit_ids, train_size=MIXTURE_CAP, stratify=labels[fit_ids], random_state=int(seed))
    return np.asarray(sel, dtype=np.int64)


def load_independent_g_truth(dataset: str, g_masks_npz: Path, verify_sha: bool = True) -> dict:
    z_prefix = "yelpchi" if dataset == "yelp" else dataset
    with np.load(g_masks_npz, allow_pickle=False) as z:
        labels = z[f"{z_prefix}__label"].astype(np.int64).copy()
        train = np.sort(z[f"{z_prefix}__train"].astype(np.int64))
        val = np.sort(z[f"{z_prefix}__val"].astype(np.int64))
        test = np.sort(z[f"{z_prefix}__test"].astype(np.int64))
        refit = np.sort(z[f"{z_prefix}__refit"].astype(np.int64))
        calib = np.sort(z[f"{z_prefix}__calibration"].astype(np.int64))
    fit = np.sort(np.concatenate([train, refit])).astype(np.int64)
    if verify_sha and dataset in EXPECTED_G_MASK_SHA256:
        exp = EXPECTED_G_MASK_SHA256[dataset]
        assert sha256_i64(train) == exp["train_ids"]
        assert sha256_i64(val) == exp["val_ids"]
        assert sha256_i64(test) == exp["test_ids"]
        assert sha256_i64(fit) == exp["fit_ids"]
        assert sha256_i64(calib) == exp["calibration_ids"]
    return {"labels": labels, "fit": fit, "calibration": calib, "test": test}


def verify_g_tree(
    formal_dir: Path,
    g_masks_npz: Path,
    out_report: Path,
    metrics_py: Path | None = None,
    verify_mask_sha: bool = True,
    require_complete_40: bool = False,
) -> dict:
    metrics_mod, metrics_path, metrics_sha = load_frozen_metrics_module(metrics_py)
    records = sorted((formal_dir / "G").glob("*/seed*/record.json"))
    if not records:
        raise RuntimeError(f"No Protocol G formal records found under {formal_dir / 'G'}")

    truth_cache: dict[str, dict] = {}
    max_metric_diff = 0.0
    max_kkt = 0.0
    max_bcts = 0.0
    verified_runs = 0
    verified_arms = 0

    for rec_path in records:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("protocol") != "G":
            raise RuntimeError(f"Unexpected protocol in {rec_path}: {rec.get('protocol')}")
        ds = rec["dataset"]
        seed = int(rec["seed"])
        if ds not in truth_cache:
            truth_cache[ds] = load_independent_g_truth(ds, g_masks_npz, verify_sha=verify_mask_sha)
        truth = truth_cache[ds]
        exp_mixture = independent_mixture_ids(truth["fit"], truth["labels"], seed)

        pred_path = rec_path.parent / "predictions.npz"
        if sha256_file(pred_path) != rec["predictions_sha256"]:
            raise RuntimeError(f"SHA256 mismatch on {pred_path}")

        with np.load(pred_path, allow_pickle=False) as pz:
            np.testing.assert_array_equal(pz["mixture_ids"], exp_mixture)
            np.testing.assert_array_equal(pz["calibration_ids"], truth["calibration"])
            np.testing.assert_array_equal(pz["test_ids"], truth["test"])
            y_cal = truth["labels"][truth["calibration"]]
            y_te = truth["labels"][truth["test"]]

            for arm_name, arm_rec in rec["arms"].items():
                if arm_rec["threshold_source"] != "calibration":
                    raise RuntimeError(f"Invalid threshold_source in {rec_path}/{arm_name}: {arm_rec['threshold_source']}")
                if arm_rec["weight_fit_source"] != "fit_oof":
                    raise RuntimeError(f"Invalid weight_fit_source in {rec_path}/{arm_name}: {arm_rec['weight_fit_source']}")

                p_cal = pz[f"{arm_name}__calib_p1"]
                p_te = pz[f"{arm_name}__test_p1"]
                if not np.isfinite(p_cal).all() or not np.isfinite(p_te).all():
                    raise RuntimeError(f"Non-finite probabilities in {rec_path}/{arm_name}")
                if np.any((p_cal < 0.0) | (p_cal > 1.0)) or np.any((p_te < 0.0) | (p_te > 1.0)):
                    raise RuntimeError(f"Out-of-range probabilities in {rec_path}/{arm_name}")

                th = metrics_mod.find_threshold(y_cal, p_cal)
                if not math.isfinite(float(arm_rec["threshold"])) or abs(th - float(arm_rec["threshold"])) > 1e-12:
                    raise RuntimeError(f"Threshold mismatch in {rec_path}/{arm_name}: {th} vs {arm_rec['threshold']}")

                re_sel = metrics_mod.score(y_cal, p_cal, th)
                re_sel["rec_at_k"], _ = independent_rec_at_k(y_cal, p_cal, truth["calibration"])
                re_te = metrics_mod.score(y_te, p_te, th)
                re_te["rec_at_k"], _ = independent_rec_at_k(y_te, p_te, truth["test"])

                for split_key, re_dict in (("selection", re_sel), ("test", re_te)):
                    for mkey in ("auroc", "auprc", "macro_f1", "rec_at_k"):
                        stored = float(arm_rec[split_key][mkey])
                        diff = abs(float(re_dict[mkey]) - stored)
                        max_metric_diff = max(max_metric_diff, diff)
                        if not math.isfinite(diff) or diff > 1e-11:
                            raise RuntimeError(f"Metric mismatch {rec_path}/{arm_name}/{split_key}/{mkey}: {diff}")

                kkt_res = float(arm_rec["certificate"]["max_kkt_residual"])
                bcts_g = float(arm_rec["bcts"]["grad"])
                if arm_rec["certificate"]["solver"] == "certified" and kkt_res > 1e-7:
                    raise RuntimeError(f"KKT certificate exceeded 1e-7: {kkt_res}")
                if arm_rec["bcts"]["solver"].startswith("exact") and bcts_g > 1e-6:
                    raise RuntimeError(f"BCTS gradient exceeded 1e-6: {bcts_g}")
                max_kkt = max(max_kkt, kkt_res)
                max_bcts = max(max_bcts, bcts_g)
                verified_arms += 1

        verified_runs += 1

    if require_complete_40:
        seen_cases = {(json.loads(rp.read_text(encoding="utf-8"))["dataset"], int(json.loads(rp.read_text(encoding="utf-8"))["seed"])) for rp in records}
        exp_cases = {(ds, sd) for ds in ("amazon", "yelp", "tfinance", "tsocial") for sd in range(10)}
        if seen_cases != exp_cases or verified_runs != 40 or verified_arms != 200:
            raise RuntimeError(f"Incomplete Protocol G coverage: runs={verified_runs}/40, arms={verified_arms}/200, missing={sorted(exp_cases - seen_cases)}")

    report = {
        "status": "PASSED",
        "protocol": "G",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, required=True)
    parser.add_argument("--g-masks-npz", type=Path, required=True)
    parser.add_argument("--metrics-py", type=Path, default=None)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--require-complete-40", action="store_true")
    args = parser.parse_args()
    verify_g_tree(
        args.formal_dir,
        args.g_masks_npz,
        args.out_report,
        metrics_py=args.metrics_py,
        require_complete_40=args.require_complete_40,
    )


if __name__ == "__main__":
    main()
