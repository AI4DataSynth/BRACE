import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29501")

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
sys.path.insert(0, str(SHARED / "experiments_gad"))
sys.path.insert(0, str(SHARED / "LimiX"))
sys.path.insert(0, str(SHARED / "TFM4GAD" / "LimiX" / "tfm4gad"))

from metrics import find_threshold
from misc import set_seed

WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
AUG_B_DIR = WORK_DIR / "aug_B"
PREDS_B_DIR = WORK_DIR / "preds_B"
RESULTS_DIR = WORK_DIR / "results"

BACKBONE_SPECS = {
    "LimiX-2M": {
        "family": "limix",
        "ckpt": "./shared_tfm_assets/weights/LimiX-2M.ckpt",
        "config": "./shared_tfm_assets/LimiX/config/cls_default_noretrieval.json",
    },
    "LimiX-16M": {
        "family": "limix",
        "ckpt": "./shared_tfm_assets/weights/LimiX-16M.ckpt",
        "config": "./shared_tfm_assets/LimiX/config/cls_default_noretrieval.json",
    },
    "TabPFNv2": {
        "family": "tabpfn",
        "version": "v2",
        "ckpt": "./financial_graph_prevalidation_20260919/staging_partB_20260924/weights/tabpfn-v2-classifier.ckpt",
    },
    "TabPFNv2.5": {
        "family": "tabpfn",
        "version": "v2.5",
        "ckpt": "./followup_20260928/new_tfm/weights/tabpfn_2_5/tabpfn-v2.5-classifier-v2.5_default.ckpt",
    },
}


def check_gpu_free_mib(min_free_mib: int = 8192) -> dict:
    assert torch.cuda.is_available(), "CUDA is not available!"
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_mib = free_bytes / (1024 ** 2)
    total_mib = total_bytes / (1024 ** 2)
    dev_name = torch.cuda.get_device_name(0)
    if free_mib < min_free_mib:
        raise RuntimeError(f"Insufficient GPU free VRAM: {free_mib:.1f} MiB < {min_free_mib} MiB on {dev_name}")
    return {"device_name": dev_name, "free_mib": round(free_mib, 1), "total_mib": round(total_mib, 1)}


@contextmanager
def preserve_rng_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.get_rng_state()
    cu_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(th_state)
        if cu_state is not None:
            torch.cuda.set_rng_state_all(cu_state)


def compute_split_metrics(y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray, test_idx: np.ndarray) -> dict:
    assert np.isfinite(p_val).all() and np.isfinite(p_test).all(), "Non-finite predicted probabilities!"
    val_opt_thr = find_threshold(y_val, p_val)

    auroc = float(roc_auc_score(y_test, p_test) * 100.0)
    auprc = float(average_precision_score(y_test, p_test) * 100.0)

    k = int(np.sum(y_test == 1))
    reck_tfm4gad = float(np.sum(y_test[p_test.argsort()[-k:]]) / k * 100.0)
    order_brace = np.lexsort((test_idx, -p_test))
    reck_brace = float(np.count_nonzero(y_test[order_brace[:k]] == 1) / k * 100.0)

    macro_f1_05 = float(f1_score(y_test, (p_test > 0.5).astype(int), average="macro") * 100.0)
    macro_f1_val_opt = float(f1_score(y_test, (p_test > val_opt_thr).astype(int), average="macro") * 100.0)

    val_auroc = float(roc_auc_score(y_val, p_val) * 100.0)
    val_auprc = float(average_precision_score(y_val, p_val) * 100.0)
    val_macro_f1_opt = float(f1_score(y_val, (p_val > val_opt_thr).astype(int), average="macro") * 100.0)

    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "RecK_tfm4gad": reck_tfm4gad,
        "RecK_brace": reck_brace,
        "MacroF1_05": macro_f1_05,
        "MacroF1_val_opt": macro_f1_val_opt,
        "val_opt_thr": float(val_opt_thr),
        "val_AUROC": val_auroc,
        "val_AUPRC": val_auprc,
        "val_MacroF1_opt": val_macro_f1_opt,
        "test_k": k,
    }


def predict_batches_limix(predictor, X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, batch_size: int) -> np.ndarray:
    n = X_eval.shape[0]
    probs_all = np.zeros((n,), dtype=np.float64)
    for i in range(0, n, batch_size):
        X_batch = np.asarray(X_eval[i : i + batch_size], dtype=np.float32)
        pred = predictor.predict(X_train, y_train, X_batch, task_type="Classification")
        if pred.ndim == 2 and pred.shape[1] >= 2:
            probs = pred[:, 1]
        else:
            probs = pred.ravel()
        probs_all[i : i + batch_size] = probs
    return probs_all


def predict_batches_tabpfn(clf, X_eval: np.ndarray, batch_size: int) -> np.ndarray:
    n = X_eval.shape[0]
    probs_all = np.zeros((n,), dtype=np.float64)
    for i in range(0, n, batch_size):
        X_batch = np.asarray(X_eval[i : i + batch_size], dtype=np.float32)
        pred_proba = clf.predict_proba(X_batch)
        if pred_proba.ndim == 2 and pred_proba.shape[1] >= 2:
            probs = pred_proba[:, 1]
        else:
            probs = pred_proba.ravel()
        probs_all[i : i + batch_size] = probs
    return probs_all


def aggregate_splits(split_rows: list[dict]) -> dict:
    metric_keys = [
        "AUROC",
        "AUPRC",
        "RecK_tfm4gad",
        "RecK_brace",
        "MacroF1_05",
        "MacroF1_val_opt",
        "val_opt_thr",
        "val_AUROC",
        "val_AUPRC",
        "val_MacroF1_opt",
    ]
    agg = {}
    for k in metric_keys:
        vals = np.array([r[k] for r in split_rows], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std_ddof0": float(np.std(vals, ddof=0)),
            "std_ddof1": float(np.std(vals, ddof=1)),
        }
    return agg


def eval_cell(dataset: str, backbone: str, batch_size: int = 2048, feat_suffix: str = "", seed: int = 0) -> dict:
    gpu_info = check_gpu_free_mib(8192)
    spec = BACKBONE_SPECS[backbone]

    feat_path = AUG_B_DIR / f"{dataset}{feat_suffix}.npy"
    masks_path = AUG_B_DIR / f"{dataset}_labels_masks.npz"
    features_np = np.load(feat_path, mmap_mode="r")
    with np.load(masks_path, allow_pickle=False) as z:
        labels_np = z["y"]
        train_masks = z["train_masks"]
        val_masks = z["val_masks"]
        test_masks = z["test_masks"]

    n_splits = test_masks.shape[1]
    assert n_splits == 10, f"Expected 10 splits, got {n_splits}"

    set_seed(seed)
    torch.cuda.reset_peak_memory_stats(0)

    predictor = None
    if spec["family"] == "limix":
        from inference.predictor import LimiXPredictor

        predictor = LimiXPredictor(
            device=torch.device("cuda:0"),
            model_path=spec["ckpt"],
            inference_config=spec["config"],
            seed=seed,
        )
    else:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        model_version = ModelVersion.V2_5 if spec["version"] == "v2.5" else ModelVersion.V2

    pred_dir = PREDS_B_DIR / f"{backbone}{feat_suffix}"
    pred_dir.mkdir(parents=True, exist_ok=True)

    split_rows = []
    t_cell = time.time()
    for s_idx in range(n_splits):
        col_id = 10 + s_idx
        train_idx = np.flatnonzero(train_masks[:, s_idx])
        val_idx = np.flatnonzero(val_masks[:, s_idx])
        test_idx = np.flatnonzero(test_masks[:, s_idx])

        X_train = np.array(features_np[train_idx], dtype=np.float32, copy=True)
        y_train = labels_np[train_idx].astype(int)
        X_val = np.array(features_np[val_idx], dtype=np.float32, copy=True)
        y_val = labels_np[val_idx].astype(int)
        y_test = labels_np[test_idx].astype(int)

        t0 = time.time()
        if spec["family"] == "limix":
            p_test = predict_batches_limix(predictor, X_train, y_train, features_np[test_idx], batch_size)
            with preserve_rng_state():
                p_val = predict_batches_limix(predictor, X_train, y_train, X_val, batch_size)
        else:
            clf = TabPFNClassifier.create_default_for_version(
                model_version, model_path=spec["ckpt"], device="cuda:0", random_state=seed
            )
            clf.fit(X_train, y_train)
            p_test = predict_batches_tabpfn(clf, features_np[test_idx], batch_size)
            with preserve_rng_state():
                p_val = predict_batches_tabpfn(clf, X_val, batch_size)

        sec = time.time() - t0
        pred_file = pred_dir / f"{dataset}_col{col_id}.npz"
        np.savez_compressed(
            pred_file,
            val_idx=val_idx,
            p_val=p_val.astype(np.float32),
            test_idx=test_idx,
            p_test=p_test.astype(np.float32),
        )

        m = compute_split_metrics(y_val, p_val, y_test, p_test, test_idx)
        m.update(
            {
                "dataset": dataset,
                "backbone": backbone,
                "feat_variant": feat_suffix.lstrip("_") or "default",
                "split_index": s_idx,
                "gadbench_col": col_id,
                "batch_size": batch_size,
                "seconds": round(sec, 4),
            }
        )
        split_rows.append(m)
        print(
            f"[B | {dataset}{feat_suffix} | {backbone} | col {col_id}] "
            f"AUROC={m['AUROC']:.2f} AUPRC={m['AUPRC']:.2f} "
            f"RecK={m['RecK_tfm4gad']:.2f}/{m['RecK_brace']:.2f} "
            f"F1@0.5={m['MacroF1_05']:.2f} F1@opt={m['MacroF1_val_opt']:.2f} ({sec:.2f}s)",
            flush=True,
        )

    total_sec = time.time() - t_cell
    peak_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    agg = aggregate_splits(split_rows)
    print(
        f"==> SUMMARY [B | {dataset}{feat_suffix} | {backbone}] "
        f"AUROC={agg['AUROC']['mean']:.2f}±{agg['AUROC']['std_ddof0']:.2f} "
        f"AUPRC={agg['AUPRC']['mean']:.2f}±{agg['AUPRC']['std_ddof0']:.2f} "
        f"F1@opt={agg['MacroF1_val_opt']['mean']:.2f}±{agg['MacroF1_val_opt']['std_ddof1']:.2f} "
        f"(total={total_sec:.2f}s, peak_vram={peak_mib:.1f}MiB)",
        flush=True,
    )
    return {
        "dataset": dataset,
        "backbone": backbone,
        "feat_variant": feat_suffix.lstrip("_") or "default",
        "batch_size": batch_size,
        "seed": seed,
        "total_seconds": round(total_sec, 3),
        "peak_allocated_mib": round(peak_mib, 1),
        "gpu_check": gpu_info,
        "aggregate": agg,
        "splits": split_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--backbones", nargs="+", default=["LimiX-2M", "LimiX-16M", "TabPFNv2", "TabPFNv2.5"])
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--feat_suffix", type=str, default="")
    parser.add_argument("--out_tag", type=str, default="partial_B")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{args.out_tag}.json"
    results = {}
    if out_file.exists():
        results = json.loads(out_file.read_text(encoding="utf-8"))

    for ds in args.datasets:
        for bb in args.backbones:
            key = f"{ds}{args.feat_suffix}__{bb}"
            res = eval_cell(ds, bb, batch_size=args.batch_size, feat_suffix=args.feat_suffix)
            results[key] = res
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("EVAL_PROTOCOL_B_OK", out_file, out_file.stat().st_size)


if __name__ == "__main__":
    main()
