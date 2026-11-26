import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29502")

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
sys.path.insert(0, str(SHARED / "experiments_gad"))
sys.path.insert(0, str(SHARED / "LimiX"))
sys.path.insert(0, str(SHARED / "TFM4GAD" / "LimiX" / "tfm4gad"))
sys.path.insert(0, str(WORK_DIR / "scripts"))

from eval_protocol_B import (
    BACKBONE_SPECS,
    aggregate_splits,
    check_gpu_free_mib,
    compute_split_metrics,
    predict_batches_limix,
    predict_batches_tabpfn,
    preserve_rng_state,
)
from misc import set_seed

AUG_S_DIR = WORK_DIR / "aug_S"
PREDS_S_DIR = WORK_DIR / "preds_S"
RESULTS_DIR = WORK_DIR / "results"
PINNED_SPLITS_DIR = SHARED / "pinned_splits"


def eval_cell_s(
    dataset: str,
    backbone: str,
    seeds: list[int],
    batch_size: int = 2048,
    feat_path_override: str | None = None,
) -> dict:
    gpu_info = check_gpu_free_mib(8192)
    spec = BACKBONE_SPECS[backbone]

    feat_path = Path(feat_path_override) if feat_path_override else (AUG_S_DIR / f"{dataset}.npy")
    features_np = np.load(feat_path, mmap_mode="r")

    with np.load(PINNED_SPLITS_DIR / f"{dataset}.npz", allow_pickle=False) as z:
        labels_np = z["label"].astype(int).ravel()
        train_idx = z["train"].astype(np.int64)
        val_idx = z["val"].astype(np.int64)
        test_idx = z["test"].astype(np.int64)

    X_train = np.array(features_np[train_idx], dtype=np.float32, copy=True)
    y_train = labels_np[train_idx]
    y_val = labels_np[val_idx]
    y_test = labels_np[test_idx]

    torch.cuda.reset_peak_memory_stats(0)
    predictor = None
    raw_limix_cfg = None
    if spec["family"] == "limix":
        from inference.predictor import LimiXPredictor

        raw_limix_cfg = json.loads(Path(spec["config"]).read_text(encoding="utf-8"))
        predictor = LimiXPredictor(
            device=torch.device("cuda:0"),
            model_path=spec["ckpt"],
            inference_config=copy.deepcopy(raw_limix_cfg),
            seed=seeds[0],
        )
    else:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        model_version = ModelVersion.V2_5 if spec["version"] == "v2.5" else ModelVersion.V2

    pred_dir = PREDS_S_DIR / backbone
    pred_dir.mkdir(parents=True, exist_ok=True)

    seed_rows = []
    t_cell = time.time()
    for seed in seeds:
        set_seed(seed)
        t0 = time.time()
        if spec["family"] == "limix":
            predictor.set_inference_config(copy.deepcopy(raw_limix_cfg), seed=seed)
            p_test = predict_batches_limix(predictor, X_train, y_train, features_np[test_idx], batch_size)
            with preserve_rng_state():
                p_val = predict_batches_limix(predictor, X_train, y_train, features_np[val_idx], batch_size)
        else:
            clf = TabPFNClassifier.create_default_for_version(
                model_version, model_path=spec["ckpt"], device="cuda:0", random_state=seed
            )
            clf.fit(X_train, y_train)
            p_test = predict_batches_tabpfn(clf, features_np[test_idx], batch_size)
            with preserve_rng_state():
                p_val = predict_batches_tabpfn(clf, features_np[val_idx], batch_size)

        sec = time.time() - t0
        pred_file = pred_dir / f"{dataset}_seed{seed}_bs{batch_size}.npz"
        np.savez_compressed(
            pred_file,
            p_val=p_val.astype(np.float32),
            p_test=p_test.astype(np.float32),
        )

        m = compute_split_metrics(y_val, p_val, y_test, p_test, test_idx)
        m.update(
            {
                "dataset": dataset,
                "backbone": backbone,
                "seed": seed,
                "batch_size": batch_size,
                "seconds": round(sec, 4),
            }
        )
        seed_rows.append(m)
        print(
            f"[S | {dataset} | {backbone} | seed {seed} | bs={batch_size}] "
            f"AUROC={m['AUROC']:.2f} AUPRC={m['AUPRC']:.2f} "
            f"F1@opt={m['MacroF1_val_opt']:.2f} F1@0.5={m['MacroF1_05']:.2f} "
            f"RecK={m['RecK_brace']:.2f} ({sec:.2f}s)",
            flush=True,
        )

    total_sec = time.time() - t_cell
    peak_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    agg = aggregate_splits(seed_rows) if len(seed_rows) >= 2 else {k: {"mean": seed_rows[0][k], "std_ddof0": 0.0, "std_ddof1": 0.0} for k in ["AUROC", "AUPRC", "RecK_tfm4gad", "RecK_brace", "MacroF1_05", "MacroF1_val_opt", "val_opt_thr"]}
    print(
        f"==> SUMMARY [S | {dataset} | {backbone} | n={len(seeds)}] "
        f"AUROC={agg['AUROC']['mean']:.2f}±{agg['AUROC']['std_ddof1']:.2f} "
        f"AUPRC={agg['AUPRC']['mean']:.2f}±{agg['AUPRC']['std_ddof1']:.2f} "
        f"F1@opt={agg['MacroF1_val_opt']['mean']:.2f}±{agg['MacroF1_val_opt']['std_ddof1']:.2f} "
        f"(total={total_sec:.2f}s, peak_vram={peak_mib:.1f}MiB)",
        flush=True,
    )
    return {
        "dataset": dataset,
        "backbone": backbone,
        "seeds": seeds,
        "batch_size": batch_size,
        "total_seconds": round(total_sec, 3),
        "peak_allocated_mib": round(peak_mib, 1),
        "gpu_check": gpu_info,
        "aggregate": agg,
        "runs": seed_rows,
    }


def benchmark_tsocial_bs(feat_path: Path) -> dict:
    """Benchmark throughput & numerical agreement on 16,384 query rows of T-Social for bs=2048 vs bs=4096."""
    gpu_info = check_gpu_free_mib(8192)
    features_np = np.load(feat_path, mmap_mode="r")
    with np.load(PINNED_SPLITS_DIR / "tsocial.npz", allow_pickle=False) as z:
        labels_np = z["label"].astype(int).ravel()
        train_idx = z["train"].astype(np.int64)
        test_idx = z["test"].astype(np.int64)[:16384]

    X_train = np.array(features_np[train_idx], dtype=np.float32, copy=True)
    y_train = labels_np[train_idx]
    X_sub = np.array(features_np[test_idx], dtype=np.float32, copy=True)

    bench = {"rows_tested": 16384, "total_eval_rows_per_seed": int(1907560 + 3872927), "gpu": gpu_info, "backbones": {}}

    for bb in ["LimiX-16M", "TabPFNv2", "TabPFNv2.5"]:
        spec = BACKBONE_SPECS[bb]
        outputs = {}
        timings = {}
        for bs in [2048, 4096]:
            set_seed(0)
            if spec["family"] == "limix":
                from inference.predictor import LimiXPredictor

                predictor = LimiXPredictor(
                    device=torch.device("cuda:0"),
                    model_path=spec["ckpt"],
                    inference_config=spec["config"],
                    seed=0,
                )
                # Warmup 1 batch
                _ = predict_batches_limix(predictor, X_train, y_train, X_sub[:bs], bs)
                torch.cuda.synchronize()
                t0 = time.time()
                p = predict_batches_limix(predictor, X_train, y_train, X_sub, bs)
                torch.cuda.synchronize()
                sec = time.time() - t0
            else:
                from tabpfn import TabPFNClassifier
                from tabpfn.constants import ModelVersion

                mv = ModelVersion.V2_5 if spec["version"] == "v2.5" else ModelVersion.V2
                clf = TabPFNClassifier.create_default_for_version(mv, model_path=spec["ckpt"], device="cuda:0", random_state=0)
                clf.fit(X_train, y_train)
                _ = predict_batches_tabpfn(clf, X_sub[:bs], bs)
                torch.cuda.synchronize()
                t0 = time.time()
                p = predict_batches_tabpfn(clf, X_sub, bs)
                torch.cuda.synchronize()
                sec = time.time() - t0
            outputs[bs] = p
            rows_per_sec = 16384.0 / sec
            est_seed_sec = (1907560 + 3872927) / rows_per_sec
            timings[str(bs)] = {
                "seconds_16k": round(sec, 3),
                "rows_per_sec": round(rows_per_sec, 1),
                "est_full_seed_seconds": round(est_seed_sec, 1),
                "est_5seeds_minutes": round(5 * est_seed_sec / 60.0, 2),
            }
        diff = float(np.max(np.abs(outputs[2048] - outputs[4096])))
        corr = float(np.corrcoef(outputs[2048], outputs[4096])[0, 1])
        y_sub = labels_np[test_idx]
        from sklearn.metrics import average_precision_score, roc_auc_score

        ap_2048 = float(average_precision_score(y_sub, outputs[2048]) * 100.0)
        ap_4096 = float(average_precision_score(y_sub, outputs[4096]) * 100.0)
        auc_2048 = float(roc_auc_score(y_sub, outputs[2048]) * 100.0)
        auc_4096 = float(roc_auc_score(y_sub, outputs[4096]) * 100.0)
        bench["backbones"][bb] = {
            "timings": timings,
            "max_abs_diff_2048_vs_4096": diff,
            "pearson_r_2048_vs_4096": corr,
            "sub16k_auroc_2048": round(auc_2048, 4),
            "sub16k_auroc_4096": round(auc_4096, 4),
            "sub16k_auprc_2048": round(ap_2048, 4),
            "sub16k_auprc_4096": round(ap_4096, 4),
        }
        print(f"[tsocial bench | {bb}] {bench['backbones'][bb]}", flush=True)

    out_path = RESULTS_DIR / "tsocial_bs_benchmark.json"
    out_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    return bench


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["amazon", "yelp", "tfinance"])
    parser.add_argument("--backbones", nargs="+", default=["LimiX-16M", "TabPFNv2", "TabPFNv2.5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--out_tag", type=str, default="partial_S")
    parser.add_argument("--benchmark_tsocial", action="store_true")
    parser.add_argument("--feat_path_override", type=str, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.benchmark_tsocial:
        fp = Path(args.feat_path_override) if args.feat_path_override else (AUG_S_DIR / "tsocial.npy")
        benchmark_tsocial_bs(fp)
        return

    out_file = RESULTS_DIR / f"{args.out_tag}.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    for ds in args.datasets:
        for bb in args.backbones:
            key = f"{ds}__{bb}"
            res = eval_cell_s(
                ds,
                bb,
                seeds=args.seeds,
                batch_size=args.batch_size,
                feat_path_override=args.feat_path_override,
            )
            results[key] = res
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("EVAL_PROTOCOL_S_OK", out_file, out_file.stat().st_size)


if __name__ == "__main__":
    main()
