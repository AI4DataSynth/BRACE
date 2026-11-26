import argparse
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
AUG_B_DIR = WORK_DIR / "aug_B"
AUG_S_DIR = WORK_DIR / "aug_S"
PREDS_B_DIR = WORK_DIR / "preds_B"
PREDS_S_DIR = WORK_DIR / "preds_S"
RESULTS_DIR = WORK_DIR / "results"
PINNED_SPLITS_DIR = SHARED / "pinned_splits"


def query_gpu_etiquette(min_free_mib: int = 8192, max_workers: int = 2, retries: int = 20) -> dict:
    """Strictly enforce lab D17 GPU policy:
    - NEVER use GPU 0 or GPU 2.
    - Permitted: GPU 1 (if free >= min_free_mib), and GPU 3 ONLY if free >= min_free_mib.
    - If brace_v4_exp has an active compute process on GPU 1, restrict GPU 1 to 1 worker.
    """
    for attempt in range(retries):
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
        gpus = {}
        uuid_to_idx = {}
        for line in gpu_out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                idx = int(parts[0])
                uuid = parts[1]
                free_mib = float(parts[2])
                total_mib = float(parts[3])
                gpus[idx] = {"uuid": uuid, "free_mib": free_mib, "total_mib": total_mib}
                uuid_to_idx[uuid] = idx

        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        )
        brace_v4_on_gpu1 = False
        for line in apps_out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                uuid, pid_s = parts[0], parts[1]
                if uuid_to_idx.get(uuid) == 1:
                    cmdline_file = Path(f"/proc/{pid_s}/cmdline")
                    if cmdline_file.exists():
                        try:
                            cmd = cmdline_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                            if "brace_v4_exp" in cmd:
                                brace_v4_on_gpu1 = True
                        except Exception:
                            pass

        gpu1_free = gpus.get(1, {}).get("free_mib", 0.0)
        gpu3_free = gpus.get(3, {}).get("free_mib", 0.0)

        phys_gpus = []
        if gpu1_free >= min_free_mib:
            if max_workers <= 1 or brace_v4_on_gpu1:
                phys_gpus.append(1)
            else:
                if gpu3_free >= min_free_mib:
                    phys_gpus.extend([1, 3])
                else:
                    phys_gpus.extend([1, 1])
        if len(phys_gpus) < max_workers and gpu3_free >= min_free_mib and 3 not in phys_gpus:
            phys_gpus.append(3)

        phys_gpus = phys_gpus[:max_workers]
        if phys_gpus:
            assert all(g in (1, 3) for g in phys_gpus), f"Forbidden GPU in {phys_gpus}"
            info = {
                "phys_gpus": phys_gpus,
                "gpu1_free_mib": round(gpu1_free, 1),
                "gpu3_free_mib": round(gpu3_free, 1),
                "brace_v4_on_gpu1": brace_v4_on_gpu1,
            }
            print(
                f"[GPU Etiquette] gpu1_free={gpu1_free:.0f}MiB, gpu3_free={gpu3_free:.0f}MiB, "
                f"brace_v4_on_gpu1={brace_v4_on_gpu1} -> workers on phys_gpus={phys_gpus}",
                flush=True,
            )
            return info

        print(
            f"[GPU Etiquette] Waiting 30s for >= {min_free_mib}MiB free on GPU 1/3 "
            f"(current gpu1={gpu1_free:.0f}MiB, gpu3={gpu3_free:.0f}MiB, attempt {attempt+1}/{retries})",
            flush=True,
        )
        time.sleep(30)

    raise RuntimeError(f"Insufficient free VRAM (< {min_free_mib} MiB) on permitted GPUs 1 and 3 after {retries} retries.")


def _shard_worker(args_tuple):
    (
        worker_id,
        num_workers,
        phys_gpu_id,
        backbone,
        feat_path_str,
        tasks,
        batch_size,
    ) = args_tuple

    assert phys_gpu_id in (1, 3), f"STRICT SAFETY VIOLATION: phys_gpu_id={phys_gpu_id} not in (1, 3)"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu_id)

    threads_per_w = max(1, 8 // max(1, num_workers))
    t_str = str(threads_per_w)
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(29620 + worker_id)

    import torch

    torch.set_num_threads(threads_per_w)

    sys.path.insert(0, str(SHARED / "experiments_gad"))
    sys.path.insert(0, str(SHARED / "LimiX"))
    sys.path.insert(0, str(SHARED / "TFM4GAD" / "LimiX" / "tfm4gad"))
    sys.path.insert(0, str(WORK_DIR / "scripts"))

    from eval_protocol_B import BACKBONE_SPECS
    from misc import set_seed

    spec = BACKBONE_SPECS[backbone]
    features_np = np.load(feat_path_str, mmap_mode="r")

    predictor = None
    raw_limix_cfg = None
    if spec["family"] == "limix":
        from inference.predictor import LimiXPredictor

        raw_limix_cfg = json.loads(Path(spec["config"]).read_text(encoding="utf-8"))
        predictor = LimiXPredictor(
            device=torch.device("cuda:0"),
            model_path=spec["ckpt"],
            inference_config=copy.deepcopy(raw_limix_cfg),
            seed=0,
        )
    else:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        model_version = ModelVersion.V2_5 if spec["version"] == "v2.5" else ModelVersion.V2

    worker_outputs = {}
    for task in tasks:
        task_id = task["task_id"]
        seed = task["seed"]
        train_idx = task["train_idx"]
        eval_idx = task["eval_idx"]
        y_train = task["y_train"]

        X_train = np.array(features_np[train_idx], dtype=np.float32, copy=True)
        set_seed(seed)

        if spec["family"] == "limix":
            predictor.set_inference_config(copy.deepcopy(raw_limix_cfg), seed=seed)
        else:
            clf = TabPFNClassifier.create_default_for_version(
                model_version, model_path=spec["ckpt"], device="cuda:0", random_state=seed
            )
            clf.fit(X_train, y_train)

        n_eval = len(eval_idx)
        n_batches = (n_eval + batch_size - 1) // batch_size
        my_batches = list(range(worker_id, n_batches, num_workers))
        total_my = len(my_batches)
        log_step = max(1, total_my // 5)

        shard_preds = {}
        t_start = time.time()
        rows_done = 0
        for idx_b, b in enumerate(my_batches, 1):
            start = b * batch_size
            end = min(n_eval, start + batch_size)
            batch_nodes = eval_idx[start:end]
            X_batch = np.array(features_np[batch_nodes], dtype=np.float32, copy=True)
            if spec["family"] == "limix":
                pred = predictor.predict(X_train, y_train, X_batch, task_type="Classification")
            else:
                pred = clf.predict_proba(X_batch)
            if pred.ndim == 2 and pred.shape[1] >= 2:
                probs = pred[:, 1].astype(np.float64)
            else:
                probs = pred.ravel().astype(np.float64)
            shard_preds[b] = probs
            rows_done += len(batch_nodes)

            if worker_id == 0 and total_my >= 5 and (idx_b % log_step == 0 or idx_b == total_my):
                el = max(1e-6, time.time() - t_start)
                pct = 100.0 * idx_b / total_my
                print(
                    f"  [Progress | {backbone} | {task_id} | GPU {phys_gpu_id} | w=1/{num_workers}] "
                    f"{idx_b}/{total_my} batches ({pct:.0f}%), {rows_done/el:.0f} rows/s/worker, elapsed={el:.0f}s",
                    flush=True,
                )

        worker_outputs[task_id] = shard_preds
    return worker_id, worker_outputs


def run_sharded_inference(
    backbone: str,
    feat_path: Path,
    tasks: list[dict],
    batch_size: int,
    phys_gpus: list[int],
) -> dict[str, np.ndarray]:
    num_workers = len(phys_gpus)
    assert num_workers >= 1
    assert all(g in (1, 3) for g in phys_gpus), f"Forbidden physical GPU in {phys_gpus}"

    ctx = mp.get_context("spawn")
    worker_args = [
        (w, num_workers, phys_gpus[w], backbone, str(feat_path), tasks, batch_size)
        for w in range(num_workers)
    ]
    with ctx.Pool(processes=num_workers) as pool:
        results = pool.map(_shard_worker, worker_args)

    merged = {}
    for task in tasks:
        tid = task["task_id"]
        n_eval = len(task["eval_idx"])
        full_probs = np.empty((n_eval,), dtype=np.float64)
        for _, w_out in results:
            for b, probs in w_out[tid].items():
                start = b * batch_size
                end = min(n_eval, start + batch_size)
                full_probs[start:end] = probs
        assert np.isfinite(full_probs).all(), f"Non-finite merged probs for {tid}"
        merged[tid] = full_probs
    return merged


def resolve_backbone_bs(bb: str, default_bs: int, limix_bs: int | None, tabpfn_bs: int | None) -> int:
    if bb.startswith("LimiX") and limix_bs is not None:
        return limix_bs
    if bb.startswith("TabPFN") and tabpfn_bs is not None:
        return tabpfn_bs
    return default_bs


def _safe_agg(rows: list[dict]) -> dict:
    sys.path.insert(0, str(WORK_DIR / "scripts"))
    from eval_protocol_B import aggregate_splits

    if len(rows) >= 2:
        return aggregate_splits(rows)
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
    return {k: {"mean": float(rows[0][k]), "std_ddof0": 0.0, "std_ddof1": 0.0} for k in metric_keys}


def eval_tsocial_protocol_B(
    backbones: list[str],
    splits: list[int],
    batch_size: int = 2048,
    limix_batch_size: int | None = None,
    tabpfn_batch_size: int | None = None,
    max_workers: int = 2,
    feat_suffix: str = "",
    out_tag: str = "B_tsocial",
) -> None:
    sys.path.insert(0, str(SHARED / "experiments_gad"))
    sys.path.insert(0, str(WORK_DIR / "scripts"))
    from eval_protocol_B import compute_split_metrics

    feat_path = AUG_B_DIR / f"tsocial{feat_suffix}.npy"
    masks_path = AUG_B_DIR / "tsocial_labels_masks.npz"
    with np.load(masks_path, allow_pickle=False) as z:
        labels_np = z["y"]
        train_masks = z["train_masks"]
        val_masks = z["val_masks"]
        test_masks = z["test_masks"]

    out_file = RESULTS_DIR / f"{out_tag}.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    for bb in backbones:
        eff_bs = resolve_backbone_bs(bb, batch_size, limix_batch_size, tabpfn_batch_size)
        key = f"tsocial{feat_suffix}__{bb}"
        existing_splits = {r["split_index"]: r for r in results.get(key, {}).get("splits", [])}
        pred_dir = PREDS_B_DIR / f"{bb}{feat_suffix}"
        pred_dir.mkdir(parents=True, exist_ok=True)

        for s_idx in splits:
            if s_idx in existing_splits:
                print(f"[Skip completed] B | tsocial{feat_suffix} | {bb} | split {s_idx}", flush=True)
                continue

            gpu_info = query_gpu_etiquette(min_free_mib=8192, max_workers=max_workers)
            phys_gpus = gpu_info["phys_gpus"]

            col_id = 10 + s_idx
            tr_i = np.flatnonzero(train_masks[:, s_idx])
            va_i = np.flatnonzero(val_masks[:, s_idx])
            te_i = np.flatnonzero(test_masks[:, s_idx])
            y_tr = labels_np[tr_i].astype(int)
            y_val = labels_np[va_i].astype(int)
            y_test = labels_np[te_i].astype(int)

            t0 = time.time()
            tasks = [
                {"task_id": f"col{col_id}_val", "seed": 0, "train_idx": tr_i, "eval_idx": va_i, "y_train": y_tr},
                {"task_id": f"col{col_id}_test", "seed": 0, "train_idx": tr_i, "eval_idx": te_i, "y_train": y_tr},
            ]
            preds = run_sharded_inference(bb, feat_path, tasks, batch_size=eff_bs, phys_gpus=phys_gpus)
            sec = time.time() - t0
            p_val = preds[f"col{col_id}_val"]
            p_test = preds[f"col{col_id}_test"]

            pred_file = pred_dir / f"tsocial_col{col_id}.npz"
            np.savez_compressed(
                pred_file,
                val_idx=va_i,
                p_val=p_val.astype(np.float32),
                test_idx=te_i,
                p_test=p_test.astype(np.float32),
            )
            m = compute_split_metrics(y_val, p_val, y_test, p_test, te_i)
            m.update(
                {
                    "dataset": "tsocial",
                    "backbone": bb,
                    "feat_variant": feat_suffix.lstrip("_") or "default",
                    "split_index": s_idx,
                    "gadbench_col": col_id,
                    "batch_size": eff_bs,
                    "phys_gpus": phys_gpus,
                    "seconds": round(sec, 4),
                }
            )
            existing_splits[s_idx] = m
            ordered_rows = [existing_splits[k] for k in sorted(existing_splits.keys())]
            agg = _safe_agg(ordered_rows)
            results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else results
            results[key] = {
                "dataset": "tsocial",
                "backbone": bb,
                "feat_variant": feat_suffix.lstrip("_") or "default",
                "batch_size": eff_bs,
                "num_workers": len(phys_gpus),
                "seed": 0,
                "total_seconds": round(sum(r["seconds"] for r in ordered_rows), 3),
                "gpu_check": gpu_info,
                "aggregate": agg,
                "splits": ordered_rows,
            }
            out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(
                f"[B | tsocial{feat_suffix} | {bb} | col {col_id} ({len(ordered_rows)}/10) | bs={eff_bs}] "
                f"AUROC={m['AUROC']:.2f} AUPRC={m['AUPRC']:.2f} "
                f"RecK={m['RecK_tfm4gad']:.2f}/{m['RecK_brace']:.2f} "
                f"F1@0.5={m['MacroF1_05']:.2f} F1@opt={m['MacroF1_val_opt']:.2f} ({sec:.1f}s)",
                flush=True,
            )

    print("TSOCIAL_B_DONE", out_file, out_file.stat().st_size if out_file.exists() else 0)


def get_stratified_val_subset(val_idx: np.ndarray, y_val: np.ndarray, n_sub: int = 100_000) -> np.ndarray:
    from sklearn.model_selection import StratifiedShuffleSplit

    sss = StratifiedShuffleSplit(n_splits=1, test_size=n_sub, random_state=0)
    _, sub_rel = next(sss.split(np.zeros(len(y_val)), y_val))
    sub_rel = np.sort(sub_rel)
    return sub_rel


def eval_tsocial_protocol_S(
    backbones: list[str],
    seeds: list[int],
    batch_size: int = 4096,
    limix_batch_size: int | None = None,
    tabpfn_batch_size: int | None = None,
    max_workers: int = 2,
    val_subsample_after_seed0: int = 100_000,
    feat_path_override: str | None = None,
    out_tag: str = "S_tsocial",
) -> None:
    sys.path.insert(0, str(SHARED / "experiments_gad"))
    sys.path.insert(0, str(WORK_DIR / "scripts"))
    from eval_protocol_B import compute_split_metrics
    from metrics import find_threshold
    from sklearn.metrics import f1_score

    feat_path = Path(feat_path_override) if feat_path_override else (AUG_S_DIR / "tsocial.npy")
    with np.load(PINNED_SPLITS_DIR / "tsocial.npz", allow_pickle=False) as z:
        labels_np = z["label"].astype(int).ravel()
        train_idx = z["train"].astype(np.int64)
        val_idx = z["val"].astype(np.int64)
        test_idx = z["test"].astype(np.int64)

    y_train = labels_np[train_idx]
    y_val_full = labels_np[val_idx]
    y_test = labels_np[test_idx]

    sub_rel_100k = (
        get_stratified_val_subset(val_idx, y_val_full, val_subsample_after_seed0)
        if val_subsample_after_seed0 > 0
        else None
    )

    out_file = RESULTS_DIR / f"{out_tag}.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    audit_file = RESULTS_DIR / "tsocial_val_subset_audit.json"
    val_audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else {}

    for bb in backbones:
        eff_bs = resolve_backbone_bs(bb, batch_size, limix_batch_size, tabpfn_batch_size)
        key = f"tsocial__{bb}"
        existing_runs = {r["seed"]: r for r in results.get(key, {}).get("runs", [])}
        pred_dir = PREDS_S_DIR / bb
        pred_dir.mkdir(parents=True, exist_ok=True)

        for seed in seeds:
            if seed in existing_runs:
                print(f"[Skip completed] S | tsocial | {bb} | seed {seed}", flush=True)
                continue

            gpu_info = query_gpu_etiquette(min_free_mib=8192, max_workers=max_workers)
            phys_gpus = gpu_info["phys_gpus"]

            use_sub_val = False
            if seed > 0 and sub_rel_100k is not None and bb in val_audit:
                if val_audit[bb].get("abs_diff_test_macro_f1_pp", 999.0) < 0.10:
                    use_sub_val = True

            va_eval = val_idx[sub_rel_100k] if use_sub_val else val_idx
            y_val_eval = labels_np[va_eval]

            t0 = time.time()
            tasks = [
                {"task_id": f"s{seed}_val", "seed": seed, "train_idx": train_idx, "eval_idx": va_eval, "y_train": y_train},
                {"task_id": f"s{seed}_test", "seed": seed, "train_idx": train_idx, "eval_idx": test_idx, "y_train": y_train},
            ]
            preds = run_sharded_inference(bb, feat_path, tasks, batch_size=eff_bs, phys_gpus=phys_gpus)
            sec = time.time() - t0
            p_val = preds[f"s{seed}_val"]
            p_test = preds[f"s{seed}_test"]

            if seed == 0 and not use_sub_val and sub_rel_100k is not None:
                thr_full = float(find_threshold(y_val_eval, p_val))
                thr_sub = float(find_threshold(y_val_eval[sub_rel_100k], p_val[sub_rel_100k]))
                f1_full = float(f1_score(y_test, (p_test > thr_full).astype(int), average="macro") * 100.0)
                f1_sub = float(f1_score(y_test, (p_test > thr_sub).astype(int), average="macro") * 100.0)
                val_audit[bb] = {
                    "seed": 0,
                    "full_val_nodes": int(len(val_idx)),
                    "stratified_sub_val_nodes": int(len(sub_rel_100k)),
                    "thr_full_val": round(thr_full, 6),
                    "thr_sub_val": round(thr_sub, 6),
                    "test_MacroF1_full_val": round(f1_full, 4),
                    "test_MacroF1_sub_val": round(f1_sub, 4),
                    "abs_diff_test_macro_f1_pp": round(abs(f1_full - f1_sub), 4),
                }
                audit_file.write_text(json.dumps(val_audit, indent=2) + "\n", encoding="utf-8")
                print(f"[Val Subset Audit | {bb} | seed 0] {val_audit[bb]}", flush=True)

            pred_file = pred_dir / f"tsocial_seed{seed}_bs{eff_bs}.npz"
            np.savez_compressed(
                pred_file,
                val_idx=va_eval,
                p_val=p_val.astype(np.float32),
                p_test=p_test.astype(np.float32),
            )

            m = compute_split_metrics(y_val_eval, p_val, y_test, p_test, test_idx)
            m.update(
                {
                    "dataset": "tsocial",
                    "backbone": bb,
                    "seed": seed,
                    "batch_size": eff_bs,
                    "val_nodes_scored": int(len(va_eval)),
                    "phys_gpus": phys_gpus,
                    "seconds": round(sec, 4),
                }
            )
            existing_runs[seed] = m
            ordered_runs = [existing_runs[k] for k in sorted(existing_runs.keys())]
            agg = _safe_agg(ordered_runs)
            results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else results
            results[key] = {
                "dataset": "tsocial",
                "backbone": bb,
                "seeds": [r["seed"] for r in ordered_runs],
                "batch_size": eff_bs,
                "num_workers": len(phys_gpus),
                "total_seconds": round(sum(r["seconds"] for r in ordered_runs), 3),
                "gpu_check": gpu_info,
                "aggregate": agg,
                "runs": ordered_runs,
            }
            out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(
                f"[S | tsocial | {bb} | seed {seed} ({len(ordered_runs)}/5) | bs={eff_bs} | val_n={len(va_eval)}] "
                f"AUROC={m['AUROC']:.2f} AUPRC={m['AUPRC']:.2f} "
                f"F1@opt={m['MacroF1_val_opt']:.2f} F1@0.5={m['MacroF1_05']:.2f} "
                f"RecK={m['RecK_brace']:.2f} ({sec:.1f}s)",
                flush=True,
            )

    print("TSOCIAL_S_DONE", out_file, out_file.stat().st_size if out_file.exists() else 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["B", "S"], required=True)
    parser.add_argument("--backbones", nargs="+", default=["LimiX-2M", "LimiX-16M", "TabPFNv2", "TabPFNv2.5"])
    parser.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--limix_batch_size", type=int, default=None)
    parser.add_argument("--tabpfn_batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_subsample_after_seed0", type=int, default=100_000)
    parser.add_argument("--feat_suffix", type=str, default="")
    parser.add_argument("--feat_path_override", type=str, default=None)
    parser.add_argument("--out_tag", type=str, default="tsocial_out")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "B":
        eval_tsocial_protocol_B(
            backbones=args.backbones,
            splits=args.splits,
            batch_size=args.batch_size,
            limix_batch_size=args.limix_batch_size,
            tabpfn_batch_size=args.tabpfn_batch_size,
            max_workers=args.num_workers,
            feat_suffix=args.feat_suffix,
            out_tag=args.out_tag,
        )
    elif args.mode == "S":
        eval_tsocial_protocol_S(
            backbones=args.backbones,
            seeds=args.seeds,
            batch_size=args.batch_size,
            limix_batch_size=args.limix_batch_size,
            tabpfn_batch_size=args.tabpfn_batch_size,
            max_workers=args.num_workers,
            val_subsample_after_seed0=args.val_subsample_after_seed0,
            feat_path_override=args.feat_path_override,
            out_tag=args.out_tag,
        )


if __name__ == "__main__":
    main()
