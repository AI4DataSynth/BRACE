"""Phase 3: BRACE-Ultra (BRACE-v4) Dual Fair-Protocol & Complete Ablation Formal Evaluation.

Evaluates ONCE after `results/frozen_v4_spec.json` is locked from Protocol S dev cross-fitting:
- Protocol B (`GADBench`): 10 splits (`seed in 0..9`, homo mask columns `10..19`).
- Protocol S (`Pinned Splits`): 5 seeds (`seed in 0..4`).

Reports BOTH Stage-2 modes across all main & ablation arms:
1. `TrainOnly` (`y_val=None` in `certified_weights` and `bcts_exact`, `train_oof` threshold — strict 100-label budget on B!).
2. `TrainVal` (`C0-aligned`: 50%/50% balanced `train_oof + val` in `certified_weights`, `val` threshold).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metrics_v4 import score_all, summarize_seeds
from models_v4 import ComponentSpec, build_estimator, fit_oof_and_val, make_oof_folds, predict_in_chunks
from run_s_dev import all_dev_components, default_assets
from solver_v4 import predict_from_fit, solve_weights_and_bcts
from views_v4 import VIEW_NAMES

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_formal_split(protocol: str, dataset: str, seed: int, b_root: Path, s_split_dir: Path) -> dict:
    if protocol == "S":
        if seed not in range(5):
            raise ValueError(f"Protocol S requires seed in 0..4, got {seed}")
        path = s_split_dir / f"{dataset}.npz"
        with np.load(path, allow_pickle=False) as z:
            labels = z["label"].copy().reshape(-1).astype(np.int64)
            train = z["train"].copy().astype(np.int64)
            val = z["val"].copy().astype(np.int64)
            test = z["test"].copy().astype(np.int64)
        return {"labels": labels, "train": train, "val": val, "test": test, "source_sha256": sha256_file(path)}

    if protocol == "B":
        from dgl.data.utils import load_graphs
        if seed not in range(10):
            raise ValueError(f"Protocol B requires seed in 0..9, got {seed}")
        col = 10 + seed
        path = b_root / dataset
        g = load_graphs(str(path))[0][0]
        labels = g.ndata["label"].detach().cpu().numpy().reshape(-1).astype(np.int64)
        tm = g.ndata["train_masks"].detach().cpu().numpy()[:, col].astype(bool)
        vm = g.ndata["val_masks"].detach().cpu().numpy()[:, col].astype(bool)
        tem = g.ndata["test_masks"].detach().cpu().numpy()[:, col].astype(bool)
        if np.any(tm & vm) or np.any(tm & tem) or np.any(vm & tem):
            raise RuntimeError(f"Overlapping masks in B/{dataset}/col{col}")
        train, val, test = np.flatnonzero(tm), np.flatnonzero(vm), np.flatnonzero(tem)
        if len(train) != 100 or len(val) != 100 or int(labels[train].sum()) != 20 or int(labels[val].sum()) != 20:
            raise RuntimeError(f"Unexpected GADBench B counts on {dataset}/col{col}")
        return {"labels": labels, "train": train, "val": val, "test": test, "mask_column": col, "source_sha256": sha256_file(path)}

    raise ValueError(protocol)


def build_arm_definitions(
    frozen_spec: dict,
    is_homo_ablation: bool = False,
    is_tsocial: bool = False,
) -> dict[str, dict]:
    """Construct exact arm definitions for main BRACE-Ultra and all controlled ablations."""
    main_comps: list[str] = list(frozen_spec["selected_components"])
    if is_homo_ablation:
        return {
            "Abl_HomoCollapse_BRACE_Ultra": {"components": main_comps, "uniform": False, "bcts": True},
        }
    if is_tsocial:
        return {
            "BRACE_Ultra": {"components": main_comps, "uniform": False, "bcts": True},
            "Abl_BRACE_Ultra_KKT_NoBCTS": {"components": main_comps, "uniform": False, "bcts": False},
            "Abl_BRACE_Ultra_Plus_LR": {"components": [*main_comps, "LR-ego", "LR-joint_fusion"], "uniform": False, "bcts": True},
        }

    v2_comps = [c for c in main_comps if c.startswith("TabPFNv2-")]
    v25_comps = [c for c in main_comps if c.startswith("TabPFNv25-")]
    lmx_comps = [c for c in main_comps if c.startswith("LimiX16M-")]
    cf_joint3 = ["TabPFNv2-joint_fusion", "TabPFNv25-joint_fusion", "LimiX16M-joint_fusion"]
    cf_ego_joint4 = ["TabPFNv2-ego", *cf_joint3]

    return {
        "BRACE_Ultra": {"components": main_comps, "uniform": False, "bcts": True},
        "Abl_V4Views_TabPFNv2": {"components": v2_comps, "uniform": False, "bcts": True},
        "Abl_V4Views_TabPFNv25": {"components": v25_comps, "uniform": False, "bcts": True},
        "Abl_V4Views_LimiX16M": {"components": lmx_comps, "uniform": False, "bcts": True},
        "Abl_SingleView_Joint_TabPFNv2": {"components": ["TabPFNv2-joint_fusion"], "uniform": True, "bcts": True},
        "Abl_SingleView_Joint_TabPFNv25": {"components": ["TabPFNv25-joint_fusion"], "uniform": True, "bcts": True},
        "Abl_SingleView_Joint_LimiX16M": {"components": ["LimiX16M-joint_fusion"], "uniform": True, "bcts": True},
        "Abl_CrossFound_Joint3_Uniform_NoBCTS": {"components": cf_joint3, "uniform": True, "bcts": False},
        "Abl_CrossFound_EgoJoint4_Uniform_NoBCTS": {"components": cf_ego_joint4, "uniform": True, "bcts": False},
        "Abl_BRACE_Ultra_KKT_NoBCTS": {"components": main_comps, "uniform": False, "bcts": False},
        "Abl_BRACE_Ultra_Plus_LR": {"components": [*main_comps, "LR-ego", "LR-joint_fusion"], "uniform": False, "bcts": True},
    }


def ensure_component_oof_val(
    spec: ComponentSpec,
    views: dict[str, np.ndarray],
    bounds: dict[str, tuple[np.ndarray, np.ndarray]],
    split: dict,
    seed: int,
    cache_dir: Path,
    assets: dict,
    chunk_size: int,
    also_test: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{spec.name}.npz"
    json_path = cache_dir / f"{spec.name}.json"

    y_train = split["labels"][split["train"]]
    pi_fit = float(y_train.mean())

    # Check cache
    if npz_path.is_file() and json_path.is_file():
        with np.load(npz_path, allow_pickle=False) as z:
            has_test = "test" in z.files
            if not also_test or has_test:
                data = {"oof": z["oof"], "val": z["val"]}
                if has_test:
                    data["test"] = z["test"]
                return data, json.loads(json_path.read_text(encoding="utf-8"))

    # Reuse unbagged cache ONLY when BOTH full pi_fit >= 0.08 AND all 5 OOF fit folds >= 0.08 (exact identity!)
    folds_ok = all(float(y_train[fp].mean()) >= 0.08 for fp, _ in make_oof_folds(y_train, seed))
    if spec.pacb and pi_fit >= 0.08 and folds_ok:
        base_name = spec.name.replace("-PACB-", "-")
        base_npz = cache_dir / f"{base_name}.npz"
        base_json = cache_dir / f"{base_name}.json"
        if base_npz.is_file() and base_json.is_file():
            with np.load(base_npz, allow_pickle=False) as bz:
                has_test = "test" in bz.files
                if not also_test or has_test:
                    payload = {"oof": bz["oof"], "val": bz["val"]}
                    if has_test:
                        payload["test"] = bz["test"]
                    tmp_npz = cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
                    np.savez(tmp_npz, **payload)
                    tmp_npz.replace(npz_path)
                    bmeta = json.loads(base_json.read_text(encoding="utf-8"))
                    bmeta.update({"component": spec.name, "pacb": True, "aliased_from": base_name})
                    tmp_js = cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
                    tmp_js.write_text(json.dumps(bmeta, indent=2) + "\n", encoding="utf-8", newline="\n")
                    tmp_js.replace(json_path)
                    return payload, bmeta

    # Dynamically cap chunk_size by feature width, model family & live GPU free VRAM
    feat_dim = views[spec.view].shape[1]
    free_gib = 24.0
    try:
        import torch
        if torch.cuda.is_available():
            free_gib = torch.cuda.mem_get_info()[0] / float(1 << 30)
    except Exception:
        pass

    if feat_dim > 120:
        eff_chunk = min(chunk_size, 512 if spec.family == "LimiX16M" else 1024)
    elif spec.family == "LimiX16M":
        eff_chunk = min(chunk_size, 1536 if free_gib < 8.0 else (2048 if free_gib < 12.0 else 4096))
    else:
        eff_chunk = min(chunk_size, 2048 if free_gib < 8.0 else (4096 if free_gib < 12.0 else chunk_size))

    # If oof+val already exists and we now only need test (active-support query on T-Social!):
    if npz_path.is_file() and json_path.is_file() and also_test:
        with np.load(npz_path, allow_pickle=False) as z:
            oof_arr = z["oof"].copy()
            val_arr = z["val"].copy()
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        x_tr = np.ascontiguousarray(views[spec.view][split["train"]], dtype=np.float32)
        clf = build_estimator(spec, seed, assets, view_bounds=bounds[spec.view])
        clf.fit(x_tr, y_train)
        test_arr = predict_in_chunks(clf, views[spec.view], split["test"], chunk_size=eff_chunk)
        del clf
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        meta["test_seconds"] = round(time.perf_counter() - t0, 3)
        meta["total_seconds"] = round(meta["total_seconds"] + meta["test_seconds"], 3)
        payload = {"oof": oof_arr, "val": val_arr, "test": test_arr}
        tmp_npz = cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
        np.savez(tmp_npz, **payload)
        tmp_npz.replace(npz_path)
        tmp_js = cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
        tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp_js.replace(json_path)
        print(json.dumps({"tsocial_active_test_done": spec.name, "test_sec": meta["test_seconds"]}), flush=True)
        return payload, meta

    arrays, meta = fit_oof_and_val(
        spec,
        views[spec.view],
        split["train"],
        y_train,
        split["val"],
        seed,
        assets,
        view_bounds=bounds[spec.view],
        chunk_size=eff_chunk,
        also_test_ids=split["test"] if also_test else None,
    )
    tmp_npz = cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)
    tmp_js = cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
    tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_js.replace(json_path)
    print(json.dumps({"comp_cached": spec.name, "also_test": also_test, "sec": meta["total_seconds"]}), flush=True)
    return arrays, meta


def run_one_case(
    protocol: str,
    dataset: str,
    seed: int,
    frozen_spec: dict,
    views_root: Path,
    b_root: Path,
    s_split_dir: Path,
    cache_root: Path,
    formal_dir: Path,
    assets: dict,
    chunk_size: int = 2048,
    homo_ablation: bool = False,
    skip_limix_large_query: bool = False,
) -> dict:
    ds_tag = f"{dataset}_homo" if homo_ablation else dataset
    out_dir = formal_dir / protocol / ds_tag / f"seed{seed}"
    rec_path = out_dir / "record.json"
    if rec_path.is_file() and (out_dir / "predictions.npz").is_file():
        print(json.dumps({"skip_completed_formal": f"{protocol}/{ds_tag}/seed{seed}"}), flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    claim_dir = formal_dir / protocol / ds_tag / f".claim_seed{seed}"
    claim_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        claim_dir.mkdir(exist_ok=False)
    except FileExistsError:
        print(json.dumps({"skip_claimed_by_peer": f"{protocol}/{ds_tag}/seed{seed}"}), flush=True)
        return {}

    try:
        return _run_one_case_locked(
            protocol, dataset, seed, ds_tag, out_dir, rec_path,
            frozen_spec, views_root, b_root, s_split_dir, cache_root, assets,
            chunk_size=chunk_size, homo_ablation=homo_ablation,
            skip_limix_large_query=skip_limix_large_query,
        )
    finally:
        shutil.rmtree(claim_dir, ignore_errors=True)


def _run_one_case_locked(
    protocol: str,
    dataset: str,
    seed: int,
    ds_tag: str,
    out_dir: Path,
    rec_path: Path,
    frozen_spec: dict,
    views_root: Path,
    b_root: Path,
    s_split_dir: Path,
    cache_root: Path,
    assets: dict,
    chunk_size: int = 2048,
    homo_ablation: bool = False,
    skip_limix_large_query: bool = False,
) -> dict:
    t_case = time.perf_counter()
    split = load_formal_split(protocol, dataset, seed, b_root, s_split_dir)
    y_train = split["labels"][split["train"]]
    y_val = split["labels"][split["val"]]
    y_test = split["labels"][split["test"]]

    vdir = views_root / ds_tag
    views = {v: np.load(vdir / f"{v}.npy", mmap_mode="r") for v in VIEW_NAMES}
    b_npz = np.load(vdir / "bounds.npz")
    bounds = {v: (b_npz[f"{v}_min"], b_npz[f"{v}_max"]) for v in VIEW_NAMES}

    is_tsocial = dataset == "tsocial"
    arm_defs = build_arm_definitions(frozen_spec, is_homo_ablation=homo_ablation, is_tsocial=is_tsocial)
    all_specs = {s.name: s for s in all_dev_components()}
    needed_names: list[str] = []
    for adef in arm_defs.values():
        for cname in adef["components"]:
            if cname not in needed_names:
                needed_names.append(cname)

    # Sort so unbagged run before PACB (enabling instant aliasing when pi_fit >= 0.08!)
    needed_names.sort(key=lambda nm: (1 if "-PACB-" in nm else 0, nm))
    c_dir = cache_root / protocol / ds_tag / f"seed{seed}"

    # Step 1: Fit OOF + Val for ALL components in the unified pool (defer Test to Step 3 active support on T-Social!)
    comp_data: dict[str, dict[str, np.ndarray]] = {}
    comp_timings: dict[str, dict] = {}
    for cname in needed_names:
        spec = all_specs[cname]
        if skip_limix_large_query and spec.family == "LimiX16M" and ((not is_tsocial) or len(split["val"]) > 10000):
            npz_existing = c_dir / f"{spec.name}.npz"
            js_existing = c_dir / f"{spec.name}.json"
            if not (npz_existing.is_file() and js_existing.is_file()):
                continue
        data, meta = ensure_component_oof_val(
            spec, views, bounds, split, seed, c_dir, assets, chunk_size,
            also_test=(not is_tsocial),
        )
        comp_data[cname] = data
        comp_timings[cname] = meta

    if len(comp_data) < len(needed_names):
        print(json.dumps({
            "deferred_limix_val_to_a800": f"{protocol}/{ds_tag}/seed{seed}",
            "cached_components": sorted(comp_data.keys()),
        }), flush=True)
        return {}

    # Step 2: Fit Stage-2 weights & BCTS for all arms in BOTH TrainOnly and TrainVal modes (NO test labels used!)
    fitted_arms: dict[str, tuple[list[str], dict]] = {}
    active_test_needed: set[str] = set()

    for base_arm, adef in arm_defs.items():
        avail_comps = [c for c in adef["components"] if c in comp_data]
        oof_stack = np.stack([comp_data[c]["oof"] for c in avail_comps])
        val_stack = np.stack([comp_data[c]["val"] for c in avail_comps])

        st_to_strict = solve_weights_and_bcts(
            oof_stack, y_train, avail_comps, val=None, y_val=None,
            uniform_weights=adef["uniform"], use_bcts=adef["bcts"],
        )
        st_tv = solve_weights_and_bcts(
            oof_stack, y_train, avail_comps, val=val_stack, y_val=y_val,
            uniform_weights=adef["uniform"], use_bcts=adef["bcts"],
        )

        fitted_arms[f"{base_arm}__TrainOnly"] = (avail_comps, st_to_strict)
        fitted_arms[f"{base_arm}__TrainVal"] = (avail_comps, st_tv)
        for c_act in st_to_strict["active_components"]:
            active_test_needed.add(c_act)
        for c_act in st_tv["active_components"]:
            active_test_needed.add(c_act)

    # Step 3: On T-Social, materialize `test` ONLY for components in `active_test_needed` (exact KKT support!)
    if is_tsocial:
        ordered_active = sorted(active_test_needed, key=lambda nm: (1 if "-PACB-" in nm else 0, nm))
        print(json.dumps({
            "tsocial_kkt_active_support": f"{protocol}/{ds_tag}/seed{seed}",
            "active_count": len(ordered_active),
            "total_pool": len(comp_data),
            "active_components": ordered_active,
        }), flush=True)
        deferred_limix: list[str] = []
        for cname in ordered_active:
            if "test" not in comp_data[cname]:
                if skip_limix_large_query and all_specs[cname].family == "LimiX16M":
                    deferred_limix.append(cname)
                    continue
                data, meta = ensure_component_oof_val(
                    all_specs[cname], views, bounds, split, seed, c_dir, assets, chunk_size, also_test=True
                )
                comp_data[cname] = data
                comp_timings[cname] = meta
        if deferred_limix:
            print(json.dumps({
                "deferred_active_limix_test_to_a800": f"{protocol}/{ds_tag}/seed{seed}",
                "limix_needed": deferred_limix,
            }), flush=True)
            return {}

    # Step 4: Score test ONCE per arm and save predictions + record
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_arrays: dict[str, np.ndarray] = {
        "train_ids": split["train"],
        "val_ids": split["val"],
        "test_ids": split["test"],
    }
    arm_records: dict[str, dict] = {}

    for arm_key, (avail_comps, st) in fitted_arms.items():
        sparse_test = {
            idx: comp_data[avail_comps[idx]]["test"]
            for idx in st["active_indices"]
        }
        p_test = predict_from_fit(st, sparse_test, len(y_test))
        test_metrics = score_all(y_test, p_test, st["threshold"], split["test"])

        pred_arrays[f"{arm_key}__oof_p1"] = st["cal_oof_p1"]
        if st["cal_val_p1"] is not None:
            pred_arrays[f"{arm_key}__val_p1"] = st["cal_val_p1"]
        pred_arrays[f"{arm_key}__test_p1"] = p_test

        arm_records[arm_key] = {
            "components": avail_comps,
            "weights": dict(zip(avail_comps, st["weights"])),
            "active_components": st["active_components"],
            "certificate": st["certificate"],
            "bcts": st["bcts"],
            "threshold": st["threshold"],
            "threshold_source": st["threshold_source"],
            "weight_fit_source": st["weight_fit_source"],
            "test": test_metrics,
        }

    pred_path = out_dir / "predictions.npz"
    tmp_pred = out_dir / f"predictions.{os.getpid()}.tmp.npz"
    np.savez(tmp_pred, **pred_arrays)
    tmp_pred.replace(pred_path)
    pred_sha = sha256_file(pred_path)

    gpu_name = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    record = {
        "status": "completed",
        "host": socket.gethostname(),
        "gpu_name": gpu_name,
        "protocol": protocol,
        "dataset": dataset,
        "bank": ds_tag,
        "homo_ablation": homo_ablation,
        "seed": seed,
        "source_sha256": split["source_sha256"],
        "predictions_sha256": pred_sha,
        "seconds": round(time.perf_counter() - t_case, 3),
        "component_timings": comp_timings,
        "arms": arm_records,
    }
    tmp_rec = out_dir / "record.json.tmp"
    tmp_rec.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_rec.replace(rec_path)
    u_to = arm_records.get("BRACE_Ultra__TrainOnly", arm_records.get("Abl_HomoCollapse_BRACE_Ultra__TrainOnly"))["test"]
    u_tv = arm_records.get("BRACE_Ultra__TrainVal", arm_records.get("Abl_HomoCollapse_BRACE_Ultra__TrainVal"))["test"]
    print(json.dumps({
        "DONE": f"{protocol}/{ds_tag}/seed{seed}",
        "TrainOnly_pct": {k: round(u_to[k] * 100, 2) for k in ("auroc", "auprc", "macro_f1", "rec_at_k")},
        "TrainVal_pct": {k: round(u_tv[k] * 100, 2) for k in ("auroc", "auprc", "macro_f1", "rec_at_k")},
        "sec": record["seconds"],
    }), flush=True)
    return record


def aggregate_formal(formal_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(formal_dir.glob("*/*/seed*/record.json"))]
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    max_kkt = 0.0
    max_bcts = 0.0
    weight_ledger: dict[tuple[str, str, str], list[dict[str, float]]] = {}

    for rec in records:
        proto = rec["protocol"]
        bank = rec["bank"]
        for arm_name, arm_rec in rec["arms"].items():
            key = (proto, bank, arm_name)
            grouped.setdefault(key, []).append(arm_rec["test"])
            weight_ledger.setdefault(key, []).append(arm_rec["weights"])
            max_kkt = max(max_kkt, float(arm_rec["certificate"]["max_kkt_residual"]))
            max_bcts = max(max_bcts, float(arm_rec["bcts"]["grad"]))

    summary_cells = {}
    csv_rows = []
    for (proto, bank, arm_name), mlist in sorted(grouped.items()):
        stats = summarize_seeds(mlist)
        w_list = weight_ledger[(proto, bank, arm_name)]
        avg_w = {k: round(float(np.mean([w.get(k, 0.0) for w in w_list])), 4) for k in w_list[0]}
        summary_cells.setdefault(proto, {}).setdefault(bank, {})[arm_name] = {
            "metrics": stats,
            "mean_weights": avg_w,
        }
        csv_rows.append({
            "protocol": proto,
            "dataset_bank": bank,
            "arm": arm_name,
            "n_seeds": stats["auroc"]["n"],
            "auroc_mean_pct": stats["auroc"]["mean_pct"],
            "auroc_sd0_pct": stats["auroc"]["std_ddof0_pct"],
            "auroc_sd1_pct": stats["auroc"]["std_ddof1_pct"],
            "auprc_mean_pct": stats["auprc"]["mean_pct"],
            "auprc_sd0_pct": stats["auprc"]["std_ddof0_pct"],
            "auprc_sd1_pct": stats["auprc"]["std_ddof1_pct"],
            "macro_f1_mean_pct": stats["macro_f1"]["mean_pct"],
            "macro_f1_sd0_pct": stats["macro_f1"]["std_ddof0_pct"],
            "macro_f1_sd1_pct": stats["macro_f1"]["std_ddof1_pct"],
            "rec_at_k_mean_pct": stats["rec_at_k"]["mean_pct"],
            "rec_at_k_sd0_pct": stats["rec_at_k"]["std_ddof0_pct"],
            "rec_at_k_sd1_pct": stats["rec_at_k"]["std_ddof1_pct"],
        })

    out_json = out_dir / "formal_summary.json"
    tmp_json = out_dir / f"formal_summary.{os.getpid()}.json.tmp"
    tmp_json.write_text(
        json.dumps({
            "total_records": len(records),
            "max_kkt_residual": max_kkt,
            "max_bcts_grad": max_bcts,
            "cells": summary_cells,
        }, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_json.replace(out_json)

    out_csv = out_dir / "formal_summary.csv"
    if csv_rows:
        tmp_csv = out_dir / f"formal_summary.{os.getpid()}.csv.tmp"
        with tmp_csv.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        tmp_csv.replace(out_csv)
    print(json.dumps({"saved_summary": str(out_json), "rows": len(csv_rows), "max_kkt": max_kkt, "max_bcts": max_bcts}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "aggregate"))
    parser.add_argument("--protocol", choices=("B", "S"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--homo-ablation", action="store_true")
    _default_spec = Path("./brace_v4_exp/results/frozen_v4_spec.json")
    if not _default_spec.is_file():
        _default_spec = THIS_DIR.parents[1] / "results/brace_ultra/frozen_v4_spec.json"
    parser.add_argument("--frozen-spec", type=Path, default=_default_spec)
    parser.add_argument("--views-root", type=Path, default=Path("./brace_v4_exp/views"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--s-split-dir", type=Path, default=Path("./shared_tfm_assets/pinned_splits"))
    parser.add_argument("--cache-root", type=Path, default=Path("./brace_v4_exp/formal_cache"))
    parser.add_argument("--formal-dir", type=Path, default=Path("./brace_v4_exp/formal_runs"))
    parser.add_argument("--results-dir", type=Path, default=Path("./brace_v4_exp/results"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--skip-limix-large-query", action="store_true")
    args = parser.parse_args()

    if args.action == "aggregate":
        aggregate_formal(args.formal_dir, args.results_dir)
        return

    if not args.frozen_spec.is_file():
        raise RuntimeError(f"Refusing to run formal evaluation without locked {args.frozen_spec}")
    frozen_spec = json.loads(args.frozen_spec.read_text(encoding="utf-8"))
    if args.protocol is None:
        raise ValueError("--protocol B or S is required for action=run")

    default_seeds = list(range(10)) if args.protocol == "B" else list(range(5))
    seeds = args.seeds if args.seeds is not None else default_seeds
    assets = default_assets()

    for ds in args.datasets:
        if args.homo_ablation and ds not in ("amazon", "yelp"):
            continue
        for seed in seeds:
            run_one_case(
                args.protocol, ds, seed, frozen_spec,
                args.views_root, args.b_root, args.s_split_dir,
                args.cache_root, args.formal_dir, assets,
                chunk_size=args.chunk_size, homo_ablation=args.homo_ablation,
                skip_limix_large_query=args.skip_limix_large_query,
            )


if __name__ == "__main__":
    main()
