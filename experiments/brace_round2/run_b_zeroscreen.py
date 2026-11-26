"""Experiment 1 (Round-2 Issue 1): 100% S-val-Free Protocol B Verification Across All 4 Graphs.

Evaluates Protocol B (`GADBench`, 10 official splits `seeds 0..9` across `amazon`, `yelp`, `tfinance`, `tsocial`)
with ZERO dependence on Protocol S validation (`S-val`) labels or `S-val` subset screening:
  1. `BRACE_Ultra_12TFM`: Full symmetric Cartesian pool (`3 TFM backbones x 4 views = 12 components`, zero screening).
  2. `BRACE_Ultra_16Pool`: Full `12 TFM + 4 LR` pool (`16 components`, zero screening).
  3. `B_NestedSelect`: Per-split nested candidate-pool selection strictly inside Protocol B
     (`B-train` 5-fold OOF log-score under `TrainOnly` [Val=0]; 2-fold `B-val` cross-fit under `TrainVal` [Val=100]).
  4. `Ego_3TFM` & `JointFusion_3TFM` (evaluated on `amazon`, `yelp`, `tfinance` as graph-free and un-gated controls).
  5. `BRACE_Ultra_10_SvalRef`: The 10-TFM S-val-screened reference pool for exact side-by-side parity check.

Reads `./brace_v4_exp/formal_cache/B/` STRICTLY READ-ONLY and writes new caches/outputs
exclusively under `./brace_round2_exp/`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from dgl.data.utils import load_graphs
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = Path("./brace_v4_exp")
LOCAL_V4_DIR = (THIS_DIR.parent / "brace_ultra") if (THIS_DIR.parent / "brace_ultra").is_dir() else (THIS_DIR.parent / "brace_v4_exp")
for cand in (THIS_DIR, V4_DIR if V4_DIR.is_dir() else LOCAL_V4_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from metrics_v4 import score_all, summarize_seeds
from models_v4 import ComponentSpec, build_estimator, make_oof_folds
from run_s_dev import all_dev_components, default_assets
from solver_v4 import evaluate_s_dev_crossfit, predict_from_fit, solve_weights_and_bcts
from views_v4 import VIEW_NAMES

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
TFM_FAMILIES = ("TabPFNv2", "TabPFNv25", "LimiX16M")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


_B_GRAPH_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}


def load_b_split(dataset: str, seed: int, b_root: Path) -> dict:
    if seed not in range(10):
        raise ValueError(f"Protocol B requires seed in 0..9, got {seed}")
    col = 10 + seed
    path = b_root / dataset
    cache_key = str(path)
    if cache_key not in _B_GRAPH_CACHE:
        g = load_graphs(str(path))[0][0]
        labels = g.ndata["label"].detach().cpu().numpy().reshape(-1).astype(np.int64)
        tm_all = g.ndata["train_masks"].detach().cpu().numpy()
        vm_all = g.ndata["val_masks"].detach().cpu().numpy()
        tem_all = g.ndata["test_masks"].detach().cpu().numpy()
        src_sha = sha256_file(path)
        del g
        gc.collect()
        _B_GRAPH_CACHE[cache_key] = (labels, tm_all, vm_all, tem_all, src_sha)
    labels, tm_all, vm_all, tem_all, src_sha = _B_GRAPH_CACHE[cache_key]
    tm = tm_all[:, col].astype(bool)
    vm = vm_all[:, col].astype(bool)
    tem = tem_all[:, col].astype(bool)
    if np.any(tm & vm) or np.any(tm & tem) or np.any(vm & tem):
        raise RuntimeError(f"Overlapping masks in B/{dataset}/col{col}")
    train, val, test = np.flatnonzero(tm), np.flatnonzero(vm), np.flatnonzero(tem)
    if len(train) != 100 or len(val) != 100 or int(labels[train].sum()) != 20 or int(labels[val].sum()) != 20:
        raise RuntimeError(f"Unexpected GADBench B counts on {dataset}/col{col}")
    return {
        "labels": labels,
        "train": train,
        "val": val,
        "test": test,
        "mask_column": col,
        "source_sha256": src_sha,
    }


def predict_in_chunks_safe(model, view: np.ndarray, node_ids: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    """Predict probabilities in chunks with automatic half-chunk CUDA OOM backoff."""
    ids = np.asarray(node_ids, dtype=np.int64)
    out = np.empty((len(ids), 2), dtype=np.float64)
    cur_chunk = max(128, int(chunk_size))
    pos = 0
    while pos < len(ids):
        sub_ids = ids[pos:pos + cur_chunk]
        x_blk = np.ascontiguousarray(view[sub_ids], dtype=np.float32)
        try:
            probs = np.asarray(model.predict_proba(x_blk), dtype=np.float64)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_chunk > 128:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                cur_chunk = max(128, cur_chunk // 2)
                continue
            raise
        out[pos:pos + len(sub_ids)] = probs
        pos += len(sub_ids)
    if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Invalid component posterior probabilities")
    out = np.clip(out, 0.0, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def ensure_component_ro_rw(
    spec: ComponentSpec,
    views: dict[str, np.ndarray],
    bounds: dict[str, tuple[np.ndarray, np.ndarray]],
    split: dict,
    seed: int,
    ro_cache_dir: Path | None,
    rw_cache_dir: Path,
    assets: dict,
    chunk_size: int,
    also_test: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    """Load from rw_cache_dir or read-only ro_cache_dir; write any new artifacts ONLY to rw_cache_dir."""
    rw_cache_dir.mkdir(parents=True, exist_ok=True)
    rw_npz = rw_cache_dir / f"{spec.name}.npz"
    rw_json = rw_cache_dir / f"{spec.name}.json"

    for c_dir in ([rw_cache_dir] + ([ro_cache_dir] if ro_cache_dir is not None else [])):
        npz_p = c_dir / f"{spec.name}.npz"
        js_p = c_dir / f"{spec.name}.json"
        if npz_p.is_file() and js_p.is_file():
            with np.load(npz_p, allow_pickle=False) as z:
                has_test = "test" in z.files
                if not also_test or has_test:
                    data = {"oof": z["oof"].copy(), "val": z["val"].copy()}
                    if has_test:
                        data["test"] = z["test"].copy()
                    meta = json.loads(js_p.read_text(encoding="utf-8"))
                    meta["cache_hit"] = str(c_dir)
                    return data, meta

    y_train = split["labels"][split["train"]]
    feat_dim = views[spec.view].shape[1]
    if feat_dim > 120 and spec.family == "LimiX16M":
        eff_chunk = min(chunk_size, 768)
    elif feat_dim > 120:
        eff_chunk = min(chunk_size, 1536)
    elif spec.family == "LimiX16M":
        eff_chunk = min(chunk_size, 3072)
    else:
        eff_chunk = chunk_size

    # Check if oof+val exists in rw_cache_dir or ro_cache_dir and we only need `test` materialized!
    existing_oof_val = None
    existing_meta = None
    for c_dir in ([rw_cache_dir] + ([ro_cache_dir] if ro_cache_dir is not None else [])):
        npz_p = c_dir / f"{spec.name}.npz"
        js_p = c_dir / f"{spec.name}.json"
        if npz_p.is_file() and js_p.is_file():
            with np.load(npz_p, allow_pickle=False) as z:
                existing_oof_val = {"oof": z["oof"].copy(), "val": z["val"].copy()}
            existing_meta = json.loads(js_p.read_text(encoding="utf-8"))
            break

    if existing_oof_val is not None and also_test:
        t0 = time.perf_counter()
        x_tr = np.ascontiguousarray(views[spec.view][split["train"]], dtype=np.float32)
        clf = build_estimator(spec, seed, assets, view_bounds=bounds[spec.view])
        clf.fit(x_tr, y_train)
        test_arr = predict_in_chunks_safe(clf, views[spec.view], split["test"], chunk_size=eff_chunk)
        del clf
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        meta = dict(existing_meta)
        meta["test_seconds"] = round(time.perf_counter() - t0, 3)
        meta["total_seconds"] = round(float(meta.get("total_seconds", 0.0)) + meta["test_seconds"], 3)
        payload = {"oof": existing_oof_val["oof"], "val": existing_oof_val["val"], "test": test_arr}
        tmp_npz = rw_cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
        np.savez(tmp_npz, **payload)
        tmp_npz.replace(rw_npz)
        tmp_js = rw_cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
        tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp_js.replace(rw_json)
        print(json.dumps({"materialized_active_test": spec.name, "test_sec": meta["test_seconds"]}), flush=True)
        return payload, meta

    # Fit oof + val (+ optional test) from scratch using OOM-safe chunked inference and save into rw_cache_dir
    t0 = time.perf_counter()
    folds = make_oof_folds(y_train, seed)
    oof = np.empty((len(split["train"]), 2), dtype=np.float64)
    x_train_all = np.ascontiguousarray(views[spec.view][split["train"]], dtype=np.float32)

    t_oof0 = time.perf_counter()
    for fit_pos, held_pos in folds:
        clf = build_estimator(spec, seed, assets, view_bounds=bounds[spec.view])
        clf.fit(x_train_all[fit_pos], y_train[fit_pos])
        oof[held_pos] = np.asarray(clf.predict_proba(x_train_all[held_pos]), dtype=np.float64)
        del clf
    oof = np.clip(oof, 0.0, 1.0)
    oof /= oof.sum(axis=1, keepdims=True)
    oof_sec = time.perf_counter() - t_oof0

    t_full0 = time.perf_counter()
    full_clf = build_estimator(spec, seed, assets, view_bounds=bounds[spec.view])
    full_clf.fit(x_train_all, y_train)
    fit_sec = time.perf_counter() - t_full0

    t_val0 = time.perf_counter()
    val_post = (
        predict_in_chunks_safe(full_clf, views[spec.view], split["val"], chunk_size=eff_chunk)
        if len(split["val"]) else np.empty((0, 2), dtype=np.float64)
    )
    val_sec = time.perf_counter() - t_val0

    arrays = {"oof": oof, "val": val_post}
    test_sec = 0.0
    if also_test:
        t_te0 = time.perf_counter()
        arrays["test"] = predict_in_chunks_safe(full_clf, views[spec.view], split["test"], chunk_size=eff_chunk)
        test_sec = time.perf_counter() - t_te0

    del full_clf
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    meta = {
        "component": spec.name,
        "family": spec.family,
        "view": spec.view,
        "pacb": spec.pacb,
        "n_estimators": spec.n_estimators,
        "oof_seconds": round(oof_sec, 3),
        "fit_seconds": round(fit_sec, 3),
        "val_seconds": round(val_sec, 3),
        "test_seconds": round(test_sec, 3),
        "total_seconds": round(time.perf_counter() - t0, 3),
    }
    tmp_npz = rw_cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(rw_npz)
    tmp_js = rw_cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
    tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_js.replace(rw_json)
    print(json.dumps({"cached_new_comp": spec.name, "also_test": also_test, "sec": meta["total_seconds"]}), flush=True)
    return arrays, meta


def candidate_pools_b() -> dict[str, list[str]]:
    tfm12 = [f"{fam}-{v}" for fam in TFM_FAMILIES for v in VIEW_NAMES]
    lr4 = [f"LR-{v}" for v in VIEW_NAMES]
    return {
        "12TFM": tfm12,
        "16Pool": tfm12 + lr4,
        "TabPFNv2_4V": [f"TabPFNv2-{v}" for v in VIEW_NAMES],
        "TabPFNv25_4V": [f"TabPFNv25-{v}" for v in VIEW_NAMES],
        "LimiX16M_4V": [f"LimiX16M-{v}" for v in VIEW_NAMES],
    }


def graph_weight_share(weights: dict[str, float]) -> float:
    return float(sum(w for cname, w in weights.items() if not cname.endswith("-ego")))


def view_weight_shares(weights: dict[str, float]) -> dict[str, float]:
    shares = {v: 0.0 for v in VIEW_NAMES}
    for cname, w in weights.items():
        for v in VIEW_NAMES:
            if cname.endswith(f"-{v}"):
                shares[v] += float(w)
                break
    return {k: round(val, 6) for k, val in shares.items()}


def run_one_split(
    dataset: str,
    seed: int,
    views_root: Path,
    b_root: Path,
    ro_cache_root: Path,
    rw_cache_root: Path,
    out_root: Path,
    sval_ref_comps: list[str],
    assets: dict,
    chunk_size: int = 4096,
) -> dict:
    out_dir = out_root / dataset / f"seed{seed}"
    rec_path = out_dir / "record.json"
    if rec_path.is_file() and (out_dir / "predictions.npz").is_file():
        print(json.dumps({"skip_completed_b_zeroscreen": f"{dataset}/seed{seed}"}), flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    split = load_b_split(dataset, seed, b_root)
    y_train = split["labels"][split["train"]]
    y_val = split["labels"][split["val"]]
    y_test = split["labels"][split["test"]]

    vdir = views_root / dataset
    views = {v: np.load(vdir / f"{v}.npy", mmap_mode="r") for v in VIEW_NAMES}
    b_npz = np.load(vdir / "bounds.npz")
    bounds = {v: (b_npz[f"{v}_min"], b_npz[f"{v}_max"]) for v in VIEW_NAMES}

    is_tsocial = dataset == "tsocial"
    tfm12 = [f"{fam}-{v}" for fam in TFM_FAMILIES for v in VIEW_NAMES]
    lr4 = [f"LR-{v}" for v in VIEW_NAMES]
    needed_names = tfm12 + lr4

    all_specs = {s.name: s for s in all_dev_components()}
    ro_dir = ro_cache_root / dataset / f"seed{seed}"
    rw_dir = rw_cache_root / dataset / f"seed{seed}"

    comp_data: dict[str, dict[str, np.ndarray]] = {}
    comp_timings: dict[str, dict] = {}
    for cname in needed_names:
        data, meta = ensure_component_ro_rw(
            all_specs[cname],
            views,
            bounds,
            split,
            seed,
            ro_dir,
            rw_dir,
            assets,
            chunk_size=chunk_size,
            also_test=(not is_tsocial),
        )
        comp_data[cname] = data
        comp_timings[cname] = meta

    # Define fixed arms (zero S-val usage on all primary arms; 10-TFM SvalRef included for parity check)
    fixed_arms: dict[str, list[str]] = {
        "BRACE_Ultra_12TFM": tfm12,
        "BRACE_Ultra_16Pool": tfm12 + lr4,
        "BRACE_Ultra_10_SvalRef": sval_ref_comps,
    }
    if not is_tsocial:
        fixed_arms["Ego_3TFM"] = [f"{fam}-ego" for fam in TFM_FAMILIES]
        fixed_arms["JointFusion_3TFM"] = [f"{fam}-joint_fusion" for fam in TFM_FAMILIES]

    fitted_arms: dict[str, tuple[list[str], dict, dict]] = {}
    active_test_needed: set[str] = set()

    for arm_name, comps in fixed_arms.items():
        oof_stack = np.stack([comp_data[c]["oof"] for c in comps])
        val_stack = np.stack([comp_data[c]["val"] for c in comps])
        st_to = solve_weights_and_bcts(oof_stack, y_train, comps, val=None, y_val=None)
        st_tv = solve_weights_and_bcts(oof_stack, y_train, comps, val=val_stack, y_val=y_val)
        fitted_arms[f"{arm_name}__TrainOnly"] = (comps, st_to, {"pool_selection": "fixed_unscreened" if "SvalRef" not in arm_name else "s_val_ref"})
        fitted_arms[f"{arm_name}__TrainVal"] = (comps, st_tv, {"pool_selection": "fixed_unscreened" if "SvalRef" not in arm_name else "s_val_ref"})
        active_test_needed.update(st_to["active_components"])
        active_test_needed.update(st_tv["active_components"])

    # Nested per-split B-only pool selection on non-5.78M graphs (on T-Social, full unscreened 12TFM and 16Pool are evaluated directly!)
    if not is_tsocial:
        cands = candidate_pools_b()
        best_to_key, best_to_score, best_to_state = None, -np.inf, None
        best_tv_key, best_tv_score, best_tv_state = None, -np.inf, None
        for pkey, comps in cands.items():
            oof_stack = np.stack([comp_data[c]["oof"] for c in comps])
            val_stack = np.stack([comp_data[c]["val"] for c in comps])

            # TrainOnly nested criterion: class-balanced 5-fold B-train OOF log-score (Val=0!)
            st_cand_to = solve_weights_and_bcts(oof_stack, y_train, comps, val=None, y_val=None)
            obj_to = float(st_cand_to["certificate"]["objective"])
            if obj_to > best_to_score:
                best_to_key, best_to_score, best_to_state = pkey, obj_to, (comps, st_cand_to)

            # TrainVal nested criterion: 2-fold B-val cross-fit composite_3 (Val=100 official B-val only!)
            ev_b = evaluate_s_dev_crossfit(oof_stack, val_stack, y_train, y_val, comps, seed, split["val"])
            sc_tv = float(ev_b["train_val_2fold"]["composite_3"])
            if sc_tv > best_tv_score:
                st_cand_tv = solve_weights_and_bcts(oof_stack, y_train, comps, val=val_stack, y_val=y_val)
                best_tv_key, best_tv_score, best_tv_state = pkey, sc_tv, (comps, st_cand_tv)

        assert best_to_state is not None and best_tv_state is not None
        fitted_arms["B_NestedSelect__TrainOnly"] = (
            best_to_state[0],
            best_to_state[1],
            {"pool_selection": "b_train_oof_logscore", "selected_pool": best_to_key, "criterion_value": round(best_to_score, 6)},
        )
        fitted_arms["B_NestedSelect__TrainVal"] = (
            best_tv_state[0],
            best_tv_state[1],
            {"pool_selection": "b_val_2fold_comp3", "selected_pool": best_tv_key, "criterion_value": round(best_tv_score, 6)},
        )
        active_test_needed.update(best_to_state[1]["active_components"])
        active_test_needed.update(best_tv_state[1]["active_components"])

    # On T-Social, materialize `test` ONLY for KKT active components not yet having `test`
    if is_tsocial:
        missing_test = sorted(c for c in active_test_needed if "test" not in comp_data[c])
        print(json.dumps({
            "tsocial_b_zeroscreen_active": f"seed{seed}",
            "active_total": len(active_test_needed),
            "missing_test_count": len(missing_test),
            "missing_test": missing_test,
        }), flush=True)
        for cname in missing_test:
            data, meta = ensure_component_ro_rw(
                all_specs[cname],
                views,
                bounds,
                split,
                seed,
                ro_dir,
                rw_dir,
                assets,
                chunk_size=chunk_size,
                also_test=True,
            )
            comp_data[cname] = data
            comp_timings[cname] = meta

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_arrays: dict[str, np.ndarray] = {
        "train_ids": split["train"],
        "val_ids": split["val"],
        "test_ids": split["test"],
    }
    arm_records: dict[str, dict] = {}
    for arm_key, (comps, st, sel_meta) in fitted_arms.items():
        sparse_test = {idx: comp_data[comps[idx]]["test"] for idx in st["active_indices"]}
        p_test = predict_from_fit(st, sparse_test, len(y_test))
        test_metrics = score_all(y_test, p_test, st["threshold"], split["test"])

        pred_arrays[f"{arm_key}__oof_p1"] = st["cal_oof_p1"]
        if st["cal_val_p1"] is not None:
            pred_arrays[f"{arm_key}__val_p1"] = st["cal_val_p1"]
        pred_arrays[f"{arm_key}__test_p1"] = p_test

        w_map = dict(zip(comps, st["weights"]))
        arm_records[arm_key] = {
            "components": comps,
            "weights": w_map,
            "graph_weight_share": round(graph_weight_share(w_map), 6),
            "view_weight_shares": view_weight_shares(w_map),
            "active_components": st["active_components"],
            "selection_meta": sel_meta,
            "certificate": st["certificate"],
            "bcts": st["bcts"],
            "threshold": st["threshold"],
            "threshold_source": st["threshold_source"],
            "weight_fit_source": st["weight_fit_source"],
            "s_val_used": "SvalRef" in arm_key,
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
        "experiment": "b_zeroscreen",
        "host": socket.gethostname(),
        "gpu_name": gpu_name,
        "protocol": "B",
        "dataset": dataset,
        "seed": seed,
        "source_sha256": split["source_sha256"],
        "predictions_sha256": pred_sha,
        "seconds": round(time.perf_counter() - t_start, 3),
        "arms": arm_records,
    }
    tmp_rec = out_dir / "record.json.tmp"
    tmp_rec.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_rec.replace(rec_path)

    m12_to = arm_records["BRACE_Ultra_12TFM__TrainOnly"]["test"]
    m12_tv = arm_records["BRACE_Ultra_12TFM__TrainVal"]["test"]
    print(json.dumps({
        "DONE_B_ZEROSCREEN": f"{dataset}/seed{seed}",
        "12TFM_TO_auprc": round(m12_to["auprc"] * 100, 2),
        "12TFM_TV_auprc": round(m12_tv["auprc"] * 100, 2),
        "12TFM_TO_graph_wt_pct": round(arm_records["BRACE_Ultra_12TFM__TrainOnly"]["graph_weight_share"] * 100, 1),
        "sec": record["seconds"],
    }), flush=True)
    return record


def aggregate_b_zeroscreen(out_root: Path, results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_root.glob("*/seed*/record.json"))]
    grouped_metrics: dict[tuple[str, str], list[dict]] = {}
    grouped_gw: dict[tuple[str, str], list[float]] = {}
    grouped_vw: dict[tuple[str, str], list[dict[str, float]]] = {}
    max_kkt = 0.0
    max_bcts = 0.0

    for rec in records:
        ds = rec["dataset"]
        for arm_name, arm_rec in rec["arms"].items():
            key = (ds, arm_name)
            grouped_metrics.setdefault(key, []).append(arm_rec["test"])
            grouped_gw.setdefault(key, []).append(float(arm_rec["graph_weight_share"]))
            grouped_vw.setdefault(key, []).append(arm_rec["view_weight_shares"])
            max_kkt = max(max_kkt, float(arm_rec["certificate"]["max_kkt_residual"]))
            max_bcts = max(max_bcts, float(arm_rec["bcts"]["grad"]))

    cells: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for (ds, arm_name), mlist in sorted(grouped_metrics.items()):
        stats = summarize_seeds(mlist)
        gw_vals = np.asarray(grouped_gw[(ds, arm_name)], dtype=np.float64) * 100.0
        vw_list = grouped_vw[(ds, arm_name)]
        mean_vw_pct = {v: round(float(np.mean([x[v] for x in vw_list])) * 100.0, 2) for v in VIEW_NAMES}
        cells.setdefault(ds, {})[arm_name] = {
            "metrics": stats,
            "graph_weight_pct_mean": round(float(np.mean(gw_vals)), 2),
            "graph_weight_pct_sd1": round(float(np.std(gw_vals, ddof=1)) if len(gw_vals) > 1 else 0.0, 2),
            "view_weight_pct_mean": mean_vw_pct,
        }
        csv_rows.append({
            "dataset": ds,
            "arm": arm_name,
            "n_seeds": stats["auprc"]["n"],
            "auprc_mean_pct": stats["auprc"]["mean_pct"],
            "auprc_sd1_pct": stats["auprc"]["std_ddof1_pct"],
            "auroc_mean_pct": stats["auroc"]["mean_pct"],
            "auroc_sd1_pct": stats["auroc"]["std_ddof1_pct"],
            "macro_f1_mean_pct": stats["macro_f1"]["mean_pct"],
            "macro_f1_sd1_pct": stats["macro_f1"]["std_ddof1_pct"],
            "rec_at_k_mean_pct": stats["rec_at_k"]["mean_pct"],
            "graph_wt_mean_pct": round(float(np.mean(gw_vals)), 2),
            "graph_wt_sd1_pct": round(float(np.std(gw_vals, ddof=1)) if len(gw_vals) > 1 else 0.0, 2),
        })

    # Compute 4-graph equal-weight averages strictly for arms with full n=10 splits on all 4 datasets
    four_graph_means: dict[str, dict] = {}
    three_graph_means_non_tsocial: dict[str, dict] = {}
    non_tsocial = ("amazon", "yelp", "tfinance")
    all_arms = sorted({arm for (_, arm) in grouped_metrics})
    for arm in all_arms:
        if all(
            ds in cells and arm in cells[ds] and cells[ds][arm]["metrics"]["auprc"]["n"] == 10
            for ds in DATASETS
        ):
            four_graph_means[arm] = {
                "auprc_4ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["auprc"]["mean_pct"] for ds in DATASETS])), 2),
                "auroc_4ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["auroc"]["mean_pct"] for ds in DATASETS])), 2),
                "macro_f1_4ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["macro_f1"]["mean_pct"] for ds in DATASETS])), 2),
                "graph_wt_4ds_mean_pct": round(float(np.mean([cells[ds][arm]["graph_weight_pct_mean"] for ds in DATASETS])), 2),
            }
        if all(
            ds in cells and arm in cells[ds] and cells[ds][arm]["metrics"]["auprc"]["n"] == 10
            for ds in non_tsocial
        ):
            three_graph_means_non_tsocial[arm] = {
                "auprc_3ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["auprc"]["mean_pct"] for ds in non_tsocial])), 2),
                "auroc_3ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["auroc"]["mean_pct"] for ds in non_tsocial])), 2),
                "macro_f1_3ds_mean_pct": round(float(np.mean([cells[ds][arm]["metrics"]["macro_f1"]["mean_pct"] for ds in non_tsocial])), 2),
                "graph_wt_3ds_mean_pct": round(float(np.mean([cells[ds][arm]["graph_weight_pct_mean"] for ds in non_tsocial])), 2),
            }

    summary = {
        "total_records": len(records),
        "max_kkt_residual": max_kkt,
        "max_bcts_grad": max_bcts,
        "four_graph_means": four_graph_means,
        "three_graph_means_non_tsocial": three_graph_means_non_tsocial,
        "cells": cells,
    }
    out_json = results_dir / "b_zeroscreen_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    out_csv = results_dir / "b_zeroscreen_summary.csv"
    if csv_rows:
        with out_csv.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print(json.dumps({"saved_b_zeroscreen_summary": str(out_json), "four_graph_means": four_graph_means}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "aggregate"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--views-root", type=Path, default=Path("./brace_v4_exp/views"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--ro-cache-root", type=Path, default=Path("./brace_v4_exp/formal_cache/B"))
    parser.add_argument("--rw-cache-root", type=Path, default=Path("./brace_round2_exp/cache_B"))
    parser.add_argument("--out-root", type=Path, default=Path("./brace_round2_exp/runs_B_zeroscreen"))
    parser.add_argument("--results-dir", type=Path, default=Path("./brace_round2_exp/results"))
    parser.add_argument("--frozen-spec", type=Path, default=Path("./brace_v4_exp/results/frozen_v4_spec.json"))
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()

    if args.action == "aggregate":
        aggregate_b_zeroscreen(args.out_root, args.results_dir)
        return

    sval_ref = json.loads(args.frozen_spec.read_text(encoding="utf-8"))["selected_components"]
    assets = default_assets()
    for ds in args.datasets:
        for seed in args.seeds:
            run_one_split(
                ds,
                seed,
                args.views_root,
                args.b_root,
                args.ro_cache_root,
                args.rw_cache_root,
                args.out_root,
                sval_ref,
                assets,
                chunk_size=args.chunk_size,
            )
        aggregate_b_zeroscreen(args.out_root, args.results_dir)


if __name__ == "__main__":
    main()
