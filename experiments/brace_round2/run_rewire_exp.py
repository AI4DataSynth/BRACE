"""Experiment 2 (Round-2 Issue 2): Controlled Within-Dataset Edge-Rewiring Perturbation Experiment.

Holds dataset, node attributes X, node labels Y, train/val/test masks, Stage-1 component pool
(`BRACE_Ultra_12TFM`: symmetric 3 backbones x 4 views, zero screening), and Stage-2 protocol FIXED,
while progressively rewiring a fraction rho in {0.00, 0.25, 0.50, 0.75, 1.00} of edges in every relation.

Tracks three diagnostic quantities across rho (mean +- sample std across splits):
  1. KKT graph-view weight: sum_{m: view(m) != ego} w_m (in %);
  2. Test predictive performance: AUPRC and Macro-F1 (plus AUROC and Rec@K);
  3. Paired gain over graph-free baseline: Delta = Score(BRACE_Ultra_12TFM) - Score(Ego_3TFM),
     contrasted against un-gated single-flattened-view `JointFusion_3TFM` (no separate `ego` view).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = Path("./brace_v4_exp")
LOCAL_V4_DIR = (THIS_DIR.parent / "brace_ultra") if (THIS_DIR.parent / "brace_ultra").is_dir() else (THIS_DIR.parent / "brace_v4_exp")
for cand in (THIS_DIR, V4_DIR if V4_DIR.is_dir() else LOCAL_V4_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from metrics_v4 import score_all, summarize_seeds
from models_v4 import compute_view_bounds
from rewire_graph import rewire_relations
from run_b_zeroscreen import (
    TFM_FAMILIES,
    ensure_component_ro_rw,
    graph_weight_share,
    load_b_split,
    sha256_file,
    view_weight_shares,
)
from run_s_dev import all_dev_components, default_assets
from solver_v4 import predict_from_fit, solve_weights_and_bcts
from views_v4 import VIEW_NAMES, build_v4_views, load_unlabeled_graph

DEFAULT_RHO_GRID = (0.00, 0.25, 0.50, 0.75, 1.00)


def rho_tag(rho: float) -> str:
    return f"rho{int(round(rho * 100.0)):03d}"


def ensure_rewired_views(
    dataset: str,
    rho: float,
    clean_views_root: Path,
    b_root: Path,
    rewire_views_root: Path,
) -> Path:
    """Return path to label-free 4-view directory for `(dataset, rho)`."""
    if rho == 0.0:
        return clean_views_root / dataset

    target_dir = rewire_views_root / f"{dataset}_{rho_tag(rho)}"
    meta_path = target_dir / "metadata.json"
    bounds_path = target_dir / "bounds.npz"
    if meta_path.is_file() and bounds_path.is_file() and all((target_dir / f"{v}.npy").is_file() for v in VIEW_NAMES):
        return target_dir

    t0 = time.perf_counter()
    feat, rels, src_meta = load_unlabeled_graph("B", dataset, b_root)
    rew_rels, rew_meta = rewire_relations(rels, dataset=dataset, rho=rho)
    del rels
    gc.collect()

    built = build_v4_views(
        feat,
        rew_rels,
        output_dir=target_dir,
        homo_collapse=False,
        lap_k=16,
        use_gpu_spmv=True,
    )
    # Verify exact invariance of `ego` view against clean `ego`
    clean_ego = np.load(clean_views_root / dataset / "ego.npy", mmap_mode="r")
    if not np.array_equal(built["ego"], clean_ego):
        raise RuntimeError(f"Rewired ego view differs from clean ego view on {dataset} {rho}")

    del feat, rew_rels
    for v in VIEW_NAMES:
        del built[v]
    gc.collect()

    bounds = {}
    for vname in VIEW_NAMES:
        arr = np.load(target_dir / f"{vname}.npy", mmap_mode="r")
        d_min, d_max = compute_view_bounds(arr)
        bounds[f"{vname}_min"] = d_min
        bounds[f"{vname}_max"] = d_max
    np.savez(bounds_path, **bounds)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({
        "dataset": dataset,
        "rho": float(rho),
        "rewire_relations": rew_meta,
        "source": src_meta,
        "ego_identical_to_clean": True,
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
    })
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "built_rewired_views": f"{dataset}/{rho_tag(rho)}",
        "overlap_pct": {k: v["empirical_overlap_pct"] for k, v in rew_meta.items()},
        "sec": meta["total_wall_seconds"],
    }), flush=True)
    return target_dir


def run_one_rewire_case(
    dataset: str,
    rho: float,
    seed: int,
    clean_views_root: Path,
    rewire_views_root: Path,
    b_root: Path,
    ro_clean_cache_root: Path,
    rw_clean_cache_root: Path,
    rewire_cache_root: Path,
    out_root: Path,
    assets: dict,
    chunk_size: int = 2048,
) -> dict:
    rtag = rho_tag(rho)
    out_dir = out_root / dataset / rtag / f"seed{seed}"
    rec_path = out_dir / "record.json"
    if rec_path.is_file() and (out_dir / "predictions.npz").is_file():
        print(json.dumps({"skip_completed_rewire": f"{dataset}/{rtag}/seed{seed}"}), flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    vdir = ensure_rewired_views(dataset, rho, clean_views_root, b_root, rewire_views_root)
    views = {v: np.load(vdir / f"{v}.npy", mmap_mode="r") for v in VIEW_NAMES}
    b_npz = np.load(vdir / "bounds.npz")
    bounds = {v: (b_npz[f"{v}_min"], b_npz[f"{v}_max"]) for v in VIEW_NAMES}

    split = load_b_split(dataset, seed, b_root)
    y_train = split["labels"][split["train"]]
    y_val = split["labels"][split["val"]]
    y_test = split["labels"][split["test"]]

    all_specs = {s.name: s for s in all_dev_components()}
    ego_names = [f"{fam}-ego" for fam in TFM_FAMILIES]
    graph_names = [f"{fam}-{v}" for fam in TFM_FAMILIES for v in ("rel_lowpass", "spec_wavelet", "joint_fusion")]
    tfm12 = [f"{fam}-{v}" for fam in TFM_FAMILIES for v in VIEW_NAMES]
    joint3 = [f"{fam}-joint_fusion" for fam in TFM_FAMILIES]

    ro_clean_dir = ro_clean_cache_root / dataset / f"seed{seed}"
    rw_clean_dir = rw_clean_cache_root / dataset / f"seed{seed}"
    cur_cache_dir = rw_clean_dir if rho == 0.0 else (rewire_cache_root / dataset / rtag / f"seed{seed}")

    comp_data: dict[str, dict[str, np.ndarray]] = {}
    # 1. `ego` views are invariant to edge rewiring -> always reuse clean ego posteriors (with `test`)!
    for cname in ego_names:
        data, _ = ensure_component_ro_rw(
            all_specs[cname],
            views,
            bounds,
            split,
            seed,
            ro_clean_dir,
            rw_clean_dir,
            assets,
            chunk_size=4096,
            also_test=True,
        )
        comp_data[cname] = data

    # 2. Graph views: at rho == 0.0 load full clean cache; at rho > 0.0 fit oof+val first, then active-support test!
    for cname in graph_names:
        data, _ = ensure_component_ro_rw(
            all_specs[cname],
            views,
            bounds,
            split,
            seed,
            ro_clean_dir if rho == 0.0 else None,
            cur_cache_dir,
            assets,
            chunk_size=chunk_size,
            also_test=(rho == 0.0),
        )
        comp_data[cname] = data

    arm_defs = {
        "BRACE_Ultra_12TFM": tfm12,
        "Ego_3TFM": ego_names,
        "JointFusion_3TFM": joint3,
        "Single_LimiX_Joint": ["LimiX16M-joint_fusion"],
    }

    fitted_arms: dict[str, tuple[list[str], dict]] = {}
    active_test_needed: set[str] = set()
    for arm_name, comps in arm_defs.items():
        oof_stack = np.stack([comp_data[c]["oof"] for c in comps])
        val_stack = np.stack([comp_data[c]["val"] for c in comps])
        is_single = len(comps) == 1
        st_to = solve_weights_and_bcts(oof_stack, y_train, comps, val=None, y_val=None, uniform_weights=is_single)
        st_tv = solve_weights_and_bcts(oof_stack, y_train, comps, val=val_stack, y_val=y_val, uniform_weights=is_single)
        fitted_arms[f"{arm_name}__TrainOnly"] = (comps, st_to)
        fitted_arms[f"{arm_name}__TrainVal"] = (comps, st_tv)
        active_test_needed.update(st_to["active_components"])
        active_test_needed.update(st_tv["active_components"])

    # Materialize `test` ONLY for active components not yet cached
    for cname in sorted(active_test_needed):
        if "test" not in comp_data[cname]:
            data, _ = ensure_component_ro_rw(
                all_specs[cname],
                views,
                bounds,
                split,
                seed,
                ro_clean_dir if rho == 0.0 else None,
                cur_cache_dir,
                assets,
                chunk_size=chunk_size,
                also_test=True,
            )
            comp_data[cname] = data

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_arrays: dict[str, np.ndarray] = {
        "train_ids": split["train"],
        "val_ids": split["val"],
        "test_ids": split["test"],
    }
    arm_records: dict[str, dict] = {}
    for arm_key, (comps, st) in fitted_arms.items():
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
        "experiment": "edge_rewire",
        "host": socket.gethostname(),
        "gpu_name": gpu_name,
        "protocol": "B",
        "dataset": dataset,
        "rho": float(rho),
        "rho_tag": rtag,
        "seed": seed,
        "source_sha256": split["source_sha256"],
        "predictions_sha256": pred_sha,
        "seconds": round(time.perf_counter() - t_start, 3),
        "arms": arm_records,
    }
    tmp_rec = out_dir / "record.json.tmp"
    tmp_rec.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_rec.replace(rec_path)

    u_to = arm_records["BRACE_Ultra_12TFM__TrainOnly"]
    e_to = arm_records["Ego_3TFM__TrainOnly"]
    j_to = arm_records["JointFusion_3TFM__TrainOnly"]
    print(json.dumps({
        "DONE_REWIRE": f"{dataset}/{rtag}/seed{seed}",
        "TO_graph_wt_pct": round(u_to["graph_weight_share"] * 100, 1),
        "TO_ultra_auprc": round(u_to["test"]["auprc"] * 100, 2),
        "TO_ego_auprc": round(e_to["test"]["auprc"] * 100, 2),
        "TO_joint_auprc": round(j_to["test"]["auprc"] * 100, 2),
        "sec": record["seconds"],
    }), flush=True)
    return record


def aggregate_rewire(out_root: Path, results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_root.glob("*/*/seed*/record.json"))]
    by_cell: dict[tuple[str, float], list[dict]] = {}
    max_kkt = 0.0
    max_bcts = 0.0

    for rec in records:
        key = (rec["dataset"], float(rec["rho"]))
        by_cell.setdefault(key, []).append(rec)
        for arm_rec in rec["arms"].values():
            max_kkt = max(max_kkt, float(arm_rec["certificate"]["max_kkt_residual"]))
            max_bcts = max(max_bcts, float(arm_rec["bcts"]["grad"]))

    curves: dict[str, dict] = {}
    csv_rows: list[dict] = []

    for (ds, rho), rlist in sorted(by_cell.items(), key=lambda x: (x[0][0], x[0][1])):
        rlist = sorted(rlist, key=lambda r: int(r["seed"]))
        r_key = f"{rho:.2f}"
        curves.setdefault(ds, {})[r_key] = {"rho": rho, "n_seeds": len(rlist), "modes": {}}

        for mode in ("TrainOnly", "TrainVal"):
            u_key = f"BRACE_Ultra_12TFM__{mode}"
            e_key = f"Ego_3TFM__{mode}"
            j_key = f"JointFusion_3TFM__{mode}"
            s_key = f"Single_LimiX_Joint__{mode}"

            u_stats = summarize_seeds([r["arms"][u_key]["test"] for r in rlist])
            e_stats = summarize_seeds([r["arms"][e_key]["test"] for r in rlist])
            j_stats = summarize_seeds([r["arms"][j_key]["test"] for r in rlist])
            s_stats = summarize_seeds([r["arms"][s_key]["test"] for r in rlist])

            gw = np.asarray([float(r["arms"][u_key]["graph_weight_share"]) * 100.0 for r in rlist], dtype=np.float64)
            vw = {
                v: round(float(np.mean([r["arms"][u_key]["view_weight_shares"][v] * 100.0 for r in rlist])), 2)
                for v in VIEW_NAMES
            }

            d_auprc_u = np.asarray(
                [(r["arms"][u_key]["test"]["auprc"] - r["arms"][e_key]["test"]["auprc"]) * 100.0 for r in rlist],
                dtype=np.float64,
            )
            d_mf1_u = np.asarray(
                [(r["arms"][u_key]["test"]["macro_f1"] - r["arms"][e_key]["test"]["macro_f1"]) * 100.0 for r in rlist],
                dtype=np.float64,
            )
            d_auprc_j = np.asarray(
                [(r["arms"][j_key]["test"]["auprc"] - r["arms"][e_key]["test"]["auprc"]) * 100.0 for r in rlist],
                dtype=np.float64,
            )
            d_mf1_j = np.asarray(
                [(r["arms"][j_key]["test"]["macro_f1"] - r["arms"][e_key]["test"]["macro_f1"]) * 100.0 for r in rlist],
                dtype=np.float64,
            )

            mode_summary = {
                "graph_wt_mean_pct": round(float(np.mean(gw)), 2),
                "graph_wt_sd1_pct": round(float(np.std(gw, ddof=1)) if len(gw) > 1 else 0.0, 2),
                "view_wt_mean_pct": vw,
                "ultra_12tfm": u_stats,
                "ego_3tfm": e_stats,
                "joint_3tfm": j_stats,
                "single_limix_joint": s_stats,
                "delta_ultra_minus_ego_auprc_mean_pct": round(float(np.mean(d_auprc_u)), 2),
                "delta_ultra_minus_ego_auprc_sd1_pct": round(float(np.std(d_auprc_u, ddof=1)) if len(d_auprc_u) > 1 else 0.0, 2),
                "delta_ultra_minus_ego_mf1_mean_pct": round(float(np.mean(d_mf1_u)), 2),
                "delta_ultra_minus_ego_mf1_sd1_pct": round(float(np.std(d_mf1_u, ddof=1)) if len(d_mf1_u) > 1 else 0.0, 2),
                "delta_joint_minus_ego_auprc_mean_pct": round(float(np.mean(d_auprc_j)), 2),
                "delta_joint_minus_ego_auprc_sd1_pct": round(float(np.std(d_auprc_j, ddof=1)) if len(d_auprc_j) > 1 else 0.0, 2),
                "delta_joint_minus_ego_mf1_mean_pct": round(float(np.mean(d_mf1_j)), 2),
                "delta_joint_minus_ego_mf1_sd1_pct": round(float(np.std(d_mf1_j, ddof=1)) if len(d_mf1_j) > 1 else 0.0, 2),
            }
            curves[ds][r_key]["modes"][mode] = mode_summary

            csv_rows.append({
                "dataset": ds,
                "rho_pct": int(round(rho * 100)),
                "mode": mode,
                "n_seeds": len(rlist),
                "graph_wt_mean_pct": mode_summary["graph_wt_mean_pct"],
                "graph_wt_sd1_pct": mode_summary["graph_wt_sd1_pct"],
                "ultra_auprc_pct": u_stats["auprc"]["mean_pct"],
                "ultra_auprc_sd1": u_stats["auprc"]["std_ddof1_pct"],
                "ego_auprc_pct": e_stats["auprc"]["mean_pct"],
                "joint_auprc_pct": j_stats["auprc"]["mean_pct"],
                "delta_ultra_ego_auprc_pct": mode_summary["delta_ultra_minus_ego_auprc_mean_pct"],
                "delta_joint_ego_auprc_pct": mode_summary["delta_joint_minus_ego_auprc_mean_pct"],
                "ultra_mf1_pct": u_stats["macro_f1"]["mean_pct"],
                "ego_mf1_pct": e_stats["macro_f1"]["mean_pct"],
                "joint_mf1_pct": j_stats["macro_f1"]["mean_pct"],
                "delta_ultra_ego_mf1_pct": mode_summary["delta_ultra_minus_ego_mf1_mean_pct"],
                "delta_joint_ego_mf1_pct": mode_summary["delta_joint_minus_ego_mf1_mean_pct"],
            })

    summary = {
        "total_records": len(records),
        "max_kkt_residual": max_kkt,
        "max_bcts_grad": max_bcts,
        "curves": curves,
    }
    out_json = results_dir / "rewire_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    out_csv = results_dir / "rewire_summary.csv"
    if csv_rows:
        with out_csv.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print(json.dumps({"saved_rewire_summary": str(out_json), "rows": len(csv_rows)}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "aggregate"))
    parser.add_argument("--datasets", nargs="+", default=["tfinance", "yelp", "amazon"])
    parser.add_argument("--rhos", type=float, nargs="+", default=list(DEFAULT_RHO_GRID))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--clean-views-root", type=Path, default=Path("./brace_v4_exp/views"))
    parser.add_argument("--rewire-views-root", type=Path, default=Path("./brace_round2_exp/views_rewire"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--ro-clean-cache-root", type=Path, default=Path("./brace_v4_exp/formal_cache/B"))
    parser.add_argument("--rw-clean-cache-root", type=Path, default=Path("./brace_round2_exp/cache_B"))
    parser.add_argument("--rewire-cache-root", type=Path, default=Path("./brace_round2_exp/cache_rewire"))
    parser.add_argument("--out-root", type=Path, default=Path("./brace_round2_exp/runs_rewire"))
    parser.add_argument("--results-dir", type=Path, default=Path("./brace_round2_exp/results"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()

    if args.action == "aggregate":
        aggregate_rewire(args.out_root, args.results_dir)
        return

    assets = default_assets()
    for ds in args.datasets:
        for rho in args.rhos:
            for seed in args.seeds:
                run_one_rewire_case(
                    ds,
                    rho,
                    seed,
                    args.clean_views_root,
                    args.rewire_views_root,
                    args.b_root,
                    args.ro_clean_cache_root,
                    args.rw_clean_cache_root,
                    args.rewire_cache_root,
                    args.out_root,
                    assets,
                    chunk_size=args.chunk_size,
                )
        aggregate_rewire(args.out_root, args.results_dir)


if __name__ == "__main__":
    main()
