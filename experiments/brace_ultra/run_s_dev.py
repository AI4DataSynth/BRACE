"""Phase 2: Protocol S Development Cross-Fitting & Unified Architecture Selection (ZERO TEST LABELS!).

HARD SAFETY BOUNDARY:
- Test node IDs and test labels are immediately stripped and overwritten with -1 upon loading.
- Evaluates unified component pools on Protocol S development cross-fitting (`seeds 0..2` across
  Amazon, YelpChi, T-Finance, and T-Social [200k stratified validation subsample as in gad_v3]).
- Reports both `train_val_2fold` (C0-aligned) and `train_only_on_val` (strict 0-val-label) dev scores
  to lock ONE unified `BRACE-Ultra` specification across all 4 datasets prior to any formal test run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metrics_v4 import find_threshold, score_all
from models_v4 import ComponentSpec, fit_oof_and_val, make_oof_folds
from solver_v4 import evaluate_s_dev_crossfit
from views_v4 import VIEW_NAMES

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
DEV_SEEDS = (0, 1, 2)
TSOCIAL_DEV_VAL_CAP = 200000


def dev_seeds_for(dataset: str) -> tuple[int, ...]:
    """Match gad_v3/runtime.py development_seeds ledger: (0, 1, 2) on small graphs, (0,) on T-Social."""
    return (0,) if dataset == "tsocial" else (0, 1, 2)


def default_assets() -> dict:
    return {
        "shared_dir": Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets")),
        "limix_repo": Path("./shared_tfm_assets/LimiX"),
        "ckpt_limix": Path("./shared_tfm_assets/weights/LimiX-16M.ckpt"),
        "limix_config": Path("./shared_tfm_assets/LimiX/config/cls_default_noretrieval.json"),
        "ckpt_v2": Path("./financial_graph_prevalidation_20260919/staging_partB_20260924/weights/tabpfn-v2-classifier.ckpt"),
        "ckpt_v25": Path("./followup_20260928/new_tfm/weights/tabpfn_2_5/tabpfn-v2.5-classifier-v2.5_default.ckpt"),
        "device": "cuda",
        "cpu_threads": 8,
    }


def load_s_dev_split_strict(split_dir: Path, dataset: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ONLY train and val indices/labels for Protocol S dev; test indices and test labels are never retained."""
    path = Path(split_dir) / f"{dataset}.npz"
    with np.load(path, allow_pickle=False) as spz:
        train_ids = spz["train"].copy().astype(np.int64)
        val_ids = spz["val"].copy().astype(np.int64)
        label_arr = spz["label"]
        y_train = np.asarray(label_arr[train_ids], dtype=np.int64).copy()
        y_val_full = np.asarray(label_arr[val_ids], dtype=np.int64).copy()

    if dataset == "tsocial" and len(val_ids) > TSOCIAL_DEV_VAL_CAP:
        sub_pos, _ = train_test_split(
            np.arange(len(val_ids)),
            train_size=TSOCIAL_DEV_VAL_CAP,
            stratify=y_val_full,
            random_state=seed,
        )
        sub_pos = np.sort(sub_pos)
        val_ids = val_ids[sub_pos]
        y_val = y_val_full[sub_pos].copy()
    else:
        y_val = y_val_full

    if np.any(y_train < 0) or np.any(y_val < 0):
        raise RuntimeError("Invalid negative label in train or val")
    return train_ids, y_train, val_ids, y_val


def all_dev_components() -> list[ComponentSpec]:
    specs: list[ComponentSpec] = []
    # 1. Three TFM backbones across all 4 views (n_estimators=4 matches BRACE C0 and scales cleanly to 5.78M)
    for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M"):
        for v in VIEW_NAMES:
            specs.append(ComponentSpec(f"{fam}-{v}", fam, v, pacb=False, n_estimators=4))
    # 2. PACB variants on the 3 graph views (when pi_fit >= 0.08, automatically aliases unbagged!)
    for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M"):
        for v in ("rel_lowpass", "spec_wavelet", "joint_fusion"):
            specs.append(ComponentSpec(f"{fam}-PACB-{v}", fam, v, pacb=True, n_estimators=4))
    # 3. CPU Regularized Anchors (LR + ExtraTrees across all 4 views)
    for v in VIEW_NAMES:
        specs.append(ComponentSpec(f"LR-{v}", "LR", v, pacb=False))
    for v in VIEW_NAMES:
        specs.append(ComponentSpec(f"ET-{v}", "ET", v, pacb=False))
    return specs


def unified_candidate_pools() -> dict[str, list[str]]:
    """Candidate unified architectures (identical component list across ALL FOUR datasets)."""
    tfm_all12 = [f"{fam}-{v}" for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M") for v in VIEW_NAMES]
    tfm_graph9 = [f"{fam}-{v}" for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M") for v in ("rel_lowpass", "spec_wavelet", "joint_fusion")]
    tfm_pacb_graph9 = [f"{fam}-PACB-{v}" for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M") for v in ("rel_lowpass", "spec_wavelet", "joint_fusion")]
    lr4 = [f"LR-{v}" for v in VIEW_NAMES]
    et4 = [f"ET-{v}" for v in VIEW_NAMES]

    return {
        # Single-TFM ablations on the new multi-scale view bank
        "Abl_TabPFNv2_Only": [f"TabPFNv2-{v}" for v in VIEW_NAMES] + lr4,
        "Abl_TabPFNv25_Only": [f"TabPFNv25-{v}" for v in VIEW_NAMES] + lr4,
        "Abl_LimiX16M_Only": [f"LimiX16M-{v}" for v in VIEW_NAMES] + lr4,
        # Candidate Unified Cross-Foundation Pools
        "U1_Full20_Std": tfm_all12 + lr4 + et4,
        "U2_Full16_NoET": tfm_all12 + lr4,
        "U3_Smart16_FastEgo_Std": ["TabPFNv25-ego", *tfm_graph9, *lr4, "ET-rel_lowpass", "ET-spec_wavelet"],
        "U4_Smart16_FastEgo_PACB": ["TabPFNv25-ego", *tfm_pacb_graph9, *lr4, "ET-rel_lowpass", "ET-spec_wavelet"],
        "U5_Hybrid19_StdPlusPACBJoint": [
            "TabPFNv25-ego",
            *tfm_graph9,
            "TabPFNv2-PACB-joint_fusion",
            "TabPFNv25-PACB-joint_fusion",
            "LimiX16M-PACB-joint_fusion",
            *lr4,
            "ET-rel_lowpass",
            "ET-spec_wavelet",
        ],
        "U6_Core12_Fast": [
            "TabPFNv25-ego",
            "TabPFNv2-rel_lowpass", "TabPFNv25-rel_lowpass", "LimiX16M-rel_lowpass",
            "TabPFNv2-spec_wavelet", "TabPFNv25-spec_wavelet", "LimiX16M-spec_wavelet",
            "TabPFNv2-joint_fusion", "TabPFNv25-joint_fusion", "LimiX16M-joint_fusion",
            "LR-ego", "LR-joint_fusion",
        ],
        "U7_Core12_PACB": [
            "TabPFNv25-ego",
            "TabPFNv2-PACB-rel_lowpass", "TabPFNv25-PACB-rel_lowpass", "LimiX16M-PACB-rel_lowpass",
            "TabPFNv2-PACB-spec_wavelet", "TabPFNv25-PACB-spec_wavelet", "LimiX16M-PACB-spec_wavelet",
            "TabPFNv2-PACB-joint_fusion", "TabPFNv25-PACB-joint_fusion", "LimiX16M-PACB-joint_fusion",
            "LR-ego", "LR-joint_fusion",
        ],
        "U8_Full18_Std": tfm_all12 + lr4 + ["ET-rel_lowpass", "ET-spec_wavelet"],
        "U9_Lean14_Std": [
            "TabPFNv25-ego", "LimiX16M-ego",
            "TabPFNv2-rel_lowpass", "LimiX16M-rel_lowpass",
            "TabPFNv2-spec_wavelet", "TabPFNv25-spec_wavelet", "LimiX16M-spec_wavelet",
            "TabPFNv2-joint_fusion", "TabPFNv25-joint_fusion", "LimiX16M-joint_fusion",
            *lr4,
        ],
        "CF_TFM12_Pure": tfm_all12,
        "CF_TFM10_BRACE_Ultra": ["TabPFNv2-ego", *tfm_graph9],
    }


def run_dataset_dev(
    dataset: str,
    seeds: list[int],
    views_root: Path,
    split_dir: Path,
    cache_root: Path,
    assets: dict,
    chunk_size: int = 2048,
) -> None:
    vdir = views_root / dataset
    views = {v: np.load(vdir / f"{v}.npy", mmap_mode="r") for v in VIEW_NAMES}
    bounds_npz = np.load(vdir / "bounds.npz")
    bounds = {v: (bounds_npz[f"{v}_min"], bounds_npz[f"{v}_max"]) for v in VIEW_NAMES}
    specs = all_dev_components()
    spec_by_name = {s.name: s for s in specs}

    for seed in seeds:
        train_ids, y_train, val_ids, y_val = load_s_dev_split_strict(split_dir, dataset, seed)
        pi_fit = float(y_train.mean())
        s_dir = cache_root / dataset / f"seed{seed}"
        s_dir.mkdir(parents=True, exist_ok=True)

        for spec in specs:
            out_npz = s_dir / f"{spec.name}.npz"
            out_json = s_dir / f"{spec.name}.json"
            if out_npz.is_file() and out_json.is_file():
                continue

            # When BOTH full pi_fit >= 0.08 AND all 5 OOF fit folds >= 0.08, PACB is mathematically identical to unbagged!
            folds_ok = all(float(y_train[fp].mean()) >= 0.08 for fp, _ in make_oof_folds(y_train, seed))
            if spec.pacb and pi_fit >= 0.08 and folds_ok:
                base_name = spec.name.replace("-PACB-", "-")
                base_npz = s_dir / f"{base_name}.npz"
                base_json = s_dir / f"{base_name}.json"
                if base_npz.is_file() and base_json.is_file():
                    with np.load(base_npz) as bz:
                        np.savez_compressed(out_npz, oof=bz["oof"], val=bz["val"], train_ids=bz["train_ids"], val_ids=bz["val_ids"])
                    bmeta = json.loads(base_json.read_text(encoding="utf-8"))
                    bmeta.update({"component": spec.name, "pacb": True, "aliased_from": base_name, "pi_fit": pi_fit})
                    out_json.write_text(json.dumps(bmeta, indent=2) + "\n", encoding="utf-8", newline="\n")
                    continue

            # Note: In 5-fold OOF, each fold holds out 20% stratified, so fold pi_fit == full pi_fit up to +-1 row.
            # On Amazon S (8/86 = 0.093 > 0.08) and YelpChi S (67/459 = 0.146 > 0.08), every 4/5 fold also has >= 0.08!
            arrays, meta = fit_oof_and_val(
                spec,
                views[spec.view],
                train_ids,
                y_train,
                val_ids,
                seed,
                assets,
                view_bounds=bounds[spec.view],
                chunk_size=chunk_size,
            )
            th = find_threshold(y_train, arrays["oof"][:, 1])
            val_m = score_all(y_val, arrays["val"][:, 1], th, val_ids)
            meta["pi_fit"] = round(pi_fit, 6)
            meta["val_single_metrics"] = val_m
            np.savez_compressed(out_npz, oof=arrays["oof"], val=arrays["val"], train_ids=train_ids, val_ids=val_ids)
            out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
            print(json.dumps({
                "dev_comp": f"{dataset}/s{seed}/{spec.name}",
                "auroc": round(val_m["auroc"] * 100, 2),
                "auprc": round(val_m["auprc"] * 100, 2),
                "mf1": round(val_m["macro_f1"] * 100, 2),
                "sec": meta["total_seconds"],
            }), flush=True)


def summarize_dev(views_root: Path, split_dir: Path, cache_root: Path, out_json: Path) -> None:
    pools = unified_candidate_pools()
    per_ds_seed = {p: {ds: {} for ds in DATASETS} for p in pools}
    single_comp_summary = {ds: {} for ds in DATASETS}

    for ds in DATASETS:
        comp_metrics_by_seed: dict[str, list[dict]] = {}
        ds_seeds = dev_seeds_for(ds)
        for seed in ds_seeds:
            train_ids, y_train, val_ids, y_val = load_s_dev_split_strict(split_dir, ds, seed)
            s_dir = cache_root / ds / f"seed{seed}"
            loaded_oof = {}
            loaded_val = {}
            for spec in all_dev_components():
                with np.load(s_dir / f"{spec.name}.npz") as z:
                    np.testing.assert_array_equal(z["train_ids"], train_ids)
                    np.testing.assert_array_equal(z["val_ids"], val_ids)
                    loaded_oof[spec.name] = z["oof"]
                    loaded_val[spec.name] = z["val"]
                meta = json.loads((s_dir / f"{spec.name}.json").read_text(encoding="utf-8"))
                comp_metrics_by_seed.setdefault(spec.name, []).append(meta["val_single_metrics"])

            for pname, cnames in pools.items():
                oof_stack = np.stack([loaded_oof[c] for c in cnames])
                val_stack = np.stack([loaded_val[c] for c in cnames])
                ev = evaluate_s_dev_crossfit(oof_stack, val_stack, y_train, y_val, cnames, seed, val_ids)
                per_ds_seed[pname][ds][f"seed{seed}"] = ev

        for cname, mlist in comp_metrics_by_seed.items():
            single_comp_summary[ds][cname] = {
                k: round(float(np.mean([m[k] for m in mlist])) * 100.0, 3)
                for k in ("auroc", "auprc", "macro_f1", "rec_at_k")
            }

    # Aggregate equal-weight across all 4 datasets
    leaderboard = {}
    for pname in pools:
        ds_tv = {}
        ds_to = {}
        max_kkt = 0.0
        max_bcts = 0.0
        for ds in DATASETS:
            ds_seeds = dev_seeds_for(ds)
            tv_runs = [per_ds_seed[pname][ds][f"seed{s}"]["train_val_2fold"] for s in ds_seeds]
            to_runs = [per_ds_seed[pname][ds][f"seed{s}"]["train_only_on_val"] for s in ds_seeds]
            for s in ds_seeds:
                max_kkt = max(max_kkt, per_ds_seed[pname][ds][f"seed{s}"]["max_kkt_residual"])
                max_bcts = max(max_bcts, per_ds_seed[pname][ds][f"seed{s}"]["max_bcts_grad"])
            ds_tv[ds] = {
                "dev_score": float(np.mean([r["dev_score"] for r in tv_runs])),
                "composite_3": float(np.mean([r["composite_3"] for r in tv_runs])),
                "auroc": float(np.mean([r["metrics"]["auroc"] for r in tv_runs])),
                "auprc": float(np.mean([r["metrics"]["auprc"] for r in tv_runs])),
                "macro_f1": float(np.mean([r["metrics"]["macro_f1"] for r in tv_runs])),
            }
            ds_to[ds] = {
                "dev_score": float(np.mean([r["dev_score"] for r in to_runs])),
                "composite_3": float(np.mean([r["composite_3"] for r in to_runs])),
                "auroc": float(np.mean([r["metrics"]["auroc"] for r in to_runs])),
                "auprc": float(np.mean([r["metrics"]["auprc"] for r in to_runs])),
                "macro_f1": float(np.mean([r["metrics"]["macro_f1"] for r in to_runs])),
            }
        leaderboard[pname] = {
            "n_components": len(pools[pname]),
            "components": pools[pname],
            "mean_4ds_train_val_dev_score": float(np.mean([ds_tv[d]["dev_score"] for d in DATASETS])),
            "mean_4ds_train_val_comp3": float(np.mean([ds_tv[d]["composite_3"] for d in DATASETS])),
            "mean_4ds_train_only_comp3": float(np.mean([ds_to[d]["composite_3"] for d in DATASETS])),
            "mean_4ds_dual_comp3": float(0.5 * (
                np.mean([ds_tv[d]["composite_3"] for d in DATASETS])
                + np.mean([ds_to[d]["composite_3"] for d in DATASETS])
            )),
            "by_dataset_train_val_2fold": ds_tv,
            "by_dataset_train_only": ds_to,
            "max_kkt_residual": max_kkt,
            "max_bcts_grad": max_bcts,
        }
        print(json.dumps({
            "pool": pname,
            "tv_dev_score": round(leaderboard[pname]["mean_4ds_train_val_dev_score"] * 100, 3),
            "tv_comp3": round(leaderboard[pname]["mean_4ds_train_val_comp3"] * 100, 3),
            "to_comp3": round(leaderboard[pname]["mean_4ds_train_only_comp3"] * 100, 3),
            "dual_comp3": round(leaderboard[pname]["mean_4ds_dual_comp3"] * 100, 3),
        }), flush=True)

    result = {
        "protocol": "S_development_only",
        "test_labels_used": False,
        "seeds_by_dataset": {ds: list(dev_seeds_for(ds)) for ds in DATASETS},
        "tsocial_val_cap": TSOCIAL_DEV_VAL_CAP,
        "single_components_pct": single_comp_summary,
        "leaderboard": leaderboard,
        "details": per_ds_seed,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEV_SEEDS))
    parser.add_argument("--views-root", type=Path, default=Path("./brace_v4_exp/views"))
    parser.add_argument("--split-dir", type=Path, default=Path("./shared_tfm_assets/pinned_splits"))
    parser.add_argument("--cache-root", type=Path, default=Path("./brace_v4_exp/dev_cache/S"))
    parser.add_argument("--out-json", type=Path, default=Path("./brace_v4_exp/results/s_dev_screening.json"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()

    if args.action == "run":
        assets = default_assets()
        for ds in args.datasets:
            run_dataset_dev(ds, args.seeds, args.views_root, args.split_dir, args.cache_root, assets, args.chunk_size)
    else:
        summarize_dev(args.views_root, args.split_dir, args.cache_root, args.out_json)


if __name__ == "__main__":
    main()
