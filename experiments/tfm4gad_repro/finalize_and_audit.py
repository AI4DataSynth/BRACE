import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from dgl.data.utils import load_graphs
import dgl
import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import tabpfn
import torch

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
PUBLIC_GAD = Path("./public_gad/data")
WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
RESULTS_DIR = WORK_DIR / "results"
PREDS_B_DIR = WORK_DIR / "preds_B"
PREDS_S_DIR = WORK_DIR / "preds_S"

sys.path.insert(0, str(SHARED / "experiments_gad"))
from metrics import find_threshold

PUBLISHED_TFM4GAD_TABLE2 = {
    "amazon": {
        "LimiX-2M": {"AUROC": (95.65, 1.25), "AUPRC": (83.67, 5.19)},
        "LimiX-16M": {"AUROC": (96.14, 1.02), "AUPRC": (85.50, 4.24)},
        "TabPFNv2": {"AUROC": (95.94, 1.03), "AUPRC": (86.76, 1.91)},
        "TabPFNv2.5": {"AUROC": (96.12, 0.99), "AUPRC": (87.28, 1.61)},
    },
    "yelp": {
        "LimiX-2M": {"AUROC": (70.83, 4.36), "AUPRC": (31.96, 4.88)},
        "LimiX-16M": {"AUROC": (70.54, 4.93), "AUPRC": (31.57, 5.16)},
        "TabPFNv2": {"AUROC": (70.91, 4.92), "AUPRC": (30.72, 4.89)},
        "TabPFNv2.5": {"AUROC": (71.64, 3.62), "AUPRC": (31.69, 4.13)},
    },
    "tfinance": {
        "LimiX-2M": {"AUROC": (95.69, 0.40), "AUPRC": (83.49, 2.66)},
        "LimiX-16M": {"AUROC": (96.01, 0.40), "AUPRC": (84.92, 1.63)},
        "TabPFNv2": {"AUROC": (95.38, 0.66), "AUPRC": (82.75, 2.75)},
        "TabPFNv2.5": {"AUROC": (94.52, 1.04), "AUPRC": (79.55, 3.37)},
    },
    "tsocial": {
        "LimiX-2M": {"AUROC": (96.44, 1.01), "AUPRC": (83.26, 4.33)},
        "LimiX-16M": {"AUROC": (96.98, 0.63), "AUPRC": (87.01, 2.18)},
        "TabPFNv2": {"AUROC": (96.93, 0.60), "AUPRC": (86.14, 3.08)},
        "TabPFNv2.5": {"AUROC": (97.16, 0.56), "AUPRC": (87.19, 2.48)},
    },
}

BRACE_PROTOCOL_B_REF = {
    "amazon": {
        "AUROC": {"mean": 96.583448, "std_ddof0": 0.872649, "std_ddof1": 0.919854},
        "AUPRC": {"mean": 87.928399, "std_ddof0": 2.172103, "std_ddof1": 2.289599},
        "MacroF1_val_opt": {"mean": 88.821356, "std_ddof0": 2.563156, "std_ddof1": 2.701800},
        "RecK_brace": {"mean": 81.254802, "std_ddof0": 2.794230, "std_ddof1": 2.945375},
    },
    "yelp": {
        "AUROC": {"mean": 79.340666, "std_ddof0": 1.408088, "std_ddof1": 1.484254},
        "AUPRC": {"mean": 42.540439, "std_ddof0": 3.695064, "std_ddof1": 3.894937},
        "MacroF1_val_opt": {"mean": 65.506278, "std_ddof0": 2.187941, "std_ddof1": 2.306291},
        "RecK_brace": {"mean": 43.545276, "std_ddof0": 3.063253, "std_ddof1": 3.228948},
    },
    "tfinance": {
        "AUROC": {"mean": 94.856480, "std_ddof0": 0.714052, "std_ddof1": 0.752676},
        "AUPRC": {"mean": 80.657418, "std_ddof0": 1.686554, "std_ddof1": 1.777782},
        "MacroF1_val_opt": {"mean": 82.192719, "std_ddof0": 3.152483, "std_ddof1": 3.323007},
        "RecK_brace": {"mean": 73.993193, "std_ddof0": 2.081650, "std_ddof1": 2.194250},
    },
    "tsocial": {
        "AUROC": {"mean": 94.733047, "std_ddof0": 0.615827, "std_ddof1": 0.649139},
        "AUPRC": {"mean": 54.153187, "std_ddof0": 6.937929, "std_ddof1": 7.313214},
        "MacroF1_val_opt": {"mean": 74.260557, "std_ddof0": 5.328151, "std_ddof1": 5.616361},
        "RecK_brace": {"mean": 58.509068, "std_ddof0": 3.321882, "std_ddof1": 3.501569},
    },
}

BRACE_PROTOCOL_S_REF = {
    "amazon": {
        "BRACE_TabPFNv2": {
            "AUROC": {"mean": 96.280437, "std_ddof0": 0.102901, "std_ddof1": 0.115047},
            "AUPRC": {"mean": 87.189224, "std_ddof0": 0.290869, "std_ddof1": 0.325202},
            "MacroF1_val_opt": {"mean": 90.925515, "std_ddof0": 0.668223, "std_ddof1": 0.747096},
        },
        "BRACE_LimiX16M": {
            "AUROC": {"mean": 88.995248, "std_ddof0": 0.522579, "std_ddof1": 0.584261},
            "AUPRC": {"mean": 51.058685, "std_ddof0": 0.850978, "std_ddof1": 0.951423},
            "MacroF1_val_opt": {"mean": 77.898725, "std_ddof0": 1.248260, "std_ddof1": 1.395597},
        },
    },
    "yelp": {
        "BRACE_TabPFNv2": {
            "AUROC": {"mean": 85.564347, "std_ddof0": 0.826825, "std_ddof1": 0.924419},
            "AUPRC": {"mean": 54.862740, "std_ddof0": 1.789390, "std_ddof1": 2.000598},
            "MacroF1_val_opt": {"mean": 72.320980, "std_ddof0": 0.718998, "std_ddof1": 0.803865},
        },
        "BRACE_LimiX16M": {
            "AUROC": {"mean": 89.053190, "std_ddof0": 0.611239, "std_ddof1": 0.683386},
            "AUPRC": {"mean": 65.860570, "std_ddof0": 1.000193, "std_ddof1": 1.118250},
            "MacroF1_val_opt": {"mean": 76.767295, "std_ddof0": 0.704697, "std_ddof1": 0.787876},
        },
    },
    "tfinance": {
        "BRACE_TabPFNv2": {
            "AUROC": {"mean": 95.508947, "std_ddof0": 0.080143, "std_ddof1": 0.089602},
            "AUPRC": {"mean": 82.587622, "std_ddof0": 0.351640, "std_ddof1": 0.393145},
            "MacroF1_val_opt": {"mean": 88.033330, "std_ddof0": 0.387434, "std_ddof1": 0.433164},
        },
        "BRACE_LimiX16M": {
            "AUROC": {"mean": 95.712207, "std_ddof0": 0.069232, "std_ddof1": 0.077404},
            "AUPRC": {"mean": 84.326988, "std_ddof0": 0.368178, "std_ddof1": 0.411635},
            "MacroF1_val_opt": {"mean": 89.674001, "std_ddof0": 0.304056, "std_ddof1": 0.339945},
        },
    },
    "tsocial": {
        "BRACE_TabPFNv2": {
            "AUROC": {"mean": 94.156804, "std_ddof0": 0.036703, "std_ddof1": 0.041035},
            "AUPRC": {"mean": 50.150761, "std_ddof0": 0.404275, "std_ddof1": 0.451994},
            "MacroF1_val_opt": {"mean": 77.762477, "std_ddof0": 0.139364, "std_ddof1": 0.155814},
        },
        "BRACE_LimiX16M": {
            "AUROC": {"mean": 94.277344, "std_ddof0": 0.122824, "std_ddof1": 0.137321},
            "AUPRC": {"mean": 50.924284, "std_ddof0": 1.150892, "std_ddof1": 1.286736},
            "MacroF1_val_opt": {"mean": 77.653609, "std_ddof0": 0.147710, "std_ddof1": 0.165145},
        },
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute_metrics_independent(y_val, p_val, y_test, p_test, test_idx):
    thr = find_threshold(y_val, p_val)
    k = int(np.sum(y_test == 1))
    auroc = float(roc_auc_score(y_test, p_test) * 100.0)
    auprc = float(average_precision_score(y_test, p_test) * 100.0)
    reck_tfm = float(np.sum(y_test[p_test.argsort()[-k:]]) / k * 100.0)
    order_b = np.lexsort((test_idx, -p_test))
    reck_br = float(np.count_nonzero(y_test[order_b[:k]] == 1) / k * 100.0)
    f1_05 = float(f1_score(y_test, (p_test > 0.5).astype(int), average="macro") * 100.0)
    f1_opt = float(f1_score(y_test, (p_test > thr).astype(int), average="macro") * 100.0)
    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "RecK_tfm4gad": reck_tfm,
        "RecK_brace": reck_br,
        "MacroF1_05": f1_05,
        "MacroF1_val_opt": f1_opt,
        "val_opt_thr": float(thr),
    }


def main():
    # Merge Protocol B partial JSONs
    b_cells = {}
    for fname in ["B_small3.json", "B_tsocial.json", "B_tsocial_rsvd_L.json"]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            b_cells.update(json.loads(fpath.read_text(encoding="utf-8")))

    # Merge Protocol S partial JSONs
    s_cells = {}
    for fname in ["S_small3.json", "S_tsocial.json"]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            s_cells.update(json.loads(fpath.read_text(encoding="utf-8")))

    # Independent second-path verification from saved .npz predictions + raw external masks/labels
    b_gt = {}
    for ds in ["amazon", "yelp", "tfinance", "tsocial"]:
        with np.load(WORK_DIR / "aug_B" / f"{ds}_labels_masks.npz", allow_pickle=False) as z:
            b_gt[ds] = (z["y"], z["val_masks"], z["test_masks"])

    b_max_fp32_diff = 0.0
    b_verified_splits = 0
    for cell_key, cell in b_cells.items():
        ds = cell["dataset"]
        bb = cell["backbone"]
        fv = cell["feat_variant"]
        suffix = "" if fv == "default" else f"_{fv}"
        y_all, vm, tem = b_gt[ds]
        for sp in cell["splits"]:
            col = sp["gadbench_col"]
            s_idx = sp["split_index"]
            pfile = PREDS_B_DIR / f"{bb}{suffix}" / f"{ds}_col{col}.npz"
            assert pfile.exists(), f"Missing prediction file {pfile}"
            with np.load(pfile, allow_pickle=False) as pz:
                va_i = np.flatnonzero(vm[:, s_idx])
                te_i = np.flatnonzero(tem[:, s_idx])
                assert np.array_equal(pz["val_idx"], va_i)
                assert np.array_equal(pz["test_idx"], te_i)
                rec = recompute_metrics_independent(y_all[va_i], pz["p_val"], y_all[te_i], pz["p_test"], te_i)
            for mk in ["AUROC", "AUPRC"]:
                diff = abs(rec[mk] - sp[mk])
                b_max_fp32_diff = max(b_max_fp32_diff, diff)
                assert diff < 0.05, f"Mismatch on {cell_key} col {col} {mk}: {diff}"
            b_verified_splits += 1

    s_max_fp32_diff = 0.0
    s_verified_runs = 0
    for cell_key, cell in s_cells.items():
        ds = cell["dataset"]
        bb = cell["backbone"]
        with np.load(SHARED / "pinned_splits" / f"{ds}.npz", allow_pickle=False) as sz:
            y_all = sz["label"].astype(int).ravel()
            va_i = sz["val"].astype(np.int64)
            te_i = sz["test"].astype(np.int64)
        for run in cell["runs"]:
            seed = run["seed"]
            bs = run.get("batch_size", cell["batch_size"])
            pfile = PREDS_S_DIR / bb / f"{ds}_seed{seed}_bs{bs}.npz"
            assert pfile.exists(), f"Missing S prediction file {pfile}"
            with np.load(pfile, allow_pickle=False) as pz:
                va_use = pz["val_idx"].astype(np.int64) if "val_idx" in pz.files else va_i
                rec = recompute_metrics_independent(y_all[va_use], pz["p_val"], y_all[te_i], pz["p_test"], te_i)
            for mk in ["AUROC", "AUPRC", "MacroF1_val_opt"]:
                diff = abs(rec[mk] - run[mk])
                s_max_fp32_diff = max(s_max_fp32_diff, diff)
                assert diff < 0.05, f"Mismatch on S {cell_key} seed {seed} {mk}: {diff}"
            s_verified_runs += 1

    # Write per_split_protocol_B.csv
    b_csv_path = RESULTS_DIR / "per_split_protocol_B.csv"
    b_fields = [
        "dataset",
        "feat_variant",
        "backbone",
        "split_index",
        "gadbench_col",
        "batch_size",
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
        "test_k",
        "seconds",
    ]
    with b_csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=b_fields)
        writer.writeheader()
        for cell_key in sorted(b_cells.keys()):
            for sp in b_cells[cell_key]["splits"]:
                writer.writerow({k: sp[k] for k in b_fields})

    # Write summary_protocol_B.json (compact, without per-split arrays duplicated from CSV)
    b_summary_cells = {}
    for cell_key, cell in b_cells.items():
        ds = cell["dataset"]
        bb = cell["backbone"]
        pub = PUBLISHED_TFM4GAD_TABLE2.get(ds, {}).get(bb)
        agg = cell["aggregate"]
        delta_pub = None
        if pub:
            delta_pub = {
                "AUROC_mean_delta": round(agg["AUROC"]["mean"] - pub["AUROC"][0], 4),
                "AUROC_std_ddof0_delta": round(agg["AUROC"]["std_ddof0"] - pub["AUROC"][1], 4),
                "AUPRC_mean_delta": round(agg["AUPRC"]["mean"] - pub["AUPRC"][0], 4),
                "AUPRC_std_ddof0_delta": round(agg["AUPRC"]["std_ddof0"] - pub["AUPRC"][1], 4),
            }
        b_summary_cells[cell_key] = {
            "dataset": ds,
            "backbone": bb,
            "feat_variant": cell["feat_variant"],
            "n_splits": len(cell["splits"]),
            "gadbench_cols": [sp["gadbench_col"] for sp in cell["splits"]],
            "batch_size": cell["batch_size"],
            "seed": cell["seed"],
            "total_seconds": cell["total_seconds"],
            "aggregate": agg,
            "published_table2": pub,
            "delta_vs_published": delta_pub,
        }

    summary_B = {
        "protocol": "Protocol B (GADBench Semi-Supervised 10 Splits, cols 10..19, 100 train w/ 20 anomalies, 100 val w/ 20 anomalies)",
        "repo_commit": "5bb1367f719bf5ff399c7d49908adc7976f7cd12",
        "paper_arxiv": "2601.17301",
        "units": "percent (0..100)",
        "published_tfm4gad_table2": PUBLISHED_TFM4GAD_TABLE2,
        "existing_brace_protocol_B": BRACE_PROTOCOL_B_REF,
        "reproduced_cells": b_summary_cells,
    }
    (RESULTS_DIR / "summary_protocol_B.json").write_text(
        json.dumps(summary_B, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Write per_seed_protocol_S.csv
    s_csv_path = RESULTS_DIR / "per_seed_protocol_S.csv"
    s_fields = [
        "dataset",
        "backbone",
        "seed",
        "batch_size",
        "AUROC",
        "AUPRC",
        "MacroF1_val_opt",
        "MacroF1_05",
        "RecK_tfm4gad",
        "RecK_brace",
        "val_opt_thr",
        "val_AUROC",
        "val_AUPRC",
        "val_MacroF1_opt",
        "test_k",
        "seconds",
    ]
    with s_csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=s_fields)
        writer.writeheader()
        for cell_key in sorted(s_cells.keys()):
            for r in s_cells[cell_key]["runs"]:
                writer.writerow({k: r[k] for k in s_fields})

    # Write summary_protocol_S.json
    s_summary_cells = {}
    for cell_key, cell in s_cells.items():
        s_summary_cells[cell_key] = {
            "dataset": cell["dataset"],
            "backbone": cell["backbone"],
            "n_seeds": len(cell["seeds"]),
            "seeds": cell["seeds"],
            "batch_size": cell["batch_size"],
            "total_seconds": cell["total_seconds"],
            "aggregate": cell["aggregate"],
        }

    summary_S = {
        "protocol": "Protocol S (BRACE/ConsisGAD Stratified Pinned Splits, 5 Seeds 0..4, threshold selected on validation set)",
        "repo_commit": "5bb1367f719bf5ff399c7d49908adc7976f7cd12",
        "units": "percent (0..100)",
        "existing_brace_protocol_S": BRACE_PROTOCOL_S_REF,
        "reproduced_cells": s_summary_cells,
    }
    (RESULTS_DIR / "summary_protocol_S.json").write_text(
        json.dumps(summary_S, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Build repro_audit.json
    ckpts = {
        "LimiX-2M": "./shared_tfm_assets/weights/LimiX-2M.ckpt",
        "LimiX-16M": "./shared_tfm_assets/weights/LimiX-16M.ckpt",
        "TabPFNv2": "./financial_graph_prevalidation_20260919/staging_partB_20260924/weights/tabpfn-v2-classifier.ckpt",
        "TabPFNv2.5": "./followup_20260928/new_tfm/weights/tabpfn_2_5/tabpfn-v2.5-classifier-v2.5_default.ckpt",
        "limix_inference_config": "./shared_tfm_assets/LimiX/config/cls_default_noretrieval.json",
        "tfm4gad_icl_conf_yaml": "./shared_tfm_assets/TFM4GAD/LimiX/tfm4gad/icl.conf.yaml",
    }
    ckpt_hashes = {k: {"path": v, "sha256": sha256_file(Path(v)), "bytes": Path(v).stat().st_size} for k, v in ckpts.items()}
    pinned_hashes = {
        ds: {
            "path": str(SHARED / "pinned_splits" / f"{ds}.npz"),
            "sha256": sha256_file(SHARED / "pinned_splits" / f"{ds}.npz"),
        }
        for ds in ["amazon", "yelp", "tfinance", "tsocial"]
    }

    aug_B_log = json.loads((RESULTS_DIR / "aug_B_build_log.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "aug_B_build_log.json").exists() else {}
    aug_S_log = json.loads((RESULTS_DIR / "aug_S_build_log.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "aug_S_build_log.json").exists() else {}
    bs_bench = json.loads((RESULTS_DIR / "tsocial_bs_benchmark.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "tsocial_bs_benchmark.json").exists() else {}
    bs8k_bench = json.loads((RESULTS_DIR / "tsocial_bs8k_16k_bench.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "tsocial_bs8k_16k_bench.json").exists() else {}
    val_sub_audit = json.loads((RESULTS_DIR / "tsocial_val_subset_audit.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "tsocial_val_subset_audit.json").exists() else {}
    sc_probe = json.loads((RESULTS_DIR / "tsocial_selfcheck_probe.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "tsocial_selfcheck_probe.json").exists() else {}

    # Verify isolation: no pagerank_cache or lap_pe_cache created inside /public_gad/data or /public_gad/data/gadbench
    public_gad_clean = not (PUBLIC_GAD / "pagerank_cache").exists() and not (PUBLIC_GAD / "lap_pe_cache").exists()
    gadbench_clean = not (PUBLIC_GAD / "gadbench" / "pagerank_cache").exists() and not (PUBLIC_GAD / "gadbench" / "lap_pe_cache").exists()
    assert public_gad_clean and gadbench_clean, "Isolation check failed!"

    audit = {
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_0_visible": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dgl": dgl.__version__,
            "tabpfn": tabpfn.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "isolation_verification": {
            "work_dir": str(WORK_DIR),
            "public_gad_untouched_no_caches": public_gad_clean,
            "public_gad_gadbench_untouched_no_caches": gadbench_clean,
            "isolated_gadbench_cache_exists": (WORK_DIR / "data_gadbench" / "pagerank_cache").exists(),
        },
        "asset_sha256": ckpt_hashes,
        "pinned_splits_sha256": pinned_hashes,
        "aug_B_build_audit": aug_B_log,
        "aug_S_build_audit": aug_S_log,
        "tsocial_batch_size_benchmark": bs_bench,
        "tsocial_bs8k_16k_benchmark": bs8k_bench,
        "tsocial_val_subset_audit": val_sub_audit,
        "tsocial_sharding_and_lappe_probe": sc_probe,
        "independent_second_path_verification": {
            "protocol_B_verified_splits": b_verified_splits,
            "protocol_B_max_fp32_storage_diff_pp": round(b_max_fp32_diff, 6),
            "protocol_S_verified_runs": s_verified_runs,
            "protocol_S_max_fp32_storage_diff_pp": round(s_max_fp32_diff, 6),
            "passed": True,
        },
    }
    (RESULTS_DIR / "repro_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    for fn in [
        "summary_protocol_B.json",
        "per_split_protocol_B.csv",
        "summary_protocol_S.json",
        "per_seed_protocol_S.csv",
        "repro_audit.json",
    ]:
        p = RESULTS_DIR / fn
        print(f"WROTE {fn}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
