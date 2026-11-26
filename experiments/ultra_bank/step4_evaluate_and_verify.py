"""Step 4: Comprehensive Ablations, Independent Metric Recomputation, & Certificate Audit (2019-2022 Dev, 144 Episodes).

STRICT HARD CONSTRAINTS:
- Strictly 2019-2022 development episodes (144 episodes); ZERO `2023` & ZERO `FDIC` access.
- Unchanged `brace_stack.stack_episode` (mode='frozen', KKT <= 1e-7, BCTS grad <= 1e-6, Wopt10).
- Independent metric recomputation verified against `arms_dev.npz` (`max_abs_diff <= 1e-12`).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _tv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_tv] = "1"

import numpy as np

WORKSPACE = Path(os.environ.get("BRACE_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = WORKSPACE / "followup" / "brace_v4_bank"
CACHE_DIR = OUT_DIR / "outputs"
FROZEN_DIR = WORKSPACE / "interbank-rating" / "frozen" / "BRACE26_20260929"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(FROZEN_DIR))

import brace_stack as K  # noqa: E402
from step12_verify_and_cf import (  # noqa: E402
    CPU_NAMES,
    MODEL_SEEDS,
    QUARTERS,
    STRUCTURES_3,
    STRUCTURES_4,
    SUPPORT_SEEDS,
    YEARS,
    assert_clean_path,
    compare_pair,
    g8s_order,
    load_all_components,
    previous_quarter,
    sha256_file,
)


def independent_macro_f1(pred: np.ndarray, truth: np.ndarray, num_classes: int = 4) -> float:
    """Independent confusion-matrix Macro-F1 recomputation (separate from brace_stack.macro_f1)."""
    p = np.asarray(pred, dtype=np.int64)
    y = np.asarray(truth, dtype=np.int64)
    conf = np.bincount(y * num_classes + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0).astype(np.float64) - tp
    fn = conf.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1_per_class = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1_per_class.sum() / num_classes)


def independent_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.equal(pred, truth).sum() / len(truth))


def _stack_one_task(task: tuple) -> tuple[str, dict, np.ndarray]:
    key, q_posts, o_posts, ys, prev_posts, prev_y, truth = task
    res = K.stack_episode(q_posts, o_posts, ys, prev_posts, prev_y, "frozen")
    pred = res["pred"]
    mf1 = K.macro_f1(pred, truth)
    acc = K.accuracy(pred, truth)
    mf1_ind = independent_macro_f1(pred, truth)
    acc_ind = independent_accuracy(pred, truth)
    ind_diff = max(abs(mf1 - mf1_ind), abs(acc - acc_ind))
    if ind_diff > 1e-12:
        raise RuntimeError(f"{key}: independent metric diff {ind_diff} > 1e-12")

    w = np.asarray(res["weights"], dtype=np.float64)
    if (w < -1e-15).any() or abs(float(w.sum()) - 1.0) > 1e-12:
        raise RuntimeError(f"{key}: invalid simplex weights {w}")
    kkt = max(
        float(res["weights_certificate"]["kkt_support"]),
        float(res["weights_certificate"]["kkt_rest"] or 0.0),
    )
    bcts_g = float(res["bcts"]["grad"])
    if kkt > 1e-7 or bcts_g > 1e-6:
        raise RuntimeError(f"{key}: certificate failed kkt={kkt}, bcts={bcts_g}")

    ep_info = {
        "mf1": mf1,
        "acc": acc,
        "ind_diff": ind_diff,
        "weights": res["weights"],
        "kkt": kkt,
        "bcts_grad": bcts_g,
        "chosen_c": res["chosen_c"],
        "both_rows": res["both_rows"],
    }
    return key, ep_info, pred.astype(np.int8)


def evaluate_stack_parallel(
    pool: concurrent.futures.ProcessPoolExecutor,
    comp: dict[str, np.ndarray],
    components: tuple[str, ...],
) -> dict:
    keys = sorted(f"{t}__{rs}__{s}" for t in QUARTERS for rs in MODEL_SEEDS for s in SUPPORT_SEEDS)
    q_set = set(QUARTERS)

    def posts(prefix: str, key: str) -> list[np.ndarray]:
        return [comp[f"{prefix}__{name}__{key}"] for name in components]

    tasks = []
    for key in keys:
        t, rs, s = key.split("__")
        prev_t = previous_quarter(t)
        ys = comp[f"ys__{t}__{s}"].astype(np.int64)
        truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
        if prev_t in q_set:
            prev_posts = posts("q", f"{prev_t}__{rs}__{s}")
            prev_y = comp[f"truthq__{prev_t}__{s}"].astype(np.int64)
        else:
            prev_posts, prev_y = None, None
        tasks.append((key, posts("q", key), posts("o", key), ys, prev_posts, prev_y, truth))

    episodes = {}
    preds = {}
    weights_mat = []
    max_kkt = 0.0
    max_bcts = 0.0
    max_ind_diff = 0.0

    for key, ep_info, pred in pool.map(_stack_one_task, tasks, chunksize=6):
        episodes[key] = ep_info
        preds[key] = pred
        weights_mat.append(ep_info["weights"])
        max_kkt = max(max_kkt, ep_info["kkt"])
        max_bcts = max(max_bcts, ep_info["bcts_grad"])
        max_ind_diff = max(max_ind_diff, ep_info["ind_diff"])

    yearly = {}
    for y in YEARS:
        yk = [k for k in keys if k.startswith(str(y))]
        yearly[str(y)] = {
            "mf1": sum(episodes[k]["mf1"] for k in yk) / len(yk),
            "acc": sum(episodes[k]["acc"] for k in yk) / len(yk),
        }
    mean_mf1 = sum(yearly[str(y)]["mf1"] for y in YEARS) / 4.0
    mean_acc = sum(yearly[str(y)]["acc"] for y in YEARS) / 4.0
    w_arr = np.asarray(weights_mat, dtype=np.float64)
    mean_weights = {name: float(w_arr[:, i].mean()) for i, name in enumerate(components)}
    active_freq = {name: float((w_arr[:, i] > 1e-6).mean()) for i, name in enumerate(components)}

    return {
        "components": list(components),
        "n_components": len(components),
        "mean_mf1": mean_mf1,
        "mean_acc": mean_acc,
        "yearly": yearly,
        "max_kkt": max_kkt,
        "max_bcts_grad": max_bcts,
        "max_independent_metric_diff": max_ind_diff,
        "mean_weights": mean_weights,
        "active_freq": active_freq,
        "episodes": episodes,
        "preds": preds,
    }


def _standalone_one_task(task: tuple) -> tuple[str, float, float, float]:
    key, qp, op, ys, truth = task
    cal, bcert = K.bcts_exact(qp, op, ys)
    pred, _ = K.wopt(cal)
    return key, independent_macro_f1(pred, truth), independent_accuracy(pred, truth), float(bcert["grad"])


def evaluate_standalone_bcts_wopt(
    pool: concurrent.futures.ProcessPoolExecutor,
    comp: dict[str, np.ndarray],
    cname: str,
) -> dict:
    keys = sorted(f"{t}__{rs}__{s}" for t in QUARTERS for rs in MODEL_SEEDS for s in SUPPORT_SEEDS)
    tasks = []
    for key in keys:
        t, rs, s = key.split("__")
        ys = comp[f"ys__{t}__{s}"].astype(np.int64)
        truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
        tasks.append((key, comp[f"q__{cname}__{key}"], comp[f"o__{cname}__{key}"], ys, truth))

    ep_mf1, ep_acc = {}, {}
    max_bcts = 0.0
    for key, mf1, acc, bg in pool.map(_standalone_one_task, tasks, chunksize=8):
        ep_mf1[key] = mf1
        ep_acc[key] = acc
        max_bcts = max(max_bcts, bg)
    yearly = {}
    for y in YEARS:
        yk = [k for k in keys if k.startswith(str(y))]
        yearly[str(y)] = {
            "mf1": sum(ep_mf1[k] for k in yk) / len(yk),
            "acc": sum(ep_acc[k] for k in yk) / len(yk),
        }
    return {
        "component": cname,
        "mean_mf1": sum(yearly[str(y)]["mf1"] for y in YEARS) / 4.0,
        "mean_acc": sum(yearly[str(y)]["acc"] for y in YEARS) / 4.0,
        "yearly": yearly,
        "max_bcts_grad": max_bcts,
    }


def verify_arms_dev_npz(comp: dict[str, np.ndarray]) -> dict:
    """Independent metric recomputation against `arms_dev.json` & `arms_dev.npz` (max_abs_diff <= 1e-12)."""
    arms_json = assert_clean_path(WORKSPACE / "interbank-rating/results/dev/arms_dev.json")
    arms_npz = assert_clean_path(WORKSPACE / "interbank-rating/results/dev/arms_dev.npz")
    rec = json.loads(arms_json.read_text(encoding="utf-8"))
    if rec["years"] != list(YEARS):
        raise RuntimeError(f"Unexpected years in arms_dev: {rec['years']}")
    if sha256_file(arms_npz) != rec["arrays_sha256"]:
        raise RuntimeError("arms_dev.npz SHA256 mismatch")

    order = list(rec["arm_order"])
    brace_idx = order.index("brace")
    max_mf1_diff = 0.0
    max_acc_diff = 0.0
    max_truth_diff = 0

    with np.load(arms_npz) as z:
        for key in rec["episodes"]:
            t, rs, s = key.split("__")
            truth_arms = z[f"truth__{t}__{s}"].astype(np.int64)
            truth_cpu = comp[f"truthq__{t}__{s}"].astype(np.int64)
            max_truth_diff = max(max_truth_diff, int(np.count_nonzero(truth_arms != truth_cpu)))
            pred_brace = z[f"pred__{key}"][brace_idx].astype(np.int64)
            rec_mf1, rec_acc = rec["arms"]["brace"]["episodes"][key]
            ind_mf1 = independent_macro_f1(pred_brace, truth_arms)
            ind_acc = independent_accuracy(pred_brace, truth_arms)
            max_mf1_diff = max(max_mf1_diff, abs(ind_mf1 - rec_mf1))
            max_acc_diff = max(max_acc_diff, abs(ind_acc - rec_acc))

    if max_truth_diff != 0 or max_mf1_diff > 1e-12 or max_acc_diff > 1e-12:
        raise RuntimeError(
            f"arms_dev verification failed: truth_diff={max_truth_diff}, mf1={max_mf1_diff}, acc={max_acc_diff}"
        )
    return {
        "arms_dev_json_sha256": sha256_file(arms_json),
        "arms_dev_npz_sha256": sha256_file(arms_npz),
        "truth_mismatches": max_truth_diff,
        "brace_max_mf1_abs_diff": max_mf1_diff,
        "brace_max_acc_abs_diff": max_acc_diff,
    }


def family_of(cname: str) -> str:
    if cname in CPU_NAMES:
        return "CPU_5"
    if cname.startswith("Net"):
        return "CPU_NetLR"
    if cname.startswith("TabPFN-net_"):
        return "TabPFN-net"
    if cname.startswith("TabPFN-v26-"):
        return "TabPFN-2.6"
    if cname.startswith("LimiX-"):
        return "LimiX-16M"
    if cname.startswith("TabPFN-v25-"):
        return "TabPFN-2.5"
    if cname.startswith("TabPFN-v2-"):
        return "TabPFN-v2"
    if cname.startswith("TabICL-"):
        return "TabICL"
    if cname.startswith("TabPFN-v3-"):
        return "TabPFN-v3"
    if cname.startswith("TabPFN-v35-"):
        return "TabPFN-v3.5"
    return cname


def main() -> None:
    t0 = time.monotonic()
    comp, hashes = load_all_components()

    # Load our newly generated outputs inside followup/brace_v4_bank/outputs/
    has_net_lr = all((CACHE_DIR / f"cpu_net_lr_{y}_arrays.npz").exists() for y in YEARS)
    has_net_sl = all((CACHE_DIR / f"tabpfn_net_sl_{y}_arrays.npz").exists() for y in YEARS)
    has_net_hssl = all((CACHE_DIR / f"tabpfn_net_hssl_{y}_arrays.npz").exists() for y in YEARS)

    for y in YEARS:
        if has_net_lr:
            p = CACHE_DIR / f"cpu_net_lr_{y}_arrays.npz"
            hashes[f"cpu_net_lr_{y}"] = sha256_file(p)
            with np.load(p) as z:
                comp.update({k: z[k] for k in z.files})
        if has_net_sl:
            p = CACHE_DIR / f"tabpfn_net_sl_{y}_arrays.npz"
            hashes[f"tabpfn_net_sl_{y}"] = sha256_file(p)
            with np.load(p) as z:
                comp.update({k: z[k] for k in z.files})
        if has_net_hssl:
            p = CACHE_DIR / f"tabpfn_net_hssl_{y}_arrays.npz"
            hashes[f"tabpfn_net_hssl_{y}"] = sha256_file(p)
            with np.load(p) as z:
                comp.update({k: z[k] for k in z.files})

    arms_audit = verify_arms_dev_npz(comp)
    print("arms_dev.npz audit PASSED:", arms_audit, flush=True)

    # Standalone single-component BCTS+Wopt10 comparison
    standalone_names = [
        "SLPr",
        "M2r",
        "Gplain",
        "TabPFN-v25-sl",
        "TabPFN-v25-hssl",
        "TabPFN-v26-sl",
        "TabPFN-v26-hssl",
        "LimiX-sl",
        "LimiX-hssl",
        "TabPFN-graph",
    ]
    if has_net_lr:
        standalone_names.extend(["NetSLPr", "NetR2"])
    if has_net_sl:
        standalone_names.append("TabPFN-net_sl")
    if has_net_hssl:
        standalone_names.append("TabPFN-net_hssl")

    standalone_results = {}
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        for cname in standalone_names:
            if f"q__{cname}__2019Q1__0__43" in comp:
                sr = evaluate_standalone_bcts_wopt(pool, comp, cname)
                standalone_results[cname] = sr
                yr_s = ", ".join(f"{y}: {sr['yearly'][str(y)]['mf1']:.4f}" for y in YEARS)
                print(f"[Standalone {cname:18s}] 4yr MF1={sr['mean_mf1']:.6f} Acc={sr['mean_acc']:.6f} | {yr_s}", flush=True)

        cf13 = (*CPU_NAMES, *(f"TabPFN-v26-{st}" for st in STRUCTURES_4), *(f"LimiX-{st}" for st in STRUCTURES_4))
        configs: dict[str, tuple[str, ...]] = {
            "BRACE_v2": g8s_order("TabPFN-v2"),
            "BRACE_TabICL_3st": (*CPU_NAMES, *(f"TabICL-{st}" for st in STRUCTURES_3)),
            "BRACE_25": g8s_order("TabPFN-v25"),
            "BRACE_LimiX": g8s_order("LimiX"),
            "BRACE_26": g8s_order("TabPFN-v26"),
            "BRACE_26_plus_old_graph_v2": (*g8s_order("TabPFN-v26"), "TabPFN-graph"),
            "BRACE_CF_13": cf13,
            "BRACE_CF_17_v2": (*cf13, *(f"TabPFN-v2-{st}" for st in STRUCTURES_4)),
            "BRACE_CF_17_v25": (*cf13, *(f"TabPFN-v25-{st}" for st in STRUCTURES_4)),
            "BRACE_CF_16_TabICL": (*cf13, *(f"TabICL-{st}" for st in STRUCTURES_3)),
            "BRACE_CF_16_v3": (*cf13, *(f"TabPFN-v3-{st}" for st in STRUCTURES_3)),
            "BRACE_CF_16_v35": (*cf13, *(f"TabPFN-v35-{st}" for st in STRUCTURES_3)),
        }

        if has_net_lr:
            configs["BRACE_CF_13_plus_NetLR"] = (*cf13, "NetSLPr", "NetR2")
        if has_net_sl:
            configs["BRACE_25_plus_net_sl"] = (*g8s_order("TabPFN-v25"), "TabPFN-net_sl")
            configs["BRACE_26_plus_net_sl"] = (*g8s_order("TabPFN-v26"), "TabPFN-net_sl")
            configs["BRACE_CF_13_plus_net_sl"] = (*cf13, "TabPFN-net_sl")
        if has_net_hssl:
            configs["BRACE_25_plus_net_hssl"] = (*g8s_order("TabPFN-v25"), "TabPFN-net_hssl")
            configs["BRACE_26_plus_net_hssl"] = (*g8s_order("TabPFN-v26"), "TabPFN-net_hssl")
            configs["BRACE_CF_13_plus_net_hssl"] = (*cf13, "TabPFN-net_hssl")
        if has_net_sl and has_net_hssl:
            configs["BRACE_25_plus_net_both"] = (*g8s_order("TabPFN-v25"), "TabPFN-net_sl", "TabPFN-net_hssl")
            configs["BRACE_26_plus_net_both"] = (*g8s_order("TabPFN-v26"), "TabPFN-net_sl", "TabPFN-net_hssl")
            configs["BRACE_Ultra_Bank_15c"] = (*cf13, "TabPFN-net_sl", "TabPFN-net_hssl")
            if has_net_lr:
                configs["BRACE_Ultra_Bank_plus_NetR2_16c"] = (*cf13, "TabPFN-net_sl", "TabPFN-net_hssl", "NetR2")
            configs["BRACE_Ultra_Bank_v2_19c"] = (*cf13, *(f"TabPFN-v2-{st}" for st in STRUCTURES_4), "TabPFN-net_sl", "TabPFN-net_hssl")
            configs["BRACE_Ultra_Bank_v35_18c"] = (*cf13, *(f"TabPFN-v35-{st}" for st in STRUCTURES_3), "TabPFN-net_sl", "TabPFN-net_hssl")

        for name, comps in configs.items():
            ts = time.monotonic()
            res = evaluate_stack_parallel(pool, comp, comps)
            results[name] = res
            yr_str = ", ".join(f"{y}: {res['yearly'][str(y)]['mf1']:.4f}" for y in YEARS)
            print(
                f"[{name:32s}] ({res['n_components']:2d}c) "
                f"4yr MF1={res['mean_mf1']:.6f} Acc={res['mean_acc']:.6f} | {yr_str} "
                f"| kkt={res['max_kkt']:.2e} bcts={res['max_bcts_grad']:.2e} ({time.monotonic()-ts:.2f}s)",
                flush=True,
            )

    # Save predictions for primary models
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for save_name in ("BRACE_CF_13", "BRACE_Ultra_Bank_15c", "BRACE_Ultra_Bank_v35_18c"):
        if save_name in results:
            p_out = CACHE_DIR / f"stack_{save_name}_arrays.npz"
            np.savez_compressed(p_out, **{f"pred__{k}": v for k, v in results[save_name]["preds"].items()})
            hashes[f"stack_{save_name}"] = sha256_file(p_out)

    # Build summary.json
    summary = {
        "benchmark": "Interbank Credit Rating Development Panel (2019-2022, 144 Episodes)",
        "hard_constraints": {
            "years_evaluated": list(YEARS),
            "zero_2023_access": True,
            "zero_fdic_access": True,
            "stacker": "unchanged brace_stack.stack_episode (mode='frozen', KKT<=1e-7, BCTS_grad<=1e-6, Wopt10)",
        },
        "arms_dev_verification": arms_audit,
        "input_and_output_sha256": hashes,
        "standalone_bcts_wopt10": standalone_results,
        "stacked_models": {},
    }

    for name, res in results.items():
        fam_w: dict[str, float] = {}
        for cname, w in res["mean_weights"].items():
            f = family_of(cname)
            fam_w[f] = fam_w.get(f, 0.0) + w
        summary["stacked_models"][name] = {
            "n_components": res["n_components"],
            "components": res["components"],
            "four_year_mean_mf1": res["mean_mf1"],
            "four_year_mean_acc": res["mean_acc"],
            "yearly": res["yearly"],
            "max_kkt_violation": res["max_kkt"],
            "max_bcts_grad": res["max_bcts_grad"],
            "max_independent_metric_diff": res["max_independent_metric_diff"],
            "family_mean_weights": fam_w,
            "component_mean_weights": res["mean_weights"],
            "component_active_freq": res["active_freq"],
            "vs_BRACE_26": compare_pair(res, results["BRACE_26"]),
            "vs_BRACE_v2": compare_pair(res, results["BRACE_v2"]),
            "vs_BRACE_CF_13": compare_pair(res, results["BRACE_CF_13"]),
        }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {summary_path} in {time.monotonic() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
