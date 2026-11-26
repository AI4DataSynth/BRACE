"""Builds final JSON and CSV summaries comparing GraphSAGE, BWGNN, and GPR-GNN against BRACE and Published baselines."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from data_protocol import EVAL_YEARS, MODEL_SEEDS, SUPPORT_SEEDS, accuracy, assert_allowed_path, macro_f1

MARGIN = -0.005
MIN_CELLS = 7

# Published Table 2 reference annual numbers (Macro-F1, Accuracy) in [0, 1] for CSV side-by-side reference.
TABLE2_REFERENCE = {
    "TGAR_support": {
        2019: (0.5228, 0.5947), 2020: (0.6051, 0.6418), 2021: (0.5755, 0.7100), 2022: (0.6404, 0.7599), 2023: (0.6381, 0.6849),
    },
    "HFT_support": {
        2019: (0.5147, 0.5783), 2020: (0.6039, 0.5984), 2021: (0.5711, 0.6547), 2022: (0.6464, 0.7256), 2023: (0.6678, 0.6801),
    },
    "GCN_support": {
        2019: (0.4011, 0.5378), 2020: (0.4753, 0.5860), 2021: (0.4870, 0.6418), 2022: (0.5140, 0.6605), 2023: (0.5222, 0.5890),
    },
    "GAT_support": {
        2019: (0.4405, 0.5673), 2020: (0.5475, 0.6025), 2021: (0.5304, 0.6731), 2022: (0.5621, 0.7081), 2023: (0.5723, 0.6329),
    },
    "LGBM(default)+Dinf": {
        2019: (0.3605, 0.4031), 2020: (0.5695, 0.5620), 2021: (0.6137, 0.6884), 2022: (0.5662, 0.6529), 2023: (0.5357, 0.5178),
    },
    "LGBM(tuned)+Dinf": {
        2019: (0.4488, 0.5099), 2020: (0.5515, 0.5630), 2021: (0.6193, 0.7071), 2022: (0.6069, 0.7046), 2023: (0.5637, 0.5502),
    },
    "TabPFN-lag+Dinf": {
        2019: (0.6413, 0.6996), 2020: (0.6306, 0.6211), 2021: (0.6642, 0.7254), 2022: (0.7305, 0.7901), 2023: (0.7523, 0.7743),
    },
    "TabPFN-sl+Dinf": {
        2019: (0.6387, 0.6995), 2020: (0.6284, 0.6176), 2021: (0.6536, 0.7174), 2022: (0.7258, 0.7865), 2023: (0.7507, 0.7734),
    },
}


def cell_key(rs: int | str, s: int | str) -> str:
    return f"{rs}/{s}"


def aggregate_arm_by_year(ep_scores: dict[str, tuple[float, float]], years: tuple[int, ...]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for y in years:
        cells: dict[str, dict[str, float]] = {}
        ep_mf1s, ep_accs = [], []
        for rs in MODEL_SEEDS:
            for s in SUPPORT_SEEDS:
                q_vals = [ep_scores[f"{y}Q{q}__{rs}__{s}"] for q in (1, 2, 3, 4)]
                c_mf1 = float(np.mean([v[0] for v in q_vals]))
                c_acc = float(np.mean([v[1] for v in q_vals]))
                cells[cell_key(rs, s)] = {"mf1": c_mf1, "acc": c_acc}
                ep_mf1s.extend([v[0] for v in q_vals])
                ep_accs.extend([v[1] for v in q_vals])
        out[y] = {
            "episodes": len(ep_mf1s),
            "mf1": float(np.mean(ep_mf1s)),
            "acc": float(np.mean(ep_accs)),
            "cells": cells,
        }
    return out


def verdict_from_d(dv: list[float]) -> tuple[str, bool, bool]:
    mean_d = float(np.mean(dv))
    pos = sum(x > 0 for x in dv)
    ni = sum(x >= MARGIN for x in dv)
    sup = bool(mean_d > 0 and pos >= MIN_CELLS)
    non_inf = bool(mean_d >= MARGIN and ni >= MIN_CELLS)
    label = "SUPERIOR" if sup else ("NON_INFERIOR" if non_inf else "NEITHER")
    return label, sup, non_inf


def pairwise_compare(
    cand_ep: dict[str, tuple[float, float]],
    cand_yr: dict[int, dict],
    arm_ep: dict[str, tuple[float, float]],
    arm_yr: dict[int, dict],
    years: tuple[int, ...],
) -> dict[str, dict]:
    res: dict[str, dict] = {}
    for y in years:
        c_cells = cand_yr[y]["cells"]
        a_cells = arm_yr[y]["cells"]
        d_by_cell = {ck: c_cells[ck]["mf1"] - a_cells[ck]["mf1"] for ck in sorted(c_cells)}
        dv = list(d_by_cell.values())
        verdict, sup, non_inf = verdict_from_d(dv)
        eps = [f"{y}Q{q}__{rs}__{s}" for q in (1, 2, 3, 4) for rs in MODEL_SEEDS for s in SUPPORT_SEEDS]
        won = sum(cand_ep[k][0] > arm_ep[k][0] for k in eps)
        tied = sum(cand_ep[k][0] == arm_ep[k][0] for k in eps)
        lost = sum(cand_ep[k][0] < arm_ep[k][0] for k in eps)
        res[str(y)] = {
            "cand_mf1": cand_yr[y]["mf1"],
            "arm_mf1": arm_yr[y]["mf1"],
            "arm_acc": arm_yr[y]["acc"],
            "mean_d": float(np.mean(dv)),
            "min_d": float(min(dv)),
            "cells_positive": int(sum(x > 0 for x in dv)),
            "cells_at_least_margin": int(sum(x >= MARGIN for x in dv)),
            "episodes_won": int(won),
            "episodes_tied": int(tied),
            "episodes_lost": int(lost),
            "verdict": verdict,
            "SUPERIOR": sup,
            "NON_INFERIOR": non_inf,
            "d_by_cell": d_by_cell,
        }
    return res


def load_brace_family_and_pub12(repo_root: Path, p1_preds_npz: Path) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[int, dict[str, tuple[float, str]]]]:
    """Loads stored BRACE, BRACE-2.6, BRACE-LimiX, BRACE-Ultra-Bank (15c & 18c), and exact 12-arm Published cell maxima
    strictly from non-fdic Interbank records."""
    dev_json = json.loads(assert_allowed_path(repo_root / "interbank-rating/results/dev/arms_dev.json").read_text(encoding="utf-8"))
    t23_json = json.loads(assert_allowed_path(repo_root / "interbank-rating/results/tests_2021_2023/test_2023_20261003.json").read_text(encoding="utf-8"))
    lim_json = json.loads(assert_allowed_path(repo_root / "followup/limix_exp/outputs/summary_bank/bank_limix_summary.json").read_text(encoding="utf-8"))

    with np.load(assert_allowed_path(p1_preds_npz)) as pz:
        truth_by_ep = {}
        for y in EVAL_YEARS:
            for q in (1, 2, 3, 4):
                t = f"{y}Q{q}"
                t_all = pz[f"truth__{t}"].astype(np.int64)
                for s in SUPPORT_SEEDS:
                    qry = pz[f"query__{t}__{s}"]
                    for rs in MODEL_SEEDS:
                        truth_by_ep[f"{t}__{rs}__{s}"] = t_all[qry]

    brace_ep: dict[str, tuple[float, float]] = {}
    for k, vals in dev_json["arms"]["brace"]["episodes"].items():
        if int(k[:4]) in (2019, 2020, 2021, 2022):
            brace_ep[k] = (float(vals[0]), float(vals[1]))
    for k_pipe, vals in t23_json["diagnostics"]["BRACE"].items():
        ep_k = k_pipe.replace("|", "__")
        brace_ep[ep_k] = (float(vals["macro_f1"]), float(vals["accuracy"]))

    brace26_ep: dict[str, tuple[float, float]] = {}
    b26_dev_npz = assert_allowed_path(repo_root / "interbank-rating/results/brace26/formal/brace_frozen_arrays.npz")
    with np.load(b26_dev_npz) as bz:
        for k in truth_by_ep:
            if int(k[:4]) in (2019, 2020, 2021, 2022):
                pred = bz[f"pred__{k}"].astype(np.int64)
                brace26_ep[k] = (macro_f1(pred, truth_by_ep[k]), accuracy(pred, truth_by_ep[k]))
    for k_pipe, vals in t23_json["diagnostics"]["BRACE-2.6"].items():
        ep_k = k_pipe.replace("|", "__")
        brace26_ep[ep_k] = (float(vals["macro_f1"]), float(vals["accuracy"]))

    limix_ep: dict[str, tuple[float, float]] = {
        k: (float(v["mf1"]), float(v["acc"])) for k, v in lim_json["episodes"].items()
    }

    ultra15_ep: dict[str, tuple[float, float]] = {}
    ultra18_ep: dict[str, tuple[float, float]] = {}
    with np.load(assert_allowed_path(repo_root / "followup/brace_v4_bank/outputs/stack_BRACE_Ultra_Bank_15c_arrays.npz")) as uz15:
        for k in truth_by_ep:
            if int(k[:4]) in (2019, 2020, 2021, 2022):
                p = uz15[f"pred__{k}"].astype(np.int64)
                ultra15_ep[k] = (macro_f1(p, truth_by_ep[k]), accuracy(p, truth_by_ep[k]))
    with np.load(assert_allowed_path(repo_root / "followup/brace_v4_bank/outputs/stack_BRACE_Ultra_Bank_v35_18c_arrays.npz")) as uz18:
        for k in truth_by_ep:
            if int(k[:4]) in (2019, 2020, 2021, 2022):
                p = uz18[f"pred__{k}"].astype(np.int64)
                ultra18_ep[k] = (macro_f1(p, truth_by_ep[k]), accuracy(p, truth_by_ep[k]))

    # Exact cellwise max of the 12 original Published arms across 2019..2023.
    pub12_cell_max: dict[int, dict[str, tuple[float, str]]] = {}
    for y in EVAL_YEARS:
        y_rec = lim_json["yearly"][str(y)]
        lim_cells = y_rec["BRACE_LimiX"]["cells"]
        vs_pub = y_rec["vs_published_max"]
        pub12_cell_max[y] = {}
        for ck in sorted(lim_cells):
            max_val = float(lim_cells[ck]["macro_f1"]) - float(vs_pub["d_by_cell"][ck])
            best_name = str(vs_pub["strongest_by_cell"][ck])
            pub12_cell_max[y][ck] = (max_val, best_name)

    stored_ep = {
        "BRACE": brace_ep,
        "BRACE-2.6": brace26_ep,
        "BRACE-LimiX": limix_ep,
        "BRACE-Ultra-Bank_15c": ultra15_ep,
        "BRACE-Ultra-Bank_18c": ultra18_ep,
    }
    for dev_arm in ("TabPFN-lag+Dinf", "TabPFN-sl+Dinf", "TGAR_support", "HFT_support", "GCN_support", "GAT_support"):
        stored_ep[f"dev_{dev_arm}"] = {
            k: (float(v[0]), float(v[1]))
            for k, v in dev_json["arms"][dev_arm]["episodes"].items()
            if int(k[:4]) in (2019, 2020, 2021, 2022)
        }
    return stored_ep, pub12_cell_max


def summarize_gamma_vectors(vecs: list[list[float]]) -> dict:
    arr = np.asarray(vecs, dtype=np.float64)
    abs_sum = np.sum(np.abs(arr), axis=1)
    ego_share = np.where(abs_sum > 0, np.abs(arr[:, 0]) / abs_sum, 0.0)
    prop_signed_sum = np.sum(arr[:, 1:], axis=1)
    odd_sum = np.sum(arr[:, 1::2], axis=1)
    even_pos_sum = np.sum(arr[:, 2::2], axis=1)
    per_step = {}
    for k in range(arr.shape[1]):
        col = arr[:, k]
        per_step[f"gamma_{k}"] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col, ddof=0)),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "negative_fraction": float(np.mean(col < 0.0)),
        }
    return {
        "count": int(arr.shape[0]),
        "ego_abs_weight_share_mean": float(np.mean(ego_share)),
        "ego_abs_weight_share_std": float(np.std(ego_share, ddof=0)),
        "propagation_k1_to_k10_signed_sum_mean": float(np.mean(prop_signed_sum)),
        "odd_hops_signed_sum_mean": float(np.mean(odd_sum)),
        "even_hops_k2_to_k10_signed_sum_mean": float(np.mean(even_pos_sum)),
        "any_negative_hop_fraction": float(np.mean(np.any(arr[:, 1:] < 0.0, axis=1))),
        "per_step": per_step,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    res_dir = here / "results"

    p1_eval = json.loads((res_dir / "protocol1_eval.json").read_text(encoding="utf-8"))
    p2_eval = json.loads((res_dir / "protocol2_eval.json").read_text(encoding="utf-8"))
    parity_gate = json.loads((res_dir / "parity_gate_gcn_2019Q1_s1234.json").read_text(encoding="utf-8"))
    p1_manifest = json.loads((res_dir / "protocol1_manifest.json").read_text(encoding="utf-8"))
    gpr_p1 = json.loads((res_dir / "gpr_gamma_protocol1.json").read_text(encoding="utf-8"))
    gpr_p2 = json.loads((res_dir / "gpr_gamma_protocol2.json").read_text(encoding="utf-8"))

    shutil.copyfile(res_dir / "independent_verification.json", here / "independent_verification.json")

    stored_ep, pub12_cell_max = load_brace_family_and_pub12(repo_root, res_dir / "protocol1_episode_preds.npz")
    brace_yr = {
        name: aggregate_arm_by_year(
            stored_ep[name],
            EVAL_YEARS if name in ("BRACE", "BRACE-2.6", "BRACE-LimiX") else (2019, 2020, 2021, 2022),
        )
        for name in ("BRACE", "BRACE-2.6", "BRACE-LimiX", "BRACE-Ultra-Bank_15c", "BRACE-Ultra-Bank_18c")
    }

    # --- Protocol 1 Aggregation ---
    p1_arm_names = sorted(next(iter(p1_eval["episodes"].values()))["arms"].keys())
    p1_ep_by_arm: dict[str, dict[str, tuple[float, float]]] = {
        arm: {ep_k: (float(ep_v["arms"][arm][0]), float(ep_v["arms"][arm][1])) for ep_k, ep_v in p1_eval["episodes"].items()}
        for arm in p1_arm_names
    }
    p1_yr_by_arm = {arm: aggregate_arm_by_year(p1_ep_by_arm[arm], EVAL_YEARS) for arm in p1_arm_names}

    new6_arms = ("GraphSAGE_last", "GraphSAGE_support", "BWGNN_last", "BWGNN_support", "GPRGNN_last", "GPRGNN_support")
    recal_arms = ("GraphSAGE+R2", "M1+GraphSAGE", "BWGNN+R2", "M1+BWGNN", "GPRGNN+R2", "M1+GPRGNN")

    pairwise_p1: dict[str, dict] = {}
    cellwise_sets_p1: dict[str, dict] = {}
    for cand_name, cand_years in (
        ("BRACE", EVAL_YEARS),
        ("BRACE-2.6", EVAL_YEARS),
        ("BRACE-LimiX", EVAL_YEARS),
        ("BRACE-Ultra-Bank_15c", (2019, 2020, 2021, 2022)),
        ("BRACE-Ultra-Bank_18c", (2019, 2020, 2021, 2022)),
    ):
        pairwise_p1[cand_name] = {}
        for arm in new6_arms + recal_arms:
            pairwise_p1[cand_name][arm] = pairwise_compare(
                stored_ep[cand_name], brace_yr[cand_name], p1_ep_by_arm[arm], p1_yr_by_arm[arm], cand_years
            )

        # Cellwise set comparisons: (1) new 6 heterophilic/spectral GNN arms, (2) original 12 Published, (3) expanded 18 Published.
        vs_new6, vs_pub12, vs_pub18 = {}, {}, {}
        for y in cand_years:
            c_cells = brace_yr[cand_name][y]["cells"]
            d_n6, str_n6 = {}, {}
            d_p12, str_p12 = {}, {}
            d_p18, str_p18 = {}, {}
            changed_cells = 0
            for ck in sorted(c_cells):
                best_n6_arm = max(new6_arms, key=lambda a: p1_yr_by_arm[a][y]["cells"][ck]["mf1"])
                best_n6_val = p1_yr_by_arm[best_n6_arm][y]["cells"][ck]["mf1"]
                d_n6[ck] = c_cells[ck]["mf1"] - best_n6_val
                str_n6[ck] = best_n6_arm

                p12_val, p12_arm = pub12_cell_max[y][ck]
                d_p12[ck] = c_cells[ck]["mf1"] - p12_val
                str_p12[ck] = p12_arm

                if best_n6_val > p12_val:
                    p18_val, p18_arm = best_n6_val, best_n6_arm
                    changed_cells += 1
                else:
                    p18_val, p18_arm = p12_val, p12_arm
                d_p18[ck] = c_cells[ck]["mf1"] - p18_val
                str_p18[ck] = p18_arm

            for bucket, d_map, s_map, n_arms in (
                (vs_new6, d_n6, str_n6, 6),
                (vs_pub12, d_p12, str_p12, 12),
                (vs_pub18, d_p18, str_p18, 18),
            ):
                dv = list(d_map.values())
                verdict, sup, non_inf = verdict_from_d(dv)
                entry = {
                    "arms": n_arms,
                    "mean_d": float(np.mean(dv)),
                    "min_d": float(min(dv)),
                    "cells_positive": int(sum(x > 0 for x in dv)),
                    "cells_at_least_margin": int(sum(x >= MARGIN for x in dv)),
                    "verdict": verdict,
                    "SUPERIOR": sup,
                    "NON_INFERIOR": non_inf,
                    "strongest_by_cell": s_map,
                    "d_by_cell": d_map,
                }
                if n_arms == 18:
                    entry["cells_where_new_gnn_exceeded_pub12_max"] = changed_cells
                bucket[str(y)] = entry
        cellwise_sets_p1[cand_name] = {
            "vs_new_6_hetero_gnn_arms": vs_new6,
            "vs_original_12_published_arms": vs_pub12,
            "vs_expanded_18_published_arms": vs_pub18,
        }

    p1_yearly_table: dict[str, dict] = {}
    for arm in p1_arm_names:
        yr_map = p1_yr_by_arm[arm]
        p1_yearly_table[arm] = {
            str(y): {"mf1": yr_map[y]["mf1"], "acc": yr_map[y]["acc"]} for y in EVAL_YEARS
        }
        p1_yearly_table[arm]["dev_2019_2022_mean"] = {
            "mf1": float(np.mean([yr_map[y]["mf1"] for y in (2019, 2020, 2021, 2022)])),
            "acc": float(np.mean([yr_map[y]["acc"] for y in (2019, 2020, 2021, 2022)])),
        }
        p1_yearly_table[arm]["all_2019_2023_mean"] = {
            "mf1": float(np.mean([yr_map[y]["mf1"] for y in EVAL_YEARS])),
            "acc": float(np.mean([yr_map[y]["acc"] for y in EVAL_YEARS])),
        }

    summary_p1 = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "protocol1_table2_published_gnn",
        "episode_count": 180,
        "parity_gate_gcn_2019Q1_s1234": parity_gate,
        "training_wall_seconds": p1_manifest["training_wall_seconds_by_net"],
        "yearly_arms": p1_yearly_table,
        "brace_family_yearly": {
            name: {str(y): {"mf1": d[y]["mf1"], "acc": d[y]["acc"]} for y in sorted(d)}
            for name, d in brace_yr.items()
        },
        "pairwise_comparisons": pairwise_p1,
        "cellwise_set_comparisons": cellwise_sets_p1,
    }
    (here / "summary_protocol1_published.json").write_text(
        json.dumps(summary_p1, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # --- Protocol 2 Aggregation ---
    p2_arm_names = sorted(next(iter(p2_eval["episodes"].values()))["arms"].keys())
    p2_ep_by_arm: dict[str, dict[str, tuple[float, float]]] = {
        arm: {ep_k: (float(ep_v["arms"][arm][0]), float(ep_v["arms"][arm][1])) for ep_k, ep_v in p2_eval["episodes"].items()}
        for arm in p2_arm_names
    }
    p2_yr_by_arm = {arm: aggregate_arm_by_year(p2_ep_by_arm[arm], EVAL_YEARS) for arm in p2_arm_names}

    p2_yearly_table: dict[str, dict] = {}
    for arm in p2_arm_names:
        yr_map = p2_yr_by_arm[arm]
        p2_yearly_table[arm] = {str(y): {"mf1": yr_map[y]["mf1"], "acc": yr_map[y]["acc"]} for y in EVAL_YEARS}
        p2_yearly_table[arm]["dev_2019_2022_mean"] = {
            "mf1": float(np.mean([yr_map[y]["mf1"] for y in (2019, 2020, 2021, 2022)])),
            "acc": float(np.mean([yr_map[y]["acc"] for y in (2019, 2020, 2021, 2022)])),
        }
        p2_yearly_table[arm]["all_2019_2023_mean"] = {
            "mf1": float(np.mean([yr_map[y]["mf1"] for y in EVAL_YEARS])),
            "acc": float(np.mean([yr_map[y]["acc"] for y in EVAL_YEARS])),
        }

    gnn_vs_mlp_p2 = {}
    for g_arm in ("GCN", "GraphSAGE", "BWGNN", "GPRGNN"):
        comp = pairwise_compare(p2_ep_by_arm[g_arm], p2_yr_by_arm[g_arm], p2_ep_by_arm["MLP"], p2_yr_by_arm["MLP"], EVAL_YEARS)
        dev_ds = [comp[str(y)]["mean_d"] for y in (2019, 2020, 2021, 2022)]
        gnn_vs_mlp_p2[g_arm] = {
            "dev_2019_2022_mean_d_gnn_minus_mlp": float(np.mean(dev_ds)),
            "heldout_2023_mean_d_gnn_minus_mlp": comp["2023"]["mean_d"],
            "by_year": comp,
        }

    brace_vs_p2 = {
        m_arm: pairwise_compare(stored_ep["BRACE"], brace_yr["BRACE"], p2_ep_by_arm[m_arm], p2_yr_by_arm[m_arm], EVAL_YEARS)
        for m_arm in ("MLP", "GCN", "GraphSAGE", "BWGNN", "GPRGNN", "support_LR", "persistence")
    }

    summary_p2 = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "protocol2_transductive_fewshot_sl_74d",
        "episode_count": 180,
        "hyperparams": p2_eval["hyperparams"],
        "wall_seconds_by_model": p2_eval["wall_seconds_by_model"],
        "yearly_arms": p2_yearly_table,
        "gnn_minus_mlp_paired": gnn_vs_mlp_p2,
        "brace_minus_protocol2_arms": brace_vs_p2,
    }
    (here / "summary_protocol2_transductive_sl.json").write_text(
        json.dumps(summary_p2, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # --- GPR-GNN Gamma Statistics ---
    alpha = 0.1
    init_gamma = [float(alpha * ((1.0 - alpha) ** k)) for k in range(10)] + [float((1.0 - alpha) ** 10)]
    p1_runs_dev = [v["gamma_epoch2000"] for v in gpr_p1["per_run"].values() if v["year"] in (2019, 2020, 2021, 2022)]
    p1_runs_23 = [v["gamma_epoch2000"] for v in gpr_p1["per_run"].values() if v["year"] == 2023]
    p1_sup_dev = [v["gamma_support"] for k, v in gpr_p1["per_episode_support_selected"].items() if int(k[:4]) in (2019, 2020, 2021, 2022)]
    p1_sup_23 = [v["gamma_support"] for k, v in gpr_p1["per_episode_support_selected"].items() if int(k[:4]) == 2023]

    p2_best_dev = [v["gamma_best"] for v in gpr_p2.values() if v["year"] in (2019, 2020, 2021, 2022)]
    p2_best_23 = [v["gamma_best"] for v in gpr_p2.values() if v["year"] == 2023]
    p2_last_dev = [v["gamma_last"] for v in gpr_p2.values() if v["year"] in (2019, 2020, 2021, 2022)]
    p2_last_23 = [v["gamma_last"] for v in gpr_p2.values() if v["year"] == 2023]

    gamma_stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "K": 10,
        "alpha_init": alpha,
        "ppr_init_gamma": init_gamma,
        "protocol1_published_70d": {
            "dev_2019_2022_epoch2000_runs": summarize_gamma_vectors(p1_runs_dev),
            "heldout_2023_epoch2000_runs": summarize_gamma_vectors(p1_runs_23),
            "dev_2019_2022_support_selected_episodes": summarize_gamma_vectors(p1_sup_dev),
            "heldout_2023_support_selected_episodes": summarize_gamma_vectors(p1_sup_23),
        },
        "protocol2_transductive_sl_74d": {
            "dev_2019_2022_best_val_episodes": summarize_gamma_vectors(p2_best_dev),
            "heldout_2023_best_val_episodes": summarize_gamma_vectors(p2_best_23),
            "dev_2019_2022_epoch300_episodes": summarize_gamma_vectors(p2_last_dev),
            "heldout_2023_epoch300_episodes": summarize_gamma_vectors(p2_last_23),
        },
    }
    (here / "gpr_gamma_stats.json").write_text(
        json.dumps(gamma_stats, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # --- Per-Year Comparison CSV ---
    csv_rows: list[dict] = []

    def add_row(protocol: str, group: str, method: str, yr_data: dict[int, tuple[float, float]]) -> None:
        dev_mf1 = float(np.mean([yr_data[y][0] for y in (2019, 2020, 2021, 2022)]))
        dev_acc = float(np.mean([yr_data[y][1] for y in (2019, 2020, 2021, 2022)]))
        br_dev = float(np.mean([brace_yr["BRACE"][y]["mf1"] for y in (2019, 2020, 2021, 2022)]))
        has_23 = 2023 in yr_data
        row = {
            "protocol": protocol,
            "group": group,
            "method": method,
            "y2019_mf1": f"{yr_data[2019][0]:.4f}",
            "y2019_acc": f"{yr_data[2019][1]:.4f}",
            "y2020_mf1": f"{yr_data[2020][0]:.4f}",
            "y2020_acc": f"{yr_data[2020][1]:.4f}",
            "y2021_mf1": f"{yr_data[2021][0]:.4f}",
            "y2021_acc": f"{yr_data[2021][1]:.4f}",
            "y2022_mf1": f"{yr_data[2022][0]:.4f}",
            "y2022_acc": f"{yr_data[2022][1]:.4f}",
            "dev19_22_mf1": f"{dev_mf1:.4f}",
            "dev19_22_acc": f"{dev_acc:.4f}",
            "y2023_mf1": f"{yr_data[2023][0]:.4f}" if has_23 else "",
            "y2023_acc": f"{yr_data[2023][1]:.4f}" if has_23 else "",
            "brace_minus_method_dev_mf1": f"{br_dev - dev_mf1:+.4f}",
            "brace_minus_method_2023_mf1": f"{brace_yr['BRACE'][2023]['mf1'] - yr_data[2023][0]:+.4f}" if has_23 else "",
        }
        csv_rows.append(row)

    for ref_arm in ("TGAR_support", "HFT_support", "GCN_support", "GAT_support"):
        add_row("Protocol1_Published", "published_homophilic_gnn", ref_arm, TABLE2_REFERENCE[ref_arm])
    for new_arm in (
        "GraphSAGE_support", "GraphSAGE_last", "GraphSAGE_oracle", "GraphSAGE+R2", "M1+GraphSAGE",
        "BWGNN_support", "BWGNN_last", "BWGNN_oracle", "BWGNN+R2", "M1+BWGNN",
        "GPRGNN_support", "GPRGNN_last", "GPRGNN_oracle", "GPRGNN+R2", "M1+GPRGNN",
    ):
        grp = "new_hetero_spectral_gnn" if not ("+R" in new_arm or "M1+" in new_arm or "oracle" in new_arm) else "new_gnn_diagnostic_or_recal"
        add_row("Protocol1_Published", grp, new_arm, {y: (p1_yr_by_arm[new_arm][y]["mf1"], p1_yr_by_arm[new_arm][y]["acc"]) for y in EVAL_YEARS})
    for tab_arm in ("LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf"):
        add_row("Protocol1_Published", "published_tabular", tab_arm, TABLE2_REFERENCE[tab_arm])
    for simple_arm in ("persistence", "support_LR", "M1"):
        add_row("Protocol1_Published", "reference_baseline", simple_arm, {y: (p1_yr_by_arm[simple_arm][y]["mf1"], p1_yr_by_arm[simple_arm][y]["acc"]) for y in EVAL_YEARS})
    for ours_arm in ("BRACE", "BRACE-2.6", "BRACE-LimiX", "BRACE-Ultra-Bank_15c", "BRACE-Ultra-Bank_18c"):
        add_row("BRACE_Family", "ours", ours_arm, {y: (brace_yr[ours_arm][y]["mf1"], brace_yr[ours_arm][y]["acc"]) for y in brace_yr[ours_arm]})
    for p2_arm in ("MLP", "GCN", "GraphSAGE", "BWGNN", "GPRGNN", "MLP_last", "GCN_last", "GraphSAGE_last", "BWGNN_last", "GPRGNN_last"):
        add_row("Protocol2_Transductive_SL", "transductive_fewshot_sl", p2_arm, {y: (p2_yr_by_arm[p2_arm][y]["mf1"], p2_yr_by_arm[p2_arm][y]["acc"]) for y in EVAL_YEARS})

    fieldnames = list(csv_rows[0].keys())
    with (here / "per_year_comparison.csv").open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    print("SUMMARIES_BUILT_OK")


if __name__ == "__main__":
    main()
