"""Local summary for LimiX-16M interbank single-backbone and 9-component BRACE-LimiX stack."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "interbank-rating"
sys.path.insert(0, str(PROJECT / "frozen" / "BRACE_2023_20260928"))
import brace_stack as K  # noqa: E402
import mainline_m1 as M  # noqa: E402

DEV_YEARS = (2019, 2020, 2021, 2022)
ALL_YEARS = (2019, 2020, 2021, 2022, 2023)
STRUCTURES = ("lag", "sl", "hs1", "hssl")
DECODERS = ("Dinf", "BCTS+Wopt10")
CPU_NAMES = ("SLP0", "SLPr", "M2_0", "M2r", "Gplain")
LIMIX_COMPONENTS = ("SLP0", "SLPr", "M2_0", "M2r", "LimiX-lag", "LimiX-sl", "LimiX-hs1", "Gplain", "LimiX-hssl")
PUBLISHED_ARMS = (
    "TGAR_last", "TGAR_support", "HFT_last", "HFT_support",
    "GCN_last", "GCN_support", "GAT_last", "GAT_support",
    "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def macro_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    return K.macro_f1(pred, truth)


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return K.accuracy(pred, truth)


def mean_vals(xs: list[float]) -> float:
    total = 0.0
    for x in xs:
        total += float(x)
    return total / len(xs)


def aggregate_year(episodes_scores: dict[str, tuple[float, float]], year: int) -> dict:
    keys = [k for k in sorted(episodes_scores) if k.startswith(f"{year}Q")]
    cells = {}
    for rs in M.MODEL_SEEDS:
        for s in M.SUPPORT_SEEDS:
            vals = [episodes_scores[f"{year}Q{q}__{rs}__{s}"] for q in (1, 2, 3, 4)]
            cells[f"{rs}/{s}"] = {
                "macro_f1": mean_vals([v[0] for v in vals]),
                "accuracy": mean_vals([v[1] for v in vals]),
            }
    return {
        "episodes": len(keys),
        "macro_f1": mean_vals([v["macro_f1"] for v in cells.values()]),
        "accuracy": mean_vals([v["accuracy"] for v in cells.values()]),
        "cells": cells,
    }


def compare_cells(cand_year: dict, ref_year: dict) -> dict:
    d = {cell: cand_year["cells"][cell]["macro_f1"] - ref_year["cells"][cell]["macro_f1"] for cell in cand_year["cells"]}
    vals = list(d.values())
    return {
        "mean_d": mean_vals(vals),
        "cells_positive": sum(v > 0 for v in vals),
        "cells_at_least_margin": sum(v >= -0.005 for v in vals),
        "min_d": min(vals),
        "d_by_cell": d,
    }


def compare_cellwise_max(cand_year: dict, arm_years: dict[str, dict]) -> dict:
    d, strongest = {}, {}
    for cell in cand_year["cells"]:
        best_arm = max(arm_years, key=lambda a: arm_years[a]["cells"][cell]["macro_f1"])
        d[cell] = cand_year["cells"][cell]["macro_f1"] - arm_years[best_arm]["cells"][cell]["macro_f1"]
        strongest[cell] = best_arm
    vals = list(d.values())
    return {
        "mean_d": mean_vals(vals),
        "cells_positive": sum(v > 0 for v in vals),
        "cells_at_least_margin": sum(v >= -0.005 for v in vals),
        "min_d": min(vals),
        "d_by_cell": d,
        "strongest_by_cell": strongest,
    }


def load_arms_scores(arms_json_path: Path, years: tuple[int, ...]) -> tuple[dict, dict]:
    doc = json.loads(arms_json_path.read_text(encoding="utf-8"))
    npz = np.load(arms_json_path.with_suffix(".npz"))
    by_year = {y: {} for y in years}
    order = doc["arm_order"]
    for y in years:
        for arm in order:
            ep_scores = {}
            for q in (1, 2, 3, 4):
                t = f"{y}Q{q}"
                for rs in M.MODEL_SEEDS:
                    for s in M.SUPPORT_SEEDS:
                        key = f"{t}__{rs}__{s}"
                        if key in doc["arms"][arm]["episodes"]:
                            vals = doc["arms"][arm]["episodes"][key]
                            ep_scores[key] = (float(vals[0]), float(vals[1]))
            if len(ep_scores) == 36:
                by_year[y][arm] = aggregate_year(ep_scores, y)
    return by_year, {k: npz[k] for k in npz.files if k.startswith("truth__")}


def load_cpu_and_limix(limix_dir: Path, years: tuple[int, ...]) -> tuple[dict, dict, dict]:
    dev_cpu = PROJECT / "results/raw/runs/brace_dev_20260925_170858/out"
    ref23_cpu = PROJECT / "results/raw/runs/ref2023brace26_20261003T000004Z/brace26/output/cpu_2023_arrays.npz"
    comp, cpu_recs, limix_recs = {}, {}, {}
    for y in years:
        cpu_npz = ref23_cpu if y == 2023 else dev_cpu / f"cpu_{y}_arrays.npz"
        lim_rec_p = limix_dir / f"limix_{y}.json"
        lim_npz_p = limix_dir / f"limix_{y}_arrays.npz"
        lim_rec = json.loads(lim_rec_p.read_text(encoding="utf-8"))
        if sha256_file(lim_npz_p) != lim_rec["arrays_sha256"]:
            raise RuntimeError(f"limix_{y}: arrays_sha256 mismatch")
        if sha256_file(cpu_npz) != lim_rec["cpu_arrays_sha256"]:
            raise RuntimeError(f"limix_{y}: cpu_arrays_sha256 mismatch")
        with np.load(cpu_npz) as z:
            for k in z.files:
                comp[k] = z[k]
        with np.load(lim_npz_p) as z:
            for k in z.files:
                comp[k] = z[k]
        limix_recs[str(y)] = lim_rec
        cpu_recs[str(y)] = str(cpu_npz.relative_to(ROOT))
    return comp, cpu_recs, limix_recs


def run_brace_limix_stack(comp: dict, years: tuple[int, ...]) -> tuple[dict, dict, dict]:
    def get_posts(prefix_lr: str, prefix_limix: str, key: str) -> list:
        return [comp[f"{prefix_limix if n.startswith('LimiX') else prefix_lr}__{n}__{key}"] for n in LIMIX_COMPONENTS]

    keys = sorted(k.split("__", 2)[2] for k in comp if k.startswith("q__SLP0__") and int(k.split("__")[2][:4]) in years)
    quarters = sorted({k.split("__")[0] for k in keys})
    arrays, episodes = {}, {}
    ep_scores_by_year = {y: {} for y in years}
    for key in keys:
        t, rs, s = key.split("__")
        prev_t = M.previous_quarter(t)
        ys = comp[f"ys__{t}__{s}"].astype(np.int64)
        if prev_t in quarters:
            prev_posts = get_posts("q", "q", f"{prev_t}__{rs}__{s}")
            prev_y = comp[f"truthq__{prev_t}__{s}"].astype(np.int64)
        else:
            prev_posts, prev_y = None, None
        res = K.stack_episode(get_posts("q", "q", key), get_posts("o", "o", key), ys, prev_posts, prev_y, "frozen")
        truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
        mf1, acc = macro_f1(res["pred"], truth), accuracy(res["pred"], truth)
        arrays[f"pred__{key}"] = res["pred"].astype(np.int8)
        ep_scores_by_year[int(t[:4])][key] = (mf1, acc)
        episodes[key] = {
            "mf1": mf1,
            "acc": acc,
            "weights": res["weights"],
            "chosen_c": res["chosen_c"],
            "both_rows": res["both_rows"],
            "kkt_support": res["weights_certificate"]["kkt_support"],
            "bcts_grad": res["bcts"].get("grad", 0.0),
        }
    yearly = {y: aggregate_year(ep_scores_by_year[y], y) for y in years}
    return arrays, episodes, yearly


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limix-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comp, cpu_recs, limix_recs = load_cpu_and_limix(args.limix_dir, ALL_YEARS)

    # 1. Single-backbone decoding across all 4 structures x 2 decoders x 2019-2023.
    single_yearly = {y: {} for y in ALL_YEARS}
    for y in ALL_YEARS:
        for st in STRUCTURES:
            for dec in DECODERS:
                ep_scores = {}
                for q in (1, 2, 3, 4):
                    t = f"{y}Q{q}"
                    for rs in M.MODEL_SEEDS:
                        for s in M.SUPPORT_SEEDS:
                            key = f"{t}__{rs}__{s}"
                            pred = comp[f"pred__{st}__{dec}__{key}"].astype(np.int64)
                            truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
                            ep_scores[key] = (macro_f1(pred, truth), accuracy(pred, truth))
                single_yearly[y][f"{st}+{dec}"] = aggregate_year(ep_scores, y)

    # 2. Full 9-component BRACE-LimiX on 2019-2022 and 2019-2023 (note 2019Q1 has fallback both_rows=False; 2023 follows prev=2022Q4 identical to 2019-2023).
    arrays_all, episodes_all, brace_limix_yearly = run_brace_limix_stack(comp, ALL_YEARS)
    np.savez_compressed(args.output_dir / "brace_limix_all_arrays.npz", **arrays_all)

    arms_dev, _ = load_arms_scores(PROJECT / "results/dev/arms_dev.json", DEV_YEARS)
    arms_23, _ = load_arms_scores(PROJECT / "results/holdout2023/arms/arms_fdic_y2023.json", (2023,))
    arms_all = {**arms_dev, **arms_23}

    # Include TabPFN-v2 single-backbone reference from tabpfn_{year}_arrays.npz for direct decoder comparison.
    v2_ref = {y: {} for y in ALL_YEARS}
    dev_cpu = PROJECT / "results/raw/runs/brace_dev_20260925_170858/out"
    for y in ALL_YEARS:
        tab_npz = PROJECT / "results/raw/runs/fdic_y2023_20260928_023517/pulled/brace/out/tabpfn_2023_arrays.npz" if y == 2023 else dev_cpu / f"tabpfn_{y}_arrays.npz"
        with np.load(tab_npz) as tz:
            for st in STRUCTURES:
                dinf_ep, bcts_ep = {}, {}
                for q in (1, 2, 3, 4):
                    t = f"{y}Q{q}"
                    for rs in M.MODEL_SEEDS:
                        for s in M.SUPPORT_SEEDS:
                            key = f"{t}__{rs}__{s}"
                            post = tz[f"q__TabPFN-{st}__{key}"]
                            oof = tz[f"o__TabPFN-{st}__{key}"]
                            ys = comp[f"ys__{t}__{s}"].astype(np.int64)
                            truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
                            dinf_ep[key] = (macro_f1(post.argmax(axis=1), truth), accuracy(post.argmax(axis=1), truth))
                            cal, _ = K.bcts_exact(post, oof, ys)
                            wpred, _ = K.wopt(cal)
                            bcts_ep[key] = (macro_f1(wpred, truth), accuracy(wpred, truth))
                v2_ref[y][f"{st}+Dinf"] = aggregate_year(dinf_ep, y)
                v2_ref[y][f"{st}+BCTS+Wopt10"] = aggregate_year(bcts_ep, y)

    # Also load BRACE-2.6 yearly if present.
    brace26_yearly = {}
    b26_dev = PROJECT / "results/brace26/formal/brace_frozen_arrays.npz"
    b26_23 = PROJECT / "results/raw/runs/ref2023brace26_20261003T000004Z/brace26/output/brace_frozen_arrays.npz"
    for p, ys_list in ((b26_dev, DEV_YEARS), (b26_23, (2023,))):
        if p.is_file():
            with np.load(p) as bz:
                for y in ys_list:
                    ep = {}
                    for q in (1, 2, 3, 4):
                        t = f"{y}Q{q}"
                        for rs in M.MODEL_SEEDS:
                            for s in M.SUPPORT_SEEDS:
                                key = f"{t}__{rs}__{s}"
                                pred = bz[f"pred__{key}"].astype(np.int64)
                                truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
                                ep[key] = (macro_f1(pred, truth), accuracy(pred, truth))
                    brace26_yearly[y] = aggregate_year(ep, y)

    yearly_report = {}
    for y in ALL_YEARS:
        bl = brace_limix_yearly[y]
        br = arms_all[y]["brace"]
        pub_set = {a: arms_all[y][a] for a in PUBLISHED_ARMS if a in arms_all[y]}
        entry = {
            "scope": "development" if y in DEV_YEARS else "posthoc_descriptive_2023",
            "BRACE_LimiX": {"macro_f1": bl["macro_f1"], "accuracy": bl["accuracy"], "cells": bl["cells"]},
            "BRACE_v2": {"macro_f1": br["macro_f1"], "accuracy": br["accuracy"]},
            "vs_BRACE_v2": compare_cells(bl, br),
            "vs_published_max": compare_cellwise_max(bl, pub_set),
            "single_backbone": {},
        }
        if y in brace26_yearly:
            entry["BRACE_2_6"] = {"macro_f1": brace26_yearly[y]["macro_f1"], "accuracy": brace26_yearly[y]["accuracy"]}
            entry["vs_BRACE_2_6"] = compare_cells(bl, brace26_yearly[y])
        for arm_name, stat in single_yearly[y].items():
            entry["single_backbone"][arm_name] = {
                "macro_f1": stat["macro_f1"],
                "accuracy": stat["accuracy"],
                "v2_macro_f1": v2_ref[y][arm_name]["macro_f1"],
                "vs_v2": compare_cells(stat, v2_ref[y][arm_name]),
                "vs_BRACE_v2": compare_cells(stat, br),
            }
        yearly_report[str(y)] = entry

    summary = {
        "years": list(ALL_YEARS),
        "components": list(LIMIX_COMPONENTS),
        "cpu_sources": cpu_recs,
        "max_kkt_support": max(e["kkt_support"] for e in episodes_all.values()),
        "max_bcts_grad": max(e["bcts_grad"] for e in episodes_all.values()),
        "yearly": yearly_report,
        "episodes": episodes_all,
    }
    (args.output_dir / "bank_limix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("Year | Scope | BRACE-LimiX | BRACE(v2) | BRACE-2.6 | d vs v2 | d vs pub_max")
    for y_str, r in yearly_report.items():
        b26 = f"{r['BRACE_2_6']['macro_f1']:.4f}" if "BRACE_2_6" in r else "N/A"
        print(
            f"{y_str} | {r['scope']:23s} | {r['BRACE_LimiX']['macro_f1']:.4f}      | "
            f"{r['BRACE_v2']['macro_f1']:.4f}    | {b26:9s} | "
            f"{r['vs_BRACE_v2']['mean_d']:+.4f} ({r['vs_BRACE_v2']['cells_positive']}/9) | "
            f"{r['vs_published_max']['mean_d']:+.4f} ({r['vs_published_max']['cells_positive']}/9)"
        )


if __name__ == "__main__":
    main()
