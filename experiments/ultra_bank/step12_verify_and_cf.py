"""Step 1 & Step 2: Baseline reproduction verification and Cross-Foundation Certified Stacking (2019-2022 dev ONLY).

HARD CONSTRAINTS:
- Strictly 2016Q1-2022Q4 data and 2019-2022 development episodes (144 episodes).
- ZERO 2023 access, ZERO FDIC access.
- Unchanged `brace_stack.stack_episode` (mode='frozen', KKT <= 1e-7, BCTS grad <= 1e-6, Wopt10).
"""
from __future__ import annotations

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
FROZEN_DIR = WORKSPACE / "interbank-rating" / "frozen" / "BRACE26_20260929"

YEARS = (2019, 2020, 2021, 2022)
QUARTERS = tuple(f"{y}Q{q}" for y in YEARS for q in (1, 2, 3, 4))
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
CPU_NAMES = ("SLP0", "SLPr", "M2_0", "M2r", "Gplain")
STRUCTURES_4 = ("lag", "sl", "hs1", "hssl")
STRUCTURES_3 = ("lag", "sl", "hs1")


def assert_clean_path(path: Path) -> Path:
    s = str(path).lower()
    if "2023" in s or "fdic" in s:
        raise RuntimeError(f"FORBIDDEN PATH BLOCKED: {path}")
    return path


assert_clean_path(FROZEN_DIR)
sys.path.insert(0, str(FROZEN_DIR))
import brace_stack as K  # noqa: E402


def previous_quarter(quarter: str) -> str:
    year, q = map(int, quarter.split("Q"))
    return f"{year}Q{q - 1}" if q > 1 else f"{year - 1}Q4"


def sha256_file(path: Path) -> str:
    assert_clean_path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all_components() -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load all 2019-2022 development posteriors into a unified component dictionary."""
    cpu_v2_dir = assert_clean_path(
        WORKSPACE / "interbank-rating/results/raw/runs/brace_dev_20260925_170858/out"
    )
    v26_dir = assert_clean_path(
        WORKSPACE / "brace26/pulled/brace26_20260929T184903Z/output_final"
    )
    v25_dir = assert_clean_path(
        WORKSPACE / "followup/pulled/brace25_20260929T053411Z/output_final"
    )
    limix_dir = assert_clean_path(WORKSPACE / "followup/limix_exp/outputs/bank_out")
    tabicl_dir = assert_clean_path(
        WORKSPACE / "followup/pulled/new_tfm_20260928_235348/output"
    )
    series_dir = assert_clean_path(
        WORKSPACE / "followup/pulled/tabpfn_series_20260929T135219Z/results"
    )
    graph_v2_dir = assert_clean_path(
        WORKSPACE / "followup/pulled/tabpfn_graph_20260929_000248/output"
    )

    comp: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}

    for y in YEARS:
        # 1. CPU 5 components + episode metadata
        p_cpu = assert_clean_path(cpu_v2_dir / f"cpu_{y}_arrays.npz")
        hashes[f"cpu_{y}"] = sha256_file(p_cpu)
        with np.load(p_cpu) as z:
            for k in z.files:
                if k.startswith(("q__", "o__", "ys__", "truthq__", "support__", "query__", "fold__", "prev__")):
                    comp[k] = z[k]

        # 2. TabPFN-v2 (4 structures)
        p_v2 = assert_clean_path(cpu_v2_dir / f"tabpfn_{y}_arrays.npz")
        hashes[f"v2_{y}"] = sha256_file(p_v2)
        with np.load(p_v2) as z:
            for k in z.files:
                for st in STRUCTURES_4:
                    m = f"__TabPFN-{st}__"
                    if m in k:
                        comp[k.replace(m, f"__TabPFN-v2-{st}__")] = z[k]

        # 3. TabPFN-2.5 (4 structures)
        p_v25 = assert_clean_path(v25_dir / f"tabpfn_{y}_arrays.npz")
        hashes[f"v25_{y}"] = sha256_file(p_v25)
        with np.load(p_v25) as z:
            for k in z.files:
                for st in STRUCTURES_4:
                    m = f"__TabPFN-{st}__"
                    if m in k:
                        comp[k.replace(m, f"__TabPFN-v25-{st}__")] = z[k]

        # 4. TabPFN-2.6 (4 structures)
        p_v26 = assert_clean_path(v26_dir / f"tabpfn_{y}_arrays.npz")
        hashes[f"v26_{y}"] = sha256_file(p_v26)
        with np.load(p_v26) as z:
            for k in z.files:
                for st in STRUCTURES_4:
                    m = f"__TabPFN-{st}__"
                    if m in k:
                        comp[k.replace(m, f"__TabPFN-v26-{st}__")] = z[k]

        # 5. LimiX-16M (4 structures)
        p_limix = assert_clean_path(limix_dir / f"limix_{y}_arrays.npz")
        hashes[f"limix_{y}"] = sha256_file(p_limix)
        with np.load(p_limix) as z:
            for k in z.files:
                if k.startswith(("q__LimiX-", "o__LimiX-")):
                    comp[k] = z[k]

        # 6. TabICL (3 structures: lag, sl, hs1)
        p_ticl = assert_clean_path(tabicl_dir / f"new_tfm_tabicl_{y}_arrays.npz")
        if p_ticl.exists():
            hashes[f"tabicl_{y}"] = sha256_file(p_ticl)
            with np.load(p_ticl) as z:
                if y == 2019:
                    sample_keys = sorted(k for k in z.files if k.startswith(("q__", "o__")))[:6]
                    print("TabICL sample keys:", sample_keys)
                for k in z.files:
                    if k.startswith(("q__", "o__")):
                        # Normalize prefix to q__TabICL-{st}__{key}
                        parts = k.split("__")
                        if len(parts) == 5 and parts[0] in ("q", "o"):
                            prefix, tag, qtr, rs, s = parts
                            st = tag.split("-")[-1]
                            comp[f"{prefix}__TabICL-{st}__{qtr}__{rs}__{s}"] = z[k]

        # 7. TabPFN v3 & v3.5 (C4, C5)
        for code, vtag in (("C4", "v3"), ("C5", "v35")):
            p_ser = assert_clean_path(series_dir / f"series_{code}_{y}_arrays.npz")
            if p_ser.exists():
                hashes[f"{vtag}_{y}"] = sha256_file(p_ser)
                with np.load(p_ser) as z:
                    if y == 2019 and code == "C4":
                        sample_keys = sorted(k for k in z.files if k.startswith(("q__", "o__")))[:6]
                        print("Series C4 sample keys:", sample_keys)
                    for k in z.files:
                        if k.startswith(("q__", "o__")):
                            parts = k.split("__")
                            if len(parts) == 5 and parts[0] in ("q", "o"):
                                prefix, tag, qtr, rs, s = parts
                                st = tag.split("-")[-1]
                                comp[f"{prefix}__TabPFN-{vtag}-{st}__{qtr}__{rs}__{s}"] = z[k]

        # 8. Prior unweighted tabpfn_graph (v2, lag+1hop unweighted)
        p_g = assert_clean_path(graph_v2_dir / f"tabpfn_graph_{y}_arrays.npz")
        if p_g.exists():
            hashes[f"graph_v2_{y}"] = sha256_file(p_g)
            with np.load(p_g) as z:
                for k in z.files:
                    if k.startswith(("q__TabPFN-graph__", "o__TabPFN-graph__")):
                        comp[k] = z[k]

    return comp, hashes


def g8s_order(tfm_prefix: str) -> tuple[str, ...]:
    """Exact G8S component ordering from run_brace.py."""
    return (
        "SLP0",
        "SLPr",
        "M2_0",
        "M2r",
        f"{tfm_prefix}-lag",
        f"{tfm_prefix}-sl",
        f"{tfm_prefix}-hs1",
        "Gplain",
        f"{tfm_prefix}-hssl",
    )


def evaluate_stack(comp: dict[str, np.ndarray], components: tuple[str, ...]) -> dict:
    keys = sorted(
        f"{t}__{rs}__{s}"
        for t in QUARTERS
        for rs in MODEL_SEEDS
        for s in SUPPORT_SEEDS
    )
    assert len(keys) == 144
    q_set = set(QUARTERS)

    def posts(prefix: str, key: str) -> list[np.ndarray]:
        return [comp[f"{prefix}__{name}__{key}"] for name in components]

    episodes = {}
    preds = {}
    weights_mat = []
    max_kkt = 0.0
    max_bcts = 0.0

    for key in keys:
        t, rs, s = key.split("__")
        prev_t = previous_quarter(t)
        ys = comp[f"ys__{t}__{s}"].astype(np.int64)
        if prev_t in q_set:
            prev_posts = posts("q", f"{prev_t}__{rs}__{s}")
            prev_y = comp[f"truthq__{prev_t}__{s}"].astype(np.int64)
        else:
            prev_posts, prev_y = None, None

        res = K.stack_episode(posts("q", key), posts("o", key), ys, prev_posts, prev_y, "frozen")
        truth = comp[f"truthq__{t}__{s}"].astype(np.int64)
        pred = res["pred"]
        preds[key] = pred
        mf1 = K.macro_f1(pred, truth)
        acc = K.accuracy(pred, truth)
        kkt = max(
            res["weights_certificate"]["kkt_support"],
            res["weights_certificate"]["kkt_rest"] or 0.0,
        )
        bcts_g = res["bcts"]["grad"]
        max_kkt = max(max_kkt, kkt)
        max_bcts = max(max_bcts, bcts_g)
        weights_mat.append(res["weights"])
        episodes[key] = {
            "mf1": mf1,
            "acc": acc,
            "weights": res["weights"],
            "kkt": kkt,
            "bcts_grad": bcts_g,
            "chosen_c": res["chosen_c"],
            "both_rows": res["both_rows"],
        }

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
        "mean_weights": mean_weights,
        "active_freq": active_freq,
        "episodes": episodes,
        "preds": preds,
    }


def compare_pair(cand: dict, ref: dict) -> dict:
    """Compare candidate vs reference across 144 episodes and 12 cells/year (quarter x support_seed, averaged over 3 model seeds)."""
    annual_diff = {
        str(y): cand["yearly"][str(y)]["mf1"] - ref["yearly"][str(y)]["mf1"]
        for y in YEARS
    }
    # In BRACE protocol: 36 episodes/year = 4 quarters x 3 support_seeds x 3 model_seeds (or 36 episode cells).
    # Let's compute BOTH 144 episode wins (36/year) AND 48 (quarter, support_seed) cell wins (12/year).
    ep_pos_by_year = {}
    ep_neg_by_year = {}
    cell12_pos_by_year = {}
    for y in YEARS:
        yk = [k for k in cand["episodes"] if k.startswith(str(y))]
        ep_pos_by_year[str(y)] = sum(cand["episodes"][k]["mf1"] > ref["episodes"][k]["mf1"] for k in yk)
        ep_neg_by_year[str(y)] = sum(cand["episodes"][k]["mf1"] < ref["episodes"][k]["mf1"] for k in yk)
        pos12 = 0
        for q in (1, 2, 3, 4):
            qtr = f"{y}Q{q}"
            for s in SUPPORT_SEEDS:
                d = sum(
                    cand["episodes"][f"{qtr}__{rs}__{s}"]["mf1"]
                    - ref["episodes"][f"{qtr}__{rs}__{s}"]["mf1"]
                    for rs in MODEL_SEEDS
                ) / 3.0
                if d > 0:
                    pos12 += 1
        cell12_pos_by_year[str(y)] = pos12

    return {
        "mean_mf1_diff": sum(annual_diff.values()) / 4.0,
        "mean_acc_diff": cand["mean_acc"] - ref["mean_acc"],
        "worst_year_mf1_diff": min(annual_diff.values()),
        "annual_mf1_diff": annual_diff,
        "ep_wins_of_36_by_year": ep_pos_by_year,
        "ep_wins_of_144": sum(ep_pos_by_year.values()),
        "ep_losses_of_144": sum(ep_neg_by_year.values()),
        "q_support_wins_of_12_by_year": cell12_pos_by_year,
        "q_support_wins_of_48": sum(cell12_pos_by_year.values()),
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp, hashes = load_all_components()
    print(f"Loaded {len(comp)} arrays in {time.monotonic() - t0:.2f}s")

    # Verify against arms_dev.json / arms_dev.npz
    arms_json = assert_clean_path(WORKSPACE / "interbank-rating/results/dev/arms_dev.json")
    arms_rec = json.loads(arms_json.read_text(encoding="utf-8"))
    assert arms_rec["years"] == list(YEARS), f"Unexpected years in arms_dev: {arms_rec['years']}"

    configs: dict[str, tuple[str, ...]] = {
        "BRACE_v2": g8s_order("TabPFN-v2"),
        "BRACE_25": g8s_order("TabPFN-v25"),
        "BRACE_LimiX": g8s_order("LimiX"),
        "BRACE_26": g8s_order("TabPFN-v26"),
        # Cross-Foundation combinations
        "CF_13_v26_LimiX_CPU": (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
        ),
        "CF_17_v26_LimiX_v2_CPU": (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v2-{st}" for st in STRUCTURES_4),
        ),
        "CF_17_v26_LimiX_v25_CPU": (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v25-{st}" for st in STRUCTURES_4),
        ),
        "CF_21_v26_LimiX_v25_v2_CPU": (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v25-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v2-{st}" for st in STRUCTURES_4),
        ),
    }

    # Add optional TabICL / v3 / v3.5 / prior graph_v2 if present
    if f"q__TabICL-lag__2019Q1__0__43" in comp:
        configs["BRACE_TabICL_3st"] = (*CPU_NAMES, *(f"TabICL-{st}" for st in STRUCTURES_3))
        configs["CF_16_v26_LimiX_TabICL_CPU"] = (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabICL-{st}" for st in STRUCTURES_3),
        )
    if f"q__TabPFN-v3-lag__2019Q1__0__43" in comp:
        configs["CF_16_v26_LimiX_v3_CPU"] = (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v3-{st}" for st in STRUCTURES_3),
        )
    if f"q__TabPFN-v35-lag__2019Q1__0__43" in comp:
        configs["CF_16_v26_LimiX_v35_CPU"] = (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            *(f"TabPFN-v35-{st}" for st in STRUCTURES_3),
        )
    if f"q__TabPFN-graph__2019Q1__0__43" in comp:
        configs["BRACE_26_plus_old_graph_v2"] = (*g8s_order("TabPFN-v26"), "TabPFN-graph")
        configs["CF_14_v26_LimiX_CPU_old_graph_v2"] = (
            *CPU_NAMES,
            *(f"TabPFN-v26-{st}" for st in STRUCTURES_4),
            *(f"LimiX-{st}" for st in STRUCTURES_4),
            "TabPFN-graph",
        )

    results = {}
    for name, comps in configs.items():
        ts = time.monotonic()
        res = evaluate_stack(comp, comps)
        results[name] = res
        yr_str = ", ".join(f"{y}: {res['yearly'][str(y)]['mf1']:.4f}" for y in YEARS)
        print(
            f"[{name:32s}] ({res['n_components']:2d}c) "
            f"4yr MF1={res['mean_mf1']:.6f} Acc={res['mean_acc']:.6f} | {yr_str} "
            f"| kkt={res['max_kkt']:.2e} bcts={res['max_bcts_grad']:.2e} ({time.monotonic()-ts:.2f}s)"
        )

    # Exact baseline verification against arms_dev.npz for BRACE_v2
    brace_arms_ep = arms_rec["arms"]["brace"]["episodes"]
    max_diff_arms = max(
        abs(results["BRACE_v2"]["episodes"][k]["mf1"] - brace_arms_ep[k][0])
        for k in results["BRACE_v2"]["episodes"]
    )
    print(f"\nVerification vs arms_dev.json['brace']: max_abs_diff = {max_diff_arms:.3e}")
    assert max_diff_arms <= 1e-12, f"BRACE_v2 mismatch vs arms_dev: {max_diff_arms}"

    # Summarize comparisons vs BRACE_26 and BRACE_v2
    summary_out = {
        "input_sha256": hashes,
        "arms_dev_brace_max_abs_diff": max_diff_arms,
        "models": {},
    }
    for name, res in results.items():
        # Family weight aggregation
        fam_w: dict[str, float] = {}
        for cname, w in res["mean_weights"].items():
            if cname in CPU_NAMES:
                fam = "CPU_5"
            elif cname.startswith("TabPFN-v26-"):
                fam = "TabPFN-2.6"
            elif cname.startswith("LimiX-"):
                fam = "LimiX-16M"
            elif cname.startswith("TabPFN-v25-"):
                fam = "TabPFN-2.5"
            elif cname.startswith("TabPFN-v2-"):
                fam = "TabPFN-v2"
            elif cname.startswith("TabICL-"):
                fam = "TabICL"
            elif cname.startswith("TabPFN-v3-"):
                fam = "TabPFN-v3"
            elif cname.startswith("TabPFN-v35-"):
                fam = "TabPFN-v3.5"
            else:
                fam = cname
            fam_w[fam] = fam_w.get(fam, 0.0) + w

        summary_out["models"][name] = {
            "n_components": res["n_components"],
            "components": res["components"],
            "mean_mf1": res["mean_mf1"],
            "mean_acc": res["mean_acc"],
            "yearly": res["yearly"],
            "max_kkt": res["max_kkt"],
            "max_bcts_grad": res["max_bcts_grad"],
            "family_mean_weights": fam_w,
            "component_mean_weights": res["mean_weights"],
            "component_active_freq": res["active_freq"],
            "vs_BRACE_26": compare_pair(res, results["BRACE_26"]),
            "vs_BRACE_v2": compare_pair(res, results["BRACE_v2"]),
        }

    out_json = OUT_DIR / "step12_cross_foundation_results.json"
    out_json.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {out_json}")

    for cname in ("CF_13_v26_LimiX_CPU", "CF_17_v26_LimiX_v2_CPU", "CF_17_v26_LimiX_v25_CPU", "CF_16_v26_LimiX_TabICL_CPU"):
        if cname in summary_out["models"]:
            m = summary_out["models"][cname]
            print(f"\n--- {cname} ---")
            print("  Family weights:", {k: round(v, 4) for k, v in m["family_mean_weights"].items()})
            print("  Component weights:", {k: round(v, 4) for k, v in m["component_mean_weights"].items()})
            print("  vs BRACE-2.6:", {
                "d_mf1": round(m["vs_BRACE_26"]["mean_mf1_diff"], 6),
                "worst_yr": round(m["vs_BRACE_26"]["worst_year_mf1_diff"], 6),
                "ep_wins_36": m["vs_BRACE_26"]["ep_wins_of_36_by_year"],
                "ep_wins_144": m["vs_BRACE_26"]["ep_wins_of_144"],
            })
            print("  vs BRACE(v2):", {
                "d_mf1": round(m["vs_BRACE_v2"]["mean_mf1_diff"], 6),
                "worst_yr": round(m["vs_BRACE_v2"]["worst_year_mf1_diff"], 6),
                "ep_wins_36": m["vs_BRACE_v2"]["ep_wins_of_36_by_year"],
                "ep_wins_144": m["vs_BRACE_v2"]["ep_wins_of_144"],
            })


if __name__ == "__main__":
    main()
