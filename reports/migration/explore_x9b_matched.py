"""Exploration X9b (development years; exploratory, not pre-specified): X9's decoding (BCTS where out-of-fold posteriors
exist, then the per-episode c by the plug-in expected Macro-F1 with reference MAP-EM(c_ref)) applied to every
baseline and component that has saved query posteriors: part A's six A1 bases, SLPT0 (v4's SL+PT), v8's SLPTr / M2r,
TabPFN-lag / -sl, and the two-TabPFN super learner T2. The candidate S7T+BCTS+Dadapt30 is then read against the full
set U these matched arms. c_ref in {10, 30}.

    python reports/migration/explore_x9b_matched.py <X2 run's out dir>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports"))
sys.path.insert(0, str(ROOT / "reports" / "migration"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_step4a as A  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import analyze_v8 as A8  # noqa: E402
import build_strength_report as bsr  # noqa: E402
import explore_x2_local as X2  # noqa: E402
import explore_x6_calibration as X6  # noqa: E402
import explore_x9_adaptive_c as X9  # noqa: E402

YEARS = X2.YEARS
S5 = X2.S5
C_REFS = (10.0, 30.0)
RUNS = X2.RUNS
BASES = ("persistence+R", "support_LR", "P", "M2", "TGAR+R1", "TGAR+R2")
STACKS = {"S7T": (*S5, "TabPFN-lag", "TabPFN-sl"), "T2": ("TabPFN-lag", "TabPFN-sl")}


def decode(post_q: np.ndarray, post_o: np.ndarray | None, ys: np.ndarray, truth: np.ndarray, label: str,
           key: tuple, arms: dict) -> None:
    """Every c and the adaptive c's, with BCTS when out-of-fold posteriors are given."""
    if post_o is not None:
        temp, b = X6.fit_calibration(np.log(np.clip(post_o, X6.EPS, 1.0)), ys, "BCTS")
        cal = np.exp(log_softmax(np.log(np.clip(post_q, X6.EPS, 1.0)) / temp + b, axis=1))
    else:
        cal = np.asarray(post_q, np.float64)
    preds = {c: A.map_em(cal, c)[1].argmax(1) for c in A.C_ORDER}
    for c, pred in preds.items():
        arms.setdefault(f"{label}+D{A.c_name(c)}", {})[key] = (bsr.macro_f1(pred, truth), A.accuracy(pred, truth))
    for c_ref in C_REFS:
        ref = A.map_em(cal, c_ref)[1]
        score = {c: X9.expected_macro_f1(pred, ref) for c, pred in preds.items()}
        best = max(score.values())
        pred = preds[[c for c in A.C_ORDER if score[c] == best][-1]]
        arms.setdefault(f"{label}+Dadapt{A.c_name(c_ref)}", {})[key] = (bsr.macro_f1(pred, truth),
                                                                       A.accuracy(pred, truth))


def main() -> None:
    x2 = Path(sys.argv[1])
    ep, full_set = X2.comparison_ep()
    arms: dict = {}
    _, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    for y in YEARS:
        pa = part_a[y]
        v7 = np.load(RUNS / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        tab = {st: np.load(RUNS / "step4b_20260924_220902" / "out" / f"tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        xo = {st: np.load(x2 / f"x2_tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        v8_rec = json.loads((RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}.json").read_text(encoding="utf-8"))
        for cell in v8_rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            key = f"{t}__{rs}__{s}"
            support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
            truth_all = pa[f"truth__{t}"].astype(np.int64)
            ys, truth = truth_all[support], truth_all[query]
            k3 = (t, rs, s)
            q = {"SLPT0": pa[f"post_slpt__{key}"], "M2_0": pa[f"post__M2__{key}"], "TR2": pa[f"post__TGAR+R2__{key}"],
                 "SLPTr": v8[f"post__SLPTr__{key}"], "M2r": v8[f"post__M2r__{key}"]}
            o = {"SLPT0": pa[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                 "SLPTr": v8[f"oof__SLPTr__{key}"], "M2r": v8[f"oof__M2r__{key}"]}
            for st in ("lag", "sl"):
                q[f"TabPFN-{st}"] = tab[st][f"post__TabPFN-{st}__{key}"]
                o[f"TabPFN-{st}"] = xo[st][f"oof__TabPFN-{st}__{key}"]
            for name, comps in STACKS.items():
                w = A8.weights_vectorised([o[n] for n in comps], ys)
                post_q = sum(wj * np.asarray(q[n], np.float64) for wj, n in zip(w, comps))
                post_o = sum(wj * np.asarray(o[n], np.float64) for wj, n in zip(w, comps))
                decode(post_q, post_o, ys, truth, f"{name}+BCTS", k3, arms)
            for comp in q:
                decode(q[comp], o[comp], ys, truth, f"{comp}+BCTS", k3, arms)
                decode(q[comp], None, ys, truth, comp, k3, arms)
            for b in BASES:
                decode(pa[f"post__{b}__{key}"], None, ys, truth, f"A:{b}", k3, arms)
        print(y, "done", flush=True)
    (ROOT / "reports" / "migration" / "x9b_arms.pkl").write_bytes(pickle.dumps(arms))
    for arm, eps in arms.items():
        for key, (mf1, _) in eps.items():
            ep[key][f"x9b:{arm}"] = mf1
    matched = {c_ref: tuple(f"x9b:{a}" for a in arms if a.endswith(f"+Dadapt{A.c_name(c_ref)}")
                            and not a.startswith("S7T")) for c_ref in C_REFS}
    out = {"matched_arms": {A.c_name(c): list(v) for c, v in matched.items()}}
    for c_ref in C_REFS:
        cand = f"x9b:S7T+BCTS+Dadapt{A.c_name(c_ref)}"
        for label, the_set in (("full_set", full_set), ("full_set+matched", full_set + matched[c_ref])):
            crit = A.criterion(AV.as_main(ep, cand), the_set)
            out[f"S7T+Dadapt{A.c_name(c_ref)} vs {label}"] = {
                yy: (r if isinstance(r, str) else (r["state"], round(r["mean_d"], 4), r["cells_positive"],
                                                   sorted(set(r["strongest_by_cell"].values()))))
                for yy, r in crit.items()}
    yearly = {}
    for arm, eps in arms.items():
        if "Dadapt" in arm:
            yearly[arm] = {str(y): round(float(np.mean([v[0] for (t, _, _), v in eps.items() if int(t[:4]) == y])), 4)
                           for y in YEARS}
    out["yearly_mf1"] = dict(sorted(yearly.items(), key=lambda kv: -np.mean(list(kv[1].values()))))
    (ROOT / "reports" / "migration" / "X9b_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                   newline="\n")
    for k, v in out.items():
        if k.startswith("S7T"):
            print(k)
            for yy, r in v.items():
                print("   ", yy, r)
    print("top matched arms by mean MF1:")
    for arm, v in list(out["yearly_mf1"].items())[:12]:
        print("   ", arm, v)


if __name__ == "__main__":
    main()
