"""Exploration X6 (development years; exploratory, not pre-specified): calibrate the support super learner's
posteriors before MAP-EM. Label-shift adaptation by EM needs calibrated posteriors; Alexandari et al. (ICML 2020, "Maximum
likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation") fit the calibration on held-out
source data. Here the held-out data are the support's out-of-fold posteriors (the support is class-balanced, so the
source prior stays uniform). Candidates, each on X2's stacks S6T (S5's five components + TabPFN-lag) and T1
(TabPFN-lag alone), every c of MAP-EM:
   +TS    temperature scaling: softmax(log p / T), T by the out-of-fold negative log-likelihood;
   +BCTS  bias-corrected temperature scaling: softmax(log p / T + b), b_0 = 0.
The out-of-fold stacked posteriors use the weights fitted on the same out-of-fold posteriors (a mild optimism).

    python reports/migration/explore_x6_calibration.py <X2 run's out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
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

YEARS = X2.YEARS
STACKS = {"S6T": (*X2.S5, "TabPFN-lag"), "T1": ("TabPFN-lag",)}
CALIBRATIONS = ("raw", "TS", "BCTS")
RUNS = X2.RUNS
EPS = 1e-12


def fit_calibration(logp: np.ndarray, ys: np.ndarray, kind: str) -> tuple[float, np.ndarray]:
    """(T, b) minimising the negative log-likelihood of softmax(logp / T + b) on the out-of-fold rows."""
    if kind == "raw":
        return 1.0, np.zeros(4)

    def nll(theta: np.ndarray) -> float:
        inv_t = np.exp(theta[0])
        b = np.concatenate([[0.0], theta[1:]]) if kind == "BCTS" else np.zeros(4)
        return float(-log_softmax(logp * inv_t + b, axis=1)[np.arange(len(ys)), ys].mean())

    theta0 = np.zeros(4 if kind == "BCTS" else 1)
    res = minimize(nll, theta0, method="L-BFGS-B")
    b = np.concatenate([[0.0], res.x[1:]]) if kind == "BCTS" else np.zeros(4)
    return float(np.exp(-res.x[0])), b


def main() -> None:
    x2 = Path(sys.argv[1])
    ep, full_set = X2.comparison_ep()
    arms: dict = {}
    temps: dict = {}
    _, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    for y in YEARS:
        pa = part_a[y]
        v7 = np.load(RUNS / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        tab = np.load(RUNS / "step4b_20260924_220902" / "out" / f"tabpfn_lag_{y}_arrays.npz")
        xo = np.load(x2 / f"x2_tabpfn_lag_{y}_arrays.npz")
        v8_rec = json.loads((RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}.json").read_text(encoding="utf-8"))
        for cell in v8_rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            key = f"{t}__{rs}__{s}"
            support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
            truth_all = pa[f"truth__{t}"].astype(np.int64)
            ys, truth = truth_all[support], truth_all[query]
            q = {"SLPT0": pa[f"post_slpt__{key}"], "M2_0": pa[f"post__M2__{key}"], "TR2": pa[f"post__TGAR+R2__{key}"],
                 "SLPTr": v8[f"post__SLPTr__{key}"], "M2r": v8[f"post__M2r__{key}"],
                 "TabPFN-lag": tab[f"post__TabPFN-lag__{key}"]}
            o = {"SLPT0": pa[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                 "SLPTr": v8[f"oof__SLPTr__{key}"], "M2r": v8[f"oof__M2r__{key}"],
                 "TabPFN-lag": xo[f"oof__TabPFN-lag__{key}"]}
            for name, comps in STACKS.items():
                w = A8.weights_vectorised([o[n] for n in comps], ys) if len(comps) > 1 else [1.0]
                post_q = sum(wj * np.asarray(q[n], np.float64) for wj, n in zip(w, comps))
                post_o = sum(wj * np.asarray(o[n], np.float64) for wj, n in zip(w, comps))
                for kind in CALIBRATIONS:
                    temp, b = fit_calibration(np.log(np.clip(post_o, EPS, 1.0)), ys, kind)
                    temps.setdefault(f"{name}+{kind}", []).append(temp)
                    cal = np.exp(log_softmax(np.log(np.clip(post_q, EPS, 1.0)) / temp + b, axis=1))
                    for c in A.C_ORDER:
                        pred = A.map_em(cal, c)[1].argmax(1)
                        arms.setdefault(f"{name}+{kind}+D{A.c_name(c)}", {})[(t, rs, s)] = (
                            bsr.macro_f1(pred, truth), A.accuracy(pred, truth))
        print(y, "done", flush=True)
    for arm, eps in arms.items():
        for key, (mf1, _) in eps.items():
            ep[key][f"x6:{arm}"] = mf1
    out = {}
    for name in STACKS:
        for kind in CALIBRATIONS:
            cand = f"{name}+{kind}"
            star, curve = A.select(ep, [f"x6:{cand}+D{A.c_name(c)}" for c in A.C_ORDER], larger_on_tie=True)
            c_star = star.split("+D")[-1]
            res = {"c": c_star, "c_curve": {a.split("+D")[-1]: round(v, 4) for a, v in curve},
                   "temperature_median": round(float(np.median(temps[cand])), 3),
                   "yearly_mf1_acc": {str(y): [round(float(np.mean([v[i] for (t, _, _), v in
                                                                    arms[f"{cand}+D{c_star}"].items()
                                                                    if int(t[:4]) == y])), 4) for i in (0, 1)]
                                      for y in YEARS}}
            for label, arm in (("D*", star), ("D100", f"x6:{cand}+D100")):
                main_ep = AV.as_main(ep, arm)
                for vs, arms_vs in (("full_set", full_set), ("TabPFN-lag+D100", ("TabPFN-lag+D100",))):
                    crit = A.criterion(main_ep, arms_vs)
                    res[f"{label}_vs_{vs}"] = {yy: (r if isinstance(r, str) else
                                                    (r["state"], round(r["mean_d"], 4), r["cells_positive"]))
                                               for yy, r in crit.items()}
            out[cand] = res
    (ROOT / "reports" / "migration" / "X6_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                  newline="\n")
    for cand, res in out.items():
        print(cand, "c", res["c"], "T", res["temperature_median"], "yearly", res["yearly_mf1_acc"])
        for label in ("D*", "D100"):
            print(f"   {label} vs full set:", res[f"{label}_vs_full_set"])
            print(f"   {label} vs TabPFN-lag+D100:", res[f"{label}_vs_TabPFN-lag+D100"])


if __name__ == "__main__":
    main()
