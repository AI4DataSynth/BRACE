"""Exploration X9 (development years; exploratory, not pre-specified): choose MAP-EM's c per episode by the plug-in
expected Macro-F1, without the query's labels. For a stack's BCTS-calibrated query posteriors p (X6/X7), each c in the grid
gives a decision (argmax after MAP-EM(c)); a reference posterior r (MAP-EM with a small c_ref: the model's own
estimate of the query's class probabilities under the shifted prior) scores each decision by
    E[F1_k] ~ 2 sum_i r_ik [pred_i = k] / (sum_i r_ik + #{pred = k}),   expected Macro-F1 = mean over k,
and the episode takes the c with the highest expected Macro-F1 (ties -> the larger c). Candidates: S6T and S7T with
BCTS, c_ref in {0, 10, 30}. The same previews as X6/X7.

    python reports/migration/explore_x9_adaptive_c.py <X2 run's out dir>
"""
from __future__ import annotations

import json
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

YEARS = X2.YEARS
S5 = X2.S5
STACKS = {"S6T": (*S5, "TabPFN-lag"), "S7T": (*S5, "TabPFN-lag", "TabPFN-sl")}
C_REFS = (0.0, 10.0, 30.0)
RUNS = X2.RUNS


def expected_macro_f1(pred: np.ndarray, ref: np.ndarray) -> float:
    onehot = np.eye(4)[pred]
    tp = (ref * onehot).sum(axis=0)
    return float(np.mean(2 * tp / (ref.sum(axis=0) + onehot.sum(axis=0) + 1e-12)))


def main() -> None:
    x2 = Path(sys.argv[1])
    ep, full_set = X2.comparison_ep()
    arms: dict = {}
    chosen: dict = {}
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
                temp, b = X6.fit_calibration(np.log(np.clip(post_o, X6.EPS, 1.0)), ys, "BCTS")
                cal = np.exp(log_softmax(np.log(np.clip(post_q, X6.EPS, 1.0)) / temp + b, axis=1))
                preds = {c: A.map_em(cal, c)[1].argmax(1) for c in A.C_ORDER}
                for c, pred in preds.items():
                    arms.setdefault(f"{name}+D{A.c_name(c)}", {})[(t, rs, s)] = (bsr.macro_f1(pred, truth),
                                                                                A.accuracy(pred, truth))
                for c_ref in C_REFS:
                    ref = A.map_em(cal, c_ref)[1]
                    score = {c: expected_macro_f1(pred, ref) for c, pred in preds.items()}
                    best = max(score.values())
                    c_star = [c for c in A.C_ORDER if score[c] == best][-1]
                    arm = f"{name}+Dadapt{A.c_name(c_ref)}"
                    chosen.setdefault(arm, []).append((y, A.c_name(c_star)))
                    pred = preds[c_star]
                    arms.setdefault(arm, {})[(t, rs, s)] = (bsr.macro_f1(pred, truth), A.accuracy(pred, truth))
        print(y, "done", flush=True)
    for arm, eps in arms.items():
        for key, (mf1, _) in eps.items():
            ep[key][f"x9:{arm}"] = mf1
    out = {}
    for name in STACKS:
        star, _ = A.select(ep, [f"x9:{name}+D{A.c_name(c)}" for c in A.C_ORDER], larger_on_tie=True)
        for label in ["D*", *[f"Dadapt{A.c_name(c)}" for c in C_REFS]]:
            arm = star if label == "D*" else f"x9:{name}+{label}"
            key = arm.removeprefix("x9:")
            res = {"arm": key,
                   "yearly_mf1_acc": {str(y): [round(float(np.mean([v[i] for (t, _, _), v in arms[key].items()
                                                                    if int(t[:4]) == y])), 4) for i in (0, 1)]
                                      for y in YEARS}}
            if label != "D*":
                counts: dict = {}
                for y, c in chosen[key]:
                    counts.setdefault(str(y), {}).setdefault(c, 0)
                    counts[str(y)][c] += 1
                res["chosen_c"] = counts
            crit = A.criterion(AV.as_main(ep, arm), full_set)
            res["vs_full_set"] = {yy: (r if isinstance(r, str) else (r["state"], round(r["mean_d"], 4),
                                                                     r["cells_positive"])) for yy, r in crit.items()}
            out[f"{name}+{label}"] = res
    (ROOT / "reports" / "migration" / "X9_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                  newline="\n")
    for cand, res in out.items():
        print(cand, res["arm"], "yearly", res["yearly_mf1_acc"])
        print("   vs full set:", res["vs_full_set"])
        if "chosen_c" in res:
            print("   chosen c:", res["chosen_c"])


if __name__ == "__main__":
    main()
