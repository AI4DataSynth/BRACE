"""Exploration X2 (development years; exploratory, not pre-specified): does the support super learner gain when
TabPFN enters it as a component? Candidates (every c of MAP-EM):
   T2    the super learner over TabPFN-lag and TabPFN-sl;
   S6T   S5's five components + TabPFN-lag;
   S7T   S5's five components + TabPFN-lag + TabPFN-sl.
Out-of-fold posteriors: SLPT0 part A's, M2_0 / TR2 v7 tier 1's, SLPTr / M2r v8 tier 1's, TabPFN X2's (checked: X2's
split = step_v7.folds under this scikit-learn); query posteriors: part A's, v8 tier 1's and part B's saved TabPFN ones.
Weights: analyze_v8.weights_vectorised (v7's grid and tie rule). Preview of v8's criterion against B+ U A1 U every
part-B arm U v8's matched arms (Prec, M2r at D100 and D*), and each candidate against TabPFN-lag+D100 alone.

    python reports/migration/explore_x2_local.py <X2 run's out dir>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_step4a as A  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import analyze_v8 as A8  # noqa: E402
import build_strength_report as bsr  # noqa: E402
import step_v7 as V  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
S5 = ("SLPT0", "SLPTr", "M2_0", "M2r", "TR2")
CANDIDATES = {"T2": ("TabPFN-lag", "TabPFN-sl"), "S6T": (*S5, "TabPFN-lag"), "S7T": (*S5, "TabPFN-lag", "TabPFN-sl")}
RUNS = ROOT / "runs"
EP_CACHE = ROOT / "reports" / "migration" / "x2_comparison_ep.pkl"


def comparison_ep() -> tuple[dict, tuple]:
    if EP_CACHE.exists():
        return pickle.loads(EP_CACHE.read_bytes())
    pb = RUNS / "step4b_20260924_220902"
    args = SimpleNamespace(part_a=RUNS / "step4a_20260924_183349", part_b_run=pb,
                           part_b_registration=ROOT / "reports" / "registration_evidence"
                           / "baseline_completion_partB_rule.txt", part_b_selected=pb / "selected.json")
    ep, the_set, _ = AV.comparison_set(args)
    matched = []
    for y in YEARS:
        rec = json.loads((RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}.json").read_text(encoding="utf-8"))
        for cell in rec["cells"]:
            key = (cell["quarter"], cell["model_seed"], cell["support_seed"])
            for arm, sc in cell["scores"].items():
                if arm.startswith(("Prec+", "M2r+", "S5+", "SLPTr+")):
                    ep[key][f"v8:{arm}"] = sc["mf1"]
    for b in ("Prec", "M2r"):
        star, _ = A.select(ep, [f"v8:{b}+D{A.c_name(c)}" for c in A.C_ORDER], larger_on_tie=True)
        for key in ep:
            ep[key][f"v8:{b}+D*"] = ep[key][star]
        matched += [f"v8:{b}+D100", f"v8:{b}+D*"]
    out = (ep, tuple(the_set) + tuple(matched))
    EP_CACHE.write_bytes(pickle.dumps(out))
    return out


def main() -> None:
    x2 = Path(sys.argv[1])
    ep, full_set = comparison_ep()
    arms: dict = {}
    kept: dict = {n: [] for n in CANDIDATES}
    part_a_records, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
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
            fold = np.full(len(ys), -1)
            for k, (_, test) in enumerate(V.folds(ys)):
                fold[test] = k
            for st in ("lag", "sl"):
                if not np.array_equal(fold, xo[st][f"fold__{t}__{s}"].astype(np.int64)):
                    raise SystemExit(f"{key}: X2's split ({st}) is not step_v7.folds")
            q = {"SLPT0": pa[f"post_slpt__{key}"], "M2_0": pa[f"post__M2__{key}"], "TR2": pa[f"post__TGAR+R2__{key}"],
                 "SLPTr": v8[f"post__SLPTr__{key}"], "M2r": v8[f"post__M2r__{key}"]}
            o = {"SLPT0": pa[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                 "SLPTr": v8[f"oof__SLPTr__{key}"], "M2r": v8[f"oof__M2r__{key}"]}
            for st in ("lag", "sl"):
                q[f"TabPFN-{st}"] = tab[st][f"post__TabPFN-{st}__{key}"]
                o[f"TabPFN-{st}"] = xo[st][f"oof__TabPFN-{st}__{key}"]
            for name, comps in CANDIDATES.items():
                w = A8.weights_vectorised([o[n] for n in comps], ys)
                kept[name].append(w)
                post = sum(wj * np.asarray(q[n], np.float64) for wj, n in zip(w, comps))
                for c in A.C_ORDER:
                    pred = A.map_em(post, c)[1].argmax(1)
                    arms.setdefault(f"{name}+D{A.c_name(c)}", {})[(t, rs, s)] = (bsr.macro_f1(pred, truth),
                                                                                 A.accuracy(pred, truth))
        print(y, "done", flush=True)
    for arm, eps in arms.items():
        for key, (mf1, _) in eps.items():
            ep[key][f"x2:{arm}"] = mf1
    out = {}
    for name in CANDIDATES:
        star, curve = A.select(ep, [f"x2:{name}+D{A.c_name(c)}" for c in A.C_ORDER], larger_on_tie=True)
        c_star = star.split("+D")[-1]
        yearly = {str(y): [float(np.mean([v[i] for (t, _, _), v in arms[f"{name}+D{c_star}"].items()
                                          if int(t[:4]) == y])) for i in (0, 1)] for y in YEARS}
        res = {"c": c_star, "c_curve": {a.split("+D")[-1]: round(v, 4) for a, v in curve}, "yearly_mf1_acc": yearly,
               "weights_mean": np.round(np.mean(kept[name], axis=0), 3).tolist()}
        for label, arm in (("at_D*", star), ("at_c100", f"x2:{name}+D100")):
            main_ep = AV.as_main(ep, arm)
            crit = A.criterion(main_ep, full_set)
            res[f"criterion_{label}"] = {y: (r if isinstance(r, str) else
                                             {k: v for k, v in r.items() if k != "strongest_by_cell"})
                                         for y, r in crit.items()}
            res[f"vs_TabPFN-lag+D100_{label}"] = {y: (r if isinstance(r, str) else
                                                      {k: v for k, v in r.items() if k != "strongest_by_cell"})
                                                  for y, r in A.criterion(main_ep, ("TabPFN-lag+D100",)).items()}
        out[name] = res
    (ROOT / "reports" / "migration" / "X2_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                  newline="\n")
    for name, res in out.items():
        print(name, "c", res["c"], "weights", res["weights_mean"])
        print("   yearly MF1/acc", {y: [round(v, 4) for v in vv] for y, vv in res["yearly_mf1_acc"].items()})
        for label in ("at_D*", "at_c100"):
            crit = res[f"criterion_{label}"]
            vs = res[f"vs_TabPFN-lag+D100_{label}"]
            print(f"   {label} criterion {crit['overall']}:",
                  {y: (round(crit[y]["mean_d"], 4), crit[y]["cells_positive"]) for y in map(str, YEARS)},
                  "| vs TabPFN-lag+D100:",
                  {y: (round(vs[y]["mean_d"], 4), vs[y]["cells_positive"]) for y in map(str, YEARS)})


if __name__ == "__main__":
    main()
