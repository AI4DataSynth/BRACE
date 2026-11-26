"""Exploration X14 (development years; exploratory, not pre-specified): TabPFN with part C's history context (hs1 /
hs2) as a component of the support super learner. Out-of-fold posteriors on the support from X8 (the same context as part
C's, the support outside the fold; its first query cell equal to part C's saved posteriors, checked by X8 and again
here from its record; its folds equal to X2's, checked here); query posteriors part C's. The hs posteriors enter raw:
X13 found that MAP-EM with part C's source prior (the context's class shares) is far below the plain argmax while a
uniform source works, and BCTS on the support's out-of-fold posteriors (balanced labels) fits the bias of whatever
prior they carry (a fold's context has 4/5 of the support, so its class shares differ slightly from the query
context's: up to 0.062 in log ratio, hs1 2019; not corrected). Stacks: S8H1 = S7T + hs1, T3H1 = TabPFN-lag +
TabPFN-sl + hs1, and with hs2 S8H2 = S7T + hs2 and T4H = TabPFN-lag + TabPFN-sl + hs1 + hs2 (S7T + hs1 + hs2 is left
out: 9 components make a 3.1-million-point grid, too large for this machine). Decoding: X9b's (BCTS, then every c and
the adaptive c's) on every stack and on each hs component alone (its matched arms).

Candidates of record are the adaptive decoders (Dadapt30, Dadapt10: rules that read no label). The fixed-c rows are
references only: D300 is S7T's D* (the c with the best mean over the same 144 episodes' query labels), D100 the
default c. Readings: (i) the full set U part C; (ii) + X13's uniform-source hs arms at U* (the best fixed c
over the 144 episodes, computed here, as for every D*) and Uadapt30; (iii) + the matched arms: every component,
part A base and T2 under the same decoder (X9b's and the hs ones), for fixed-c rows the union of the Dadapt30 set
and the same fixed c. Saved for X15's decoders (reports/migration/x14_calibrated_<structures>.npz): every stack (S7T,
T2 and the new ones) and every component after BCTS, every component raw and part A's six bases raw ("A_<base>"),
with each episode's query truth (for scoring only). Every input check runs before anything is written.

    python reports/migration/explore_x14_stack_hs.py <X2 out dir> <part C run dir> <X8 out dir> hs1[,hs2]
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
import analyze_step4c as S  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import analyze_v8 as A8  # noqa: E402
import explore_x2_local as X2  # noqa: E402
import explore_x6_calibration as X6  # noqa: E402
import explore_x9b_matched as X9B  # noqa: E402

YEARS = X2.YEARS
S7T = (*X2.S5, "TabPFN-lag", "TabPFN-sl")
RUNS = X2.RUNS
X8_SHA256 = "43f737cc7c4252d9eb318e4c48d34fd8274d186e0a7da0ce3659c59e6502e3e9"
DECODES = ("Dadapt30", "Dadapt10", "D300", "D100")


def stacks_for(structures: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    out = {"S8H1": (*S7T, "TabPFN-hs1"), "T3H1": ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1")}
    if "hs2" in structures:
        out["S8H2"] = (*S7T, "TabPFN-hs2")
        out["T4H"] = ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hs2")
    return out


def load_hs(x8: Path, part_c: Path, st: str, y: int, x2_folds) -> tuple[dict, dict]:
    rec = json.loads((x8 / f"x8_{st}_{y}.json").read_text(encoding="utf-8"))
    if A.sha256(x8 / f"x8_{st}_{y}_arrays.npz") != rec["arrays_sha256"]:
        raise SystemExit(f"x8_{st}_{y}: not the arrays its record names")
    if (rec["structure"], rec["year"], rec["script_sha256"], rec["part_c_runner_sha256"]) != (
            st, y, X8_SHA256, S.RUNNER_SHA256):
        raise SystemExit(f"x8_{st}_{y}: not X8's run of this structure and year")
    if rec["first_query_vs_saved_max_abs_diff"] != 0.0 or len(rec["cells"]) != 36:
        raise SystemExit(f"x8_{st}_{y}: first query cell differs from part C's or not 36 cells")
    crec = json.loads((part_c / "out" / f"tabpfn_{st}_{y}.json").read_text(encoding="utf-8"))
    if A.sha256(part_c / "out" / f"tabpfn_{st}_{y}_arrays.npz") != crec["arrays_sha256"]:
        raise SystemExit(f"tabpfn_{st}_{y}: not the arrays its record names")
    if rec["query_run_arrays_sha256"] != crec["arrays_sha256"]:
        raise SystemExit(f"x8_{st}_{y}: compared against other part-C arrays")
    z8, zc = np.load(x8 / f"x8_{st}_{y}_arrays.npz"), np.load(part_c / "out" / f"tabpfn_{st}_{y}_arrays.npz")
    folds = [k for k in z8.files if k.startswith("fold__")]
    if len(folds) != 12 or any(not np.array_equal(z8[k], x2_folds[k]) for k in folds):
        raise SystemExit(f"x8_{st}_{y}: the folds are not X2's split")
    arm = f"TabPFN-{st}"
    oof = {k.split("__", 2)[2]: z8[k] for k in z8.files if k.startswith(f"oof__{arm}__")}
    post = {k.split("__", 2)[2]: zc[k] for k in zc.files if k.startswith(f"post__{arm}__")}
    if len(oof) != 36 or set(oof) != set(post):
        raise SystemExit(f"{st} {y}: out-of-fold and query cells differ")
    return oof, post


def bcts(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """X9b's calibration step (the same code as explore_x9b_matched.decode): BCTS fitted on the out-of-fold
    posteriors, applied to the query posteriors."""
    temp, b = X6.fit_calibration(np.log(np.clip(post_o, X6.EPS, 1.0)), ys, "BCTS")
    return np.exp(log_softmax(np.log(np.clip(post_q, X6.EPS, 1.0)) / temp + b, axis=1))


def u_star(x13: dict, st: str) -> str:
    """X13's fixed-c arm of `st` with the best mean over the 144 episodes (ties -> the larger c), as for every D*."""
    fixed = [f"TabPFN-{st}+U{A.c_name(c)}" for c in A.C_ORDER]
    means = {a: float(np.mean([v[0] for v in x13[a].values()])) for a in fixed}
    return [a for a in fixed if means[a] == max(means.values())][-1]


def brief(crit: dict) -> dict:
    return {y: (r if isinstance(r, str) else r["state"] if "mean_d" not in r else
                (r["state"], round(r["mean_d"], 4), r["cells_positive"], sorted(set(r["strongest_by_cell"].values()))))
            for y, r in crit.items()}


def comparison(part_c: Path) -> tuple[dict, tuple, tuple]:
    """The full set's episodes with part C's reading arms added (after every check of analyze_step4c.recompute)."""
    ep, full_set = X2.comparison_ep()
    records, part_a_rec = A.load_part_a(RUNS / "step4a_20260924_183349")
    extra = {"2018Q3": S.audit_counts(ROOT / "reports" / "data_audit.json", "2018Q3")}
    registration = A.sha256(ROOT / "reports" / "registration_evidence" / "baseline_completion_partC_rule.txt")
    c_arms, _, _ = S.recompute(part_c, registration, part_a_rec, records, extra=extra)
    part_c_arms = tuple(f"TabPFN-{st}+D{c}" for st in S.STRUCTURES for c in S.READING_CS)
    for arm in part_c_arms:
        for key, (mf1, _) in c_arms[arm].items():
            ep[key][arm] = mf1
    return ep, full_set, part_c_arms


def main() -> None:
    x2, part_c, x8 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    structures = tuple(sys.argv[4].split(","))
    tag = "_".join(structures)
    stacks = stacks_for(structures)
    ep, full_set, part_c_arms = comparison(part_c)
    x9b = pickle.loads((ROOT / "reports" / "migration" / "x9b_arms.pkl").read_bytes())
    x13 = pickle.loads((ROOT / "reports" / "migration" / "x13_arms.pkl").read_bytes())
    arms: dict = {}
    weights: dict = {}
    calibrated: dict = {}
    _, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    for y in YEARS:
        pa = part_a[y]
        v7 = np.load(RUNS / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        tab = {st: np.load(RUNS / "step4b_20260924_220902" / "out" / f"tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        xo = {st: np.load(x2 / f"x2_tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        x2_folds = {k: xo["lag"][k] for k in xo["lag"].files if k.startswith("fold__")}
        hs = {st: load_hs(x8, part_c, st, y, x2_folds) for st in structures}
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
            for st in structures:
                o[f"TabPFN-{st}"], q[f"TabPFN-{st}"] = hs[st][0][key], hs[st][1][key]
            for name, comps in {"S7T": S7T, "T2": X9B.STACKS["T2"], **stacks}.items():
                w = A8.weights_vectorised([o[n] for n in comps], ys)
                weights.setdefault(name, {})[k3] = w
                post_q = sum(wj * np.asarray(q[n], np.float64) for wj, n in zip(w, comps))
                post_o = sum(wj * np.asarray(o[n], np.float64) for wj, n in zip(w, comps))
                calibrated[f"{name}+BCTS__{key}"] = bcts(post_q, post_o, ys)
                if name in stacks:
                    X9B.decode(post_q, post_o, ys, truth, f"{name}+BCTS", k3, arms)
            for comp in q:
                calibrated[f"{comp}+BCTS__{key}"] = bcts(q[comp], o[comp], ys)
                calibrated[f"{comp}__{key}"] = np.asarray(q[comp], np.float64)
            for b in X9B.BASES:
                calibrated[f"A_{b}__{key}"] = np.asarray(pa[f"post__{b}__{key}"], np.float64)
            for st in structures:
                X9B.decode(q[f"TabPFN-{st}"], o[f"TabPFN-{st}"], ys, truth, f"TabPFN-{st}+BCTS", k3, arms)
            calibrated[f"truth__{key}"] = truth.astype(np.int8)
        print(y, "done", flush=True)
    (ROOT / "reports" / "migration" / f"x14_arms_{tag}.pkl").write_bytes(pickle.dumps({"arms": arms, "weights": weights}))
    np.savez_compressed(ROOT / "reports" / "migration" / f"x14_calibrated_{tag}.npz", **calibrated)
    for prefix, src in (("x9b", x9b), ("x13", x13), ("x14", arms)):
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)

    def matched(dec: str) -> tuple[str, ...]:
        """Every component, part A base and T2 under `dec` (never S7T, the candidates' own ablation)."""
        return (tuple(f"x9b:{a}" for a in x9b if a.endswith(f"+{dec}") and not a.startswith("S7T"))
                + tuple(f"x13:TabPFN-{st}+U{dec[1:]}" for st in S.STRUCTURES)
                + tuple(f"x14:TabPFN-{st}+BCTS+{dec}" for st in structures))

    out: dict = {"structures": list(structures), "stacks": {k: list(v) for k, v in stacks.items()}, "U_star": stars,
                 "fixed_c_rows": "references only: D300 = S7T's D* (chosen by the 144 episodes' query labels), "
                                 "D100 = the default c; candidates of record are Dadapt30 / Dadapt10"}
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out["yearly"] = {a: {str(y): round(float(np.mean([v[0] for (t, _, _), v in arms[a].items() if int(t[:4]) == y])), 4)
                         for y in YEARS} for a in sorted(arms, key=lambda a: -means[a])[:20]}
    out["mean_weights"] = {name: np.mean(list(w.values()), axis=0).round(3).tolist() for name, w in weights.items()}
    for name in stacks:
        for dec in DECODES:
            main_ep = AV.as_main(ep, f"x14:{name}+BCTS+{dec}")
            m = matched(dec) if dec.startswith("Dadapt") else tuple(dict.fromkeys(matched("Dadapt30") + matched(dec)))
            out[f"{name}+BCTS+{dec}"] = {
                "vs full+C": brief(A.criterion(main_ep, full_set + part_c_arms)),
                "vs full+C+hsU": brief(A.criterion(main_ep, full_set + part_c_arms + hs_u)),
                "vs full+C+hsU+matched": brief(A.criterion(main_ep, full_set + part_c_arms + hs_u + m))}
    (ROOT / "reports" / "migration" / f"X14_local_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                         newline="\n")
    for a, v in out["yearly"].items():
        print(a, v)
    print("U*", stars)
    print("mean weights", out["mean_weights"])
    for k, v in out.items():
        if k.startswith(tuple(stacks)) and isinstance(v, dict):
            print(k)
            for label, crit in v.items():
                print("   ", label, {yy: (r[0], r[1], r[2]) if isinstance(r, (list, tuple)) else r for yy, r in crit.items()})


if __name__ == "__main__":
    main()
