"""Part A's A1 arms for the graph nets: HFT+R1/R2, GCN+R1/R2, GAT+R1/R2, each +D100 and +D* (c chosen for that base
from {0, 10, 30, 100, 300, 1000, inf} by the mean query Macro-F1 over the 144 development episodes, ties -> the larger
c). Formed exactly as scripts/step4a_parity.py forms TGAR+R1/R2: mainline fit_lr's model (StandardScaler, LR C=1,
lbfgs, max_iter 5000, unweighted) on [log p_net] / [log p_net, onehot Y_(t-1)] of the support, its query posteriors,
then MAP-EM(c) with the uniform source prior (analyze_step4a.map_em) and argmax; log p_net is the last snapshot (epoch
2000) of the net's protocol run with seed 1234 + the HGB seed rs (exported by export_nets_last_logp.py; every source
run's sha256 is in the manifests).

Checks (a failure stops the script):
  positive control: the same code on the frozen TGAR export (the one part A read) reproduces part A's saved TGAR+R1/R2
    +Dinf predictions (the LR fits) with agreement >= 99% in every cell's query and disagreement <= 0.1% over a year
    (part A's tolerance for LR fits on another machine); every +D(c) arm's agreement and exact share reported (see
    agreement() for why the gate is on +Dinf);
  every net's bank order equals the frozen TGAR export's;
  GCN / GAT: +Dinf against the B+ arm's saved predictions (reports/strength/gnn_port/eval_<net>.npz), same tolerance;
  HFT (only per-cell Macro-F1 saved, reports/hftcrnet_port eval JSONs): +Dinf's Macro-F1 within 0.005 of the saved one
    in every episode (the largest difference reported).
Writes partA_graph_nets.json (c-curves, D*, per-year means, reading (ii): v4 against each new arm, the checks) and
../migration/a1g_arms.pkl ({arm: {(t, rs, s): (Macro-F1, accuracy)}} for the 12 arms).

    python reports/baseline_completion/complete_partA_graph_nets.py <exports dir>
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports"))
sys.path.insert(0, str(ROOT / "reports" / "migration"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_step4a as A  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import build_strength_report as bsr  # noqa: E402
import explore_x2_local as X2  # noqa: E402

RUNS = X2.RUNS
NETS = ("HFT", "GCN", "GAT")
YEARS = (2019, 2020, 2021, 2022)
MIN_CELL, MAX_YEAR = 0.99, 0.001
HFT_TOL = 0.005


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lr_proba(x: np.ndarray, ys: np.ndarray, support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """step4a_parity.lr_proba(balanced=False, scale=True)."""
    xs, xq = x[support], x[query]
    scaler = StandardScaler().fit(xs)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(xs), ys)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf.predict_proba(scaler.transform(xq))


def load_logp(path: Path, ids: np.ndarray | None) -> tuple[dict, np.ndarray]:
    with np.load(path) as z:
        got = z["ids"].astype(np.int64)
        if ids is not None and not np.array_equal(got, ids):
            raise SystemExit(f"{path}: bank order differs from the frozen TGAR export")
        return {k: np.asarray(z[k]) for k in z.files if k.startswith("logp__")}, got


def arms_of(net: str, logp: dict, part_a: dict) -> dict:
    """{(t, rs, s): {f"{net}+R{1,2}+D{c}": prediction}} over the 144 episodes."""
    out: dict = {}
    for y in YEARS:
        pa = part_a[y]
        for t in (f"{y}Q{q}" for q in (1, 2, 3, 4)):
            truth_all, prev = pa[f"truth__{t}"].astype(np.int64), pa[f"prev__{t}"].astype(np.int64)
            onehot = np.eye(4)[prev]
            for s in (43, 44, 45):
                support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
                ys = truth_all[support]
                for rs in (0, 1, 2):
                    lp = logp[f"logp__{t}__{1234 + rs}"]
                    posts = {f"{net}+R1": lr_proba(lp, ys, support, query),
                             f"{net}+R2": lr_proba(np.hstack([lp, onehot]), ys, support, query)}
                    cell = {}
                    for b, post in posts.items():
                        for c in A.C_ORDER:
                            cell[f"{b}+D{A.c_name(c)}"] = A.map_em(post, c)[1].argmax(axis=1)
                    out[(t, rs, s)] = cell
    return out


def agreement(mine: dict, theirs, what: str) -> dict:
    """Gate on the +Dinf arms (the LR fit itself): agreement >= MIN_CELL in every cell, disagreement <= MAX_YEAR per
    year; theirs(key, arm) -> saved prediction or None. Every compared arm's agreement is reported. The +D(c) arms are
    not gated because EM can amplify the LR fit's cross-machine differences in one cell (TGAR+R1+D30, 2019Q4 / rs 0 /
    s 45: 0.9884, while every arm's mean agreement is 0.9995-0.99995 and the lowest +Dinf cell 0.9950)."""
    rows = {}
    for y in YEARS:
        gated, all_arms, n, exact = [], [], 0, 0
        for key, cell in mine.items():
            if not key[0].startswith(str(y)):
                continue
            for arm, pred in cell.items():
                ref = theirs(key, arm)
                if ref is None:
                    continue
                a = float((pred == ref).mean())
                all_arms.append((a, len(pred)))
                if arm.endswith("+Dinf"):
                    gated.append((a, len(pred)))
                exact += int(a == 1.0)
                n += 1
        if not gated:
            raise SystemExit(f"{what} {y}: no +Dinf arm to compare")
        worst = min(a for a, _ in gated)
        year_dis = sum((1 - a) * m for a, m in gated) / sum(m for _, m in gated)
        rows[str(y)] = {"compared_cells_all_arms": n, "exact_all_arms": exact,
                        "worst_cell_agreement_all_arms": round(min(a for a, _ in all_arms), 6),
                        "year_disagreement_all_arms": round(sum((1 - a) * m for a, m in all_arms)
                                                            / sum(m for _, m in all_arms), 7),
                        "worst_cell_agreement_Dinf": round(worst, 6), "year_disagreement_Dinf": round(year_dis, 7)}
        if worst < MIN_CELL or year_dis > MAX_YEAR:
            raise SystemExit(f"{what} {y}: +Dinf agreement {worst:.4f}, year disagreement {year_dis:.2e}")
    return rows


def main() -> None:
    exports = Path(sys.argv[1])
    records, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    tgar_logp, ids = load_logp(Path(AV.DEFAULT_TGAR), None)
    checks: dict = {"frozen_tgar_export_sha256": sha256(Path(AV.DEFAULT_TGAR))}
    # positive control: the same code on the TGAR export reproduces part A's saved predictions
    tgar = arms_of("TGAR", tgar_logp, part_a)

    def saved_tgar(key, arm):
        k = f"pred__{arm}__{key[0]}__{key[1]}__{key[2]}"
        pa = part_a[int(key[0][:4])]
        return pa[k].astype(np.int64) if k in pa else None
    checks["positive_control_TGAR_vs_part_A"] = agreement(tgar, saved_tgar, "TGAR positive control")
    print("positive control", checks["positive_control_TGAR_vs_part_A"], flush=True)
    ep, _ = X2.comparison_ep()
    arms: dict = {}
    report: dict = {"checks": checks, "nets": {}}
    for net in NETS:
        manifest = json.loads((exports / f"{net}_last_logp.json").read_text(encoding="utf-8"))
        if sha256(exports / f"{net}_last_logp.npz") != manifest["output_sha256"] or manifest["arrays"] != 48:
            raise SystemExit(f"{net}: the export is not its manifest's")
        logp, _ = load_logp(exports / f"{net}_last_logp.npz", ids)
        mine = arms_of(net, logp, part_a)
        truth = {(t, rs, s): part_a[int(t[:4])][f"truth__{t}"].astype(np.int64)[part_a[int(t[:4])][f"query__{t}__{s}"]]
                 for (t, rs, s) in mine}
        scores = {key: {arm: (bsr.macro_f1(p, truth[key]), A.accuracy(p, truth[key])) for arm, p in cell.items()}
                  for key, cell in mine.items()}
        if net == "HFT":
            saved = {}
            for f in (ROOT / "reports" / "hftcrnet_port" / "y1920" / "eval_1920.json",
                      ROOT / "reports" / "hftcrnet_port" / "eval_dev.json"):
                for c in json.loads(f.read_text(encoding="utf-8"))["cells"]:
                    if c["hft_seed"] != 1234 + c["model_seed"]:
                        raise SystemExit(f"{f}: seed pairing")
                    for b in ("HFT+R1", "HFT+R2"):
                        saved[(c["quarter"], c["model_seed"], c["support_seed"], b)] = c["arms"][b]["mf1"]
            diffs = [abs(scores[key][f"{b}+Dinf"][0] - saved[(*key, b)]) for key in scores for b in ("HFT+R1", "HFT+R2")]
            check = {"episodes": len(diffs) // 2, "max_abs_mf1_diff": max(diffs),
                     "exactly_equal_share": float(np.mean([d == 0.0 for d in diffs]))}
            if len(diffs) != 288 or check["max_abs_mf1_diff"] > HFT_TOL:
                raise SystemExit(f"HFT against its saved Macro-F1: {check}")
        else:
            with np.load(ROOT / "reports" / "strength" / "gnn_port" / f"eval_{net}.npz") as z:
                saved_pred = {k: z[k].astype(np.int64) for k in z.files if k.startswith(f"pred__{net}+R")}

            def saved_net(key, arm, sp=saved_pred):
                if not arm.endswith("+Dinf"):
                    return None
                return sp.get(f"pred__{arm[:-len('+Dinf')]}__{key[0]}__{key[1]}__{key[2]}")
            check = agreement(mine, saved_net, f"{net} vs its B+ arm")
        checks[f"{net}_vs_saved_B+"] = check
        print(net, check, flush=True)
        net_rep: dict = {}
        for b in (f"{net}+R1", f"{net}+R2"):
            curve = {A.c_name(c): float(np.mean([scores[k][f"{b}+D{A.c_name(c)}"][0] for k in scores]))
                     for c in A.C_ORDER}
            best = max(curve.values())
            c_star = [A.c_name(c) for c in A.C_ORDER if curve[A.c_name(c)] == best][-1]
            net_rep[b] = {"c_curve_mean_mf1": {k: round(v, 5) for k, v in curve.items()}, "D*": c_star}
            for label, c in (("D100", "100"), ("D*", c_star)):
                arm = f"{b}+{label}"
                arms[arm] = {k: scores[k][f"{b}+D{c}"] for k in scores}
                yearly = {str(y): float(np.mean([v[0] for k, v in arms[arm].items() if k[0].startswith(str(y))]))
                          for y in YEARS}
                v4_minus = {}
                for y in YEARS:
                    cells: dict = {}
                    for k, v in arms[arm].items():
                        if k[0].startswith(str(y)):
                            cells.setdefault((k[1], k[2]), []).append(ep[k]["v4"] - v[0])
                    d = [float(np.mean(v)) for v in cells.values()]
                    v4_minus[str(y)] = (round(float(np.mean(d)), 4), int(sum(x > 0 for x in d)))
                net_rep[arm] = {"yearly_mf1": {y: round(v, 4) for y, v in yearly.items()},
                                "reading_ii_v4_minus_arm (mean d, cells d>0)": v4_minus}
        report["nets"][net] = net_rep
    (ROOT / "reports" / "migration" / "a1g_arms.pkl").write_bytes(pickle.dumps(arms))
    report["arms"] = sorted(arms)
    report["exports"] = {net: sha256(exports / f"{net}_last_logp.npz") for net in NETS}
    out = ROOT / "reports" / "baseline_completion" / "partA_graph_nets.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    for net, rep in report["nets"].items():
        for arm, v in rep.items():
            print(f"{arm:14s}", v)


if __name__ == "__main__":
    main()
