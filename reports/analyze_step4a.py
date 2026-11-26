"""Baseline completion part A: recompute the part-A arms from the saved arrays and read v4 against them.

  python reports/analyze_step4a.py --run runs/step4a_<ts> --write-json <out.json> --write-md <out.md>

1. Recomputation from the saved arrays, independent of the runner's code:
   - every new arm's Macro-F1 and accuracy re-scored from its saved query predictions (Macro-F1 summed explicitly
     left to right, as Python 3.11's sum() does) must equal the record;
   - every b+D<c> arm recomputed from the saved base posteriors with an EM written here (uniform source prior, c
     pseudo-counts per class, the runner's tolerance and iteration cap), and LS-6 / LS-1 / LS-7 / LS-9 / LS-8 from the
     saved SL+PT posteriors; the predictions must agree with the saved ones (the count of differing banks is
     reported; the runner's EM returns the posteriors of its second-to-last prior, so a bank on an exact tie
     could differ);
   - the TGAR agreement check re-read from the record.
2. B+ exactly as reports/build_strength_report.py assembles it (same sources); the part-A record's copies of the
   non-graph baselines, M2 and v4 must equal those episodes.
3. The reading: D* per base (mean over the 144 development episodes, ties -> the larger c); (i) v4 against B+
   together with every A1 arm computed, (ii) v4 against each A1 arm alone, both with the criterion (mean d > 0 and
   d > 0 in at least 7 of 9 cells, d = v4 minus the cellwise max); the whole c-curves; A2 (LS-4 / LS-7 / LS-8
   selected by the mean over the 144 episodes, first in grid order on a tie).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_strength_report as bsr  # noqa: E402

REGISTRATION_SHA256 = "092f0a99e92a87178fa60e349d2a8a2ca0e429c056662d75aeb6227a190aace4"
ADDENDUM1_SHA256 = "054187e179ac0af353d251e4a58917501ec2815e6ada3fe08d4441825d52e487"
RUNNER_SHA256 = "3f19af91cd89cea10d40275f129933a596d885c3468d50275f39699ffe58c7e3"
YEARS = bsr.YEARS
V4 = "SL+PT+D"                        # the part-A record's name for v4; the strength episodes call it abl-F1
BASES = ("persistence+R", "support_LR", "P", "M2", "TGAR+R1", "TGAR+R2")
PENDING_BASES = ("HFT+R1", "HFT+R2", "GCN+R1", "GCN+R2", "GAT+R1", "GAT+R2")
CS = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
C_ORDER = (*CS, float("inf"))         # ties -> the larger c: the later one in this order
DELTAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
WEIGHTS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
TRIPLES = tuple(itertools.product(WEIGHTS, repeat=3))
EM_TOL, EM_MAX_ITER = 1e-10, 1000
MIN_CELL_AGREEMENT, MAX_YEAR_DISAGREEMENT = 0.99, 0.001
STRENGTH_SOURCES = {
    "v19": "reports/strength/vehicle19_ablation",
    "v20": "reports/strength/vehicle20",
    "hft": ("reports/hftcrnet_port/eval_dev.json", "reports/hftcrnet_port/y1920/eval_1920.json"),
    "tgar": "reports/tgar_port/eval_tgar.json",
    "gnn": ("reports/strength/gnn_port/eval_GCN.json", "reports/strength/gnn_port/eval_GAT.json"),
    "o_fill": "runs/o_fill_20260924_072053",
}


def c_name(c: float) -> str:
    return "inf" if c == float("inf") else f"{c:g}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((pred == truth).mean())


# ------------------------------------------------------------------------------ independent re-implementations
def map_em(post: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """EM for the query's class prior (source prior uniform), c pseudo-counts per class in the M-step; returns the
    prior and the posteriors re-weighted by the final prior (c = inf keeps the uniform prior)."""
    q = np.full(4, 0.25)
    if c == float("inf"):
        return q, post
    n = len(post)
    for _ in range(EM_MAX_ITER):
        w = post * (q / 0.25)
        w = w / w.sum(axis=1, keepdims=True)
        new = (w.sum(axis=0) + c) / (n + 4 * c)
        moved = float(np.abs(new - q).max())
        q = new
        if moved < EM_TOL:
            break
    w = post * (q / 0.25)
    return q, w / w.sum(axis=1, keepdims=True)


def reweight(post: np.ndarray, q: np.ndarray) -> np.ndarray:
    w = post * (q / 0.25)
    return w / w.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------------- loading
def load_part_a(run: Path) -> tuple[dict, dict]:
    records, arrays = {}, {}
    for y in YEARS:
        p = run / "out" / f"step4a_{y}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        if (rec["registration_sha256"], rec["addendum1_sha256"], rec["runner_sha256"], rec["year"]) != (
                REGISTRATION_SHA256, ADDENDUM1_SHA256, RUNNER_SHA256, y):
            raise SystemExit(f"{p.name}: not the expected part-A run for {y}")
        for key in ("check_v16", "check_v20", "check_v20_extra"):
            if rec[key]["checked"] != 36:
                raise SystemExit(f"{p.name}: {key} covered {rec[key]['checked']} cells, not 36")
        npz = run / "out" / f"step4a_{y}_arrays.npz"
        if sha256(npz) != rec["arrays_sha256"]:
            raise SystemExit(f"{npz.name}: not the arrays its record names")
        records[y], arrays[y] = rec, np.load(npz)
    return records, arrays


def strength_episodes(root: Path) -> dict:
    """B+ per episode, assembled with build_strength_report's own functions from its own sources."""
    s = {k: (tuple(root / x for x in v) if isinstance(v, tuple) else root / v) for k, v in STRENGTH_SOURCES.items()}
    episodes, _, v19_files = bsr.load_vehicle19(s["v19"])
    bsr.join_vehicle20(episodes, s["v20"], v19_files)
    for p in s["hft"]:
        bsr.join(episodes, bsr.cells_of(p), p.name, "HFT", 1234)
    tgar_cells = bsr.cells_of(s["tgar"])
    bsr.rescore(s["tgar"], tgar_cells)
    bsr.join(episodes, tgar_cells, s["tgar"].name, "TGAR", 1234)
    for p in s["gnn"]:
        cells = bsr.cells_of(p)
        net = "GCN" if any("GCN_last" in c["arms"] for c in cells) else "GAT"
        bsr.rescore(p, cells)
        bsr.join(episodes, cells, p.name, net, 1234)
    o = bsr.o_values(s["o_fill"])
    for (t, _, sd), arms in episodes.items():
        if (t, sd) in o:
            arms["O"] = o[(t, sd)]
    return episodes


# ------------------------------------------------------------------------------------------- recomputation
def recompute(records: dict, arrays: dict, episodes: dict) -> tuple[dict, dict]:
    """Returns (per-episode Macro-F1 of every part-A arm, keyed like the strength episodes, and the check tallies)."""
    tally = {"rescored_values": 0, "em_arms_recomputed": 0, "em_banks_differing": 0, "ls_arms_recomputed": 0,
             "ls_banks_differing": 0, "ls8_scores_recomputed": 0, "copies_checked": 0, "em_prior_max_abs_diff": 0.0}
    part_a: dict[tuple, dict[str, float]] = {}
    for y in YEARS:
        rec, z = records[y], arrays[y]
        names = rec["arms"]
        for c in rec["cells"]:
            t, rs, sd = c["quarter"], c["model_seed"], c["support_seed"]
            key = (t, rs, sd)
            truth = z[f"truth__{t}"][z[f"query__{t}__{sd}"]].astype(np.int64)
            ys = z[f"truth__{t}"][z[f"support__{t}__{sd}"]].astype(np.int64)
            # the non-graph baselines, M2 and v4 must be the strength episodes' values (v4 = abl-F1 there)
            for mine, theirs in (("persistence", "persistence"), ("persistence+R", "persistence+R"),
                                 ("support_LR", "support_LR"), ("P", "P"), ("M2", "M2"), (V4, bsr.MAIN)):
                if c["arms"][mine]["mf1"] != episodes[key][theirs]:
                    raise SystemExit(f"{key} {mine}: the part-A record differs from the strength episodes")
                tally["copies_checked"] += 1
            preds = {a: z[f"pred__{a}__{t}__{rs}__{sd}"].astype(np.int64) for a in names}
            row = {}
            for a in names:
                f1, acc = bsr.macro_f1(preds[a], truth), accuracy(preds[a], truth)
                if f1 != c["arms"][a]["mf1"] or acc != c["arms"][a]["acc"]:
                    raise SystemExit(f"{key} {a}: re-scored value differs from the record")
                tally["rescored_values"] += 1
                row[a] = f1
            # A1: b+D<c> from the saved base posteriors
            for b in BASES:
                post = z[f"post__{b}__{t}__{rs}__{sd}"]
                for cc in C_ORDER:
                    q, adj = map_em(post, cc)
                    arm = f"{b}+D{c_name(cc)}"
                    tally["em_banks_differing"] += int((adj.argmax(axis=1) != preds[arm]).sum())
                    tally["em_arms_recomputed"] += 1
                    if cc != float("inf"):
                        diff = float(np.abs(q - np.asarray(c["new_diagnostics"][arm]["prior"])).max())
                        tally["em_prior_max_abs_diff"] = max(tally["em_prior_max_abs_diff"], diff)
            # A2 (the parts computable from the saved SL+PT posteriors without refitting)
            post = z[f"post_slpt__{t}__{rs}__{sd}"]
            mine = {"LS0": post.argmax(axis=1)}
            q_em = None
            for cc in CS:
                q, adj = map_em(post, cc)
                mine[f"LS6-c{c_name(cc)}"] = adj.argmax(axis=1)
                if cc == 0.0:
                    q_em = q
            mine["LS6-cinf"], mine["LS1-EM"] = mine["LS0"], mine["LS6-c0"]
            for tau in TAUS:
                qt = q_em ** tau
                mine[f"LS7-tau{tau:g}"] = reweight(post, qt / qt.sum()).argmax(axis=1)
            mine["LS9-oracle"] = reweight(post, np.bincount(truth, minlength=4) / len(truth)).argmax(axis=1)
            mine["LS3-BBSE"] = reweight(post, np.asarray(c["new_diagnostics"]["LS3-BBSE"]["q"])).argmax(axis=1)
            mine["LS5-MAPLS"] = reweight(post, np.asarray(c["new_diagnostics"]["LS5-MAPLS"]["q"])).argmax(axis=1)
            for d in DELTAS:
                q = np.asarray(c["new_diagnostics"]["LS4-RLLS"][f"{d:g}"])
                mine[f"LS4-RLLS-{d:g}"] = reweight(post, q).argmax(axis=1)
            for a, p in mine.items():
                tally["ls_banks_differing"] += int((p != preds[a]).sum())
                tally["ls_arms_recomputed"] += 1
            # BBSE's q itself, from the cross-fitted support posteriors
            oof = z[f"oof_slpt__{t}__{rs}__{sd}"]
            conf = oof.T @ np.eye(4)[ys] / len(ys)
            w = np.linalg.solve(conf, post.mean(axis=0))
            q = np.clip(0.25 * w, 0.0, None)
            q = q / q.sum()
            if float(np.abs(q - np.asarray(c["new_diagnostics"]["LS3-BBSE"]["q"])).max()) > 1e-9:
                raise SystemExit(f"{key}: BBSE's prior differs from the recomputed one")
            # LS-8: every decision-weight triple re-scored
            for i, triple in enumerate(TRIPLES):
                pred = (post * np.array((1.0, *triple))).argmax(axis=1)
                if (bsr.macro_f1(pred, truth), accuracy(pred, truth)) != tuple(c["ls8_scores"][i]):
                    raise SystemExit(f"{key}: LS-8 triple {triple} re-scored value differs from the record")
                row[f"LS8-{i}"] = c["ls8_scores"][i][0]
                tally["ls8_scores_recomputed"] += 1
            part_a[key] = row
    return part_a, tally


def tgar_agreement(records: dict) -> dict:
    out = {}
    for y in YEARS:
        cells = records[y]["tgar_agreement"]["cells"]
        dis = sum(a["disagree_banks"] for a in cells) / sum(a["query"] for a in cells)
        if abs(dis - records[y]["tgar_agreement"]["year_disagreement"]) > 1e-15:
            raise SystemExit(f"{y}: the record's year disagreement is not its cells' total")
        worst = min(a["agree"] for a in cells)
        if worst < MIN_CELL_AGREEMENT or dis > MAX_YEAR_DISAGREEMENT:
            raise SystemExit(f"{y}: the TGAR agreement check fails")
        out[str(y)] = {"year_disagreement": dis, "worst_cell_agreement": worst,
                       "cell_arms_with_any_difference": sum(a["disagree_banks"] > 0 for a in cells),
                       "max_abs_mf1_diff": max(abs(a["mf1_diff"]) for a in cells)}
    return out


# -------------------------------------------------------------------------------------------------- reading
def cell_means(ep: dict, arm: str, year: int) -> dict[tuple, float]:
    acc: dict[tuple, list] = {}
    for (t, rs, sd), arms in ep.items():
        if int(t[:4]) == year and arm in arms:
            acc.setdefault((rs, sd), []).append(arms[arm])
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) == 4}


def criterion(ep: dict, arms: tuple[str, ...]) -> dict:
    out = {}
    for y in YEARS:
        main = cell_means(ep, "v4", y)
        per = {a: cell_means(ep, a, y) for a in arms}
        missing = [a for a in arms if len(per[a]) != 9]
        if missing or len(main) != 9:
            out[str(y)] = {"state": "INCOMPLETE", "missing": missing}
            continue
        keys = sorted(main)
        d = [main[k] - max(per[a][k] for a in arms) for k in keys]
        out[str(y)] = {"state": "HOLDS" if np.mean(d) > 0 and sum(x > 0 for x in d) >= 7 else "FAILS",
                       "mean_d": float(np.mean(d)), "cells_positive": int(sum(x > 0 for x in d)),
                       "min_d": float(min(d)),
                       "strongest_by_cell": {f"{k[0]}/{k[1]}": max(arms, key=lambda a: per[a][k]) for k in keys}}
    states = [r["state"] for r in out.values()]
    out["overall"] = "HOLDS" if all(s == "HOLDS" for s in states) else (
        "INCOMPLETE" if "INCOMPLETE" in states else "FAILS")
    return out


def yearly(ep: dict, arm: str) -> dict:
    out = {}
    for y in YEARS:
        cm, v4 = cell_means(ep, arm, y), cell_means(ep, "v4", y)
        if len(cm) != 9:
            out[str(y)] = None
            continue
        d = [v4[k] - cm[k] for k in sorted(cm)]
        out[str(y)] = {"mf1": float(np.mean(list(cm.values()))), "v4_minus": float(np.mean(d)),
                       "v4_wins": int(sum(x > 0 for x in d))}
    return out


def overall_mean(ep: dict, arm: str) -> float:
    vals = [arms[arm] for arms in ep.values() if arm in arms]
    if len(vals) != 144:
        raise SystemExit(f"{arm}: {len(vals)} episodes, not 144")
    return float(np.mean(vals))


def select(ep: dict, candidates: list[str], larger_on_tie: bool) -> tuple[str, list]:
    scores = [(a, overall_mean(ep, a)) for a in candidates]
    best = max(s for _, s in scores)
    tied = [a for a, s in scores if s == best]
    return (tied[-1] if larger_on_tie else tied[0]), scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--write-json", type=Path)
    ap.add_argument("--write-md", type=Path)
    args = ap.parse_args()
    root = HERE.parent
    records, arrays = load_part_a(args.run)
    episodes = strength_episodes(root)
    part_a, tally = recompute(records, arrays, episodes)
    if tally["em_banks_differing"] or tally["ls_banks_differing"]:
        print("WARNING: recomputed predictions differ from the saved ones on",
              tally["em_banks_differing"], "+", tally["ls_banks_differing"], "banks")
    agreement = tgar_agreement(records)

    ep = {}
    for key, arms in episodes.items():
        row = {a: v for a, v in arms.items() if a in bsr.B_PLUS}
        row["v4"] = arms[bsr.MAIN]
        row.update(part_a[key])
        ep[key] = row
    d_star, c_curves = {}, {}
    for b in BASES:
        arm, scores = select(ep, [f"{b}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        d_star[b] = arm
        c_curves[b] = {a: s for a, s in scores}
        for key in ep:
            ep[key][f"{b}+D*"] = ep[key][arm]
    a1 = tuple(x for b in BASES for x in (f"{b}+D100", f"{b}+D*"))
    reading_i = criterion(ep, tuple(bsr.B_PLUS) + a1)
    reading_ii = {a: criterion(ep, (a,)) for a in a1}
    ls4, ls4_scores = select(ep, [f"LS4-RLLS-{d:g}" for d in DELTAS], larger_on_tie=False)
    ls7, ls7_scores = select(ep, [f"LS7-tau{t:g}" for t in TAUS], larger_on_tie=False)
    ls8, ls8_scores = select(ep, [f"LS8-{i}" for i in range(len(TRIPLES))], larger_on_tie=False)
    ls_rows = ["LS0", "LS1-EM", "LS2-BCTS", "LS3-BBSE", ls4, "LS5-MAPLS", *(f"LS6-c{c_name(c)}" for c in C_ORDER),
               ls7, ls8, "LS9-oracle"]
    lambdas = [c["new_diagnostics"]["LS5-MAPLS"]["lambda"] for y in YEARS for c in records[y]["cells"]]
    result = {
        "registration_sha256": REGISTRATION_SHA256, "addendum1_sha256": ADDENDUM1_SHA256,
        "run": str(args.run), "records_sha256": {str(y): sha256(args.run / "out" / f"step4a_{y}.json") for y in YEARS},
        "recomputation": tally, "tgar_agreement": agreement,
        "d_star": d_star, "c_curves_mean_over_144": c_curves,
        "reading_i_Bplus_and_A1": reading_i, "reading_ii_each_A1_arm": reading_ii,
        "pending_arms": [f"{b}+D100" for b in PENDING_BASES] + [f"{b}+D*" for b in PENDING_BASES],
        "a1_yearly": {a: yearly(ep, a) for a in (*a1, *(f"{b}+D{c_name(c)}" for b in BASES for c in C_ORDER))},
        "bplus_yearly": {a: yearly(ep, a) for a in bsr.B_PLUS},
        "ls_selected": {"LS4": ls4, "LS7": ls7, "LS8": ls8, "LS8_triple": list(TRIPLES[int(ls8.split("-")[1])])},
        "ls_selection_scores": {"LS4": ls4_scores, "LS7": ls7_scores,
                                "LS8_top5": sorted(ls8_scores, key=lambda x: -x[1])[:5]},
        "ls_yearly": {a: yearly(ep, a) for a in ls_rows},
        "mapls_lambda": {"min": min(lambdas), "median": float(np.median(lambdas)), "max": max(lambdas)},
        "v4_yearly": {str(y): float(np.mean(list(cell_means(ep, "v4", y).values()))) for y in YEARS},
    }
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.write_json:
        args.write_json.write_text(text, encoding="utf-8", newline="\n")
    enc = sys.stdout.encoding or "utf-8"
    summary = {"recomputation": tally, "tgar_agreement": agreement, "d_star": d_star,
               "reading_i": {y: {k: v for k, v in r.items() if k != "strongest_by_cell"} if isinstance(r, dict) else r
                             for y, r in reading_i.items()},
               "ls_selected": result["ls_selected"], "mapls_lambda": result["mapls_lambda"]}
    print(json.dumps(summary, indent=1, ensure_ascii=False).encode(enc, errors="replace").decode(enc))


if __name__ == "__main__":
    main()
