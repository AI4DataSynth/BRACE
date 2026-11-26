"""SOTA v7 selection: recompute every v7 candidate from the saved arrays and read it against the comparison set.

    python reports/analyze_v7.py --v7-run <v7 run> --registration <v7 rule> --part-a runs/step4a_<ts> \\
        --part-b-run <part B run> --part-b-registration <part B rule> --part-b-selected <part B selected.json> \\
        --write-json reports/baseline_completion/v7_selection.json [--tgar <TGAR export>]

1. Every candidate is recomputed from the v7 run's saved arrays, and the run stops on a failed check:
   - records: the pinned runner, the rule file's sha256, part A's and part B's arrays, 36 cells per year and tier;
   - inputs, to the bit: SLPT's out-of-fold posteriors = part A's oof_slpt; every bank's P posteriors on the query =
     part A's post__P; every bank's TGAR log-posteriors = the frozen export;
   - refitted here (StandardScaler + LR(C=1), the R2 model; own fold split): the out-of-fold posteriors of M2, TR2
     and the two LightGBM sources, and V7-R's and V7-R+'s query posteriors. Their argmax must agree with the saved
     posteriors on >= 99% of the rows of every cell and on all but <= 0.1% of all rows (part B's R2 thresholds;
     LR fits are not bitwise equal across machines);
   - V7-A, V7-G, V7-A+ pooled again here from the saved component posteriors (relative difference <= 1e-12);
   - V7-S, V7-S+ weights searched again here (own recursion over the grid) from the saved out-of-fold posteriors
     (equal); also reported: how often the weights from the refitted out-of-fold posteriors are the same;
   - every saved prediction: MAP-EM recomputed with analyze_step4a's own EM (0 differing banks) and re-scored.
   V7-B needs every bank's features, which this machine does not hold; its saved posteriors are the record (the
   frozen reproduction of the selected candidate re-runs every candidate's code).
2. The comparison set is assembled exactly as analyze_step4b's reading assembles it, with its own functions, checks
   and thresholds: B+ (21 arms), A1 (each base +D100 and +D*), every part-B arm.
3. Each candidate's c = D*: the c with the highest mean Macro-F1 over its 144 development episodes, ties -> the
   larger c. Criterion per year (analyze_step4a.criterion with the candidate in v4's place): mean d > 0 and d > 0 in
   at least 7 of 9 cells, all four years. An incomplete reading stops the run. Selection: among passing candidates
   the largest worst-year mean d; ties -> the order of CANDIDATES (simplest first). None passing -> no v7.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_step4a as A  # noqa: E402
import analyze_step4b as B  # noqa: E402
import build_strength_report as bsr  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
CANDIDATES = ("V7-A", "V7-G", "V7-R", "V7-S", "V7-B", "V7-A+", "V7-R+", "V7-S+")
TIER = {"V7-A": 1, "V7-G": 1, "V7-R": 1, "V7-S": 1, "V7-B": 1, "V7-A+": 2, "V7-R+": 2, "V7-S+": 2}
RUNNER_SHA256 = "4c15ac7650630b2468072d280ff75ce0b5ac71d7b897299203bffb84e228a5a0"
GRID_UNITS = 20
TIE_TOL = 1e-12
FAMILIES = ("plain", "nfa")
C_ORDER = A.C_ORDER
POOL_RTOL = 1e-12
TGAR_SEED_BASE = 1234
DEFAULT_TGAR = HERE.parent / "frozen" / "SOTA_v4_20260924" / "inputs" / "tgar_last_logp.npz"


def c_name(c: float) -> str:
    return A.c_name(c)


# ------------------------------------------------------------------------------ independent re-implementations
def compositions(k: int, n: int) -> list[tuple[int, ...]]:
    """Every k-tuple of non-negative integers summing to n, lexicographic (recursion, not stars and bars)."""
    if k == 1:
        return [(n,)]
    return [(first, *rest) for first in range(n + 1) for rest in compositions(k - 1, n - first)]


def weights(oofs: list[np.ndarray], ys: np.ndarray) -> list[float]:
    own = [np.asarray(p, dtype=np.float64)[np.arange(len(ys)), ys] for p in oofs]
    k = len(oofs)
    rows = []
    for u in compositions(k, GRID_UNITS):
        mixed = sum((u[j] / GRID_UNITS) * own[j] for j in range(k))
        rows.append((float(-np.mean(np.log(np.clip(mixed, 1e-12, None)))), u))
    best = min(r[0] for r in rows)
    tied = [u for loss, u in rows if loss <= best + TIE_TOL]
    near = min(sum((k * x - GRID_UNITS) ** 2 for x in u) for u in tied)
    pick = next(u for u in tied if sum((k * x - GRID_UNITS) ** 2 for x in u) == near)
    return [x / GRID_UNITS for x in pick]


def linear(posts: list[np.ndarray]) -> np.ndarray:
    return sum(np.asarray(p, dtype=np.float64) for p in posts) / len(posts)


def geometric(posts: list[np.ndarray]) -> np.ndarray:
    g = np.exp(sum(np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)) for p in posts) / len(posts))
    return g / g.sum(axis=1, keepdims=True)


def scaled_lr(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """The R2 model (StandardScaler + LR(C=1, lbfgs, max_iter 5000)), refitted here."""
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(x_train), y_train)
    return clf.predict_proba(scaler.transform(x_test))


def refit_oof(x: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Out-of-fold R2 posteriors on the support rows x (own split: StratifiedKFold(5, shuffle, random_state 0))."""
    out = np.zeros((len(ys), 4))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros((len(ys), 1)), ys):
        out[test] = scaled_lr(x[train], ys[train], x[test])
    return out


class Agreement:
    """argmax agreement of refitted against saved posteriors, per cell and overall (part B's R2 thresholds)."""

    def __init__(self):
        self.rows = self.differing = 0
        self.worst = 1.0

    def add(self, mine: np.ndarray, saved: np.ndarray) -> None:
        d = int((np.asarray(mine).argmax(1) != np.asarray(saved).argmax(1)).sum())
        self.rows += len(mine)
        self.differing += d
        self.worst = min(self.worst, 1.0 - d / len(mine))

    def check(self, what: str) -> dict:
        share = self.differing / self.rows if self.rows else 0.0
        if self.worst < B.MIN_R2_CELL_AGREEMENT or share > B.MAX_R2_DISAGREEMENT:
            raise SystemExit(f"{what}: worst cell agreement {self.worst:.4f}, overall disagreement {share:.2e}")
        return {"rows": self.rows, "differing": self.differing, "worst_cell_agreement": self.worst}


# ---------------------------------------------------------------------------------------------- the v7 runs
def check_record(rec: dict, path: Path, registration: str, tier: str, year: int, part_a_sha: str) -> None:
    expected = {"runner_sha256": RUNNER_SHA256, "registration_sha256": registration, "tier": tier, "year": year,
                "part_a_arrays_sha256": part_a_sha}
    for key, value in expected.items():
        if rec.get(key) != value:
            raise SystemExit(f"{path.name}: {key} = {rec.get(key)!r}, expected {value!r}")
    if len(rec["cells"]) != 36:
        raise SystemExit(f"{path.name}: {len(rec['cells'])} cells")


def candidates(v7_run: Path, registration: str, part_a_records: dict, part_a_arrays: dict, part_b_run: Path,
               part_b_selected: dict, tgar_path: Path) -> tuple[dict, dict, dict]:
    """name -> c -> {(t, rs, s): mf1}, the recomputation tally, and the V7-S / V7-S+ weights per cell."""
    out: dict = {n: {c_name(c): {} for c in C_ORDER} for n in CANDIDATES}
    tally: dict = defaultdict(float)
    tally["pool_max_rel_diff"] = 0.0
    agree = {k: Agreement() for k in ("oof_M2", "oof_TR2", "oof_Gplain", "oof_Gnfa", "V7-R", "V7-R+")}
    kept_weights: dict = {"V7-S": [], "V7-S+": []}
    configs = {f: str(part_b_selected["families"][f]["arms"]["G+R2+D*"]["config"]) for f in FAMILIES}
    tgar = np.load(tgar_path)
    for y in YEARS:
        pa = part_a_arrays[y]
        recs, arrs = {}, {}
        for tier in ("tier1", "tier2"):
            path = v7_run / "out" / f"v7_{tier}_{y}.json"
            rec = json.loads(path.read_text(encoding="utf-8"))
            check_record(rec, path, registration, tier, y, part_a_records[y]["arrays_sha256"])
            npz = v7_run / "out" / f"v7_{tier}_{y}_arrays.npz"
            if A.sha256(npz) != rec["arrays_sha256"]:
                raise SystemExit(f"{npz.name}: not the arrays its record names")
            recs[tier], arrs[tier] = rec, np.load(npz)
        if recs["tier2"]["tier1_arrays_sha256"] != recs["tier1"]["arrays_sha256"]:
            raise SystemExit(f"{y}: tier 2 did not read this tier 1")
        if recs["tier2"]["part_b_configs"] != configs:
            raise SystemExit(f"{y}: tier 2 used configurations {recs['tier2']['part_b_configs']}, not {configs}")
        part_b = {}
        for f in FAMILIES:
            b_npz = part_b_run / "out" / f"final_{f}_{y}_arrays.npz"
            if A.sha256(b_npz) != recs["tier2"]["part_b_arrays_sha256"][f]:
                raise SystemExit(f"{y}: tier 2 did not read part B's {b_npz.name}")
            part_b[f] = np.load(b_npz)
        a1, a2 = arrs["tier1"], arrs["tier2"]
        seen_quarter_seed = set()
        for tier in ("tier1", "tier2"):
            for cell in recs[tier]["cells"]:
                t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
                key = f"{t}__{rs}__{s}"
                support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
                truth_all = pa[f"truth__{t}"].astype(np.int64)
                prev = pa[f"prev__{t}"].astype(np.int64)
                truth, ys = truth_all[query], truth_all[support]
                p_all, t_all = a1[f"p_all__{t}__{rs}"], a1[f"tgar_all__{t}__{rs}"]
                if (t, rs) not in seen_quarter_seed:
                    if not np.array_equal(t_all, tgar[f"logp__{t}__{TGAR_SEED_BASE + rs}"]):
                        raise SystemExit(f"{t}/{rs}: tier 1's TGAR input is not the frozen export")
                    seen_quarter_seed.add((t, rs))
                    tally["inputs_checked"] += 1
                if not np.array_equal(p_all[query], pa[f"post__P__{key}"]):
                    raise SystemExit(f"{key}: tier 1's P posteriors are not part A's")
                lp = np.log(np.clip(p_all, 1e-6, 1.0))
                trio = [pa[f"post_slpt__{key}"], pa[f"post__M2__{key}"], pa[f"post__TGAR+R2__{key}"]]
                trio_oof = [a1[f"oof__{n}__{key}"] for n in ("SLPT", "M2", "TR2")]
                mine: dict = {}
                if tier == "tier1":
                    if not np.array_equal(trio_oof[0], pa[f"oof_slpt__{key}"]):
                        raise SystemExit(f"{key}: SLPT's out-of-fold posteriors are not part A's")
                    r_p = np.hstack([lp, np.eye(4)[prev]])
                    r_t = np.hstack([t_all, np.eye(4, dtype=np.float32)[prev]])
                    oof_m2, oof_tr2 = refit_oof(r_p[support], ys), refit_oof(r_t[support], ys)
                    agree["oof_M2"].add(oof_m2, trio_oof[1])
                    agree["oof_TR2"].add(oof_tr2, trio_oof[2])
                    r_all = np.hstack([lp, t_all, np.eye(4)[prev]])
                    agree["V7-R"].add(scaled_lr(r_all[support], ys, r_all[query]), a1[f"post__V7-R__{key}"])
                    mine["V7-A"], mine["V7-G"] = linear(trio), geometric(trio)
                    w = weights(trio_oof, ys)
                    if w != cell["v7s_weights"]:
                        raise SystemExit(f"{key}: V7-S weights {cell['v7s_weights']} here {w}")
                    tally["weights_same_from_refits"] += weights([trio_oof[0], oof_m2, oof_tr2], ys) == w
                    kept_weights["V7-S"].append(w)
                    mine["V7-S"] = sum(wj * np.asarray(p, np.float64) for wj, p in zip(w, trio))
                    names = [n for n in CANDIDATES if TIER[n] == 1]
                    src = a1
                else:
                    g_q = [part_b[f][f"r2post__{configs[f]}__{t}__{rs}__{s}"] for f in FAMILIES]
                    g_oof = [a2[f"oof__G{f}__{key}"] for f in FAMILIES]
                    g_lp, g_refit = [], []
                    for f, saved in zip(FAMILIES, g_oof):
                        lg = np.log(np.clip(part_b[f][f"post__{configs[f]}__{t}__{rs}"], 1e-6, 1.0))
                        g_lp.append(lg)
                        g_refit.append(refit_oof(np.hstack([lg, np.eye(4)[prev]])[support], ys))
                        agree[f"oof_G{f}"].add(g_refit[-1], saved)
                    r_all = np.hstack([lp, t_all, *g_lp, np.eye(4)[prev]])
                    agree["V7-R+"].add(scaled_lr(r_all[support], ys, r_all[query]), a2[f"post__V7-R+__{key}"])
                    mine["V7-A+"] = linear(trio + g_q)
                    w = weights(trio_oof + g_oof, ys)
                    if w != cell["v7s_plus_weights"]:
                        raise SystemExit(f"{key}: V7-S+ weights {cell['v7s_plus_weights']} here {w}")
                    kept_weights["V7-S+"].append(w)
                    mine["V7-S+"] = sum(wj * np.asarray(p, np.float64) for wj, p in zip(w, trio + g_q))
                    names = [n for n in CANDIDATES if TIER[n] == 2]
                    src = a2
                for name in names:
                    saved = src[f"post__{name}__{key}"]
                    if name in mine:
                        rel = float(np.abs(mine[name] - saved).max() / np.abs(saved).max())
                        tally["pool_max_rel_diff"] = max(tally["pool_max_rel_diff"], rel)
                        if rel > POOL_RTOL:
                            raise SystemExit(f"{key}: {name}'s posteriors differ here by {rel:.2e}")
                    for c in C_ORDER:
                        arm = f"{name}+D{c_name(c)}"
                        pred = src[f"pred__{arm}__{key}"].astype(np.int64)
                        tally["em_banks_differing"] += int((A.map_em(saved, c)[1].argmax(1) != pred).sum())
                        if name in mine:
                            tally["pool_em_banks_differing"] += int(
                                (A.map_em(mine[name], c)[1].argmax(1) != pred).sum())
                        mf1, acc = bsr.macro_f1(pred, truth), A.accuracy(pred, truth)
                        if (mf1, acc) != (cell["scores"][arm]["mf1"], cell["scores"][arm]["acc"]):
                            raise SystemExit(f"{key}: {arm} re-scored differently")
                        tally["rescored"] += 1
                        out[name][c_name(c)][(t, rs, s)] = mf1
    if tally["em_banks_differing"] or tally["pool_em_banks_differing"]:
        raise SystemExit(f"MAP-EM recomputation differs: {tally['em_banks_differing']} / "
                         f"{tally['pool_em_banks_differing']} banks")
    tally["refits"] = {k: a.check(k) for k, a in agree.items()}
    for name in CANDIDATES:
        for c, eps in out[name].items():
            if len(eps) != 36 * len(YEARS):
                raise SystemExit(f"{name}+D{c}: {len(eps)} episodes")
    return out, dict(tally), kept_weights


# ------------------------------------------------------------------------------------ the comparison set
def comparison_set(args) -> tuple[dict, tuple, dict]:
    """analyze_step4b.read's episodes (v4, B+, A1 with each base's D*, every part-B arm), the set's arm names, and
    the recomputation records of parts A and B."""
    registration_b = A.sha256(args.part_b_registration)
    sel = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
    scores = B.search_scores(args.part_b_run, registration_b)
    if B.select(scores) != sel:
        raise SystemExit("part B's selection file is not what its search logs give")
    records, arrays = A.load_part_a(args.part_a)
    tally: dict = defaultdict(float)
    tally["r2_max_abs_diff"] = 0.0
    r2_cells: list = []
    gbdt = B.check_gbdt(args.part_b_run, sel, scores, arrays, tally, registration_b, r2_cells)
    tabpfn = B.check_tabpfn(args.part_b_run, arrays, tally, registration_b)
    if tally["gbdt_em_banks_differing"] or tally["tabpfn_em_banks_differing"]:
        raise SystemExit("part B's MAP-EM recomputation differs")
    worst = min(1.0 - d / n for *_, d, n in r2_cells)
    if worst < B.MIN_R2_CELL_AGREEMENT or tally["r2_banks_differing"] / tally["r2_banks"] > B.MAX_R2_DISAGREEMENT:
        raise SystemExit("part B's R2 refit agreement is below its thresholds")
    tally["r2_worst_cell_agreement"] = worst
    b_arms, _ = B.part_b_episodes(sel, gbdt, tabpfn)
    episodes = A.strength_episodes(HERE.parent)
    part_a, a_tally = A.recompute(records, arrays, episodes)
    ep = {}
    for key, arms in episodes.items():
        row = {a: v for a, v in arms.items() if a in bsr.B_PLUS}
        row["v4"] = arms[bsr.MAIN]
        row.update(part_a[key])
        for name, eps in b_arms.items():
            row[name] = eps[key]
        ep[key] = row
    for b in A.BASES:
        arm, _ = A.select(ep, [f"{b}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        for key in ep:
            ep[key][f"{b}+D*"] = ep[key][arm]
    a1 = tuple(x for b in A.BASES for x in (f"{b}+D100", f"{b}+D*"))
    return ep, (tuple(bsr.B_PLUS) + a1 + tuple(b_arms)), {
        "b_arms": tuple(b_arms), "a1": a1, "part_a_recomputation": a_tally, "part_b_recomputation": dict(tally)}


def as_main(ep: dict, arm: str) -> dict:
    """The episodes with `arm` in v4's place, for analyze_step4a.criterion."""
    return {k: {**row, "v4": row[arm]} for k, row in ep.items()}


def complete(result: dict, what: str) -> dict:
    if result["overall"] == "INCOMPLETE":
        raise SystemExit(f"{what}: the reading is incomplete {result}")
    return result


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--v7-run", "--registration", "--part-a", "--part-b-run", "--part-b-registration",
                 "--part-b-selected", "--write-json"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--tgar", type=Path, default=DEFAULT_TGAR)
    args = ap.parse_args()
    if args.write_json.exists():
        raise SystemExit(f"{args.write_json} exists")
    registration = A.sha256(args.registration)
    part_a_records, part_a_arrays = A.load_part_a(args.part_a)
    sel_b = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
    cand, tally, kept = candidates(args.v7_run, registration, part_a_records, part_a_arrays, args.part_b_run, sel_b,
                                   args.tgar)
    ep, the_set, parts = comparison_set(args)
    chosen_c, results = {}, {}
    for name in CANDIDATES:
        for c, eps in cand[name].items():
            for key, v in eps.items():
                ep[key][f"{name}+D{c}"] = v
        star, curve = A.select(ep, [f"{name}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        chosen_c[name] = star.split("+D")[-1]
        for key in ep:
            ep[key][f"{name}+D*"] = ep[key][star]
        main_ep = as_main(ep, f"{name}+D*")
        v4_cells = {y: A.cell_means(ep, "v4", y) for y in YEARS}
        own_cells = {y: A.cell_means(ep, f"{name}+D*", y) for y in YEARS}
        results[name] = {
            "c": chosen_c[name], "c_curve": {a.split("+D")[-1]: s for a, s in curve},
            "criterion": complete(A.criterion(main_ep, the_set), name),
            "criterion_without_part_b": complete(A.criterion(main_ep, tuple(bsr.B_PLUS) + parts["a1"]), name),
            "criterion_at_c100": complete(A.criterion(as_main(ep, f"{name}+D100"), the_set), name),
            "yearly_mf1": {str(y): float(np.mean(list(own_cells[y].values()))) for y in YEARS},
            "minus_v4": {str(y): float(np.mean([own_cells[y][k] - v4_cells[y][k] for k in v4_cells[y]]))
                         for y in YEARS},
        }
    passing = [n for n in CANDIDATES if results[n]["criterion"]["overall"] == "HOLDS"]
    worst = {n: min(results[n]["criterion"][str(y)]["mean_d"] for y in YEARS) for n in passing}
    selected = None
    if passing:
        best = max(worst.values())
        selected = next(n for n in CANDIDATES if n in worst and worst[n] == best)
    out = {"selected": selected, "selected_c": chosen_c.get(selected) if selected else None,
           "passing": passing, "worst_year_margin": worst, "candidates": results, "recomputation": tally,
           "part_a_recomputation": parts["part_a_recomputation"],
           "part_b_recomputation": parts["part_b_recomputation"],
           "weights": {k: {"cells": len(v), "mean": np.mean(v, axis=0).tolist() if v else None}
                       for k, v in kept.items()},
           "set_size": len(the_set), "v4_yearly": {str(y): float(np.mean(list(A.cell_means(ep, "v4", y).values())))
                                                   for y in YEARS}}
    args.write_json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({"selected": selected, "selected_c": out["selected_c"], "passing": passing,
                      "worst_year_margin": worst, "recomputation": tally,
                      "overall": {n: results[n]["criterion"]["overall"] for n in CANDIDATES}}, indent=1))


if __name__ == "__main__":
    main()
