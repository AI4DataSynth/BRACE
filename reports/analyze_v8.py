"""SOTA v8 selection: recompute every v8 candidate from the saved arrays and read it against the comparison set.

    python reports/analyze_v8.py --v8-run <v8 run> --registration <v8 rule> --part-a runs/step4a_<ts> \\
        --v7-run runs/sota_v7_<ts> --m1 runs/explore_m1_<ts> --nodes <local node files> \\
        --part-b-run <part B run> --part-b-registration <part B rule> --part-b-selected <part B selected.json> \\
        --write-json reports/migration/v8_selection.json

1. Every candidate is recomputed from the v8 run's saved arrays; a failed check stops the run:
   - records: the pinned runner, the rule file's sha256, part A's, v7 tier 1's and (tier 2) part B's arrays, 36
     cells per year and tier, tier 2 read this tier 1;
   - inputs, to the bit: Prec (every bank, every quarter and seed) = M1's saved Prec (float32); the local node files
     used for the refits = the files the run hashed;
   - refitted here with this file's own code (own fold split): the out-of-fold and query posteriors of M2r (the R2
     model) and SLPTr (the SL model: LR(C=1, balanced, unscaled) on [MinMax X_(t-1), onehot Y_(t-1), lp_Prec, lp_T]),
     and the out-of-fold posteriors of the two LightGBM sources (tier 2); argmax agreement >= 99% in every cell and
     overall disagreement <= 0.1% (part B's R2 thresholds);
   - S5 and S7 weights searched again here from the saved out-of-fold posteriors (S5: analyze_v7's loop over the
     recursion; S7: a vectorised search over the same recursion) -> equal; S5 and S7 mixed again from the saved
     component posteriors (relative difference <= 1e-12); how often the weights searched from the refitted
     out-of-fold posteriors (SLPTr, M2r and, for S7, G1 and G2 refitted here; the rest as saved) are the same is
     reported;
   - every saved prediction: MAP-EM recomputed with analyze_step4a's EM (0 differing banks) and re-scored.
2. The comparison set: analyze_v7.comparison_set (B+, A1 = each base +D100 and +D*, every part-B arm, with analyze_step4b's
   checks) + the baselines matched to the new component, from v8's tier 1: Prec+D100, Prec+D*, M2r+D100, M2r+D*.
3. Each candidate's c = D* (the highest mean Macro-F1 over its 144 episodes; ties -> the larger c). Criterion
   (analyze_step4a.criterion with the candidate in v4's place): mean d > 0 and d > 0 in >= 7 of 9 cells, all four
   years; an incomplete reading stops the run. Selection: the larger worst-year mean d; ties -> S5. None -> no v8.
Reported as well: yearly Macro-F1 and accuracy, minus v4, each c-curve, the c chosen for each matched arm, the
criterion without part B, without the matched arms, at c = 100 and with the ablations added to the set; ablations
(each at its own D*): v4, SLPTr+D*, V7-S+D* (v7 tier 1: no Prec) and S3r+D* (computed here: the super learner over
SLPTr, M2r, TR2, no P0).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_step4a as A  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import build_strength_report as bsr  # noqa: E402

YEARS = AV.YEARS
CANDIDATES = ("S5", "S7")
COMPONENTS = ("SLPT0", "SLPTr", "M2_0", "M2r", "TR2")
RUNNER_SHA256 = "e2d6ea0c98aed653000df7dc940d32d74910a717ffe58136951da0ea7c7a1c54"
C_ORDER = A.C_ORDER
MATCHED = ("Prec", "M2r")
ABLATIONS = ("SLPTr", "S3r", "V7-S")
EXCLUDED = {"index", "rank_next_quarter", "srisk_ratio", "srisk_value"}
N_FEATURES = 70
LAST_NODE_FILE = "2023Q3"   # held-out year 2023: its last target, 2023Q4, reads node file 2023Q3
FROZEN_MANIFEST = HERE.parent / "frozen" / "SOTA_v4_20260924" / "MANIFEST.sha256"


def c_name(c: float) -> str:
    return A.c_name(c)


# ------------------------------------------------------------------------------ independent re-implementations
def weights_vectorised(oofs: list[np.ndarray], ys: np.ndarray) -> list[float]:
    """The super learner's grid search over analyze_v7.compositions (recursion), losses by einsum in blocks, the same
    tie rule written again: losses within TIE_TOL of the minimum tie; nearest to equal weights; then grid order."""
    comp = grid_units(len(oofs))
    own = np.stack([np.asarray(p, np.float64)[np.arange(len(ys)), ys] for p in oofs])       # (k, n)
    loss = np.empty(len(comp))
    for i in range(0, len(comp), 10000):
        mixed = np.einsum("gk,kn->gn", comp[i:i + 10000] / AV.GRID_UNITS, own)
        loss[i:i + 10000] = -np.log(np.clip(mixed, 1e-12, None)).mean(axis=1)
    tied = np.flatnonzero(loss <= loss.min() + AV.TIE_TOL)
    k = len(oofs)
    dist = ((k * comp[tied] - AV.GRID_UNITS) ** 2).sum(axis=1)
    return (comp[tied[np.flatnonzero(dist == dist.min())[0]]] / AV.GRID_UNITS).tolist()


@functools.lru_cache(maxsize=None)
def grid_units(k: int) -> np.ndarray:
    return np.array(AV.compositions(k, AV.GRID_UNITS), dtype=np.int64)


def sl_model(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """The SL model (LR(C=1, class_weight balanced, lbfgs, max_iter 5000), unscaled), refitted here."""
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(x_train, y_train)
    return clf.predict_proba(x_test)


def own_oof(model, x: np.ndarray, ys: np.ndarray) -> np.ndarray:
    out = np.zeros((len(ys), 4))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros((len(ys), 1)), ys):
        out[test] = model(x[train], ys[train], x[test])
    return out


class Nodes:
    """The local copy of the node files, each checked against the sha256 the v8 run recorded for it, in the bank
    order `ids` (the frozen TGAR export's, which the runner checked equal to its frames'), 70 named features, float64
    of the float32 values (mainline_m1.Frames.x)."""

    def __init__(self, root: Path, recorded: dict[str, str], pattern: str, ids: np.ndarray):
        self.root, self.recorded, self.pattern, self.ids, self._x = root, recorded, pattern, ids, {}

    def x(self, q: str) -> np.ndarray:
        if q > LAST_NODE_FILE:
            raise SystemExit(f"node file {q} is not read here")
        if q not in self._x:
            path = self.root / self.pattern.format(q=q)
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.recorded[f"nodes/{q}.csv"]:
                raise SystemExit(f"{path.name} is not the file the v8 run read")
            f = pd.read_csv(path).set_index("index")
            if not f.index.is_unique or set(f.index) != set(self.ids.tolist()):
                raise SystemExit(f"{path.name}: the banks are not the TGAR export's")
            f = f.loc[self.ids]
            feats = [c for c in f.columns if c not in EXCLUDED]
            if len(feats) != N_FEATURES:
                raise SystemExit(f"{path.name}: {len(feats)} features")
            x = f[feats].fillna(0.0).to_numpy(dtype=np.float32)
            if not np.isfinite(x).all():
                raise SystemExit(f"{path.name}: non-finite features")
            self._x[q] = x.astype(np.float64)
        return self._x[q]


def frozen_manifest() -> dict[str, str]:
    """The frozen package's MANIFEST.sha256 ('<sha256> *./<name>' per line) as {name: sha256}."""
    out = {}
    for line in FROZEN_MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            out[name.lstrip("*").removeprefix("./")] = sha
    return out


def previous_quarter(q: str) -> str:
    y, n = map(int, q.split("Q"))
    return f"{y}Q{n - 1}" if n > 1 else f"{y - 1}Q4"


# --------------------------------------------------------------------------------------------- the v8 runs
def check_record(rec: dict, path: Path, registration: str, tier: str, year: int, part_a_sha: str, v7_sha: str,
                 manifest: dict[str, str]) -> None:
    expected = {"runner_sha256": RUNNER_SHA256, "step_v7_sha256": AV.RUNNER_SHA256, "registration_sha256": registration,
                "tier": tier, "year": year, "part_a_arrays_sha256": part_a_sha, "v7_tier1_arrays_sha256": v7_sha}
    for key, value in expected.items():
        if rec.get(key) != value:
            raise SystemExit(f"{path.name}: {key} = {rec.get(key)!r}, expected {value!r}")
    modules = rec.get("modules") or {}
    if "sota_v4_frozen.py" not in modules or any(manifest.get(name) != sha for name, sha in modules.items()):
        raise SystemExit(f"{path.name}: modules {modules} are not the frozen package's")
    if len(rec["cells"]) != 36:
        raise SystemExit(f"{path.name}: {len(rec['cells'])} cells")


def recompute(args, registration: str, part_a_records: dict, part_a_arrays: dict, sel_b: dict) -> tuple:
    """Every v8 arm's episodes {arm+Dc: {(t, rs, s): (mf1, acc)}}, the tally, the kept weights, the ablations."""
    arms: dict = defaultdict(dict)
    tally: dict = defaultdict(float)
    tally["mix_max_rel_diff"] = 0.0
    agree = {k: AV.Agreement() for k in ("oof_M2r", "M2r", "oof_SLPTr", "SLPTr", "oof_Gplain", "oof_Gnfa")}
    kept = {"S5": [], "S7": [], "S3r": []}
    configs = {f: str(sel_b["families"][f]["arms"]["G+R2+D*"]["config"]) for f in AV.FAMILIES}
    manifest = frozen_manifest()
    tgar_sha = A.sha256(args.tgar)
    with np.load(args.tgar) as z:
        ids = z["ids"].astype(np.int64)
    refits: dict = {}
    for y in YEARS:
        pa = part_a_arrays[y]
        v7_rec = json.loads((args.v7_run / "out" / f"v7_tier1_{y}.json").read_text(encoding="utf-8"))
        v7 = np.load(args.v7_run / "out" / f"v7_tier1_{y}_arrays.npz")
        if A.sha256(args.v7_run / "out" / f"v7_tier1_{y}_arrays.npz") != v7_rec["arrays_sha256"]:
            raise SystemExit(f"{y}: v7 tier 1's arrays are not its record's")
        m1_rec = json.loads((args.m1 / "out" / f"m1_{y}.json").read_text(encoding="utf-8"))
        m1_npz = args.m1 / "out" / f"m1_{y}_arrays.npz"
        if A.sha256(m1_npz) != m1_rec["arrays_sha256"]:
            raise SystemExit(f"{m1_npz.name}: not the arrays its M1 record names")
        m1 = np.load(m1_npz)
        recs, arrs = {}, {}
        for tier in ("tier1", "tier2"):
            path = args.v8_run / "out" / f"v8_{tier}_{y}.json"
            rec = json.loads(path.read_text(encoding="utf-8"))
            check_record(rec, path, registration, tier, y, part_a_records[y]["arrays_sha256"], v7_rec["arrays_sha256"],
                         manifest)
            npz = args.v8_run / "out" / f"v8_{tier}_{y}_arrays.npz"
            if A.sha256(npz) != rec["arrays_sha256"]:
                raise SystemExit(f"{npz.name}: not the arrays its record names")
            recs[tier], arrs[tier] = rec, np.load(npz)
        t1, t2 = arrs["tier1"], arrs["tier2"]
        if recs["tier1"].get("m1_arrays_sha256") != m1_rec["arrays_sha256"]:
            raise SystemExit(f"{y}: tier 1 did not check Prec against these M1 arrays")
        if recs["tier1"]["tgar"]["sha256"] != tgar_sha:
            raise SystemExit(f"{y}: tier 1 read another TGAR export (its bank order is the one used here)")
        if recs["tier2"]["tier1_arrays_sha256"] != recs["tier1"]["arrays_sha256"]:
            raise SystemExit(f"{y}: tier 2 did not read this tier 1")
        if recs["tier2"]["part_b_configs"] != configs:
            raise SystemExit(f"{y}: tier 2 used {recs['tier2']['part_b_configs']}, not {configs}")
        part_b = {}
        for f in AV.FAMILIES:
            b_npz = args.part_b_run / "out" / f"final_{f}_{y}_arrays.npz"
            if A.sha256(b_npz) != recs["tier2"]["part_b_arrays_sha256"][f]:
                raise SystemExit(f"{y}: tier 2 did not read part B's {b_npz.name}")
            part_b[f] = np.load(b_npz)
        nodes = Nodes(args.nodes, recs["tier1"]["data"], args.nodes_pattern, ids)
        for t in (f"{y}Q{q}" for q in (1, 2, 3, 4)):
            for rs in (0, 1, 2):
                if not np.array_equal(t1[f"p_rec_all__{t}__{rs}"].astype(np.float32), m1[f"p__Prec__{t}__{rs}"]):
                    raise SystemExit(f"{t}/{rs}: the run's Prec is not M1's")
                tally["prec_checked"] += 1
        for tier in ("tier1", "tier2"):
            for cell in recs[tier]["cells"]:
                t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
                key = f"{t}__{rs}__{s}"
                support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
                truth_all, prev = pa[f"truth__{t}"].astype(np.int64), pa[f"prev__{t}"].astype(np.int64)
                truth, ys = truth_all[query], truth_all[support]
                onehot = np.eye(4)[prev]
                lpr = np.log(np.clip(t1[f"p_rec_all__{t}__{rs}"], 1e-6, 1.0))
                q_post = {"SLPT0": pa[f"post_slpt__{key}"], "M2_0": pa[f"post__M2__{key}"],
                          "TR2": pa[f"post__TGAR+R2__{key}"], "SLPTr": t1[f"post__SLPTr__{key}"],
                          "M2r": t1[f"post__M2r__{key}"]}
                oof = {"SLPT0": pa[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                       "SLPTr": t1[f"oof__SLPTr__{key}"], "M2r": t1[f"oof__M2r__{key}"]}
                mine = {}
                if tier == "tier1":
                    r = np.hstack([lpr, onehot])
                    x_mm = MinMaxScaler().fit_transform(nodes.x(previous_quarter(t)))
                    lt = np.log(np.clip(np.exp(v7[f"tgar_all__{t}__{rs}"].astype(np.float64)), 1e-6, 1.0))
                    sl = np.hstack([x_mm, onehot, lpr, lt])
                    refits[key] = {"M2r": AV.refit_oof(r[support], ys), "SLPTr": own_oof(sl_model, sl[support], ys)}
                    agree["oof_M2r"].add(refits[key]["M2r"], oof["M2r"])
                    agree["M2r"].add(AV.scaled_lr(r[support], ys, r[query]), q_post["M2r"])
                    agree["oof_SLPTr"].add(refits[key]["SLPTr"], oof["SLPTr"])
                    agree["SLPTr"].add(sl_model(sl[support], ys, sl[query]), q_post["SLPTr"])
                    w = AV.weights([oof[n] for n in COMPONENTS], ys)
                    if w != cell["s5_weights"]:
                        raise SystemExit(f"{key}: S5 weights {cell['s5_weights']} here {w}")
                    tally["s5_weights_same_from_refits"] += AV.weights(
                        [refits[key].get(n, oof[n]) for n in COMPONENTS], ys) == w
                    kept["S5"].append(w)
                    mine["S5"] = sum(wj * np.asarray(q_post[n], np.float64) for wj, n in zip(w, COMPONENTS))
                    w3 = AV.weights([oof[n] for n in ("SLPTr", "M2r", "TR2")], ys)
                    kept["S3r"].append(w3)
                    s3r = sum(wj * np.asarray(q_post[n], np.float64) for wj, n in zip(w3, ("SLPTr", "M2r", "TR2")))
                    for c in C_ORDER:
                        pred = A.map_em(s3r, c)[1].argmax(1)
                        arms[f"S3r+D{c_name(c)}"][(t, rs, s)] = (bsr.macro_f1(pred, truth), A.accuracy(pred, truth))
                        vpred = v7[f"pred__V7-S+D{c_name(c)}__{key}"].astype(np.int64)
                        arms[f"V7-S+D{c_name(c)}"][(t, rs, s)] = (bsr.macro_f1(vpred, truth), A.accuracy(vpred, truth))
                    names, src = ("S5", "SLPTr", "M2r", "Prec"), t1
                    saved_post = {"S5": t1[f"post__S5__{key}"], "SLPTr": q_post["SLPTr"], "M2r": q_post["M2r"],
                                  "Prec": t1[f"p_rec_all__{t}__{rs}"][query]}
                else:
                    g_q, g_oof, g_refit = [], [], []
                    for f in AV.FAMILIES:
                        cfg = configs[f]
                        lg = np.log(np.clip(part_b[f][f"post__{cfg}__{t}__{rs}"], 1e-6, 1.0))
                        g_q.append(part_b[f][f"r2post__{cfg}__{t}__{rs}__{s}"])
                        g_oof.append(t2[f"oof__G{f}__{key}"])
                        g_refit.append(AV.refit_oof(np.hstack([lg, onehot])[support], ys))
                        agree[f"oof_G{f}"].add(g_refit[-1], g_oof[-1])
                    w = weights_vectorised([oof[n] for n in COMPONENTS] + g_oof, ys)
                    if w != cell["s7_weights"]:
                        raise SystemExit(f"{key}: S7 weights {cell['s7_weights']} here {w}")
                    tally["s7_weights_same_from_refits"] += weights_vectorised(
                        [refits[key].get(n, oof[n]) for n in COMPONENTS] + g_refit, ys) == w
                    kept["S7"].append(w)
                    posts = [q_post[n] for n in COMPONENTS] + g_q
                    mine["S7"] = sum(wj * np.asarray(p, np.float64) for wj, p in zip(w, posts))
                    names, src = ("S7",), t2
                    saved_post = {"S7": t2[f"post__S7__{key}"]}
                for name in names:
                    saved = np.asarray(saved_post[name], np.float64)
                    if name in mine:
                        rel = float(np.abs(mine[name] - saved).max() / np.abs(saved).max())
                        tally["mix_max_rel_diff"] = max(tally["mix_max_rel_diff"], rel)
                        if rel > AV.POOL_RTOL:
                            raise SystemExit(f"{key}: {name}'s posteriors differ here by {rel:.2e}")
                    for c in C_ORDER:
                        arm = f"{name}+D{c_name(c)}"
                        pred = src[f"pred__{arm}__{key}"].astype(np.int64)
                        tally["em_banks_differing"] += int((A.map_em(saved, c)[1].argmax(1) != pred).sum())
                        mf1, acc = bsr.macro_f1(pred, truth), A.accuracy(pred, truth)
                        if (mf1, acc) != (cell["scores"][arm]["mf1"], cell["scores"][arm]["acc"]):
                            raise SystemExit(f"{key}: {arm} re-scored differently")
                        tally["rescored"] += 1
                        arms[arm][(t, rs, s)] = (mf1, acc)
    if tally["em_banks_differing"]:
        raise SystemExit(f"MAP-EM recomputation differs on {tally['em_banks_differing']} banks")
    tally["refits"] = {k: a.check(k) for k, a in agree.items()}
    for arm, eps in arms.items():
        if len(eps) != 36 * len(YEARS):
            raise SystemExit(f"{arm}: {len(eps)} episodes")
    return arms, dict(tally), kept


def yearly(ep: dict, arm: str, idx: int) -> dict:
    return {str(y): float(np.mean([v[idx] for (t, _, _), v in ep[arm].items() if int(t[:4]) == y])) for y in YEARS}


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--v8-run", "--registration", "--part-a", "--v7-run", "--m1", "--nodes", "--part-b-run",
                 "--part-b-registration", "--part-b-selected", "--write-json"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--nodes-pattern", default="b23877d_{q}.csv", help="file name of quarter q under --nodes")
    ap.add_argument("--tgar", type=Path, default=AV.DEFAULT_TGAR, help="the TGAR export tier 1 read (its bank order)")
    args = ap.parse_args()
    if args.write_json.exists():
        raise SystemExit(f"{args.write_json} exists")
    registration = A.sha256(args.registration)
    part_a_records, part_a_arrays = A.load_part_a(args.part_a)
    sel_b = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
    arms, tally, kept = recompute(args, registration, part_a_records, part_a_arrays, sel_b)
    ep, the_set, parts = AV.comparison_set(args)
    for arm, eps in arms.items():
        for key, (mf1, _) in eps.items():
            ep[key][f"v8:{arm}"] = mf1
    matched, matched_c = [], {}
    for b in MATCHED:
        star, _ = A.select(ep, [f"v8:{b}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        matched_c[b] = star.split("+D")[-1]
        for key in ep:
            ep[key][f"v8:{b}+D*"] = ep[key][star]
        matched += [f"v8:{b}+D100", f"v8:{b}+D*"]
    full_set = tuple(the_set) + tuple(matched)
    results, chosen, curves = {}, {}, {}
    for name in (*CANDIDATES, *ABLATIONS):
        star, curves[name] = A.select(ep, [f"v8:{name}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        chosen[name] = star.split("+D")[-1]
        for key in ep:
            ep[key][f"v8:{name}+D*"] = ep[key][star]
            ep[key]["v8:v4"] = ep[key]["v4"]
    v4 = {y: A.cell_means(ep, "v4", y) for y in YEARS}
    for name in (*CANDIDATES, *ABLATIONS):
        own = {y: A.cell_means(ep, f"v8:{name}+D*", y) for y in YEARS}
        res = {"c": chosen[name], "c_curve": {a.split("+D")[-1]: s for a, s in curves[name]},
               "yearly_mf1": {str(y): float(np.mean(list(own[y].values()))) for y in YEARS},
               "yearly_acc": yearly(arms, f"{name}+D{chosen[name]}", 1),
               "minus_v4": {str(y): float(np.mean([own[y][k] - v4[y][k] for k in v4[y]])) for y in YEARS}}
        if name in CANDIDATES:
            main_ep = AV.as_main(ep, f"v8:{name}+D*")
            res["criterion"] = AV.complete(A.criterion(main_ep, full_set), name)
            res["criterion_without_part_b"] = AV.complete(A.criterion(main_ep, tuple(bsr.B_PLUS) + parts["a1"]
                                                                      + tuple(matched)), name)
            res["criterion_without_matched"] = AV.complete(A.criterion(main_ep, tuple(the_set)), name)
            res["criterion_at_c100"] = AV.complete(A.criterion(AV.as_main(ep, f"v8:{name}+D100"), full_set), name)
            ablations = ("v8:v4", *(f"v8:{n}+D*" for n in ABLATIONS)) + (("v8:S5+D*",) if name == "S7" else ())
            res["criterion_with_ablations"] = AV.complete(A.criterion(main_ep, full_set + ablations), name)
            res["yearly_acc_at_c100"] = yearly(arms, f"{name}+D100", 1)
        results[name] = res
    passing = [n for n in CANDIDATES if results[n]["criterion"]["overall"] == "HOLDS"]
    worst = {n: min(results[n]["criterion"][str(y)]["mean_d"] for y in YEARS) for n in passing}
    selected = None
    if passing:
        best = max(worst.values())
        selected = next(n for n in CANDIDATES if n in worst and worst[n] == best)
    v4_acc = {}
    for y in YEARS:
        pa = part_a_arrays[y]
        accs = [A.accuracy(pa[f"pred__LS6-c100__{t}__{rs}__{s}"].astype(np.int64),
                           pa[f"truth__{t}"].astype(np.int64)[pa[f"query__{t}__{s}"]])
                for (t, rs, s) in ep if int(t[:4]) == y]
        v4_acc[str(y)] = float(np.mean(accs))
    out = {"selected": selected, "selected_c": chosen.get(selected) if selected else None, "passing": passing,
           "worst_year_margin": worst, "results": results, "recomputation": tally,
           "part_a_recomputation": parts["part_a_recomputation"], "part_b_recomputation": parts["part_b_recomputation"],
           "matched_arms": matched, "matched_c": matched_c, "set_size": len(full_set),
           "weights": {k: {"cells": len(v), "mean": np.mean(v, axis=0).tolist() if v else None} for k, v in kept.items()},
           "v4_yearly_mf1": {str(y): float(np.mean(list(A.cell_means(ep, "v4", y).values()))) for y in YEARS},
           "v4_yearly_acc": v4_acc}
    args.write_json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({"selected": selected, "selected_c": out["selected_c"], "passing": passing,
                      "worst_year_margin": worst,
                      "overall": {n: results[n]["criterion"]["overall"] for n in CANDIDATES}}, indent=1))


if __name__ == "__main__":
    main()
