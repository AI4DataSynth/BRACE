"""SOTA v7 candidates. Development years 2019-2022 only.

    tier 1:  .venv/bin/python scripts/step_v7.py tier1 --data-dir upstream/interbank/datasets --year 2019 \\
                 --tgar frozen/SOTA_v4_20260924/inputs/tgar_last_logp.npz --part-a runs/step4a_<ts>/out \\
                 --output-dir <run>/out --registration <run>/sota_v7_rule.txt
    tier 2:  .venv/bin/python scripts/step_v7.py tier2 --year 2019 --part-a runs/step4a_<ts>/out \\
                 --part-b <part B run>/out --part-b-selected <part B run>/selected.json \\
                 --output-dir <run>/out --registration <run>/sota_v7_rule.txt

Components per cell (target quarter t, HGB seed rs, support seed s), with the frozen v4 package's calls:
  SLPT = SL+PT's query posteriors; M2 = P + R2; TR2 = TGAR + R2 (part A's calls, checked here against part A's saved
  posteriors to the bit); in tier 2 also G1 / G2 = the plain / NFA LightGBM configuration part B selected for its
  G+R2+D* arm, + R2 (part B's saved query posteriors, refitted here and checked to the bit).
Out-of-fold posteriors on the support: StratifiedKFold(5, shuffle, random_state 0), one split per cell shared by every
component; each fold refits the component's support model (SL, or R2) on the other four folds with the same call.
Candidates (query posteriors), each then MAP-EM(c) for every c, and argmax:
  V7-A  linear pool of SLPT, M2, TR2        V7-G  log-linear pool of the same (geometric mean, renormalised)
  V7-R  one R2 on [log p_P, log p_T, onehot Y_(t-1)] (P's and T's inputs to M2 and TR2 together)
  V7-S  super learner: simplex weights (grid step 0.05) minimising the out-of-fold log-loss; ties -> nearest to
        equal weights, then the lexicographically smallest
  V7-B  SL+PT on block-scaled inputs: StandardScaler on the support, then each block (X, onehot, log p_P, lp_T)
        times 1 / sqrt(its width)
  V7-A+ / V7-S+  (tier 2) as V7-A / V7-S over SLPT, M2, TR2, G1, G2
  V7-R+ (tier 2) one R2 on [log p_P, log p_T, log p_G1, log p_G2, onehot Y_(t-1)]
Query labels reach nothing but the scoring (a fit that receives a hidden label raises).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FROZEN_DIR = (Path(__file__).resolve().parents[1] / "frozen" / "SOTA_v4_20260924").resolve()
sys.path.insert(0, str(FROZEN_DIR))
import sota_v4_frozen as F  # noqa: E402  (the frozen driver; frozen_modules() checks the pinned hashes first)

CS = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0, float("inf"))
"""MAP-EM pseudo-counts per class; inf = the prior stays uniform, i.e. the plain argmax."""
UNIFORM = np.full(4, 0.25)
FOLDS, FOLD_SEED = 5, 0
GRID_UNITS = 20
"""Simplex grid step 1 / GRID_UNITS = 0.05."""
TIE_TOL = 1e-12
"""Out-of-fold log-losses within this of the minimum are a tie."""
BLOCKS = (("X", 70), ("onehot", 4), ("lp_P", 4), ("lp_T", 4))
THREADS = 4
TIER1 = ("V7-A", "V7-G", "V7-R", "V7-S", "V7-B")
TIER2 = ("V7-A+", "V7-R+", "V7-S+")
FAMILIES = ("plain", "nfa")


def c_name(c: float) -> str:
    return f"{c:g}"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ building blocks
def lr_proba(x: np.ndarray, ys: np.ndarray, support: np.ndarray, query: np.ndarray, *, balanced: bool,
             scale: bool) -> np.ndarray:
    """Part A's lr_proba (mainline_m1.fit_lr's model, its posteriors), unchanged."""
    if (ys < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    xs, xq = x[support], x[query]
    if scale:
        scaler = StandardScaler().fit(xs)
        xs, xq = scaler.transform(xs), scaler.transform(xq)
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced" if balanced else None).fit(xs, ys)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf.predict_proba(xq)


def folds(ys: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The cell's one split of the support (positions 0..len(ys)-1), shared by every component."""
    if (ys < 0).any():
        raise ValueError("a split received a hidden (query) label")
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(ys)), ys))


def out_of_fold(fit_predict, xs: np.ndarray, ys: np.ndarray, split) -> np.ndarray:
    """fit_predict(x, ys_train, train, test) -> posteriors of the test rows; returned for every support row."""
    out = None
    for train, test in split:
        p = fit_predict(xs, ys[train], train, test)
        if out is None:
            out = np.zeros((len(ys), p.shape[1]), dtype=p.dtype)
        out[test] = p
    return out


def simplex_units(k: int, units: int = GRID_UNITS) -> np.ndarray:
    """Every vector of k non-negative integers summing to `units`, in lexicographic order (weights = this / units)."""
    rows = []
    for bars in combinations(range(units + k - 1), k - 1):        # stars and bars
        cuts = (-1, *bars, units + k - 1)
        rows.append([cuts[j + 1] - cuts[j] - 1 for j in range(k)])
    return np.array(sorted(rows), dtype=np.int64)


def simplex_grid(k: int, units: int = GRID_UNITS) -> np.ndarray:
    """Every weight vector of k non-negative multiples of 1/units summing to 1, in lexicographic order."""
    return simplex_units(k, units) / units


def super_learner_weights(oofs: list[np.ndarray], ys: np.ndarray) -> tuple[np.ndarray, float]:
    """The grid point minimising the out-of-fold log-loss -mean log(sum_k w_k p_k[i, y_i]); ties (within TIE_TOL of
    the minimum, so that rounding alone decides nothing) -> nearest to equal weights, then the lexicographically
    smallest (the grid's order)."""
    if (ys < 0).any():
        raise ValueError("the super learner received a hidden (query) label")
    k = len(oofs)
    units = simplex_units(k)
    grid = units / GRID_UNITS
    own = np.stack([np.asarray(p, dtype=np.float64)[np.arange(len(ys)), ys] for p in oofs], axis=1)   # (n, k)
    loss = -np.log(np.clip(grid @ own.T, 1e-12, None)).mean(axis=1)
    best = np.flatnonzero(loss <= loss.min() + TIE_TOL)
    dist = ((k * units[best] - GRID_UNITS) ** 2).sum(axis=1)          # k^2 * units^2 * squared distance, exact
    pick = best[np.flatnonzero(dist == dist.min())[0]]
    return grid[pick], float(loss[pick])


def pool_linear(posts: list[np.ndarray]) -> np.ndarray:
    return np.mean([np.asarray(p, dtype=np.float64) for p in posts], axis=0)


def pool_log(posts: list[np.ndarray]) -> np.ndarray:
    z = np.mean([np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)) for p in posts], axis=0)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def mix(posts: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    return np.tensordot(np.asarray(w, dtype=np.float64), np.stack([np.asarray(p, np.float64) for p in posts]), 1)


def block_scale(x: np.ndarray, support: np.ndarray) -> np.ndarray:
    """StandardScaler fitted on the support rows, then every block's columns times 1 / sqrt(the block's width)."""
    if x.shape[1] != sum(w for _, w in BLOCKS):
        raise ValueError(f"{x.shape[1]} columns, blocks {BLOCKS}")
    z = StandardScaler().fit(x[support]).transform(x)
    factors = np.concatenate([np.full(w, 1.0 / np.sqrt(w)) for _, w in BLOCKS])
    return z * factors


def decisions(post: np.ndarray, v3) -> tuple[dict[str, np.ndarray], dict]:
    """argmax after MAP-EM(c) for every c (inf = plain argmax), and each c's EM prior, iterations and convergence
    (recorded, as part A records them)."""
    preds, diag = {}, {}
    for c in CS:
        if np.isinf(c):
            preds[c_name(c)] = post.argmax(axis=1)
            continue
        prior, adjusted, it, conv = v3.em_prior_dirichlet(post, UNIFORM, np.full(4, c))
        preds[c_name(c)] = adjusted.argmax(axis=1)
        diag[c_name(c)] = {"prior": prior.tolist(), "iterations": int(it), "converged": bool(conv)}
    return preds, diag


# ------------------------------------------------------------------------------------------------------ tier 1
def run_tier1(m, method, v1, v2, v3, data_dir: Path, tgar_path: Path, year: int,
              part_a: dict) -> tuple[list, dict, dict]:
    frames = m.Frames(data_dir)
    tgar, tgar_meta = F.load_tgar(tgar_path, frames.ids, year)
    train_q = m.training_quarters(year, F.FROZEN["window"])
    models = {rs: m.fit_p(frames, train_q, F.FROZEN["variant"], rs) for rs in m.MODEL_SEEDS}
    cells, arrays = [], {}
    for t in m.quarters_of(year):
        prev_q = m.previous_quarter(t)
        prev, truth_all = frames.y(prev_q), frames.y(t)
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        inputs = m.p_inputs(frames, t, F.FROZEN["variant"])
        probas = {rs: model.predict_proba(inputs) for rs, model in models.items()}
        onehot = m.EYE[prev]
        for seed in m.SUPPORT_SEEDS:
            episode = m.make_episode(data_dir, t, seed, history=0)
            support, query = np.asarray(episode["support"]), np.asarray(episode["query"])
            if not (np.array_equal(support, part_a[f"support__{t}__{seed}"])
                    and np.array_equal(query, part_a[f"query__{t}__{seed}"])
                    and np.array_equal(episode["target"]["y"], truth_all)):
                raise RuntimeError(f"{t}/{seed}: the episode is not part A's")
            visible = truth_all.copy()
            visible[query] = -1
            ys, truth = visible[support], truth_all[query]
            split = folds(ys)
            arrays[f"support__{t}__{seed}"] = support
            arrays[f"query__{t}__{seed}"] = query
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{seed}"
                lp = np.log(np.clip(probas[rs], 1e-6, 1.0))
                logp_tgar = tgar[(t, method.TGAR_SEED[rs])]
                sl = np.hstack([x_mm, onehot, lp, v2.tgar_input(logp_tgar)])
                r_p, r_t = np.hstack([lp, onehot]), np.hstack([logp_tgar, onehot])
                comp = {"SLPT": v2.sl_fit(sl[support], ys).predict_proba(sl[query]),
                        "M2": v1.r2_posteriors(r_p, ys, support, query),
                        "TR2": lr_proba(r_t, ys, support, query, balanced=False, scale=True)}
                for name, theirs in (("SLPT", f"post_slpt__{key}"), ("M2", f"post__M2__{key}"),
                                     ("TR2", f"post__TGAR+R2__{key}")):
                    if comp[name].dtype != part_a[theirs].dtype or not np.array_equal(comp[name], part_a[theirs]):
                        raise RuntimeError(f"{key}: {name} is not part A's {theirs}")
                oof = {"SLPT": out_of_fold(lambda x, y, tr, te: v2.sl_fit(x[tr], y).predict_proba(x[te]),
                                           sl[support], ys, split),
                       "M2": out_of_fold(lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te), r_p[support], ys, split),
                       "TR2": out_of_fold(lambda x, y, tr, te: lr_proba(x, y, tr, te, balanced=False, scale=True),
                                          r_t[support], ys, split)}
                if not np.array_equal(oof["SLPT"], part_a[f"oof_slpt__{key}"]):
                    raise RuntimeError(f"{key}: SLPT's out-of-fold posteriors are not part A's")
                trio = [comp["SLPT"], comp["M2"], comp["TR2"]]
                w, loss = super_learner_weights([oof["SLPT"], oof["M2"], oof["TR2"]], ys)
                z = block_scale(sl, support)
                cand = {"V7-A": pool_linear(trio), "V7-G": pool_log(trio),
                        "V7-R": v1.r2_posteriors(np.hstack([lp, logp_tgar, onehot]), ys, support, query),
                        "V7-S": mix(trio, w),
                        "V7-B": v2.sl_fit(z[support], ys).predict_proba(z[query])}
                cell = {"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                        "tgar_seed": method.TGAR_SEED[rs], "v7s_weights": w.tolist(), "v7s_oof_logloss": loss,
                        "scores": {}, "em_priors": {}}
                v4_pred = part_a[f"pred__LS6-c100__{key}"].astype(np.int64)
                for name, post in cand.items():
                    preds, priors = decisions(post, v3)
                    cell["em_priors"][name] = priors
                    for c, pred in preds.items():
                        cell["scores"][f"{name}+D{c}"] = m.score(pred, truth)
                        arrays[f"pred__{name}+D{c}__{key}"] = pred.astype(np.int8)
                    arrays[f"post__{name}__{key}"] = post
                slpt100 = decisions(comp["SLPT"], v3)[0]["100"]
                if not np.array_equal(slpt100, v4_pred):
                    raise RuntimeError(f"{key}: MAP-EM(100) on SLPT is not v4's saved prediction")
                for name in comp:
                    arrays[f"oof__{name}__{key}"] = oof[name]
                cells.append(cell)
        for rs in m.MODEL_SEEDS:                               # every bank's P and T, for tier 2's V7-R+
            arrays[f"p_all__{t}__{rs}"] = probas[rs]
            arrays[f"tgar_all__{t}__{rs}"] = tgar[(t, method.TGAR_SEED[rs])]
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    meta = {"training_quarters": train_q, "tgar": tgar_meta,
            "p_iterations": {str(rs): int(model.n_iter_) for rs, model in models.items()}}
    return cells, arrays, meta


# ------------------------------------------------------------------------------------------------------ tier 2
def run_tier2(m, v1, v3, year: int, part_a: dict, tier1: dict, part_b: dict, configs: dict) -> tuple[list, dict]:
    cells, arrays = [], {}
    for t in m.quarters_of(year):
        prev = part_a[f"prev__{t}"].astype(np.int64)
        truth_all = part_a[f"truth__{t}"].astype(np.int64)
        for seed in m.SUPPORT_SEEDS:
            support, query = part_a[f"support__{t}__{seed}"], part_a[f"query__{t}__{seed}"]
            visible = truth_all.copy()
            visible[query] = -1
            ys, truth = visible[support], truth_all[query]
            split = folds(ys)
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{seed}"
                # tier 1 checked SLPT, M2 and TR2 against these very arrays, to the bit
                trio_q = [part_a[f"post_slpt__{key}"], part_a[f"post__M2__{key}"], part_a[f"post__TGAR+R2__{key}"]]
                trio_oof = [tier1[f"oof__{n}__{key}"] for n in ("SLPT", "M2", "TR2")]
                g_q, g_oof, g_lp = [], [], []
                for f in FAMILIES:
                    cfg = configs[f]
                    post_all = part_b[f][f"post__{cfg}__{t}__{rs}"]
                    # step4b_common.decision_arms' R2 input, as it builds it
                    r_g = np.hstack([np.log(np.clip(post_all, 1e-6, 1.0)), np.eye(4)[prev]])
                    mine = v1.r2_posteriors(r_g, ys, support, query)
                    theirs = part_b[f][f"r2post__{cfg}__{t}__{rs}__{seed}"]
                    if not np.array_equal(mine, theirs):
                        raise RuntimeError(f"{key}: {f} config {cfg}'s R2 is not part B's saved posteriors")
                    g_q.append(mine)
                    g_lp.append(r_g[:, :4])
                    g_oof.append(out_of_fold(lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te), r_g[support], ys,
                                             split))
                    arrays[f"oof__G{f}__{key}"] = g_oof[-1]
                five_q, five_oof = trio_q + g_q, trio_oof + g_oof
                w, loss = super_learner_weights(five_oof, ys)
                lp_p = np.log(np.clip(tier1[f"p_all__{t}__{rs}"], 1e-6, 1.0))
                r_all = np.hstack([lp_p, tier1[f"tgar_all__{t}__{rs}"], *g_lp, m.EYE[prev]])
                cand = {"V7-A+": pool_linear(five_q), "V7-R+": v1.r2_posteriors(r_all, ys, support, query),
                        "V7-S+": mix(five_q, w)}
                cell = {"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                        "v7s_plus_weights": w.tolist(), "v7s_plus_oof_logloss": loss, "scores": {}, "em_priors": {}}
                for name, post in cand.items():
                    preds, priors = decisions(post, v3)
                    cell["em_priors"][name] = priors
                    for c, pred in preds.items():
                        cell["scores"][f"{name}+D{c}"] = m.score(pred, truth)
                        arrays[f"pred__{name}+D{c}__{key}"] = pred.astype(np.int8)
                    arrays[f"post__{name}__{key}"] = post
                cells.append(cell)
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    return cells, arrays


# -------------------------------------------------------------------------------------------------------- main
def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("tier", choices=("tier1", "tier2"))
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--tgar", type=Path)
    p.add_argument("--part-b", type=Path)
    p.add_argument("--part-b-selected", type=Path)
    args = p.parse_args(argv)
    F.check_year(args.year)
    for var in F.THREAD_VARIABLES:          # part A's fits ran with 4 threads; HGB's sums depend on the count
        if os.environ.get(var) != str(THREADS):
            raise SystemExit(f"{var} must be {THREADS}")
    m, method = F.frozen_modules()
    import sota_method as v1
    import sota_v2_method as v2
    import sota_v3_method as v3
    for mod in (v1, v2, v3):
        if Path(mod.__file__).resolve().parent != FROZEN_DIR:
            raise SystemExit(f"{mod.__name__} came from {mod.__file__}, not from the frozen copy")
    stem = args.output_dir / f"v7_{args.tier}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    a_rec = json.loads((args.part_a / f"step4a_{args.year}.json").read_text(encoding="utf-8"))
    a_path = args.part_a / f"step4a_{args.year}_arrays.npz"
    if sha256(a_path) != a_rec["arrays_sha256"]:
        raise SystemExit(f"{a_path} is not the arrays its part-A record names")
    part_a = load_npz(a_path)
    record = {"method": "SOTA v7 candidates", "tier": args.tier, "year": args.year, "started_at_utc": started_at,
              "registration_sha256": sha256(args.registration), "runner_sha256": sha256(Path(__file__)),
              "part_a_arrays_sha256": a_rec["arrays_sha256"], "cs": [c_name(c) for c in CS],
              "folds": FOLDS, "fold_seed": FOLD_SEED, "grid_units": GRID_UNITS, "blocks": BLOCKS}
    if args.tier == "tier1":
        if args.data_dir is None or args.tgar is None:
            raise SystemExit("tier1 needs --data-dir and --tgar")
        data_before = F.data_files(args.data_dir, args.year)
        cells, arrays, meta = run_tier1(m, method, v1, v2, v3, args.data_dir, args.tgar, args.year, part_a)
        record.update(meta)
        record["candidates"] = list(TIER1)
        record["data"] = F.data_files(args.data_dir, args.year)
        if record["data"] != data_before:
            raise RuntimeError("a data file changed while the run was going")
    else:
        if args.part_b is None or args.part_b_selected is None:
            raise SystemExit("tier2 needs --part-b and --part-b-selected")
        t1_rec = json.loads((args.output_dir / f"v7_tier1_{args.year}.json").read_text(encoding="utf-8"))
        t1_path = args.output_dir / f"v7_tier1_{args.year}_arrays.npz"
        if sha256(t1_path) != t1_rec["arrays_sha256"]:
            raise SystemExit(f"{t1_path} is not the arrays its tier-1 record names")
        for key in ("runner_sha256", "registration_sha256", "part_a_arrays_sha256"):
            if t1_rec[key] != record[key]:
                raise SystemExit(f"tier 1's {key} {t1_rec[key]} is not this run's {record[key]}")
        sel = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
        configs = {f: str(sel["families"][f]["arms"]["G+R2+D*"]["config"]) for f in FAMILIES}
        part_b, b_hashes = {}, {}
        for f in FAMILIES:
            b_rec = json.loads((args.part_b / f"final_{f}_{args.year}.json").read_text(encoding="utf-8"))
            b_path = args.part_b / f"final_{f}_{args.year}_arrays.npz"
            if sha256(b_path) != b_rec["arrays_sha256"]:
                raise SystemExit(f"{b_path} is not the arrays its part-B record names")
            part_b[f], b_hashes[f] = load_npz(b_path), b_rec["arrays_sha256"]
        cells, arrays = run_tier2(m, v1, v3, args.year, part_a, load_npz(t1_path), part_b, configs)
        record.update({"candidates": list(TIER2), "part_b_configs": configs, "part_b_arrays_sha256": b_hashes,
                       "part_b_selected_sha256": sha256(args.part_b_selected),
                       "tier1_arrays_sha256": t1_rec["arrays_sha256"]})
    record["cells"] = cells
    record["modules"] = {name: F.sha256_file(FROZEN_DIR / name) for name in (*F.PINNED, "sota_v4_frozen.py")}
    record["environment"] = F.environment()
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = sha256(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "cells": len(cells), "seconds": record["seconds"]}), flush=True)
    return record


if __name__ == "__main__":
    main()
