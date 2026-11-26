"""SOTA v8 candidates: the multi-horizon super learner.

    .venv/bin/python scripts/step_v8.py tier1 --data-dir upstream/interbank/datasets --year 2020 \\
        --tgar frozen/SOTA_v4_20260924/inputs/tgar_last_logp.npz --part-a runs/step4a_<ts>/out \\
        --v7-tier1 runs/sota_v7_<ts>/out --m1 runs/explore_m1_<ts>/out \\
        --output-dir runs/sota_v8_<ts>/out --registration runs/sota_v8_<ts>/sota_v8_rule.txt
    .venv/bin/python scripts/step_v8.py tier2 --year 2020 --part-a ... --part-b runs/step4b_<ts>/out \\
        --part-b-selected runs/step4b_<ts>/selected.json --output-dir ... --registration ...

History models, per target quarter t and HGB seed rs (the frozen P's HistGradientBoostingClassifier configuration):
  P0    the frozen P: one fit per year on training_quarters(year, 'last3'), inputs 'lag' (part A's P).
  Prec  one fit per target quarter on the WINDOW target quarters ending at t-1 (clipped at FIRST_TARGET), inputs
        'lag', balanced class weights times recency weights 0.5 ** (age / HALF_LIFE), age = quarters from the
        training target to t-1. Every Prec fit and prediction reads the data through Guard(frames, t): a feature or
        label of quarter t or later is an error. (= explore_migration_m1's 'Prec'; every fit checked against M1's
        saved posteriors to the float32 bit, and SLPTr's posteriors, SLPTr+D100 and M2r+D100 against M1's.)
Components per cell (support seed s): SLPT0 = v4's SL+PT; M2_0 = P0 + R2; TR2 = TGAR + R2 (each checked to the bit
against part A, their out-of-fold posteriors against part A / v7 tier 1); SLPTr = SL+PT with Prec; M2r = Prec + R2.
Out-of-fold posteriors on the support: step_v7.folds (one split per cell, shared by every component).
Candidates: S5 = step_v7's super learner over (SLPT0, SLPTr, M2_0, M2r, TR2); tier 2: S7 = the super learner over
the five and part B's selected LightGBM configurations + R2 (G1, G2; part B's saved R2 checked to the bit), on the
same grid, searched in chunks. Decisions: MAP-EM(c) + argmax for every c (step_v7.decisions).
Also recorded: the baselines matched to the new component (Prec alone, M2r; every c) and the ablation SLPTr.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step_v7 as V  # noqa: E402  (its frozen driver import checks the pinned hashes first)

F = V.F
WINDOW, HALF_LIFE = 12, 4.0
COMPONENTS = ("SLPT0", "SLPTr", "M2_0", "M2r", "TR2")
FAMILIES = V.FAMILIES
CHUNK = 20000
SEALED_FROM = "2023Q1"


class Guard:
    """frames, refusing every feature or label of quarter `limit` or later."""

    def __init__(self, frames, limit: str):
        self.frames, self.limit, self.ids = frames, limit, frames.ids

    def x(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"features of {quarter} read while predicting {self.limit}")
        return self.frames.x(quarter)

    def y(self, quarter: str) -> np.ndarray:
        if quarter >= self.limit:
            raise RuntimeError(f"labels of {quarter} read while predicting {self.limit}")
        return self.frames.y(quarter)


def back(m, t: str, k: int) -> str:
    for _ in range(k):
        t = m.previous_quarter(t)
    return t


def rolling_quarters(m, t: str) -> list[str]:
    """The WINDOW target quarters ending at t-1, clipped at FIRST_TARGET."""
    out = [q for q in (back(m, t, k) for k in range(WINDOW, 0, -1)) if q >= m.FIRST_TARGET]
    if not out or max(out) >= t:
        raise RuntimeError(f"bad window for {t}: {out}")
    return out


def fit_rec(m, frames, t: str, seed: int) -> HistGradientBoostingClassifier:
    """Prec at target quarter t (frames must be Guard(..., t))."""
    if not (isinstance(frames, Guard) and frames.limit == t):
        raise RuntimeError(f"Prec at {t} must read the data through Guard(frames, {t})")
    quarters = rolling_quarters(m, t)
    y = np.concatenate([frames.y(q) for q in quarters])
    weight = (len(y) / (4 * np.bincount(y, minlength=4)))[y]
    ages = np.concatenate([np.full(len(frames.ids), m.ALL_QUARTERS.index(back(m, t, 1)) - m.ALL_QUARTERS.index(q))
                           for q in quarters])
    weight = weight * 0.5 ** (ages / HALF_LIFE)
    x = np.vstack([m.p_inputs(frames, q, "lag") for q in quarters])
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed).fit(
        x, y, sample_weight=weight)


def super_learner_weights_chunked(oofs: list[np.ndarray], ys: np.ndarray) -> tuple[np.ndarray, float]:
    """step_v7.super_learner_weights with the grid's losses computed CHUNK rows at a time (same grid, order, losses
    per row, tie rule); needed when k = 7 (230,230 points)."""
    if (ys < 0).any():
        raise ValueError("the super learner received a hidden (query) label")
    k = len(oofs)
    units = V.simplex_units(k)
    grid = units / V.GRID_UNITS
    own = np.stack([np.asarray(p, dtype=np.float64)[np.arange(len(ys)), ys] for p in oofs], axis=1)
    loss = np.concatenate([-np.log(np.clip(grid[i:i + CHUNK] @ own.T, 1e-12, None)).mean(axis=1)
                           for i in range(0, len(grid), CHUNK)])
    best = np.flatnonzero(loss <= loss.min() + V.TIE_TOL)
    dist = ((k * units[best] - V.GRID_UNITS) ** 2).sum(axis=1)
    pick = best[np.flatnonzero(dist == dist.min())[0]]
    return grid[pick], float(loss[pick])


def record_decisions(cell: dict, arrays: dict, name: str, post: np.ndarray, key: str, truth, m, v3) -> dict:
    preds, priors = V.decisions(post, v3)
    cell["em_priors"][name] = priors
    for c, pred in preds.items():
        cell["scores"][f"{name}+D{c}"] = m.score(pred, truth)
        arrays[f"pred__{name}+D{c}__{key}"] = pred.astype(np.int8)
    return preds


# ------------------------------------------------------------------------------------------------------ tier 1
def run_tier1(m, method, v1, v2, v3, data_dir: Path, tgar_path: Path, year: int, part_a: dict, v7: dict,
              m1: dict) -> tuple[list, dict, dict]:
    frames = m.Frames(data_dir)
    tgar, tgar_meta = F.load_tgar(tgar_path, frames.ids, year)
    train_q = m.training_quarters(year, F.FROZEN["window"])
    p0 = {rs: m.fit_p(frames, train_q, F.FROZEN["variant"], rs) for rs in m.MODEL_SEEDS}
    cells, arrays, fits = [], {}, {}
    m1_checked = 0
    for t in m.quarters_of(year):
        if t >= SEALED_FROM:
            raise SystemExit("2023 is held out")
        prev_q = m.previous_quarter(t)
        prev, truth_all = frames.y(prev_q), frames.y(t)
        guard = Guard(frames, t)
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        onehot = m.EYE[prev]
        p_in = m.p_inputs(frames, t, F.FROZEN["variant"])
        probas0 = {rs: model.predict_proba(p_in) for rs, model in p0.items()}
        probasr = {}
        for rs in m.MODEL_SEEDS:
            t1 = time.monotonic()
            model = fit_rec(m, guard, t, rs)
            probasr[rs] = model.predict_proba(m.p_inputs(guard, t, "lag"))
            fits[f"{t}/{rs}"] = {"n_iter": int(model.n_iter_), "seconds": round(time.monotonic() - t1, 1)}
            if not np.array_equal(probasr[rs].astype(np.float32), m1[f"p__Prec__{t}__{rs}"]):
                raise RuntimeError(f"{t}/{rs}: Prec is not M1's Prec")
            m1_checked += 1
            if not np.array_equal(probas0[rs], v7[f"p_all__{t}__{rs}"]):
                raise RuntimeError(f"{t}/{rs}: P0 is not v7 tier 1's P")
            arrays[f"p_rec_all__{t}__{rs}"] = probasr[rs]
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
            split = V.folds(ys)
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{seed}"
                lp0 = np.log(np.clip(probas0[rs], 1e-6, 1.0))
                lpr = np.log(np.clip(probasr[rs], 1e-6, 1.0))
                logp_tgar = tgar[(t, method.TGAR_SEED[rs])]
                tin = v2.tgar_input(logp_tgar)
                xs = {"SLPT0": np.hstack([x_mm, onehot, lp0, tin]), "SLPTr": np.hstack([x_mm, onehot, lpr, tin]),
                      "M2_0": np.hstack([lp0, onehot]), "M2r": np.hstack([lpr, onehot]),
                      "TR2": np.hstack([logp_tgar, onehot])}
                fitters = {
                    "SLPT0": lambda x, y, tr, te: v2.sl_fit(x[tr], y).predict_proba(x[te]),
                    "SLPTr": lambda x, y, tr, te: v2.sl_fit(x[tr], y).predict_proba(x[te]),
                    "M2_0": lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te),
                    "M2r": lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te),
                    "TR2": lambda x, y, tr, te: V.lr_proba(x, y, tr, te, balanced=False, scale=True)}
                comp = {n: fitters[n](xs[n], ys, support, query) for n in COMPONENTS}
                for n, theirs in (("SLPT0", f"post_slpt__{key}"), ("M2_0", f"post__M2__{key}"),
                                  ("TR2", f"post__TGAR+R2__{key}")):
                    if comp[n].dtype != part_a[theirs].dtype or not np.array_equal(comp[n], part_a[theirs]):
                        raise RuntimeError(f"{key}: {n} is not part A's {theirs}")
                oof = {n: V.out_of_fold(fitters[n], xs[n][support], ys, split) for n in COMPONENTS}
                for n, theirs in (("SLPT0", part_a[f"oof_slpt__{key}"]), ("M2_0", v7[f"oof__M2__{key}"]),
                                  ("TR2", v7[f"oof__TR2__{key}"])):
                    if not np.array_equal(oof[n], theirs):
                        raise RuntimeError(f"{key}: {n}'s out-of-fold posteriors are not the saved ones")
                w, loss = V.super_learner_weights([oof[n] for n in COMPONENTS], ys)
                s5 = V.mix([comp[n] for n in COMPONENTS], w)
                cell = {"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                        "tgar_seed": method.TGAR_SEED[rs], "s5_weights": w.tolist(), "s5_oof_logloss": loss,
                        "scores": {}, "em_priors": {}}
                record_decisions(cell, arrays, "S5", s5, key, truth, m, v3)
                slptr = record_decisions(cell, arrays, "SLPTr", comp["SLPTr"], key, truth, m, v3)
                m2r = record_decisions(cell, arrays, "M2r", comp["M2r"], key, truth, m, v3)
                record_decisions(cell, arrays, "Prec", probasr[rs][query], key, truth, m, v3)
                # M1 ran the same SLPTr and M2r: its saved float32 posteriors and D100 predictions, to the bit
                if not (np.array_equal(comp["SLPTr"].astype(np.float32), m1[f"post_sl__Prec__{key}"])
                        and np.array_equal(slptr["100"].astype(np.int8), m1[f"pred__Prec:SL+D100__{key}"])
                        and np.array_equal(m2r["100"].astype(np.int8), m1[f"pred__Prec:M2+D100__{key}"])):
                    raise RuntimeError(f"{key}: SLPTr / M2r are not M1's")
                m1_checked += 1
                v4 = V.decisions(comp["SLPT0"], v3)[0]["100"]
                if not np.array_equal(v4, part_a[f"pred__LS6-c100__{key}"].astype(np.int64)):
                    raise RuntimeError(f"{key}: MAP-EM(100) on SLPT0 is not v4's saved prediction")
                arrays[f"post__S5__{key}"] = s5
                for n in ("SLPTr", "M2r"):
                    arrays[f"post__{n}__{key}"] = comp[n]
                    arrays[f"oof__{n}__{key}"] = oof[n]
                cells.append(cell)
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    if m1_checked != 12 + 36:
        raise RuntimeError(f"{m1_checked} comparisons with M1, expected 12 Prec fits + 36 cells")
    meta = {"training_quarters": train_q, "tgar": tgar_meta, "prec_fits": fits, "m1_checked": m1_checked,
            "window": WINDOW, "half_life": HALF_LIFE,
            "p0_iterations": {str(rs): int(model.n_iter_) for rs, model in p0.items()}}
    return cells, arrays, meta


# ------------------------------------------------------------------------------------------------------ tier 2
def run_tier2(m, v1, v3, year: int, part_a: dict, v7: dict, tier1: dict, part_b: dict,
              configs: dict) -> tuple[list, dict]:
    cells, arrays = [], {}
    for t in m.quarters_of(year):
        prev = part_a[f"prev__{t}"].astype(np.int64)
        truth_all = part_a[f"truth__{t}"].astype(np.int64)
        for seed in m.SUPPORT_SEEDS:
            support, query = part_a[f"support__{t}__{seed}"], part_a[f"query__{t}__{seed}"]
            visible = truth_all.copy()
            visible[query] = -1
            ys, truth = visible[support], truth_all[query]
            split = V.folds(ys)
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{seed}"
                # tier 1 checked SLPT0, M2_0, TR2 and their out-of-fold posteriors against these arrays, to the bit
                q = {"SLPT0": part_a[f"post_slpt__{key}"], "M2_0": part_a[f"post__M2__{key}"],
                     "TR2": part_a[f"post__TGAR+R2__{key}"], "SLPTr": tier1[f"post__SLPTr__{key}"],
                     "M2r": tier1[f"post__M2r__{key}"]}
                o = {"SLPT0": part_a[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                     "SLPTr": tier1[f"oof__SLPTr__{key}"], "M2r": tier1[f"oof__M2r__{key}"]}
                g_q, g_oof = [], []
                for f in FAMILIES:
                    cfg = configs[f]
                    r_g = np.hstack([np.log(np.clip(part_b[f][f"post__{cfg}__{t}__{rs}"], 1e-6, 1.0)), np.eye(4)[prev]])
                    mine = v1.r2_posteriors(r_g, ys, support, query)
                    if not np.array_equal(mine, part_b[f][f"r2post__{cfg}__{t}__{rs}__{seed}"]):
                        raise RuntimeError(f"{key}: {f} config {cfg}'s R2 is not part B's saved posteriors")
                    g_q.append(mine)
                    g_oof.append(V.out_of_fold(lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te), r_g[support], ys,
                                               split))
                    arrays[f"oof__G{f}__{key}"] = g_oof[-1]
                posts = [q[n] for n in COMPONENTS] + g_q
                w, loss = super_learner_weights_chunked([o[n] for n in COMPONENTS] + g_oof, ys)
                s7 = V.mix(posts, w)
                cell = {"year": year, "quarter": t, "model_seed": rs, "support_seed": seed, "s7_weights": w.tolist(),
                        "s7_oof_logloss": loss, "scores": {}, "em_priors": {}}
                record_decisions(cell, arrays, "S7", s7, key, truth, m, v3)
                arrays[f"post__S7__{key}"] = s7
                cells.append(cell)
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    return cells, arrays


# -------------------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("tier", choices=("tier1", "tier2"))
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--v7-tier1", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--tgar", type=Path)
    p.add_argument("--m1", type=Path)
    p.add_argument("--part-b", type=Path)
    p.add_argument("--part-b-selected", type=Path)
    args = p.parse_args(argv)
    F.check_year(args.year)
    for var in F.THREAD_VARIABLES:
        if os.environ.get(var) != str(V.THREADS):
            raise SystemExit(f"{var} must be {V.THREADS}")
    m, method = F.frozen_modules()
    import sota_method as v1
    import sota_v2_method as v2
    import sota_v3_method as v3
    for mod in (v1, v2, v3):
        if Path(mod.__file__).resolve().parent != V.FROZEN_DIR:
            raise SystemExit(f"{mod.__name__} came from {mod.__file__}, not from the frozen copy")
    stem = args.output_dir / f"v8_{args.tier}_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    a_rec = json.loads((args.part_a / f"step4a_{args.year}.json").read_text(encoding="utf-8"))
    a_path = args.part_a / f"step4a_{args.year}_arrays.npz"
    if V.sha256(a_path) != a_rec["arrays_sha256"]:
        raise SystemExit(f"{a_path} is not the arrays its part-A record names")
    v7_rec = json.loads((args.v7_tier1 / f"v7_tier1_{args.year}.json").read_text(encoding="utf-8"))
    v7_path = args.v7_tier1 / f"v7_tier1_{args.year}_arrays.npz"
    if V.sha256(v7_path) != v7_rec["arrays_sha256"] or v7_rec["part_a_arrays_sha256"] != a_rec["arrays_sha256"]:
        raise SystemExit(f"{v7_path} is not v7 tier 1's arrays on these part-A arrays")
    if platform.python_version() != v7_rec["environment"]["python"]:
        # scores are compared to the bit downstream; sum() is compensated from Python 3.12 on
        raise SystemExit(f"Python {platform.python_version()}, v7 tier 1 ran {v7_rec['environment']['python']}")
    part_a, v7 = V.load_npz(a_path), V.load_npz(v7_path)
    record = {"method": "SOTA v8 candidates (multi-horizon super learner)", "tier": args.tier, "year": args.year,
              "started_at_utc": started_at, "registration_sha256": V.sha256(args.registration),
              "runner_sha256": V.sha256(Path(__file__)), "step_v7_sha256": V.sha256(Path(V.__file__)),
              "part_a_arrays_sha256": a_rec["arrays_sha256"], "v7_tier1_arrays_sha256": v7_rec["arrays_sha256"],
              "cs": [V.c_name(c) for c in V.CS], "folds": V.FOLDS, "fold_seed": V.FOLD_SEED,
              "grid_units": V.GRID_UNITS, "components": COMPONENTS}
    if args.tier == "tier1":
        if args.data_dir is None or args.tgar is None or args.m1 is None:
            raise SystemExit("tier1 needs --data-dir, --tgar and --m1")
        m1_rec = json.loads((args.m1 / f"m1_{args.year}.json").read_text(encoding="utf-8"))
        m1_path = args.m1 / f"m1_{args.year}_arrays.npz"
        if V.sha256(m1_path) != m1_rec["arrays_sha256"]:
            raise SystemExit(f"{m1_path} is not the arrays its M1 record names")
        m1 = V.load_npz(m1_path)
        record["m1_arrays_sha256"] = m1_rec["arrays_sha256"]
        data_before = F.data_files(args.data_dir, args.year)
        cells, arrays, meta = run_tier1(m, method, v1, v2, v3, args.data_dir, args.tgar, args.year, part_a, v7, m1)
        record.update(meta)
        record["candidates"] = ["S5"]
        record["data"] = F.data_files(args.data_dir, args.year)
        if record["data"] != data_before:
            raise RuntimeError("a data file changed while the run was going")
    else:
        if args.part_b is None or args.part_b_selected is None:
            raise SystemExit("tier2 needs --part-b and --part-b-selected")
        t1_rec = json.loads((args.output_dir / f"v8_tier1_{args.year}.json").read_text(encoding="utf-8"))
        t1_path = args.output_dir / f"v8_tier1_{args.year}_arrays.npz"
        if V.sha256(t1_path) != t1_rec["arrays_sha256"]:
            raise SystemExit(f"{t1_path} is not the arrays its tier-1 record names")
        for key in ("runner_sha256", "step_v7_sha256", "registration_sha256", "part_a_arrays_sha256",
                    "v7_tier1_arrays_sha256"):
            if t1_rec[key] != record[key]:
                raise SystemExit(f"tier 1's {key} {t1_rec[key]} is not this run's {record[key]}")
        sel = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
        configs = {f: str(sel["families"][f]["arms"]["G+R2+D*"]["config"]) for f in FAMILIES}
        part_b, b_hashes = {}, {}
        for f in FAMILIES:
            b_rec = json.loads((args.part_b / f"final_{f}_{args.year}.json").read_text(encoding="utf-8"))
            b_path = args.part_b / f"final_{f}_{args.year}_arrays.npz"
            if V.sha256(b_path) != b_rec["arrays_sha256"]:
                raise SystemExit(f"{b_path} is not the arrays its part-B record names")
            part_b[f], b_hashes[f] = V.load_npz(b_path), b_rec["arrays_sha256"]
        cells, arrays = run_tier2(m, v1, v3, args.year, part_a, v7, V.load_npz(t1_path), part_b, configs)
        record.update({"candidates": ["S7"], "part_b_configs": configs, "part_b_arrays_sha256": b_hashes,
                       "part_b_selected_sha256": V.sha256(args.part_b_selected),
                       "tier1_arrays_sha256": t1_rec["arrays_sha256"]})
    record["cells"] = cells
    record["modules"] = {name: F.sha256_file(V.FROZEN_DIR / name) for name in (*F.PINNED, "sota_v4_frozen.py")}
    record["environment"] = F.environment()
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = V.sha256(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "cells": len(cells), "seconds": record["seconds"]}), flush=True)
    return record


if __name__ == "__main__":
    main()
