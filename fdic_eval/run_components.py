"""The stacking components of the matched arms and of the v8 matched baselines on any panel (FDIC evaluation).

  tier1   scripts/step_v8.py's run_tier1, copied line for line (below) with only its development cross-checks made
          optional: Prec against M1's saved posteriors and SLPTr / M2r against M1's (--m1), P0 against v7 tier 1's
          p_all and M2_0 / TR2's out-of-fold posteriors against v7 tier 1's (--v7-tier1). Those runs exist only for the
          development panel; with both given, every one of those checks runs as it did there (the positive control).
          Every check against part A stays (SLPT0, M2_0, TR2 posteriors to the bit, SLPT0's out-of-fold posteriors,
          MAP-EM(100) on SLPT0 = v4's saved prediction), and P0's query posteriors must equal part A's P.
          Written (keys as step_v8's): p_rec_all, post__/oof__ of SLPTr and M2r, post__S5, every pred__<name>+D<c>
          of S5, SLPTr, M2r and Prec; and, because no v7 tier 1 exists on another panel, the out-of-fold posteriors of
          M2_0 and TR2 as oof__M2_0__<key>, oof__TR2__<key> (the arrays v7 tier 1 saved as oof__M2 / oof__TR2).
  gplain  step_v8.run_tier2's pieces for part B's plain configuration of G+R2+D* (47): the R2 posteriors on
          [log p_47, onehot Y_(t-1)] (checked to the bit against part B's saved r2post) and their out-of-fold
          posteriors on the cell's split, written as q__Gplain__<key>, oof__Gplain__<key> (v8 tier 2's oof__Gplain).
          --v8-tier2 compares them with the development run's (positive control).

    python fdic_eval/run_components.py tier1 --data-dir <panel> --year 2019 --tgar <tgar_last_logp.npz> \\
        --part-a <part A out> --output-dir <out> [--v7-tier1 <dir> --m1 <dir>]
    python fdic_eval/run_components.py gplain --year 2019 --part-a <part A out> --part-b <part B out> \\
        --part-b-selected <development selected.json> --output-dir <out> [--v8-tier2 <dir>]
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
from sklearn.preprocessing import MinMaxScaler

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "scripts"))
import step_v8 as E  # noqa: E402  (imports step_v7, which imports the frozen v4 package)

V, F = E.V, E.F
COMPONENTS = E.COMPONENTS
SEALED_FROM = "2024Q1"   # 2023 is read here; step_v8.py keeps its own limit and its pinned hash
Guard, fit_rec, record_decisions = E.Guard, E.fit_rec, E.record_decisions


# ------------------------------------------------------------------------------------------------------ tier 1
def run_tier1(m, method, v1, v2, v3, data_dir: Path, tgar_path: Path, year: int, part_a: dict, v7: dict | None,
              m1: dict | None) -> tuple[list, dict, dict]:
    """step_v8.run_tier1 with the v7 / M1 checks optional (see the module docstring); the computation is unchanged."""
    frames = m.Frames(data_dir)
    tgar, tgar_meta = F.load_tgar(tgar_path, frames.ids, year)
    train_q = m.training_quarters(year, F.FROZEN["window"])
    p0 = {rs: m.fit_p(frames, train_q, F.FROZEN["variant"], rs) for rs in m.MODEL_SEEDS}
    cells, arrays, fits = [], {}, {}
    m1_checked = v7_checked = p0_checked = 0
    for t in m.quarters_of(year):
        if t >= SEALED_FROM:
            raise SystemExit("quarters from 2024Q1 on are not read")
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
            if m1 is not None:
                if not np.array_equal(probasr[rs].astype(np.float32), m1[f"p__Prec__{t}__{rs}"]):
                    raise RuntimeError(f"{t}/{rs}: Prec is not M1's Prec")
                m1_checked += 1
            if v7 is not None:
                if not np.array_equal(probas0[rs], v7[f"p_all__{t}__{rs}"]):
                    raise RuntimeError(f"{t}/{rs}: P0 is not v7 tier 1's P")
                v7_checked += 1
            arrays[f"p_rec_all__{t}__{rs}"] = probasr[rs]
            arrays[f"p_all__{t}__{rs}"] = probas0[rs]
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
                if not np.array_equal(probas0[rs][query], part_a[f"post__P__{key}"]):
                    raise RuntimeError(f"{key}: P0's query posteriors are not part A's P")
                p0_checked += 1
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
                if not np.array_equal(oof["SLPT0"], part_a[f"oof_slpt__{key}"]):
                    raise RuntimeError(f"{key}: SLPT0's out-of-fold posteriors are not part A's")
                if v7 is not None:
                    for n, theirs in (("M2_0", v7[f"oof__M2__{key}"]), ("TR2", v7[f"oof__TR2__{key}"])):
                        if not np.array_equal(oof[n], theirs):
                            raise RuntimeError(f"{key}: {n}'s out-of-fold posteriors are not v7 tier 1's")
                    v7_checked += 1
                w, loss = V.super_learner_weights([oof[n] for n in COMPONENTS], ys)
                s5 = V.mix([comp[n] for n in COMPONENTS], w)
                cell = {"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                        "tgar_seed": method.TGAR_SEED[rs], "s5_weights": w.tolist(), "s5_oof_logloss": loss,
                        "scores": {}, "em_priors": {}}
                record_decisions(cell, arrays, "S5", s5, key, truth, m, v3)
                slptr = record_decisions(cell, arrays, "SLPTr", comp["SLPTr"], key, truth, m, v3)
                m2r = record_decisions(cell, arrays, "M2r", comp["M2r"], key, truth, m, v3)
                record_decisions(cell, arrays, "Prec", probasr[rs][query], key, truth, m, v3)
                if m1 is not None:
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
                arrays[f"oof__M2_0__{key}"] = oof["M2_0"]
                arrays[f"oof__TR2__{key}"] = oof["TR2"]
                cells.append(cell)
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    if m1 is not None and m1_checked != 12 + 36:
        raise RuntimeError(f"{m1_checked} comparisons with M1, expected 12 Prec fits + 36 cells")
    if v7 is not None and v7_checked != 12 + 36:
        raise RuntimeError(f"{v7_checked} comparisons with v7 tier 1, expected 12 P0 fits + 36 cells")
    if p0_checked != 36:
        raise RuntimeError(f"{p0_checked} comparisons of P0 with part A's P, expected 36")
    meta = {"training_quarters": train_q, "tgar": tgar_meta, "prec_fits": fits, "m1_checked": m1_checked,
            "v7_checked": v7_checked, "p0_vs_part_a_checked": p0_checked, "window": E.WINDOW,
            "half_life": E.HALF_LIFE, "p0_iterations": {str(rs): int(model.n_iter_) for rs, model in p0.items()}}
    return cells, arrays, meta


# ------------------------------------------------------------------------------------------------------ gplain
def run_gplain(m, v1, year: int, part_a: dict, part_b: dict, config: str, v8t2: dict | None) -> tuple[dict, dict]:
    """step_v8.run_tier2's G pieces for one configuration: its R2 posteriors (checked against part B's) and their
    out-of-fold posteriors on the cell's split (V.folds of the support labels)."""
    arrays, checked = {}, {"part_b_r2post": 0, "v8_tier2_oof": 0}
    for t in m.quarters_of(year):
        if t >= SEALED_FROM:
            raise SystemExit("quarters from 2024Q1 on are not read")
        prev = part_a[f"prev__{t}"].astype(np.int64)
        truth_all = part_a[f"truth__{t}"].astype(np.int64)
        for seed in m.SUPPORT_SEEDS:
            support, query = part_a[f"support__{t}__{seed}"], part_a[f"query__{t}__{seed}"]
            visible = truth_all.copy()
            visible[query] = -1
            ys = visible[support]
            split = V.folds(ys)
            for rs in m.MODEL_SEEDS:
                key = f"{t}__{rs}__{seed}"
                r_g = np.hstack([np.log(np.clip(part_b[f"post__{config}__{t}__{rs}"], 1e-6, 1.0)), np.eye(4)[prev]])
                mine = v1.r2_posteriors(r_g, ys, support, query)
                if not np.array_equal(mine, part_b[f"r2post__{config}__{t}__{rs}__{seed}"]):
                    raise RuntimeError(f"{key}: config {config}'s R2 is not part B's saved posteriors")
                checked["part_b_r2post"] += 1
                oof = V.out_of_fold(lambda x, y, tr, te: v1.r2_posteriors(x, y, tr, te), r_g[support], ys, split)
                if v8t2 is not None:
                    if not np.array_equal(oof, v8t2[f"oof__Gplain__{key}"]):
                        raise RuntimeError(f"{key}: Gplain's out-of-fold posteriors are not v8 tier 2's")
                    checked["v8_tier2_oof"] += 1
                arrays[f"q__Gplain__{key}"] = mine
                arrays[f"oof__Gplain__{key}"] = oof
        print(json.dumps({"year": year, "quarter": t, "gplain": len(arrays) // 2}), flush=True)
    if checked["part_b_r2post"] != 36 or (v8t2 is not None and checked["v8_tier2_oof"] != 36):
        raise RuntimeError(f"comparisons {checked}, expected 36 each")
    return arrays, checked


# -------------------------------------------------------------------------------------------------------- main
def load_checked(stem: Path) -> tuple[dict, dict]:
    rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    path = Path(f"{stem}_arrays.npz")
    if V.sha256(path) != rec["arrays_sha256"]:
        raise SystemExit(f"{path} is not the arrays its record names")
    return rec, V.load_npz(path)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tier1", "gplain"))
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--tgar", type=Path)
    p.add_argument("--v7-tier1", type=Path, help="development only: the positive control against v7 tier 1")
    p.add_argument("--m1", type=Path, help="development only: the positive control against M1")
    p.add_argument("--part-b", type=Path)
    p.add_argument("--part-b-selected", type=Path)
    p.add_argument("--v8-tier2", type=Path, help="development only: the positive control against v8 tier 2")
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
    stem = args.output_dir / f"{'comp' if args.stage == 'tier1' else 'gplain'}_{args.year}"
    if Path(f"{stem}.json").exists() or Path(f"{stem}_arrays.npz").exists():
        raise SystemExit(f"{stem} exists; a run never overwrites a record")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    a_rec, part_a = load_checked(args.part_a / f"step4a_{args.year}")
    if platform.python_version() != a_rec["environment"]["python"]:
        # scores are compared to the bit downstream; sum() is compensated from Python 3.12 on
        raise SystemExit(f"Python {platform.python_version()}, part A ran {a_rec['environment']['python']}")
    record = {"stage": args.stage, "year": args.year, "started_at_utc": started_at,
              "runner_sha256": V.sha256(Path(__file__)), "step_v8_sha256": V.sha256(Path(E.__file__)),
              "step_v7_sha256": V.sha256(Path(V.__file__)), "part_a_arrays_sha256": a_rec["arrays_sha256"],
              "cs": [V.c_name(c) for c in V.CS], "folds": V.FOLDS, "fold_seed": V.FOLD_SEED,
              "components": COMPONENTS}
    if args.stage == "tier1":
        if args.data_dir is None or args.tgar is None:
            raise SystemExit("tier1 needs --data-dir and --tgar")
        if (args.v7_tier1 is None) != (args.m1 is None):
            raise SystemExit("the development control needs both --v7-tier1 and --m1")
        v7 = m1 = None
        if args.v7_tier1 is not None:
            v7_rec, v7 = load_checked(args.v7_tier1 / f"v7_tier1_{args.year}")
            m1_rec, m1 = load_checked(args.m1 / f"m1_{args.year}")
            record["control"] = {"v7_tier1_arrays_sha256": v7_rec["arrays_sha256"],
                                 "m1_arrays_sha256": m1_rec["arrays_sha256"]}
        data_before = F.data_files(args.data_dir, args.year)
        cells, arrays, meta = run_tier1(m, method, v1, v2, v3, args.data_dir, args.tgar, args.year, part_a, v7, m1)
        record.update(meta)
        record.update({"cells": cells, "tgar_sha256": V.sha256(args.tgar), "data_dir": str(args.data_dir)})
        record["data"] = F.data_files(args.data_dir, args.year)
        if record["data"] != data_before:
            raise RuntimeError("a data file changed while the run was going")
    else:
        if args.part_b is None or args.part_b_selected is None:
            raise SystemExit("gplain needs --part-b and --part-b-selected")
        sel = json.loads(args.part_b_selected.read_text(encoding="utf-8"))
        config = str(sel["families"]["plain"]["arms"]["G+R2+D*"]["config"])
        b_rec, part_b = load_checked(args.part_b / f"final_plain_{args.year}")
        v8t2 = None
        if args.v8_tier2 is not None:
            t2_rec, v8t2 = load_checked(args.v8_tier2 / f"v8_tier2_{args.year}")
            record["control"] = {"v8_tier2_arrays_sha256": t2_rec["arrays_sha256"]}
        arrays, checked = run_gplain(m, v1, args.year, part_a, part_b, config, v8t2)
        record.update({"config": config, "checked": checked, "part_b_arrays_sha256": b_rec["arrays_sha256"],
                       "part_b_selected_sha256": V.sha256(args.part_b_selected)})
    record["modules"] = {name: F.sha256_file(V.FROZEN_DIR / name) for name in (*F.PINNED, "sota_v4_frozen.py")}
    record["environment"] = F.environment()
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = V.sha256(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "seconds": record["seconds"]}), flush=True)
    return record


if __name__ == "__main__":
    main()
