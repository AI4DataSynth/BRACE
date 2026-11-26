"""Bank-level bootstrap of SOTA v4's margin over B+ (report only), with SOTA v3's and v2's margins beside it (v4
first).

  python reports/bootstrap_strength.py --v19 <v19 ablation run dir> \
      --hft-evals <eval_1920.json> <eval_dev.json> --hft-preds <hft_preds_1920.npz> <hft_preds_2122.npz> \
      --tgar <eval_tgar.json> --gnn <eval_GCN.json> <eval_GAT.json> --o-fill <O fill run dir> \
      --reference <build_strength_report JSON> --write <out.json>

Per year, 2000 resamples. One generator, numpy default_rng(SEED), drawn in a fixed order: year, resample,
quarter, support seed; each (quarter, support seed)'s query is resampled with replacement once, and that resample is
used for every arm and every HGB seed. Each arm's Macro-F1 is recomputed from its saved bank-level predictions;
cells (HGB seed, support seed) average the four quarters; d = method - the cellwise max over B+; the year's
statistic is the mean d over its 9 cells. Reported for SOTA v4, v3 and v2: the unresampled value, the 2.5 / 97.5
percentiles over the resamples, and the share of resamples in which the criterion (mean d > 0 and >= 7/9 cells)
holds.

Checks before any resample: every source's query order and labels equal the v19 run's; every graph arm comes from the
run seed 1234 + HGB seed (read from the evaluators' records); every arrays file is the one its record or manifest
names; every prediction is a class 0-3; and, unresampled, every arm's Macro-F1 and accuracy in every episode equal its
source record within 1e-12, and its predictions hash to the record's pred_sha256 where the record has one (all but
HFTCRNet's and O's; for those two the output says the rows were checked by Macro-F1 and accuracy only). An HFTCRNet
(year, arm) that the export manifest marks unusable is left out of B+ for that year, and the output says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

YEARS = (2019, 2020, 2021, 2022)
QUARTERS = (1, 2, 3, 4)
SUPPORT_SEEDS = (43, 44, 45)
MODEL_SEEDS = (0, 1, 2)
METHODS = {"SOTA v4": "abl-F1", "SOTA v3": "SL+PT+I2b-D", "SOTA v2": "SL+PT+I2b"}
NONGRAPH = ("persistence", "persistence+R", "support_LR", "P")
NETS = ("HFT", "TGAR", "GCN", "GAT")
PER_NET = ("_last", "_support", "+R1", "+R2")
RESAMPLES = 2000
SEED = 20260924
TOL = 1e-12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro_f1_rows(truth: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Macro-F1 of every row of `preds` (arms x banks) against `truth`, from one offset bincount."""
    a = preds.shape[0]
    codes = (truth[None, :] * 4 + preds).astype(np.int64) + 16 * np.arange(a)[:, None]
    conf = np.bincount(codes.ravel(), minlength=16 * a).reshape(a, 4, 4)       # [arm, true, pred]
    tp = conf[:, np.arange(4), np.arange(4)].astype(np.float64)
    fp = conf.sum(axis=1) - tp
    fn = conf.sum(axis=2) - tp
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean(axis=1)


def record_cells(path: Path, seed_key: str | None) -> dict[tuple, dict]:
    """(quarter, HGB seed, support seed) -> arms, after checking the run seed of every cell is 1234 + HGB seed."""
    out = {}
    for c in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if seed_key is not None and c[seed_key] != 1234 + c["model_seed"]:
            raise SystemExit(f"{path.name} {c['quarter']}: {seed_key} {c[seed_key]} for HGB seed {c['model_seed']}")
        key = (c["quarter"], c["model_seed"], c["support_seed"])
        if key in out:
            raise SystemExit(f"{path.name}: episode {key} twice")
        out[key] = c["arms"]
    return out


def ref_of(score: dict) -> tuple:
    """A record's (Macro-F1, accuracy, prediction sha256 or None) for one arm in one episode."""
    return score["mf1"], score["acc"], score.get("pred_sha256")


def load(args) -> tuple[dict, dict, dict]:
    """Blocks per (quarter, support seed): query labels, the rows [(arm, HGB seed or None)], their predictions,
    and each row's record (ref_of). Also the source hashes and the dropped HFT (year, arm) pairs."""
    sources, dropped = {}, []
    v19_arrays, v19_cells = {}, {}
    for year in YEARS:
        rec_path = args.v19 / f"vehicle19_ablation_s1234_{year}.json"
        arr_path = args.v19 / f"vehicle19_ablation_s1234_{year}_arrays.npz"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec["arrays_sha256"] != sha256(arr_path):
            raise SystemExit(f"{arr_path.name}: not the arrays its record names")
        sources[arr_path.name] = rec["arrays_sha256"]
        v19_arrays[year] = np.load(arr_path)
        v19_cells.update(record_cells(rec_path, None))
    graph = {}                                          # net -> list of (npz, cells)
    for p in (args.tgar, *args.gnn):
        cells_raw = json.loads(p.read_text(encoding="utf-8"))
        npz = p.with_suffix(".npz")
        if cells_raw["arrays_sha256"] != sha256(npz):
            raise SystemExit(f"{npz.name}: not the arrays its record names")
        net = next(n for n in ("TGAR", "GCN", "GAT") if any(f"{n}_last" in c["arms"] for c in cells_raw["cells"]))
        graph.setdefault(net, []).append((np.load(npz), record_cells(p, f"{net.lower()}_seed")))
        sources[npz.name] = cells_raw["arrays_sha256"]
    hft_eval_sha = {sha256(p): record_cells(p, "hft_seed") for p in args.hft_evals}
    for p in args.hft_preds:
        manifest = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest["output_sha256"] != sha256(p) or manifest["eval_json_sha256"] not in hft_eval_sha:
            raise SystemExit(f"{p.name}: not the export its manifest names, or from an eval record not given")
        dropped += [tuple(x) for x in manifest["unusable_year_arm"]]
        graph.setdefault("HFT", []).append((np.load(p), hft_eval_sha[manifest["eval_json_sha256"]]))
        sources[p.name] = manifest["output_sha256"]
    o_rec = {}
    for rec_path in sorted(args.o_fill.glob("*_s*/run_record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec["predictions_sha256"] != sha256(rec_path.parent / "query_predictions.npz"):
            raise SystemExit(f"{rec_path.parent.name}: not the predictions its record names")
        qm = rec["query_metrics"]
        o_rec[(rec["target"], rec["support_seed"])] = (qm["macro_f1"], qm["accuracy"], None)
    blocks = {}
    for year in YEARS:
        z = v19_arrays[year]
        for q in QUARTERS:
            t = f"{year}Q{q}"
            for s in SUPPORT_SEEDS:
                query = z[f"query__{t}__{s}"]
                truth = z[f"truth__{t}"][query].astype(np.int64)
                rows, preds, refs = [], [], []
                for rs in MODEL_SEEDS:
                    for arm in (*METHODS.values(), *NONGRAPH):
                        rows.append((arm, rs))
                        preds.append(z[f"pred__{arm}__{t}__{rs}__{s}"])
                        refs.append(ref_of(v19_cells[(t, rs, s)][arm]))
                for net in NETS:
                    src = [(o, cells) for o, cells in graph.get(net, []) if f"pred__{net}_last__{t}__0__{s}" in o.files]
                    if len(src) != 1:
                        raise SystemExit(f"{net} {t} {s}: {len(src)} sources hold its predictions")
                    o, cells = src[0]
                    if not (np.array_equal(o[f"query__{t}__{s}"], query)
                            and np.array_equal(o[f"truth__{t}"][query].astype(np.int64), truth)):
                        raise SystemExit(f"{net} {t} {s}: query or labels differ from vehicle19")
                    for rs in MODEL_SEEDS:
                        for suffix in PER_NET:
                            arm = f"{net}{suffix}"
                            if (str(year), arm) in dropped:
                                continue
                            rows.append((arm, rs))
                            preds.append(o[f"pred__{arm}__{t}__{rs}__{s}"])
                            refs.append(ref_of(cells[(t, rs, s)][arm]))
                with np.load(args.o_fill / f"{t}_s{s}" / "query_predictions.npz") as oz:
                    if not (np.array_equal(oz["query"], query) and np.array_equal(oz["truth"], truth)):
                        raise SystemExit(f"O {t} {s}: query or labels differ from vehicle19")
                    rows.append(("O", None))
                    preds.append(oz["predictions"])
                    refs.append(o_rec[(t, s)])
                stacked = np.stack(preds).astype(np.int64)
                if stacked.min() < 0 or stacked.max() > 3:
                    raise SystemExit(f"{t} {s}: a prediction outside the classes 0-3")
                blocks[(t, s)] = {"truth": truth, "rows": rows, "preds": stacked, "refs": refs}
    return blocks, sources, {"dropped_hft_year_arm": sorted(dropped)}


def check_rows(blocks: dict) -> tuple[float, dict]:
    """Unresampled, every row of every block against its record: Macro-F1 and accuracy within TOL, and the
    predictions' sha256 where the record has one (HFTCRNet's and O's records do not: mf1 and accuracy only)."""
    worst, checked = 0.0, {"prediction_sha256": 0, "mf1_and_accuracy_only": 0}
    for key, b in blocks.items():
        f1 = macro_f1_rows(b["truth"], b["preds"])
        acc = (b["preds"] == b["truth"][None, :]).mean(axis=1)
        for i, (mf1, a, sha) in enumerate(b["refs"]):
            worst = max(worst, abs(float(f1[i]) - mf1), abs(float(acc[i]) - a))
            if sha is None:
                checked["mf1_and_accuracy_only"] += 1
            elif hashlib.sha256(np.ascontiguousarray(b["preds"][i], dtype=np.int64).tobytes()).hexdigest() != sha:
                raise SystemExit(f"{key} {b['rows'][i]}: the predictions are not the ones its record hashed")
            else:
                checked["prediction_sha256"] += 1
    if worst > TOL:
        raise SystemExit(f"an unresampled Macro-F1 or accuracy differs from its source record by {worst:.3g}")
    return worst, checked


def year_statistic(f1: dict, year: int, method: str, b_rows: set) -> tuple[float, int]:
    """Mean over the 9 cells of `method` minus the cellwise max over B+ (the rows in b_rows), and cells with d > 0."""
    d = []
    for rs in MODEL_SEEDS:
        for s in SUPPORT_SEEDS:
            def cell(row: tuple) -> float:
                return float(np.mean([f1[(f"{year}Q{q}", s)][row] for q in QUARTERS]))
            best = max(cell(row) for row in b_rows if row[1] in (rs, None))
            d.append(cell((method, rs)) - best)
    return float(np.mean(d)), int(sum(x > 0 for x in d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v19", type=Path, required=True)
    ap.add_argument("--hft-evals", type=Path, nargs="+", required=True)
    ap.add_argument("--hft-preds", type=Path, nargs="+", required=True)
    ap.add_argument("--tgar", type=Path, required=True)
    ap.add_argument("--gnn", type=Path, nargs="+", required=True)
    ap.add_argument("--o-fill", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True, help="build_strength_report's JSON (point values)")
    ap.add_argument("--write", type=Path, required=True)
    args = ap.parse_args()
    if args.write.exists():
        raise SystemExit(f"{args.write} exists")
    blocks, sources, notes = load(args)
    worst, checked = check_rows(blocks)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    out = {"registration_sha256": "dfc01336de042839fc9ccd57b1ab670fa574b650d7fdb0ec687028b381b16642",
           "resamples": RESAMPLES, "seed": SEED, "sources_sha256": sources, **notes,
           "max_unresampled_deviation": worst, "rows_checked": checked, "years": {}}
    for year in YEARS:
        keys = [(f"{year}Q{q}", s) for q in QUARTERS for s in SUPPORT_SEEDS]
        b_rows = {row for row in blocks[keys[0]]["rows"] if row[0] not in METHODS.values()}
        point = {k: dict(zip(blocks[k]["rows"], macro_f1_rows(blocks[k]["truth"], blocks[k]["preds"]))) for k in keys}
        stats = {name: [] for name in METHODS}
        holds = {name: 0 for name in METHODS}
        for _ in range(RESAMPLES):
            f1 = {}
            for k in keys:
                n = len(blocks[k]["truth"])
                idx = rng.integers(0, n, size=n)
                f1[k] = dict(zip(blocks[k]["rows"], macro_f1_rows(blocks[k]["truth"][idx], blocks[k]["preds"][:, idx])))
            for name, arm in METHODS.items():
                d, pos = year_statistic(f1, year, arm, b_rows)
                stats[name].append(d)
                holds[name] += d > 0 and pos >= 7
        out["years"][str(year)] = {}
        for name, arm in METHODS.items():
            d0, pos0 = year_statistic(point, year, arm, b_rows)
            ref = reference["checks"][name]["B_plus"]["years"][str(year)]
            if not notes["dropped_hft_year_arm"] and (abs(d0 - ref["mean_d"]) > TOL or pos0 != ref["cells_positive"]):
                raise SystemExit(f"{year} {name}: the unresampled value {d0} ({pos0}/9) differs from the report's "
                                 f"{ref['mean_d']} ({ref['cells_positive']}/9)")
            s = np.array(stats[name])
            out["years"][str(year)][name] = {
                "mean_d": d0, "cells_positive": pos0,
                "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
                "share_d_positive": float((s > 0).mean()), "share_criterion_holds": holds[name] / RESAMPLES}
        print(year, json.dumps(out["years"][str(year)]), flush=True)
    args.write.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
