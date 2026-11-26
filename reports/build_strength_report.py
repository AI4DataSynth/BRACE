"""SOTA v4 on the development years: the primary check against B+ with B beside it and SOTA v3 and v2 beside v4, the
per-episode wins, the TGAR seed sets and the report-only ablations and sensitivity centred on v4 (v20 runs). The
v3-centred ablations and sensitivity (v19 runs) follow as an appendix. The bootstrap is bootstrap_strength.py.

  python reports/build_strength_report.py --v19 <v19 ablation run dir> --hft <eval json>... \
      --tgar <eval_tgar.json> --gnn <eval_GCN.json> <eval_GAT.json> --o-fill <O fill run dir> \
      [--v20 <v20 run dir> [--v19-seeds <v19 tgar-seeds run dir> \
       --tgar-sets <eval_tgar_s2234.json> <eval_tgar_s3234.json>]] --write-json <out.json> --write-md <out.md>

An episode is (quarter, HGB seed, support seed); a cell is (HGB seed, support seed), the mean of its four quarters;
9 cells a year. Every source's copies of the non-graph baselines must equal the v19 run's (which equal the v16 run's);
every graph evaluator's saved query predictions are re-scored here (Macro-F1 summed explicitly left to right, as
Python 3.11's sum() does) and must equal its record. O has no HGB seed: O(t, s) sits in every HGB seed's cell.
The v20 seed-base-1234 records must repeat every v19 arm and name, by sha256, the v19 files given here as the records
they reproduce; they add the arms centred on v4. The v20 2234 / 3234 records give the methods' arms under the other
TGAR seed sets and must name the v19 tgar-seeds files given here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

YEARS = (2019, 2020, 2021, 2022)
REGISTRATION_SHA256 = "dfc01336de042839fc9ccd57b1ab670fa574b650d7fdb0ec687028b381b16642"
MAIN = "abl-F1"
V3 = "SL+PT+I2b-D"
METHODS = (("SOTA v4", MAIN), ("SOTA v3", V3), ("SOTA v2", "SL+PT+I2b"))
SEED_BASES = (2234, 3234)
"""The two other TGAR seed sets (seed base + HGB seed)."""
NONGRAPH = ("persistence", "persistence+R", "support_LR", "P")


def net_arms(net: str) -> tuple[str, ...]:
    return f"{net}_last", f"{net}_support", f"{net}+R1", f"{net}+R2"


B = NONGRAPH + net_arms("HFT") + net_arms("TGAR") + ("O",)
B_PLUS = B + net_arms("GCN") + net_arms("GAT")
V4_ABLATIONS = (("−T (= SL+P+D, the FDIC fallback)", "v4-abl-T"), ("−P", "v4-abl-P"), ("−prev", "v4-abl-prev"),
                ("−X", "v4-abl-X"), ("−P−T", "v4-abl-P-T"), ("−MAP (plain EM + argmax)", "v4-abl-MAP"),
                ("−EM (= SL+PT)", "SL+PT"), ("+F1 decoding (= SOTA v3)", V3))
V4_SENSITIVITY = (("plain EM (α = 0)", "v4-abl-MAP"), ("α = 10", "v4-alpha10"), ("α = 30", "v4-alpha30"),
                  ("α = 100 (SOTA v4)", MAIN), ("α = 300", "v4-alpha300"), ("α = 1000", "v4-alpha1000"),
                  ("C = 0.1", "v4-C0.1"), ("C = 10", "v4-C10"))
V4_ARMS = tuple(dict.fromkeys(a for _, a in (*V4_ABLATIONS, *V4_SENSITIVITY) if a.startswith("v4-")))
"""The v20 arms centred on v4: each must be in every seed-base-1234 cell, or listed there as failed."""
V3_ABLATIONS = (("−T (= SL+P+I2b-D)", "abl-T"), ("−P", "abl-P"), ("−prev", "abl-prev"), ("−X", "abl-X"),
                ("−P−T", "abl-P-T"), ("−MAP (= SOTA v2)", "SL+PT+I2b"), ("−EM", "abl-EM"), ("−F1 (= SOTA v4)", MAIN),
                ("−EM−F1 (= SL+PT)", "SL+PT"))
V3_SENSITIVITY = (("α = 0 (= SOTA v2)", "SL+PT+I2b"), ("α = 10", "alpha10"), ("α = 30", "alpha30"),
                  ("α = 100 (SOTA v3)", V3), ("α = 300", "alpha300"), ("α = 1000", "alpha1000"),
                  ("C = 0.1", "C0.1"), ("C = 10", "C10"))
REPORT_ROWS = (("persistence (copies last quarter's rating)", "persistence"), ("persistence + R", "persistence+R"),
               ("support-LR", "support_LR"), ("P (history-pooled HGB)", "P"), ("O = DPTAP-common", "O"),
               ("HFTCRNet, epoch by support", "HFT_support"), ("HFTCRNet, epoch 2000", "HFT_last"),
               ("HFTCRNet + R1", "HFT+R1"), ("HFTCRNet + R2", "HFT+R2"),
               ("TGAR, epoch by support", "TGAR_support"), ("TGAR, epoch 2000", "TGAR_last"),
               ("TGAR + R1", "TGAR+R1"), ("TGAR + R2", "TGAR+R2"),
               ("GCN, epoch by support", "GCN_support"), ("GCN, epoch 2000", "GCN_last"),
               ("GCN + R1", "GCN+R1"), ("GCN + R2", "GCN+R2"),
               ("GAT, epoch by support", "GAT_support"), ("GAT, epoch 2000", "GAT_last"),
               ("GAT + R1", "GAT+R1"), ("GAT + R2", "GAT+R2"),
               ("HFTCRNet, epoch by query (report only)", "HFT_oracle"), ("TGAR, epoch by query (report only)", "TGAR_oracle"),
               ("GCN, epoch by query (report only)", "GCN_oracle"), ("GAT, epoch by query (report only)", "GAT_oracle"),
               *((f"R[log p_P, log p_{n}] (M1+{n}, report only)", f"M1+{n}") for n in ("HFT", "TGAR", "GCN", "GAT")),
               *((f"R[log p_P, onehot, log p_{n}] (R2+{n}, report only)", f"R2+{n}") for n in ("HFT", "TGAR", "GCN", "GAT")),
               ("M2 = P + R2", "M2"), ("SL+P", "SL+P"), ("M2 + I2b", "M2+I2b"),
               ("SL+P+I2b (SOTA v1)", "SL+P+I2b"), ("SL+PT (argmax)", "SL+PT"),
               ("SL+PT+I2b (SOTA v2)", "SL+PT+I2b"), ("SL+PT+I2b-D (SOTA v3)", V3),
               ("SL+PT+D (SOTA v4, main method)", MAIN))


def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    total = 0.0
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * p * r / (p + r) if p + r else 0.0
    return total / k


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cells_of(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def rescore(path: Path, cells: list[dict]) -> int:
    """Every arm of a graph evaluator's record, re-scored from its saved query predictions."""
    npz = path.with_suffix(".npz")
    record = json.loads(path.read_text(encoding="utf-8"))
    if sha256(npz) != record["arrays_sha256"]:
        raise SystemExit(f"{npz.name}: not the arrays its record names")
    n = 0
    with np.load(npz) as z:
        for c in cells:
            t, rs, s = c["quarter"], c["model_seed"], c["support_seed"]
            truth = z[f"truth__{t}"][z[f"query__{t}__{s}"]].astype(np.int64)
            for arm, sc in c["arms"].items():
                if macro_f1(z[f"pred__{arm}__{t}__{rs}__{s}"].astype(np.int64), truth) != sc["mf1"]:
                    raise SystemExit(f"{path.name} {t} {rs} {s} {arm}: re-scored value differs from the record")
                n += 1
    return n


def o_values(run_dir: Path) -> dict[tuple, float]:
    out = {}
    for rec_path in sorted(run_dir.glob("*_s*/run_record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        out[(rec["target"], rec["support_seed"])] = rec["query_metrics"]["macro_f1"]
    return out


def join(episodes: dict, cells: list[dict], name: str, own: str, base: int) -> None:
    """Add a source's arms (those starting with `own` or ending with +`own`) after checking, per episode, that its run
    seed is `base` + HGB seed and its copies of the non-graph baselines equal the v19 run's. An episode the source
    gives twice, or an arm another source already gave, is an error."""
    seed_key, seen = f"{own.lower()}_seed", set()
    for c in cells:
        key = (c["quarter"], c["model_seed"], c["support_seed"])
        if key not in episodes or key in seen:
            raise SystemExit(f"{name} {key}: an episode vehicle19 does not have, or one given twice")
        seen.add(key)
        if c[seed_key] != base + c["model_seed"]:
            raise SystemExit(f"{name} {key}: {seed_key} {c[seed_key]}, not {base} + HGB seed {c['model_seed']}")
        for a in NONGRAPH:
            if c["arms"][a]["mf1"] != episodes[key][a]:
                raise SystemExit(f"{name} {key} {a}: differs from vehicle19")
        for a, s in c["arms"].items():
            if a.startswith(own) or a.endswith(f"+{own}"):
                if a in episodes[key]:
                    raise SystemExit(f"{name} {key} {a}: already given by another source")
                episodes[key][a] = s["mf1"]


def v20_records(run_dir: Path, base: int) -> dict[int, tuple[Path, dict]] | None:
    """The v20 run's four records for one TGAR seed base, or None while any is missing."""
    paths = {y: run_dir / f"vehicle20_s{base}_{y}.json" for y in YEARS}
    if not all(p.exists() for p in paths.values()):
        return None
    out = {}
    for y, p in paths.items():
        rec = json.loads(p.read_text(encoding="utf-8"))
        if (rec["seed_base"], rec["year"], rec["registration_sha256"]) != (base, y, REGISTRATION_SHA256):
            raise SystemExit(f"{p.name}: not vehicle20's record for seed base {base}, {y}")
        if rec["check_v16"]["checked"] != 36 or rec["check_reference"]["cells"] != 36:
            raise SystemExit(f"{p.name}: its vehicle16 / vehicle19 checks did not cover 36 cells")
        out[y] = (p, rec)
    return out


def v20_cells(p: Path, rec: dict, reference: Path, base: int) -> list[dict]:
    """The record's cells, after checking it reproduced `reference` and that every cell used seed base + HGB seed."""
    if rec["check_reference"]["record_sha256"] != sha256(reference):
        raise SystemExit(f"{p.name}: it reproduced a record other than {reference.name}")
    keys = [(c["quarter"], c["model_seed"], c["support_seed"]) for c in rec["cells"]]
    if len(set(keys)) != 36 or len(keys) != 36:
        raise SystemExit(f"{p.name}: not 36 distinct episodes")
    for c in rec["cells"]:
        if c["tgar_seed"] != base + c["model_seed"]:
            raise SystemExit(f"{p.name} {c['quarter']}: TGAR seed {c['tgar_seed']}, not {base} + HGB seed")
    return rec["cells"]


def cell_means(episodes: dict) -> dict[int, dict[str, dict[tuple, float]]]:
    """year -> arm -> (rs, s) -> mean over the four quarters (an arm missing an episode is left out of that cell)."""
    out: dict[int, dict[str, dict[tuple, float]]] = {}
    for year in YEARS:
        acc: dict[str, dict[tuple, list]] = {}
        for (t, rs, s), arms in episodes.items():
            if int(t[:4]) == year:
                for a, v in arms.items():
                    acc.setdefault(a, {}).setdefault((rs, s), []).append(v)
        out[year] = {a: {k: float(np.mean(v)) for k, v in d.items() if len(v) == 4} for a, d in acc.items()}
    return out


def check(cells: dict, main: str, b: tuple[str, ...]) -> dict:
    """The criterion per year: mean d > 0 and >= 7 of 9 cells, d = main - cellwise max over b."""
    out = {}
    for year in YEARS:
        c = cells[year]
        missing = [a for a in b if len(c.get(a, {})) != 9]
        if missing or len(c.get(main, {})) != 9:
            out[str(year)] = {"state": "INCOMPLETE", "missing_arms": missing}
            continue
        keys = sorted(c[main])
        d = [c[main][k] - max(c[a][k] for a in b) for k in keys]
        out[str(year)] = {"state": "HOLDS" if np.mean(d) > 0 and sum(x > 0 for x in d) >= 7 else "FAILS",
                          "mean_d": float(np.mean(d)), "cells_positive": int(sum(x > 0 for x in d)),
                          "min_d": float(min(d)),
                          "strongest_arm_by_cell": {f"{k[0]}/{k[1]}": max(b, key=lambda a: c[a][k]) for k in keys}}
    states = [r["state"] for r in out.values()]
    overall = "HOLDS" if all(s == "HOLDS" for s in states) else "INCOMPLETE" if "INCOMPLETE" in states else "FAILS"
    return {"years": out, "overall": overall}


def episode_wins(episodes: dict, main: str, b: tuple[str, ...]) -> dict:
    out = {}
    for year in YEARS:
        diffs = [arms[main] - max(arms[a] for a in b) for (t, _, _), arms in episodes.items()
                 if int(t[:4]) == year and all(a in arms for a in (*b, main))]
        out[str(year)] = {"episodes": len(diffs), "won": int(sum(x > 0 for x in diffs)),
                          "min_d": float(min(diffs)) if diffs else None}
    return out


def method_checks(cells: dict, episodes: dict) -> tuple[dict, dict]:
    checks = {label: {"B_plus": check(cells, arm, B_PLUS), "B": check(cells, arm, B)} for label, arm in METHODS}
    wins = {label: episode_wins(episodes, arm, B_PLUS) for label, arm in METHODS}
    return checks, wins


def arm_rows(cells: dict, rows, b: tuple[str, ...], ref: str) -> list[dict]:
    """Per arm and year: mean Macro-F1, d against the cellwise max over b, and `ref` minus the arm."""
    table = []
    for label, arm in rows:
        entry = {"label": label, "arm": arm, "years": {}}
        for year in YEARS:
            c = cells[year]
            if arm not in c or not c[arm]:
                entry["years"][str(year)] = None
                continue
            keys = sorted(c[arm])
            full_b = all(len(c.get(a, {})) == 9 for a in b)
            d_b = [c[arm][k] - max(c[a][k] for a in b) for k in keys] if full_b else None
            d_ref = [c[ref][k] - c[arm][k] for k in keys] if all(k in c.get(ref, {}) for k in keys) else None
            entry["years"][str(year)] = {
                "cells": len(keys), "mf1": float(np.mean([c[arm][k] for k in keys])),
                "d_b": float(np.mean(d_b)) if d_b else None, "d_b_pos": int(sum(x > 0 for x in d_b)) if d_b else None,
                "ref_minus": float(np.mean(d_ref)) if d_ref else None,
                "ref_wins": int(sum(x > 0 for x in d_ref)) if d_ref else None}
        table.append(entry)
    return table


def fmt(v: float | None, sign: bool = False) -> str:
    return "—" if v is None else (f"{v:+.4f}" if sign else f"{v:.4f}")


def md_arm_table(rows: list[dict], with_b: bool, ref: str, ref_label: str) -> list[str]:
    head = "| Arm | " + " | ".join(str(y) for y in YEARS)
    head += (" | " + " | ".join(f"vs B+, {y}" for y in YEARS)) if with_b else ""
    head += " | " + " | ".join(f"{ref_label} − arm, {y}" for y in YEARS) + " |"
    lines = [head, "|---|" + "---|" * (len(YEARS) * (3 if with_b else 2))]
    for r in rows:
        ys = [r["years"][str(y)] for y in YEARS]
        vals = [fmt(y["mf1"]) + ("" if y["cells"] == 9 else f" ({y['cells']} cells)") if y else "—" for y in ys]
        b = [f"{fmt(y['d_b'], True)} ({y['d_b_pos']}/{y['cells']})" if y and y["d_b"] is not None else "—" for y in ys]
        m = ["—" if y is None or r["arm"] == ref or y["ref_minus"] is None
             else f"{fmt(y['ref_minus'], True)} ({y['ref_wins']}/{y['cells']})" for y in ys]
        lines.append(f"| {r['label']} | " + " | ".join(vals) + (" | " + " | ".join(b) if with_b else "")
                     + " | " + " | ".join(m) + " |")
    return lines


def strongest(r: dict) -> str:
    """The B+ arms that were the cellwise max, with how many of the 9 cells each held."""
    return ", ".join(f"{a}×{n}" for a, n in Counter(r["strongest_arm_by_cell"].values()).most_common())


def load_vehicle19(v19: Path) -> tuple[dict, dict, dict]:
    episodes: dict[tuple, dict[str, float]] = {}
    meta, files = {}, {}
    for year in YEARS:
        path = v19 / f"vehicle19_ablation_s1234_{year}.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec["check_v16"]["checked"] != 36 or rec["check_v18"]["checked"] != 36:
            raise SystemExit(f"{path.name}: its vehicle16/vehicle18 checks did not cover 36 cells")
        meta[str(year)] = {"sha256": sha256(path), "failed": rec["failed"]}
        files[year] = path
        for c in rec["cells"]:
            key = (c["quarter"], c["model_seed"], c["support_seed"])
            if key in episodes:
                raise SystemExit(f"{path.name} {key}: given twice")
            episodes[key] = {a: s["mf1"] for a, s in c["arms"].items()}
    if len(episodes) != 144:
        raise SystemExit(f"vehicle19 has {len(episodes)} episodes, not 144")
    return episodes, meta, files


def join_vehicle20(episodes: dict, v20: Path, v19_files: dict) -> dict:
    """The v20 seed-base-1234 records: every v19 arm repeated, the arms centred on v4 added."""
    recs = v20_records(v20, 1234)
    if recs is None:
        raise SystemExit(f"{v20}: vehicle20's seed base 1234 is not complete")
    meta = {}
    for year, (p, rec) in recs.items():
        for c in v20_cells(p, rec, v19_files[year], 1234):
            key = (c["quarter"], c["model_seed"], c["support_seed"])
            if key not in episodes:
                raise SystemExit(f"{p.name} {key}: an episode vehicle19 does not have")
            for a, v in list(episodes[key].items()):
                if a not in c["arms"] or c["arms"][a]["mf1"] != v:
                    raise SystemExit(f"{p.name} {key} {a}: differs from vehicle19")
            absent = [a for a in V4_ARMS if a not in c["arms"] and a not in c["failed"]]
            if absent:
                raise SystemExit(f"{p.name} {key}: no {absent} and not listed as failed")
            for a, s in c["arms"].items():
                if a.startswith("v4-"):
                    if a in episodes[key]:
                        raise SystemExit(f"{p.name} {key} {a}: given twice")
                    episodes[key][a] = s["mf1"]
        meta[str(year)] = {"sha256": sha256(p), "failed": rec["failed"]}
    return meta


def seed_set(episodes: dict, p: Path, base: int, v20: Path, v19_seeds: Path, rescored: dict) -> dict:
    """The checks with SOTA v4/v3/v2's T input and B+'s TGAR arms both from one other TGAR seed set."""
    recs = v20_records(v20, base)
    if recs is None:
        return {"state": "PENDING"}
    set_cells = cells_of(p)
    rescored[f"TGAR_s{base}"] = rescore(p, set_cells)
    ep = {k: {a: v for a, v in arms.items() if a in B_PLUS and not a.startswith("TGAR")} for k, arms in episodes.items()}
    join(ep, set_cells, p.name, "TGAR", base)
    replaced = set()
    for year, (rp, rec) in recs.items():
        ref_path = v19_seeds / f"vehicle19_tgar-seeds_s{base}_{year}.json"
        ref = {(c["quarter"], c["model_seed"], c["support_seed"]): c["arms"] for c in cells_of(ref_path)}
        for c in v20_cells(rp, rec, ref_path, base):
            key = (c["quarter"], c["model_seed"], c["support_seed"])
            if key not in ep or key in replaced or key not in ref:
                raise SystemExit(f"{rp.name} {key}: an episode vehicle19 does not have, or one given twice")
            replaced.add(key)
            for a in NONGRAPH:
                if c["arms"][a]["mf1"] != ep[key][a]:
                    raise SystemExit(f"{rp.name} {key} {a}: differs from vehicle19")
            for a, s in ref[key].items():                  # the arms the v19 tgar-seeds run gave (v1-v3)
                if c["arms"][a]["mf1"] != s["mf1"]:
                    raise SystemExit(f"{rp.name} {key} {a}: differs from {ref_path.name}")
            for _, a in METHODS:
                ep[key][a] = c["arms"][a]["mf1"]
    if len(replaced) != 144:
        raise SystemExit(f"vehicle20 s{base}: {len(replaced)} episodes, not 144")
    scm = cell_means(ep)
    checks, wins = method_checks(scm, ep)
    return {"state": "COMPLETE", "checks": checks, "episode_wins_B_plus": wins,
            "mf1": {label: {str(y): float(np.mean(list(scm[y][arm].values()))) for y in YEARS}
                    for label, arm in METHODS},
            "tgar_r2_mf1": {str(y): float(np.mean(list(scm[y]["TGAR+R2"].values()))) for y in YEARS}}


def markdown(result: dict) -> str:
    md = ["## 1. Macro-F1 per arm (mean of 9 cells a year; right: SOTA v4 minus the arm, cells v4 wins in parentheses)", ""]
    md += md_arm_table(result["arms"], False, MAIN, "SOTA v4")
    md += ["", "## 2. Primary check against B+ (21 arms, cellwise max): SOTA v4, with v3 and v2 beside it", "",
           "| Year | Method | Verdict | Mean d | Cells d>0 | Min d | Episode wins | vs B (13 arms) | Strongest B+ arms |",
           "|---|---|---|---|---|---|---|---|---|"]
    for y in YEARS:
        for label, _ in METHODS:
            r = result["checks"][label]["B_plus"]["years"][str(y)]
            rb = result["checks"][label]["B"]["years"][str(y)]
            w = result["episode_wins_B_plus"][label][str(y)]
            if r["state"] == "INCOMPLETE":
                md.append(f"| {y} | {label} | INCOMPLETE (missing {', '.join(r['missing_arms'])}) | | | | | | |")
                continue
            b_part = "—" if rb["state"] == "INCOMPLETE" else f"{rb['mean_d']:+.4f} ({rb['cells_positive']}/9)"
            md.append(f"| {y} | {label} | {r['state']} | {r['mean_d']:+.4f} | {r['cells_positive']}/9 | "
                      f"{r['min_d']:+.4f} | {w['won']}/{w['episodes']} | {b_part} | {strongest(r)} |")
    over = {label: result["checks"][label]["B_plus"]["overall"] for label, _ in METHODS}
    md += ["", f"Overall (primary check, SOTA v4 vs B+): {over['SOTA v4']}; SOTA v3 vs B+: {over['SOTA v3']}; "
               f"SOTA v2 vs B+: {over['SOTA v2']}; SOTA v4 vs B: {result['checks']['SOTA v4']['B']['overall']}.", ""]
    if "ablations_v4" in result:
        md += ["## 3. Ablations centred on v4 (report only; v20 runs; MAP-EM(100) + argmax unless noted in the arm)", ""]
        md += md_arm_table(result["ablations_v4"], True, MAIN, "SOTA v4")
        md += ["", "## 4. Sensitivity centred on v4 (report only; argmax decoding)", ""]
        md += md_arm_table(result["sensitivity_v4"], True, MAIN, "SOTA v4")
    else:
        md += ["## 3-4. Ablations and sensitivity centred on v4: v20 runs not given (incomplete or not passed)", ""]
    if "tgar_seed_sets" in result:
        md += ["", "## 5. TGAR with other seeds (report only; the methods' T input and B+'s TGAR arms from that set)", "",
               "| Seed set | Method | " + " | ".join(f"{y}" for y in YEARS) + " | Overall |",
               "|---|---|" + "---|" * (len(YEARS) + 1)]
        for base, s in result["tgar_seed_sets"].items():
            if s["state"] != "COMPLETE":
                why = "pending" if s["state"] == "PENDING" else "not given"
                md.append(f"| {base}+i | — | " + " | ".join(why for _ in YEARS) + f" | {s['state']} |")
                continue
            for label, _ in METHODS:
                cs = []
                for y in YEARS:
                    r, w = s["checks"][label]["B_plus"]["years"][str(y)], s["episode_wins_B_plus"][label][str(y)]
                    cs.append("INCOMPLETE" if r["state"] == "INCOMPLETE" else
                              f"{r['state']} {r['mean_d']:+.4f} ({r['cells_positive']}/9 cells, {w['won']}/{w['episodes']} ep)")
                md.append(f"| {base}+i | {label} | " + " | ".join(cs) + f" | {s['checks'][label]['B_plus']['overall']} |")
    md += ["", "## Appendix. Ablations and sensitivity centred on v3 (v19 runs, report only)", ""]
    md += md_arm_table(result["ablations_v3"], True, V3, "SOTA v3")
    md += [""]
    md += md_arm_table(result["sensitivity_v3"], True, V3, "SOTA v3")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v19", type=Path, required=True, help="vehicle19 ablation run directory")
    ap.add_argument("--hft", type=Path, nargs="+", required=True)
    ap.add_argument("--tgar", type=Path, required=True)
    ap.add_argument("--gnn", type=Path, nargs="*", default=[])
    ap.add_argument("--o-fill", type=Path, required=True)
    ap.add_argument("--v20", type=Path, help="vehicle20 run directory")
    ap.add_argument("--v19-seeds", type=Path, help="vehicle19 tgar-seeds run directory")
    ap.add_argument("--tgar-sets", type=Path, nargs="*", default=[])
    ap.add_argument("--write-json", type=Path)
    ap.add_argument("--write-md", type=Path)
    args = ap.parse_args()
    for p in (args.write_json, args.write_md):
        if p and p.exists():
            raise SystemExit(f"{p} exists")
    if args.tgar_sets and not (args.v20 and args.v19_seeds):
        raise SystemExit("--tgar-sets needs --v20 and --v19-seeds")
    episodes, v19_meta, v19_files = load_vehicle19(args.v19)
    v20_meta = join_vehicle20(episodes, args.v20, v19_files) if args.v20 else None
    for p in args.hft:
        join(episodes, cells_of(p), p.name, "HFT", 1234)
    tgar_cells = cells_of(args.tgar)
    rescored = {"TGAR": rescore(args.tgar, tgar_cells)}
    join(episodes, tgar_cells, args.tgar.name, "TGAR", 1234)
    for p in args.gnn:
        cells = cells_of(p)
        net = "GCN" if any("GCN_last" in c["arms"] for c in cells) else "GAT"
        rescored[net] = rescore(p, cells)
        join(episodes, cells, p.name, net, 1234)
    o = o_values(args.o_fill)
    for (t, rs, s), arms in episodes.items():
        if (t, s) in o:
            arms["O"] = o[(t, s)]
    cells = cell_means(episodes)
    checks, wins = method_checks(cells, episodes)
    result = {"registration_sha256": REGISTRATION_SHA256, "main": MAIN, "methods": dict(METHODS),
              "vehicle19": v19_meta, "vehicle20_s1234": v20_meta, "rescored_arm_episodes": rescored,
              "checks": checks, "episode_wins_B_plus": wins, "arms": arm_rows(cells, REPORT_ROWS, B_PLUS, MAIN),
              "ablations_v3": arm_rows(cells, V3_ABLATIONS, B_PLUS, V3),
              "sensitivity_v3": arm_rows(cells, V3_SENSITIVITY, B_PLUS, V3)}
    if args.v20:
        result["ablations_v4"] = arm_rows(cells, V4_ABLATIONS, B_PLUS, MAIN)
        result["sensitivity_v4"] = arm_rows(cells, V4_SENSITIVITY, B_PLUS, MAIN)
    if args.v20:                                        # both seed sets reported; one not given is marked NOT_GIVEN
        sets = {str(b): {"state": "NOT_GIVEN"} for b in SEED_BASES}
        for p in args.tgar_sets:
            base = int(p.stem.rsplit("_s", 1)[1])
            if str(base) not in sets or sets[str(base)]["state"] != "NOT_GIVEN":
                raise SystemExit(f"{p.name}: seed base {base} is not one of {SEED_BASES}, or given twice")
            sets[str(base)] = seed_set(episodes, p, base, args.v20, args.v19_seeds, rescored)
        result["tgar_seed_sets"] = sets
    if args.write_json:
        args.write_json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    text = markdown(result)
    if args.write_md:
        args.write_md.write_text(text, encoding="utf-8", newline="\n")
    enc = sys.stdout.encoding or "utf-8"                # a GBK console cannot print "−"
    print(text.encode(enc, errors="replace").decode(enc))
    print("re-scored:", rescored)


if __name__ == "__main__":
    main()
