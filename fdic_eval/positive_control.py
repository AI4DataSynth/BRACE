"""fdic_eval/positive_control.py: the arms and analysis layers against the development panel's recorded values.

    python fdic_eval/positive_control.py <out>/arms_dev.json --write <out>/positive_control_dev.json [--skip-c]

The arms file is arms.py on runmap_dev.json: brace in mode run on the frozen development run (BRACE_DEV_RUN), the stand-ins
brace_x25 (X25's certified weights) and brace_em (X23's EM weights) as report arms.
A. Every episode's Macro-F1 of the 87 base arms and of the 56 development names of the 33 matched arms equals (==)
   the development comparison dict (explore_x14_stack_hs.comparison + explore_x17_loyo.load_sources(["hs1",
   "hs1_hs2"]), assembled as reports/migration/analyze_brace_frozen_dev.py does); accuracy too where the development
   sources keep it (x13, a1g, x15, x16, x20, x23); the names and the base order are the development ones. The brace
   stand-ins equal X25's certified-weight arm and X23's EM arm (x25_arms.pkl / x23_arms.pkl), Macro-F1 and accuracy.
B. analyze_fdic's reading of the X25 stand-in equals analyze_step4a.criterion on the development dict with X25's
   values (every field), and X25's recorded rounded readings (EXPECTED_B); the X23 stand-in reproduces X17_local.json's
   pick_readings and pick_sign_test exactly (X17's pick is X23's arm); the verdict layer (analyze_fdic.analyze) on X25
   gives branch A, primary and secondary True (X17: X25 holds every year on both sets).
C. analyze_fdic.bootstrap with bootstrap_strength's methods (v4, v3, v2) against B+ reproduces the recorded
   BOOTSTRAP_RECORD (every number ==), twice, bit-identical.
D. brace itself (mode run) against its development reading BRACE_FROZEN_DEV.json (sha256 pinned) and the run's own record
   and arrays: every episode's Macro-F1, accuracy, prediction and prediction hash; the readings against base and
   base + matched (X17.short, every cell's d rounded as there and its strongest arm, and unrounded against
   analyze_step4a.criterion on the development dict with the run's values); the sign test; the yearly means (summed
   as run_brace sums them); the differences from X25's and X23's arms; the verdict layer: primary = the reading's gate 2
   (base HOLDS every year) is True, secondary = its gate 3 (base + matched mean d > 0 every year) is True, branch A.

The development functions are only read: explore_x2_local.comparison_ep writes its cache when it is missing, so the
cache must exist before the call; every file under reports/ and runs/ is snapshotted (size, mtime) before and after
and must be unchanged.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import fdic_common as C
import analyze_fdic as AF
from fdic_common import A, AV, S, X14, X17, bsr

PART_C = C.ROOT / "runs" / "step4c_20260925_084800"
MIG = C.ROOT / "reports" / "migration"
EP_CACHE = MIG / "x2_comparison_ep.pkl"
X17_LOCAL = MIG / "X17_local.json"
X25_PKL, X25_ARM = MIG / "x25_arms.pkl", "G8SWbothcert+BCTS+Wopt10"
X23_PKL, X23_ARM = MIG / "x23_arms.pkl", "G8SWboth+BCTS+Wopt10"
BOOTSTRAP_RECORD = C.ROOT / "reports" / "strength" / "bootstrap_v4_Bplus_20260924_1324.json"
BOOTSTRAP_METHODS = {"SOTA v4": "v4", "SOTA v3": "v3", "SOTA v2": "v2"}
STAND_INS = (("brace_x25", X25_PKL, X25_ARM, "X25"), ("brace_em", X23_PKL, X23_ARM, "X23"))
BRACE_DEV_RUN = C.ROOT / "runs" / "brace_dev_20260925_170858" / "out"
BRACE_FROZEN_DEV = MIG / "BRACE_FROZEN_DEV.json"
BRACE_FROZEN_DEV_SHA256 = "9647560293e36c454b8ead870551fbb6a2afa0c71c5f3c0b4ad0df32f93503fb"
EXPECTED_B = {                     # X25's recorded readings: mean d rounded to 4 places (cells d > 0)
    "base": {"2019": (0.0073, 8), "2020": (0.0069, 9), "2021": (0.0072, 9), "2022": (0.0064, 8)},
    "base+matched": {"2019": (0.0022, 7), "2020": (0.0038, 8), "2021": (0.0070, 9), "2022": (0.0032, 8)},
}


def snapshot() -> dict[str, tuple[int, int]]:
    out = {}
    for sub in ("reports", "runs"):
        for p in (C.ROOT / sub).rglob("*"):
            if p.is_file():
                st = p.stat()
                out[p.relative_to(C.ROOT).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


def development() -> dict:
    """The development comparison dict and sets, exactly as analyze_brace_frozen_dev.py forms them."""
    if not EP_CACHE.exists():
        raise SystemExit(f"{EP_CACHE}: missing; explore_x2_local.comparison_ep would write it (refused)")
    captured = []
    real = S.recompute

    def recompute(*args, **kwargs):                  # the same call, its (Macro-F1, accuracy) kept for part C
        result = real(*args, **kwargs)
        captured.append(result[0])
        return result
    with C.patched(S, "recompute", recompute):
        ep, full_set, part_c_arms = X14.comparison(PART_C)
    if len(captured) != 1:
        raise SystemExit("explore_x14_stack_hs.comparison did not call analyze_step4c.recompute once")
    sources = X17.load_sources(["hs1", "hs1_hs2"])
    for prefix, src in sources.items():
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: X14.u_star(sources["x13"], st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    base = full_set + part_c_arms + hs_u + tuple(f"a1g:{a}" for a in sorted(sources["a1g"]))
    matched = set()
    for prefix, src in sources.items():
        if prefix in ("x13", "a1g"):
            continue
        for name in src:
            stack, dec = name.split("+")[0], name.rsplit("+", 1)[1]
            if dec == "Wopt10" and stack not in X17.N_COMPONENTS:
                matched.add(f"{prefix}:{name}")
    return {"ep": ep, "base": base, "matched": tuple(sorted(matched)), "sources": sources,
            "part_c": {a: captured[0][a] for a in part_c_arms}}


def source_value(dev: dict, dev_name: str, key: tuple):
    """(Macro-F1, accuracy) of a development name from a source pickle or part C's recompute, else None."""
    if dev_name in dev["part_c"]:
        return dev["part_c"][dev_name][key]
    prefix, _, name = dev_name.partition(":")
    src = dev["sources"].get(prefix)
    if src is None or name not in src:
        return None
    return src[name][key]


# ------------------------------------------------------------------------------------------------ A
def check_a(arms: AF.Arms, dev: dict) -> dict:
    ep, base, matched = dev["ep"], dev["base"], dev["matched"]
    out: dict = {"episodes": len(arms.keys)}
    if len(ep) != 144 or sorted(ep) != sorted(arms.keys):
        raise SystemExit("the development dict's episodes are not the arms' 144")
    gaps = {"declared_missing": arms.rec.get("declared_missing", {}), "not_computed": arms.rec["not_computed"],
            "incomplete_arms": arms.rec["incomplete_arms"],
            "predictions_unusable": arms.rec.get("predictions_unusable", {})}
    if any(gaps.values()) or arms.rec["graph_free_only"]:
        raise SystemExit(f"the positive control reads the complete development run: {gaps}")
    out["run_complete"] = True
    out["base_names_equal_in_order"] = list(base) == arms.sets["base"]
    out["base_arms"], out["matched_names"] = len(base), len(matched)
    counts = {"base_mf1": [0, 0, 0.0], "matched_mf1": [0, 0, 0.0], "acc_from_sources": [0, 0, 0.0],
              "stand_in_mf1_acc": [0, 0, 0.0]}
    bad: list = []

    def tally(what: str, mine, ref, where) -> None:
        """One comparison: equal (==) or not, and the largest absolute difference so far."""
        mine, ref = np.atleast_1d(np.asarray(mine, np.float64)), np.atleast_1d(np.asarray(ref, np.float64))
        ok = bool(np.array_equal(mine, ref))
        counts[what][0] += 1
        counts[what][1] += ok
        counts[what][2] = max(counts[what][2], float(np.abs(mine - ref).max()))
        if not ok and len(bad) < 30:
            bad.append([what, *where, mine.tolist(), ref.tolist()])
    for name in base:
        for k in arms.keys:
            tally("base_mf1", arms.mf1[name][k], ep[k][name], (name, C.ep_key(*k)))
            ref = source_value(dev, name, k)
            if ref is not None:
                tally("acc_from_sources", arms.acc[name][k], ref[1], (name, C.ep_key(*k), "acc"))
    covered = set()
    registry = arms.rec["arms"]
    mine = arms.sets["matched"]
    for name in mine:
        for dev_name in registry[name]["development_names"]:
            covered.add(dev_name)
            for k in arms.keys:
                tally("matched_mf1", arms.mf1[name][k], ep[k][dev_name], (name, dev_name, C.ep_key(*k)))
                ref = source_value(dev, dev_name, k)
                if ref is not None:
                    tally("acc_from_sources", arms.acc[name][k], ref[1], (dev_name, C.ep_key(*k), "acc"))
    out["matched_distinct_arms"] = len(mine)
    out["matched_names_covered_equal_to_development"] = covered == set(matched)
    for label, pkl, arm, ref_name in STAND_INS:
        ref = pickle.loads(pkl.read_bytes())["arms"][arm]
        for k in arms.keys:
            tally("stand_in_mf1_acc", (arms.mf1[label][k], arms.acc[label][k]), tuple(ref[k]),
                  (label, ref_name, C.ep_key(*k)))
    out["compared_equal"] = {k: {"compared": v[0], "equal": v[1], "max_abs_diff": v[2]} for k, v in counts.items()}
    out["first_differences"] = bad
    out["passed"] = (out["base_names_equal_in_order"] and out["matched_names_covered_equal_to_development"]
                     and all(v[0] == v[1] and v[0] > 0 for v in counts.values()))
    return out


# ------------------------------------------------------------------------------------------------ B
def dev_reading(dev: dict, values: dict, members: tuple) -> dict:
    """analyze_step4a.criterion on the development dict with a stand-in's per-episode values as the candidate."""
    ep = {k: {**{a: row[a] for a in members}, "cand": values[k][0]} for k, row in dev["ep"].items()}
    return A.criterion(AV.as_main(ep, "cand"), members)


def check_b(arms: AF.Arms, dev: dict) -> dict:
    years = [str(y) for y in arms.years]
    x17 = json.loads(X17_LOCAL.read_text(encoding="utf-8"))
    sets = {"base": list(dev["base"]), "base+matched": list(dev["base"]) + list(dev["matched"])}
    mine_sets = {"base": arms.sets["base"], "base+matched": arms.sets["base"] + arms.sets["matched"]}
    out: dict = {"x17_pick": x17["pick"]}
    ok = True
    registry = arms.rec["arms"]

    def same_arm(mine_name: str, dev_name: str) -> bool:
        """A cell's strongest arm: the same name, or a development name of the same matched arm."""
        return mine_name == dev_name or dev_name in registry[mine_name].get("development_names", [])
    for label, pkl, arm, _ in STAND_INS:
        values = pickle.loads(pkl.read_bytes())["arms"][arm]
        row: dict = {}
        for set_label in sets:
            mine = AF.reading(arms, label, mine_sets[set_label], arms.years)
            ref = dev_reading(dev, values, tuple(sets[set_label]))
            fields = ("state", "mean_d", "cells_positive", "min_d")
            same = [all(mine[y][f] == ref[y][f] for f in fields)
                    and mine[y]["strongest_by_cell"].keys() == ref[y]["strongest_by_cell"].keys()
                    and all(same_arm(mine[y]["strongest_by_cell"][c], ref[y]["strongest_by_cell"][c])
                            for c in ref[y]["strongest_by_cell"]) for y in years]
            compared = {f"{y}": {"mine": [mine[y]["state"], mine[y]["mean_d"], mine[y]["cells_positive"],
                                          mine[y]["min_d"]],
                                 "development_criterion": [ref[y]["state"], ref[y]["mean_d"], ref[y]["cells_positive"],
                                                           ref[y]["min_d"]],
                                 "strongest_by_cell": {c: [mine[y]["strongest_by_cell"][c], v]
                                                       for c, v in ref[y]["strongest_by_cell"].items()},
                                 "equal_every_field": s} for y, s in zip(years, same)}
            ok &= all(same)
            entry = {"vs_development_criterion": compared,
                     "short": {y: mine[y]["short"] for y in years}}
            if label == "brace_x25":
                exp = EXPECTED_B[set_label]
                entry["task_readings"] = {y: {"expected": list(exp[y]), "mine": [round(mine[y]["mean_d"], 4),
                                                                                mine[y]["cells_positive"]]}
                                          for y in years}
                eq = [(round(mine[y]["mean_d"], 4), mine[y]["cells_positive"]) == exp[y] for y in years]
                entry["task_readings_equal"] = sum(eq)
                ok &= all(eq)
            else:
                key = {"base": "base", "base+matched": "base+matched"}[set_label]
                eq = [mine[y]["short"] == x17["pick_readings"][y][key] for y in years]
                entry["x17_pick_readings_equal"] = sum(eq)
                ok &= all(eq)
            row[set_label] = entry
        tests = AF.sign_tests(arms, label, arms.sets["base"], arms.years)
        dev_ep = {k: {**{a: r[a] for a in dev["base"]}, label: values[k][0]} for k, r in dev["ep"].items()}
        dev_tests = X17.sign_test(dev_ep, label, dev["base"])
        same = [tests[y]["x17_sign_test"] == dev_tests[y] for y in years]
        row["sign_test"] = {y: tests[y]["x17_sign_test"] for y in years}
        row["sign_test_equal_to_development_dict"] = sum(same)
        ok &= all(same)
        if label == "brace_em":
            eq = [tests[y]["x17_sign_test"] == x17["pick_sign_test"][y] for y in years]
            row["x17_pick_sign_test_equal"] = sum(eq)
            ok &= all(eq)
        else:
            row["differences_from_x17_pick_sign_test"] = {
                y: {f: [tests[y]["x17_sign_test"][f], x17["pick_sign_test"][y][f]] for f in x17["pick_sign_test"][y]
                    if tests[y]["x17_sign_test"][f] != x17["pick_sign_test"][y][f]} for y in years}
        out[label] = row
    full = AF.analyze(arms, "brace_x25", resamples=None)          # X17: X25 holds every year on both sets
    out["analyze_branch_x25"] = full["branch"]
    out["analyze_primary_x25"] = full["primary_base_superior_every_year"]
    out["analyze_secondary_x25"] = full["secondary_base+matched_mean_d_positive_every_year"]
    ok &= (full["branch"], full["primary_base_superior_every_year"],
           full["secondary_base+matched_mean_d_positive_every_year"]) == ("A", True, True)
    out["passed"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ D
def check_d(arms: AF.Arms, dev: dict) -> dict:
    """brace (mode run on the frozen development run) against BRACE_FROZEN_DEV.json and the run's own record and arrays."""
    if C.sha256_file(BRACE_FROZEN_DEV) != BRACE_FROZEN_DEV_SHA256:
        raise SystemExit(f"{BRACE_FROZEN_DEV}: not the pinned reading")
    ref = json.loads(BRACE_FROZEN_DEV.read_text(encoding="utf-8"))
    run = arms.rec["run_map"]["content"]["brace"]
    if run["mode"] != "run" or C.resolve(run["dir"]).resolve() != BRACE_DEV_RUN.resolve():
        raise SystemExit(f"the arms' brace is not the frozen development run {BRACE_DEV_RUN}")
    rec_path = BRACE_DEV_RUN / "brace_frozen.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    read = arms.rec["inputs_sha256"].get(C.Inputs.name(rec_path))
    if read != C.sha256_file(rec_path) or rec["arrays_sha256"] != ref["run_record"]["arrays_sha256"]:
        raise SystemExit("the arms read another brace record than the one BRACE_FROZEN_DEV.json read")
    years = [str(y) for y in arms.years]
    out: dict = {"reading": BRACE_FROZEN_DEV.relative_to(C.ROOT).as_posix(), "reading_sha256": BRACE_FROZEN_DEV_SHA256,
                 "run": BRACE_DEV_RUN.relative_to(C.ROOT).as_posix(), "record_sha256": read}
    ok = True
    # every episode: Macro-F1, accuracy, prediction and its hash against the run's record and arrays
    diffs = {"mf1": 0.0, "acc": 0.0}
    equal = {"mf1": 0, "acc": 0, "pred": 0, "pred_sha256": 0}
    with np.load(BRACE_DEV_RUN / "brace_frozen_arrays.npz") as z:
        for k in arms.keys:
            e = rec["episodes"][C.ep_key(*k)]
            for f, mine in (("mf1", arms.mf1["brace"][k]), ("acc", arms.acc["brace"][k])):
                diffs[f] = max(diffs[f], abs(mine - e[f]))
                equal[f] += mine == e[f]
            pred = arms.pred("brace", *k)
            equal["pred"] += bool(np.array_equal(pred, z[f"pred__{C.ep_key(*k)}"]))
            equal["pred_sha256"] += C.pred_sha256(pred) == e["pred_sha256"]
    n = len(arms.keys)
    out["episodes"] = {"compared": n, "equal": equal, "max_abs_diff": diffs}
    ok &= n == 144 and all(v == n for v in equal.values())
    # the readings: X17.short, the cells (d rounded as the producer rounds it, strongest arm), unrounded criterion
    registry = arms.rec["arms"]
    dev_sets = {"base": tuple(dev["base"]), "base+matched": tuple(dev["base"]) + tuple(dev["matched"])}
    mine_sets = {"base": arms.sets["base"], "base+matched": arms.sets["base"] + arms.sets["matched"]}
    values = {(t, int(rs), int(s)): (e["mf1"], e["acc"])
              for t, rs, s, e in ((*key.split("__"), e) for key, e in rec["episodes"].items())}
    for label in dev_sets:
        mine = AF.reading(arms, "brace", mine_sets[label], arms.years)
        crit = dev_reading(dev, values, dev_sets[label])
        entry: dict = {"short_equal": {}, "unrounded_equal": {}, "cells": {}}
        for y in years:
            short_ref = ref[f"vs_{label}"][y]
            entry["short_equal"][y] = [mine[y]["short"], short_ref, mine[y]["short"] == short_ref]
            fields = ("state", "mean_d", "cells_positive", "min_d")
            entry["unrounded_equal"][y] = all(mine[y][f] == crit[y][f] for f in fields)
            cells = {"d_rounded_equal": 0, "strongest_same_arm": 0, "strongest_tied": [], "differs": []}
            ep_y = arms.ep(mine_sets[label] + ["brace"], [int(y)])
            for c, (d_ref, strongest_ref) in ref["cells"][label][y].items():
                d_mine, s_mine = mine[y]["d_by_cell"][c], mine[y]["strongest_by_cell"][c]
                cells["d_rounded_equal"] += round(d_mine, 4) == d_ref
                if s_mine == strongest_ref or strongest_ref in registry[s_mine].get("development_names", []):
                    cells["strongest_same_arm"] += 1
                else:
                    rs, s = (int(x) for x in c.split("/"))
                    theirs = [a for a in mine_sets[label]
                              if a == strongest_ref or strongest_ref in registry[a].get("development_names", [])]
                    tie = bool(theirs) and A.cell_means(ep_y, theirs[0], int(y))[(rs, s)] == \
                        A.cell_means(ep_y, s_mine, int(y))[(rs, s)]
                    (cells["strongest_tied"] if tie else cells["differs"]).append([c, s_mine, strongest_ref])
            entry["cells"][y] = cells
            ok &= entry["short_equal"][y][2] and entry["unrounded_equal"][y] and cells["d_rounded_equal"] == 9 \
                and not cells["differs"] and cells["strongest_same_arm"] + len(cells["strongest_tied"]) == 9
        out[label] = entry
    # the sign test against the strongest base arm
    tests = AF.sign_tests(arms, "brace", arms.sets["base"], arms.years)
    out["sign_test_equal"] = {y: tests[y]["x17_sign_test"] == ref["sign_test"][y] for y in years}
    ok &= all(out["sign_test_equal"].values())
    # the yearly means, summed left to right over the record's (sorted) episode keys as run_brace sums them
    yearly = {}
    for y in years:
        ks = sorted(C.ep_key(*k) for k in arms.keys if k[0].startswith(y))
        f1 = acc = 0.0
        for key in ks:
            t, rs, s = key.split("__")
            f1 += arms.mf1["brace"][(t, int(rs), int(s))]
            acc += arms.acc["brace"][(t, int(rs), int(s))]
        mine_y = {"episodes": len(ks), "mf1": f1 / len(ks), "acc": acc / len(ks)}
        rows = AF.yearly_rows(arms, ["brace"], [int(y)])["brace"][y]
        yearly[y] = {"equal": mine_y == ref["yearly"][y],
                     "analysis_mean_max_abs_diff": max(abs(rows["mf1"] - ref["yearly"][y]["mf1"]),
                                                       abs(rows["acc"] - ref["yearly"][y]["acc"]))}
    out["yearly"] = yearly
    ok &= all(v["equal"] for v in yearly.values())
    # brace minus the stand-ins, in the record's episode order (as analyze_brace_frozen_dev.py computes them)
    for label, stand_in in (("x25", "brace_x25"), ("x23", "brace_em")):
        d = []
        for key in rec["episodes"]:
            t, rs, s = key.split("__")
            k3 = (t, int(rs), int(s))
            d.append(arms.mf1["brace"][k3] - arms.mf1[stand_in][k3])
        mine_d = {"episodes_changed": int(sum(x != 0.0 for x in d)), "max_abs": float(np.abs(d).max()),
                  "mean": float(np.mean(d))}
        out[f"diff_vs_{label}"] = {"mine": mine_d, "recorded": ref[f"diff_vs_{label}"],
                                   "equal": mine_d == ref[f"diff_vs_{label}"]}
        ok &= out[f"diff_vs_{label}"]["equal"]
    # the verdict layer: the reading's gates 2 and 3 are the primary and the secondary test here, so branch A
    full = AF.analyze(arms, "brace", resamples=None)
    out["verdict"] = {"branch": full["branch"], "primary": full["primary_base_superior_every_year"],
                      "secondary": full["secondary_base+matched_mean_d_positive_every_year"],
                      "gate2_vs_base_holds_every_year": ref["gate2_vs_base_holds_every_year"],
                      "gate3_vs_matched_mean_positive_every_year": ref["gate3_vs_matched_mean_positive_every_year"]}
    ok &= full["primary_base_superior_every_year"] is ref["gate2_vs_base_holds_every_year"] is True and \
        full["secondary_base+matched_mean_d_positive_every_year"] is \
        ref["gate3_vs_matched_mean_positive_every_year"] is True and full["branch"] == "A"
    out["fallback_episodes"] = rec["fallback_episodes"]
    out["passed"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ C
def check_c(arms: AF.Arms) -> dict:
    rec = json.loads(BOOTSTRAP_RECORD.read_text(encoding="utf-8"))
    sets = {"B_plus": list(bsr.B_PLUS)}
    runs = [AF.bootstrap(arms, BOOTSTRAP_METHODS, sets, arms.years, rec["resamples"], rec["seed"])
            for _ in range(2)]
    fields = ("mean_d", "cells_positive", "ci95", "share_d_positive", "share_criterion_holds")
    compared = equal = 0
    rows = {}
    for y, methods in rec["years"].items():
        for m, ref in methods.items():
            mine = runs[0]["years"][y][m]["B_plus"]
            for f in fields:
                compared += 1
                equal += mine[f] == ref[f]
            rows[f"{y} {m}"] = {"mine": {f: mine[f] for f in fields}, "recorded": {f: ref[f] for f in fields}}
    identical = runs[0]["years"] == runs[1]["years"]
    return {"record": BOOTSTRAP_RECORD.relative_to(C.ROOT).as_posix(), "record_sha256": C.sha256_file(BOOTSTRAP_RECORD),
            "dropped_hft_year_arm_in_record": rec["dropped_hft_year_arm"], "values_compared": compared,
            "values_equal": equal, "two_runs_bit_identical": identical,
            "checked_against_bootstrap_strength": runs[0]["checked_against_bootstrap_strength"],
            "rows_by_year": runs[0]["rows"], "left_out": runs[0]["left_out"], "seconds": [r["seconds"] for r in runs],
            "values": rows,
            "passed": compared == equal and compared > 0 and identical and not any(
                v for by_set in runs[0]["left_out"].values() for lo in by_set.values() for v in lo.values())}


def main(argv: list[str] | None = None) -> None:
    C.module_hashes()                   # the code as imported; the record's hashes are checked against it
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", type=Path)
    ap.add_argument("--write", type=Path, required=True)
    ap.add_argument("--skip-c", action="store_true")
    args = ap.parse_args(argv)
    if args.write.exists():
        raise SystemExit(f"{args.write} exists (a record is written once)")
    started = time.monotonic()
    before = snapshot()
    arms = AF.Arms(args.arms)
    dev = development()
    out = {"arms_file": {"path": str(args.arms), **arms.sha256}, "arms_spec_sha256": arms.spec_sha256,
           "A": check_a(arms, dev), "B": check_b(arms, dev), "D": check_d(arms, dev)}
    if not args.skip_c:
        out["C"] = check_c(arms)
    after = snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    out["files_under_reports_and_runs_changed"] = changed
    out["passed"] = all(out[k]["passed"] for k in ("A", "B", "C", "D") if k in out) and not changed
    out["modules_sha256"] = C.module_hashes()
    out["environment"] = C.environment()
    out["seconds"] = round(time.monotonic() - started, 1)
    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"A": {k: out["A"][k] for k in ("compared_equal", "base_names_equal_in_order",
                                                     "matched_names_covered_equal_to_development", "passed")},
                      "B": {"passed": out["B"]["passed"]},
                      "C": None if args.skip_c else {k: out["C"][k] for k in ("values_compared", "values_equal",
                                                                             "two_runs_bit_identical", "passed")},
                      "D": {k: out["D"][k] for k in ("episodes", "sign_test_equal", "yearly", "passed")},
                      "D_short": {label: {y: v[2] for y, v in out["D"][label]["short_equal"].items()}
                                  for label in ("base", "base+matched")},
                      "files_changed": changed, "passed": out["passed"]}, indent=1))


if __name__ == "__main__":
    main()
