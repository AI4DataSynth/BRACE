"""The native-reproduction criterion for GCN and GAT (fixed before evaluation; the same criterion as TGAR's),
computed from the native run records (run_native_tgar.py --net GCN / GAT output) and the official table.

  python scripts/tgar/analyze_native_gnn.py <dir with native_<net>_<run>_e<epochs>.json> [--write <out.json>]

Per net. Primary: alignment H_shift (column T = run T+1), 2000 epochs; accepted if the mean |ours - official|
Macro-F1 over the seven columns 2021Q1-2022Q3 is <= 0.03 and no column differs by more than 0.06. The other three
(alignment, budget) combinations and the accuracy statistics are findings only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tgar_data import shift  # noqa: E402

OFFICIAL_MD = HERE.parents[1] / "runs" / "public_checkpoint_reuse_20260920" / "official_further_results.md"
OFFICIAL_SHA256 = "6a086bd145ee27c8df5b56cf22d0ea01188942a3a7ad667a9180c6e391ceb22f"
REGISTRATION = HERE.parents[1] / "reports" / "registration_evidence" / "sota_v3_strength_plan.txt"
REGISTRATION_SHA256 = "a255800375de282db095c336bad3ceec4a731e89af5665ea8bfb0433773697da"
COLUMNS = ("2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1", "2022Q2", "2022Q3")
REGISTERED = {
    "GCN": {"macro_f1": (0.4275, 0.4896, 0.5194, 0.5274, 0.5496, 0.5617, 0.4166),
            "acc": (0.5462, 0.6409, 0.6840, 0.6922, 0.7023, 0.7256, 0.5202)},
    "GAT": {"macro_f1": (0.4682, 0.5134, 0.5739, 0.5929, 0.6113, 0.6122, 0.4520),
            "acc": (0.5789, 0.6610, 0.7456, 0.7707, 0.7720, 0.7946, 0.5128)},
}
"""The official values quoted in the criterion text (checked against the markdown table)."""
ALIGNMENTS = {"H_shift": 1, "H_code": 0}
BUDGETS = (2000, 1000)
MEAN_LIMIT, MAX_LIMIT = 0.03, 0.06


def official_rows(net: str) -> dict[str, dict[str, float]]:
    """The `net` rows of the Accuracy and Macro-F1 tables of further_results.md."""
    lines = OFFICIAL_MD.read_text(encoding="utf-8").splitlines()
    out, header, table = {}, None, None
    for line in lines:
        if line.startswith("#####") or line.startswith("**"):      # "**Accuracy**", "##### Macro $F_1$"
            table = "acc" if "Accuracy" in line else "macro_f1" if "Macro" in line else None
            header = None
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if table and cells and cells[0] == "Method":
            header = cells[1:]
        elif table and header and cells and cells[0] == net and table not in out:
            out[table] = dict(zip(header, (float(v) for v in cells[1:])))
    return out


def analyse(net: str, runs: Path) -> dict:
    official = official_rows(net)
    for metric, values in REGISTERED[net].items():
        if tuple(official[metric][c] for c in COLUMNS) != values:
            raise SystemExit(f"the markdown table's {net} {metric} row differs from the criterion text")
    ours, failed = {}, []
    for path in sorted(runs.glob(f"native_{net}_*_e*.json")):
        if path.name.endswith(".failed.json"):
            failed.append(path.name)
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("net") != net:
            raise SystemExit(f"{path.name} is not a {net} record")
        ours[(rec["run"], rec["epochs"])] = rec
    result = {"net": net, "failed_records": failed, "combinations": {}}
    for name, lag in ALIGNMENTS.items():
        for budget in BUDGETS:
            rows, missing = [], []
            for col in COLUMNS:
                run = shift(col, lag)
                rec = ours.get((run, budget))
                if rec is None:
                    missing.append(run)
                    continue
                rows.append({"column": col, "run": run, "ours_f1": rec["macro_f1"],
                             "official_f1": official["macro_f1"][col], "ours_acc": rec["acc"],
                             "official_acc": official["acc"][col]})
            combo = {"rows": rows, "missing_runs": missing}
            if not missing:
                for m in ("f1", "acc"):
                    diffs = [r[f"ours_{m}"] - r[f"official_{m}"] for r in rows]
                    combo[f"{m}_mean_abs_diff"] = sum(abs(d) for d in diffs) / len(diffs)
                    combo[f"{m}_max_abs_diff"] = max(abs(d) for d in diffs)
                    combo[f"{m}_mean_signed_diff"] = sum(diffs) / len(diffs)
                combo["meets_thresholds"] = (combo["f1_mean_abs_diff"] <= MEAN_LIMIT
                                             and combo["f1_max_abs_diff"] <= MAX_LIMIT)
            result["combinations"][f"{name}_e{budget}"] = combo
    primary = result["combinations"]["H_shift_e2000"]
    result["ACCEPTED"] = bool(primary.get("meets_thresholds", False)) and not primary["missing_runs"]
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()
    if hashlib.sha256(REGISTRATION.read_bytes()).hexdigest() != REGISTRATION_SHA256:
        raise SystemExit("the criterion text is not the one this script implements")
    if hashlib.sha256(OFFICIAL_MD.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        raise SystemExit("the official table is not the copy the criterion text names")
    out = {"registration_sha256": REGISTRATION_SHA256, "official_sha256": OFFICIAL_SHA256, "nets": {}}
    for net in REGISTERED:
        result = analyse(net, args.runs)
        out["nets"][net] = result
        for key, combo in result["combinations"].items():
            if combo["missing_runs"]:
                print(net, key, "missing runs:", combo["missing_runs"])
                continue
            print(f"{net} {key}: F1 mean|d| {combo['f1_mean_abs_diff']:.4f} max {combo['f1_max_abs_diff']:.4f} "
                  f"signed {combo['f1_mean_signed_diff']:+.4f} | Acc mean|d| {combo['acc_mean_abs_diff']:.4f} "
                  f"max {combo['acc_max_abs_diff']:.4f} | meets {combo['meets_thresholds']}")
            for r in combo["rows"]:
                print(f"   {r['column']} <- run {r['run']}: F1 {r['ours_f1']:.4f} vs {r['official_f1']:.4f}   "
                      f"Acc {r['ours_acc']:.4f} vs {r['official_acc']:.4f}")
        print(f"{net} ACCEPTED (primary H_shift, 2000 epochs):", result["ACCEPTED"])
    if args.write:
        if args.write.exists():
            raise SystemExit(f"{args.write} exists")
        args.write.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
