"""The TGAR native-reproduction criterion (tgar_native_criterion.txt, fixed before evaluation), computed from the
native run records (run_native_tgar.py output) and the official table.

  python scripts/tgar/analyze_native_tgar.py <dir with native_<run>_e<epochs>.json> [--write <out.json>]

Primary: alignment H_shift (column T = run T+1), 2000 epochs; accepted if the mean |ours - official| Macro-F1
over the seven columns 2021Q1-2022Q3 is <= 0.03 and no column differs by more than 0.06. The other three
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
REGISTRATION = HERE.parents[1] / "reports" / "registration_evidence" / "tgar_native_criterion.txt"
REGISTRATION_SHA256 = "e396309b47a0d5d1af34ed1bc07a7124691b6d7106f12a569e4ddd97e63b6e7b"
COLUMNS = ("2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1", "2022Q2", "2022Q3")
REGISTERED = {"macro_f1": (0.5374, 0.5656, 0.6414, 0.6389, 0.6378, 0.7193, 0.5145),
              "acc": (0.6581, 0.7296, 0.8059, 0.8221, 0.8298, 0.8531, 0.5880)}
"""The official TGAR values quoted in the criterion text (checked against the markdown table)."""
ALIGNMENTS = {"H_shift": 1, "H_code": 0}
BUDGETS = (2000, 1000)
MEAN_LIMIT, MAX_LIMIT = 0.03, 0.06


def official_row() -> dict[str, dict[str, float]]:
    """The TGAR rows of the Accuracy and Macro-F1 tables of further_results.md."""
    lines = OFFICIAL_MD.read_text(encoding="utf-8").splitlines()
    out, header, table = {}, None, None
    for line in lines:
        if line.startswith("#####") or line.startswith("**"):      # "**Accuracy**", "##### Macro $F_1$"
            table = "acc" if "Accuracy" in line else "macro_f1" if "Macro" in line else None
            header = None
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if table and cells and cells[0] == "Method":
            header = cells[1:]
        elif table and header and cells and cells[0] == "TGAR" and table not in out:
            out[table] = dict(zip(header, (float(v) for v in cells[1:])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()
    if hashlib.sha256(REGISTRATION.read_bytes()).hexdigest() != REGISTRATION_SHA256:
        raise SystemExit("the criterion text is not the one this script implements")
    official = official_row()
    for metric, values in REGISTERED.items():
        if tuple(official[metric][c] for c in COLUMNS) != values:
            raise SystemExit(f"the markdown table's TGAR {metric} row differs from the criterion text")
    ours = {}
    for path in sorted(args.runs.glob("native_*_e*.json")):
        if path.name.endswith(".failed.json"):
            continue                                    # a failed run stays missing
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("net", "TGAR") != "TGAR":
            continue                                    # GCN / GAT records are analyze_native_gnn.py's
        ours[(rec["run"], rec["epochs"])] = rec
    result = {"registration_sha256": REGISTRATION_SHA256, "combinations": {}}
    for name, lag in ALIGNMENTS.items():
        for budget in BUDGETS:
            rows, missing = [], []
            for col in COLUMNS:
                run = shift(col, lag)
                rec = ours.get((run, budget))
                if rec is None:
                    missing.append(run)
                    continue
                rows.append({"column": col, "run": run, "ours_f1": rec["macro_f1"], "official_f1": official["macro_f1"][col],
                             "ours_acc": rec["acc"], "official_acc": official["acc"][col]})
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
    for key, combo in result["combinations"].items():
        if combo["missing_runs"]:
            print(key, "missing runs:", combo["missing_runs"])
            continue
        print(f"{key}: F1 mean|d| {combo['f1_mean_abs_diff']:.4f} max {combo['f1_max_abs_diff']:.4f} "
              f"signed {combo['f1_mean_signed_diff']:+.4f} | Acc mean|d| {combo['acc_mean_abs_diff']:.4f} "
              f"max {combo['acc_max_abs_diff']:.4f} | meets {combo['meets_thresholds']}")
        for r in combo["rows"]:
            print(f"   {r['column']} <- run {r['run']}: F1 {r['ours_f1']:.4f} vs {r['official_f1']:.4f}   "
                  f"Acc {r['ours_acc']:.4f} vs {r['official_acc']:.4f}")
    print("ACCEPTED (primary H_shift, 2000 epochs):", result["ACCEPTED"])
    if args.write:
        if args.write.exists():
            raise SystemExit(f"{args.write} exists")
        args.write.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
