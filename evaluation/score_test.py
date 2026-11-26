"""Registered 2023 test: the read-3 judgments on 2023 plus the BR row (BRACE and BRACE-2.6)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import score_read3 as R

RUN_YEARS = [2019, 2020, 2021, 2022, 2023]
REPORT_YEARS = [2023]


def load_brace26(directory, years):
    """BRACE-2.6 components and frozen stack; the stack is recomputed from its components."""
    comp = {}
    for year in years:
        for kind in ("cpu", "tabpfn"):
            with np.load(R.track(Path(directory) / f"{kind}_{year}_arrays.npz"), allow_pickle=False) as z:
                for key in z.files:
                    if key.startswith(("q__", "o__")):
                        comp[key] = z[key]
    preds = {}
    with np.load(R.track(Path(directory) / "brace_frozen_arrays.npz"), allow_pickle=False) as z:
        for t in R.quarters(years):
            for m, s in R.CELLS:
                pred = z[f"pred__{t}__{m}__{s}"]
                if pred.shape != R.rows(t, s)[1].shape or not np.isin(pred, np.arange(4)).all():
                    raise ValueError(f"invalid BRACE-2.6 prediction {t}/{m}/{s}")
                preds[(m, s, t)] = {"pred": pred}
    stacked, _ = R.stack_components(comp, years)
    mismatches = [f"{t}__{m}__{s}" for (m, s, t), value in stacked.items()
                  if not np.array_equal(value["pred"], preds[(m, s, t)]["pred"])]
    return preds, {"total": len(stacked), "equal": len(stacked) - len(mismatches), "mismatches": mismatches}


def matrix(diagnostics, targets):
    return np.array([[diagnostics[f"{t}|{m}|{s}"]["macro_f1"] for m, s in R.CELLS] for t in targets])


def br_rows(result, brace26, arm, mode, targets):
    brace = matrix(result["diagnostics"]["BRACE"], targets)
    b26_scores, b26_diagnostics = R.score_series(brace26, targets)
    rows = {}
    for e in (1, 4):
        stacked = matrix(result["diagnostics"][f"BRACE+{arm}:E{e}:{mode}"], targets)
        rows[str(e)] = {"conclusive": e == 4,
                        "BR": R.comparison(stacked, np.stack([brace, b26_scores]), targets),
                        "vs_BRACE": R.comparison(stacked, brace[None], targets),
                        "vs_BRACE-2.6": R.comparison(stacked, b26_scores[None], targets)}
    return rows, b26_scores, b26_diagnostics


def ledger_hours(ledger, job):
    entries = [json.loads(line) for line in R.track(ledger).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in entries if r.get("job") == job]
    if not rows:
        raise ValueError(f"ledger has no {job} entries")
    return {"gpu_hours": sum(r["gpu_seconds"] for r in rows if r.get("shared_gpu") is not True) / 3600, "entries": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winner", choices=("A", "B", "C"), required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--v3-mode", choices=("replace", "add"), required=True)
    parser.add_argument("--archive", type=Path, nargs="+", required=True)
    parser.add_argument("--brace-dir", type=Path, required=True, help="BRACE (brace) components covering 2019-2023")
    parser.add_argument("--brace-archive", type=Path, required=True)
    parser.add_argument("--brace26-dir", type=Path, required=True)
    parser.add_argument("--tabpfn25-dir", type=Path, required=True)
    parser.add_argument("--tabpfn26-dir", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint-checks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.arm not in (args.winner, f"{args.winner}-R", f"{args.winner}-RO"):
        parser.error("--arm must be --winner or its -R/-RO continuation")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    R.pilot.DATA = args.nodes
    targets = R.quarters(REPORT_YEARS)
    comp, refs, checks = R.load_references(args.brace_dir, args.tabpfn25_dir, args.tabpfn26_dir, args.brace_archive, RUN_YEARS)
    equivalent = R.verify_equivalence(comp, refs, RUN_YEARS)
    if equivalent["mismatches"]:
        raise ValueError(f"BRACE (brace) stack equivalence failed: {equivalent}")
    brace26, brace26_equivalence = load_brace26(args.brace26_dir, RUN_YEARS)
    if brace26_equivalence["mismatches"]:
        raise ValueError(f"BRACE-2.6 stack equivalence failed: {brace26_equivalence}")
    archive, archive_checks = R.load_archive(args.archive, args.winner, R.quarters(RUN_YEARS), arm=args.arm)
    result = {"reference_checks": checks, "stack_equivalence": equivalent, "brace26_stack_equivalence": brace26_equivalence,
              "report_years": REPORT_YEARS, "run_years": RUN_YEARS, "nodes": str(args.nodes), "archive_checks": archive_checks}
    result.update(R.score_all(archive, refs, comp, args.winner, REPORT_YEARS, RUN_YEARS, args.v3_mode, arm=args.arm))
    result["br"], b26_scores, result["diagnostics"]["BRACE-2.6"] = br_rows(
        result, {(m, s, t): brace26[(m, s, t)] for t in targets for m, s in R.CELLS}, args.arm, args.v3_mode, targets)
    result["annual"]["BRACE-2.6"] = R.summarize_series(b26_scores, targets)
    result["cost"] = R.cost_report(args.ledger, args.records, args.checkpoint_checks, args.winner, args.archive, arm=args.arm)
    result["cost"]["eval2023"] = ledger_hours(args.ledger, "eval2023")
    result["archive_check_failures"] = {k: v for k, v in archive_checks.items() if not all(v.values())}
    result["reference_decoder_mismatches"] = [k for k, ok in checks["decoder"].items() if not ok]
    result["checks_pass"] = not result["archive_check_failures"] and not result["reference_decoder_mismatches"]
    for path in (Path(__file__), Path(R.__file__), Path(R.pilot.__file__), Path(R.K.__file__),
                 R.ROOT / "evaluation/registration_criterion.md"):
        R.track(path)
    result["scorer_sha256"] = R.INPUTS[str(Path(__file__).resolve())]
    result["input_sha256"] = R.INPUTS.copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stack_equivalence": {k: v for k, v in equivalent.items() if k != "oof_only"},
                      "brace26_stack_equivalence": brace26_equivalence,
                      "reference_decoder_mismatches": len(result["reference_decoder_mismatches"]),
                      "archive_check_failures": len(result["archive_check_failures"]),
                      "checks_pass": result["checks_pass"]}, indent=2))
    if not result["checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
