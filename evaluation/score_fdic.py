"""Registered test on the new FDIC panel: V1-V3 and BR as in 2023, persistence (P) and the synthetic-only C reported."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import brace_vs_tabpfn as B
import score_read3 as R
import score_test as S

YEARS = [2019, 2020, 2021, 2022]


def persistence(targets):
    """Each query bank keeps its grade of the previous quarter."""
    out = {}
    for t in targets:
        previous = R.labels(R.pilot.previous_quarter(t))
        for m, s in R.CELLS:
            query = R.rows(t, s)[1]
            out[(m, s, t)] = {"pred": np.asarray(previous[query], dtype=np.int64)}
    return out


def brace26_components(directory, years):
    comp = {}
    for year in years:
        for kind in ("cpu", "tabpfn"):
            with np.load(R.track(Path(directory) / f"{kind}_{year}_arrays.npz"), allow_pickle=False) as z:
                comp.update({key: z[key] for key in z.files if key.startswith(("q__", "o__"))})
    return comp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cro-archive", type=Path, required=True, help="posteriors of C-RO, B1 and T0")
    parser.add_argument("--c-archive", type=Path, required=True, help="posteriors of C")
    parser.add_argument("--v3-mode", choices=("replace", "add"), required=True)
    parser.add_argument("--brace-dir", type=Path, required=True, help="the brace run's out directory on this panel")
    parser.add_argument("--brace-archive", type=Path, required=True)
    parser.add_argument("--brace26-dir", type=Path, required=True)
    parser.add_argument("--tabpfn25-dir", type=Path, required=True)
    parser.add_argument("--tabpfn26-dir", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--job", required=True, help="the ledger job name of the inference on this panel")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint-checks", type=Path, required=True)
    parser.add_argument("--c-checkpoint-checks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    R.pilot.DATA = args.nodes
    targets = R.quarters(YEARS)
    comp, refs, checks = R.load_references(args.brace_dir, args.tabpfn25_dir, args.tabpfn26_dir, args.brace_archive, YEARS)
    equivalent = R.verify_equivalence(comp, refs, YEARS)
    if equivalent["mismatches"]:
        raise ValueError(f"BRACE (brace) stack equivalence failed: {equivalent}")
    brace26, brace26_equivalence = S.load_brace26(args.brace26_dir, YEARS)
    if brace26_equivalence["mismatches"]:
        raise ValueError(f"BRACE-2.6 stack equivalence failed: {brace26_equivalence}")
    archive, archive_checks = R.load_archive([args.cro_archive], "C", targets, arm="C-RO")
    c_only, c_checks = R.load_archive([args.c_archive], "C", targets, arms=("C",))
    c_checkpoints = json.loads(R.track(args.c_checkpoint_checks).read_text(encoding="utf-8"))
    result = {"reference_checks": checks, "stack_equivalence": equivalent, "brace26_stack_equivalence": brace26_equivalence,
              "years": YEARS, "nodes": str(args.nodes), "archive_checks": {**archive_checks, **c_checks},
              "c_checkpoints_ok": {key: row.get("ok") for key, row in c_checkpoints.items()}}
    result.update(R.score_all(archive, refs, comp, "C", YEARS, YEARS, args.v3_mode, arm="C-RO"))
    result["br"], b26_scores, result["diagnostics"]["BRACE-2.6"] = S.br_rows(
        result, {(m, s, t): brace26[(m, s, t)] for t in targets for m, s in R.CELLS}, "C-RO", args.v3_mode, targets)
    result["annual"]["BRACE-2.6"] = R.summarize_series(b26_scores, targets)
    p_scores, result["diagnostics"]["persistence"] = R.score_series(persistence(targets), targets)
    result["annual"]["persistence"] = R.summarize_series(p_scores, targets)
    result["persistence_rows"] = {name: R.comparison(S.matrix(result["diagnostics"][name], targets), p_scores[None], targets)
                                  for name in ("C-RO:E4", f"BRACE+C-RO:E4:{args.v3_mode}", "BRACE", "BRACE-2.6",
                                               "TabPFN-2.6-hs1")}
    c_result = R.score_all({**c_only, **{k: v for k, v in archive.items() if k[0] in ("B1", "T0")}},
                           refs, comp, "C", YEARS, YEARS, args.v3_mode)
    c_minus = {e: R.summarize_series(S.matrix(result["diagnostics"][f"C-RO:E{e}"], targets)
                                     - S.matrix(c_result["diagnostics"][f"C:E{e}"], targets), targets) for e in (1, 4)}
    result["c_arm"] = {"judgments": c_result["judgments"],
                       "annual": {name: c_result["annual"][name] for name in c_result["annual"] if name.startswith(("C:", "BRACE+C:", "small+C:"))},
                       "diagnostics": {name: c_result["diagnostics"][name] for name in c_result["diagnostics"] if name.startswith(("C:", "BRACE+C:"))},
                       "cro_minus_c": c_minus}
    D, CD = result["diagnostics"], c_result["diagnostics"]
    def m(diagnostics, name):
        return S.matrix(diagnostics[name], targets)
    result["training_rows"] = {
        **{f"C-RO_vs_B1_E{e}": R.comparison(m(D, f"C-RO:E{e}"), m(D, f"B1:E{e}")[None], targets) for e in (1, 4)},
        **{f"C_vs_B1_E{e}": R.comparison(m(CD, f"C:E{e}"), m(D, f"B1:E{e}")[None], targets) for e in (1, 4)},
        "C-RO_vs_v2_hs1": R.comparison(m(D, "C-RO:E4"), m(D, "TabPFN-hs1")[None], targets),
        "C_vs_v2_hs1": R.comparison(m(CD, "C:E4"), m(D, "TabPFN-hs1")[None], targets)}
    v2_parts = {n: B.scores(s, targets) for n, s in B.component_series(
        {y: args.brace_dir / f"tabpfn_{y}_arrays.npz" for y in YEARS}, YEARS).items()}
    t26_parts = {n: B.scores(s, targets) for n, s in B.component_series(
        {y: args.brace26_dir / f"tabpfn_{y}_arrays.npz" for y in YEARS}, YEARS).items()}
    result["brace_rows"] = {
        "brace_vs_v2": B.against_components(m(D, "BRACE"), v2_parts, targets),
        "brace26_vs_tabpfn26": B.against_components(b26_scores, t26_parts, targets),
        "brace_cro_vs_cro": R.comparison(m(D, f"BRACE+C-RO:E4:{args.v3_mode}"), m(D, "C-RO:E4")[None], targets),
        "brace_c_vs_c": R.comparison(m(CD, f"BRACE+C:E4:{args.v3_mode}"), m(CD, "C:E4")[None], targets),
        "brace26_vs_brace": R.comparison(b26_scores, m(D, "BRACE")[None], targets)}
    comp26, plus = brace26_components(args.brace26_dir, YEARS), {}
    for label, source, arm in (("C-RO", archive, "C-RO"), ("C", c_only, "C")):
        augmented = dict(comp26)
        for t in targets:
            for m_, s_ in R.CELLS:
                for prefix in ("q", "o"):
                    augmented[f"{prefix}__candidate__{t}__{m_}__{s_}"] = source[(arm, 4, m_, s_, t)][prefix]
        for mode in ("replace", "add"):
            stacked, _ = R.stack_components(augmented, YEARS, R.component_order(mode))
            name = f"BRACE-2.6+{label}:E4:{mode}"
            values, result["diagnostics"][name] = R.score_series(stacked, targets)
            result["annual"][name] = R.summarize_series(values, targets)
            plus[name] = R.comparison(values, b26_scores[None], targets)
    result["brace26_plus_rows"] = plus
    result["cost"] = R.cost_report(args.ledger, args.records, args.checkpoint_checks, "C", [args.cro_archive], arm="C-RO")
    result["cost"][args.job] = S.ledger_hours(args.ledger, args.job)
    result["archive_check_failures"] = {k: v for k, v in result["archive_checks"].items() if not all(v.values())}
    result["reference_decoder_mismatches"] = [k for k, ok in checks["decoder"].items() if not ok]
    result["checks_pass"] = (not result["archive_check_failures"] and not result["reference_decoder_mismatches"]
                             and bool(c_checkpoints) and all(result["c_checkpoints_ok"].values()))
    for path in (Path(__file__), Path(S.__file__), Path(R.__file__), Path(R.pilot.__file__), Path(R.K.__file__),
                 R.ROOT / "evaluation/registration_criterion.md", R.ROOT / "evaluation/registration_fdic_new_panel_test.md"):
        R.track(path)
    result["scorer_sha256"] = R.INPUTS[str(Path(__file__).resolve())]
    result["input_sha256"] = R.INPUTS.copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stack_equivalence": {k: v for k, v in equivalent.items() if k != "oof_only"},
                      "brace26_stack_equivalence": brace26_equivalence,
                      "reference_decoder_mismatches": len(result["reference_decoder_mismatches"]),
                      "archive_check_failures": len(result["archive_check_failures"]),
                      "c_checkpoints_ok": result["c_checkpoints_ok"], "checks_pass": result["checks_pass"]}, indent=2))
    if not result["checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
