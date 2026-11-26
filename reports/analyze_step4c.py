"""Baseline completion part C: recompute the TabPFN-hs arms from the saved arrays and read v4 against them.

  python reports/analyze_step4c.py --run runs/step4c_<ts> --registration <part C rule> \\
      --part-a runs/step4a_<ts> --part-b-run runs/step4b_<ts> \\
      --part-b-registration <part B rule> --part-b-selected runs/step4b_<ts>/selected.json \\
      --data-audit reports/data_audit.json --write-json reports/baseline_completion/partC_reading.json

Checks (each a stop on failure): every record names the pinned runner, step4b_common, tabpfn 2.0.9, the checkpoint
and the rule file's sha256, ran with scikit-learn 1.6.1 and part A's Python, read the data files part A read, and
has a repeat check of 0; 36 cells per structure and year; the saved support / query = part A's; every saved prediction
re-scored (explicit left-to-right Macro-F1, as part B); every MAP-EM arm recomputed with this file's own EM from the
saved posteriors and the recorded source prior (0 differing banks); the source prior's class counts recomputed from
part A's saved labels (Y_(t-1) = part A's prev__t, Y_(t-2) = part A's prev__(t-1), the support's Y_t) and, for hs2 at
2019Q1, from Y_2018Q3's class counts in reports/data_audit.json (the snapshot whose target quarter is 2018Q3).
+Dbal (argmax of the posteriors over the source prior: the decision under a uniform target prior) is computed here
from the saved posteriors and the recorded source prior.
Reading (v): v4 against each part-C arm alone and against B+ U A1 U every part-B arm U every part-C arm.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_step4a as A  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import build_strength_report as bsr  # noqa: E402

YEARS = A.YEARS
STRUCTURES = {"hs1": 1, "hs2": 2}
C_ORDER = A.C_ORDER
READING_CS = ("inf", "100", "*", "bal")
RUNNER_SHA256 = "038d46e70644fc7db70d80df6e302fbc24174998aca93c934016f9cba2e40594"
COMMON_SHA256 = "f54b5c00f276971960f50c8579598efaab02882b4f3d1d5abba7991fbcca19d3"
CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
SKLEARN = "1.6.1"
EM_TOL, EM_MAX_ITER = 1e-10, 1000


def em_with_source(post: np.ndarray, source: np.ndarray, c: float) -> np.ndarray:
    """MAP-EM for the query's prior with a non-uniform source prior and c pseudo-counts per class, written here again;
    returns the posteriors re-weighted by the last prior before convergence (c = inf: the posteriors unchanged)."""
    if c == float("inf"):
        return post
    q = source.astype(np.float64).copy()
    n = len(post)
    w = post
    for _ in range(EM_MAX_ITER):
        w = post * (q / source)
        w = w / w.sum(axis=1, keepdims=True)
        new = (w.sum(axis=0) + c) / (n + 4 * c)
        moved = float(np.abs(new - q).max())
        q = new
        if moved < EM_TOL:
            break
    return w


def balanced(post: np.ndarray, source: np.ndarray) -> np.ndarray:
    """+Dbal's decision: the argmax of the posteriors over the source prior."""
    return (post / source).argmax(axis=1)


def previous(q: str) -> str:
    y, n = map(int, q.split("Q"))
    return f"{y}Q{n - 1}" if n > 1 else f"{y - 1}Q4"


def labels_of(part_a: dict, q: str) -> np.ndarray | None:
    """Y_q for every bank, from part A's saved prev__(q+1) (None if part A did not save it)."""
    y, n = map(int, q.split("Q"))
    nxt = f"{y}Q{n + 1}" if n < 4 else f"{y + 1}Q1"
    arrays = part_a.get(int(nxt[:4]))
    if arrays is None or f"prev__{nxt}" not in arrays.files:
        return None
    return arrays[f"prev__{nxt}"].astype(np.int64)


def audit_counts(path: Path, quarter: str) -> np.ndarray:
    """Y_quarter's class counts from reports/data_audit.json (the snapshot whose target quarter it is)."""
    found = [s for s in json.loads(path.read_text(encoding="utf-8"))["snapshots"] if s["target_quarter"] == quarter]
    if len(found) != 1:
        raise SystemExit(f"{path}: {len(found)} snapshots with target quarter {quarter}")
    return np.array([found[0]["labels"][k] for k in ("1", "2", "3", "4")], np.int64)


def check_record(rec: dict, path: Path, registration: str, structure: str, year: int, part_a_record: dict) -> None:
    expected = {"registration_sha256": registration, "runner_sha256": RUNNER_SHA256, "common_sha256": COMMON_SHA256,
                "ckpt_sha256": CKPT_SHA256, "tabpfn": "2.0.9", "structure": structure, "year": year,
                "history_quarters": STRUCTURES[structure], "arm": f"TabPFN-{structure}", "repeat_max_abs_diff": 0.0}
    for key, value in expected.items():
        if rec.get(key) != value:
            raise SystemExit(f"{path.name}: {key} = {rec.get(key)!r}, expected {value!r}")
    env = rec["environment"]
    if (env["sklearn"], env["python"]) != (SKLEARN, part_a_record["environment"]["python"]):
        raise SystemExit(f"{path.name}: sklearn {env['sklearn']}, python {env['python']}")
    if rec["data"] != part_a_record["data"]:
        raise SystemExit(f"{path.name}: the data files are not the ones part A read")
    if len(rec["cells"]) != 36:
        raise SystemExit(f"{path.name}: {len(rec['cells'])} cells")


def check_source_prior(cell: dict, part_a: dict, depth: int, truth_all: np.ndarray, support: np.ndarray,
                       tally: dict, where: str, extra: dict | None = None) -> None:
    """The recorded source prior against the context's labels; `extra` = {quarter: class counts} for label quarters
    part A did not save (without it such a quarter is checked only as one quarter of non-negative counts)."""
    source = np.asarray(cell["source_prior"], np.float64)
    counts = source * cell["context_rows"]
    if np.abs(counts - np.round(counts)).max() > 1e-6 or round(counts.sum()) != cell["context_rows"]:
        raise SystemExit(f"{where}: the source prior is not a share of the context")
    counts = np.round(counts).astype(np.int64)
    t = cell["quarter"]
    known = [truth_all[support]]
    rest = counts.copy()
    missing = 0
    for q in (previous(t), previous(previous(t)))[:depth]:
        labels = labels_of(part_a, q)
        if labels is not None:
            known.append(labels)
        elif extra is not None and q in extra:
            rest -= extra[q]
        else:
            missing += 1
    rest -= np.bincount(np.concatenate(known), minlength=4)
    if (rest < 0).any() or rest.sum() != missing * len(truth_all) or (missing == 0 and rest.any()):
        raise SystemExit(f"{where}: source prior {source.tolist()} is not from the context's labels")
    tally["source_priors_recomputed" if missing == 0 else "source_priors_partly_recomputed"] += 1


def check_year(run: Path, registration: str, part_a: dict, part_a_records: dict, st: str, y: int, arms: dict,
               tally: dict, extra: dict | None) -> None:
    stem = run / "out" / f"tabpfn_{st}_{y}"
    rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    check_record(rec, Path(f"{stem}.json"), registration, st, y, part_a_records[y])
    if A.sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
        raise SystemExit(f"{stem}: arrays are not the ones its record names")
    pa = part_a[y]
    with np.load(f"{stem}_arrays.npz") as z:
        for cell in rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            where = f"{stem.name} {t}/{rs}/{s}"
            support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
            if not (np.array_equal(z[f"query__{t}__{s}"], query) and np.array_equal(z[f"support__{t}__{s}"], support)):
                raise SystemExit(f"{where}: support / query differ from part A's")
            truth_all = pa[f"truth__{t}"].astype(np.int64)
            truth = truth_all[query]
            check_source_prior(cell, part_a, STRUCTURES[st], truth_all, support, tally, where, extra)
            source = np.asarray(cell["source_prior"], np.float64)
            post = z[f"post__TabPFN-{st}__{t}__{rs}__{s}"]
            if set(cell["scores"]) != {f"TabPFN-{st}+D{A.c_name(c)}" for c in C_ORDER}:
                raise SystemExit(f"{where}: arms {sorted(cell['scores'])}")
            for arm, (mf1, acc) in cell["scores"].items():
                pred = z[f"pred__{arm}__{t}__{rs}__{s}"].astype(np.int64)
                if (bsr.macro_f1(pred, truth), A.accuracy(pred, truth)) != (mf1, acc):
                    raise SystemExit(f"{where} {arm}: re-scored value differs")
                c = float(arm.split("+D")[-1])
                tally["em_banks_differing"] += int((em_with_source(post, source, c).argmax(1) != pred).sum())
                tally["rescored"] += 1
                arms[arm][(t, rs, s)] = (mf1, acc)
            pred = balanced(post, source)
            arms[f"TabPFN-{st}+Dbal"][(t, rs, s)] = (bsr.macro_f1(pred, truth), A.accuracy(pred, truth))


def select_star(arms: dict, st: str) -> tuple[str, dict]:
    """D*: the c with the highest mean Macro-F1 over the episodes; ties -> the larger c."""
    means = {A.c_name(c): float(np.mean([v[0] for v in arms[f"TabPFN-{st}+D{A.c_name(c)}"].values()]))
             for c in C_ORDER}
    best = max(means.values())
    return [c for c in means if means[c] == best][-1], means


def recompute(run: Path, registration: str, part_a: dict, part_a_records: dict, years: tuple[int, ...] = YEARS,
              extra: dict | None = None) -> tuple[dict, dict, dict]:
    """arm -> {(t, rs, s): (mf1, acc)} with each structure's +D* and +Dbal, the tally, and the c-curves."""
    arms: dict = defaultdict(dict)
    tally: dict = defaultdict(int)
    for st in STRUCTURES:
        for y in years:
            check_year(run, registration, part_a, part_a_records, st, y, arms, tally, extra)
    if tally["em_banks_differing"]:
        raise SystemExit(f"MAP-EM recomputation differs on {tally['em_banks_differing']} banks")
    curves = {}
    for st in STRUCTURES:
        star, means = select_star(arms, st)
        arms[f"TabPFN-{st}+D*"] = arms[f"TabPFN-{st}+D{star}"]
        curves[st] = {"c": star, "curve": means}
    for arm, eps in arms.items():
        if len(eps) != 36 * len(years):
            raise SystemExit(f"{arm}: {len(eps)} episodes")
    return arms, dict(tally), curves


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--run", "--registration", "--part-a", "--part-b-run", "--part-b-registration", "--part-b-selected",
                 "--data-audit", "--write-json"):
        ap.add_argument(name, type=Path, required=True)
    args = ap.parse_args()
    if args.write_json.exists():
        raise SystemExit(f"{args.write_json} exists")
    records, part_a = A.load_part_a(args.part_a)
    extra = {"2018Q3": audit_counts(args.data_audit, "2018Q3")}
    arms, tally, curves = recompute(args.run, A.sha256(args.registration), part_a, records, extra=extra)
    if tally.get("source_priors_partly_recomputed", 0):
        raise SystemExit("a source prior was only partly recomputed")
    reading = [f"TabPFN-{st}+D{c}" for st in STRUCTURES for c in READING_CS]
    ep, the_set, _ = AV.comparison_set(args)
    for arm in reading:
        for key, (mf1, _) in arms[arm].items():
            ep[key][arm] = mf1
    union = AV.complete(A.criterion(ep, tuple(the_set) + tuple(reading)), "v4 against the union")
    each = {a: AV.complete(A.criterion(ep, (a,)), f"v4 against {a}") for a in reading}
    result = {"recomputation": tally, "c_curves": curves, "data_audit_sha256": A.sha256(args.data_audit),
              "reading_v_union": union, "reading_v_each": each,
              "yearly": {a: {str(y): [float(np.mean([v[i] for (t, _, _), v in arms[a].items() if int(t[:4]) == y]))
                                      for i in (0, 1)] for y in YEARS} for a in reading},
              "v4_yearly": {str(y): float(np.mean(list(A.cell_means(ep, "v4", y).values()))) for y in YEARS}}
    args.write_json.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    brief = {y: (r["state"], round(r["mean_d"], 4), r["cells_positive"]) for y, r in union.items() if y != "overall"}
    print(json.dumps({"recomputation": tally, "c": {st: v["c"] for st, v in curves.items()},
                      "yearly": result["yearly"], "v4_yearly": result["v4_yearly"],
                      "v4_vs_union": brief, "overall": union["overall"],
                      "v4_vs_each": {a: r["overall"] for a, r in each.items()}}, indent=1))


if __name__ == "__main__":
    main()
