"""Exploration X13 (development years; exploratory, not pre-specified): part C's TabPFN-hs posteriors with MAP-EM under
a uniform source prior. Part C's rule divides by the context's class shares (history rows at their natural shares +
the balanced support), and with it every finite c falls far below the plain argmax (0.41-0.67). The query rows carry
the indicator 1 of the balanced support's rows, so the posteriors may already sit near a uniform prior; this reads
MAP-EM(c) with the uniform source (analyze_step4a.map_em, as for every support-trained arm) and X9's adaptive c on
the raw posteriors. Arms saved to reports/migration/x13_arms.pkl; the X9/X11 candidate is read against the full set
U part C U these arms (each c, the best c over the 144 episodes and the adaptive ones).

    python reports/migration/explore_x13_hs_uniform.py <part C run dir>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports"))
sys.path.insert(0, str(ROOT / "reports" / "migration"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_step4a as A  # noqa: E402
import analyze_step4c as S  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import build_strength_report as bsr  # noqa: E402
import explore_x2_local as X2  # noqa: E402
import explore_x9_adaptive_c as X9  # noqa: E402

YEARS = X2.YEARS
C_REFS = (10.0, 30.0)


def decode_uniform(post: np.ndarray, truth: np.ndarray, label: str, key: tuple, arms: dict) -> None:
    preds = {c: A.map_em(post, c)[1].argmax(1) for c in A.C_ORDER}
    for c, pred in preds.items():
        arms.setdefault(f"{label}+U{A.c_name(c)}", {})[key] = (bsr.macro_f1(pred, truth), A.accuracy(pred, truth))
    for c_ref in C_REFS:
        ref = A.map_em(post, c_ref)[1]
        score = {c: X9.expected_macro_f1(pred, ref) for c, pred in preds.items()}
        best = max(score.values())
        pred = preds[[c for c in A.C_ORDER if score[c] == best][-1]]
        arms.setdefault(f"{label}+Uadapt{A.c_name(c_ref)}", {})[key] = (bsr.macro_f1(pred, truth),
                                                                       A.accuracy(pred, truth))


def brief(crit: dict) -> dict:
    return {y: (r if isinstance(r, str) else (r["state"], round(r["mean_d"], 4), r["cells_positive"],
                                              sorted(set(r["strongest_by_cell"].values()))))
            for y, r in crit.items()}


def main() -> None:
    run = Path(sys.argv[1])
    _, part_a = A.load_part_a(X2.RUNS / "step4a_20260924_183349")
    arms: dict = {}
    for y in YEARS:
        pa = part_a[y]
        for st in S.STRUCTURES:
            stem = run / "out" / f"tabpfn_{st}_{y}"
            rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            if A.sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
                raise SystemExit(f"{stem}: not the arrays its record names")
            z = np.load(f"{stem}_arrays.npz")
            for cell in rec["cells"]:
                t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
                query = pa[f"query__{t}__{s}"]
                if not np.array_equal(z[f"query__{t}__{s}"], query):
                    raise SystemExit(f"{stem}: query of {t}/{s} is not part A's")
                truth = pa[f"truth__{t}"].astype(np.int64)[query]
                post = np.asarray(z[f"post__TabPFN-{st}__{t}__{rs}__{s}"], np.float64)
                decode_uniform(post, truth, f"TabPFN-{st}", (t, rs, s), arms)
        print(y, "done", flush=True)
    (ROOT / "reports" / "migration" / "x13_arms.pkl").write_bytes(pickle.dumps(arms))
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out: dict = {"yearly": {a: {str(y): round(float(np.mean([v[0] for (t, _, _), v in eps.items()
                                                             if int(t[:4]) == y])), 4) for y in YEARS}
                            for a, eps in sorted(arms.items(), key=lambda kv: -means[kv[0]])}}
    star = {}
    for st in S.STRUCTURES:
        fixed = [f"TabPFN-{st}+U{A.c_name(c)}" for c in A.C_ORDER]
        best = max(means[a] for a in fixed)
        star[st] = [a for a in fixed if means[a] == best][-1]
    out["U_star"] = star
    ep, full_set = X2.comparison_ep()
    records, part_a_rec = A.load_part_a(X2.RUNS / "step4a_20260924_183349")
    extra = {"2018Q3": S.audit_counts(ROOT / "reports" / "data_audit.json", "2018Q3")}
    registration = A.sha256(ROOT / "reports" / "registration_evidence" / "baseline_completion_partC_rule.txt")
    c_arms, _, _ = S.recompute(run, registration, part_a_rec, records, extra=extra)
    part_c = tuple(f"TabPFN-{st}+D{c}" for st in S.STRUCTURES for c in S.READING_CS)
    for arm in part_c:
        for key, (mf1, _) in c_arms[arm].items():
            ep[key][arm] = mf1
    x9b = pickle.loads((ROOT / "reports" / "migration" / "x9b_arms.pkl").read_bytes())
    for name, eps in {**{f"x9b:{a}": v for a, v in x9b.items()}, **{f"x13:{a}": v for a, v in arms.items()}}.items():
        for key, (mf1, _) in eps.items():
            ep[key][name] = mf1
    hs_u = tuple(f"x13:{a}" for a in (*star.values(), "TabPFN-hs1+Uadapt30", "TabPFN-hs2+Uadapt30"))
    matched30 = tuple(f"x9b:{a}" for a in x9b if a.endswith("+Dadapt30") and not a.startswith("S7T"))
    for cand in ("S7T+BCTS+Dadapt30", "S7T+BCTS+D300"):
        main_ep = AV.as_main(ep, f"x9b:{cand}")
        out[f"{cand} vs full+C+hsU"] = brief(A.criterion(main_ep, full_set + part_c + hs_u))
        out[f"{cand} vs full+C+hsU+matched30"] = brief(A.criterion(main_ep, full_set + part_c + hs_u + matched30))
    (ROOT / "reports" / "migration" / "X13_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                   newline="\n")
    for a, v in list(out["yearly"].items())[:12]:
        print(a, v)
    print("U*", star)
    for k, v in out.items():
        if " vs " in k:
            print(k)
            for yy, r in v.items():
                print("   ", yy, r)


if __name__ == "__main__":
    main()
