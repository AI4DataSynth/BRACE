"""Exploration X15 (development years; exploratory, not pre-specified): decoders on X14's saved query posteriors
(reports/migration/x14_calibrated_<structures>.npz: every stack and component after BCTS, every component raw, part
A's six bases raw).
   Dadapt<c_ref>  X9's rule (per episode, the c of the MAP-EM grid whose argmax has the highest plug-in expected
                  Macro-F1 under r = MAP-EM(c_ref)'s re-weighted posteriors); reproduces X9b's / X13's / X14's arms
                  (checked);
   Wopt<c_ref>    the same objective over class weights instead of the c grid: argmax_k w_k p_ik, the weights by
                  coordinate ascent on log w_k (steps of 0.05 within +-1.5 of the current value, strict improvements
                  only, at most 30 sweeps) from Dadapt<c_ref>'s choice (w = the chosen c's MAP-EM prior / uniform), so
                  its objective is never below Dadapt's. For Macro-F1 the Bayes decision is a weighted argmax
                  (Narasimhan et al., ICML 2015); the c grid is a one-dimensional path in the space this searches.
Candidates: the stacks (S7T, S8H1, T3H1 and with hs2 S8H2, T4H; each +BCTS). Every other posterior is a matched arm
under each decoder. Read against (i) the full set U part C, (ii) + X13's uniform-source hs arms (U*, Uadapt30),
(iii) + the matched arms under the same decoder, (iv) + the matched arms under every decoder. Every Dadapt arm that
an earlier exploration computed must agree with it exactly (Macro-F1 and accuracy), or the script stops.

    python reports/migration/explore_x15_decoders.py <part C run dir> hs1[,hs2]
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
import explore_x14_stack_hs as X14  # noqa: E402
import explore_x2_local as X2  # noqa: E402
import explore_x9_adaptive_c as X9  # noqa: E402

YEARS = X2.YEARS
C_REFS = (10.0, 30.0)
DECODERS = ("Dadapt30", "Wopt30", "Dadapt10", "Wopt10")
STEPS = np.round(np.arange(-1.5, 1.5 + 1e-9, 0.05), 10)
MAX_SWEEPS = 30
CANDIDATE_STACKS = ("S7T", "S8H1", "T3H1", "S8H2", "T4H")


def expected_mf1_counts(pred: np.ndarray, ref: np.ndarray, ref_sum: np.ndarray) -> float:
    """X9's expected_macro_f1 by counts: expected true positives over (expected class size + predicted size)."""
    n_pred = np.bincount(pred, minlength=4).astype(np.float64)
    tp = np.bincount(pred, weights=ref[np.arange(len(pred)), pred], minlength=4)
    return float(np.mean(2 * tp / (ref_sum + n_pred + 1e-12)))


def weight_opt(cal: np.ndarray, ref: np.ndarray, w0: np.ndarray) -> np.ndarray:
    logp, ref_sum = np.log(np.clip(cal, 1e-300, None)), ref.sum(axis=0)
    logw = np.log(w0)
    best = expected_mf1_counts((logp + logw).argmax(1), ref, ref_sum)
    for _ in range(MAX_SWEEPS):
        moved = False
        for k in range(4):
            vals = []
            for step in STEPS:
                trial = logw.copy()
                trial[k] += step
                vals.append(expected_mf1_counts((logp + trial).argmax(1), ref, ref_sum))
            j = int(np.argmax(vals))
            if vals[j] > best + 1e-12:
                best, logw[k], moved = vals[j], logw[k] + STEPS[j], True
        if not moved:
            break
    return (logp + logw).argmax(1)


def decoders(cal: np.ndarray, truth: np.ndarray, label: str, key: tuple, arms: dict) -> None:
    preds = {c: A.map_em(cal, c)[1].argmax(1) for c in A.C_ORDER}
    for c_ref in C_REFS:
        prior, ref = A.map_em(cal, c_ref)
        score = {c: X9.expected_macro_f1(pred, ref) for c, pred in preds.items()}
        best = max(score.values())
        chosen = [c for c in A.C_ORDER if score[c] == best][-1]
        pred = preds[chosen]
        arms.setdefault(f"{label}+Dadapt{A.c_name(c_ref)}", {})[key] = (bsr.macro_f1(pred, truth),
                                                                       A.accuracy(pred, truth))
        pred = weight_opt(cal, ref, A.map_em(cal, chosen)[0] / 0.25)
        arms.setdefault(f"{label}+Wopt{A.c_name(c_ref)}", {})[key] = (bsr.macro_f1(pred, truth),
                                                                     A.accuracy(pred, truth))


def arm_name(stored: str) -> str:
    return "A:" + stored[2:] if stored.startswith("A_") else stored


def reproduction(arms: dict, x9b: dict, x13: dict, x14: dict) -> dict:
    """Max |MF1 difference| of every Dadapt arm against the arm the earlier explorations computed for it."""
    out = {}
    for a, eps in arms.items():
        if "+Dadapt" not in a:
            continue
        if a in x14:
            source = x14
            ref = a
        elif a in x9b:
            source, ref = x9b, a
        elif a.startswith("TabPFN-hs") and "+BCTS" not in a:
            source, ref = x13, a.replace("+Dadapt", "+Uadapt")
        else:
            out[a] = "no earlier arm"
            continue
        out[a] = max(max(abs(eps[k][0] - source[ref][k][0]), abs(eps[k][1] - source[ref][k][1])) for k in eps)
    return out


def brief(crit: dict) -> dict:
    return {y: (r if isinstance(r, str) else r["state"] if "mean_d" not in r else
                (r["state"], round(r["mean_d"], 4), r["cells_positive"]))
            for y, r in crit.items()}


def main() -> None:
    part_c = Path(sys.argv[1])
    structures = tuple(sys.argv[2].split(","))
    tag = "_".join(structures)
    z = np.load(ROOT / "reports" / "migration" / f"x14_calibrated_{tag}.npz")
    x14 = pickle.loads((ROOT / "reports" / "migration" / f"x14_arms_{tag}.pkl").read_bytes())["arms"]
    x9b = pickle.loads((ROOT / "reports" / "migration" / "x9b_arms.pkl").read_bytes())
    x13 = pickle.loads((ROOT / "reports" / "migration" / "x13_arms.pkl").read_bytes())
    stored = sorted({k.rsplit("__", 3)[0] for k in z.files if not k.startswith("truth__")})
    arms: dict = {}
    truths = sorted(k for k in z.files if k.startswith("truth__"))
    for i, k in enumerate(truths):
        _, t, rs, s = k.split("__")
        truth = z[k].astype(np.int64)
        for name in stored:
            decoders(z[f"{name}__{t}__{rs}__{s}"], truth, arm_name(name), (t, int(rs), int(s)), arms)
        if i % 36 == 35:
            print(t[:4], "done", flush=True)
    check = reproduction(arms, x9b, x13, x14)
    bad = {a: d for a, d in check.items() if d != 0.0 and d != "no earlier arm"}
    if bad:
        raise SystemExit(f"Dadapt does not reproduce the earlier arms: {bad}")
    (ROOT / "reports" / "migration" / f"x15_arms_{tag}.pkl").write_bytes(pickle.dumps(arms))
    ep, full_set, part_c_arms = X14.comparison(part_c)
    for prefix, src in (("x13", x13), ("x15", arms)):
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: X14.u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    names = [arm_name(n) for n in stored]
    candidates = [n for n in names if n.split("+")[0] in CANDIDATE_STACKS]
    matched_names = [n for n in names if n not in candidates]
    out: dict = {"reproduction_max_abs_diff": check, "candidates": candidates, "matched_names": matched_names,
                 "U_star": stars}
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out["yearly"] = {a: {str(y): round(float(np.mean([v[0] for (t, _, _), v in arms[a].items() if int(t[:4]) == y])), 4)
                         for y in YEARS} for a in sorted(arms, key=lambda a: -means[a])[:30]}
    matched_any = tuple(f"x15:{n}+{d}" for n in matched_names for d in DECODERS)
    for cand in candidates:
        for dec in DECODERS:
            matched = tuple(f"x15:{n}+{dec}" for n in matched_names)
            main_ep = AV.as_main(ep, f"x15:{cand}+{dec}")
            out[f"{cand}+{dec}"] = {
                "vs full+C": brief(A.criterion(main_ep, full_set + part_c_arms)),
                "vs full+C+hsU": brief(A.criterion(main_ep, full_set + part_c_arms + hs_u)),
                "vs full+C+hsU+matched(same decoder)": brief(A.criterion(main_ep, full_set + part_c_arms + hs_u + matched)),
                "vs full+C+hsU+matched(any decoder)": brief(A.criterion(main_ep, full_set + part_c_arms + hs_u
                                                                        + matched_any))}
    (ROOT / "reports" / "migration" / f"X15_local_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                         newline="\n")
    print("reproduction", {k: v for k, v in check.items() if v != 0.0})
    for a, v in out["yearly"].items():
        print(a, v)
    for k, v in out.items():
        if isinstance(v, dict) and "vs full+C" in v:
            print(k)
            for label, crit in v.items():
                print("   ", label, crit)


if __name__ == "__main__":
    main()
