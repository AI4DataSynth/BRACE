"""Exploration X18 (development years; exploratory, not pre-specified): stack weights from more evidence than the
support's ~350 out-of-fold rows. At quarter t every bank's Y_(t-1) is public, and the method's own query posteriors of quarter
t-1 (same model seed and support seed) cover ~4,000 banks. The mixture's log-loss is convex in the weights, so the
rules below take its minimum on the simplex by EM for mixture weights (from equal weights until an iteration gains at
most 1e-13; the grid of X14 is too slow on 4,000 rows); X14's own grid rule is kept as a reference:
   oofgrid  the support's out-of-fold rows, analyze_v8.weights_vectorised (X14's rule);
   oof      the same rows, EM;
   lastq    quarter t-1's query rows scored against the public Y_(t-1), class-balanced (each row weighted by 1 / its
            class's count: the raw posteriors are on the balanced support's scale, the query carries the natural
            shares);
   both     the two sets together, each set's (balanced) mean loss weighted one half.
2019Q1's quarter t-1 (2018Q4) has no saved episode: there every rule falls back to `oof`. After the weights, the same
BCTS (fitted on the out-of-fold mix) and X15's decoders. Posteriors from X14's saved npz (raw components; their
out-of-fold arrays re-read from the runs as X14 does). Read against the full set U part C U X13's hs arms, and + the
matched arms under the same decoder (X15's).

    python reports/migration/explore_x18_lastq_weights.py <X2 out dir> <part C run dir> <X8 out dir> <tag>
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
import analyze_v8 as A8  # noqa: E402
import explore_x14_stack_hs as X14  # noqa: E402
import explore_x15_decoders as X15  # noqa: E402
import explore_x2_local as X2  # noqa: E402

YEARS = X2.YEARS
RUNS = X2.RUNS
DECODERS_USED = ("Wopt10", "Wopt30")


EM_STATS = {"calls": 0, "at_cap": 0}


def weights_weighted(oofs: list, ys: np.ndarray, row_w: np.ndarray, max_iter: int = 20000) -> list[float]:
    """Mixture weights maximising sum_i row_w_i log sum_k w_k p_k(y_i | x_i) on the simplex, by EM (concave objective,
    monotone ascent) from equal weights until an iteration gains at most 1e-13 in the weighted mean log-likelihood
    (EM crawls towards a boundary optimum, so a tolerance on the weights themselves is not reached); at most
    `max_iter` iterations (counted in EM_STATS)."""
    own = np.clip(np.stack([np.asarray(p, np.float64)[np.arange(len(ys)), ys] for p in oofs]), 1e-12, None)
    r = row_w / row_w.sum()
    w = np.full(len(oofs), 1.0 / len(oofs))
    mixed = w @ own
    value = float(np.log(mixed) @ r)
    EM_STATS["calls"] += 1
    for _ in range(max_iter):
        w = w * ((own / mixed) @ r)
        w = w / w.sum()
        mixed = w @ own
        new_value = float(np.log(mixed) @ r)
        if new_value - value <= 1e-13:
            return w.tolist()
        value = new_value
    EM_STATS["at_cap"] += 1
    return w.tolist()


def balanced(y: np.ndarray) -> np.ndarray:
    return 1.0 / np.bincount(y, minlength=4)[y]


def previous(q: str) -> str:
    y, n = int(q[:4]), int(q[-1])
    return f"{y}Q{n - 1}" if n > 1 else f"{y - 1}Q4"


def main() -> None:
    x2, part_c, x8, tag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    structures = tuple(tag.split("_"))
    stacks = {"S7T": X14.S7T, **X14.stacks_for(structures)}
    z = np.load(ROOT / "reports" / "migration" / f"x14_calibrated_{tag}.npz")
    _, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    oofs: dict = {}
    for y in YEARS:
        pa = part_a[y]
        v7 = np.load(RUNS / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        xo = {st: np.load(x2 / f"x2_tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        x2_folds = {k: xo["lag"][k] for k in xo["lag"].files if k.startswith("fold__")}
        hs = {st: X14.load_hs(x8, part_c, st, y, x2_folds)[0] for st in structures}
        for k in (k for k in z.files if k.startswith("truth__") and k.split("__")[1].startswith(str(y))):
            key = k.split("__", 1)[1]
            o = {"SLPT0": pa[f"oof_slpt__{key}"], "M2_0": v7[f"oof__M2__{key}"], "TR2": v7[f"oof__TR2__{key}"],
                 "SLPTr": v8[f"oof__SLPTr__{key}"], "M2r": v8[f"oof__M2r__{key}"],
                 "TabPFN-lag": xo["lag"][f"oof__TabPFN-lag__{key}"], "TabPFN-sl": xo["sl"][f"oof__TabPFN-sl__{key}"]}
            for st in structures:
                o[f"TabPFN-{st}"] = hs[st][key]
            oofs[key] = o
    arms: dict = {}
    chosen: dict = {}
    for k in sorted(k for k in z.files if k.startswith("truth__")):
        key = k.split("__", 1)[1]
        t, rs, s = key.split("__")
        k3 = (t, int(rs), int(s))
        truth = z[k].astype(np.int64)
        support = part_a[int(t[:4])][f"support__{t}__{s}"]
        ys = part_a[int(t[:4])][f"truth__{t}"].astype(np.int64)[support]
        prev_key = f"{previous(t)}__{rs}__{s}"
        has_prev = f"truth__{prev_key}" in z.files
        for name, comps in stacks.items():
            o = [oofs[key][n] for n in comps]
            rules = {"oofgrid": A8.weights_vectorised(o, ys), "oof": weights_weighted(o, ys, np.ones(len(ys)))}
            if has_prev:
                prev_q = [z[f"{n}__{prev_key}"] for n in comps]
                prev_y = z[f"truth__{prev_key}"].astype(np.int64)
                rules["lastq"] = weights_weighted(prev_q, prev_y, balanced(prev_y))
                w_s, w_p = balanced(ys), balanced(prev_y)
                rules["both"] = weights_weighted([np.vstack([a, b]) for a, b in zip(o, prev_q)],
                                                 np.concatenate([ys, prev_y]),
                                                 np.concatenate([w_s / w_s.sum(), w_p / w_p.sum()]))
            else:
                rules["lastq"] = rules["both"] = rules["oof"]
            for rule, w in rules.items():
                chosen.setdefault(f"{name}/{rule}", {})[k3] = w
                post_q = sum(wj * np.asarray(z[f"{n}__{key}"], np.float64) for wj, n in zip(w, comps))
                post_o = sum(wj * np.asarray(oo, np.float64) for wj, oo in zip(w, o))
                cal = X14.bcts(post_q, post_o, ys)
                sub: dict = {}
                X15.decoders(cal, truth, f"{name}+W{rule}+BCTS", k3, sub)
                for a, eps in sub.items():
                    if a.rsplit("+", 1)[1] in DECODERS_USED:
                        arms.setdefault(a, {}).update(eps)
        if k3[1] == 2 and k3[2] == 45:
            print(t, "done", flush=True)
    (ROOT / "reports" / "migration" / f"x18_arms_{tag}.pkl").write_bytes(pickle.dumps({"arms": arms, "weights": chosen}))
    ep, full_set, part_c_arms = X14.comparison(part_c)
    x13 = pickle.loads((ROOT / "reports" / "migration" / "x13_arms.pkl").read_bytes())
    x15 = pickle.loads((ROOT / "reports" / "migration" / f"x15_arms_{tag}.pkl").read_bytes())
    for prefix, src in (("x13", x13), ("x15", x15), ("x18", arms)):
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: X14.u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    matched_names = [n for n in {a.rsplit("+", 1)[0] for a in x15} if n.split("+")[0] not in X15.CANDIDATE_STACKS]
    out: dict = {}
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out["yearly"] = {a: {str(y): round(float(np.mean([v[0] for (t, _, _), v in arms[a].items() if int(t[:4]) == y])), 4)
                         for y in YEARS} for a in sorted(arms, key=lambda a: -means[a])}
    for a in sorted(arms):
        dec = a.rsplit("+", 1)[1]
        main_ep = AV.as_main(ep, f"x18:{a}")
        matched = tuple(f"x15:{n}+{dec}" for n in matched_names)
        out[a] = {"vs full+C+hsU": X15.brief(A.criterion(main_ep, full_set + part_c_arms + hs_u)),
                  "vs full+C+hsU+matched": X15.brief(A.criterion(main_ep, full_set + part_c_arms + hs_u + matched))}
    out["em_stats"] = dict(EM_STATS)
    print("EM", EM_STATS)
    (ROOT / "reports" / "migration" / f"X18_local_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                         newline="\n")
    for a, v in out["yearly"].items():
        print(f"{a:34s}", v)
    for a in sorted(arms):
        print(a)
        for label, crit in out[a].items():
            print("   ", label, crit)


if __name__ == "__main__":
    main()
