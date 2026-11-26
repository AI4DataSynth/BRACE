"""Exploration X23 (development years; exploratory, part of the brace candidate pool): the graph-free stacks with
X22's new component TabPFN-hssl (TabPFN, part C's history context, part B's sl inputs):
G7H1S = G7H1 + hssl (8 components), G8S = G8 + hssl (9). Weights by
   oofgrid  the super learner's grid on the support's out-of-fold rows (analyze_v8.weights_vectorised);
   both     EM on the support's out-of-fold rows and quarter t-1's query rows against the public Y_(t-1), each set's
            class-balanced mean loss weighted one half (X18's rule); 2019Q1 (no saved 2018Q4 episode) falls back to
            EM on the out-of-fold rows alone, as in X18 / X21.
Then BCTS and X15's four decoders. The other components' posteriors come from X21's cache (x21_components.npz; its
sha256 is printed and written out, to compare with X21's); hssl's from X22's arrays (checked against their records: sha256, structure,
mode, n_estimators 4, 36 cells a year, the X22 script's sha256; the out-of-fold split recomputed here must equal X2's
saved folds). hssl's own arms (raw and +BCTS, the four decoders) join the matched arms. Read against the full set U part
C U X13's hs arms, and + the matched arms under the same decoder.

    python reports/migration/explore_x23_stack_hssl.py <part C run dir> <X2 out dir> <X22 run dir>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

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
import explore_x18_lastq_weights as X18  # noqa: E402
import explore_x21_graph_free_lastq as X21  # noqa: E402

YEARS = ("2019", "2020", "2021", "2022")
MIG = ROOT / "reports" / "migration"
HSSL = "TabPFN-hssl"
STACKS = {"G7H1S": X21.G7H1 + (HSSL,), "G8S": X21.STACKS["G8"] + (HSSL,)}
RULES = ("oofgrid", "both")


def load_hssl(x22: Path, x2: Path) -> tuple[dict, dict]:
    script_sha = A.sha256(ROOT / "scripts" / "explore_x22_tabpfn_hssl.py")
    post, oof = {}, {}
    for y in YEARS:
        for mode, into, prefix in (("query", post, f"post__{HSSL}__"), ("oof", oof, f"oof__{HSSL}__")):
            stem = x22 / "out" / f"x22_hssl_{mode}_n4_{y}"
            rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            if A.sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
                raise SystemExit(f"{stem}: not the arrays its record names")
            if (rec["structure"], rec["mode"], rec["n_estimators"], len(rec["cells"]), rec["script_sha256"]) != (
                    "hssl", mode, 4, 36, script_sha):
                raise SystemExit(f"{stem}: not X22's hssl {mode} run with 4 members over 36 cells of this script")
            with np.load(f"{stem}_arrays.npz") as z:
                got = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
            if len(got) != 36:
                raise SystemExit(f"{stem}: {len(got)} cells")
            into.update(got)
        with np.load(x2 / f"x2_tabpfn_lag_{y}_arrays.npz") as z:
            for k in (k for k in z.files if k.startswith("fold__")):
                t, s = k.split("__")[1:]
                ys = next(v for key, v in YS.items() if key.startswith(f"{t}__") and key.endswith(f"__{s}"))
                fold = np.full(len(ys), -1)
                for f, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(
                        np.zeros(len(ys)), ys)):
                    fold[test] = f
                if not np.array_equal(fold, z[k]):
                    raise SystemExit(f"{k}: the recomputed split is not X2's")
    if set(post) != set(oof):
        raise SystemExit("hssl: query and out-of-fold cells differ")
    return post, oof


YS: dict = {}


def main() -> None:
    part_c, x2, x22 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cache = MIG / "x21_components.npz"
    with np.load(cache) as z:
        comps = {k: z[k] for k in z.files}
    print("X21 components", A.sha256(cache), flush=True)
    YS.update({k.split("__", 1)[1]: v.astype(np.int64) for k, v in comps.items() if k.startswith("ys__")})
    hs_post, hs_oof = load_hssl(x22, x2)
    if set(hs_post) != set(YS):
        raise SystemExit("hssl's episodes are not X21's")
    for key in YS:
        comps[f"q__{HSSL}__{key}"] = np.asarray(hs_post[key], np.float64)
        comps[f"o__{HSSL}__{key}"] = np.asarray(hs_oof[key], np.float64)
        if comps[f"o__{HSSL}__{key}"].shape != (len(YS[key]), 4):
            raise SystemExit(f"{key}: hssl out-of-fold shape")
    arms: dict = {}
    chosen: dict = {}
    for key in sorted(YS):
        t, rs, s = key.split("__")
        k3 = (t, int(rs), int(s))
        truth, ys = comps[f"truth__{key}"].astype(np.int64), YS[key]
        q_h, o_h = comps[f"q__{HSSL}__{key}"], comps[f"o__{HSSL}__{key}"]
        X15.decoders(q_h, truth, HSSL, k3, arms)
        X15.decoders(X14.bcts(q_h, o_h, ys), truth, f"{HSSL}+BCTS", k3, arms)
        prev_key = f"{X18.previous(t)}__{rs}__{s}"
        has_prev = f"truth__{prev_key}" in comps
        for name, members in STACKS.items():
            o = [comps[f"o__{n}__{key}"] for n in members]
            rules = {"oofgrid": A8.weights_vectorised(o, ys)}
            if has_prev:
                prev_q = [comps[f"q__{n}__{prev_key}"] for n in members]
                prev_y = comps[f"truth__{prev_key}"].astype(np.int64)
                w_s, w_p = X18.balanced(ys), X18.balanced(prev_y)
                rules["both"] = X18.weights_weighted([np.vstack([a, b]) for a, b in zip(o, prev_q)],
                                                     np.concatenate([ys, prev_y]),
                                                     np.concatenate([w_s / w_s.sum(), w_p / w_p.sum()]))
            else:
                rules["both"] = X18.weights_weighted(o, ys, np.ones(len(ys)))
            for rule in RULES:
                w = rules[rule]
                chosen.setdefault(f"{name}/{rule}", {})[k3] = w
                post_q = sum(wj * comps[f"q__{n}__{key}"] for wj, n in zip(w, members))
                post_o = sum(wj * oo for wj, oo in zip(w, o))
                X15.decoders(X14.bcts(post_q, post_o, ys), truth, f"{name}W{rule}+BCTS", k3, arms)
        if k3[1] == 2 and k3[2] == 45:
            print(t, "done", flush=True)
    (MIG / "x23_arms.pkl").write_bytes(pickle.dumps({"arms": arms, "weights": chosen}))
    ep, full_set, part_c_arms = X14.comparison(part_c)
    x13 = pickle.loads((MIG / "x13_arms.pkl").read_bytes())
    x15 = pickle.loads((MIG / "x15_arms_hs1.pkl").read_bytes())
    x16 = pickle.loads((MIG / "x16_arms.pkl").read_bytes())["arms"]
    x20 = pickle.loads((MIG / "x20_arms_grid.pkl").read_bytes())["arms"]
    for prefix, src in (("x13", x13), ("x15", x15), ("x16", x16), ("x20", x20), ("x23", arms)):
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: X14.u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    x15_matched = [n for n in {a.rsplit("+", 1)[0] for a in x15} if n.split("+")[0] not in X15.CANDIDATE_STACKS]
    out: dict = {"x21_components_sha256": A.sha256(cache), "em_stats": dict(X18.EM_STATS),
                 "mean_weights": {r: dict(zip(STACKS[r.split("/")[0]], np.mean(list(w.values()), axis=0).round(3).tolist()))
                                  for r, w in chosen.items()}}
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out["yearly"] = {a: {y: round(float(np.mean([v[0] for (t, _, _), v in arms[a].items() if t.startswith(y)])), 4)
                         for y in YEARS} for a in sorted(arms, key=lambda a: -means[a])}
    for a in sorted(a for a in arms if not a.startswith(HSSL)):
        dec = a.rsplit("+", 1)[1]
        matched = (tuple(f"x15:{n}+{dec}" for n in x15_matched)
                   + tuple(f"x16:{n}+{dec}" for n in ("SLP0", "SLPr", "SLP0+BCTS", "SLPr+BCTS"))
                   + tuple(f"x20:{n}+{dec}" for n in ("Gplain", "Gplain+BCTS"))
                   + tuple(f"x23:{n}+{dec}" for n in (HSSL, f"{HSSL}+BCTS")))
        main_ep = AV.as_main(ep, f"x23:{a}")
        out[a] = {"vs full+C+hsU": X15.brief(A.criterion(main_ep, full_set + part_c_arms + hs_u)),
                  "vs full+C+hsU+matched(same decoder)": X15.brief(
                      A.criterion(main_ep, full_set + part_c_arms + hs_u + matched))}
    (MIG / "X23_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("EM", X18.EM_STATS)
    for r, w in out["mean_weights"].items():
        print(f"{r:14s}", w)
    for a, v in out["yearly"].items():
        print(f"{a:34s}", v)
    for a in sorted(a for a in arms if not a.startswith(HSSL)):
        print(a)
        for label, crit in out[a].items():
            print("   ", label, crit)


if __name__ == "__main__":
    main()
