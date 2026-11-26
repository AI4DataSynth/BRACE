"""Exploration X21 (development years; exploratory, not pre-specified): X18's weight rules on the graph-free stacks
G7H1 (X16) and G8 (X20). Weights by
   oofgrid  the super learner's grid on the support's out-of-fold rows (analyze_v8.weights_vectorised): X16's and X20's
            rule, so its arms must reproduce X16's G7H1 and X20's G8grid episode by episode (checked);
   oof      EM on the same rows (X18's weights_weighted);
   lastq    EM on quarter t-1's query rows against the public Y_(t-1), class-balanced;
   both     the two sets together, each set's balanced mean loss weighted one half.
2019Q1 falls back to oof (no saved 2018Q4 episode). Then BCTS and X15's decoders. The graph-free components' query and
out-of-fold posteriors are built exactly as X20 builds them and cached in x21_components.npz (reused when present).
Read against the full set U part C U X13's hs arms, and + the matched arms under the same decoder.

    python reports/migration/explore_x21_graph_free_lastq.py <node files dir> <X2 out dir> <part C run dir> <X8 out dir>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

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
import explore_x2_local as X2  # noqa: E402

YEARS = X2.YEARS
RUNS = X2.RUNS
MIG = ROOT / "reports" / "migration"
G7H1 = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1")
STACKS = {"G7H1": G7H1, "G8": G7H1 + ("Gplain",)}
COMPONENTS = STACKS["G8"]
GPLAIN_CONFIG = "47"
RULES = ("oofgrid", "oof", "lastq", "both")


def build(nodes_dir: Path, x2: Path, part_c: Path, x8: Path) -> dict:
    """Every graph-free component's query and out-of-fold posteriors per episode, as X20 builds them."""
    sel_b = json.loads((RUNS / "step4b_20260924_220902" / "selected.json").read_text(encoding="utf-8"))
    if str(sel_b["families"]["plain"]["arms"]["G+R2+D*"]["config"]) != GPLAIN_CONFIG:
        raise SystemExit("part B's selected plain configuration is not 47")
    with np.load(AV.DEFAULT_TGAR) as z:
        ids = z["ids"].astype(np.int64)
    _, part_a = A.load_part_a(RUNS / "step4a_20260924_183349")
    comps: dict = {}
    for y in YEARS:
        pa = part_a[y]
        v7 = np.load(RUNS / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8_rec = json.loads((RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}.json").read_text(encoding="utf-8"))
        v8 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        t2_rec = json.loads((RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier2_{y}.json").read_text(encoding="utf-8"))
        t2 = np.load(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier2_{y}_arrays.npz")
        if A.sha256(RUNS / "sota_v8_20260925_025033" / "out" / f"v8_tier2_{y}_arrays.npz") != t2_rec["arrays_sha256"]:
            raise SystemExit(f"{y}: v8 tier 2's arrays are not its record's")
        b_npz = RUNS / "step4b_20260924_220902" / "out" / f"final_plain_{y}_arrays.npz"
        if A.sha256(b_npz) != t2_rec["part_b_arrays_sha256"]["plain"]:
            raise SystemExit(f"{y}: not the part B arrays v8 tier 2 read")
        part_b = np.load(b_npz)
        nodes = A8.Nodes(nodes_dir, v8_rec["data"], "b23877d_{q}.csv", ids)
        tab = {st: np.load(RUNS / "step4b_20260924_220902" / "out" / f"tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        xo = {st: np.load(x2 / f"x2_tabpfn_{st}_{y}_arrays.npz") for st in ("lag", "sl")}
        x2_folds = {k: xo["lag"][k] for k in xo["lag"].files if k.startswith("fold__")}
        hs_o, hs_q = X14.load_hs(x8, part_c, "hs1", y, x2_folds)
        for cell in v8_rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            key = f"{t}__{rs}__{s}"
            support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
            truth_all, prev = pa[f"truth__{t}"].astype(np.int64), pa[f"prev__{t}"].astype(np.int64)
            ys = truth_all[support]
            onehot = np.eye(4)[prev]
            x_mm = MinMaxScaler().fit_transform(nodes.x(A8.previous_quarter(t)))
            q, o = {}, {}
            for name, p_all in (("SLP0", v7[f"p_all__{t}__{rs}"]), ("SLPr", v8[f"p_rec_all__{t}__{rs}"])):
                sl = np.hstack([x_mm, onehot, np.log(np.clip(np.asarray(p_all, np.float64), 1e-6, 1.0))])
                q[name] = A8.sl_model(sl[support], ys, sl[query])
                o[name] = A8.own_oof(A8.sl_model, sl[support], ys)
            g = np.hstack([np.log(np.clip(part_b[f"post__{GPLAIN_CONFIG}__{t}__{rs}"], 1e-6, 1.0)), onehot])
            q["Gplain"], o["Gplain"] = AV.scaled_lr(g[support], ys, g[query]), t2[f"oof__Gplain__{key}"]
            q.update({"M2_0": pa[f"post__M2__{key}"], "M2r": v8[f"post__M2r__{key}"]})
            o.update({"M2_0": v7[f"oof__M2__{key}"], "M2r": v8[f"oof__M2r__{key}"]})
            for st in ("lag", "sl"):
                q[f"TabPFN-{st}"] = tab[st][f"post__TabPFN-{st}__{key}"]
                o[f"TabPFN-{st}"] = xo[st][f"oof__TabPFN-{st}__{key}"]
            q["TabPFN-hs1"], o["TabPFN-hs1"] = hs_q[key], hs_o[key]
            for n in COMPONENTS:
                comps[f"q__{n}__{key}"] = np.asarray(q[n], np.float64)
                comps[f"o__{n}__{key}"] = np.asarray(o[n], np.float64)
            comps[f"truth__{key}"] = truth_all[query]
            comps[f"ys__{key}"] = ys
        print(y, "components built", flush=True)
    return comps


def main() -> None:
    nodes_dir, x2, part_c, x8 = (Path(a) for a in sys.argv[1:5])
    cache = MIG / "x21_components.npz"
    if cache.exists():
        with np.load(cache) as z:
            comps = {k: z[k] for k in z.files}
        print("components from the cache", A.sha256(cache), flush=True)
    else:
        comps = build(nodes_dir, x2, part_c, x8)
        np.savez_compressed(cache, **comps)
        print("components cached", A.sha256(cache), flush=True)
    arms: dict = {}
    chosen: dict = {}
    for k in sorted(k for k in comps if k.startswith("truth__")):
        key = k.split("__", 1)[1]
        t, rs, s = key.split("__")
        k3 = (t, int(rs), int(s))
        truth, ys = comps[k].astype(np.int64), comps[f"ys__{key}"].astype(np.int64)
        prev_key = f"{X18.previous(t)}__{rs}__{s}"
        has_prev = f"truth__{prev_key}" in comps
        for name, members in STACKS.items():
            o = [comps[f"o__{n}__{key}"] for n in members]
            rules = {"oofgrid": A8.weights_vectorised(o, ys), "oof": X18.weights_weighted(o, ys, np.ones(len(ys)))}
            if has_prev:
                prev_q = [comps[f"q__{n}__{prev_key}"] for n in members]
                prev_y = comps[f"truth__{prev_key}"].astype(np.int64)
                rules["lastq"] = X18.weights_weighted(prev_q, prev_y, X18.balanced(prev_y))
                w_s, w_p = X18.balanced(ys), X18.balanced(prev_y)
                rules["both"] = X18.weights_weighted([np.vstack([a, b]) for a, b in zip(o, prev_q)],
                                                     np.concatenate([ys, prev_y]),
                                                     np.concatenate([w_s / w_s.sum(), w_p / w_p.sum()]))
            else:
                rules["lastq"] = rules["both"] = rules["oof"]
            for rule in RULES:
                w = rules[rule]
                chosen.setdefault(f"{name}/{rule}", {})[k3] = w
                post_q = sum(wj * comps[f"q__{n}__{key}"] for wj, n in zip(w, members))
                post_o = sum(wj * oo for wj, oo in zip(w, o))
                X15.decoders(X14.bcts(post_q, post_o, ys), truth, f"{name}W{rule}+BCTS", k3, arms)
        if k3[1] == 2 and k3[2] == 45:
            print(t, "done", flush=True)
    (MIG / "x21_arms.pkl").write_bytes(pickle.dumps({"arms": arms, "weights": chosen}))
    x16 = pickle.loads((MIG / "x16_arms.pkl").read_bytes())["arms"]
    x20 = pickle.loads((MIG / "x20_arms_grid.pkl").read_bytes())["arms"]
    repro = {}
    for dec in X15.DECODERS:
        for mine, ref in ((f"G7H1Woofgrid+BCTS+{dec}", x16[f"G7H1+BCTS+{dec}"]),
                          (f"G8Woofgrid+BCTS+{dec}", x20[f"G8grid+BCTS+{dec}"])):
            if set(arms[mine]) != set(ref):
                raise SystemExit(f"{mine}: not the same episodes as the reference")
            repro[mine] = max(abs(arms[mine][k][0] - ref[k][0]) for k in ref)
    print("reproduction of X16 / X20 (max |MF1 diff|):", repro)
    if max(repro.values()) != 0.0:
        raise SystemExit("the oofgrid arms do not reproduce X16 / X20")
    ep, full_set, part_c_arms = X14.comparison(part_c)
    x13 = pickle.loads((MIG / "x13_arms.pkl").read_bytes())
    x15 = pickle.loads((MIG / "x15_arms_hs1.pkl").read_bytes())
    for prefix, src in (("x13", x13), ("x15", x15), ("x16", x16), ("x20", x20), ("x21", arms)):
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    stars = {st: X14.u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    x15_matched = [n for n in {a.rsplit("+", 1)[0] for a in x15} if n.split("+")[0] not in X15.CANDIDATE_STACKS]
    out: dict = {"reproduction": repro, "em_stats": dict(X18.EM_STATS),
                 "mean_weights": {r: dict(zip(STACKS[r.split("/")[0]], np.mean(list(w.values()), axis=0).round(3).tolist()))
                                  for r, w in chosen.items()}}
    means = {a: float(np.mean([v[0] for v in eps.values()])) for a, eps in arms.items()}
    out["yearly"] = {a: {str(y): round(float(np.mean([v[0] for (t, _, _), v in arms[a].items() if int(t[:4]) == y])), 4)
                         for y in YEARS} for a in sorted(arms, key=lambda a: -means[a])}
    for a in sorted(arms):
        dec = a.rsplit("+", 1)[1]
        matched = (tuple(f"x15:{n}+{dec}" for n in x15_matched)
                   + tuple(f"x16:{n}+{dec}" for n in ("SLP0", "SLPr", "SLP0+BCTS", "SLPr+BCTS"))
                   + tuple(f"x20:{n}+{dec}" for n in ("Gplain", "Gplain+BCTS")))
        main_ep = AV.as_main(ep, f"x21:{a}")
        out[a] = {"vs full+C+hsU": X15.brief(A.criterion(main_ep, full_set + part_c_arms + hs_u)),
                  "vs full+C+hsU+matched(same decoder)": X15.brief(
                      A.criterion(main_ep, full_set + part_c_arms + hs_u + matched))}
    (MIG / "X21_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("EM", X18.EM_STATS)
    for r, w in out["mean_weights"].items():
        print(f"{r:14s}", w)
    for a, v in out["yearly"].items():
        print(f"{a:30s}", v)
    for a in sorted(arms):
        print(a)
        for label, crit in out[a].items():
            print("   ", label, crit)


if __name__ == "__main__":
    main()
