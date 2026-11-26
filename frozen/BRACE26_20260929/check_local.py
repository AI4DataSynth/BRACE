"""SOTA brace reproduction check on the local machine, where X21 computed SLP0, SLPr and Gplain's query posteriors
(scikit-learn 1.6.1) and X25 stacked the cached components.

lr_components in compat mode, on the development inputs (P0, Prec and LightGBM 47 posteriors, part A's episodes, node
files checked against the v8 run's sha256), must reproduce the cached SLP0 and SLPr (query and out of fold) and Gplain
(query) bit for bit; M2_0, M2r and Gplain's out-of-fold differences are only reported, since those came from the GPU
machine's scikit-learn. stack_episode in compat mode must give X25's weights and G8SWbothcert+BCTS+Wopt10's Macro-F1
and accuracy on every episode.

    python check_local.py <development root> <node files dir> <output json>
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brace_components as V  # noqa: E402
import brace_stack as K  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
CACHE_SHA = "3e941c86f4b2e271bfb0754a4de9b846767a17f523b89a9562827a129d8da24d"
G8S = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "Gplain", "TabPFN-hssl")
EXCLUDED = {"index", "rank_next_quarter", "srisk_ratio", "srisk_value"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_npz(p: Path) -> dict:
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def node_x(nodes: Path, q: str, recorded: dict, ids: np.ndarray) -> np.ndarray:
    """analyze_v8.Nodes.x: the local copy of nodes/<q>.csv, checked against the v8 run's sha256."""
    if q > "2022Q3":
        raise SystemExit(f"node file {q} is not read here")
    path = nodes / f"b23877d_{q}.csv"
    if sha256(path) != recorded[f"nodes/{q}.csv"]:
        raise SystemExit(f"{path.name} is not the file the v8 run read")
    f = pd.read_csv(path).set_index("index").loc[ids]
    feats = [c for c in f.columns if c not in EXCLUDED]
    return f[feats].fillna(0.0).to_numpy(dtype=np.float32).astype(np.float64)


def main() -> None:
    root, nodes, target = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    runs, mig = root / "runs", root / "reports" / "migration"
    if sha256(mig / "x21_components.npz") != CACHE_SHA:
        raise SystemExit("not X21's component cache")
    cache = load_npz(mig / "x21_components.npz")
    with np.load(root / "frozen" / "SOTA_v4_20260924" / "inputs" / "tgar_last_logp.npz") as z:
        ids = z["ids"].astype(np.int64)                       # the bank order X21 used (bank order only)
    out: dict = {"lr": {}, "stack": {}}
    exact = {n: 0 for n in ("SLP0/q", "SLP0/o", "SLPr/q", "SLPr/o", "Gplain/q")}
    reported = {n: [] for n in ("M2_0/q", "M2_0/o", "M2r/q", "M2r/o", "Gplain/o")}
    total = 0
    hssl = {}
    for y in YEARS:
        pa = load_npz(runs / "step4a_20260924_183349" / "out" / f"step4a_{y}_arrays.npz")
        v7 = load_npz(runs / "sota_v7_20260924_230143" / "out" / f"v7_tier1_{y}_arrays.npz")
        v8_rec = json.loads((runs / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}.json").read_text(encoding="utf-8"))
        v8 = load_npz(runs / "sota_v8_20260925_025033" / "out" / f"v8_tier1_{y}_arrays.npz")
        pb = load_npz(runs / "step4b_20260924_220902" / "out" / f"final_plain_{y}_arrays.npz")
        for mode in ("query", "oof"):
            stem = runs / "explore_x22_20260925_133704" / "out" / f"x22_hssl_{mode}_n4_{y}"
            rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            if sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
                raise SystemExit(f"{stem}: not the arrays its record names")
            hssl.update({("q" if mode == "query" else "o", k.split("__", 2)[2]): v
                         for k, v in load_npz(Path(f"{stem}_arrays.npz")).items() if "TabPFN-hssl" in k})
        for cell in v8_rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            key = f"{t}__{rs}__{s}"
            support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
            truth_all, prev = pa[f"truth__{t}"].astype(np.int64), pa[f"prev__{t}"].astype(np.int64)
            ys = truth_all[support]
            x_mm = MinMaxScaler().fit_transform(node_x(nodes, V.m.previous_quarter(t), v8_rec["data"], ids))
            q, o = V.lr_components(v7[f"p_all__{t}__{rs}"], v8[f"p_rec_all__{t}__{rs}"], pb[f"post__47__{t}__{rs}"],
                                   x_mm, prev, support, query, ys, V.folds(ys), "compat")
            total += 1
            for n in ("SLP0", "SLPr"):
                exact[f"{n}/q"] += int(np.array_equal(q[n], cache[f"q__{n}__{key}"]))
                exact[f"{n}/o"] += int(np.array_equal(o[n], cache[f"o__{n}__{key}"]))
            exact["Gplain/q"] += int(np.array_equal(q["Gplain"], cache[f"q__Gplain__{key}"]))
            for n in ("M2_0", "M2r"):
                reported[f"{n}/q"].append(float(np.abs(q[n] - cache[f"q__{n}__{key}"]).max()))
                reported[f"{n}/o"].append(float(np.abs(o[n] - cache[f"o__{n}__{key}"]).max()))
            reported["Gplain/o"].append(float(np.abs(o["Gplain"] - cache[f"o__Gplain__{key}"]).max()))
        print(y, "lr checked", flush=True)
    out["lr"] = {"episodes": total, "bit_equal": exact,
                 "reported_max_abs_diff": {n: max(v) for n, v in reported.items()}}
    # the stack in compat mode against X25
    x25 = pickle.loads((mig / "x25_arms.pkl").read_bytes())
    x25_arm, x25_w = x25["arms"]["G8SWbothcert+BCTS+Wopt10"], x25["weights"]["G8S/bothcert"]
    keys = sorted(k.split("__", 1)[1] for k in cache if k.startswith("truth__"))
    quarters = sorted({k.split("__")[0] for k in keys})
    same_score = same_w = 0
    for key in keys:
        t, rs, s = key.split("__")

        def posts(kind: str, k: str) -> list:
            return [np.asarray(hssl[(kind, k)], np.float64) if n == "TabPFN-hssl" else cache[f"{kind}__{n}__{k}"]
                    for n in G8S]

        ys = cache[f"ys__{key}"].astype(np.int64)
        prev_t = V.m.previous_quarter(t)
        prev_key = f"{prev_t}__{rs}__{s}"
        prev_posts = posts("q", prev_key) if prev_t in quarters else None
        prev_y = cache[f"truth__{prev_key}"].astype(np.int64) if prev_t in quarters else None
        res = K.stack_episode(posts("q", key), posts("o", key), ys, prev_posts, prev_y, "compat")
        truth = cache[f"truth__{key}"].astype(np.int64)
        k3 = (t, int(rs), int(s))
        same_score += int((K.macro_f1(res["pred"], truth), K.accuracy(res["pred"], truth)) == tuple(x25_arm[k3]))
        same_w += int(np.array_equal(np.asarray(res["weights"]), np.asarray(x25_w[k3])))
    out["stack"] = {"episodes": len(keys), "score_equal_to_x25": same_score, "weights_equal_to_x25": same_w}
    ok = (all(v == total for v in exact.values()) and same_score == len(keys) == 144 and same_w == len(keys))
    out["passed"] = ok
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit("check A (local) failed")


if __name__ == "__main__":
    main()
