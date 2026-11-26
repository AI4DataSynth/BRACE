"""Stage-2 ablations of BRACE, recomputed from the stored component posteriors (no component is refitted).

    python experiments/stage2_ablation.py [--workers 4]

Each variant changes one part of stage 2 and keeps the rest: the calibration, the decoding, the rows the mixture
weights are fitted on, or the component set. The development years come from the development run and 2023 from the
held-out run (2023Q1's t-1 rows from that run's 2022Q4). Before any variant is scored, BRACE is recomputed on every
episode, once with the frozen stack_episode and once through this script's own path; both must give the stored
predictions exactly. The single-component variants are then compared with the matched arms of the arms records.
Writes results/ablation/stage2_ablation.json and stage2_ablation_preds.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen" / "BRACE_2023_20260928"))
import brace_stack as K  # noqa: E402

COMPONENTS = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "Gplain", "TabPFN-hssl")
TABPFN = ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hssl")
LR_BASED = ("SLP0", "SLPr", "M2_0", "M2r", "Gplain")
RUNS = {  # run directory, years read, years scored
    "dev": ("results/raw/runs/brace_dev_20260925_170858/out", (2019, 2020, 2021, 2022), (2019, 2020, 2021, 2022)),
    "2023": ("results/raw/runs/fdic_y2023_20260928_023517/pulled/brace/out", (2022, 2023), (2023,)),
}
ARMS = {"dev": "results/dev/arms_dev", "2023": "results/holdout2023/arms/arms_fdic_y2023"}
OUT = ROOT / "results" / "ablation"
C_PRIOR = 10.0
N_BINS = 15
SCORES = ("mf1", "acc", "nll", "brier", "ece", "nll_prior", "brier_prior", "ece_prior")


def drop(*names: str) -> tuple[str, ...]:
    return tuple(c for c in COMPONENTS if c not in names)


def variants() -> dict[str, tuple]:
    """name -> (components, weight rows, calibration, decoding); "brace" is the method itself."""
    v = {
        "brace": (COMPONENTS, "both", "bcts", "wopt10"),
        "no_bcts": (COMPONENTS, "both", "none", "wopt10"),
        "ts": (COMPONENTS, "both", "ts", "wopt10"),
        "bcts_argmax": (COMPONENTS, "both", "bcts", "argmax"),
        "bcts_mapem10_argmax": (COMPONENTS, "both", "bcts", "mapem10"),
        "plain_argmax": (COMPONENTS, "both", "none", "argmax"),
        "w_support": (COMPONENTS, "support", "bcts", "wopt10"),
        "w_prev": (COMPONENTS, "prev", "bcts", "wopt10"),
        "w_both_unbalanced": (COMPONENTS, "both_unbalanced", "bcts", "wopt10"),
        "w_equal": (COMPONENTS, "equal", "bcts", "wopt10"),
        "only_tabpfn": (TABPFN, "both", "bcts", "wopt10"),
        "only_lr": (LR_BASED, "both", "bcts", "wopt10"),
        "drop_recency": (drop("SLPr", "M2r"), "both", "bcts", "wopt10"),
        "drop_history_context": (drop("TabPFN-hs1", "TabPFN-hssl"), "both", "bcts", "wopt10"),
    }
    for c in COMPONENTS:
        v[f"drop_{c}"] = (drop(c), "both", "bcts", "wopt10")
    for c in COMPONENTS:
        v[f"single_{c}"] = ((c,), "both", "bcts", "wopt10")
    return v


VARIANTS = variants()
MATCHED = {f"single_{c}": f"{c}+BCTS+Wopt10" for c in COMPONENTS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def previous_quarter(t: str) -> str:
    y, q = int(t[:4]), int(t[-1])
    return f"{y - 1}Q4" if q == 1 else f"{y}Q{q - 1}"


def mean(xs) -> float:
    """Left-to-right mean (Python >= 3.12's sum() of floats is compensated)."""
    total = 0.0
    for x in xs:
        total += x
    return total / len(xs)


# ------------------------------------------------------------------------------------------ inputs
def check_run(run: str) -> dict:
    """The run's array files against their records and against the inputs its stage-2 record names."""
    base = ROOT / RUNS[run][0]
    stack = json.loads((base / "brace_frozen.json").read_text(encoding="utf-8"))
    if tuple(stack["components"]) != COMPONENTS:
        raise SystemExit(f"{run}: the stage-2 record's components are {stack['components']}")
    files = {"brace_frozen_arrays.npz": stack["arrays_sha256"]}
    for y in RUNS[run][1]:
        for kind in ("cpu", "tabpfn"):
            rec = json.loads((base / f"{kind}_{y}.json").read_text(encoding="utf-8"))
            if rec["arrays_sha256"] != stack["inputs"][str(y)][kind]:
                raise SystemExit(f"{run}: {kind}_{y} is not the stage-2 input")
            files[f"{kind}_{y}_arrays.npz"] = rec["arrays_sha256"]
    for name, sha in files.items():
        if sha256_file(base / name) != sha:
            raise SystemExit(f"{run}: {name} is not the file its record names")
    scored = sorted(k for k in stack["episodes"] if int(k[:4]) in RUNS[run][2])
    return {"dir": RUNS[run][0], "files": files, "episodes": scored}


_DATA: dict = {}


def load_run(run: str) -> None:
    """Worker initializer: the run's component posteriors, labels and stored BRACE predictions."""
    base = ROOT / RUNS[run][0]
    data = {}
    for y in RUNS[run][1]:
        for kind in ("cpu", "tabpfn"):
            with np.load(base / f"{kind}_{y}_arrays.npz") as z:
                data.update({k: z[k] for k in z.files if k.split("__")[0] in ("q", "o", "ys", "truthq", "query")})
    with np.load(base / "brace_frozen_arrays.npz") as z:
        data.update({k: z[k] for k in z.files})
    _DATA.clear()
    _DATA.update(data)


def episode_inputs(key: str) -> tuple:
    t, rs, s = key.split("__")
    d = _DATA
    q_posts = [d[f"q__{n}__{key}"] for n in COMPONENTS]
    o_posts = [d[f"o__{n}__{key}"] for n in COMPONENTS]
    ys = d[f"ys__{t}__{s}"].astype(np.int64)
    p = previous_quarter(t)
    if f"q__{COMPONENTS[0]}__{p}__{rs}__{s}" in d:
        prev_posts = [d[f"q__{n}__{p}__{rs}__{s}"] for n in COMPONENTS]
        prev_y = d[f"truthq__{p}__{s}"].astype(np.int64)
    else:
        prev_posts, prev_y = None, None
    return q_posts, o_posts, ys, prev_posts, prev_y, d[f"truthq__{t}__{s}"].astype(np.int64)


# ------------------------------------------------------------------------------------------ stage 2
def weight_rows(o_posts: list, ys: np.ndarray, prev_posts: list | None, prev_y: np.ndarray | None, rows: str):
    """The rows the mixture weights are fitted on and their weights; without t-1 rows, BRACE's fallback."""
    if rows == "support" or prev_posts is None:
        return o_posts, ys, np.ones(len(ys))
    if rows == "both":
        return K.weight_problem(o_posts, ys, prev_posts, prev_y)
    if rows == "prev":
        return prev_posts, prev_y, K.balanced(prev_y)
    if rows == "both_unbalanced":
        return ([np.vstack([a, b]) for a, b in zip(o_posts, prev_posts)], np.concatenate([ys, prev_y]),
                np.concatenate([np.full(len(ys), 1.0 / len(ys)), np.full(len(prev_y), 1.0 / len(prev_y))]))
    raise ValueError(rows)


def temperature_only(post_q: np.ndarray, post_o: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """BCTS with the class biases held at 0: the same objective, solver, tolerances and gradient check."""
    logp = np.log(np.clip(post_o, K.EPS, 1.0))

    def nll(theta: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = K.bcts_nll_grad(np.concatenate([theta, np.zeros(3)]), logp, ys)
        return value, grad[:1]

    res = minimize(nll, np.zeros(1), jac=True, method="L-BFGS-B",
                   options={"gtol": K.BCTS_GTOL, "ftol": K.BCTS_FTOL, "maxiter": K.BCTS_MAXITER})
    grad = abs(float(nll(res.x)[1][0]))
    if not np.isfinite(grad) or grad > K.BCTS_CERT:
        raise RuntimeError(f"TS: final gradient {grad} above {K.BCTS_CERT} ({res.message})")
    temp = float(np.exp(-res.x[0]))
    return np.exp(log_softmax(np.log(np.clip(post_q, K.EPS, 1.0)) / temp, axis=1))


def stage2(spec: tuple, q_posts: list, o_posts: list, ys: np.ndarray, prev_posts: list | None,
           prev_y: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, list]:
    """One variant on one episode: the query prediction, the posterior it is decoded from, the mixture weights."""
    comps, rows, calibration, decoding = spec
    pick = [COMPONENTS.index(c) for c in comps]
    q = [q_posts[i] for i in pick]
    o = [o_posts[i] for i in pick]
    prev = None if prev_posts is None else [prev_posts[i] for i in pick]
    if rows == "equal":
        w = [1.0 / len(q)] * len(q)
    else:
        w = K.certified_weights(*weight_rows(o, ys, prev, prev_y, rows))[0]
    post_q = sum(wj * x for wj, x in zip(w, q))
    post_o = sum(wj * x for wj, x in zip(w, o))
    if calibration == "bcts":
        post = K.bcts_exact(post_q, post_o, ys)[0]
    elif calibration == "ts":
        post = temperature_only(post_q, post_o, ys)
    else:
        post = post_q
    if decoding == "wopt10":
        pred = K.wopt(post)[0]
    elif decoding == "argmax":
        pred = post.argmax(axis=1)
    else:
        pred = K.map_em(post, C_PRIOR)[1].argmax(axis=1)
    return pred, post, w


def prob_scores(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """NLL, multiclass Brier and top-label ECE (N_BINS equal-width bins)."""
    n = len(y)
    nll = float(-np.log(np.clip(p[np.arange(n), y], 1e-12, None)).mean())
    brier = float(((p - np.eye(4)[y]) ** 2).sum(axis=1).mean())
    conf, hit = p.max(axis=1), (p.argmax(axis=1) == y).astype(np.float64)
    bins = np.minimum((conf * N_BINS).astype(np.int64), N_BINS - 1)
    ece = 0.0
    for b in range(N_BINS):
        inside = bins == b
        if inside.any():
            ece += float(inside.mean()) * abs(float(hit[inside].mean()) - float(conf[inside].mean()))
    return nll, brier, ece


def reproduce(key: str) -> tuple[str, bool, bool]:
    q_posts, o_posts, ys, prev_posts, prev_y, _ = episode_inputs(key)
    stored = _DATA[f"pred__{key}"]
    frozen = K.stack_episode(q_posts, o_posts, ys, prev_posts, prev_y, "frozen")["pred"]
    own = stage2(VARIANTS["brace"], q_posts, o_posts, ys, prev_posts, prev_y)[0]
    return key, bool(np.array_equal(frozen.astype(np.int8), stored)), bool(np.array_equal(own.astype(np.int8), stored))


def score(key: str) -> tuple[str, np.ndarray, dict]:
    q_posts, o_posts, ys, prev_posts, prev_y, truth = episode_inputs(key)
    t, _, s = key.split("__")
    out = {}
    for name, spec in VARIANTS.items():
        pred, post, w = stage2(spec, q_posts, o_posts, ys, prev_posts, prev_y)
        prior = K.map_em(post, C_PRIOR)[1]
        values = [K.macro_f1(pred, truth), K.accuracy(pred, truth), *prob_scores(post, truth),
                  *prob_scores(prior, truth)]
        out[name] = (pred.astype(np.int8), values, [float(x) for x in w])
    return key, _DATA[f"query__{t}__{s}"], out


# ------------------------------------------------------------------------------------------ summaries
def yearly(episodes: dict) -> dict:
    """Per variant and year, every score's mean over the year's episodes."""
    out = {}
    for name, eps in episodes.items():
        years = sorted({k[:4] for k in eps})
        out[name] = {y: {s: mean([v[i] for k, v in eps.items() if k.startswith(y)]) for i, s in enumerate(SCORES)}
                     for y in years}
    return out


def cells(eps: dict, year: str, i: int) -> dict:
    """The 9 cell means (model seed x support seed, each over the year's quarters) of score i."""
    acc: dict = {}
    for key in sorted(eps):
        t, rs, s = key.split("__")
        if t.startswith(year):
            acc.setdefault(f"{rs}__{s}", []).append(eps[key][i])
    return {c: mean(x) for c, x in acc.items()}


def versus_brace(episodes: dict) -> dict:
    """Per variant and year, d = the variant's cell mean - BRACE's, for Macro-F1 and accuracy."""
    out = {}
    for name, eps in episodes.items():
        if name == "brace":
            continue
        out[name] = {}
        for y in sorted({k[:4] for k in eps}):
            row = {}
            for i, s in ((0, "mf1"), (1, "acc")):
                a, b = cells(eps, y, i), cells(episodes["brace"], y, i)
                d = [a[c] - b[c] for c in sorted(b)]
                row[s] = {"mean_d": mean(d), "cells_above": sum(x > 0 for x in d), "cells_below": sum(x < 0 for x in d),
                          "min_d": min(d), "max_d": max(d)}
            out[name][y] = row
    return out


def matched_check(preds: dict, queries: dict, keys: dict) -> dict:
    """Single-component variants against the arms records' matched arms, episode by episode."""
    out: dict = {}
    for run in RUNS:
        rec = json.loads((ROOT / f"{ARMS[run]}.json").read_text(encoding="utf-8"))
        with np.load(ROOT / f"{ARMS[run]}.npz") as z:
            for name, arm in MATCHED.items():
                row, same = rec["arm_order"].index(arm), 0
                for key in keys[run]:
                    t, _, s = key.split("__")
                    if not np.array_equal(z[f"query__{t}__{s}"], queries[key]):
                        raise SystemExit(f"{key}: the arms record's query rows differ from the run's")
                    same += int(np.array_equal(z[f"pred__{key}"][row], preds[key][name]))
                out.setdefault(name, {})[run] = {"arm": arm, "identical": same, "episodes": len(keys[run])}
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    stem = OUT / "stage2_ablation"
    if Path(f"{stem}.json").exists() or Path(f"{stem}_preds.npz").exists():
        raise SystemExit(f"{stem}: a record is never overwritten")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    started = time.monotonic()
    inputs = {run: check_run(run) for run in RUNS}
    keys = {run: inputs[run].pop("episodes") for run in RUNS}

    wrong = []
    for run in RUNS:
        with ProcessPoolExecutor(args.workers, initializer=load_run, initargs=(run,)) as pool:
            wrong += [(key, a, b) for key, a, b in pool.map(reproduce, keys[run]) if not (a and b)]
    if wrong:
        raise SystemExit(f"BRACE is not reproduced on {len(wrong)} episodes, e.g. {wrong[:5]}; nothing is scored")
    print(json.dumps({"reproduced": {run: len(keys[run]) for run in RUNS}}), flush=True)

    preds, queries, episodes, weights = {}, {}, {name: {} for name in VARIANTS}, {name: {} for name in VARIANTS}
    for run in RUNS:
        with ProcessPoolExecutor(args.workers, initializer=load_run, initargs=(run,)) as pool:
            for key, query, out in pool.map(score, keys[run]):
                queries[key] = query
                preds[key] = {name: v[0] for name, v in out.items()}
                for name, (_, values, w) in out.items():
                    episodes[name][key], weights[name][key] = values, w
    order = sorted(preds)
    for name in VARIANTS:
        episodes[name] = {k: episodes[name][k] for k in order}
        weights[name] = {k: weights[name][k] for k in order}
    matched = matched_check(preds, queries, keys)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{stem}_preds.npz",
                        **{f"pred__{name}__{k}": preds[k][name] for name in VARIANTS for k in order})
    record = {
        "variants": {name: {"components": list(c), "weight_rows": r, "calibration": cal, "decoding": dec}
                     for name, (c, r, cal, dec) in VARIANTS.items()},
        "scores": list(SCORES),
        "c_prior": C_PRIOR, "ece_bins": N_BINS,
        "reproduced": {run: len(keys[run]) for run in RUNS},
        "matched_check": matched,
        "yearly": yearly(episodes),
        "vs_brace": versus_brace(episodes),
        "episodes": episodes,
        "weights": weights,
        "inputs": inputs,
        "code": {"experiments/stage2_ablation.py": sha256_file(Path(__file__)),
                 "frozen/BRACE_2023_20260928/brace_stack.py": sha256_file(Path(K.__file__))},
        "preds_sha256": sha256_file(Path(f"{stem}_preds.npz")),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "system": platform.system(), "workers": args.workers},
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(stem.relative_to(ROOT)), "seconds": record["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
