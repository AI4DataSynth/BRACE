"""Baseline completion part A: MAP-EM on the baselines (A1, component parity) and the label-shift estimator block on
v4's own posteriors (A2). Development years 2019-2022 only.

    .venv/bin/python scripts/step4a_parity.py --data-dir upstream/interbank/datasets --year 2019 \\
        --tgar frozen/SOTA_v4_20260924/inputs/tgar_last_logp.npz --output-dir runs/step4a_<ts> \\
        --v16 frozen/SOTA_v4_20260924/selection/vehicle16_full.json \\
        --v20 frozen/SOTA_v4_20260924/selection/vehicle20_s1234_2019.json --eval-tgar <run>/eval_tgar.npz

The frozen v4 package is imported through its driver's pinned-hash check and is not changed. For every cell the
driver's own method.predict_cell runs first (all v1-v4 arms); then every base's query posteriors are formed and
checked against that base's B+ prediction, and only then are the new arms computed. Checks, each to the bit on
Macro-F1, accuracy and the prediction hash, every cell (a failure stops the run):
  v1's arms against the --v16 record; every v4 arm against the --v20 record (as the frozen driver's check_v20), and
  support_LR+D100 = v4-abl-P-T, LS6-c10/30/300/1000 = v4-alpha10/30/300/1000;
  LS6-c100 = SL+PT+D (v4), LS0 = SL+PT, each base's +Dinf = its B+ arm.
TGAR+R1/TGAR+R2 (+Dinf) are checked against eval_tgar's predictions for agreement only, since eval_tgar's LR fits ran
on another machine: the run stops if a cell agrees on fewer than 99% of its query banks or the year's disagreement
exceeds 0.1%; the agreement of every cell is recorded.
LS-8's 216 weight triples are scored per cell (Macro-F1, accuracy); the posteriors are saved so that the selected
triple's predictions can be recomputed. Query labels reach nothing but the scoring and the oracle arm LS9.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

FROZEN_DIR = (Path(__file__).resolve().parents[1] / "frozen" / "SOTA_v4_20260924").resolve()
sys.path.insert(0, str(FROZEN_DIR))
import sota_v4_frozen as F  # noqa: E402  (the frozen driver; frozen_modules() checks the pinned hashes first)

REGISTRATION_SHA256 = "092f0a99e92a87178fa60e349d2a8a2ca0e429c056662d75aeb6227a190aace4"
ADDENDUM1_SHA256 = "054187e179ac0af353d251e4a58917501ec2815e6ada3fe08d4441825d52e487"
MIN_CELL_AGREEMENT = 0.99
MAX_YEAR_DISAGREEMENT = 0.001
EVAL_TGAR_SHA256 = "342e724743b8d10ec445060c843dc4d25b480b9f1b9e44c7e5652b38430a4efa"
CS = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
"""Pseudo-counts per class; c = infinity (prior fixed at uniform) is the base's own argmax, arm +Dinf."""
BASES = ("persistence+R", "support_LR", "P", "M2", "TGAR+R1", "TGAR+R2")
DELTAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
WEIGHTS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
TRIPLES = tuple(itertools.product(WEIGHTS, repeat=3))
UNIFORM = np.full(4, 0.25)
RENAMED_V20 = {"support_LR+D100": "v4-abl-P-T", "LS6-c10": "v4-alpha10", "LS6-c30": "v4-alpha30",
               "LS6-c300": "v4-alpha300", "LS6-c1000": "v4-alpha1000"}


def c_name(c: float) -> str:
    return f"{c:g}"


def arm_names() -> list[str]:
    names = [f"{b}+D{c_name(c)}" for b in BASES for c in CS] + [f"{b}+Dinf" for b in BASES]
    names += ["LS0", "LS1-EM", "LS2-BCTS", "LS3-BBSE", *(f"LS4-RLLS-{d:g}" for d in DELTAS), "LS5-MAPLS",
              *(f"LS6-c{c_name(c)}" for c in CS), "LS6-cinf", *(f"LS7-tau{t:g}" for t in TAUS), "LS9-oracle"]
    return names


# ------------------------------------------------------------------------------------------------ posteriors
def lr_proba(x: np.ndarray, ys: np.ndarray, support: np.ndarray, query: np.ndarray, *, balanced: bool,
             scale: bool) -> np.ndarray:
    """mainline_m1.fit_lr's model (same arguments), its query posteriors instead of its predictions."""
    if (ys < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    xs, xq = x[support], x[query]
    if scale:
        scaler = StandardScaler().fit(xs)
        xs, xq = scaler.transform(xs), scaler.transform(xq)
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced" if balanced else None).fit(xs, ys)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return clf.predict_proba(xq)


def map_em(post: np.ndarray, c: float, v3) -> tuple[np.ndarray, np.ndarray, int, bool]:
    return v3.em_prior_dirichlet(post, UNIFORM, np.full(4, c))


def reweight(post: np.ndarray, q: np.ndarray) -> np.ndarray:
    w = post * (q / UNIFORM)
    return w / w.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------------------- label-shift estimators
def cross_fitted(sl: np.ndarray, ys: np.ndarray, support: np.ndarray, v2) -> np.ndarray:
    """Out-of-fold SL+PT posteriors on the support (StratifiedKFold(5, shuffle, random_state 0))."""
    out = np.zeros((len(support), 4))
    xs = sl[support]
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(xs, ys):
        out[test] = v2.sl_fit(xs[train], ys[train]).predict_proba(xs[test])
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def bcts_fit(post_oof: np.ndarray, ys: np.ndarray) -> tuple[float, np.ndarray]:
    """Bias-corrected temperature scaling: softmax(log p / T + b), b_0 = 0, by minimum NLL."""
    logp = np.log(np.clip(post_oof, 1e-12, 1.0))

    def nll(theta):
        t, b = math.exp(theta[0]), np.concatenate(([0.0], theta[1:]))
        z = logp / t + b
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(-(z[np.arange(len(ys)), ys] - lse).mean())

    res = minimize(nll, np.zeros(4), method="L-BFGS-B")
    return math.exp(res.x[0]), np.concatenate(([0.0], res.x[1:]))


def soft_confusion(post_oof: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """C[i, j] = (1/n) sum over the cross-fitted support of p(yhat = i | x) 1[y = j]."""
    return post_oof.T @ np.eye(4)[ys] / len(ys)


def q_from_weights(w: np.ndarray) -> np.ndarray:
    q = np.clip(UNIFORM * w, 0.0, None)
    return q / q.sum() if q.sum() > 0 else UNIFORM.copy()


def bbse(conf: np.ndarray, mu: np.ndarray) -> np.ndarray:
    try:
        w = np.linalg.solve(conf, mu)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(conf, mu, rcond=None)[0]
    return q_from_weights(w)


def rlls(conf: np.ndarray, mu: np.ndarray, delta: float) -> np.ndarray:
    """theta = argmin ||C theta - b||_2 + delta ||theta||_2, b = mu - C 1 (convex; smoothed norms, L-BFGS-B)."""
    b = mu - conf @ np.ones(4)

    def f(theta):
        return math.sqrt(float(np.sum((conf @ theta - b) ** 2)) + 1e-18) + delta * math.sqrt(
            float(np.sum(theta ** 2)) + 1e-18)

    res = minimize(f, np.zeros(4), method="L-BFGS-B")
    return q_from_weights(1.0 + res.x)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    q = q + 1e-8
    return float(np.sum(np.where(p != 0, p * np.log(np.where(p != 0, p, 1.0) / q), 0.0)))


def mapls(post: np.ndarray) -> tuple[np.ndarray, float]:
    """MAPLS (Ye et al. 2024) with its own lambda rule, re-implemented; the source prior is uniform here, so its
    SU_conf would be exactly 1 and lam_inv(0.5, 1) would divide by zero: SU_conf is capped at 1 - 1e-6."""
    pz = UNIFORM

    def em(lam: float, prior: np.ndarray) -> np.ndarray:
        qz = pz.copy()
        w = qz / pz
        for _ in range(100):
            probs = post * w
            probs = probs / probs.sum(axis=1, keepdims=True)
            qz = lam * probs.mean(axis=0) + (1 - lam) * prior
            qz = qz / qz.sum()
            w = qz / pz
        return qz

    def lam_inv(dpq: float, lam: float) -> float:
        return (1 / (1 - lam) - 1) / dpq

    def lam_forward(dpq: float, gamma: float) -> float:
        return gamma * dpq / (1 + gamma * dpq)

    q_prior = UNIFORM
    qz_pred = em(1.0, np.zeros(4))
    tu, ts, su = kl(qz_pred, q_prior), kl(qz_pred, pz), kl(pz, q_prior)
    su_conf = min(1 - lam_forward(su, lam_inv(0.5, 0.2)), 1 - 1e-6)
    tu_conf = lam_forward(tu, lam_inv(0.5, su_conf))
    ts_conf = lam_forward(ts, lam_inv(0.5, su_conf))
    lam = float(0.9 * tu_conf + 0.1 * (1 - ts_conf))
    return em(lam, q_prior), lam


# ------------------------------------------------------------------------------------------------------ run
def run(m, method, v1, v2, v3, data_dir: Path, tgar_path: Path, year: int, eval_tgar) -> tuple[dict, dict]:
    from sklearn.preprocessing import MinMaxScaler

    names = arm_names()
    frames = m.Frames(data_dir)
    tgar, tgar_meta = F.load_tgar(tgar_path, frames.ids, year)
    train_q = m.training_quarters(year, F.FROZEN["window"])
    models = {rs: m.fit_p(frames, train_q, F.FROZEN["variant"], rs) for rs in m.MODEL_SEEDS}
    cells, arrays, tgar_agreement = [], {}, []
    for t in m.quarters_of(year):
        prev_q = m.previous_quarter(t)
        prev, truth_all = frames.y(prev_q), frames.y(t)
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        inputs = m.p_inputs(frames, t, F.FROZEN["variant"])
        probas = {rs: model.predict_proba(inputs) for rs, model in models.items()}
        logps = {rs: np.log(np.clip(p, 1e-6, 1.0)) for rs, p in probas.items()}
        arrays[f"truth__{t}"] = truth_all.astype(np.int8)
        arrays[f"prev__{t}"] = prev.astype(np.int8)
        onehot = m.EYE[prev]
        for seed in m.SUPPORT_SEEDS:
            episode = m.make_episode(data_dir, t, seed, history=0)
            support, query = np.asarray(episode["support"]), np.asarray(episode["query"])
            if not (np.array_equal(episode["source"]["ids"], frames.ids)
                    and np.array_equal(episode["target"]["y"], truth_all)
                    and np.array_equal(episode["source"]["y"], prev)):
                raise RuntimeError(f"{t}/{seed}: episode rows or labels differ from the frames")
            if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
                raise RuntimeError(f"{t}/{seed}: support/query is not a partition")
            visible = truth_all.copy()
            visible[query] = -1
            truth = truth_all[query]
            ys = visible[support]
            arrays[f"support__{t}__{seed}"] = support
            arrays[f"query__{t}__{seed}"] = query
            for rs in m.MODEL_SEEDS:
                lp = logps[rs]
                logp_tgar = tgar[(t, method.TGAR_SEED[rs])]
                preds, diagnostics = method.predict_cell(lp, logp_tgar, prev, x_mm, visible, support, query)
                # ---- A1: every base's query posteriors, checked against its B+ prediction
                lp_t = logp_tgar                                   # eval_tgar's lp_all[-1]: the raw export
                posts = {
                    "persistence+R": lr_proba(onehot, ys, support, query, balanced=False, scale=True),
                    "support_LR": lr_proba(np.hstack([x_mm, onehot]), ys, support, query, balanced=True,
                                           scale=False),
                    "P": probas[rs][query],
                    "M2": v1.r2_posteriors(np.hstack([lp, onehot]), ys, support, query),
                    "TGAR+R1": lr_proba(lp_t, ys, support, query, balanced=False, scale=True),
                    "TGAR+R2": lr_proba(np.hstack([lp_t, onehot]), ys, support, query, balanced=False, scale=True),
                }
                new: dict[str, np.ndarray] = {}
                diag: dict = {}
                for b, post in posts.items():
                    new[f"{b}+Dinf"] = post.argmax(axis=1)
                    for c in CS:
                        prior, adjusted, it, conv = map_em(post, c, v3)
                        new[f"{b}+D{c_name(c)}"] = adjusted.argmax(axis=1)
                        diag[f"{b}+D{c_name(c)}"] = {"prior": prior.tolist(), "iterations": it, "converged": conv}
                for b in ("persistence+R", "support_LR", "P", "M2"):
                    if not np.array_equal(new[f"{b}+Dinf"], preds[b]):
                        raise RuntimeError(f"{t}/{seed}/{rs}: {b}'s posteriors do not give its B+ prediction")
                for b in ("TGAR+R1", "TGAR+R2"):                  # agreement only: eval_tgar ran on another machine
                    theirs = eval_tgar[f"pred__{b}__{t}__{rs}__{seed}"].astype(np.int64)
                    agree = float((new[f"{b}+Dinf"] == theirs).mean())
                    tgar_agreement.append({"cell": [t, rs, seed], "arm": b, "agree": agree,
                                           "disagree_banks": int((new[f"{b}+Dinf"] != theirs).sum()),
                                           "query": int(len(query)),
                                           "mf1_diff": m.macro_f1(new[f"{b}+Dinf"], truth) - m.macro_f1(theirs, truth)})
                    if agree < MIN_CELL_AGREEMENT:
                        raise RuntimeError(f"{t}/{seed}/{rs}: {b} agrees with eval_tgar on only {agree:.4f}")
                # ---- A2: label-shift estimators on SL+PT's posteriors
                sl = np.hstack([x_mm, onehot, lp, v2.tgar_input(logp_tgar)])
                post = v2.sl_fit(sl[support], ys).predict_proba(sl[query])
                if not np.array_equal(post.argmax(axis=1), preds["SL+PT"]):
                    raise RuntimeError(f"{t}/{seed}/{rs}: the SL+PT posteriors do not give SL+PT")
                new["LS0"] = post.argmax(axis=1)
                for c in CS:
                    prior, adjusted, it, conv = map_em(post, c, v3)
                    new[f"LS6-c{c_name(c)}"] = adjusted.argmax(axis=1)
                    diag[f"LS6-c{c_name(c)}"] = {"prior": prior.tolist(), "iterations": it, "converged": conv}
                new["LS6-cinf"] = new["LS0"]
                if not np.array_equal(new["LS6-c100"], preds[method.MAIN]):
                    raise RuntimeError(f"{t}/{seed}/{rs}: MAP-EM (100) here is not v4")
                new["LS1-EM"] = new["LS6-c0"]
                q_em = np.asarray(diag["LS6-c0"]["prior"])
                for tau in TAUS:
                    new[f"LS7-tau{tau:g}"] = reweight(post, q_em ** tau / np.sum(q_em ** tau)).argmax(axis=1)
                oof = cross_fitted(sl, ys, support, v2)
                temp, bias = bcts_fit(oof, ys)
                post_cal = softmax(np.log(np.clip(post, 1e-12, 1.0)) / temp + bias)
                prior_b, adj_b, it_b, conv_b = map_em(post_cal, 0.0, v3)
                new["LS2-BCTS"] = adj_b.argmax(axis=1)
                conf, mu = soft_confusion(oof, ys), post.mean(axis=0)
                q_bbse = bbse(conf, mu)
                new["LS3-BBSE"] = reweight(post, q_bbse).argmax(axis=1)
                q_rlls = {}
                for d in DELTAS:
                    q_rlls[d] = rlls(conf, mu, d)
                    new[f"LS4-RLLS-{d:g}"] = reweight(post, q_rlls[d]).argmax(axis=1)
                q_mapls, lam = mapls(post)
                new["LS5-MAPLS"] = reweight(post, q_mapls).argmax(axis=1)
                q_true = np.bincount(truth, minlength=4) / len(truth)
                new["LS9-oracle"] = reweight(post, q_true).argmax(axis=1)   # analysis only: reads query labels
                ls8 = []
                for triple in TRIPLES:
                    pred = (post * np.array((1.0, *triple))).argmax(axis=1)
                    ls8.append((m.macro_f1(pred, truth), float((pred == truth).mean())))
                diag.update({"LS2-BCTS": {"T": temp, "b": bias.tolist(), "prior": prior_b.tolist(),
                                          "iterations": it_b, "converged": conv_b},
                             "LS3-BBSE": {"q": q_bbse.tolist()},
                             "LS4-RLLS": {f"{d:g}": q_rlls[d].tolist() for d in DELTAS},
                             "LS5-MAPLS": {"q": q_mapls.tolist(), "lambda": lam},
                             "LS9-oracle": {"q": q_true.tolist()}})
                preds.update(new)
                arms = {a: m.score(preds[a], truth) for a in (*method.ARMS, *names)}
                cells.append({"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                              "tgar_seed": method.TGAR_SEED[rs], "arms": arms, "diagnostics": diagnostics,
                              "new_diagnostics": diag, "ls8_scores": ls8})
                for a in names:
                    arrays[f"pred__{a}__{t}__{rs}__{seed}"] = preds[a].astype(np.int8)
                arrays[f"post_slpt__{t}__{rs}__{seed}"] = post
                arrays[f"oof_slpt__{t}__{rs}__{seed}"] = oof
                for b, pb in posts.items():
                    arrays[f"post__{b}__{t}__{rs}__{seed}"] = pb
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    disagree = sum(a["disagree_banks"] for a in tgar_agreement) / sum(a["query"] for a in tgar_agreement)
    if disagree > MAX_YEAR_DISAGREEMENT:
        raise RuntimeError(f"{year}: TGAR+R1/R2 disagree with eval_tgar on {disagree:.2e} of the query predictions")
    record = {"method": "baseline completion part A (A1 component parity, A2 label-shift block)",
              "registration_sha256": REGISTRATION_SHA256, "addendum1_sha256": ADDENDUM1_SHA256,
              "tgar_agreement": {"year_disagreement": disagree, "cells": tgar_agreement},
              "frozen": F.FROZEN, "year": year,
              "training_quarters": train_q, "tgar": tgar_meta, "arms": names, "bases": list(BASES),
              "pseudo_counts": list(CS), "deltas": list(DELTAS), "taus": list(TAUS),
              "ls8_triples": [list(tr) for tr in TRIPLES],
              "p_iterations": {str(rs): int(model.n_iter_) for rs, model in models.items()}, "cells": cells}
    return record, arrays


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tgar", type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--v16", type=Path, required=True)
    p.add_argument("--v20", type=Path, required=True)
    p.add_argument("--eval-tgar", type=Path, required=True)
    args = p.parse_args(argv)
    F.check_year(args.year)
    F.verify_records(args.year, None, args.v20)
    if F.sha256_file(args.eval_tgar) != EVAL_TGAR_SHA256:
        raise SystemExit(f"{args.eval_tgar} is not eval_tgar's pinned export")
    m, method = F.frozen_modules()
    import sota_method as v1
    import sota_v2_method as v2
    import sota_v3_method as v3
    for mod in (v1, v2, v3):
        if Path(mod.__file__).resolve().parent != FROZEN_DIR:
            raise SystemExit(f"{mod.__name__} came from {mod.__file__}, not from the frozen copy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"step4a_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    data_before = F.data_files(args.data_dir, args.year)
    with np.load(args.eval_tgar) as z:
        eval_tgar = {k: z[k] for k in z.files if k.startswith(("pred__TGAR+R1__", "pred__TGAR+R2__"))
                     and f"__{args.year}Q" in k}
    record, arrays = run(m, method, v1, v2, v3, args.data_dir, args.tgar, args.year, eval_tgar)
    record["check_v16"] = F.check(record["cells"], args.year, args.v16, v1.ARMS)
    record["check_v20"] = F.check(record["cells"], args.year, args.v20, method.ARMS, F.V20_NAMES)
    record["check_v20_extra"] = F.check(record["cells"], args.year, args.v20, tuple(RENAMED_V20), RENAMED_V20)
    for name in ("check_v16", "check_v20", "check_v20_extra"):
        if record[name]["checked"] != len(record["cells"]):
            raise RuntimeError(f"{name}: {record[name]['checked']} of {len(record['cells'])} cells compared")
    record["modules"] = {name: F.sha256_file(FROZEN_DIR / name) for name in (*F.PINNED, "sota_v4_frozen.py")}
    record["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record["eval_tgar_sha256"] = EVAL_TGAR_SHA256
    record["data"] = F.data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    record["environment"] = F.environment()
    record["started_at_utc"] = started_at
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = F.sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "check_v16": record["check_v16"]["checked"],
                      "check_v20": record["check_v20"]["checked"],
                      "check_v20_extra": record["check_v20_extra"]["checked"], "seconds": record["seconds"]}),
          flush=True)
    return record


if __name__ == "__main__":
    main()
