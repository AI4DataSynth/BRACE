"""Mainline M1: pooled-history P plus per-episode recalibration R, evaluated with the baseline arms on the same cells.

    python scripts/mainline_m1.py --data-dir upstream/interbank/datasets --year 2022 \\
        --variant lag --window last3 --recal R1 --jepa --output-dir runs/mainline_m1

P is a class-balanced HistGradientBoostingClassifier trained on every bank of every target quarter in the training
window, which ends before the evaluation year; R is StandardScaler + LogisticRegression fitted on the 400 support rows
(R1 inputs log p_P, R2 adds onehot Y_(t-1)). Query labels never enter a fit, and a canary refit on frames corrupted from the evaluation year on
must leave every prediction bit-identical.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from core_episode_protocol import load_quarter, load_quarter_features, make_episode, previous_quarter

EYE = np.eye(4, dtype=np.float32)
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
FIRST_TARGET = "2017Q2"
"""Earliest target whose P inputs exist for every variant (the lag variant reads file t-2)."""
WINDOW_YEARS = {"all": None, "last3": 3}
ALL_QUARTERS = tuple(f"{y}Q{q}" for y in range(2016, 2024) for q in (1, 2, 3, 4))
"""Every released node file, 2016Q1-2023Q4."""
ARMS = ("persistence", "persistence+R", "support_LR", "P", "M1")
EXTRA_ARMS = ("M1+J", "M1+Jrand", "M1+RAW", "J_probe", "Jrand_probe", "RAW_probe")
PROBE_ARMS = {"M1+J": "J_probe", "M1+Jrand": "Jrand_probe", "M1+RAW": "RAW_probe"}
"""Each probe alone (argmax of its log-probabilities on the query): the frozen-representation read."""
FROZEN = {"variant": "lag", "window": "last3", "recal": "R1"}
"""The configuration fixed on 2021; the only one allowed from 2022 on."""
CONFIRMATION_YEAR = 2022
RESERVED_YEAR = 2023
JEPA_CHECKPOINTS = (
    Path("runs/gpu_opportunistic_20260922_110921/faithful_A2long_s1801_attempt2/checkpoint.pt"),
    Path("runs/gpu_opportunistic_20260922_110921/faithful_A2long_s1802/checkpoint.pt"),
    Path("runs/gpu_opportunistic_20260922_100249/faithful_A2long_s1803/checkpoint.pt"),
)
"""Three A2long checkpoints (faithful masked Graph-JEPA, pretraining features <= 2020Q4). Model-seed index i pairs
HGB random_state i with checkpoint i, and the random-init control with seed 1000+i."""
MIN_ALIGNMENT = 0.99
"""Median over the 70 columns of the rank correlation between the graph loader's features (a
monotone transform of the CSV values) and the node file's, after `row_order`."""
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
PROBE_TOL, PROBE_MAX_ITER = 1e-10, 50000
"""The pooled probes (~55k rows) are solved to the optimum: at lbfgs's default tol (1e-4) the RAW probe stops at a
machine-dependent point far from it and predictions differ across machines; at 1e-10 they are identical. R and
support-LR (400 rows) are machine-independent at the default tol."""


def check_config(year: int, variant: str, window: str, recal: str, jepa: bool) -> None:
    """RESERVED_YEAR never runs; from CONFIRMATION_YEAR on only FROZEN runs, and always with the JEPA arms."""
    if year >= RESERVED_YEAR:
        raise SystemExit(f"{year} is reserved; this script does not run it")
    if year >= CONFIRMATION_YEAR:
        given = {"variant": variant, "window": window, "recal": recal}
        if given != FROZEN or not jepa:
            raise SystemExit(f"{year} runs only the frozen configuration {FROZEN} with --jepa; got {given}, jepa={jepa}")


def quarters_of(year: int) -> list[str]:
    return [f"{year}Q{q}" for q in (1, 2, 3, 4)]


def training_quarters(year: int, window: str) -> list[str]:
    """Target quarters whose labels P may read when the evaluation year is `year`.

    The candidate list spans every released file, so the upper bound below is the only thing
    that keeps the evaluation year out (a mutation test checks that it does)."""
    last = previous_quarter(f"{year}Q1")
    first = FIRST_TARGET if WINDOW_YEARS[window] is None else f"{year - WINDOW_YEARS[window]}Q1"
    first = max(first, FIRST_TARGET)
    out = [q for q in ALL_QUARTERS if first <= q <= last]
    if not out:
        raise ValueError(f"empty training window for {year}/{window}")
    return out


class Frames:
    """Raw CSV features and released labels per quarter, all in the (identical) file row order."""

    def __init__(self, root: Path):
        self.root = root
        self._x: dict[str, np.ndarray] = {}
        self._y: dict[str, np.ndarray] = {}
        self.ids = load_quarter(root, "2016Q2")["ids"]

    def x(self, quarter: str) -> np.ndarray:
        # float64: support-LR's MinMax is computed on these values, so the dtype matters for bitwise reproduction
        if quarter not in self._x:
            self._x[quarter] = load_quarter_features(self.root, quarter, self.ids)["x"].astype(np.float64)
        return self._x[quarter]

    def y(self, quarter: str) -> np.ndarray:
        """Y_quarter, the rating at `quarter`, released in file(quarter - 1)."""
        if quarter not in self._y:
            self._y[quarter] = load_quarter(self.root, quarter, ids=self.ids)["y"]
        return self._y[quarter]


class PoisonedFrames:
    """`frames` with every label and feature from `year`Q1 on corrupted (canary input)."""

    def __init__(self, frames: Frames, year: int):
        self.frames, self.first, self.ids = frames, f"{year}Q1", frames.ids

    def x(self, quarter: str) -> np.ndarray:
        x = self.frames.x(quarter)
        return x * 2.0 + 1.0 if quarter >= self.first else x

    def y(self, quarter: str) -> np.ndarray:
        y = self.frames.y(quarter)
        return (y + 1) % 4 if quarter >= self.first else y


def p_inputs(frames, t: str, variant: str) -> np.ndarray:
    s, s2 = previous_quarter(t), previous_quarter(previous_quarter(t))
    parts = [frames.x(s), EYE[frames.y(s)]]
    if variant == "lag":
        parts += [frames.x(s) - frames.x(s2), EYE[frames.y(s2)]]
    elif variant != "base":
        raise ValueError(variant)
    return np.hstack(parts).astype(np.float32)


def fit_p(frames, quarters: list[str], variant: str, seed: int):
    y = np.concatenate([frames.y(q) for q in quarters])
    weight = (len(y) / (4 * np.bincount(y, minlength=4)))[y]
    x = np.vstack([p_inputs(frames, q, variant) for q in quarters])
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed).fit(
        x, y, sample_weight=weight)


def fit_lr(x: np.ndarray, y: np.ndarray, *, balanced: bool = False, scale: bool = True):
    if (y < 0).any():
        raise ValueError("a fit received a hidden (query) label")
    scaler = StandardScaler().fit(x) if scale else None

    def tf(z):
        return scaler.transform(z) if scaler is not None else z

    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced" if balanced else None)
    clf.fit(tf(x), y)
    if clf.n_iter_.max() >= 5000:
        raise RuntimeError("LogisticRegression did not converge")
    return lambda z: clf.predict(tf(z))


def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    scores = []
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(scores) / k


def score(pred: np.ndarray, truth: np.ndarray) -> dict:
    return {"acc": float((pred == truth).mean()), "mf1": macro_f1(pred, truth),
            "pred_sha256": hashlib.sha256(np.ascontiguousarray(pred, dtype=np.int64).tobytes()).hexdigest()}


def predict_cell(logp: np.ndarray, prev: np.ndarray, x_mm: np.ndarray, visible: np.ndarray,
                 support: np.ndarray, query: np.ndarray, recal: str,
                 extras: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Every arm's query prediction for one cell. Reads labels only through `visible`.

    `extras` maps an arm name to a second predictor's log-probabilities (all rows); that arm is
    R fitted on M1's inputs plus those log-probabilities, so R decides, on this quarter's
    support, how much weight the second predictor gets."""
    onehot = EYE[prev]
    ys = visible[support]
    r_in = logp if recal == "R1" else np.hstack([logp, onehot])
    sl = np.hstack([x_mm, onehot])
    out = {
        "persistence": prev[query],
        "persistence+R": fit_lr(onehot[support], ys)(onehot[query]),
        "support_LR": fit_lr(sl[support], ys, balanced=True, scale=False)(sl[query]),
        "P": logp[query].argmax(1),
        "M1": fit_lr(r_in[support], ys)(r_in[query]),
    }
    for arm, extra in (extras or {}).items():
        both = np.hstack([r_in, extra])
        out[arm] = fit_lr(both[support], ys)(both[query])
    return out


def row_order(graph_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Indices that put rows stored in `graph_ids` order into `ids` order (the graph loader sorts
    banks by id; the CSV files do not)."""
    position = {int(b): i for i, b in enumerate(graph_ids)}
    if len(position) != len(ids) or set(position) != {int(b) for b in ids}:
        raise ValueError("the graph loader and the node files disagree on the bank universe")
    return np.array([position[int(b)] for b in ids])


def rank_alignment(a: np.ndarray, b: np.ndarray) -> float:
    """Median over columns of the Spearman correlation of a[:, c] and b[:, c] (constant columns
    skipped). Row-aligned monotone transforms of the same values give ~1; shuffled rows ~0."""
    def ranks(v):
        return np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(np.float64)

    corr = []
    for c in range(a.shape[1]):
        if np.ptp(a[:, c]) == 0 or np.ptp(b[:, c]) == 0:
            continue
        corr.append(np.corrcoef(ranks(a[:, c]), ranks(b[:, c]))[0, 1])
    if not corr:
        raise ValueError("no informative column to check the row alignment on")
    return float(np.median(corr))


def check_alignment(g: dict, order: np.ndarray, frames) -> None:
    """Every quarter's graph features, put into file order by `order`, must rank-correlate with the
    node file's own features (MIN_ALIGNMENT)."""
    for j, q in enumerate(g["quarters"]):
        alignment = rank_alignment(g["x"][j][order], frames.x(q))
        if not alignment >= MIN_ALIGNMENT:
            raise RuntimeError(f"{q}: graph rows do not match the node file (rank alignment {alignment:.3f})")


def probe_predictions(extras: dict[str, np.ndarray], query: np.ndarray) -> dict[str, np.ndarray]:
    """Each probe alone on the query: the argmax of its log-probabilities, under its own arm name."""
    return {PROBE_ARMS[arm]: lp[query].argmax(1) for arm, lp in extras.items()}


def teacher_embeddings(root: Path, last_quarter: str, frames: Frames, checkpoint: Path | None,
                       init_seed: int) -> dict[str, np.ndarray]:
    """z_q = the JEPA target (teacher) encoder on the full graph of quarter q, rows in file order.

    Only quarters <= `last_quarter` are loaded; every use below reads z at t-1, so it is pure past.
    With `checkpoint=None` the encoder keeps its random initialisation (attribution control).
    Every quarter's graph features, put into file order, must rank-correlate with the node file's
    own features (MIN_ALIGNMENT): a content check that `row_order` really aligns the rows."""
    import torch
    from torch_geometric.data import Data

    from bank_models import PastOnlyJEPA
    from jepa_multiwindow_heldout import load_graphs

    g = load_graphs(root, last_quarter)
    order = row_order(g["ids"], frames.ids)
    check_alignment(g, order, frames)
    torch.manual_seed(init_seed)
    model = PastOnlyJEPA(len(g["ids"]), weighted=True, checkpointing=False)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    out = {}
    with torch.no_grad():
        for j, q in enumerate(g["quarters"]):
            data = Data(x=torch.as_tensor(g["x"][j]), edge_index=torch.as_tensor(g["edge_index"][j]),
                        edge_attr=torch.as_tensor(g["edge_weight"][j]).unsqueeze(-1))
            out[q] = model.target(data).float().numpy()[order]
    return out


def probe_features(frames, block):
    """t -> [block(t-1), onehot Y_(t-1)], the probe's input rows for target t."""
    return lambda t: np.hstack([block(previous_quarter(t)), EYE[frames.y(previous_quarter(t))]])


def fit_probe(features, quarters: list[str], frames):
    """Pooled-history StandardScaler + LR(C=1, balanced) on features(q), labels frames.y(q), for q
    in `quarters`, solved to PROBE_TOL. Returns x -> log p for a matrix of probe inputs."""
    y = np.concatenate([frames.y(q) for q in quarters])
    x = np.vstack([features(q) for q in quarters])
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=1.0, max_iter=PROBE_MAX_ITER, tol=PROBE_TOL, class_weight="balanced")
    clf.fit(scaler.transform(x), y)
    if clf.n_iter_.max() >= PROBE_MAX_ITER:
        raise RuntimeError("probe did not converge")
    return lambda x_eval: np.log(np.clip(clf.predict_proba(scaler.transform(x_eval)), 1e-6, 1.0))


def asinh_scale(frames, year: int) -> np.ndarray:
    """Per-feature median |x| over every file before the evaluation year (history only)."""
    files = [q for q in ALL_QUARTERS if q < f"{year}Q1"]
    return np.maximum(np.median(np.abs(np.vstack([frames.x(q) for q in files])), axis=0), 1e-6)


def probe_blocks(frames, year: int, z: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    """arm -> quarter -> probe input block. `z` maps "M1+J"/"M1+Jrand" to embeddings by quarter."""
    scale = asinh_scale(frames, year)
    return {"M1+J": z["M1+J"].__getitem__, "M1+Jrand": z["M1+Jrand"].__getitem__,
            "M1+RAW": lambda q: np.arcsinh(frames.x(q) / scale)}


def fit_probes(frames, year: int, train_q: list[str], z: dict[str, dict[str, np.ndarray]]):
    """arm -> (fitted probe, features built from `frames`)."""
    out = {}
    for arm, block in probe_blocks(frames, year, z).items():
        features = probe_features(frames, block)
        out[arm] = (fit_probe(features, train_q, frames), features)
    return out


def fit_canary(frames: Frames, year: int, train_q: list[str], variant: str, model,
               probes: dict | None, z: dict | None) -> dict:
    """Refit P and the probes of the first model seed on corrupted evaluation-year data; their
    predictions for the year's quarters, on the true inputs, must not move by a single bit."""
    bad = PoisonedFrames(frames, year)
    again = fit_p(bad, train_q, variant, MODEL_SEEDS[0])
    for t in quarters_of(year):
        x = p_inputs(frames, t, variant)
        if not np.array_equal(again.predict_proba(x), model.predict_proba(x)):
            raise RuntimeError(f"canary: P changed when evaluation-year data were corrupted ({t})")
    checked = ["P"]
    if probes is not None:
        for arm, (probe, _) in fit_probes(bad, year, train_q, z).items():
            real, features = probes[arm]
            for t in quarters_of(year):
                if not np.array_equal(probe(features(t)), real(features(t))):
                    raise RuntimeError(f"canary: probe {arm} changed when evaluation-year data were corrupted ({t})")
            checked.append(arm)
    return {"refitted_on_corrupted_year": checked}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(data_dir: Path) -> dict:
    """sha256 of every loaded module inside the repository (outside .venv) and of every data file.

    Some modules carry a `__file__` that is no file at all (torch.ops says "_ops.py", which
    resolves against the working directory); only paths that exist on disk are hashed."""
    repo = Path(__file__).resolve().parents[1]
    modules = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str):
            continue
        path = Path(file).resolve()
        if path.suffix == ".py" and path.is_file() and repo in path.parents and ".venv" not in path.parts:
            modules[path.relative_to(repo).as_posix()] = sha256_file(path)
    data = {p.relative_to(data_dir).as_posix(): sha256_file(p)
            for p in sorted(Path(data_dir).rglob("*")) if p.is_file()}
    return {"modules": dict(sorted(modules.items())), "data": data}


def changed_files(start: dict, end: dict) -> list[str]:
    """Files hashed at the start whose hash is different (or missing) at the end."""
    return [k for part in ("modules", "data") for k, h in start[part].items() if end[part].get(k) != h]


def environment() -> dict:
    from threadpoolctl import threadpool_info

    import torch
    import torch_geometric
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__, "node": platform.node(),
            "thread_variables": {k: os.environ.get(k) for k in THREAD_VARIABLES},
            "threadpools": sorted((p["user_api"], p["internal_api"], p["num_threads"]) for p in threadpool_info())}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--variant", choices=("base", "lag"), required=True)
    p.add_argument("--window", choices=tuple(WINDOW_YEARS), required=True)
    p.add_argument("--recal", choices=("R1", "R2"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--jepa", action="store_true",
                   help="also run M1+J (A2long teacher probe in R), its two attribution controls and the probes alone")
    args = p.parse_args(argv)
    check_config(args.year, args.variant, args.window, args.recal, args.jepa)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.jepa:
        import bank_models  # noqa: F401  (imported now so that it and its imports are hashed up front)
        import jepa_multiwindow_heldout  # noqa: F401
    start_provenance = provenance(args.data_dir)
    env = environment()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    frames = Frames(args.data_dir)
    train_q = training_quarters(args.year, args.window)
    models = {rs: fit_p(frames, train_q, args.variant, rs) for rs in MODEL_SEEDS}
    arms = ARMS + (EXTRA_ARMS if args.jepa else ())
    record = {"year": args.year, "variant": args.variant, "window": args.window, "recal": args.recal,
              "training_quarters": train_q, "model_seeds": list(MODEL_SEEDS),
              "support_seeds": list(SUPPORT_SEEDS), "arms": list(arms), "started_at_utc": started_at,
              "p_iterations": {str(rs): int(m.n_iter_) for rs, m in models.items()},
              "script_sha256": sha256_file(Path(__file__)), "cells": []}
    probes: dict[int, dict] = {}
    z_first = None
    if args.jepa:
        last_input = previous_quarter(f"{args.year}Q4")
        record["jepa_checkpoints"] = {str(c): sha256_file(c) for c in JEPA_CHECKPOINTS}
        for i, rs in enumerate(MODEL_SEEDS):
            z = {"M1+J": teacher_embeddings(args.data_dir, last_input, frames, JEPA_CHECKPOINTS[i], i),
                 "M1+Jrand": teacher_embeddings(args.data_dir, last_input, frames, None, 1000 + i)}
            probes[rs] = fit_probes(frames, args.year, train_q, z)
            if rs == MODEL_SEEDS[0]:
                z_first = z
        print(json.dumps({"probes_fitted": sorted(probes[MODEL_SEEDS[0]])}), flush=True)
    record["canary"] = fit_canary(frames, args.year, train_q, args.variant, models[MODEL_SEEDS[0]],
                                  probes.get(MODEL_SEEDS[0]), z_first)
    print(json.dumps(record["canary"]), flush=True)
    for t in quarters_of(args.year):
        prev_q = previous_quarter(t)
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        logps = {rs: np.log(np.clip(m.predict_proba(p_inputs(frames, t, args.variant)), 1e-6, 1.0))
                 for rs, m in models.items()}
        extras = {rs: {arm: probe(features(t)) for arm, (probe, features) in probes[rs].items()}
                  if args.jepa else {} for rs in MODEL_SEEDS}
        for seed in SUPPORT_SEEDS:
            episode = make_episode(args.data_dir, t, seed, history=0)
            support, query = np.asarray(episode["support"]), np.asarray(episode["query"])
            truth_all = frames.y(t)
            if not (np.array_equal(episode["source"]["ids"], frames.ids)
                    and np.array_equal(episode["target"]["y"], truth_all)
                    and np.array_equal(episode["source"]["y"], frames.y(prev_q))):
                raise RuntimeError(f"{t}/{seed}: episode rows or labels differ from the frames")
            if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
                raise RuntimeError(f"{t}/{seed}: support/query is not a partition")
            visible = truth_all.copy()
            visible[query] = -1
            prev = frames.y(prev_q)
            for rs in MODEL_SEEDS:
                preds = predict_cell(logps[rs], prev, x_mm, visible, support, query, args.recal, extras[rs])
                preds.update(probe_predictions(extras[rs], query))
                truth = truth_all[query]
                record["cells"].append({"quarter": t, "model_seed": rs, "support_seed": seed,
                                        "arms": {a: score(preds[a], truth) for a in arms}})
        print(json.dumps({"quarter": t, "done_cells": len(record["cells"])}), flush=True)
    record["provenance"] = provenance(args.data_dir)
    changed = changed_files(start_provenance, record["provenance"])
    if changed:
        raise RuntimeError(f"files changed while the run was going: {changed}")
    record["environment"] = env
    record["seconds"] = time.monotonic() - started
    out = args.output_dir / f"mainline_m1_{args.year}.json"
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"written": str(out), "seconds": round(record["seconds"], 1)}), flush=True)
    return record


if __name__ == "__main__":
    main()
