"""Shared pieces of baseline completion part B.

Everything a part-B arm reads goes through here: the frozen v4 package (imported through its driver's pinned-hash
check), the protocol's episodes (checked against part A's saved support / query indices), the history windows of the
history-trained GBDTs, the neighbour feature aggregation (NFA), the random-search configurations, MAP-EM and the
scoring. Query labels are read only by `score`.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FROZEN_DIR = (Path(__file__).resolve().parents[1] / "frozen" / "SOTA_v4_20260924").resolve()
sys.path.insert(0, str(FROZEN_DIR))
import sota_v4_frozen as F  # noqa: E402  (frozen_modules() checks every pinned hash before importing)

YEARS = (2019, 2020, 2021, 2022)
CS = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
"""MAP-EM pseudo-counts per class; c = infinity (prior fixed at uniform) is the plain argmax."""
UNIFORM = np.full(4, 0.25)
FIRST_TARGET = "2017Q2"
WINDOWS = (4, 8, 12, "all")
DECAYS = (1.0, 0.9, 0.8)
VARIANTS = ("lag", "base")
N_CONFIGS = 100
SAMPLER_SEED = 20260925
MAX_ROUNDS, PATIENCE = 5000, 100
NFA_BLOCK = 74
"""Per neighbour: the 70 features as within-quarter percentile ranks, and onehot Y of the neighbour's quarter."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen():
    """(mainline_m1, sota_v4_method, sota_method, sota_v3_method), all from the frozen copy."""
    m, method = F.frozen_modules()
    import sota_method as v1
    import sota_v3_method as v3
    for mod in (v1, v3):
        if Path(mod.__file__).resolve().parent != FROZEN_DIR:
            raise SystemExit(f"{mod.__name__} came from {mod.__file__}, not from the frozen copy")
    return m, method, v1, v3


# ------------------------------------------------------------------------------------------------ episodes
def episode(m, data_dir: Path, frames, t: str, seed: int, part_a: dict) -> tuple[np.ndarray, np.ndarray]:
    """The protocol's support / query for (t, seed); they must be part A's saved ones, and a partition."""
    ep = m.make_episode(data_dir, t, seed, history=0)
    support, query = np.asarray(ep["support"]), np.asarray(ep["query"])
    if not (np.array_equal(ep["source"]["ids"], frames.ids) and np.array_equal(ep["target"]["y"], frames.y(t))
            and np.array_equal(ep["source"]["y"], frames.y(m.previous_quarter(t)))):
        raise RuntimeError(f"{t}/{seed}: episode rows or labels differ from the frames")
    if not (np.array_equal(support, part_a[f"support__{t}__{seed}"])
            and np.array_equal(query, part_a[f"query__{t}__{seed}"])):
        raise RuntimeError(f"{t}/{seed}: support/query differ from part A's")
    if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
        raise RuntimeError(f"{t}/{seed}: support/query is not a partition")
    return support, query


def visible_labels(frames, t: str, query: np.ndarray) -> np.ndarray:
    visible = frames.y(t).copy()
    visible[query] = -1
    return visible


# ------------------------------------------------------------------------------------- history windows
def all_quarters() -> list[str]:
    return [f"{y}Q{q}" for y in range(2016, 2024) for q in (1, 2, 3, 4)]


def window_quarters(year: int, window) -> list[str]:
    """Target quarters whose labels a history-trained model may read for evaluation year `year`: the `window` most
    recent ones up to (year-1)Q4 ("all" = from FIRST_TARGET). Nothing of `year` or later."""
    last = f"{year - 1}Q4"
    out = [q for q in all_quarters() if FIRST_TARGET <= q <= last]
    if window != "all":
        out = out[-int(window):]
    if not out or out[-1] >= f"{year}Q1":
        raise ValueError(f"bad window for {year}: {out}")
    return out


def sample_weights(y: np.ndarray, age: np.ndarray, decay: float) -> np.ndarray:
    """decay ** age, then rescaled per class so every class carries the same total weight (a uniform source prior,
    which MAP-EM's uniform training prior assumes)."""
    w = decay ** age.astype(np.float64)
    totals = np.bincount(y, weights=w, minlength=4)
    if (totals <= 0).any():
        raise ValueError("a class is absent from the training rows")
    return w * (w.sum() / (4.0 * totals))[y]


# ------------------------------------------------------------------------------------------------- NFA
def percentile_ranks(x: np.ndarray) -> np.ndarray:
    n = len(x)
    return np.column_stack([rankdata(x[:, j], method="average") / n for j in range(x.shape[1])])


def load_edges(data_dir: Path, quarter: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / "edges" / f"edge_{quarter}.csv")


class PoisonedData:
    """`frames` and the edge files with everything from `year`Q1 on corrupted (the canary's input): the rows of the
    features and labels permuted (a change percentile ranks see, unlike an affine map), the labels also shifted, and
    the edge targets permuted. A fit that reads nothing of the evaluation year is unchanged by it."""

    def __init__(self, frames, data_dir: Path, year: int, seed: int = 0):
        self.frames, self.data_dir, self.first, self.ids = frames, data_dir, f"{year}Q1", frames.ids
        self.perm = np.random.RandomState(seed).permutation(len(frames.ids))
        self.seed = seed

    def x(self, quarter: str) -> np.ndarray:
        x = self.frames.x(quarter)
        return x[self.perm] * 2.0 + 1.0 if quarter >= self.first else x

    def y(self, quarter: str) -> np.ndarray:
        y = self.frames.y(quarter)
        return ((y + 1) % 4)[self.perm] if quarter >= self.first else y

    def edges(self, quarter: str) -> pd.DataFrame:
        e = load_edges(self.data_dir, quarter)
        if quarter >= self.first:
            e = e.assign(Targetid=np.random.RandomState(self.seed + 1).permutation(e["Targetid"].to_numpy()))
        return e


def nfa_features(frames, data_dir: Path, quarter: str, edges: pd.DataFrame | None = None) -> np.ndarray:
    """Neighbour feature aggregation on file(quarter)'s network (GraphLand-style NFA for GBDTs).

    Per bank and direction (out = edges it is the source of, in = edges it is the target of): the |weight|-weighted
    mean and the maximum over its neighbours of [percentile ranks of the 70 features of `quarter`, onehot
    Y_quarter], then the in- and out-degree (distinct neighbours) and log1p of the in- and out-strength (sum of
    |weight|). Self-loops are dropped and duplicate (source, target) pairs merged by summing |weight| (about 0.6% of
    the released weights are negative; the magnitude is the exposure). A bank without neighbours in a direction gets
    NaN for that direction's aggregates. Columns: out-mean, out-max, in-mean, in-max (74 each), then 4."""
    ids = frames.ids
    pos = {int(b): i for i, b in enumerate(ids)}
    e = load_edges(data_dir, quarter) if edges is None else edges
    src = np.fromiter((pos[int(s)] for s in e["Sourceid"]), dtype=np.int64, count=len(e))
    dst = np.fromiter((pos[int(t)] for t in e["Targetid"]), dtype=np.int64, count=len(e))
    w = np.abs(e["Weights"].to_numpy(dtype=np.float64))
    keep = src != dst
    n = len(ids)
    pairs = pd.DataFrame({"s": src[keep], "t": dst[keep], "w": w[keep]}).groupby(["s", "t"], sort=True)["w"].sum()
    s_idx = pairs.index.get_level_values(0).to_numpy()
    t_idx = pairs.index.get_level_values(1).to_numpy()
    wt = pairs.to_numpy()
    feats = np.hstack([percentile_ranks(frames.x(quarter)), np.eye(4)[frames.y(quarter)]])
    blocks, degree, strength = [], [], []
    for own, other in ((s_idx, t_idx), (t_idx, s_idx)):
        sw = np.bincount(own, weights=wt, minlength=n)
        num = np.zeros((n, NFA_BLOCK))
        np.add.at(num, own, wt[:, None] * feats[other])
        mean = np.where(sw[:, None] > 0, num / np.where(sw > 0, sw, 1.0)[:, None], np.nan)
        mx = np.full((n, NFA_BLOCK), -np.inf)
        np.maximum.at(mx, own, feats[other])
        mx[np.isinf(mx)] = np.nan
        blocks += [mean, mx]
        degree.append(np.bincount(own, minlength=n).astype(np.float64))
        strength.append(np.log1p(sw))
    return np.hstack([*blocks, np.column_stack([*degree, *strength])]).astype(np.float32)


# ------------------------------------------------------------------------------------------- random search
def sample_configs(n: int = N_CONFIGS, seed: int = SAMPLER_SEED) -> list[dict]:
    """The random search: n independent draws from a fixed seed, the same list for both GBDT families."""
    rng = np.random.RandomState(seed)

    def log_uniform(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    out = []
    for j in range(n):
        out.append({
            "index": j,
            "num_leaves": int(round(log_uniform(8, 256))),
            "learning_rate": log_uniform(0.005, 0.3),
            "min_child_samples": int(round(log_uniform(5, 200))),
            "feature_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)),
            "lambda_l1": log_uniform(1e-8, 10.0),
            "lambda_l2": log_uniform(1e-8, 10.0),
            "extra_trees": bool(rng.rand() < 0.5),
            "window": WINDOWS[rng.randint(len(WINDOWS))],
            "decay": DECAYS[rng.randint(len(DECAYS))],
            "variant": VARIANTS[rng.randint(len(VARIANTS))],
        })
    return out


DEFAULT_CONFIG = {"index": "default", "num_leaves": 31, "learning_rate": 0.1, "min_child_samples": 20,
                  "feature_fraction": 1.0, "bagging_fraction": 1.0, "lambda_l1": 0.0, "lambda_l2": 0.0,
                  "extra_trees": False, "window": 12, "decay": 1.0, "variant": "lag", "rounds": 100}
"""LightGBM's library defaults (100 rounds, no early stopping), balanced weights, P's window (the last three years)
and P's inputs: the untuned version reported beside the tuned one."""


# --------------------------------------------------------------------------------------------- post-processing
def map_em(v3, post: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """sota_v3_method.em_prior_dirichlet (v4's MAP-EM) with c pseudo-counts per class; returns (prior, argmax)."""
    if c == float("inf"):
        return UNIFORM.copy(), post.argmax(axis=1)
    prior, adjusted, _, _ = v3.em_prior_dirichlet(post, UNIFORM, np.full(4, c))
    return prior, adjusted.argmax(axis=1)


def c_name(c: float) -> str:
    return "inf" if c == float("inf") else f"{c:g}"


def decision_arms(v1, v3, prefix: str, post_all: np.ndarray, prev: np.ndarray, visible: np.ndarray,
                  support: np.ndarray, query: np.ndarray, with_r2: bool) -> tuple[dict[str, np.ndarray],
                                                                                  np.ndarray | None]:
    """From a history-trained model's posteriors on every bank: argmax and MAP-EM(c) on the query, and (with_r2)
    R2 = mainline R2 on [log p, onehot Y_(t-1)] fitted on the support, argmax and MAP-EM(c). Returns the arms'
    query predictions and R2's query posteriors (None without R2)."""
    out = {}
    post_q = post_all[query]
    for c in (*CS, float("inf")):
        out[f"{prefix}+D{c_name(c)}"] = map_em(v3, post_q, c)[1]
    r2 = None
    if with_r2:
        lp = np.log(np.clip(post_all, 1e-6, 1.0))
        r2 = v1.r2_posteriors(np.hstack([lp, np.eye(4)[prev]]), visible[support], support, query)
        for c in (*CS, float("inf")):
            out[f"{prefix}+R2+D{c_name(c)}"] = map_em(v3, r2, c)[1]
    return out, r2


def score(m, pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    return m.macro_f1(pred, truth), float((pred == truth).mean())
