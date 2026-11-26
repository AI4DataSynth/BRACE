"""Minimum-density network estimation (Anand, Craig and von Peter 2015, Quantitative Finance 15(4)).

The algorithm is the one of NetworkRiskMeasures::min_dens (R), with its defaults: c = 1, lambda = 1,
alpha = delta = 1 / sum(assets), theta = 1, remove.prob = 0.01, max.it = 1e5, abs.tol = 1e-3. Each iteration either
removes a uniformly drawn existing link (probability remove.prob, or when no free pair has weight), or draws a free
off-diagonal pair (i, j) with probability proportional to Q_ij = max(ad_i / ld_j, ld_j / ad_i) (0 when either
deficit is 0), proposes x_ij = lambda * min(ad_i, ld_j) and accepts it when the objective
V = -c * links - alpha^2 * sum(ad) - delta^2 * sum(ld) rises, or else with probability exp(theta * dV).
It stops when sum(ad) < abs.tol.

Only the sampling is organised differently: instead of forming the n x n matrix Q every iteration, a row is drawn
from its row sums (computed from the sorted positive liability deficits with prefix sums) and a column from the
row's conditional distribution; pairs that are already links, and the diagonal, are rejected and redrawn. After 64
misses (late in a quarter, when most of the remaining weight sits on the diagonal or on links), the distribution over
the free pairs is computed exactly, block by block. Either way the draw is from Q restricted to the free off-diagonal
pairs, and a link is removed for lack of a free pair exactly when their total weight is 0, as in the R code (both
tested against the dense matrix in test_min_density.py).

Warm start: a quarter starts from the previous quarter's links, taken in descending order of their previous amount
(ties by source, then target), each set to min(previous amount, remaining asset deficit of the source, remaining
liability deficit of the target) and dropped if that is 0. The first quarter starts empty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

C_LINK = 1.0
LAMBDA = 1.0
THETA = 1.0
REMOVE_PROB = 0.01
MAX_IT = 100_000
ABS_TOL = 1e-3


@dataclass
class Result:
    links: dict[tuple[int, int], float]
    iterations: int
    removals: int
    accepted: int
    warm_links_kept: int
    asset_deficit: float
    liability_deficit: float
    converged: bool


class PairSampler:
    """Draws (i, j) with probability proportional to Q_ij over all ordered pairs (the diagonal included)."""

    def __init__(self, ad: np.ndarray, ld: np.ndarray):
        self.ad, self.ld = ad, ld
        self.refresh()

    def refresh(self) -> None:
        pos = np.flatnonzero(self.ld > 0)
        order = pos[np.argsort(self.ld[pos], kind="stable")]
        self.cols = order
        self.lsorted = self.ld[order]
        self.cum_inv = np.concatenate(([0.0], np.cumsum(1.0 / self.lsorted)))
        self.cum_val = np.concatenate(([0.0], np.cumsum(self.lsorted)))
        rows = np.flatnonzero(self.ad > 0)
        a = self.ad[rows]
        k = np.searchsorted(self.lsorted, a, side="right")          # columns with ld_j <= ad_i
        low = a * self.cum_inv[k]                                   # sum_j ad_i / ld_j over those
        high = (self.cum_val[-1] - self.cum_val[k]) / a              # sum_j ld_j / ad_i over the rest
        self.rows, self.k, self.low, self.high = rows, k, low, high
        self.row_w = low + high
        self.row_cum = np.cumsum(self.row_w)

    def total(self) -> float:
        return float(self.row_cum[-1]) if len(self.row_cum) else 0.0

    def draw(self, rng: np.random.Generator) -> tuple[int, int]:
        r = int(np.searchsorted(self.row_cum, rng.random() * self.row_cum[-1], side="right"))
        r = min(r, len(self.rows) - 1)
        i, k, low, high = int(self.rows[r]), int(self.k[r]), self.low[r], self.high[r]
        if rng.random() * (low + high) < low:
            # among ld_j <= ad_i, weight ad_i / ld_j, i.e. proportional to 1 / ld_j
            u = rng.random() * self.cum_inv[k]
            m = int(np.searchsorted(self.cum_inv[1:k + 1], u, side="right"))
            m = min(m, k - 1)
        else:
            # among ld_j > ad_i, weight ld_j / ad_i, i.e. proportional to ld_j
            base = self.cum_val[k]
            u = base + rng.random() * (self.cum_val[-1] - base)
            m = k + int(np.searchsorted(self.cum_val[k + 1:], u, side="right"))
            m = min(m, len(self.cols) - 1)
        return i, int(self.cols[m])

    def pair_probabilities(self, n: int) -> np.ndarray:
        """The n x n matrix of draw probabilities implied by draw() (for tests)."""
        p = np.zeros((n, n))
        total = self.total()
        for r, i in enumerate(self.rows):
            k, low, high = int(self.k[r]), self.low[r], self.high[r]
            row_p = self.row_w[r] / total
            if k > 0:
                p[i, self.cols[:k]] += row_p * (low / (low + high)) * (1.0 / self.lsorted[:k]) / self.cum_inv[k]
            if k < len(self.cols):
                span = self.cum_val[-1] - self.cum_val[k]
                p[i, self.cols[k:]] += row_p * (high / (low + high)) * self.lsorted[k:] / span
        return p


def q_matrix(ad: np.ndarray, ld: np.ndarray) -> np.ndarray:
    """The dense Q of NetworkRiskMeasures (for tests, and for blocks of it in exact_draw)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        q = ad[:, None] / ld[None, :]
        q = np.where((q < 1) | np.isnan(q), 1.0 / q, q)
    q[~np.isfinite(q)] = 0.0
    return q


def free_block(ad: np.ndarray, ld: np.ndarray, rows: np.ndarray, cols: np.ndarray,
               linked: dict[int, set[int]]) -> np.ndarray:
    """Q over rows x cols with the diagonal and the existing links set to 0."""
    q = q_matrix(ad[rows], ld[cols])
    col_pos = {int(c): p for p, c in enumerate(cols)}
    for r, i in enumerate(rows):
        p = col_pos.get(int(i))
        if p is not None:
            q[r, p] = 0.0
        for j in linked.get(int(i), ()):
            p = col_pos.get(j)
            if p is not None:
                q[r, p] = 0.0
    return q


def exact_draw(ad: np.ndarray, ld: np.ndarray, linked: dict[int, set[int]],
               rng: np.random.Generator, block: int = 256) -> tuple[int, int] | None:
    """A draw from Q restricted to the free off-diagonal pairs, computed block by block; None if their weight is 0.
    linked[i] is the set of j with a link (i, j)."""
    rows, cols = np.flatnonzero(ad > 0), np.flatnonzero(ld > 0)
    if not len(rows) or not len(cols):
        return None
    row_w = np.concatenate([free_block(ad, ld, rows[s:s + block], cols, linked).sum(axis=1)
                            for s in range(0, len(rows), block)])
    cum = np.cumsum(row_w)
    if cum[-1] <= 0:
        return None
    r = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), len(rows) - 1)
    w = free_block(ad, ld, rows[r:r + 1], cols, linked)[0]
    cw = np.cumsum(w)
    c = min(int(np.searchsorted(cw, rng.random() * cw[-1], side="right")), len(cols) - 1)
    return int(rows[r]), int(cols[c])


def draw_free(sampler: PairSampler, ad: np.ndarray, ld: np.ndarray, linked: dict[int, set[int]],
              rng: np.random.Generator, tries: int = 64) -> tuple[int, int] | None:
    """Rejection from Q over all pairs (the diagonal and existing links redrawn); after `tries` misses, the exact
    restricted draw. Both branches give Q restricted to the free off-diagonal pairs; None when that is all 0."""
    if sampler.total() == 0.0:
        return None
    for _ in range(tries):
        i, j = sampler.draw(rng)
        if i != j and j not in linked.get(i, ()):
            return i, j
    return exact_draw(ad, ld, linked, rng)


def as_linked(links: dict[tuple[int, int], float]) -> dict[int, set[int]]:
    linked: dict[int, set[int]] = {}
    for i, j in links:
        linked.setdefault(i, set()).add(j)
    return linked


def estimate(assets: np.ndarray, liabilities: np.ndarray, seed: int,
             warm: dict[tuple[int, int], float] | None = None, max_it: int = MAX_IT) -> Result:
    """One quarter. assets and liabilities are the row and column targets (liabilities already scaled)."""
    a = np.asarray(assets, dtype=np.float64)
    l = np.asarray(liabilities, dtype=np.float64)
    if a.shape != l.shape or (a < 0).any() or (l < 0).any():
        raise ValueError("assets and liabilities must be non-negative vectors of the same length")
    n = len(a)
    total = float(a.sum())
    alpha2 = delta2 = (1.0 / total) ** 2 if total > 0 else 0.0
    rng = np.random.default_rng(seed)
    ad, ld = a.copy(), l.copy()
    links: dict[tuple[int, int], float] = {}
    linked: dict[int, set[int]] = {}           # the same links by source, for the free-pair draws
    order: list[tuple[int, int]] = []          # insertion order, for uniform removal draws
    warm_kept = 0
    if warm:
        for (i, j), x_prev in sorted(warm.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
            if i == j or not (0 <= i < n and 0 <= j < n):
                continue
            x = min(x_prev, ad[i], ld[j])
            if x > 0:
                links[(i, j)] = x
                linked.setdefault(i, set()).add(j)
                order.append((i, j))
                ad[i] -= x
                ld[j] -= x
                warm_kept += 1
    sampler = PairSampler(ad, ld)
    removals = accepted = 0
    it = 0
    converged = float(ad.sum()) < ABS_TOL
    for it in range(1, max_it + 1):
        if converged:
            it -= 1
            break
        remove = bool(rng.random() < REMOVE_PROB and it > 1 and order)
        if not remove:
            pair = draw_free(sampler, ad, ld, linked, rng)
            if pair is None:                    # no free pair has weight: NetworkRiskMeasures removes a link
                if not order:
                    break
                remove = True
            else:
                i, j = pair
        if remove:
            if not order:
                break
            ij = order.pop(int(rng.integers(len(order))))
            x = links.pop(ij)
            linked[ij[0]].discard(ij[1])
            ad[ij[0]] += x
            ld[ij[1]] += x
            removals += 1
        else:
            x = LAMBDA * min(ad[i], ld[j])
            d_value = -C_LINK + alpha2 * x + delta2 * x
            if d_value > 0 or math.exp(THETA * d_value) > rng.random():
                links[(i, j)] = x
                linked.setdefault(i, set()).add(j)
                order.append((i, j))
                ad[i] -= x
                ld[j] -= x
                accepted += 1
            else:
                continue
        sampler.refresh()
        converged = float(ad.sum()) < ABS_TOL
        if converged:
            break
    links = {ij: x for ij, x in links.items() if x > 0}
    return Result(links, it, removals, accepted, warm_kept, float(ad.sum()), float(ld.sum()), converged)


def equalise(assets: np.ndarray, liabilities: np.ndarray) -> np.ndarray:
    """Liabilities scaled so that their total equals the assets' total."""
    la = float(np.sum(liabilities))
    return liabilities * (float(np.sum(assets)) / la) if la > 0 else liabilities
