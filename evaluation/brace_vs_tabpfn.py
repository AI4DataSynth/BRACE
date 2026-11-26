"""BRACE against pure TabPFN: each stack against the TabPFN components it is built from.

Every TabPFN structure is decoded with the frozen BCTS + Wopt10 decoder, as in the stack's references. Two reference
sets per stack: the hs1 structure alone, and the cellwise best of the four structures (lag, sl, hs1, hssl).
"""
from __future__ import annotations

import numpy as np
import score_read3 as R

STRUCTURES = ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hssl")


def component_series(paths, years):
    """{structure: {(m, s, t): row}} from tabpfn_{year}_arrays.npz, one path per year."""
    series = {name: {} for name in STRUCTURES}
    for year in years:
        with np.load(R.track(paths[year]), allow_pickle=False) as z:
            for t in R.quarters((year,)):
                for m, s in R.CELLS:
                    support, query, y = R.rows(t, s)
                    for name in STRUCTURES:
                        q = R.probability(z[f"q__{name}__{t}__{m}__{s}"], len(query), name)
                        o = R.probability(z[f"o__{name}__{t}__{m}__{s}"], len(support), name)
                        series[name][(m, s, t)] = {"q": q, "o": o, "pred": R.decode(q, o, y[support])}
    return series


def stack_series(paths, years):
    """{(m, s, t): {"pred": ...}} from a frozen stack's arrays (pred__{t}__{m}__{s}), one path per year."""
    out = {}
    for year in years:
        with np.load(R.track(paths[year]), allow_pickle=False) as z:
            for t in R.quarters((year,)):
                for m, s in R.CELLS:
                    pred = z[f"pred__{t}__{m}__{s}"]
                    if pred.shape != R.rows(t, s)[1].shape or not np.isin(pred, np.arange(4)).all():
                        raise ValueError(f"invalid stack prediction {t}/{m}/{s}")
                    out[(m, s, t)] = {"pred": np.asarray(pred, dtype=np.int64)}
    return out


def scores(series, targets):
    return R.score_series({(m, s, t): series[(m, s, t)] for t in targets for m, s in R.CELLS}, targets)[0]


def against_components(stack_scores, component_scores, targets):
    """stack_scores: quarter x cell; component_scores: {structure: quarter x cell}."""
    return {"vs_hs1": R.comparison(stack_scores, component_scores["TabPFN-hs1"][None], targets),
            "vs_best_structure": R.comparison(stack_scores, np.stack([component_scores[n] for n in STRUCTURES]), targets),
            "components": {n: R.summarize_series(v, targets) for n, v in component_scores.items()},
            "stack": R.summarize_series(stack_scores, targets)}
