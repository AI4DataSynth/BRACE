"""BRACE-2.6 on 2023 against the sets of the first 2023 test; computed after its scores were read, report only.

Criterion of the first 2023 test (PREREGISTRATION.md): d = candidate cell mean - cellwise max over the set;
cells = model seed x support seed, each the mean of the year's four quarters; SUPERIOR if mean d > 0 and at least 7/9
cells > 0; NON_INFERIOR if mean d >= -0.005 and at least 7/9 cells >= -0.005.

    python posthoc_2023_first_criterion.py <arms dir> <frozen run arrays .npz> <BRACE-2.6 brace_frozen_arrays.npz> \\
        <2023 score json> <out>

<arms dir> holds arms_fdic_y2023.json and .npz of the first 2023 test; the frozen run's arrays are used to check
that its predictions match the arms record row for row.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

YEAR = 2023
MARGIN, MIN_CELLS = -0.005, 7
ARMS_NPZ_SHA = "8eb4c70f"
PUBLISHED = ("TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support", "GAT_last",
             "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf")


def macro_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    total = 0.0
    for c in range(4):
        tp = int(np.count_nonzero((pred == c) & (truth == c)))
        fp = int(np.count_nonzero((pred == c) & (truth != c)))
        fn = int(np.count_nonzero((pred != c) & (truth == c)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return total / 4


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_means(scores: dict[str, float]) -> dict[str, float]:
    cells: dict[str, list] = {}
    for key, value in scores.items():
        t, m, s = key.split("__")
        cells.setdefault(f"{m}/{s}", []).append((t, value))
    assert all(len(v) == 4 for v in cells.values()) and len(cells) == 9, "incomplete cells"
    return {k: float(np.mean([v for _, v in sorted(vals)])) for k, vals in sorted(cells.items())}


def reading(candidate: dict[str, float], per_arm: dict[str, dict[str, float]]) -> dict:
    cand = cell_means(candidate)
    arms = {a: cell_means(s) for a, s in per_arm.items()}
    d, strongest = {}, {}
    for k in cand:
        best = max(arms, key=lambda a: arms[a][k])
        d[k], strongest[k] = cand[k] - arms[best][k], best
    dv = np.array(list(d.values()))
    mean_d = float(dv.mean())
    return {"arms": len(per_arm), "mean_d": mean_d, "cells_positive": int((dv > 0).sum()),
            "cells_at_least_margin": int((dv >= MARGIN).sum()), "min_d": float(dv.min()), "d_by_cell": d,
            "strongest_by_cell": strongest,
            "SUPERIOR": bool(mean_d > 0 and (dv > 0).sum() >= MIN_CELLS),
            "NON_INFERIOR": bool(mean_d >= MARGIN and (dv >= MARGIN).sum() >= MIN_CELLS)}


def main() -> int:
    arms_dir, frozen_path, b26_path, score_path, out_path = map(Path, sys.argv[1:6])
    assert sha(arms_dir / "arms_fdic_y2023.npz").startswith(ARMS_NPZ_SHA), "arms record hash"
    arms_json = json.loads((arms_dir / "arms_fdic_y2023.json").read_text(encoding="utf-8"))
    order = arms_json["arm_order"]
    episodes = [k for k in arms_json["episodes"] if k.startswith(str(YEAR))]
    sk = {a for a in order if "sklearn f1_score" in arms_json["arms"][a]["source"]}
    z = np.load(arms_dir / "arms_fdic_y2023.npz")
    b26 = np.load(b26_path)
    brace_frozen = np.load(frozen_path)

    scores = {a: {} for a in order}
    b26_scores, brace_pred_equal, mismatched_records = {}, 0, 0
    for key in episodes:
        t, m, s = key.split("__")
        pred, truth = z[f"pred__{key}"], z[f"truth__{t}__{s}"]
        for i, arm in enumerate(order):
            row = pred[i]
            if np.all(row == -1):
                continue
            value = (float(f1_score(truth, row, labels=list(range(4)), average="macro", zero_division=0))
                     if arm in sk else macro_f1(row, truth))
            scores[arm][key] = value
            if value != arms_json["arms"][arm]["episodes"][key][0]:
                mismatched_records += 1
        brace_pred_equal += int(np.array_equal(pred[order.index("brace")], brace_frozen[f"pred__{key}"]))
        b = b26[f"pred__{key}"]
        assert b.shape == truth.shape and np.isin(b, np.arange(4)).all(), key
        b26_scores[key] = macro_f1(b, truth)

    registered = json.loads(score_path.read_text(encoding="utf-8"))["diagnostics"]["BRACE-2.6"]
    b26_gap = max(abs(b26_scores[k] - registered[k.replace("__", "|")]["macro_f1"]) for k in episodes)

    base, matched = arms_json["sets"]["base"], arms_json["sets"]["matched"]
    sets = {"base": base, "base+matched": base + matched, "published": list(PUBLISHED)}
    result = {
        "note": "computed after the 2023 scores of BRACE-2.6 were read; report only, not a registered reading",
        "checks": {"episodes": len(episodes), "arm_scores_differing_from_record": mismatched_records,
                   "brace_predictions_equal_to_frozen_run": f"{brace_pred_equal}/{len(episodes)}",
                   "brace26_max_gap_to_2023_scoring": b26_gap},
        "brace26": {name: reading(b26_scores, {a: scores[a] for a in arms}) for name, arms in sets.items()},
        "brace_reproduced": {name: reading(scores["brace"], {a: scores[a] for a in arms}) for name, arms in sets.items()},
        "inputs": {"arms_npz": sha(arms_dir / "arms_fdic_y2023.npz"), "brace26_npz": sha(b26_path),
                   "score_json": sha(score_path), "script": sha(Path(__file__))},
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["checks"], indent=1))
    for who in ("brace26", "brace_reproduced"):
        for name, r in result[who].items():
            print(f"{who:14s} {name:13s} arms={r['arms']:3d} mean_d={r['mean_d']:+.6f} >0={r['cells_positive']}/9 "
                  f">=-0.005={r['cells_at_least_margin']}/9 min_d={r['min_d']:+.6f} "
                  f"SUP={r['SUPERIOR']} NI={r['NON_INFERIOR']}")
    ok = mismatched_records == 0 and brace_pred_equal == len(episodes) and b26_gap < 1e-12
    print("CHECKS_OK" if ok else "CHECKS_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
