"""Recompute an evaluation's readings from the stored predictions, without importing the evaluation layer.

    python analysis/recompute.py results/holdout2023      # or results/fdic, results/dev

From the arms record's arrays (pred__<t>__<rs>__<s>, truth__<t>__<s>):
  1. every arm's Macro-F1 and accuracy on every episode, compared bitwise with the arms record;
  2. per year and comparison set (base; base + matched; b13): the 9 cell means, d = BRACE's cell mean - the cellwise
     max over the set, mean d, the cell counts, SUPERIOR and NON_INFERIOR, compared bitwise with the analysis record;
  3. the outcome over the verdict years and, per year, the episode sign test against the strongest base arm;
  4. BRACE against the cellwise best of the 12 published arms (not in the analysis record; see published_compare.py).
Exits 1 on any difference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import f1_score

CLASSES = 4
MARGIN = -0.005
MIN_CELLS = 7
CANDIDATE = "brace"
PUBLISHED = ("TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support", "GAT_last",
             "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf")


def macro_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean over the 4 classes of F1 (0 when undefined), classes added in order."""
    total = 0.0
    for c in range(CLASSES):
        is_pred, is_true = pred == c, truth == c
        tp = int(np.count_nonzero(is_pred & is_true))
        fp = int(np.count_nonzero(is_pred & ~is_true))
        fn = int(np.count_nonzero(~is_pred & is_true))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return total / CLASSES


def macro_f1_sklearn(pred: np.ndarray, truth: np.ndarray) -> float:
    """The scorer the O arm is recorded with: sklearn's macro F1 over labels 0-3."""
    return float(f1_score(truth, pred, labels=list(range(CLASSES)), average="macro", zero_division=0))


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return int(np.count_nonzero(pred == truth)) / truth.size


def episode_scores(npz: np.lib.npyio.NpzFile, arm_order: list[str], episodes: list[str],
                   sklearn_scored: set[str], only: set[str] | None = None) -> dict[str, dict]:
    """{arm: {episode: (Macro-F1, accuracy)}}; rows follow arm_order, and a row of -1 means the arm lacks the
    episode."""
    out: dict[str, dict] = {a: {} for a in arm_order if only is None or a in only}
    for key in episodes:
        t, rs, s = key.split("__")
        pred = npz[f"pred__{t}__{rs}__{s}"]
        truth = npz[f"truth__{t}__{s}"]
        if pred.shape != (len(arm_order), truth.size):
            raise SystemExit(f"{key}: predictions {pred.shape}, truth {truth.shape}")
        for i, arm in enumerate(arm_order):
            if arm not in out:
                continue
            row = pred[i]
            if np.all(row == -1):
                continue
            if np.any(row < 0) or np.any(row >= CLASSES):
                raise SystemExit(f"{arm} {key}: labels outside 0..3")
            score = macro_f1_sklearn if arm in sklearn_scored else macro_f1
            out[arm][key] = (score(row, truth), accuracy(row, truth))
    return out


def cell_means(scores: dict[str, tuple], year: int) -> dict[str, float]:
    """{"rs/s": mean Macro-F1 over the year's 4 quarters}; complete cells only."""
    by_cell: dict[tuple, list] = {}
    for key, (mf1, _) in scores.items():
        t, rs, s = key.split("__")
        if int(t[:4]) == year:
            by_cell.setdefault((rs, s), []).append((t, mf1))
    out = {}
    for (rs, s), vals in by_cell.items():
        if len(vals) == 4:
            out[f"{rs}/{s}"] = float(np.mean([v for _, v in sorted(vals)]))
    return out


def reading(scores: dict[str, dict], arms: list[str], year: int) -> dict:
    cand = cell_means(scores[CANDIDATE], year)
    per = {a: cell_means(scores[a], year) for a in arms}
    if len(cand) != 9 or any(len(per[a]) != 9 for a in arms):
        return {"state": "INCOMPLETE"}
    cells = sorted(cand, key=lambda k: tuple(k.split("/")))
    d, strongest = {}, {}
    for k in cells:
        best_arm, best = None, None
        for a in arms:                      # first arm with the largest cell mean, in the set's order
            if best is None or per[a][k] > best:
                best_arm, best = a, per[a][k]
        d[k], strongest[k] = cand[k] - best, best_arm
    dv = [d[k] for k in cells]
    mean_d = float(np.mean(dv))
    left_to_right = 0.0
    for x in dv:
        left_to_right += x
    positive = sum(x > 0 for x in dv)
    at_margin = sum(x >= MARGIN for x in dv)
    return {"mean_d": mean_d, "mean_d_left_to_right": left_to_right / len(dv), "cells_positive": positive,
            "cells_at_least_margin": at_margin, "min_d": float(min(dv)), "d_by_cell": d,
            "strongest_by_cell": strongest, "SUPERIOR": bool(mean_d > 0 and positive >= MIN_CELLS),
            "NON_INFERIOR": bool(mean_d >= MARGIN and at_margin >= MIN_CELLS)}


def sign_test(scores: dict[str, dict], base: list[str], year: int) -> dict:
    keys = sorted(k for k in scores[CANDIDATE] if int(k[:4]) == year)
    means = {a: float(np.mean([scores[a][k][0] for k in keys])) for a in base}
    top = max(base, key=lambda a: means[a])
    diff = np.array([scores[CANDIDATE][k][0] - scores[top][k][0] for k in keys])
    wins, losses = int(np.sum(diff > 0)), int(np.sum(diff < 0))
    return {"strongest_base_arm": top, "episodes": len(keys), "wins": wins, "losses": losses,
            "ties": int(np.sum(diff == 0)), "mean_diff": float(np.mean(diff)),
            "sign_test_p": float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0,
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0}


def one(pattern: str, folder: Path) -> Path:
    found = sorted(p for p in folder.glob(pattern) if not p.name.startswith("runmap"))
    if len(found) != 1:
        raise SystemExit(f"expected one {pattern} in {folder}, found {[p.name for p in found]}")
    return found[0]


def main() -> int:
    folder = Path(sys.argv[1])
    arms_dir = folder / "arms" if (folder / "arms").is_dir() else folder
    arms_path = one("arms_*.json", arms_dir)
    arms_json = json.loads(arms_path.read_text(encoding="utf-8"))
    analysis = json.loads(one("analysis_*.json", folder).read_text(encoding="utf-8"))
    npz = np.load(arms_path.with_suffix(".npz"))
    arm_order, episodes = arms_json["arm_order"], arms_json["episodes"]
    years = [int(y) for y in analysis["years"]]
    verdict_years = [int(y) for y in analysis["verdict_years"]]
    bad = 0

    # 1. episode scores
    sklearn_scored = {a for a in arm_order if "sklearn f1_score" in arms_json["arms"][a]["source"]}
    print(f"   arms recorded with sklearn's f1_score (scored with it here too): {sorted(sklearn_scored)}")
    scores = episode_scores(npz, arm_order, episodes, sklearn_scored)
    common = episode_scores(npz, arm_order, episodes, set(), only=sklearn_scored) if sklearn_scored else {}
    ulps = [abs(common[a][k][0] - scores[a][k][0]) for a in common for k in common[a]]
    if ulps:
        print(f"   the same arms with the common formula: {sum(u > 0 for u in ulps)} of {len(ulps)} episodes differ, "
              f"largest {max(ulps):.3g}")
    n = worst = 0
    for arm in arm_order:
        recorded = arms_json["arms"][arm]["episodes"]
        if set(recorded) != set(scores[arm]):
            print(f"DIFF {arm}: episodes recorded {len(recorded)}, with predictions {len(scores[arm])}")
            bad += 1
            continue
        for key, (mf1, acc) in scores[arm].items():
            n += 1
            if (mf1, acc) != tuple(recorded[key]):
                worst = max(worst, abs(mf1 - recorded[key][0]), abs(acc - recorded[key][1]))
                bad += 1
                if bad <= 10:
                    print(f"DIFF {arm} {key}: recomputed {mf1!r} {acc!r}, recorded {recorded[key]}")
    print(f"1. episode scores: {n} (arm, episode) pairs over {len(arm_order)} arms and {len(episodes)} episodes; "
          f"differences {bad} (largest {worst:.3g})")

    # 2. readings
    sets = {"base": arms_json["sets"]["base"],
            "base+matched": arms_json["sets"]["base"] + arms_json["sets"]["matched"],
            "b13": arms_json["sets"]["b13"]}
    mine: dict[str, dict] = {}
    for name, arms in sets.items():
        mine[name] = {}
        stored = analysis["readings"][name]["years"]
        if len(analysis["readings"][name]["arms"] if isinstance(analysis["readings"][name]["arms"], list)
               else range(analysis["readings"][name]["arms"])) != len(arms):
            print(f"DIFF {name}: {len(arms)} arms here, the analysis has {analysis['readings'][name]['arms']}")
            bad += 1
        for y in years:
            r = reading(scores, arms, y)
            mine[name][y] = r
            reg = stored[str(y)]
            fields = ("mean_d", "cells_positive", "cells_at_least_margin", "min_d", "SUPERIOR", "NON_INFERIOR")
            diffs = [f for f in fields if r.get(f) != reg.get(f)]
            diffs += [f"d_by_cell {k}" for k in r["d_by_cell"] if r["d_by_cell"][k] != reg["d_by_cell"].get(k)]
            names = [k for k in r["strongest_by_cell"] if r["strongest_by_cell"][k] != reg["strongest_by_cell"].get(k)]
            bad += len(diffs)
            tag = "SUPERIOR" if r["SUPERIOR"] else "NON_INFERIOR" if r["NON_INFERIOR"] else "neither"
            print(f"2. {name:13s} {y}: mean d {r['mean_d']:+.6f} (left to right {r['mean_d_left_to_right']:+.6f}), "
                  f"cells > 0: {r['cells_positive']}/9, cells >= -0.005: {r['cells_at_least_margin']}/9, "
                  f"min d {r['min_d']:+.6f} -> {tag}; bitwise differences {diffs or 'none'}"
                  + (f"; strongest-arm names differ in {names}" if names else ""))

    # 3. outcome over the verdict years, and sign tests
    sup = [mine["base"][y]["SUPERIOR"] for y in verdict_years]
    ni = [mine["base"][y]["NON_INFERIOR"] for y in verdict_years]
    outcome = "A" if all(sup) else "B" if all(ni) else "C"
    print(f"3. outcome {outcome} (base SUPERIOR {sum(sup)}/{len(verdict_years)} verdict years, NON_INFERIOR "
          f"{sum(ni)}/{len(verdict_years)}); the analysis: {analysis['branch']}, base SUPERIOR years "
          f"{analysis['base_superior_years']}")
    if outcome != analysis["branch"] or sum(sup) != analysis["base_superior_years"]:
        bad += 1
    for y in years:
        st = sign_test(scores, sets["base"], y)
        reg = analysis["sign_test_vs_strongest_base_arm"][str(y)]["unrounded"]
        diffs = [f for f in st if st[f] != reg.get(f)]
        bad += len(diffs)
        print(f"   sign test {y}: vs {st['strongest_base_arm']}: {st['wins']} wins / {st['losses']} losses / "
              f"{st['ties']} ties, mean diff {st['mean_diff']:+.6f}, sign p {st['sign_test_p']:.4g}, "
              f"Wilcoxon p {st['wilcoxon_p']:.4g}; bitwise differences from the analysis {diffs or 'none'}")

    # 4. the 12 published arms as published
    missing = [a for a in PUBLISHED if a not in scores or not scores[a]]
    if missing:
        print(f"4. published arms without predictions: {missing}")
    present = [a for a in PUBLISHED if a not in missing]
    for y in years:
        whole = [a for a in present if len(cell_means(scores[a], y)) == 9]
        r = reading(scores, whole, y)
        if r.get("state") == "INCOMPLETE" or not whole:
            print(f"4. published {y}: INCOMPLETE")
            continue
        tag = "SUPERIOR" if r["SUPERIOR"] else "NON_INFERIOR" if r["NON_INFERIOR"] else "neither"
        left_out = sorted(set(present) - set(whole))
        print(f"4. published ({len(whole)} arms{', without ' + str(left_out) if left_out else ''}) {y}: "
              f"mean d {r['mean_d']:+.6f}, cells > 0: {r['cells_positive']}/9, cells >= -0.005: "
              f"{r['cells_at_least_margin']}/9, min d {r['min_d']:+.6f} -> {tag}")
    print("RECOMPUTE_OK" if bad == 0 else f"RECOMPUTE_DIFFERS ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
