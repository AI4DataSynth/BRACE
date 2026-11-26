"""fdic_eval/analyze_fdic.py: the reading of one panel's arms from arms.py's output (the criterion per year and
comparison set, the verdict, and the supporting statistics).

    python fdic_eval/analyze_fdic.py <out>/arms_<panel>.json --write <reading.json> [--brace brace] [--resamples 2000]
                                     [--no-bootstrap]

Per year and comparison set (base = primary, base + matched = secondary, b13 = build_strength_report.B):
  d(cell) = brace's cell mean - the cellwise max over the set's arms (analyze_step4a.cell_means / criterion themselves);
  SUPERIOR <=> mean d > 0 and >= 7 of 9 cells d > 0;  NON_INFERIOR <=> mean d >= -0.005 and >= 7 cells d >= -0.005.
  Missing arms, year by year: a year in which an arm of the set lacks episodes is INCOMPLETE for that set, and its
  reading without the missing arms is given beside it, labelled; a year in which brace lacks episodes, or which the arms
  record does not hold at all, is INCOMPLETE. The other years are read in full.
Tests and branch over the verdict years, each a conjunction over the years read as three-valued: False as soon as a
year that was read fails, True when every verdict year was read and holds, INCOMPLETE otherwise. Primary: base
SUPERIOR every year. Secondary (interpreted only when the primary holds): base + matched mean d > 0 every year, and its
SUPERIOR years. Branch A <=> primary True; B <=> primary False and base NON_INFERIOR every year True; C <=> primary
False and that conjunction False; INCOMPLETE otherwise, with the branches still possible.
Also: each cell's d and strongest arm; cells d > 0 with the one-sided binomial p; the sign / Wilcoxon tests against
the year's strongest base arm (explore_x17_loyo.sign_test, rounded as there, and unrounded); per-episode wins over the
per-episode max (build_strength_report.episode_wins); every arm's yearly Macro-F1 and accuracy; per quarter; brace against
the report arms (v4, v1-v3, stand-ins); the bank-level paired bootstrap (bootstrap_strength's procedure, generalised).
Each of these uses, per year, the arms present that year and lists the missing ones.

Bootstrap: numpy default_rng(bootstrap_strength.SEED), 2000 resamples per year, drawn year -> resample -> quarter ->
support seed, one query resample per (quarter, support seed) shared by every arm and model seed. The draws depend only
on the query sizes, and every year's are drawn whether or not the year is read, so a year's resamples do not depend on
which arms are present. A year uses the arms whose predictions are usable that year: a missing arm is left out (the
year's entry is INCOMPLETE, as above), and so is an arm whose predictions are unusable that year (bootstrap_strength
leaves such an HFTCRNet (year, arm) out; listed, not INCOMPLETE). A resample enters only through each bank's
multiplicity, so the confusion counts are computed as indicator matrices times the multiplicities (float32: integer
sums below 2^24 are exact in any order); Macro-F1 then follows bootstrap_strength.macro_f1_rows' own lines on those
counts, and cells / d / mean d follow bootstrap_strength.year_statistic's arithmetic (checked bitwise against
bootstrap_strength.macro_f1_rows and year_statistic themselves on the first resamples of every year).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

import fdic_common as C
from fdic_common import A, AV, BS, X17, bsr

MARGIN = -0.005
MIN_CELLS = 7
CELLS = 9
RESAMPLES = BS.RESAMPLES
SEED = BS.SEED
CHUNK = 250
CHECKED_RESAMPLES = 2
"""Resamples per year re-computed with bootstrap_strength.macro_f1_rows + year_statistic and compared bitwise."""
WITHOUT_MISSING_LABEL = ("reading without the missing arms (registration section 5: reported beside the INCOMPLETE "
                         "year, labelled; not the registered reading)")
REGISTERED_YEARS = [2023]
"""The verdict years: the held-out year 2023 alone; 2019-2022 are read and reported beside it (the development years,
run again only so that every cross-year input is the development protocol's)."""
SPEC = C.HERE / "arms_spec.json"


def same_sets(sets: dict, spec_sets: dict, d_star_mode: str) -> bool:
    """The record's comparison sets are the spec's (a panel_best run may name its two U* arms by another c)."""
    if d_star_mode == "fixed":
        return sets == spec_sets
    if {k: sets[k] for k in ("matched", "b13")} != {k: spec_sets[k] for k in ("matched", "b13")} or \
            len(sets["base"]) != len(spec_sets["base"]):
        return False
    return all(a == b or (a.startswith("x13:") and a.split("+U")[0] == b.split("+U")[0] and "adapt" not in a + b)
               for a, b in zip(sets["base"], spec_sets["base"]))


# ------------------------------------------------------------------------------------------------ data
class Arms:
    """arms.py's output: per arm the episodes it has (Macro-F1, accuracy) and those whose predictions are unusable;
    the predictions on demand (bootstrap). The record must name the arms_spec.json in fdic_eval (sha256) and hold
    its sets."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rec = json.loads(self.path.read_text(encoding="utf-8"))
        self.npz_path = self.path.with_suffix(".npz")
        self.sha256 = {"json": C.sha256_file(self.path), "npz": C.sha256_file(self.npz_path)}
        if self.sha256["npz"] != self.rec["arrays_sha256"]:
            raise SystemExit(f"{self.npz_path.name}: not the arrays {self.path.name} names")
        self.spec_sha256 = C.sha256_file(SPEC)
        if self.rec.get("arms_spec_sha256") != self.spec_sha256:
            raise SystemExit(f"{self.path.name}: written against another arms_spec.json than {SPEC}")
        if not same_sets(self.rec["sets"], json.loads(SPEC.read_text(encoding="utf-8"))["sets"],
                         self.rec["d_star_mode"]):
            raise SystemExit(f"{self.path.name}: its comparison sets are not arms_spec.json's")
        self.years = [int(y) for y in self.rec["years"]]
        self.keys = [(t, int(rs), int(s)) for t, rs, s in (k.split("__") for k in self.rec["episodes"])]
        if self.keys != C.episodes_of(self.years):
            raise SystemExit("the episodes are not the run's years in order")
        index = {C.ep_key(*k): k for k in self.keys}
        self.order = list(self.rec["arm_order"])
        self.mf1: dict = {}
        self.acc: dict = {}
        self.unusable: dict = {}
        for name in self.order:
            info = self.rec["arms"][name]
            eps = info["episodes"]
            stray = sorted(set(eps) - set(index))
            if stray:
                raise SystemExit(f"{name}: episodes {stray[:3]} are not the run's")
            self.mf1[name] = {k: eps[C.ep_key(*k)][0] for k in self.keys if C.ep_key(*k) in eps}
            self.acc[name] = {k: eps[C.ep_key(*k)][1] for k in self.keys if C.ep_key(*k) in eps}
            bad = info.get("predictions_unusable", [])
            if not set(bad) <= set(eps):
                raise SystemExit(f"{name}: predictions unusable in an episode it does not have")
            self.unusable[name] = {index[e] for e in bad}
        self.shared = {n: bool(self.rec["arms"][n].get("shared_across_model_seeds")) for n in self.order}
        self.sets = {k: list(v) for k, v in self.rec["sets"].items()}
        self._z = None
        self._pm: dict = {}

    def z(self):
        if self._z is None:
            self._z = np.load(self.npz_path)
        return self._z

    def truth(self, t: str, s: int) -> np.ndarray:
        return self.z()[f"truth__{t}__{s}"].astype(np.int64)

    def pred(self, name: str, t: str, rs: int, s: int) -> np.ndarray:
        key = C.ep_key(t, rs, s)
        if key not in self._pm:
            self._pm[key] = self.z()[f"pred__{key}"]
        row = self._pm[key][self.order.index(name)]
        if row.min() < 0:
            raise SystemExit(f"{name} {key}: no usable predictions (a -1 row)")
        return row

    def ep(self, names, years=None) -> dict:
        """{(t, rs, s): {arm: Macro-F1}} for `names` (the development functions' episode dict, in the run's episode
        order); an arm lacking an episode is absent from that row, as in the development dicts."""
        ys = set(self.years if years is None else years)
        return {k: {n: self.mf1[n][k] for n in names if n in self.mf1 and k in self.mf1[n]}
                for k in self.keys if int(k[0][:4]) in ys}


def year_keys(arms, y: int) -> list[tuple]:
    return [k for k in arms.keys if int(k[0][:4]) == y]


def present(arms, name: str, y: int) -> bool:
    """The arm has a Macro-F1 in every episode of year y."""
    return name in arms.mf1 and all(k in arms.mf1[name] for k in year_keys(arms, y))


def usable(arms, name: str, y: int) -> bool:
    """present, and every one of its year-y predictions usable (the bootstrap's rows)."""
    bad = getattr(arms, "unusable", {}).get(name, ())
    return present(arms, name, y) and not any(int(k[0][:4]) == y for k in bad)


# ------------------------------------------------------------------------------------------------ criterion
def judge(d: list[float]) -> dict:
    """The criterion on one year's nine cell differences (in cell order)."""
    if len(d) != CELLS:
        raise ValueError(f"{len(d)} cells, expected {CELLS}")
    mean = float(np.mean(d))
    pos = int(sum(x > 0 for x in d))
    ni = int(sum(x >= MARGIN for x in d))
    return {"mean_d": mean, "cells_positive": pos, "cells_at_least_margin": ni, "min_d": float(min(d)),
            "SUPERIOR": bool(mean > 0 and pos >= MIN_CELLS), "NON_INFERIOR": bool(mean >= MARGIN and ni >= MIN_CELLS),
            "cells_positive_one_sided_binomial_p": float(binomtest(pos, CELLS, 0.5, alternative="greater").pvalue)}


def reading(arms, cand: str, set_arms: list[str], years: list[int]) -> dict:
    """analyze_step4a.criterion on `cand` against `set_arms` in `years` (every one of them present in each year), with
    each cell's d and the NON_INFERIOR form beside; the development function's state must agree with SUPERIOR."""
    lacking = [(a, y) for y in years for a in (*set_arms, cand) if not present(arms, a, y)]
    if lacking:
        raise SystemExit(f"reading of {cand}: {lacking[:5]} lack episodes (set_reading handles missing arms)")
    main_ep = AV.as_main(arms.ep([*set_arms, cand], years), cand)
    with C.patched(A, "YEARS", tuple(years)):
        crit = A.criterion(main_ep, tuple(set_arms))
    out = {}
    for y in years:
        r = crit[str(y)]
        if r["state"] == "INCOMPLETE":
            raise SystemExit(f"{cand} {y}: an arm of the set lacks a cell although every arm is present")
        main = A.cell_means(main_ep, "v4", y)
        per = {a: A.cell_means(main_ep, a, y) for a in set_arms}
        keys = sorted(main)
        d = [main[k] - max(per[a][k] for a in set_arms) for k in keys]
        j = judge(d)
        if j["SUPERIOR"] != (r["state"] == "HOLDS") or j["mean_d"] != r["mean_d"] or \
                j["cells_positive"] != r["cells_positive"]:
            raise SystemExit(f"{cand} {y}: the reading disagrees with analyze_step4a.criterion")
        out[str(y)] = {**j, "state": r["state"], "short": list(X17.short(r)),
                       "d_by_cell": {f"{k[0]}/{k[1]}": v for k, v in zip(keys, d)},
                       "strongest_by_cell": r["strongest_by_cell"],
                       "brace_cell_means": {f"{k[0]}/{k[1]}": main[k] for k in keys}}
    return out


def set_reading(arms, cand: str, label: str, members: list[str], years: list[int]) -> dict:
    """One comparison set, year by year: a year in which an arm of the set lacks episodes is INCOMPLETE for the set,
    with the reading without the missing arms beside it; a year in which the candidate lacks episodes is INCOMPLETE.
    analyze_step4a.criterion on the full set must say INCOMPLETE for exactly those arms."""
    if not members:
        raise SystemExit(f"{label}: a comparison set without arms")
    out: dict = {"set": label, "arms": len(members), "missing_by_year": {}, "years": {}}
    for y in years:
        missing = [a for a in members if not present(arms, a, y)]
        out["missing_by_year"][str(y)] = missing
        if not present(arms, cand, y):
            out["years"][str(y)] = {"state": "INCOMPLETE", "reason": f"{cand} lacks episodes of {y}",
                                    "missing": missing}
            continue
        full_ep = AV.as_main(arms.ep([*members, cand], [y]), cand)
        with C.patched(A, "YEARS", (y,)):
            dev = A.criterion(full_ep, tuple(members))[str(y)]
        if (dev["state"] == "INCOMPLETE") != bool(missing) or (missing and dev["missing"] != missing):
            raise SystemExit(f"{label} {y}: analyze_step4a.criterion's INCOMPLETE is not the missing arms {missing}")
        here = [a for a in members if a not in missing]
        if not here:
            out["years"][str(y)] = {"state": "INCOMPLETE", "reason": "no arm of the set has the year's episodes",
                                    "missing": missing, "arms_present": 0}
            continue
        r = reading(arms, cand, here, [y])[str(y)]
        if missing:
            out["years"][str(y)] = {"state": "INCOMPLETE", "reason": "arms of the set lack episodes",
                                    "missing": missing, "arms_present": len(here),
                                    "reading_without_missing_arms": {"label": WITHOUT_MISSING_LABEL, **r}}
        else:
            out["years"][str(y)] = r
    return out


def without_missing(years_of_set: dict) -> dict:
    """A set's yearly entries with each INCOMPLETE year replaced by its reading without the missing arms (when brace is
    present that year)."""
    return {y: e.get("reading_without_missing_arms", e) for y, e in years_of_set.items()}


def sign_tests(arms, cand: str, base: list[str], years: list[int]) -> dict:
    """explore_x17_loyo.sign_test (its rounding) and the same test unrounded, per year against the year's strongest
    base arm among those present that year (the missing ones listed; such a year is labelled INCOMPLETE)."""
    out = {}
    for y in years:
        if not present(arms, cand, y):
            out[str(y)] = {"state": "INCOMPLETE", "reason": f"{cand} lacks episodes of {y}"}
            continue
        here = [a for a in base if present(arms, a, y)]
        missing = [a for a in base if a not in here]
        if not here:
            out[str(y)] = {"state": "INCOMPLETE", "reason": "no base arm has the year's episodes"}
            continue
        ep = arms.ep([*here, cand], [y])
        with C.patched(X17, "YEARS", (str(y),)):
            r = X17.sign_test(ep, cand, tuple(here))[str(y)]
        rows = list(ep.values())
        best = max(here, key=lambda a: float(np.mean([row[a] for row in rows])))
        diff = [row[cand] - row[best] for row in rows]
        wins, losses = sum(x > 0 for x in diff), sum(x < 0 for x in diff)
        exact = {"strongest_base_arm": best, "episodes": len(diff), "wins": wins, "losses": losses,
                 "ties": len(diff) - wins - losses, "mean_diff": float(np.mean(diff)),
                 "sign_test_p": float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else None,
                 "wilcoxon_p": float(wilcoxon(diff).pvalue) if any(diff) else None}
        if (r["strongest_base_arm"], r["wins"], r["losses"]) != (best, wins, losses):
            raise SystemExit(f"{y}: the unrounded sign test is not explore_x17_loyo.sign_test's")
        out[str(y)] = {"x17_sign_test": r, "unrounded": exact, "base_arms": len(here), "base_arms_missing": missing,
                       **({"state": "INCOMPLETE", "label": "against the base arms present that year"}
                          if missing else {})}
    return out


def episode_wins(arms, cand: str, members: list[str], years: list[int]) -> dict:
    """build_strength_report.episode_wins per year, on the arms of the set present that year (the missing listed)."""
    out = {}
    for y in years:
        if not present(arms, cand, y):
            out[str(y)] = {"state": "INCOMPLETE", "reason": f"{cand} lacks episodes of {y}"}
            continue
        here = tuple(a for a in members if present(arms, a, y))
        if not here:
            out[str(y)] = {"state": "INCOMPLETE", "reason": "no arm of the set has the year's episodes"}
            continue
        with C.patched(bsr, "YEARS", (y,)):
            r = bsr.episode_wins(arms.ep([*here, cand], [y]), cand, here)[str(y)]
        missing = [a for a in members if a not in here]
        out[str(y)] = {**r, "arms": len(here), "arms_missing": missing, **({"state": "INCOMPLETE"} if missing else {})}
    return out


def yearly_rows(arms, names: list[str], years: list[int]) -> dict:
    out = {}
    for n in names:
        row = {}
        for y in years:
            ks = year_keys(arms, y)
            if present(arms, n, y):
                row[str(y)] = {"mf1": float(np.mean([arms.mf1[n][k] for k in ks])),
                               "acc": float(np.mean([arms.acc[n][k] for k in ks]))}
            else:
                row[str(y)] = {"state": "MISSING", "episodes_present": sum(k in arms.mf1.get(n, {}) for k in ks)}
        row["all_years_mf1"] = (float(np.mean([arms.mf1[n][k] for k in arms.keys]))
                                if all(present(arms, n, y) for y in years) else None)
        out[n] = row
    return out


def per_quarter(arms, cand: str, sets: dict[str, list[str]], years: list[int]) -> dict:
    out = {}
    for y in years:
        here = {label: [a for a in m if present(arms, a, y)] for label, m in sets.items()}
        for t in C.quarters_of(y):
            if not present(arms, cand, y):
                out[t] = {"state": "INCOMPLETE", "reason": f"{cand} lacks episodes of {y}"}
                continue
            ks = [k for k in arms.keys if k[0] == t]
            row = {"brace_mf1": float(np.mean([arms.mf1[cand][k] for k in ks])),
                   "brace_acc": float(np.mean([arms.acc[cand][k] for k in ks]))}
            for label, members in sets.items():
                pres = here[label]
                if not pres:
                    row[label] = {"state": "INCOMPLETE", "reason": "no arm of the set present"}
                    continue
                means = {a: float(np.mean([arms.mf1[a][k] for k in ks])) for a in pres}
                best = max(pres, key=lambda a: means[a])
                d = [arms.mf1[cand][k] - max(arms.mf1[a][k] for a in pres) for k in ks]
                missing = [a for a in members if a not in pres]
                row[label] = {"best_arm": best, "best_arm_mf1": means[best],
                              "brace_minus_best_arm": row["brace_mf1"] - means[best], "episode_d_mean": float(np.mean(d)),
                              "episodes_won": int(sum(x > 0 for x in d)), "episodes": len(d),
                              "arms_present": len(pres), "arms_missing": missing,
                              **({"state": "INCOMPLETE"} if missing else {})}
            out[t] = row
    return out


def versus(arms, cand: str, other: str, years: list[int]) -> dict:
    """brace minus a report arm: per year the mean over the nine cells of the cell difference, and cells positive."""
    out = {}
    for y in years:
        lacking = [n for n in (cand, other) if not present(arms, n, y)]
        if lacking:
            out[str(y)] = {"state": "INCOMPLETE", "missing": lacking}
            continue
        ep = arms.ep([cand, other], [y])
        mine, theirs = A.cell_means(ep, cand, y), A.cell_means(ep, other, y)
        d = [mine[k] - theirs[k] for k in sorted(mine)]
        e = [arms.mf1[cand][k] - arms.mf1[other][k] for k in year_keys(arms, y)]
        out[str(y)] = {"mean_d": float(np.mean(d)), "cells_positive": int(sum(x > 0 for x in d)),
                       "episodes_won": int(sum(x > 0 for x in e)), "episodes_lost": int(sum(x < 0 for x in e))}
    return out


# ------------------------------------------------------------------------------------------------ bootstrap
def f1_from_conf(conf: np.ndarray) -> np.ndarray:
    """bootstrap_strength.macro_f1_rows from its confusion counts on (its arithmetic, unchanged): conf is int64
    [row, true, pred]."""
    tp = conf[:, np.arange(4), np.arange(4)].astype(np.float64)
    fp = conf.sum(axis=1) - tp
    fn = conf.sum(axis=2) - tp
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean(axis=1)


class Block:
    """One (quarter, support seed): its query labels and the distinct prediction rows of every (arm, model seed)
    row, as indicator matrices per true class (for the multiplicity products)."""

    def __init__(self, truth: np.ndarray, preds: np.ndarray):
        if preds.min() < 0 or preds.max() > 3 or truth.min() < 0 or truth.max() > 3:
            raise SystemExit("a prediction or label outside the classes 0-3 (a missing arm's -1 row?)")
        self.truth = truth
        self.n = len(truth)
        if self.n >= 2 ** 24:
            raise SystemExit("a query too large for exact float32 counts")
        self.uniq, self.inverse = np.unique(preds, axis=0, return_inverse=True)
        self.inverse = self.inverse.reshape(-1)
        self.by_class = [np.flatnonzero(truth == c) for c in range(4)]
        u = len(self.uniq)
        self.ind = []
        for c in range(4):
            cols = self.uniq[:, self.by_class[c]]                          # (U, n_c)
            m = np.zeros((u, 4, len(self.by_class[c])), np.float32)
            for p in range(4):
                m[:, p, :] = cols == p
            self.ind.append(m.reshape(u * 4, -1))

    def f1(self, w: np.ndarray) -> np.ndarray:
        """Macro-F1 of every row under the multiplicities w (n x R, float32): rows x R."""
        u, r = len(self.uniq), w.shape[1]
        conf = np.empty((u, r, 4, 4), np.int64)                            # [row, resample, true, pred]
        for c in range(4):
            counts = self.ind[c] @ w[self.by_class[c], :]                   # (U*4, R), exact integers
            conf[:, :, c, :] = counts.reshape(u, 4, r).transpose(0, 2, 1)
        return f1_from_conf(conf.reshape(u * r, 4, 4)).reshape(u, r)[self.inverse]


def bootstrap(arms, cands: dict[str, str], sets: dict[str, list[str]], years: list[int],
              resamples: int = RESAMPLES, seed: int = SEED, check: int = CHECKED_RESAMPLES) -> dict:
    """bootstrap_strength's procedure for every (candidate, set), year by year on the arms whose predictions are usable
    that year: per year the unresampled mean d (its macro_f1_rows + year_statistic, as it reports), the 2.5 / 97.5
    percentiles over the resamples, and the shares of resamples with d > 0, with SUPERIOR and with NON_INFERIOR. The
    output lists, per year, the arms left out of each set (missing: the entry is INCOMPLETE; predictions unusable:
    listed) and what is not read (a candidate without usable predictions that year, a set without any usable arm)."""
    for n in cands.values():
        if arms.shared.get(n, False):
            raise SystemExit(f"{n}: a candidate must have a row per model seed")
    if any(not m for m in sets.values()):
        raise SystemExit("bootstrap: a comparison set without arms")
    rng = np.random.default_rng(seed)
    out: dict = {"resamples": resamples, "seed": seed, "candidates": cands, "rows": {}, "set_arms": {},
                 "left_out": {}, "not_read": {}, "checked_against_bootstrap_strength": 0, "years": {}}
    started = time.monotonic()
    for y in years:
        keys = [(t, s) for t in C.quarters_of(y) for s in C.SUPPORT_SEEDS]
        sizes = {k: len(arms.truth(*k)) for k in keys}                      # the draws depend on these only
        cands_y = {c: n for c, n in cands.items() if usable(arms, n, y)}
        members = {label: [a for a in m if usable(arms, a, y)] for label, m in sets.items()}
        pairs = [(c, label) for c in cands_y for label in sets if members[label]]
        out["left_out"][str(y)] = {label: {"missing": [a for a in m if not present(arms, a, y)],
                                           "predictions_unusable": [a for a in m if present(arms, a, y)
                                                                    and a not in members[label]]}
                                   for label, m in sets.items()}
        out["set_arms"][str(y)] = {label: len(m) for label, m in members.items()}
        out["not_read"][str(y)] = {"candidates": [c for c in cands if c not in cands_y],
                                   "sets": [label for label in sets if not members[label]]}
        rows: list[tuple] = []                 # bootstrap_strength's rows: (arm, model seed), a shared arm (O) once
        if pairs:
            names = list(dict.fromkeys([*cands_y.values(), *(a for label in sets for a in members[label])]))
            for n in names:
                rows += [(n, None)] if arms.shared.get(n, False) else [(n, rs) for rs in C.MODEL_SEEDS]
            index = {row: i for i, row in enumerate(rows)}
            set_rows = {label: {rs: np.array([index[(a, None)] if arms.shared.get(a, False) else index[(a, rs)]
                                              for a in members[label]]) for rs in C.MODEL_SEEDS}
                        for label in sets if members[label]}
            blocks, preds_of = {}, {}
            for t, s in keys:
                p = np.stack([arms.pred(n, t, 0 if rs is None else rs, s) for n, rs in rows]).astype(np.int8)
                for n in names:
                    if arms.shared.get(n, False) and any(
                            not np.array_equal(arms.pred(n, t, rs, s), p[index[(n, None)]]) for rs in C.MODEL_SEEDS):
                        raise SystemExit(f"{n} {t}/{s}: a shared arm differs between model seeds")
                blocks[(t, s)] = Block(arms.truth(t, s), p)
                preds_of[(t, s)] = p
            # unresampled: bootstrap_strength's own functions
            point = {k: dict(zip(rows, BS.macro_f1_rows(blocks[k].truth, preds_of[k].astype(np.int64))))
                     for k in keys}
            stats = {pair: {"d": [], "pos": [], "ni": []} for pair in pairs}
        out["rows"][str(y)] = len(rows)
        done = 0
        while done < resamples:
            r_c = min(CHUNK, resamples - done)
            w = {k: np.empty((sizes[k], r_c), np.float32) for k in keys} if pairs else {}
            drawn = {}
            for j in range(r_c):
                for k in keys:
                    idx = rng.integers(0, sizes[k], size=sizes[k])
                    if pairs:
                        w[k][:, j] = np.bincount(idx, minlength=sizes[k])
                        if done + j < check:
                            drawn[(j, k)] = idx
            if pairs:
                f1 = {k: blocks[k].f1(w[k]) for k in keys}                 # rows x r_c
                cells = {s: np.stack([f1[(t, s)] for t in C.quarters_of(y)], axis=-1).mean(axis=-1)
                         for s in C.SUPPORT_SEEDS}                          # rows x r_c
                for c_label, label in pairs:
                    cand = cands_y[c_label]
                    d = np.empty((r_c, CELLS))
                    col = 0
                    for rs in C.MODEL_SEEDS:
                        for s in C.SUPPORT_SEEDS:
                            best = cells[s][set_rows[label][rs]].max(axis=0)
                            d[:, col] = cells[s][index[(cand, rs)]] - best
                            col += 1
                    st = stats[(c_label, label)]
                    st["d"].extend(d.mean(axis=-1).tolist())
                    st["pos"].extend((d > 0).sum(axis=1).tolist())
                    st["ni"].extend((d >= MARGIN).sum(axis=1).tolist())
                for j in range(min(r_c, max(0, check - done))):            # the first resamples, the slow way
                    f1_ref = {k: dict(zip(rows, BS.macro_f1_rows(blocks[k].truth[drawn[(j, k)]],
                                                                 preds_of[k][:, drawn[(j, k)]].astype(np.int64))))
                              for k in keys}
                    for k in keys:
                        fast = f1[k][:, j]
                        if not all(fast[i] == f1_ref[k][row] for i, row in enumerate(rows)):
                            raise SystemExit(f"bootstrap {y} resample {done + j} {k}: Macro-F1 differs from "
                                             "macro_f1_rows")
                    for c_label, label in pairs:
                        b_rows = {rows[i] for rs in C.MODEL_SEEDS for i in set_rows[label][rs]}
                        ref = BS.year_statistic(f1_ref, y, cands_y[c_label], b_rows)
                        st = stats[(c_label, label)]
                        if (st["d"][done + j], st["pos"][done + j]) != ref:
                            raise SystemExit(f"bootstrap {y} resample {done + j}: d differs from year_statistic")
                    out["checked_against_bootstrap_strength"] += 1
            done += r_c
        if not pairs:
            print(f"bootstrap {y}: nothing to read, its draws consumed ({time.monotonic() - started:.0f}s)", flush=True)
            continue
        out["years"][str(y)] = {}
        for c_label, label in pairs:
            b_rows = {rows[i] for rs in C.MODEL_SEEDS for i in set_rows[label][rs]}
            d0, pos0 = BS.year_statistic(point, y, cands_y[c_label], b_rows)
            st = stats[(c_label, label)]
            s_arr = np.array(st["d"])
            holds = sum(dd > 0 and p >= MIN_CELLS for dd, p in zip(st["d"], st["pos"]))
            ni = sum(dd >= MARGIN and q >= MIN_CELLS for dd, q in zip(st["d"], st["ni"]))
            left = out["left_out"][str(y)][label]
            out["years"][str(y)].setdefault(c_label, {})[label] = {
                "mean_d": d0, "cells_positive": pos0,
                "ci95": [float(np.percentile(s_arr, 2.5)), float(np.percentile(s_arr, 97.5))],
                "share_d_positive": float((s_arr > 0).mean()), "share_criterion_holds": holds / resamples,
                "share_non_inferior_holds": ni / resamples,
                **({"state": "INCOMPLETE", "arms_missing": left["missing"]} if left["missing"] else {}),
                **({"arms_left_out_predictions_unusable": left["predictions_unusable"]}
                   if left["predictions_unusable"] else {})}
        print(f"bootstrap {y} done ({time.monotonic() - started:.0f}s)", flush=True)
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


# ------------------------------------------------------------------------------------------------ main
def every_year(values: list) -> bool | str:
    """A conjunction over the years, three-valued (None = the year is INCOMPLETE): False as soon as a year read is
    False, True when every year was read and is True, "INCOMPLETE" otherwise."""
    if not values:
        raise ValueError("a conjunction over no year")
    if any(v is False for v in values):
        return False
    if all(v is True for v in values):
        return True
    return "INCOMPLETE"


def verdict(readings: dict[str, dict], years: list[int]) -> dict:
    """The tests and the branch from per-set yearly readings: the primary test (base SUPERIOR every year), the
    secondary (base + matched mean d > 0 every year; interpreted only when the primary holds; its SUPERIOR years
    beside), and the branch: A <=> primary True; B <=> primary False and base NON_INFERIOR every year True;
    C <=> primary False and that False; else INCOMPLETE, with the branches the INCOMPLETE years leave possible."""
    def field(label: str, test) -> list:
        r = readings[label]
        return [None if r[str(y)].get("state") == "INCOMPLETE" else bool(test(r[str(y)])) for y in years]
    base_sup = field("base", lambda e: e["SUPERIOR"])
    base_ni = field("base", lambda e: e["NON_INFERIOR"])
    bm_pos = field("base+matched", lambda e: e["mean_d"] > 0)
    bm_sup = field("base+matched", lambda e: e["SUPERIOR"])
    primary, non_inferior = every_year(base_sup), every_year(base_ni)
    if primary is True:
        possible = ["A"]
    elif primary is False:
        possible = ["B"] if non_inferior is True else ["C"] if non_inferior is False else ["B", "C"]
    else:                                 # every year read is SUPERIOR (so NON_INFERIOR); the others could be anything
        possible = ["A", "B", "C"]
    return {"verdict_years": years,
            "primary_base_superior_every_year": primary,
            "base_superior_years": sum(x is True for x in base_sup),
            "base_non_inferior_every_year": non_inferior,
            "base_by_year": {str(y): "INCOMPLETE" if s is None else "SUPERIOR" if s else
                             "NON_INFERIOR" if n else "NEITHER" for y, s, n in zip(years, base_sup, base_ni)},
            "secondary_base+matched_mean_d_positive_every_year": every_year(bm_pos),
            "secondary_interpreted": primary is True,
            "secondary_base+matched_superior_years": sum(x is True for x in bm_sup),
            "base+matched_by_year": {str(y): "INCOMPLETE" if p is None else
                                     f"mean d {'> 0' if p else '<= 0'}, {'SUPERIOR' if s else 'not SUPERIOR'}"
                                     for y, p, s in zip(years, bm_pos, bm_sup)},
            "incomplete_years": {label: [y for y in years if readings[label][str(y)].get("state") == "INCOMPLETE"]
                                 for label in readings},
            "branch": possible[0] if len(possible) == 1 else "INCOMPLETE", "possible_branches": possible}


def analyze(arms, cand: str = "brace", resamples: int | None = RESAMPLES) -> dict:
    years = arms.years
    sets = {"base": arms.sets["base"], "base+matched": arms.sets["base"] + arms.sets["matched"],
            "b13": arms.sets["b13"]}
    out: dict = {"arms_file": {"path": str(getattr(arms, "path", "")), **getattr(arms, "sha256", {})},
                 "arms_spec_sha256": getattr(arms, "spec_sha256", None), "panel": arms.rec["panel"],
                 "graph_free_only": arms.rec["graph_free_only"], "candidate": cand, "years": years,
                 "declared_missing": arms.rec.get("declared_missing", {}),
                 "declared_evidence": arms.rec.get("declared_evidence", {}), "not_computed": arms.rec["not_computed"],
                 "incomplete_arms": arms.rec["incomplete_arms"],
                 "predictions_unusable": arms.rec.get("predictions_unusable", {}),
                 "d_star_mode": arms.rec["d_star_mode"], "criteria": {"margin": MARGIN, "min_cells": MIN_CELLS}}
    readings = {label: set_reading(arms, cand, label, m, years) for label, m in sets.items()}
    absent = [y for y in REGISTERED_YEARS if y not in years]       # the arms layer did not run the year at all
    for r in readings.values():
        for y in absent:
            r["years"][str(y)] = {"state": "INCOMPLETE", "reason": "the arms record holds no episode of this year"}
        r["years"] = {str(y): r["years"][str(y)] for y in sorted({*years, *REGISTERED_YEARS})}
    out["registered_years_absent"] = absent
    out["readings"] = readings
    out.update(verdict({label: r["years"] for label, r in readings.items()}, REGISTERED_YEARS))
    if any(e.get("state") == "INCOMPLETE" for r in readings.values() for e in r["years"].values()):
        out["without_missing_arms"] = {"label": WITHOUT_MISSING_LABEL,
                                       **verdict({label: without_missing(r["years"]) for label, r in readings.items()},
                                                 REGISTERED_YEARS)}
    out["sign_test_vs_strongest_base_arm"] = sign_tests(arms, cand, sets["base"], years)
    out["episode_wins"] = {label: episode_wins(arms, cand, m, years) for label, m in sets.items()}
    out["per_quarter"] = per_quarter(arms, cand, sets, years)
    report = [n for n in ("brace", "v4", "v1", "v2", "v3", "brace_x25", "brace_em") if n in arms.mf1 and n != cand]
    out["brace_minus_report_arms"] = {n: versus(arms, cand, n, years) for n in report}
    out["yearly"] = yearly_rows(arms, list(arms.mf1), years)
    if resamples:
        out["bootstrap"] = bootstrap(arms, {"brace": cand}, sets, years, resamples)
    return out


def brief_of(r: dict) -> str:
    return (f"{'SUP' if r['SUPERIOR'] else 'NI' if r['NON_INFERIOR'] else 'FAIL'} "
            f"{r['mean_d']:+.4f}({r['cells_positive']})")


def main(argv: list[str] | None = None) -> None:
    C.module_hashes()                   # the code as imported; the record's hashes are checked against it
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", type=Path)
    ap.add_argument("--write", type=Path, required=True)
    ap.add_argument("--brace", default="brace", help="the candidate arm (default brace)")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args(argv)
    if args.write.exists():
        raise SystemExit(f"{args.write} exists (the reading is written once)")
    started = time.monotonic()
    arms = Arms(args.arms)
    out = analyze(arms, args.brace, None if args.no_bootstrap else args.resamples)
    out["modules_sha256"] = C.module_hashes()
    out["environment"] = C.environment()
    out["seconds"] = round(time.monotonic() - started, 1)
    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    brief = {"candidate": args.brace, "branch": out["branch"], "possible_branches": out["possible_branches"],
             "primary": out["primary_base_superior_every_year"],
             "secondary": out["secondary_base+matched_mean_d_positive_every_year"]}
    if "without_missing_arms" in out:
        w = out["without_missing_arms"]
        brief["without_missing_arms (labelled, not the registered reading)"] = {
            "branch": w["branch"], "primary": w["primary_base_superior_every_year"],
            "secondary": w["secondary_base+matched_mean_d_positive_every_year"]}
    for label in ("base", "base+matched", "b13"):
        row = {}
        for y, r in out["readings"][label]["years"].items():
            if r.get("state") != "INCOMPLETE":
                row[y] = brief_of(r)
            elif "reading_without_missing_arms" in r:
                w = brief_of(r["reading_without_missing_arms"])
                row[y] = f"INCOMPLETE; without {len(r['missing'])} missing: {w}"
            else:
                row[y] = f"INCOMPLETE ({r['reason']})"
        brief[label] = row
    print(json.dumps(brief, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
