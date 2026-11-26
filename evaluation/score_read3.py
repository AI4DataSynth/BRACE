"""Registered scoring of reading 3 and prediction-only archive verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
import numpy as np
import score_pilot as pilot

K = pilot.brace_stack
ROOT = pilot.ROOT
G8S = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "Gplain", "TabPFN-hssl")
MODELS, SUPPORTS = (0, 1, 2), (43, 44, 45)
CELLS = tuple((m, s) for m in MODELS for s in SUPPORTS)
INPUTS: dict[str, str] = {}


def track(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        INPUTS[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return path


@lru_cache(None)
def labels(target):
    track(pilot.DATA / f"{pilot.previous_quarter(target)}.csv")
    return pilot.labels(target)


def quarters(years):
    return tuple(f"{y}Q{q}" for y in years for q in range(1, 5))


def rows(target, seed):
    y = labels(target)
    support, query, _ = pilot.fewshot_indices(y, 100, seed)
    return np.asarray(support), np.asarray(query), y


def probability(p, n, name):
    p = np.asarray(p)
    if p.shape != (n, 4) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError(f"{name}: invalid probability shape, range or finiteness")
    if not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError(f"{name}: probability rows do not sum to one")
    return p


def decode(q, o, ys):
    cal, _ = K.bcts_exact(q, o, ys)
    return np.asarray(K.wopt(cal)[0], dtype=np.int64)


def load_archive(directories, winner, targets, estimators=(1, 4), models=MODELS, support_seeds=SUPPORTS, arms=None, arm=None):
    """Return raw probabilities and independently decoded predictions; never trust stored labels."""
    result, checks = {}, {}
    final_arm = arm or winner
    arms = (final_arm, "B1", "T0") if arms is None else arms
    for arm in arms:
        for e in ((1,) if arm == "T0" else estimators):
            for m in ((0,) if arm == "T0" else models):
                training_seed = m if arm == final_arm else 0
                for s in support_seeds:
                    for t in targets:
                        stem = f"{arm}_train{training_seed}_E{e}_{t}_model{m}_support{s}"
                        matches = [Path(d) / (stem + ".npz") for d in directories if (Path(d) / (stem + ".npz")).exists()]
                        if len(matches) != 1:
                            raise ValueError(f"{stem}: expected exactly one archive, found {len(matches)}")
                        path = track(matches[0])
                        with np.load(path, allow_pickle=False) as z:
                            if set(z.files) != pilot.ARRAY_KEYS:
                                raise ValueError(f"{stem}: unexpected array keys")
                            a = {k: z[k] for k in z.files}
                        meta = json.loads(track(path.with_suffix(".json")).read_text(encoding="utf-8"))
                        identity = tuple(meta[k] for k in ("candidate", "training_seed", "target", "estimators", "model_seed", "support_seed"))
                        if identity != (arm, training_seed, t, e, m, s):
                            raise ValueError(f"{stem}: metadata identity mismatch")
                        support, query, y = rows(t, s)
                        if not np.array_equal(a["support"], support) or not np.array_equal(a["query"], query):
                            raise ValueError(f"{stem}: support or query differs from the protocol")
                        if not np.array_equal(a["support_labels"], y[support]):
                            raise ValueError(f"{stem}: support labels differ from node files")
                        q = probability(a["query_probability"], len(query), stem)
                        o = probability(a["oof_probability"], len(support), stem)
                        pred = decode(q, o, y[support])
                        key = (arm, e, m, s, t)
                        result[key] = {"q": q, "o": o, "pred": pred, "meta": meta}
                        checks["|".join(map(str, key))] = {"archived_prediction_equal": bool(np.array_equal(pred, a["prediction"]))}
    return result, checks


def load_references(brace_dir, tabpfn25_dir, tabpfn26_dir, brace_archive, years, *, decode_components=True):
    comp, refs, checks = {}, {}, {"protocol": {}, "decoder": {}}
    for year in years:
        for kind in ("cpu", "tabpfn"):
            path = track(Path(brace_dir) / f"{kind}_{year}_arrays.npz")
            with np.load(path, allow_pickle=False) as z:
                for key in z.files:
                    if key.startswith(("q__", "o__", "support__", "query__", "ys__", "truthq__", "fold__")):
                        comp[key] = z[key]
            checks["protocol"][str(path)] = {"index_label_episodes": 0, "shared_indices": kind == "tabpfn"}
            if kind == "cpu":
                for t in quarters((year,)):
                    for s in SUPPORTS:
                        support, query, y = rows(t, s)
                        for prefix, expected in (("support", support), ("query", query), ("ys", y[support]), ("truthq", y[query])):
                            if not np.array_equal(comp[f"{prefix}__{t}__{s}"], expected):
                                raise ValueError(f"{path}: {prefix} differs from protocol/node labels at {t}/{s}")
                        checks["protocol"][str(path)]["index_label_episodes"] += 1
        for t in quarters((year,)):
            for m, s in CELLS:
                support, query, y = rows(t, s)
                for name in G8S:
                    q = probability(comp[f"q__{name}__{t}__{m}__{s}"], len(query), name)
                    o = probability(comp[f"o__{name}__{t}__{m}__{s}"], len(support), name)
                    if decode_components and name in ("TabPFN-lag", "TabPFN-hs1", "TabPFN-hssl"):
                        refs[(name, m, s, t)] = {"q": q, "o": o, "pred": decode(q, o, y[support])}
        for name, directory, template in (("TabPFN-2.5-hs1", tabpfn25_dir, "new_tfm_tabpfn25_{year}_arrays.npz"),
                                           ("TabPFN-2.6-hs1", tabpfn26_dir, "series_C3_{year}_arrays.npz")):
            path = track(Path(directory) / template.format(year=year))
            checks["protocol"][str(path)] = {"index_label_episodes": 0, "shared_indices": True}
            with np.load(path, allow_pickle=False) as z:
                for t in quarters((year,)):
                    for m, s in CELLS:
                        support, query, y = rows(t, s)
                        key = f"{t}__{m}__{s}"
                        # Existing modern-model archives contain no index or label arrays.
                        q = probability(z[f"q__hs1__{key}"], len(query), name)
                        o = probability(z[f"o__hs1__{key}"], len(support), name)
                        pred = decode(q, o, y[support])
                        refs[(name, m, s, t)] = {"q": q, "o": o, "pred": pred}
                        checks["decoder"][f"{name}|{key}"] = bool(np.array_equal(pred, z[f"pred__hs1__BCTS+Wopt10__{key}"]))
    # Read only requested prediction members, including when the zip covers later years.
    with np.load(track(brace_archive), allow_pickle=False) as z:
        for t in quarters(years):
            for m, s in CELLS:
                pred = z[f"pred__{t}__{m}__{s}"]
                if pred.shape != rows(t, s)[1].shape or not np.isin(pred, np.arange(4)).all():
                    raise ValueError(f"invalid brace prediction {t}/{m}/{s}")
                refs[("BRACE", m, s, t)] = {"pred": pred}
    return comp, refs, checks


def component_order(mode=None, small=False, candidate="candidate"):
    names = [n for n in G8S if not small or n.startswith("TabPFN-")]
    if mode == "replace":
        names[names.index("TabPFN-hs1")] = candidate
    elif mode == "add":
        names.append(candidate)
    elif mode is not None:
        raise ValueError(mode)
    return names


def stack_components(comp, run_years, names=G8S, *, models=MODELS, support_seeds=SUPPORTS):
    """Frozen stacking with node-derived previous-query labels; no scores are calculated."""
    targets = quarters(run_years)
    out, details = {}, {}
    for t in targets:
        prev = pilot.previous_quarter(t)
        for m in models:
            for s in support_seeds:
                support, _, y = rows(t, s)
                key = f"{t}__{m}__{s}"
                posts = lambda prefix, k: [comp[f"{prefix}__{n}__{k}"] for n in names]
                previous = posts("q", f"{prev}__{m}__{s}") if prev in targets else None
                prev_y = labels(prev)[rows(prev, s)[1]] if prev in targets else None
                res = K.stack_episode(posts("q", key), posts("o", key), y[support], previous, prev_y, mode="frozen")
                out[(m, s, t)] = {"pred": np.asarray(res["pred"])}
                details[key] = {"both_rows": res["both_rows"], "weights": res["weights"]}
    return out, details


def verify_equivalence(comp, refs, years):
    pred, details = stack_components(comp, years)
    mismatches = [f"{t}__{m}__{s}" for (m, s, t), value in pred.items()
                  if not np.array_equal(value["pred"], refs[("BRACE", m, s, t)]["pred"])]
    return {"total": len(pred), "equal": len(pred) - len(mismatches), "mismatches": mismatches,
            "oof_only": [k for k, d in details.items() if not d["both_rows"]]}


def classify(d):
    d = np.asarray(d, float)
    if d.shape != (9,) or not np.isfinite(d).all():
        raise ValueError("classification needs nine finite cells")
    mean = float(d.mean())
    if mean > 0 and np.count_nonzero(d > 0) >= 7:
        return "SUPERIOR"
    if mean >= -0.005 and np.count_nonzero(d >= -0.005) >= 7:
        return "NON_INFERIOR"
    return "NEITHER"


def weaker(conclusions):
    rank = {"NEITHER": 0, "NON_INFERIOR": 1, "SUPERIOR": 2}
    return min(conclusions, key=rank.__getitem__)


def bootstrap(candidate, references, seed=20260930, repeats=2000):
    """Inputs: quarter x cell and reference x quarter x cell; maximize after averaging quarters."""
    candidate, references = np.asarray(candidate), np.asarray(references)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(candidate), size=(repeats, len(candidate)))
    values = np.empty(repeats)
    for i, idx in enumerate(samples):
        values[i] = (candidate[idx].mean(0) - references[:, idx].mean(1).max(0)).mean()
    return np.quantile(values, [0.025, 0.975]).tolist()


def comparison(candidate, references, targets):
    candidate, references = np.asarray(candidate), np.asarray(references)
    annual = {}
    for y in sorted({int(t[:4]) for t in targets}):
        idx = [i for i, t in enumerate(targets) if t.startswith(str(y))]
        if len(idx) != 4:
            raise ValueError("each report year must have four quarters")
        cells = candidate[idx].mean(0)
        baseline = references[:, idx].mean(1).max(0)
        d = cells - baseline
        annual[str(y)] = {"candidate_cells": cells.tolist(), "reference_max_cells": baseline.tolist(),
                          "d": d.tolist(), "mean_d": float(d.mean()), "decision": classify(d),
                          "interval": bootstrap(candidate[idx], references[:, idx])}
    qd = (candidate - references.max(0)).mean(1)
    return {"annual": annual, "combined": weaker(v["decision"] for v in annual.values()),
            "combined_interval": bootstrap(candidate, references),
            "quarter_d": dict(zip(targets, qd.tolist())), "worst_quarter": targets[int(qd.argmin())]}


def prediction_metrics(truth, prediction, previous):
    truth, prediction, previous = map(np.asarray, (truth, prediction, previous))
    changed = truth != previous
    return {"macro_f1": pilot.macro_f1(truth, prediction), "accuracy": float(np.mean(truth == prediction)),
            "class_f1": pilot.class_f1(truth, prediction), "changed_n": int(changed.sum()),
            "changed_macro_f1": pilot.macro_f1(truth[changed], prediction[changed]) if changed.any() else None,
            "changed_accuracy": float(np.mean(truth[changed] == prediction[changed])) if changed.any() else None,
            "two_grade_error_rate": float(np.mean(np.abs(prediction - truth) >= 2))}


def oof_metrics(o, ys):
    return {"nll": float(-np.log(np.maximum(o[np.arange(len(ys)), ys], 1e-12)).mean()),
            "brier": float(np.sum((o - np.eye(4)[ys]) ** 2, axis=1).mean())}


def bbse(o, ys, q):
    """Column-conditional hard confusion; least squares, then simplex clipping/normalization."""
    hard, query = o.argmax(1), q.argmax(1)
    matrix = np.zeros((4, 4))
    for c in range(4):
        select = ys == c
        if not select.any():
            raise ValueError("BBSE needs all four support classes")
        matrix[:, c] = np.bincount(hard[select], minlength=4) / select.sum()
    estimate = np.linalg.lstsq(matrix, np.bincount(query, minlength=4) / len(query), rcond=None)[0]
    estimate = np.maximum(estimate, 0)
    if estimate.sum() == 0:
        raise ValueError("BBSE produced zero mass")
    return estimate / estimate.sum(), int(np.linalg.matrix_rank(matrix))


def score_series(series, targets):
    scores, diagnostics = np.empty((len(targets), 9)), {}
    for i, t in enumerate(targets):
        for j, (m, s) in enumerate(CELLS):
            row = series[(m, s, t)]
            support, query, y = rows(t, s)
            metrics = prediction_metrics(y[query], row["pred"], labels(pilot.previous_quarter(t))[query])
            if "o" in row:
                metrics["oof"] = oof_metrics(row["o"], y[support])
            scores[i, j] = metrics["macro_f1"]
            diagnostics[f"{t}|{m}|{s}"] = metrics
    return scores, diagnostics


def summarize_series(scores, targets):
    return {str(y): {"cells": scores[[i for i, t in enumerate(targets) if t.startswith(str(y))]].mean(0).tolist(),
                     "mean": float(scores[[i for i, t in enumerate(targets) if t.startswith(str(y))]].mean())}
            for y in sorted({int(t[:4]) for t in targets})}


def choose_mode(scores, baseline, targets):
    values = {mode: min(float((value[[i for i, t in enumerate(targets) if t.startswith(str(y))]] -
                                    baseline[[i for i, t in enumerate(targets) if t.startswith(str(y))]]).mean())
                       for y in sorted({int(t[:4]) for t in targets})) for mode, value in scores.items()}
    return ("replace" if abs(values["replace"] - values["add"]) < 0.001 else max(values, key=values.get)), values


def cost_report(ledger, record_paths, checkpoint_path, winner, archive, arm=None):
    entries = [json.loads(line) for line in track(ledger).read_text(encoding="utf-8").splitlines() if line.strip()]
    final_arm = arm or winner
    continuation = final_arm in (f"{winner}-R", f"{winner}-RO")
    mode = "W-RO" if final_arm == f"{winner}-RO" else "W-R"
    training = [r for r in entries if r.get("job") == "continued-train" and r.get("phase") in {f"{winner}_seed{m}" for m in MODELS}]
    inference_jobs = ("read2-eval", "read2b-eval", "read3-eval") if continuation else ("read2-eval", "read3-eval")
    inference = [r for r in entries if r.get("job") in inference_jobs]
    if {r["job"] for r in inference} != set(inference_jobs):
        raise ValueError("ledger must include " + " and ".join(inference_jobs) + " GPU entries")
    checkpoints = json.loads(track(checkpoint_path).read_text(encoding="utf-8"))
    expected = {f"{winner}_seed{m}" for m in MODELS}
    if not expected.issubset(checkpoints) or not all(checkpoints[key].get("ok") for key in expected):
        raise ValueError("checkpoint checks do not pass for all winner seeds")
    stage2_expected = {f"{final_arm}_seed{m}" for m in MODELS} if continuation else set()
    if continuation:
        if not stage2_expected.issubset(checkpoints) or not all(checkpoints[key].get("ok") for key in stage2_expected):
            raise ValueError("checkpoint checks do not pass for all final-arm seeds")
        stage2_training = [r for r in entries if r.get("job") == "stage2-train" and r.get("phase") in {f"{mode}_seed{m}" for m in MODELS}]
        missing = {f"{mode}_seed{m}" for m in MODELS} - {row["phase"] for row in stage2_training}
        if missing:
            raise ValueError(f"missing stage-2 training ledger entries: {sorted(missing)}")
        training += stage2_training
    parameter_counts = {key: checkpoints[key]["parameter_counts"] for key in sorted(expected | stage2_expected)}
    missing_training = expected - {row["phase"] for row in training}
    if missing_training:
        raise ValueError(f"missing training ledger entries: {sorted(missing_training)}")
    records = {str(p): json.loads(track(p).read_text(encoding="utf-8")) for p in record_paths}
    for path, record in records.items():
        if not record.get("records_pass", False):
            raise ValueError(f"training record check failed: {path}")
    def peaks(obj):
        if isinstance(obj, dict):
            return [v for k, v in obj.items() if k == "d_stage_peak_gib" and v is not None] + [x for v in obj.values() for x in peaks(v)]
        if isinstance(obj, list):
            return [x for v in obj for x in peaks(v)]
        return []
    winner_records = {}
    for record in records.values():
        for key, value in record.items():
            if key == winner or key in expected:
                winner_records[key] = value
    observed_seeds = {f"{winner}_seed0" if key == winner else key for key in winner_records}
    if observed_seeds != expected or any(not value.get("pass") for value in winner_records.values()):
        raise ValueError("records must include passing winner seed0, seed1 and seed2 summaries")
    if any(value.get("d_stage_peak_gib") is None for value in winner_records.values()):
        raise ValueError("winner records lack a D-stage peak memory measurement")
    stage2_records = {}
    if continuation:
        for record in records.values():
            for key, value in record.items():
                if key == final_arm or key in stage2_expected:
                    stage2_records[key] = value
        observed = {f"{final_arm}_seed0" if key == final_arm else key for key in stage2_records}
        if observed != stage2_expected or any(not value.get("pass") for value in stage2_records.values()):
            raise ValueError("records must include passing final-arm seed0, seed1 and seed2 summaries")
    log_peaks = []
    for directory in archive:
        for path in sorted(Path(directory).parent.glob("*_inference.log")):
            for line in track(path).read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("{"):
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "peak_cuda_bytes" in value:
                        log_peaks.append(int(value["peak_cuda_bytes"]))
    if not log_peaks:
        raise ValueError("inference logs lack peak_cuda_bytes measurements")
    shared = [r for r in training + inference if r.get("shared_gpu") is True]
    result = {"checkpoints": checkpoints, "parameter_counts": parameter_counts, "training_gpu_hours": sum(r["gpu_seconds"] for r in training if r.get("shared_gpu") is not True) / 3600,
            "training_entries": training, "inference_gpu_hours": sum(r["gpu_seconds"] for r in inference if r.get("shared_gpu") is not True) / 3600,
            "inference_by_job_hours": {job: sum(r["gpu_seconds"] for r in inference if r["job"] == job and r.get("shared_gpu") is not True) / 3600 for job in inference_jobs},
            "inference_entries": inference, "d_stage_peak_gib": max(peaks(winner_records), default=None),
            "d_stage_peak_gib_by_seed": {key: value.get("d_stage_peak_gib") for key, value in winner_records.items()},
            "training_records": records, "inference_peak_cuda_bytes": max(log_peaks, default=None)}
    if shared:
        result["shared_gpu_entries"] = shared
    if continuation:
        result["stage2_peak_gib_by_seed"] = {key: value.get("peak_memory_gib") for key, value in stage2_records.items()}
        result["stage2_peak_gib"] = max((value for value in result["stage2_peak_gib_by_seed"].values() if value is not None), default=None)
    return result


def score_all(archive, refs, comp, winner, report_years, run_years, v3_mode=None, arm=None):
    selected_winner = winner
    winner = arm or winner
    targets = quarters(report_years)
    diagnostics, values = {}, {}
    def calculate(name, series):
        values[name], diagnostics[name] = score_series(series, targets)
        return values[name]
    for name in ("TabPFN-lag", "TabPFN-hs1", "TabPFN-hssl", "TabPFN-2.5-hs1", "TabPFN-2.6-hs1", "BRACE"):
        calculate(name, {(m, s, t): refs[(name, m, s, t)] for t in targets for m, s in CELLS})
    for arm in (winner, "B1", "T0"):
        for e in ((1,) if arm == "T0" else (1, 4)):
            calculate(f"{arm}:E{e}", {(m, s, t): archive[(arm, e, 0 if arm == "T0" else m, s, t)] for t in targets for m, s in CELLS})
    stack_scores, small = {}, {}
    small_base, _ = stack_components(comp, run_years, component_order(small=True))
    small_base_scores = calculate("small:baseline", small_base)
    for e in (4, 1):
        augmented = dict(comp)
        for t in quarters(run_years):
            for m, s in CELLS:
                for prefix in ("q", "o"):
                    augmented[f"{prefix}__candidate__{t}__{m}__{s}"] = archive[(winner, e, m, s, t)][prefix]
        for mode in (("replace", "add") if v3_mode is None else (v3_mode,)):
            pred, _ = stack_components(augmented, run_years, component_order(mode))
            stack_scores[e, mode] = calculate(f"BRACE+{winner}:E{e}:{mode}", pred)
        if e == 4 and v3_mode is None:
            v3_mode, selection = choose_mode({mode: stack_scores[e, mode] for mode in ("replace", "add")}, values["BRACE"], targets)
        elif e == 4:
            selection = None
        pred, _ = stack_components(augmented, run_years, component_order(v3_mode, small=True))
        small_scores = calculate(f"small+{winner}:E{e}", pred)
        small[str(e)] = {"baseline": summarize_series(small_base_scores, targets), "candidate": summarize_series(small_scores, targets),
                         "difference": summarize_series(small_scores - small_base_scores, targets)}
    t0_comp = dict(comp)
    for t in quarters(run_years):
        for m, s in CELLS:
            for prefix in ("q", "o"):
                t0_comp[f"{prefix}__candidate__{t}__{m}__{s}"] = archive[("T0", 1, 0, s, t)][prefix]
    t0_stack, _ = stack_components(t0_comp, run_years, component_order(v3_mode))
    t0_stack_scores = calculate("BRACE+T0", t0_stack)
    judgments, t0 = {}, {}
    for e in (1, 4):
        r1 = np.stack([values[n] for n in ("TabPFN-lag", "TabPFN-hs1", "TabPFN-hssl", f"B1:E{e}")])
        r2 = np.stack([values[n] for n in ("TabPFN-2.5-hs1", "TabPFN-2.6-hs1")])
        judgments[str(e)] = {"conclusive": e == 4, "V1": comparison(values[f"{winner}:E{e}"], r1, targets),
                              "V2": comparison(values[f"{winner}:E{e}"], r2, targets),
                              "V3": comparison(stack_scores[e, v3_mode], values["BRACE"][None], targets)}
        t0[str(e)] = {"V1": comparison(values["T0:E1"], r1, targets), "V2": comparison(values["T0:E1"], r2, targets),
                      "V3": comparison(t0_stack_scores, values["BRACE"][None], targets),
                      "minus_B1": summarize_series(values["T0:E1"] - values[f"B1:E{e}"], targets)}
    bbse_episodes = {}
    for t in targets:
        for m, s in CELLS:
            row = archive[(winner, 4, m, s, t)]
            support, query, y = rows(t, s)
            estimate, rank = bbse(row["o"], y[support], row["q"])
            # The decoder's MAP-EM runs on the BCTS-calibrated query posterior.
            em = K.map_em(K.bcts_exact(row["q"], row["o"], y[support])[0], 10)[0]
            truth = np.bincount(y[query], minlength=4) / len(query)
            bbse_episodes[f"{t}|{m}|{s}"] = {"bbse": estimate.tolist(), "map_em": em.tolist(), "truth": truth.tolist(),
                                           "confusion_rank": rank, "bbse_vs_map_em": float(np.abs(estimate - em).sum() / 2),
                                           "bbse_vs_truth": float(np.abs(estimate - truth).sum() / 2), "map_em_vs_truth": float(np.abs(em - truth).sum() / 2)}
    bbse_summary = {key: {"mean": float(np.mean([r[key] for r in bbse_episodes.values()])),
                          "max": max(r[key] for r in bbse_episodes.values())}
                    for key in ("bbse_vs_map_em", "bbse_vs_truth", "map_em_vs_truth")}
    result = {"winner": selected_winner, "v3_mode": v3_mode, "selection_M": selection, "judgments": judgments, "T0": t0,
            "small_stack": small, "diagnostics": diagnostics, "annual": {n: summarize_series(v, targets) for n, v in values.items()},
            "bbse": {"episodes": bbse_episodes, "total_variation": bbse_summary}, "cell_order": CELLS,
            "bootstrap": {"seed": 20260930, "repeats": 2000, "quantiles": [0.025, 0.975], "unit": "quarter", "quantile_method": "linear"}}
    if winner != selected_winner:
        result["arm"] = winner
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winner", choices=("A", "B", "C"))
    parser.add_argument("--arm", help="final arm, defaulting to winner")
    parser.add_argument("--years", type=int, nargs="+", default=[2019, 2020])
    parser.add_argument("--run-years", type=int, nargs="+")
    parser.add_argument("--archive", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--brace-dir", type=Path, default=ROOT / "results/raw/runs/brace_dev_20260925_170858/out")
    parser.add_argument("--tabpfn25-dir", type=Path, default=ROOT / "results/raw/runs/new_tfm_20260928_235348/output")
    parser.add_argument("--tabpfn26-dir", type=Path, default=ROOT / "results/raw/runs/tabpfn_series_20260929T135219Z/results")
    parser.add_argument("--brace-archive", type=Path, default=ROOT / "results/raw/runs/brace_dev_20260925_170858/out/brace_frozen_arrays.npz")
    parser.add_argument("--nodes", type=Path, default=pilot.DATA, help="node files; the default ends at 2020Q3")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--records", type=Path, nargs="+")
    parser.add_argument("--checkpoint-checks", type=Path)
    parser.add_argument("--v3-mode", choices=("replace", "add"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.arm is not None and args.arm not in (args.winner, f"{args.winner}-R", f"{args.winner}-RO"):
        parser.error("--arm must be --winner or its -R/-RO continuation")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    run_years = args.run_years or ([2019, 2020, 2021, 2022] if args.years == [2021, 2022] else args.years)
    if not set(args.years).issubset(run_years):
        parser.error("report years must belong to run years")
    if args.years == [2021, 2022] and (args.v3_mode is None or run_years != [2019, 2020, 2021, 2022]):
        parser.error("registered evaluation needs --v3-mode and run years 2019 2020 2021 2022")
    if args.years == [2019, 2020] and args.v3_mode is not None:
        parser.error("third read selects the mode from E=4; --v3-mode is reserved for registered evaluation")
    if not args.verify_only and not all((args.winner, args.archive, args.ledger, args.records, args.checkpoint_checks)):
        parser.error("scoring needs winner, archive, ledger, records and checkpoint checks")
    if args.verify_only and (args.years != [2019, 2020] or run_years != [2019, 2020]):
        parser.error("prediction-only verification is restricted to 2019 and 2020")
    pilot.DATA = args.nodes
    comp, refs, checks = load_references(args.brace_dir, args.tabpfn25_dir, args.tabpfn26_dir, args.brace_archive,
                                         run_years, decode_components=not args.verify_only)
    equivalent = verify_equivalence(comp, refs, run_years)
    result = {"reference_checks": checks, "stack_equivalence": equivalent, "report_years": args.years, "run_years": run_years,
              "nodes": str(args.nodes),
              "post_selection": args.years == [2019, 2020], "verification_only": args.verify_only}
    if equivalent["mismatches"]:
        raise ValueError(f"frozen stack equivalence failed: {equivalent}")
    if not args.verify_only:
        archive, archive_checks = load_archive(args.archive, args.winner, quarters(run_years), arm=args.arm)
        result["archive_checks"] = archive_checks
        result.update(score_all(archive, refs, comp, args.winner, args.years, run_years, args.v3_mode, arm=args.arm))
        result["cost"] = cost_report(args.ledger, args.records, args.checkpoint_checks, args.winner, args.archive, arm=args.arm)
    result["archive_check_failures"] = {k: v for k, v in result.get("archive_checks", {}).items() if not all(v.values())}
    result["reference_decoder_mismatches"] = [k for k, ok in checks["decoder"].items() if not ok]
    result["checks_pass"] = not result["archive_check_failures"] and not result["reference_decoder_mismatches"]
    for path in (Path(__file__), Path(pilot.__file__), Path(K.__file__), ROOT / "frozen/BRACE_2023_20260928/core_episode_protocol.py",
                 ROOT / "evaluation/registration_criterion.md"):
        track(path)
    result["scorer_sha256"] = INPUTS[str(Path(__file__).resolve())]
    result["input_sha256"] = INPUTS.copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stack_equivalence": equivalent, "protocol": checks["protocol"],
                      "reference_decoder_equal": len(checks["decoder"]) - len(result["reference_decoder_mismatches"]),
                      "reference_decoder_total": len(checks["decoder"]), "checks_pass": result["checks_pass"]}, ensure_ascii=False, indent=2))
    if not result["checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
