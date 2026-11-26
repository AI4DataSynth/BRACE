"""Descriptive analyses of the stored predictions of BRACE and the comparison arms.

    python experiments/prediction_analyses.py

Development years from arms_dev, 2023 from the 2023 episodes of arms_fdic_y2023. Per arm and year: accuracy on the
banks whose rating changed and on those whose rating did not, recall of rises and falls, predicted and true change
rates, precision of predicted changes, per-class recall and F1, worst-class recall, MAE, within-one-class accuracy
and quadratic weighted kappa (episode means); per-quarter Macro-F1 and accuracy; a two-level bootstrap (quarters,
then query rows within each episode) of BRACE's Macro-F1 difference to each arm; the accuracy / Macro-F1 plane of
the base arms. Y_(t-1) of the query rows is read from the runs' stage-1a arrays and checked against the
persistence arm. Writes results/ablation/prediction_analyses.json and figures/acc_mf1_<year>.{pdf,png}.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablation"
SOURCES = {  # arms record, run holding prev__<t>, years
    "dev": ("results/dev/arms_dev", "results/raw/runs/brace_dev_20260925_170858/out", (2019, 2020, 2021, 2022)),
    "2023": ("results/holdout2023/arms/arms_fdic_y2023", "results/raw/runs/fdic_y2023_20260928_023517/pulled/brace/out",
             (2023,)),
}
ARMS = ("brace", "persistence", "support_LR", "TGAR_support", "TGAR_last", "HFT_support", "HFT_last", "GCN_support",
        "GAT_support", "O", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf", "LGBM(tuned)+Dinf")
SHOWN = {"brace": "BRACE", "persistence": "persistence", "TGAR_support": "TGAR", "HFT_support": "HFTCRNet",
         "GCN_support": "GCN", "GAT_support": "GAT", "O": "O", "TabPFN-lag+Dinf": "TabPFN v2",
         "LGBM(tuned)+Dinf": "LightGBM"}
LABEL_AT = {"brace": ((-4, 4), "right"), "TabPFN-lag+Dinf": ((4, -9), "left")}
CLASSES = 4
N_BOOT, SEED = 2000, 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(source: str) -> tuple[dict, dict]:
    """Per episode: truth, Y_(t-1) and one prediction row per arm of ARMS; and the arms record."""
    stem, run, years = SOURCES[source]
    rec = json.loads((ROOT / f"{stem}.json").read_text(encoding="utf-8"))
    if sha256_file(ROOT / f"{stem}.npz") != rec["arrays_sha256"]:
        raise SystemExit(f"{stem}.npz: not the arrays its record names")
    rows = [rec["arm_order"].index(a) for a in ARMS]
    prev = {}
    for y in years:
        with np.load(ROOT / run / f"cpu_{y}_arrays.npz") as z:
            prev.update({k.split("__")[1]: z[k] for k in z.files if k.startswith("prev__")})
    eps = {}
    with np.load(ROOT / f"{stem}.npz") as z:
        for name in sorted(z.files):
            if not name.startswith("pred__") or int(name[6:10]) not in years:
                continue
            key = name[6:]
            t, _, s = key.split("__")
            pred = z[name][rows].astype(np.int64)
            if (pred < 0).any():
                raise SystemExit(f"{key}: an arm lacks the episode")
            e = {"truth": z[f"truth__{t}__{s}"].astype(np.int64),
                 "prev": prev[t][z[f"query__{t}__{s}"]].astype(np.int64), "pred": pred}
            if not np.array_equal(pred[ARMS.index("persistence")], e["prev"]):
                raise SystemExit(f"{key}: Y_(t-1) differs from the persistence arm")
            eps[key] = e
    return eps, rec


def confusion(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Rows: true class; columns: predicted class."""
    return np.bincount(truth * CLASSES + pred, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES).astype(float)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    """Per-class F1 of one or more confusion matrices (last two axes), 0 when undefined."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1.0), 0.0)


def qwk(cm: np.ndarray) -> float:
    i, j = np.indices(cm.shape)
    w = (i - j) ** 2 / (CLASSES - 1) ** 2
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / cm.sum()
    return float(1.0 - (w * cm).sum() / (w * expected).sum())


def share(mask: np.ndarray, hit: np.ndarray) -> float:
    return float(hit[mask].mean()) if mask.any() else float("nan")


def episode_metrics(pred: np.ndarray, truth: np.ndarray, prev: np.ndarray) -> dict:
    cm = confusion(pred, truth)
    f1 = f1_per_class(cm)
    n_true = cm.sum(axis=1)
    recall = np.where(n_true > 0, np.diag(cm) / np.where(n_true > 0, n_true, 1.0), np.nan)
    hit, changed, moved = pred == truth, truth != prev, pred != prev
    gap = np.abs(pred - truth)
    out = {"mf1": float(f1.mean()), "acc": float(hit.mean()),
           "acc_changed": share(changed, hit), "acc_unchanged": share(~changed, hit),
           "recall_rise": share(changed & (truth > prev), hit), "recall_fall": share(changed & (truth < prev), hit),
           "change_rate_pred": float(moved.mean()), "change_rate_true": float(changed.mean()),
           "change_precision": share(moved, hit), "worst_recall": float(np.nanmin(recall)),
           "mae": float(gap.mean()), "within1": float((gap <= 1).mean()), "qwk": qwk(cm)}
    for c in range(CLASSES):
        out[f"recall_{c}"], out[f"f1_{c}"] = float(recall[c]), float(f1[c])
    return out


def summarise(eps: dict, rec: dict) -> tuple[dict, dict, float]:
    """Per year and arm, each metric's mean over the episodes where it is defined (with that count); per quarter
    and arm, Macro-F1 and accuracy; the largest difference to the arms record's episode scores."""
    per_ep = {key: [episode_metrics(e["pred"][i], e["truth"], e["prev"]) for i in range(len(ARMS))]
              for key, e in eps.items()}
    worst = 0.0
    for key, ms in per_ep.items():
        for arm, m in zip(ARMS, ms):
            mf1, acc = rec["arms"][arm]["episodes"][key]
            worst = max(worst, abs(m["mf1"] - mf1), abs(m["acc"] - acc))
    yearly, quarterly = {}, {}
    for y in sorted({k[:4] for k in eps}):
        yearly[y] = {}
        for i, arm in enumerate(ARMS):
            rows = [ms[i] for k, ms in per_ep.items() if k.startswith(y)]
            yearly[y][arm] = {}
            for metric in rows[0]:
                vals = np.array([r[metric] for r in rows])
                ok = ~np.isnan(vals)
                yearly[y][arm][metric] = [float(vals[ok].mean()) if ok.any() else None, int(ok.sum())]
    for t in sorted({k.split("__")[0] for k in eps}):
        quarterly[t] = {arm: {m: float(np.mean([ms[i][m] for k, ms in per_ep.items() if k.startswith(t)]))
                              for m in ("mf1", "acc")} for i, arm in enumerate(ARMS)}
    return yearly, quarterly, worst


def bootstrap(eps: dict, keys: list) -> dict:
    """BRACE's Macro-F1 minus each arm's (mean over the drawn episodes): quarters drawn with replacement, then each
    drawn episode's query rows drawn with replacement, the same draw for every arm."""
    rng = np.random.default_rng(SEED)
    quarters = sorted({k.split("__")[0] for k in keys})
    by_quarter = {t: [k for k in keys if k.startswith(t)] for t in quarters}
    n_arms = len(ARMS)
    offset = (CLASSES * CLASSES * np.arange(n_arms))[:, None]
    codes = {k: (eps[k]["truth"][None, :] * CLASSES + eps[k]["pred"] + offset).ravel() for k in keys}

    def macro_f1s(key: str, weights: np.ndarray | None) -> np.ndarray:
        w = None if weights is None else np.tile(weights, n_arms)
        cm = np.bincount(codes[key], weights=w, minlength=CLASSES * CLASSES * n_arms)
        return f1_per_class(cm.reshape(n_arms, CLASSES, CLASSES)).mean(axis=1)

    point = np.mean([macro_f1s(k, None) for k in keys], axis=0)
    diffs = np.empty((N_BOOT, n_arms - 1))
    for b in range(N_BOOT):
        total, count = np.zeros(n_arms), 0
        for qi in rng.integers(0, len(quarters), len(quarters)):
            for key in by_quarter[quarters[qi]]:
                n = len(eps[key]["truth"])
                total += macro_f1s(key, np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
                count += 1
        diffs[b] = total[0] / count - total[1:] / count
    return {arm: {"point": float(point[0] - point[i + 1]), "lo": float(np.quantile(diffs[:, i], 0.025)),
                  "hi": float(np.quantile(diffs[:, i], 0.975)), "share_above": float((diffs[:, i] > 0).mean())}
            for i, arm in enumerate(ARMS[1:])}


def plane(rec: dict, years: list) -> dict:
    """Per year, (accuracy, Macro-F1) of every base arm and BRACE, episode means from the arms record."""
    names = list(rec["sets"]["base"]) + ["brace"]
    out = {}
    for y in years:
        out[y] = {}
        for a in names:
            v = [s for k, s in rec["arms"][a]["episodes"].items() if k.startswith(y)]
            out[y][a] = [float(np.mean([x[1] for x in v])), float(np.mean([x[0] for x in v]))]
    return out


def figure(points: dict, year: str, where: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    others = [v for a, v in points.items() if a not in SHOWN]
    ax.scatter([v[0] for v in others], [v[1] for v in others], s=10, c="0.7", label="other base arms")
    for arm, label in SHOWN.items():
        acc, mf1 = points[arm]
        ax.scatter([acc], [mf1], s=60 if arm == "brace" else 24, marker="*" if arm == "brace" else "o",
                   c="tab:red" if arm == "brace" else "tab:blue", zorder=3)
        offset, align = LABEL_AT.get(arm, ((3, 3), "left"))
        ax.annotate(label, (acc, mf1), xytext=offset, textcoords="offset points", fontsize=7, ha=align)
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Macro-F1")
    ax.set_title(year, fontsize=9)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(where / f"acc_mf1_{year}.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    stem = OUT / "prediction_analyses"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json: a record is never overwritten")
    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    record = {"arms": list(ARMS), "n_boot": N_BOOT, "seed": SEED, "yearly": {}, "quarterly": {}, "bootstrap": {},
              "plane": {}, "max_diff_to_record": {}, "inputs": {}}
    for source, (stem_in, _, years) in SOURCES.items():
        eps, rec = load(source)
        yearly, quarterly, worst = summarise(eps, rec)
        record["yearly"].update(yearly)
        record["quarterly"].update(quarterly)
        record["max_diff_to_record"][source] = worst
        record["inputs"][source] = {"arms": f"{stem_in}.npz", "sha256": rec["arrays_sha256"], "episodes": len(eps)}
        for y in map(str, years):
            record["bootstrap"][y] = bootstrap(eps, sorted(k for k in eps if k.startswith(y)))
        if source == "dev":
            record["bootstrap"]["2019-2022"] = bootstrap(eps, sorted(eps))
        pts = plane(rec, [str(y) for y in years])
        record["plane"].update(pts)
        for y, p in pts.items():
            figure(p, y, figures)
        print(json.dumps({"source": source, "episodes": len(eps), "max_diff_to_record": worst}), flush=True)
    record["code"] = {"experiments/prediction_analyses.py": sha256_file(Path(__file__))}
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(stem.relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    main()
