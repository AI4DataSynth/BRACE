"""Aggregate saved run records without treating smoke runs as formal results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind_from_stats

from .published import DATASETS, METRICS, MODELS, PUBLISHED, SOURCE


def canonical_names(dataset, model):
    datasets = {"amazon": "Amazon", "yelp": "YelpChi", "yelpchi": "YelpChi",
                "tfinance": "T-Finance", "t-finance": "T-Finance", "tsocial": "T-Social", "t-social": "T-Social"}
    models = {name.lower(): name for name in MODELS + ("ConsisGAD(GNN)",)}
    models.update(sage="GraphSAGE", consis_backbone="ConsisGAD(GNN)")
    try:
        return datasets[dataset.lower()], models[model.lower()]
    except KeyError as error:
        raise ValueError("Unknown dataset/model in run record: {}/{}".format(dataset, model)) from error


def compare_metric(values, reference, formal=False):
    """Compute percentage statistics; Welch uses sample rather than population SD."""
    values = np.asarray(values, dtype=float) * 100.0
    mean, std = float(np.mean(values)), float(np.std(values, ddof=0))
    published_mean, published_std = reference
    tolerance = max(2 * std, 2 * published_std, 1.0)
    delta = mean - published_mean
    p_value = None
    if formal:
        correction = np.sqrt(5.0 / 4.0)
        result = ttest_ind_from_stats(
            mean, std * correction, 5, published_mean, published_std * correction, 5, equal_var=False
        )
        p_value = float(result.pvalue) if np.isfinite(result.pvalue) else None
    return {
        "mean": mean,
        "std": std,
        "published_mean": published_mean,
        "published_std": published_std,
        "delta": delta,
        "tolerance": tolerance,
        "within_tolerance": bool(abs(delta) <= tolerance),
        "welch_p": p_value,
    }


def aggregate(records, partial=False, datasets=DATASETS):
    """Require five seeds for each baseline and dataset unless partial reporting is explicit."""
    datasets = tuple(canonical_names(dataset, "MLP")[0] for dataset in datasets)
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Choose a nonempty set of distinct datasets")
    groups = defaultdict(dict)
    excluded = []
    for record in records:
        dataset, model = canonical_names(record["dataset"], record["model"])
        if dataset not in datasets:
            continue
        if record.get("status") != "completed":
            excluded.append({key: record.get(key) for key in ("dataset", "model", "seed", "status")})
            continue
        mode = record["mode"]
        if mode not in ("formal", "smoke"):
            raise ValueError("Unknown run mode: {}".format(mode))
        seed = record["seed"]
        if type(seed) is not int or seed not in range(5):
            raise ValueError("Run seeds must be integers from 0 through 4")
        diagnostics = record.get("training", record.get("diagnostics", {}))
        mean_heads = bool(record.get("mean_heads", diagnostics.get("mean_heads", False)))
        projection = bool(record.get("input_projection", diagnostics.get("input_projection", False)))
        variant = "primary" if not (mean_heads or projection) else "mean_heads={};projection={}".format(
            mean_heads, projection
        )
        key = (dataset, model, mode, variant)
        if seed in groups[key]:
            raise ValueError("Duplicate seed {} for {}".format(seed, key))
        metrics = record["test_metrics"]
        for metric in METRICS:
            value = metrics[metric]
            if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("{} must be a finite proportion in [0, 1]".format(metric))
        if mode == "formal":
            if record.get("epochs_target", 100) != 100 or record.get("iterations_per_epoch", 128) != 128:
                raise ValueError("Formal records must use 100 epochs and 128 iterations per epoch")
        groups[key][seed] = record
    expected = {(d, m, "formal", "primary") for d in datasets for m in MODELS}
    missing = []
    for key in sorted(expected):
        seeds = sorted(groups.get(key, {}))
        if seeds != list(range(5)):
            missing.append({"dataset": key[0], "model": key[1], "missing_seeds": sorted(set(range(5)) - set(seeds))})
    baseline_groups = {key for key in groups if key[1] in MODELS}
    baseline_excluded = [r for r in excluded if canonical_names(r["dataset"], r["model"])[1] in MODELS]
    full_formal = not missing and not baseline_excluded and baseline_groups == expected
    if not partial and not full_formal:
        raise ValueError("Formal summary requires {} primary groups with completed seeds 0..4; use --partial".format(
            len(expected)
        ))
    control_groups = {key for key in groups if key[1] == "ConsisGAD(GNN)"}
    expected_controls = {(dataset, "ConsisGAD(GNN)", "formal", "primary") for dataset in datasets}
    full_control = control_groups == expected_controls and all(len(groups[key]) == 5 for key in control_groups)
    if not partial and control_groups and not full_control:
        raise ValueError("Supplied ConsisGAD control requires {} formal groups with seeds 0..4; use --partial".format(
            len(datasets)
        ))
    if not groups:
        raise ValueError("No completed run records to summarize")
    rows, consis_rows = [], []
    for key, by_seed in sorted(groups.items()):
        dataset, model, mode, variant = key
        seeds = sorted(by_seed)
        formal = mode == "formal" and variant == "primary" and seeds == list(range(5))
        target_rows = rows if model in MODELS else consis_rows
        target_rows.append({
            "dataset": dataset,
            "model": model,
            "mode": mode,
            "variant": variant,
            "status": "complete" if formal else "partial",
            "n": len(seeds),
            "seeds": seeds,
            "metrics": {
                metric: compare_metric([by_seed[s]["test_metrics"][metric] for s in seeds],
                                       PUBLISHED[dataset][model][metric], formal=formal)
                for metric in METRICS
            },
        })
    return {
        "status": "complete" if full_formal else "partial",
        "datasets": list(datasets),
        "expected_baseline_runs": len(expected) * 5,
        "units": "percent",
        "std_ddof": 0,
        "published_runs": 5,
        "source": SOURCE,
        "tolerance_rule": "abs(delta) <= max(2 * published_std, 2 * reproduced_std, 1 percentage point)",
        "welch_note": "Both population SDs are converted to sample SDs using sqrt(5/4); tests are unadjusted.",
        "partial_note": "Smoke and diagnostic results are descriptive and do not replace formal primary runs.",
        "missing_formal": missing,
        "excluded_records": excluded,
        "rows": rows,
        "consis_status": (
            "complete" if full_control
            else "partial" if consis_rows else "not_provided"
        ),
        "consis_rows": consis_rows,
        "published": PUBLISHED,
    }


def render_markdown(summary):
    lines = [
        "# GAD baseline reproduction",
        "",
        "Status: **{}**. Values are percentages; population standard deviation uses ddof=0.".format(
            summary["status"]
        ),
        "",
        summary["partial_note"],
        "",
        "Tolerance: `{}`.".format(summary["tolerance_rule"]),
        "",
        summary["welch_note"],
        "",
        "| Dataset | Model | Mode / variant | Status | n | Metric | Ours | Published | Delta | "
        "Tolerance | Within | Welch p |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|---|---:|",
    ]
    metric_headers = lines[-2:]
    for index, row in enumerate(summary["rows"] + summary["consis_rows"]):
        if summary["consis_rows"] and index == len(summary["rows"]):
            lines.extend(["", "## ConsisGAD(GNN) control", "",
                          "Status: **{}**; excluded from the {}-run baseline coverage.".format(
                              summary["consis_status"], summary["expected_baseline_runs"]
                          ), "", *metric_headers])
        for metric in METRICS:
            stat = row["metrics"][metric]
            lines.append(
                "| {} | {} | {} / {} | {} | {} | {} | {:.2f} +/- {:.2f} | {:.2f} +/- {:.2f} | "
                "{:+.2f} | {:.2f} | {} | {} |".format(
                    row["dataset"], row["model"], row["mode"], row["variant"], row["status"], row["n"], metric,
                    stat["mean"], stat["std"], stat["published_mean"], stat["published_std"], stat["delta"],
                    stat["tolerance"], stat["within_tolerance"],
                    "n/a" if stat["welch_p"] is None else "{:.6g}".format(stat["welch_p"]),
                )
            )
    lines.extend(["", "## Published reference", "", "[ConsisGAD, Tables 1 and 2]({})".format(SOURCE), "",
                  "| Dataset | Model | AUROC | AUPRC | Macro F1 |", "|---|---|---:|---:|---:|"])
    for dataset in DATASETS:
        for model in MODELS + ("ConsisGAD(GNN)",):
            cells = ["{:.2f} +/- {:.2f}".format(*PUBLISHED[dataset][model][metric]) for metric in METRICS]
            lines.append("| {} | {} | {} |".format(dataset, model, " | ".join(cells)))
    if summary["missing_formal"]:
        lines.extend(["", "## Missing formal runs", ""])
        for row in summary["missing_formal"]:
            lines.append("- {} / {}: seeds {}".format(row["dataset"], row["model"], row["missing_seeds"]))
    if summary["excluded_records"]:
        lines.extend(["", "Excluded unfinished or failed records: {}.".format(len(summary["excluded_records"]))])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="Directory containing per-run record.json files")
    parser.add_argument("--output", type=Path, required=True, help="Explicit output directory for summary.json and .md")
    parser.add_argument("--partial", action="store_true", help="Allow explicitly labeled incomplete or smoke results")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, help="Datasets required for formal coverage")
    args = parser.parse_args(argv)
    paths = sorted(args.records.rglob("record.json"))
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = aggregate(records, partial=args.partial, datasets=args.datasets)
    targets = [args.output / "summary.json", args.output / "summary.md"]
    if any(path.exists() for path in targets):
        raise FileExistsError("Refusing to overwrite an existing summary; choose a new --output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with targets[0].open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with targets[1].open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(render_markdown(result))


if __name__ == "__main__":
    main()
