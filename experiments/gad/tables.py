"""Build four-dataset tables from saved baseline and BRACE records."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .published import DATASETS, METRICS, MODELS, PUBLISHED, SOURCE
from .summary import aggregate, canonical_names, compare_metric

BRACE_ROWS = {
    "BRACE-v2": "BRACE",
    "BRACE-v2-ego": "BRACE, ego view only",
    "TabPFN-ego": "TabPFN, ego view",
    "TabPFN-graph": "TabPFN, graph view",
    "BRACE-v1": "BRACE v1 (pre-registered)",
    "BRACE-v1-ego": "BRACE v1, ego view only",
}
CONTROLS = ("ConsisGAD(GNN)",)
METRIC_NAMES = {"auroc": "AUROC", "auprc": "AUPRC", "macro_f1": "Macro-F1"}


def protocol_metadata():
    """Read split parameters from the protocol implementation without loading graphs."""
    path = Path(__file__).with_name("data.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "make_split"
    )
    ratio = next(
        n.value
        for n in ast.walk(function)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "training_ratio" for t in n.targets)
    )
    special = ast.literal_eval(ratio.test.comparators[0])
    calls = [
        n
        for n in ast.walk(function)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "train_test_split"
    ]
    states = {
        ast.literal_eval(k.value)
        for n in calls
        for k in n.keywords
        if k.arg == "random_state"
    }
    if len(states) != 1:
        raise ValueError("Split random states disagree")
    test_ratio = next(
        ast.literal_eval(k.value)
        for n in calls
        for k in n.keywords
        if k.arg == "test_size"
    )
    return {
        "revision": "36811c5",
        "split_source": "experiments/gad/data.py:make_split",
        "random_state": states.pop(),
        "test_fraction_of_remainder": test_ratio,
        "training_percent": {
            canonical_names(d, "MLP")[0]: ast.literal_eval(
                ratio.body if d == special else ratio.orelse
            )
            for d in ("amazon", "yelp", "tfinance", "tsocial")
        },
        "seeds": list(range(5)),
    }


def _load(root, pattern):
    if root is None:
        return []
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return [
        (p, json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(root.glob(pattern))
    ]


def _proportions(metrics):
    for metric in METRICS:
        value = metrics[metric]
        if (
            type(value) not in (int, float)
            or not np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{metric} must be a finite proportion in [0, 1]")


def build_summary(g1, g2, brace, partial=False):
    """Require every method and dataset to have completed formal seeds 0 through 4."""
    # Runs sit at fixed depths; pilot runs collected alongside are deeper and stay out of the tables.
    baseline = _load(g1, "*/*/*/record.json") + _load(g2, "*/*/*/record.json")
    # Retain the existing baseline validation and numerical conventions.
    if baseline:
        aggregate([r for _, r in baseline], partial=True)
    groups = defaultdict(dict)
    excluded = []
    split_hashes = defaultdict(set)
    for kind, items in (
        ("baseline", baseline),
        ("brace", _load(brace, "*/*/record.json")),
    ):
        for path, record in items:
            dataset = canonical_names(record["dataset"], "MLP")[0]
            if record.get("status") != "completed" or record.get("mode") != "formal":
                excluded.append(
                    {
                        "record": path.as_posix(),
                        "status": record.get("status"),
                        "mode": record.get("mode"),
                    }
                )
                continue
            seed = record["seed"]
            if type(seed) is not int or seed not in range(5):
                raise ValueError("Run seeds must be integers from 0 through 4")
            if record.get("split_sha256"):
                split_hashes[dataset].add(record["split_sha256"])
            if kind == "baseline":
                diagnostics = record.get("training", record.get("diagnostics", {}))
                if any(
                    record.get(k, diagnostics.get(k, False))
                    for k in ("mean_heads", "input_projection")
                ):
                    excluded.append(
                        {"record": path.as_posix(), "status": "diagnostic variant"}
                    )
                    continue
                key = canonical_names(record["dataset"], record["model"])[1]
                entries = {key: record["test_metrics"]}
            else:
                entries = {
                    k: record["evaluation"][k]["test"]
                    for k in BRACE_ROWS
                    if k in record["evaluation"]
                }
            for key, metrics in entries.items():
                _proportions(metrics)
                if seed in groups[dataset, key]:
                    raise ValueError(f"Duplicate seed {seed} for {dataset}/{key}")
                groups[dataset, key][seed] = (metrics, path.as_posix())
    if any(len(hashes) > 1 for hashes in split_hashes.values()):
        raise ValueError("Records use inconsistent fixed splits")
    rows, missing = [], []
    for key in MODELS + CONTROLS + tuple(BRACE_ROWS):
        section = (
            "baseline"
            if key in MODELS
            else "control"
            if key in CONTROLS
            else "main"
            if key == "BRACE-v2"
            else "appendix"
            if key.startswith("BRACE-v1")
            else "ablation"
        )
        for dataset in DATASETS:
            group = groups[dataset, key]
            seeds = sorted(group)
            model = BRACE_ROWS.get(key, key)
            if seeds != list(range(5)):
                missing.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "missing_seeds": sorted(set(range(5)) - set(seeds)),
                        "metrics": list(METRICS),
                    }
                )
            stats = {}
            for metric in METRICS:
                values = [group[s][0][metric] for s in seeds]
                if values:
                    stat = (
                        compare_metric(values, PUBLISHED[dataset][key][metric])
                        if section in ("baseline", "control")
                        else {
                            "mean": float(np.mean(np.asarray(values) * 100.0)),
                            "std": float(np.std(np.asarray(values) * 100.0, ddof=0)),
                        }
                    )
                else:
                    stat = {"mean": None, "std": None}
                    if section in ("baseline", "control"):
                        pm, ps = PUBLISHED[dataset][key][metric]
                        stat.update(
                            published_mean=pm,
                            published_std=ps,
                            delta=None,
                            tolerance=None,
                            within_tolerance=None,
                            welch_p=None,
                        )
                stat["values"] = {str(s): group[s][0][metric] * 100.0 for s in seeds}
                stats[metric] = stat
            rows.append(
                {
                    "dataset": dataset,
                    "key": key,
                    "model": model,
                    "section": section,
                    "status": "complete" if len(seeds) == 5 else "partial",
                    "n": len(seeds),
                    "seeds": seeds,
                    "records": {str(s): group[s][1] for s in seeds},
                    "metrics": stats,
                }
            )
    if not partial and (missing or excluded):
        raise ValueError(
            "Formal tables require every dataset and row with completed seeds 0..4; use --partial"
        )
    if partial and not missing and not excluded:
        raise ValueError("--partial is only for incomplete inputs")
    manifests = []
    for root, name in (
        (g1, "collection.json"),
        (g2, "collection.json"),
        (brace, "tsocial/pred_manifest.json"),
    ):
        if root is not None and (Path(root) / name).is_file():
            path = Path(root) / name
            manifests.append(
                {
                    "path": path.as_posix(),
                    "content": json.loads(path.read_text(encoding="utf-8")),
                }
            )
    return {
        "status": "partial" if missing or excluded else "complete",
        "units": "percent",
        "std_ddof": 0,
        "datasets": list(DATASETS),
        "protocol": protocol_metadata(),
        "source": SOURCE,
        "runs": {
            "g1": Path(g1).as_posix(),
            "g2": Path(g2).as_posix() if g2 else None,
            "brace": Path(brace).as_posix(),
        },
        "rows": rows,
        "missing_formal": missing,
        "excluded_records": excluded,
        "prediction_manifests": manifests,
    }


def _cell(row, metric):
    stat = row["metrics"][metric]
    if stat["mean"] is None:
        return "missing (n=0)"
    value = f"{stat['mean']:.2f} ± {stat['std']:.2f}"
    return value if row["status"] == "complete" else f"{value} (partial, n={row['n']})"


def render_markdown(summary):
    protocol = summary["protocol"]
    ratios = ", ".join(f"{d}: {v:g}%" for d, v in protocol["training_percent"].items())
    lines = [
        "# GAD results",
        "",
        f"The supervised ConsisGAD protocol (revision `{protocol['revision']}`) uses "
        f"one fixed stratified split (`random_state={protocol['random_state']}`) across seeds 0–4. "
        f"Training fractions are {ratios}; Amazon uses the eligible nodes from index 3305 onward. "
        f"Of the remaining nodes, {100 * protocol['test_fraction_of_remainder']:g}% form the test set "
        "and the rest form the validation set. All reported metrics are evaluated on the test set; "
        "the Macro-F1 threshold is selected on validation data. Values are percentages, reported as "
        "mean ± population standard deviation (ddof=0).",
        "",
        f"Status: {summary['status']}.",
        "",
    ]

    def table(title, sections):
        lines.extend([f"## {title}", ""])
        for metric in METRICS:
            lines.extend(
                [
                    f"### {METRIC_NAMES[metric]}",
                    "",
                    "| Method | " + " | ".join(DATASETS) + " |",
                    "|---|" + "---:|" * 4,
                ]
            )
            selected = [r for r in summary["rows"] if r["section"] in sections]
            for model in dict.fromkeys(r["model"] for r in selected):
                by_dataset = {r["dataset"]: r for r in selected if r["model"] == model}
                lines.append(
                    f"| {model} | "
                    + " | ".join(_cell(by_dataset[d], metric) for d in DATASETS)
                    + " |"
                )
            lines.append("")

    table("Main results", ("baseline", "main"))
    table("ConsisGAD(GNN) backbone control", ("control",))
    lines.extend(
        [
            "## Comparison with published results",
            "",
            f"[ConsisGAD, Tables 1 and 2]({SOURCE}).",
            "",
            "| Dataset | Method | Metric | Ours | Published | Delta (pp) | Tolerance (pp) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["rows"]:
        if row["section"] not in ("baseline", "control"):
            continue
        for metric in METRICS:
            stat = row["metrics"][metric]
            flag = "†" if stat["within_tolerance"] is False else ""
            delta = "n/a" if stat["delta"] is None else f"{stat['delta']:+.2f}"
            tol = "n/a" if stat["tolerance"] is None else f"{stat['tolerance']:.2f}"
            lines.append(
                f"| {row['dataset']} | {row['model']} | {METRIC_NAMES[metric]} | {_cell(row, metric)}{flag} | "
                f"{stat['published_mean']:.2f} ± {stat['published_std']:.2f} | {delta} | {tol} |"
            )
    lines.extend(
        [
            "",
            "† Absolute difference exceeds max(2 × published SD, 2 × reproduced SD, 1 percentage point).",
            "",
        ]
    )
    table("BRACE ablations", ("ablation",))
    table("Appendix: pre-registered BRACE v1", ("appendix",))
    lines.extend(
        [
            "## Notes",
            "",
            "- BRACE v2 was fixed after inspecting v1 results on Amazon and YelpChi, so it is a post hoc revision on those datasets. It is a prospective test on T-Finance and T-Social: its design was fixed before any BRACE run on either T dataset.",
            "- In v2, mixture weights use training OOF and validation predictions, each half class-balanced; BCTS uses training OOF predictions only. Baselines select the best epoch by validation AUROC, and all rows select thresholds on validation data.",
            "- TabPFN inference uses float32, which differs from the frozen BRACE default precision.",
            "- T-Social prediction files remain on the servers; their sizes and SHA256 digests are retained in summary.json under prediction_manifests.",
            f"- Baseline rows come from `{summary['runs']['g1']}` and "
            + (
                f"`{summary['runs']['g2']}`."
                if summary["runs"]["g2"]
                else "G2 (not yet collected)."
            ),
            f"- BRACE, its ablations and the v1 appendix rows come from `{summary['runs']['brace']}`.",
            "",
        ]
    )
    if summary["missing_formal"]:
        lines.extend(
            [
                "## Incomplete cells",
                "",
                "Each entry applies to AUROC, AUPRC and Macro-F1.",
                "",
            ]
        )
        for row in summary["missing_formal"]:
            lines.append(
                f"- {row['dataset']} / {row['model']}: missing seeds {row['missing_seeds']}."
            )
    if summary["excluded_records"]:
        lines.extend(["", "## Excluded records", ""])
        lines.extend(
            f"- `{r['record']}`: {r['status']}." for r in summary["excluded_records"]
        )
    return "\n".join(lines) + "\n"


def write_summary(result, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing directory; choose a new --output"
        )
    markdown = render_markdown(result)
    serialized = (
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(serialized, encoding="utf-8", newline="\n")
    (output / "README.md").write_text(markdown, encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path, required=True)
    parser.add_argument("--g2", type=Path, help="Collected G2 baseline run directory")
    parser.add_argument("--brace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    write_summary(
        build_summary(args.g1, args.g2, args.brace, args.partial), args.output
    )
    print(f"Wrote {args.output.as_posix()}/summary.json and README.md")


if __name__ == "__main__":
    main()
