"""Compare the support-size reconstruction with the development archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import support_size as S


def difference(actual: np.ndarray, expected: np.ndarray) -> tuple[bool, float]:
    if actual.shape != expected.shape:
        return False, float("inf")
    if np.array_equal(actual, expected):
        return True, 0.0
    return False, float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))


def cpu_check(output: Path, archive: Path) -> tuple[dict, dict]:
    counts = {"episode_fields": 0, "lr_posteriors": 0, "mismatches": 0, "max_abs_diff": 0.0}
    rebuilt = {}
    for year in S.YEARS:
        _, fresh = S.load(output / "k100" / f"cpu_{year}")
        _, saved = S.R.load_record(archive / f"cpu_{year}")
        for name, actual in fresh.items():
            if name.startswith(("support__", "query__", "ys__", "fold__", "truthq__", "prev__")):
                counts["episode_fields"] += 1
            elif name.startswith(("q__", "o__")):
                counts["lr_posteriors"] += 1
            else:
                raise RuntimeError(f"unexpected CPU field {name}")
            equal, delta = difference(actual, saved[name])
            counts["mismatches"] += not equal
            counts["max_abs_diff"] = max(counts["max_abs_diff"], delta)
        rebuilt.update(fresh)
    return counts, rebuilt


def tab_check(output: Path, archive: Path) -> tuple[dict, dict]:
    record, fresh = S.load(output / "k100" / "tabpfn_2019")
    if record["quarters"] != ["2019Q1"]:
        raise RuntimeError("the repeat check must cover 2019Q1 only")
    _, saved = S.R.load_record(archive / "tabpfn_2019")
    result = {"arrays": 0, "max_repeat_noise": 0.0, "max_archive_diff": 0.0,
              "max_allowed": 0.0, "violations": 0}
    for name, actual in fresh.items():
        kind, component, key = name.split("__", 2)
        structure = component.removeprefix("TabPFN-")
        noise = record["repeat"][f"{structure}__{key}"]["query" if kind == "q" else "oof"]
        delta = difference(actual, saved[name])[1]
        allowed = max(4 * noise, 1e-6)
        result["arrays"] += 1
        result["max_repeat_noise"] = max(result["max_repeat_noise"], noise)
        result["max_archive_diff"] = max(result["max_archive_diff"], delta)
        result["max_allowed"] = max(result["max_allowed"], allowed)
        result["violations"] += delta > allowed
    return result, fresh


def stack_check(cpu: dict, tab: dict, archive: Path) -> dict:
    comp = dict(cpu)
    for year in S.YEARS:
        _, saved = S.R.load_record(archive / f"tabpfn_{year}")
        comp.update(saved)
    comp.update(tab)
    predictions, _, _ = S.R.stack_stage(comp, list(S.YEARS), "frozen")
    _, saved = S.R.load_record(archive / "brace_frozen")
    wrong = sum(not np.array_equal(pred, saved[name]) for name, pred in predictions.items())
    return {"episodes": len(predictions), "mismatches": wrong}


def baseline_check(cpu: dict, tab: dict, archive: Path, arms_dir: Path, data_dir: Path) -> dict:
    arms = json.loads((arms_dir / "arms_dev.json").read_text(encoding="utf-8"))
    if S.sha256(arms_dir / "arms_dev.npz") != arms["arrays_sha256"]:
        raise RuntimeError("arm prediction checksum differs")
    order = {name: row for row, name in enumerate(arms["arm_order"])}
    names = ("persistence", "support_LR", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf")
    with np.load(arms_dir / "arms_dev.npz") as arrays:
        result = {"predictions": 0, "mismatches": 0, "by_method": {name: 0 for name in names}}
        frames = S.m.Frames(data_dir)
        for year in S.YEARS:
            _, saved_tab = S.R.load_record(archive / f"tabpfn_{year}")
            for quarter in S.m.quarters_of(year):
                prev = cpu[f"prev__{quarter}"]
                x = np.hstack([S.V.minmax_prev(frames, quarter), S.m.EYE[prev]])
                for seed in S.m.SUPPORT_SEEDS:
                    support = cpu[f"support__{quarter}__{seed}"]
                    query = cpu[f"query__{quarter}__{seed}"]
                    truth = cpu[f"truthq__{quarter}__{seed}"]
                    ys = cpu[f"ys__{quarter}__{seed}"]
                    if not np.array_equal(arrays[f"truth__{quarter}__{seed}"], truth):
                        raise RuntimeError(f"{quarter}/{seed}: arm truth differs")
                    lr = S.m.fit_lr(x[support], ys, balanced=True, scale=False)(x[query])
                    for model_seed in S.m.MODEL_SEEDS:
                        key = f"{quarter}__{model_seed}__{seed}"
                        archived_rows = arrays[f"pred__{key}"]
                        post = {name: tab.get(f"q__{name.removesuffix('+Dinf')}__{key}",
                                              saved_tab[f"q__{name.removesuffix('+Dinf')}__{key}"])
                                for name in names if name.startswith("TabPFN")}
                        predictions = {"persistence": prev[query], "support_LR": lr,
                                       **{name: value.argmax(1) for name, value in post.items()}}
                        for name, pred in predictions.items():
                            mismatch = not np.array_equal(pred, archived_rows[order[name]])
                            result["predictions"] += 1
                            result["mismatches"] += mismatch
                            result["by_method"][name] += mismatch
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--arms-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("cpu", "full"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cpu_result, cpu = cpu_check(args.output_dir, args.archive_dir)
    report = {"k": 100, "cpu": cpu_result}
    if args.phase == "full":
        tab_result, tab = tab_check(args.output_dir, args.archive_dir)
        report["tabpfn"] = tab_result
        report["stack"] = stack_check(cpu, tab, args.archive_dir)
        report["baselines"] = baseline_check(cpu, tab, args.archive_dir, args.arms_dir, args.data_dir)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    if any(report[name].get(field, 0) for name, field in (("cpu", "mismatches"), ("tabpfn", "violations"),
                                                          ("stack", "mismatches"), ("baselines", "mismatches"))
           if name in report):
        raise SystemExit("self-check mismatch")


if __name__ == "__main__":
    main()
