"""Summarize the prespecified TabPFN series on the four development years."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
PROJECT = WORKSPACE / "interbank-rating"
sys.path.insert(0, str(PROJECT / "experiments"))
import new_tfm as protocol  # noqa: E402

YEARS = (2019, 2020, 2021, 2022)
STRUCTURES = ("lag", "sl", "hs1")
DECODERS = ("Dinf", "BCTS+Wopt10")
CANDIDATES = ("C0", "C1", "C2", "C3", "C4", "C5")
NEW_CANDIDATES = CANDIDATES[2:]
VERSIONS = {"C2": "v2.5", "C3": "v2.6", "C4": "v3", "C5": "v3.5"}
C1_SHA256 = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"
ARCHIVE = PROJECT / "results/raw/runs/brace_dev_20260925_170858/out"
E6 = PROJECT / "results/raw/runs/new_tfm_20260928_235348/output"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(stem: Path) -> tuple[dict, Path]:
    record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    arrays = stem.parent / f"{stem.name}_arrays.npz"
    if sha256(arrays) != record["arrays_sha256"]:
        raise ValueError(f"{arrays.name}: arrays sha256 differs from the record")
    return record, arrays


def keys(year: int) -> tuple[str, ...]:
    if year not in YEARS:
        raise ValueError("only development years 2019-2022 are allowed")
    return tuple(f"{year}Q{q}__{rs}__{s}" for q in range(1, 5)
                 for s in protocol.SUPPORT_SEEDS for rs in protocol.MODEL_SEEDS)


def metric(pred: np.ndarray, truth: np.ndarray, label: str) -> tuple[float, float]:
    if pred.shape != truth.shape or pred.ndim != 1 or not pred.size:
        raise ValueError(f"{label}: invalid prediction shape")
    if pred.dtype.kind not in "iu" or np.any((pred < 0) | (pred > 3)):
        raise ValueError(f"{label}: predictions must contain class labels 0..3")
    if truth.dtype.kind not in "iu" or np.any((truth < 0) | (truth > 3)):
        raise ValueError(f"{label}: truth must contain class labels 0..3")
    total = 0.0
    for cls in range(4):
        is_pred, is_true = pred == cls, truth == cls
        tp = int(np.count_nonzero(is_pred & is_true))
        fp = int(np.count_nonzero(is_pred & ~is_true))
        fn = int(np.count_nonzero(~is_pred & is_true))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return total / 4, float(np.count_nonzero(pred == truth) / truth.size)


def summarize_episodes(episodes: dict[str, tuple[float, float]], year: int) -> dict:
    expected = set(keys(year))
    if set(episodes) != expected:
        raise ValueError(f"{year}: missing or unexpected episode scores: {sorted(expected ^ set(episodes))[:3]}")
    cells = {}
    for rs in protocol.MODEL_SEEDS:
        for s in protocol.SUPPORT_SEEDS:
            values = [episodes[f"{year}Q{q}__{rs}__{s}"] for q in range(1, 5)]
            cells[f"{rs}/{s}"] = {"macro_f1": float(np.mean([v[0] for v in values])),
                                    "accuracy": float(np.mean([v[1] for v in values]))}
    return {"macro_f1": float(np.mean([v["macro_f1"] for v in cells.values()])),
            "accuracy": float(np.mean([v["accuracy"] for v in cells.values()])),
            "episodes": len(episodes), "cells": cells}


def differences(current: dict, reference: dict) -> dict:
    result = {}
    for name in ("macro_f1", "accuracy"):
        by_cell = {cell: current["cells"][cell][name] - reference["cells"][cell][name]
                   for cell in reference["cells"]}
        result[name] = {"year": current[name] - reference[name], "by_cell": by_cell,
                        "cells_positive": sum(value > 0 for value in by_cell.values())}
    return result


def identity(record: dict, candidate: str, year: int, manifest: dict) -> None:
    if record.get("candidate") != candidate or record.get("year") != year:
        raise ValueError(f"{candidate}/{year}: candidate or year identity mismatch")
    expected = manifest.get(candidate)
    if expected is None or expected.get("status") != "verified":
        raise ValueError(f"{candidate}/{year}: no verified weight declaration")
    if expected.get("model_version") != VERSIONS[candidate]:
        raise ValueError(f"{candidate}/{year}: manifest model version differs from candidate declaration")
    for field in ("weight_sha256", "model_version"):
        declared = expected.get(field) or expected.get("sha256" if field == "weight_sha256" else field)
        if not declared or record.get(field) != declared:
            raise ValueError(f"{candidate}/{year}: {field} identity mismatch")
    if record.get("episodes") != 36:
        raise ValueError(f"{candidate}/{year}: expected 36 episodes")


def _decode_scores(candidate: str, year: int, arrays: np.lib.npyio.NpzFile,
                   cpu: np.lib.npyio.NpzFile, truth: np.lib.npyio.NpzFile) -> dict:
    scores = {(st, dec): {} for st in STRUCTURES for dec in DECODERS}
    prefix = "TabPFN-" if candidate == "C0" else ""
    expected = {f"{kind}__{prefix}{st}__{key}" for kind in ("q", "o")
                for st in STRUCTURES for key in keys(year)}
    actual = {name for name in arrays.files if name.startswith(("q__", "o__")) and
              (candidate != "C0" or name.split("__", 2)[1] in {f"TabPFN-{st}" for st in STRUCTURES})}
    if actual != expected:
        raise ValueError(f"{candidate}/{year}: missing or unexpected posterior keys: {sorted(expected ^ actual)[:3]}")
    if candidate != "C0":
        expected_pred = {f"pred__{st}__{dec}__{key}" for st in STRUCTURES for dec in DECODERS
                         for key in keys(year)}
        actual_pred = {name for name in arrays.files if name.startswith("pred__")}
        if actual_pred != expected_pred:
            raise ValueError(f"{candidate}/{year}: missing or unexpected prediction keys")
    for key in keys(year):
        quarter, _, support = key.split("__")
        ys = cpu[f"ys__{quarter}__{support}"].astype(np.int64)
        labels = truth[f"truth__{quarter}__{support}"]
        for st in STRUCTURES:
            post = arrays[f"q__{prefix}{st}__{key}"]
            oof = arrays[f"o__{prefix}{st}__{key}"]
            for dec, pred in protocol.decode(post, oof, ys).items():
                if candidate != "C0" and not np.array_equal(pred, arrays[f"pred__{st}__{dec}__{key}"]):
                    raise ValueError(f"{candidate}/{year}/{st}/{dec}/{key}: stored prediction differs from decode")
                scores[st, dec][key] = metric(pred, labels, f"{candidate}/{year}/{st}/{dec}/{key}")
    return {f"{st}+{dec}": summarize_episodes(scores[st, dec], year) for st, dec in scores}


def _manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get("candidates", raw)


def choose(results: dict, manifest: dict) -> dict:
    candidates = {}
    pending = []
    for candidate in NEW_CANDIDATES:
        available = results.get(candidate, {})
        if len(available) != len(YEARS):
            status = manifest.get(candidate, {}).get("status", "pending")
            if status != "skipped" or available:
                pending.append(candidate)
            candidates[candidate] = {"status": status if status == "skipped" and not available else "pending",
                                     "completed_years": sorted(available)}
            continue
        differences_by_year = {str(year): available[str(year)]["hs1+BCTS+Wopt10"]["versus_C1"]
                               ["macro_f1"]["year"] for year in YEARS}
        values = list(differences_by_year.values())
        s, w = float(np.mean(values)), min(values)
        candidates[candidate] = {"status": "complete", "d_by_year": differences_by_year,
                                 "s": s, "w": w, "eligible": s >= 0.002 and w >= -0.005}
    if pending:
        return {"status": "pending", "pending": pending, "candidates": candidates}
    eligible = [name for name in NEW_CANDIDATES if candidates[name].get("eligible")]
    if not eligible:
        return {"status": "keep_C1", "stage_B_candidate": None, "candidates": candidates}
    best_s = max(candidates[name]["s"] for name in eligible)
    tied = [name for name in eligible if best_s - candidates[name]["s"] < 0.001]
    winner = max(tied, key=lambda name: (candidates[name]["w"], candidates[name]["s"], -int(name[1:])))
    return {"status": "stage_B", "stage_B_candidate": winner, "candidates": candidates}


def summarize(series_dir: Path, manifest_path: Path, e6_dir: Path = E6, archive_dir: Path = ARCHIVE) -> dict:
    manifest = _manifest(manifest_path)
    arms_record = json.loads((PROJECT / "results/dev/arms_dev.json").read_text(encoding="utf-8"))
    arms_path = PROJECT / "results/dev/arms_dev.npz"
    if sha256(arms_path) != arms_record["arrays_sha256"]:
        raise ValueError("development truth arrays sha256 differs from the record")
    brace_record, brace_path = checked(archive_dir / "brace_frozen")
    if brace_record.get("years") != list(YEARS):
        raise ValueError("BRACE record does not contain exactly the development years")
    results = {candidate: {} for candidate in CANDIDATES}
    sources = {"C0": {}, "C1": {}, "BRACE": "brace_frozen_arrays.npz"}
    with np.load(arms_path) as truth, np.load(brace_path) as brace:
        for year in YEARS:
            cpu_record, cpu_path = checked(archive_dir / f"cpu_{year}")
            v2_record, v2_path = checked(archive_dir / f"tabpfn_{year}")
            c1_record, c1_path = checked(e6_dir / f"new_tfm_tabpfn25_{year}")
            if cpu_record.get("year") != year or v2_record.get("year") != year:
                raise ValueError(f"{year}: archived input year mismatch")
            if c1_record.get("model") != "tabpfn25" or c1_record.get("year") != year or \
                    c1_record.get("weight_sha256") != C1_SHA256:
                raise ValueError(f"{year}: C1 archive identity mismatch")
            sources["C0"][str(year)] = {"arrays_sha256": v2_record["arrays_sha256"],
                                        "weight_sha256": protocol.PINNED_V2_SHA256}
            sources["C1"][str(year)] = {"arrays_sha256": c1_record["arrays_sha256"],
                                        "weight_sha256": c1_record["weight_sha256"]}
            with np.load(cpu_path) as cpu, np.load(v2_path) as v2, np.load(c1_path) as c1:
                if c1_record["input_sha256"][f"cpu_{year}_arrays.npz"] != sha256(cpu_path):
                    raise ValueError(f"{year}: C1 used a different saved episode input")
                results["C0"][str(year)] = _decode_scores("C0", year, v2, cpu, truth)
                results["C1"][str(year)] = _decode_scores("C1", year, c1, cpu, truth)
                for candidate in NEW_CANDIDATES:
                    stem = series_dir / f"series_{candidate}_{year}"
                    if not stem.with_suffix(".json").exists():
                        continue
                    record, array_path = checked(stem)
                    identity(record, candidate, year, manifest)
                    if record.get("input_sha256") != c1_record["input_sha256"]:
                        raise ValueError(f"{candidate}/{year}: source inputs differ from E6")
                    with np.load(array_path) as arrays:
                        results[candidate][str(year)] = _decode_scores(candidate, year, arrays, cpu, truth)
            brace_scores = {key: metric(brace[f"pred__{key}"],
                                        truth[f"truth__{key.split('__')[0]}__{key.split('__')[2]}"], key)
                            for key in keys(year)}
            for key, value in brace_scores.items():
                recorded = brace_record["episodes"][key]
                if value != (recorded["mf1"], recorded["acc"]):
                    raise ValueError(f"BRACE/{key}: score differs from its record")
            brace_year = summarize_episodes(brace_scores, year)
            for candidate in CANDIDATES:
                if str(year) not in results[candidate]:
                    continue
                for arm, entry in results[candidate][str(year)].items():
                    entry["versus_C1"] = differences(entry, results["C1"][str(year)][arm])
                    if arm.startswith("hs1+"):
                        entry["versus_BRACE"] = differences(entry, brace_year)
    for year in YEARS:
        for arm, entry in results["C1"][str(year)].items():
            for name in ("macro_f1", "accuracy"):
                delta = entry["versus_C1"][name]
                if delta["year"] != 0 or any(value != 0 for value in delta["by_cell"].values()):
                    raise AssertionError(f"C1 self-comparison failed: {year}/{arm}/{name}")
    return {"years": list(YEARS), "structures": list(STRUCTURES), "decoders": list(DECODERS),
            "difference": "candidate minus reference", "sources": sources, "results": results,
            "decision": choose(results, manifest), "C1_self_comparison": "all differences zero"}


def markdown(summary: dict) -> str:
    lines = ["# TabPFN series on development years", "",
             "Macro-F1 and accuracy are means over 36 episodes per year. Missing runs are marked pending.", "",
             "| Candidate | Structure | Decoder | Year | Macro-F1 | Accuracy | dF1 vs C1 | dAcc vs C1 | "
             "+cells F1 | dF1 vs BRACE |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for candidate in CANDIDATES:
        for st in STRUCTURES:
            for dec in DECODERS:
                arm = f"{st}+{dec}"
                for year in YEARS:
                    entry = summary["results"][candidate].get(str(year), {}).get(arm)
                    if entry is None:
                        lines.append(f"| {candidate} | {st} | {dec} | {year} | "
                                     "pending | pending | pending | pending | pending | pending |")
                        continue
                    d = entry["versus_C1"]
                    brace = entry.get("versus_BRACE")
                    brace_text = f"{brace['macro_f1']['year']:+.4f}" if brace else "—"
                    lines.append(f"| {candidate} | {st} | {dec} | {year} | {entry['macro_f1']:.4f} | "
                                 f"{entry['accuracy']:.4f} | {d['macro_f1']['year']:+.4f} | "
                                 f"{d['accuracy']['year']:+.4f} | {d['macro_f1']['cells_positive']}/9 | "
                                 f"{brace_text} |")
    decision = summary["decision"]
    lines.extend(["", f"Decision: {decision['status']}; stage B candidate: "
                  f"{decision.get('stage_B_candidate') or 'none'}.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-dir", type=Path, default=WORKSPACE / "tabpfn_series/results")
    parser.add_argument("--manifest", type=Path, default=WORKSPACE / "tabpfn_series/weights_manifest.json")
    parser.add_argument("--e6-dir", type=Path, default=E6)
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "tabpfn_series/results")
    args = parser.parse_args()
    output = args.output_dir
    for path in (output / "series_summary.json", output / "series_table.md"):
        if path.exists():
            parser.error(f"output already exists: {path}")
    result = summarize(args.series_dir, args.manifest, args.e6_dir, args.archive_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "series_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output / "series_table.md").write_text(markdown(result), encoding="utf-8", newline="\n")
    print(f"C1 self-comparison: {result['C1_self_comparison']}")
    print(f"Decision: {result['decision']['status']}")
    print(f"Wrote {output / 'series_summary.json'} and {output / 'series_table.md'}")


if __name__ == "__main__":
    main()
