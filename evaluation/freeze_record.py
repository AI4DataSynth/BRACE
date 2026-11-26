"""Write the immutable provenance record before the registered evaluation.

This command consumes the reading-2 selection, the BRACE mode chosen at
reading 3, and the reading-3 engineering records. It never opens posterior archives
or validation labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


EXPECTED_STEPS = 44736
EXPECTED_VERSION = "1.2-m1a-candidate13"
ARMS = ("A", "B", "C")
SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
INDEX_PATH = "configs/read2_indices.npz"
PRIOR_PATHS = (
    "configs/prior_m1a_candidate13.json",
    "configs/prior_m1a_candidate13_stationary.json",
)
REGISTRATION_TIME_PATTERN = re.compile(r"Registered \(UTC\): ([^.]+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def find_manifest_hash(manifest: dict, path: str) -> str:
    """Accept either a path-to-hash map or a path-to-record map."""
    maps = [manifest.get(name, {}) for name in ("files", "sha256", "file_sha256")]
    maps.append(manifest)
    for mapping in maps:
        if not isinstance(mapping, dict):
            continue
        value = mapping.get(path) or mapping.get("./" + path)
        if isinstance(value, dict):
            value = value.get("sha256")
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            return value
    raise ValueError(f"manifest lacks sha256 for {path}")


def checkpoint_map(checks: dict) -> dict:
    value = checks.get("checkpoints", checks)
    if not isinstance(value, dict):
        raise ValueError("checkpoint checks must be an object")
    return value


def checked_checkpoint(record: dict, seed: int, *, stage2: bool = False) -> dict:
    if record.get("ok") is not True:
        raise ValueError(f"training seed {seed}: checkpoint check did not pass")
    step = record.get("step")
    state = record.get("state")
    if step is None and isinstance(state, dict):
        step = state.get("step")
    truncated = record.get("truncated", None if stage2 else False)
    if isinstance(state, dict):
        truncated = state.get("truncated", truncated)
    if type(step) is not int or step != (5000 if stage2 else EXPECTED_STEPS) or truncated is not False:
        raise ValueError(f"training seed {seed}: wrong final step or truncated state")
    if not stage2 and record.get("generator_version") != EXPECTED_VERSION:
        raise ValueError(f"training seed {seed}: wrong generator version")
    if stage2 and not isinstance(record.get("generator_version"), str):
        raise ValueError(f"training seed {seed}: missing generator version")
    checksum = record.get("sha256") or record.get("checkpoint_sha256")
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError(f"training seed {seed}: missing checkpoint sha256")
    config_hash = record.get("config_hash")
    if not isinstance(config_hash, str) or not config_hash:
        raise ValueError(f"training seed {seed}: missing config_hash")
    counts = record.get("parameter_counts")
    if (not isinstance(counts, dict) or
        any(type(counts.get(key)) is not int or counts[key] < 0
            for key in ("total", "inherited_v2", "plugins")) or
        counts["total"] != counts["inherited_v2"] + counts["plugins"]):
        raise ValueError(f"training seed {seed}: missing or inconsistent parameter counts")
    return {
        "path": record.get("checkpoint"),
        "sha256": checksum,
        "config_hash": config_hash,
        "step": step,
        "generator_version": record["generator_version"],
        "parameter_counts": counts,
    }


def registration_time(path: Path) -> str:
    match = REGISTRATION_TIME_PATTERN.search(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"registration lacks UTC timestamp: {path}")
    return match.group(1)


def make_record(
    checks_path: Path, environment_path: Path, manifest_path: Path,
    read2_path: Path, read3_path: Path, registration_path: Path, pilot_registration_path: Path,
    read2b_path: Path | None = None, final_arm_override: str | None = None,
    switch_registration: Path | None = None,
) -> dict:
    checks = checkpoint_map(read_json(checks_path))
    environment = read_json(environment_path)
    manifest = read_json(manifest_path)
    read2 = read_json(read2_path)
    read3 = read_json(read3_path)
    winner = read2.get("winner")
    if winner not in ARMS:
        raise ValueError("second-read result has no valid A/B/C winner")
    final_arm = winner
    read2b = None
    if read2b_path is not None:
        read2b = read_json(read2b_path)
        final_arm = read2b.get("winner")
        if final_arm not in (winner, f"{winner}-R"):
            raise ValueError("read-2b result must select the winner or its -R continuation")
    if final_arm_override is not None:
        if final_arm_override not in (f"{winner}-R", f"{winner}-RO") or switch_registration is None:
            raise ValueError("a changed final arm needs a -R/-RO continuation and its registration")
        final_arm = final_arm_override
    third_arm = read3.get("winner") if read2b_path is None else read3.get("arm", read3.get("winner"))
    if third_arm != final_arm or read3.get("v3_mode") not in ("replace", "add") \
            or read3.get("checks_pass") is not True:
        raise ValueError("third-read result lacks a passing BRACE mode for the selected winner")
    selection = read2.get("candidate_minus_B1")
    if not isinstance(selection, dict) or any(
        not isinstance(selection.get(arm), dict) or
        not isinstance(selection[arm].get("M"), (int, float)) or
        not math.isfinite(selection[arm]["M"]) for arm in ARMS
    ):
        raise ValueError("second-read result lacks each candidate's M")
    checkpoint_records = {}
    for seed in SEEDS:
        name = f"{winner}_seed{seed}"
        entry = checks.get(name, checks.get(str(seed)))
        if not isinstance(entry, dict):
            raise ValueError(f"missing checkpoint check: {name}")
        checkpoint_records[name] = checked_checkpoint(entry, seed)
        if final_arm != winner:
            name = f"{final_arm}_seed{seed}"
            entry = checks.get(name)
            if not isinstance(entry, dict):
                raise ValueError(f"missing checkpoint check: {name}")
            checkpoint_records[name] = checked_checkpoint(entry, seed, stage2=True)

    input_paths = {
        "checkpoint_checks": checks_path,
        "environment": environment_path,
        "manifest": manifest_path,
        "second_read_score": read2_path,
        "third_read_score": read3_path,
        "criterion_registration": registration_path,
        "pilot_registration": pilot_registration_path,
    }
    if read2b_path is not None:
        input_paths["second_read_b_score"] = read2b_path
    source_commit = manifest.get("source_commit") or manifest.get("git_commit")
    result = {
        "schema": "tabpfn-bank-freeze-1",
        "winner": winner,
        "checkpoints": checkpoint_records,
        "source_commit": source_commit,
        "source_commit_available": bool(source_commit),
        "source_file_sha256": {
            key: value for key, value in manifest.get("files", {}).items()
            if key.startswith("bankpfn/") or key.startswith("scripts/")
        },
        "environment": environment,
        "prior_config_sha256": {path: find_manifest_hash(manifest, path) for path in PRIOR_PATHS},
        "data_manifest": {
            key: value for key, value in manifest.get("files", {}).items()
            if key.startswith("data/interbank/")
        },
        "data_cutoff": {
            "last_feature_quarter": "2020Q3",
            "last_third_read_target": "2020Q4",
            "registered_test_targets": ["2021Q1", "2021Q2", "2021Q3", "2021Q4",
                                        "2022Q1", "2022Q2", "2022Q3", "2022Q4"],
            "criterion_registration_utc": registration_time(registration_path),
            "pilot_registration_utc": registration_time(pilot_registration_path),
        },
        "seeds": {
            "training": list(SEEDS), "model": list(SEEDS),
            "support": list(SUPPORT_SEEDS), "bootstrap": 20260930,
        },
        "fold_indices": {"path": INDEX_PATH, "sha256": find_manifest_hash(manifest, INDEX_PATH)},
        "selection": {
            "winner": winner,
            "stop": read2.get("stop"),
            "candidate_minus_B1": {arm: selection[arm] for arm in ARMS},
            "source_score_sha256": sha256(read2_path),
            "brace_mode": read3["v3_mode"],
            "brace_mode_M": read3.get("selection_M"),
            "brace_mode_score_sha256": sha256(read3_path),
            "primary_estimators": 4,
        },
        "budget_gpu_hours": {
            "full_stage_total": 120, "read2_training": 60,
            "read2_evaluation": 6, "read3_training": 30,
            "read3_evaluation": 20, "contingency": 4,
            "each_continued_training_max": 15,
        },
        "checkpoint_rule": "Use latest.pt at exactly step 44736 for each training seed; never select by validation score.",
        "registration_sha256": {
            str(registration_path): sha256(registration_path),
            str(pilot_registration_path): sha256(pilot_registration_path),
        },
        "input_sha256": {name: sha256(path) for name, path in input_paths.items()},
        "script_sha256": sha256(Path(__file__)),
    }
    if read2b is not None:
        result["selection"]["read2b_winner"] = final_arm
        result["selection"]["read2b_stop"] = read2b.get("stop")
        result["selection"]["read2b_score_sha256"] = sha256(read2b_path)
    if final_arm_override is not None:
        result["selection"]["final_arm_changed_after_read2b"] = {
            "arm": final_arm, "registration": str(switch_registration),
            "registration_sha256": sha256(switch_registration)}
    if final_arm != winner:
        result["arm"] = final_arm
        result["checkpoint_rule"] = ("Use the second-stage latest.pt at exactly step 5000 for each training seed, continued from the "
                                   "first-stage latest.pt at step 44736; never select by validation score.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-checks", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--read2-score", type=Path, required=True)
    parser.add_argument("--read2b-score", type=Path)
    parser.add_argument("--final-arm")
    parser.add_argument("--switch-registration", type=Path)
    parser.add_argument("--read3-score", type=Path, required=True)
    parser.add_argument("--registration", type=Path,
                        default=Path(__file__).with_name("registration_criterion.md"))
    parser.add_argument("--pilot-registration", type=Path,
                        default=Path(__file__).with_name("registration_pilot.md"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    record = make_record(args.checkpoint_checks, args.environment, args.manifest,
                         args.read2_score, args.read3_score, args.registration, args.pilot_registration,
                         args.read2b_score, args.final_arm, args.switch_registration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"freeze record written: {args.output}; winner={record['winner']}; "
          f"checkpoints={len(record['checkpoints'])}")


if __name__ == "__main__":
    main()
