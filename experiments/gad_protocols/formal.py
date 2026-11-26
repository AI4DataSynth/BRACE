"""Explicit frozen evaluation entry. Development never calls this module."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import frozen_stage2
from .components import CANDIDATES
from .frozen_metrics import find_threshold, score
from .protocol import load_development, load_formal
from .runtime import (DATASETS, all_components, code_sha256, file_sha256, guard_resources,
                      oof_plan, run_component, utc, write_json)


def evaluate_predictions(protocol, oof, selection_post, test_post, y_oof, y_selection, y_test, components):
    """Test labels are used only after all continuous parameters and the threshold are fixed."""
    frozen_stage2.COMPONENTS = tuple(components)
    p_selection, p_test, mixture = frozen_stage2.combine(
        oof, selection_post, test_post, y_oof,
        y_val=y_selection if protocol == "S" else None)
    threshold = find_threshold(y_selection, p_selection)
    return {"threshold": threshold, "mixture": mixture,
            "selection": score(y_selection, p_selection, threshold),
            "test": score(y_test, p_test, threshold)}, p_test


def verify_freeze(path):
    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen" or frozen["code_sha256"] != code_sha256():
        raise RuntimeError("Missing freeze or code differs from frozen code")
    if len(frozen["development_records"]) != 120:
        raise RuntimeError("Freeze does not cover all 120 required development records")
    return frozen


def collect_and_evaluate(args, frozen):
    root = args.output / args.protocol / args.dataset / f"seed{args.seed}"
    if (root / "record.json").exists() or (root / "evaluation_started.json").exists():
        raise FileExistsError("Formal evaluation has already started; test labels cannot be read again")
    data = load_development(args.data, args.dataset, args.protocol)
    selected = frozen["selected_configs"][args.protocol]
    components = CANDIDATES[selected]
    selection = data.val if args.protocol == "S" else data.calibration
    query = np.concatenate((selection, data.test))
    mixture_ids, _ = oof_plan(data.fit, data.labels, args.seed)
    oofs, posts = [], []
    for component in components:
        path = root / "components" / component.name
        record = json.loads((path / "record.json").read_text(encoding="utf-8"))
        if (record["status"] != "completed" or record["mode"] != "formal_component"
                or record["code_sha256"] != frozen["code_sha256"]
                or record["prediction_sha256"] != file_sha256(path / "predictions.npz")):
            raise RuntimeError(f"Invalid formal component {component.name}")
        with np.load(path / "predictions.npz") as archive:
            np.testing.assert_array_equal(query, archive["query_ids"])
            np.testing.assert_array_equal(mixture_ids, archive["mixture_ids"])
            oofs.append(archive["oof"])
            posts.append(archive["posterior"])
    # This is the sole real-data label-reading evaluation boundary.
    with (root / "evaluation_started.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"started_utc": utc(), "freeze_sha256": file_sha256(args.freeze)}) + "\n")
    truth = load_formal(args.data, args.dataset, args.protocol)
    n = len(selection)
    evaluation, probability = evaluate_predictions(args.protocol, np.stack(oofs), np.stack(posts)[:, :n],
        np.stack(posts)[:, n:], data.labels[mixture_ids], data.labels[selection], truth.labels[data.test],
        [component.name for component in components])
    np.savez(root / "test_predictions.npz", node_id=data.test, label=truth.labels[data.test], probability=probability)
    write_json(root / "record.json", {"status": "completed", "mode": "formal", "finished_utc": utc(),
        "protocol": args.protocol, "dataset": args.dataset, "seed": args.seed, "configuration": selected,
        "evaluation": evaluation, "freeze_sha256": file_sha256(args.freeze), "code_sha256": code_sha256()})
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "component", "collect"))
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--protocol", choices=("S", "G"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--component", choices=tuple(all_components()))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-v2", type=Path)
    parser.add_argument("--checkpoint-26", type=Path)
    parser.add_argument("--python-v2", default=sys.executable)
    parser.add_argument("--python-26", default=sys.executable)
    parser.add_argument("--site-v2")
    parser.add_argument("--site-26")
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()
    guard_resources()
    frozen = verify_freeze(args.freeze)
    if args.seed not in frozen["seeds"][args.protocol]:
        parser.error("Seed is outside the frozen formal protocol")
    recipe = CANDIDATES[frozen["selected_configs"][args.protocol]]
    if args.action == "component":
        if args.component not in [component.name for component in recipe]:
            parser.error("Component is outside the frozen recipe")
        args.formal_query = True
        args.context_cap = frozen["context_cap"]
        if args.protocol == "G" and args.dataset == "tsocial":
            version = all_components()[args.component].version
            if version:
                args.context_cap = frozen["pilot"]["versions"][version]["context_cap"]
        if args.dataset == "tsocial" and all_components()[args.component].kind != "TabPFN":
            args.training_cap = frozen["pilot"]["cpu"][args.protocol][args.component]["training_cap"]
        run_component(args)
        return
    if args.action == "run":
        for component in recipe:
            command = [args.python_26 if component.version == "2.6" else args.python_v2,
                "-m", "followup.gad_v3.formal", "component", "--freeze", str(args.freeze),
                "--protocol", args.protocol, "--dataset", args.dataset, "--data", str(args.data),
                "--views", str(args.views), "--output", str(args.output), "--seed", str(args.seed),
                "--component", component.name, "--chunk-size", str(args.chunk_size)]
            if component.version:
                checkpoint = args.checkpoint_26 if component.version == "2.6" else args.checkpoint_v2
                if checkpoint is None:
                    parser.error("Selected TabPFN checkpoint is required")
                command += ["--checkpoint", str(checkpoint)]
            environment = os.environ.copy()
            site = args.site_26 if component.version == "2.6" else args.site_v2
            if site:
                environment["PYTHONPATH"] = os.pathsep.join((str(Path.cwd()), site))
            subprocess.run(command, check=True, env=environment)
    from .execution import execution_lease
    with execution_lease(estimated_rss_gib=32 if args.dataset == "tsocial" else 16):
        print(json.dumps(collect_and_evaluate(args, frozen)))


if __name__ == "__main__":
    from .execution import ResourceBusy
    try:
        main()
    except ResourceBusy as error:
        print(str(error), file=sys.stderr, flush=True)
        sys.exit(75)
