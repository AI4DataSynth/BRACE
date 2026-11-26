"""Native reproduction of the official TGAR table: upstream train.py, unchanged, once per run argument.
With --net GCN / GAT, the same for train.py's other two networks; their files carry the net in their name
(native_GCN_<run>_e<epochs>). The acceptance criterion is in analyze_native_tgar.py.

For each run argument (Y, Q) a fresh working directory gets a `datasets` view holding only the files up to
LAST_READABLE and an empty `results/`; train.py runs there as `--net TGAR --year Y --quarter Q --epochs E` (its own
seed 1234, its own best-test-accuracy selection) and appends that epoch's classification report to
results/classification_report_YQ.txt, from which accuracy and the macro-average F1 are read.

Run from the repository root, on the GPU the caller chose:
  .venv/bin/python scripts/tgar/run_native_tgar.py --data-dir upstream/interbank/datasets \
      --runs 2021Q1,2021Q2 --epochs 2000 --output-dir <dir>

AI4Risk only: train.py's masks are hard-coded (utils.preprocess), so a run on files of other sizes is refused
before train.py starts (`upstream_halves`); other panels use the protocol port, train_tgar.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tgar_data import node_rows, plan, readable_view  # noqa: E402
from train_tgar import NETS, UPSTREAM_BLOBS, check_upstream, versions  # noqa: E402


def upstream_halves() -> tuple[int, int]:
    """The sizes of the two files upstream train.py can run on, read from its own utils.preprocess() (the masks it
    hard-codes; train.py's --batchsize default is the same number). preprocess() also re-seeds the RNGs of this
    process, which trains nothing: train.py runs in its own process."""
    sys.path.insert(0, str(HERE / "upstream"))
    import utils as upstream_utils  # noqa: E402  (upstream, verbatim)
    train_mask, test_mask = upstream_utils.preprocess()
    return len(train_mask), len(test_mask)


def parse_report(text: str, net: str = "TGAR") -> dict:
    """The one classification_report train.py appended: accuracy and macro-average F1."""
    if text.count(f"{net} epochs") != 1:
        raise RuntimeError(f"expected exactly one {net} report in the results file")
    acc = f1 = None
    for line in text.splitlines():
        tok = line.split()
        if tok[:1] == ["accuracy"]:
            acc = float(tok[1])
        elif tok[:2] == ["macro", "avg"]:
            f1 = float(tok[4])
    if acc is None or f1 is None:
        raise RuntimeError("no accuracy / macro avg line in the report")
    return {"acc": acc, "macro_f1": f1}


def native_stem(run: str, epochs: int, net: str = "TGAR") -> str:
    """A native run's name; GCN and GAT names carry the net."""
    if net not in NETS:
        raise ValueError(f"unknown net {net}")
    return f"native_{run}_e{epochs}" if net == "TGAR" else f"native_{net}_{run}_e{epochs}"


def run_one(data_dir: Path, run: str, epochs: int, out: Path, net: str = "TGAR") -> dict:
    files = plan(run)                          # refuses a run that needs a file after LAST_READABLE
    halves = tuple(len(node_rows(data_dir, q)) for q in files.values())
    if halves != upstream_halves():
        raise RuntimeError(f"{run}: files of {halves} banks; upstream train.py's masks are hard-coded for "
                           f"{upstream_halves()} (AI4Risk), so the native path cannot run on these data")
    work = out / native_stem(run, epochs, net)
    if work.exists():
        raise SystemExit(f"{work} exists")
    readable_view(data_dir.resolve(), work)
    (work / "results").mkdir()
    year, quarter = run.split("Q")
    cmd = [sys.executable, str(HERE / "upstream" / "train.py"), "--net", net, "--year", year,
           "--quarter", quarter, "--epochs", str(epochs)]
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    with open(work / "train.log", "w") as log:
        code = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ)).returncode
    if code != 0:
        raise RuntimeError(f"train.py exited {code} for {run}; see {work / 'train.log'}")
    report = (work / "results" / f"classification_report_{run}.txt").read_text()
    import torch
    rec = {"net": net, "run": run, "epochs": epochs, "command": cmd[1:], "started_at_utc": started_at,
           "seconds": time.monotonic() - started, "upstream_blobs": UPSTREAM_BLOBS, "report": report,
           "files": plan(run), "versions": versions(),
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           **parse_report(report, net)}
    (out / f"{native_stem(run, epochs, net)}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("net", "run", "epochs", "acc", "macro_f1", "seconds")}), flush=True)
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--runs", required=True, help="comma-separated run arguments, e.g. 2021Q1,2021Q2")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--net", choices=NETS, default="TGAR", help="train.py's --net (default TGAR)")
    args = ap.parse_args(argv)
    check_upstream()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for run in args.runs.split(","):
        try:
            run_one(args.data_dir, run, args.epochs, args.output_dir, args.net)
        except (RuntimeError, OSError) as exc:          # record it and go on with the next run
            failed.append(run)
            (args.output_dir / f"{native_stem(run, args.epochs, args.net)}.failed.json").write_text(
                json.dumps({"net": args.net, "run": run, "epochs": args.epochs, "status": "failed",
                            "error": repr(exc)}, indent=1), encoding="utf-8")
            print(json.dumps({"net": args.net, "run": run, "epochs": args.epochs, "status": "failed",
                              "error": repr(exc)}), flush=True)
    if failed:
        raise SystemExit(f"failed runs: {failed}")


if __name__ == "__main__":
    main()
