"""Part A of the baseline completion on any panel in the protocol's layout.

scripts/step4a_parity.py's `run` is imported and called unchanged: every base's query posteriors, MAP-EM on each for
every c, SL+PT's out-of-fold posteriors, and all of `run`'s own checks (every base's posteriors give its B+
prediction from the frozen v4 package's predict_cell; MAP-EM(100) on SL+PT is v4's prediction; TGAR+R1/R2 agree with
the evaluation's predictions on >= 99% of each cell's query banks and >= 99.9% of the year's). step4a_parity's `main`
is not used: the records it checks (earlier development runs, eval_tgar's pinned sha256) exist only for the
development panel. The eval_tgar export given here must be the one made from the same panel's TGAR runs.
The record and arrays have the development run's names and keys; the record adds the sha256 of step4a_parity.py, of
this file, of both TGAR exports and of every data file (hashed before and after; a change stops the run).

    python fdic_eval/run_part_a.py --data-dir <panel> --year 2019 --tgar <tgar_last_logp.npz> \\
        --eval-tgar <eval_tgar.npz> --output-dir <out>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "scripts"))
import step4a_parity as S  # noqa: E402  (imports the frozen v4 package; its pinned hashes are checked on use)

F = S.F
THREADS = "4"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tgar", type=Path, required=True)
    p.add_argument("--eval-tgar", type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    F.check_year(args.year)
    for var in F.THREAD_VARIABLES:
        if os.environ.get(var) != THREADS:
            raise SystemExit(f"{var} must be {THREADS}")
    m, method = F.frozen_modules()
    import sota_method as v1
    import sota_v2_method as v2
    import sota_v3_method as v3
    for mod in (v1, v2, v3):
        if Path(mod.__file__).resolve().parent != S.FROZEN_DIR:
            raise SystemExit(f"{mod.__name__} came from {mod.__file__}, not from the frozen copy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"step4a_{args.year}"
    if Path(f"{stem}.json").exists() or Path(f"{stem}_arrays.npz").exists():
        raise SystemExit(f"{stem} exists; a run never overwrites a record")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    data_before = F.data_files(args.data_dir, args.year)
    with np.load(args.eval_tgar) as z:
        eval_tgar = {k: z[k] for k in z.files if k.startswith(("pred__TGAR+R1__", "pred__TGAR+R2__"))
                     and f"__{args.year}Q" in k}
    expected = 2 * 4 * len(m.MODEL_SEEDS) * len(m.SUPPORT_SEEDS)
    if len(eval_tgar) != expected:
        raise SystemExit(f"{args.eval_tgar}: {len(eval_tgar)} TGAR+R1/R2 predictions of {args.year}, not {expected}")
    record, arrays = S.run(m, method, v1, v2, v3, args.data_dir, args.tgar, args.year, eval_tgar)
    record["modules"] = {name: F.sha256_file(S.FROZEN_DIR / name) for name in (*F.PINNED, "sota_v4_frozen.py")}
    record["step4a_parity_sha256"] = F.sha256_file(Path(S.__file__))
    record["runner_sha256"] = F.sha256_file(Path(__file__))
    record["tgar_sha256"] = F.sha256_file(args.tgar)
    record["eval_tgar_sha256"] = F.sha256_file(args.eval_tgar)
    record["data_dir"] = str(args.data_dir)
    record["data"] = F.data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    record["environment"] = F.environment()
    record["started_at_utc"] = started_at
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = F.sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "cells": len(record["cells"]), "seconds": record["seconds"],
                      "tgar_year_disagreement": record["tgar_agreement"]["year_disagreement"]}), flush=True)
    return record


if __name__ == "__main__":
    main()
