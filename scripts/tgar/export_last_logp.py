"""Export the last snapshot (epoch 2000) of every TGAR protocol run, the lp_T input.

  .venv/bin/python scripts/tgar/export_last_logp.py <runs dir> <out.npz>

Each run is checked as eval_tgar.load_run checks it (the record's expectations, the plan's files, the npz sha256
the run wrote, snapshots every 20 epochs to 2000); the bank order is written beside the arrays and must be the
same for every run. The manifest <out>.json names every source npz by sha256 and the output's own sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tgar_data import shift  # noqa: E402

TARGETS = tuple(f"{y}Q{q}" for y in (2019, 2020, 2021, 2022, 2023) for q in (1, 2, 3, 4))   # 2023: held-out year
SEEDS = (1234, 1235, 1236)
EXPECTED = {"mode": "protocol", "epochs": 2000, "snapshot_every": 20, "hiddim": 256}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"{out} exists")
    arrays, sources, ids = {}, {}, None
    for t in TARGETS:
        for seed in SEEDS:
            meta = json.loads((runs / f"protocol_{t}_s{seed}.json").read_text(encoding="utf-8"))
            if {k: meta[k] for k in EXPECTED} != EXPECTED or (meta["target"], meta["seed"]) != (t, seed):
                raise SystemExit(f"{t}/{seed}: not a full protocol run")
            if meta["plan"] != {"train_file": shift(t, -2), "test_file": shift(t, -1)}:
                raise SystemExit(f"{t}/{seed}: the run's files are not the protocol's")
            npz = runs / f"protocol_{t}_s{seed}.npz"
            digest = sha256(npz)
            if digest != meta["npz_sha256"]:
                raise SystemExit(f"{t}/{seed}: the snapshots are not the ones the run wrote")
            with np.load(npz) as z:
                if int(z["epochs"][-1]) != 2000 or len(z["epochs"]) != 100:
                    raise SystemExit(f"{t}/{seed}: the snapshots do not end at epoch 2000")
                run_ids = z["ids"].astype(np.int64)
                if ids is None:
                    ids = run_ids
                elif not np.array_equal(ids, run_ids):
                    raise SystemExit(f"{t}/{seed}: bank order differs between runs")
                arrays[f"logp__{t}__{seed}"] = np.asarray(z["logp"][-1], dtype=np.float32)
            sources[f"{t}__{seed}"] = digest
    np.savez(out, ids=ids, **arrays)
    manifest = {"epoch": 2000, "arrays": len(arrays), "sources_npz_sha256": sources, "output_sha256": sha256(out)}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"arrays": len(arrays), "output_sha256": manifest["output_sha256"]}))


if __name__ == "__main__":
    main()
