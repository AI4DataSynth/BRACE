"""The last snapshot (epoch 2000) of every protocol run of HFTCRNet, GCN and GAT on any panel: the development
exporter (reports/baseline_completion/export_nets_last_logp.py) with the run directories as arguments instead of fixed
paths. Checks and output format are unchanged: each run's record is a full protocol run of its target and seed (mode
"protocol", 2000 epochs, the protocol's files: train file(t-2), test file(t-1); GCN / GAT records name their net), the
npz is the one the run wrote (sha256 in the record), the 100 snapshots end at epoch 2000, and the bank order is the
same in every run.
Writes <out dir>/<net>_last_logp.npz (ids, logp__<t>__<seed>) and <net>_last_logp.json (every source's sha256, the
plan of the first run, the output's sha256). Read-only on the runs.

    python fdic_eval/export_nets_last_logp.py <out dir> --gnn-runs <dir> --hft-runs <dir> [--hft-runs-1920 <dir>]

--hft-runs-1920 is for the development panel, whose 2019-2020 HFTCRNet runs sit in a second directory; on a new panel
every run of a net is in one directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TARGETS = tuple(f"{y}Q{q}" for y in (2019, 2020, 2021, 2022, 2023) for q in (1, 2, 3, 4))   # 2023: held-out year
SEEDS = (1234, 1235, 1236)
NETS = ("HFT", "GCN", "GAT")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shift(q: str, k: int) -> str:
    y, n = int(q[:4]), int(q[-1])
    i = y * 4 + (n - 1) + k
    return f"{i // 4}Q{i % 4 + 1}"


def stem(net: str, t: str, seed: int, gnn: Path, hft: Path, hft_1920: Path | None) -> Path:
    if net == "HFT":
        where = hft_1920 if hft_1920 is not None and int(t[:4]) in (2019, 2020) else hft
        return where / f"protocol_{t}_s{seed}"
    return gnn / f"protocol_{net}_{t}_s{seed}"


def export(net: str, out_dir: Path, gnn: Path, hft: Path, hft_1920: Path | None) -> dict:
    arrays, sources, ids, plan0 = {}, {}, None, None
    for t in TARGETS:
        for seed in SEEDS:
            s = stem(net, t, seed, gnn, hft, hft_1920)
            meta = json.loads(Path(f"{s}.json").read_text(encoding="utf-8"))
            if (meta["mode"], meta["target"], meta["seed"], int(meta["epochs"])) != ("protocol", t, seed, 2000):
                raise SystemExit(f"{s}: not a full protocol run of {t}/{seed}")
            if net != "HFT" and meta.get("net") != net:
                raise SystemExit(f"{s}: a {meta.get('net')} run, not {net}")
            plan = meta["plan"]
            if net == "HFT":
                want = {"train_last": shift(t, -2), "train_label": shift(t, -2), "test_last": shift(t, -1),
                        "test_label": None}
            else:
                want = {"train_file": shift(t, -2), "test_file": shift(t, -1)}
            if plan != want:
                raise SystemExit(f"{s}: the run's files are not the protocol's: {plan}")
            plan0 = plan0 or plan
            npz = Path(f"{s}.npz")
            digest = sha256(npz)
            if digest != meta["npz_sha256"]:
                raise SystemExit(f"{s}: the snapshots are not the ones the run wrote")
            with np.load(npz) as z:
                if int(z["epochs"][-1]) != 2000 or len(z["epochs"]) != 100:
                    raise SystemExit(f"{s}: the snapshots do not end at epoch 2000")
                run_ids = z["ids"].astype(np.int64)
                if ids is None:
                    ids = run_ids
                elif not np.array_equal(ids, run_ids):
                    raise SystemExit(f"{s}: bank order differs between runs")
                arrays[f"logp__{t}__{seed}"] = np.asarray(z["logp"][-1], dtype=np.float32)
            sources[f"{t}__{seed}"] = digest
    out = out_dir / f"{net}_last_logp.npz"
    np.savez(out, ids=ids, **arrays)
    manifest = {"net": net, "epoch": 2000, "arrays": len(arrays), "first_plan": plan0,
                "sources_npz_sha256": sources, "output_sha256": sha256(out),
                "runs": {"gnn": str(gnn), "hft": str(hft), "hft_1920": None if hft_1920 is None else str(hft_1920)},
                "exporter_sha256": sha256(Path(__file__))}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("--gnn-runs", type=Path, required=True)
    p.add_argument("--hft-runs", type=Path, required=True)
    p.add_argument("--hft-runs-1920", type=Path)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for net in NETS:
        manifest = export(net, args.out_dir, args.gnn_runs, args.hft_runs, args.hft_runs_1920)
        print(json.dumps({"net": net, "arrays": manifest["arrays"], "output_sha256": manifest["output_sha256"],
                          "first_plan": manifest["first_plan"]}), flush=True)


if __name__ == "__main__":
    main()
