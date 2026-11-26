"""Score the protocol-aligned TGAR runs on the few-shot episodes of the years in DEV_YEARS.

Cells as the mainline runner's: TGAR seed i (1234 + i) pairs with HGB random_state i, times support
seeds 43/44/45, times the four quarters of each year. Arms:
  TGAR_last      argmax at the last epoch (2000)
  TGAR_support   the snapshot with the best Macro-F1 on the episode's support (legal selection;
                 ties -> the later snapshot)
  TGAR_oracle    the snapshot with the best accuracy on the query (upstream's own rule, applied to
                 the test set, ties -> the earlier snapshot, as train.py's strict ">" keeps it:
                 optimistic, report only)
  TGAR+R1 / TGAR+R2   R on [log p_TGAR] / [log p_TGAR, onehot Y_(t-1)] (last epoch), fitted on the support
  M1+TGAR / R2+TGAR   R on [log p_P, log p_TGAR] / [log p_P, onehot, log p_TGAR]
plus the baselines and M1 (mainline_m1.predict_cell), as eval_hft.py scores HFTCRNet.
Before scoring, the port's label of file(t-2) must equal the frames' Y_(t-1), the label the run
trained on.

No file after file(t-1) is opened: Y_t is file(t-1)'s label (tgar_data, guarded), and support / query
are make_episode's own draw, `fewshot_indices(Y_t, 100, seed)`.

Run from the repository root:
  .venv/bin/python scripts/tgar/eval_tgar.py upstream/interbank/datasets <runs dir> <out.json> [2019,2020]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mainline_m1 as m  # noqa: E402
from core_episode_protocol import fewshot_indices, previous_quarter  # noqa: E402
from tgar_data import file_labels, shift  # noqa: E402

DEV_YEARS = (2019, 2020, 2021, 2022, 2023)   # 2023 is the held-out year
TGAR_SEED = dict(zip(m.MODEL_SEEDS, (1234, 1235, 1236)))
"""HGB random_state -> the TGAR seed it is paired with in a cell."""
NET = "TGAR"
"""The network whose protocol runs are scored (TGAR; GCN or GAT through eval_variant.py). Arm names carry it, and
so do run file names except TGAR's."""
BASELINES = ("persistence", "persistence+R", "support_LR", "P")
EXPECTED = {"mode": "protocol", "epochs": 2000, "snapshot_every": 20, "hiddim": 256,
            "label_to_index": {"1": 0, "2": 1, "3": 2, "4": 3}}


def load_run(runs: Path, t: str, seed: int, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A finished protocol run's snapshots, after checking it is the run this evaluation means."""
    stem = f"protocol_{t}_s{seed}" if NET == "TGAR" else f"protocol_{NET}_{t}_s{seed}"
    meta = json.loads((runs / f"{stem}.json").read_text(encoding="utf-8"))
    got = {k: meta[k] for k in EXPECTED}
    if got != EXPECTED or (meta["target"], meta["seed"]) != (t, seed):
        raise RuntimeError(f"{t}/{seed}: not a full protocol run: {got}")
    if meta.get("net", "TGAR") != NET:
        raise RuntimeError(f"{t}/{seed}: a {meta.get('net', 'TGAR')} run, not {NET}")
    if meta["plan"] != {"train_file": shift(t, -2), "test_file": shift(t, -1)}:
        raise RuntimeError(f"{t}/{seed}: the run's files are not the protocol's: {meta['plan']}")
    npz = runs / f"{stem}.npz"
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise RuntimeError(f"{t}/{seed}: the snapshots are not the ones the run wrote")
    z = np.load(npz)
    if not np.array_equal(z["ids"], ids.astype(np.int64)):
        raise RuntimeError(f"{t}/{seed}: bank order differs from the frames")
    if z["epochs"][-1] != meta["epochs"] or len(z["epochs"]) != meta["epochs"] // meta["snapshot_every"]:
        raise RuntimeError(f"{t}/{seed}: the snapshots are not every {meta['snapshot_every']} epochs to the end")
    return z["epochs"], z["logp"]


def episode_split(root: Path, t: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Y_t, support, query) as make_episode draws them, reading no file after file(t-1)."""
    truth_all = np.asarray(file_labels(root, shift(t, -1)), dtype=np.int64)
    support, query, _ = fewshot_indices(truth_all, 100, seed)
    return truth_all, support, query


def tgar_arms(epochs: np.ndarray, lp_all: np.ndarray, support: np.ndarray, query: np.ndarray, ys: np.ndarray,
              truth: np.ndarray, onehot: np.ndarray, lp_p: np.ndarray) -> tuple[dict[str, np.ndarray], int, int]:
    """TGAR's own arms for one cell, with the support epoch and the oracle epoch. `ys` are the support's labels;
    `truth` (the query's) is read only by the report-only oracle."""
    lp_t = lp_all[-1]
    sup_f1 = [m.macro_f1(s[support].argmax(1), ys) for s in lp_all]
    best_sup = max(range(len(epochs)), key=lambda k: (sup_f1[k], k))          # ties -> the later snapshot
    qry_acc = [float((s[query].argmax(1) == truth).mean()) for s in lp_all]
    best_qry = max(range(len(epochs)), key=lambda k: (qry_acc[k], -k))        # ties -> the earlier (train.py)
    preds = {f"{NET}_last": lp_t[query].argmax(1), f"{NET}_support": lp_all[best_sup][query].argmax(1),
             f"{NET}_oracle": lp_all[best_qry][query].argmax(1)}
    for name, parts in ((f"{NET}+R1", [lp_t]), (f"{NET}+R2", [lp_t, onehot]), (f"R2+{NET}", [lp_p, onehot, lp_t])):
        z = np.hstack(parts)
        preds[name] = m.fit_lr(z[support], ys)(z[query])
    return preds, int(epochs[best_sup]), int(epochs[best_qry])


def summarise(cells: list[dict], years: tuple[int, ...]) -> dict:
    summary = {}
    for year in years:
        sub = [c for c in cells if c["year"] == year]
        per: dict[str, dict[tuple, list]] = {}
        for c in sub:
            for a, s in c["arms"].items():
                per.setdefault(a, {}).setdefault((c["model_seed"], c["support_seed"]), []).append(s["mf1"])
        mean = {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in per.items()}
        keys = sorted(mean["M1"])
        strongest = {k: max(mean[b][k] for b in BASELINES) for k in keys}
        rows = {}
        for a, d in mean.items():
            vs_s = np.array([d[k] - strongest[k] for k in keys])
            vs_m = np.array([d[k] - mean["M1"][k] for k in keys])
            rows[a] = {"mf1": round(float(np.mean(list(d.values()))), 4),
                       "vs_strongest": f"{vs_s.mean():+.4f} ({int((vs_s > 0).sum())}/9)",
                       "vs_M1": f"{vs_m.mean():+.4f} ({int((vs_m > 0).sum())}/9)"}
        by_q = {}
        for c in sub:
            for a in ("persistence", "support_LR", "P", "M1", f"{NET}_last", f"{NET}_support", f"{NET}_oracle",
                      f"{NET}+R2"):
                by_q.setdefault(a, {}).setdefault(c["quarter"], []).append(c["arms"][a]["mf1"])
        rows["by_quarter"] = {a: {q: round(float(np.mean(v)), 4) for q, v in d.items()} for a, d in by_q.items()}
        summary[str(year)] = rows
    return summary


def main() -> None:
    root, runs, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    years = tuple(int(y) for y in sys.argv[4].split(",")) if len(sys.argv) > 4 else DEV_YEARS
    if not set(years) <= set(DEV_YEARS):
        raise SystemExit(f"development years only: {DEV_YEARS}")
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")
    frames = m.Frames(root)
    ids = np.asarray(frames.ids).astype(np.int64)
    cells, arrays = [], {}
    for year in years:
        train_q = m.training_quarters(year, "last3")
        models = {rs: m.fit_p(frames, train_q, "lag", rs) for rs in m.MODEL_SEEDS}
        for t in m.quarters_of(year):
            prev_q = previous_quarter(t)
            prev = frames.y(prev_q)
            if not np.array_equal(np.asarray(file_labels(root, shift(t, -2))), prev):
                raise RuntimeError(f"{t}: the port's label of file {shift(t, -2)} differs from the frames")
            x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
            onehot = m.EYE[prev]
            logps = {rs: np.log(np.clip(mod.predict_proba(m.p_inputs(frames, t, "lag")), 1e-6, 1.0))
                     for rs, mod in models.items()}
            tgar = {rs: load_run(runs, t, TGAR_SEED[rs], ids) for rs in m.MODEL_SEEDS}
            for seed in m.SUPPORT_SEEDS:
                truth_all, support, query = episode_split(root, t, seed)
                arrays[f"truth__{t}"], arrays[f"query__{t}__{seed}"] = truth_all.astype(np.int8), query
                visible = truth_all.copy()
                visible[query] = -1
                ys, truth = visible[support], truth_all[query]
                for rs in m.MODEL_SEEDS:
                    epochs, lp_all = tgar[rs]
                    preds = m.predict_cell(logps[rs], prev, x_mm, visible, support, query, "R1",
                                           {f"M1+{NET}": lp_all[-1]})
                    own, support_epoch, oracle_epoch = tgar_arms(epochs, lp_all, support, query, ys, truth, onehot,
                                                                 logps[rs])
                    preds.update(own)
                    cells.append({"year": year, "quarter": t, "model_seed": rs,
                                  ("tgar_seed" if NET == "TGAR" else f"{NET.lower()}_seed"): TGAR_SEED[rs],
                                  "support_seed": seed, "support_epoch": support_epoch,
                                  "oracle_epoch": oracle_epoch,
                                  "arms": {a: m.score(p, truth) for a, p in preds.items()}})
                    arrays.update({f"pred__{a}__{t}__{rs}__{seed}": p.astype(np.int8) for a, p in preds.items()})
            print(json.dumps({"quarter": t, "cells": len(cells)}), flush=True)
    summary = summarise(cells, years)
    np.savez_compressed(out_path.with_suffix(".npz"), **arrays)
    arrays_sha = hashlib.sha256(out_path.with_suffix(".npz").read_bytes()).hexdigest()
    out_path.write_text(json.dumps({"summary": summary, "arrays_sha256": arrays_sha, "cells": cells}, indent=1),
                        encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
