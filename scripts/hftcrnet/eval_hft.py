"""Score the protocol-aligned HFTCRNet runs on the few-shot episodes of the years in DEV_YEARS.

Cells as the mainline runner's: HFTCRNet seed i (1234 + i) pairs with HGB random_state i, times
support seeds 43/44/45, times the four quarters of each year. Arms:
  HFT_last      argmax at the last epoch (upstream trains 2000 epochs)
  HFT_support   the snapshot with the best Macro-F1 on the episode's support (legal selection;
                ties -> the later snapshot)
  HFT_oracle    the snapshot with the best Macro-F1 on the query (upstream's selection: test-set,
                optimistic, report only)
  HFT+R1 / HFT+R2   R on [log p_HFT] / [log p_HFT, onehot Y_(t-1)] (last epoch), fitted on the support
  M1+HFT / R2+HFT   R on [log p_P, log p_HFT] / [log p_P, onehot, log p_HFT]
plus the baselines and M1 (mainline_m1.predict_cell).
Before scoring, the port's label parsing must agree with the frames: file(t-2)'s label = Y_(t-1),
the label the run trained on.

No file after file(t-1) is opened. Y_t is file(t-1)'s label (hft_data, guarded), and support /
query are make_episode's own draw, `fewshot_indices(Y_t, 100, seed)`. make_episode itself would
also open file(t) for the support's X_t, which none of these arms uses. For t = 2022Q4 that file
holds Y_2023Q1. test_hft checks that this split equals make_episode's where file(t) may be read.

Run from the repository root:
  .venv/bin/python scripts/hftcrnet/eval_hft.py upstream/interbank/datasets <runs dir> <out.json> [2019,2020]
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
from hft_data import load_labels, shift  # noqa: E402

DEV_YEARS = (2019, 2020, 2021, 2022, 2023)   # 2023 is the held-out year
HFT_SEED = dict(zip(m.MODEL_SEEDS, (1234, 1235, 1236)))
"""HGB random_state -> the HFTCRNet seed it is paired with in a cell."""
BASELINES = ("persistence", "persistence+R", "support_LR", "P")
EXPECTED = {"mode": "protocol", "epochs": 2000, "d_model": 256, "n_layers_lt3": 3, "lr": 1e-3}


def load_run(runs: Path, t: str, seed: int, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A finished protocol run's snapshots, after checking it is the run this evaluation means."""
    meta = json.loads((runs / f"protocol_{t}_s{seed}.json").read_text(encoding="utf-8"))
    hp = meta["hyperparameters"]
    got = {"mode": meta["mode"], "epochs": meta["epochs"], "d_model": hp["d_model"],
           "n_layers_lt3": hp["n_layers_lt3"], "lr": hp["lr"]}
    if got != EXPECTED or hp["semi_epoch"] != meta["epochs"] or (meta["target"], meta["seed"]) != (t, seed):
        raise RuntimeError(f"{t}/{seed}: not a full protocol run: {got}, semi_epoch {hp['semi_epoch']}")
    if meta["plan"] != {"train_last": shift(t, -2), "train_label": shift(t, -2), "test_last": shift(t, -1),
                        "test_label": None}:
        raise RuntimeError(f"{t}/{seed}: the run's windows are not the protocol's: {meta['plan']}")
    npz = runs / f"protocol_{t}_s{seed}.npz"
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise RuntimeError(f"{t}/{seed}: the snapshots are not the ones the run wrote")
    z = np.load(npz)
    if not np.array_equal(z["ids"], ids.astype(np.int64)):
        raise RuntimeError(f"{t}/{seed}: bank order differs from the frames")
    if z["epochs"][-1] != meta["epochs"]:
        raise RuntimeError(f"{t}/{seed}: the last snapshot is not the last epoch")
    return z["epochs"], z["logp"]


def episode_split(root: Path, t: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Y_t, support, query) as make_episode draws them, reading no file after file(t-1)."""
    truth_all = load_labels(root, shift(t, -1))["labels"].numpy()
    support, query, _ = fewshot_indices(truth_all, 100, seed)
    return truth_all, support, query


def main() -> None:
    root, runs, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    years = tuple(int(y) for y in sys.argv[4].split(",")) if len(sys.argv) > 4 else DEV_YEARS
    if not set(years) <= set(DEV_YEARS):
        raise SystemExit(f"development years only: {DEV_YEARS}")
    frames = m.Frames(root)
    ids = np.asarray(frames.ids).astype(np.int64)
    cells = []
    for year in years:
        train_q = m.training_quarters(year, "last3")
        models = {rs: m.fit_p(frames, train_q, "lag", rs) for rs in m.MODEL_SEEDS}
        for t in m.quarters_of(year):
            prev_q = previous_quarter(t)
            prev = frames.y(prev_q)
            if not np.array_equal(load_labels(root, shift(t, -2))["labels"].numpy(), prev):
                raise RuntimeError(f"{t}: the port's label of file {shift(t, -2)} differs from the frames")
            x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
            onehot = m.EYE[prev]
            logps = {rs: np.log(np.clip(mod.predict_proba(m.p_inputs(frames, t, "lag")), 1e-6, 1.0))
                     for rs, mod in models.items()}
            hft = {rs: load_run(runs, t, HFT_SEED[rs], ids) for rs in m.MODEL_SEEDS}
            for seed in m.SUPPORT_SEEDS:
                truth_all, support, query = episode_split(root, t, seed)
                visible = truth_all.copy()
                visible[query] = -1
                ys, truth = visible[support], truth_all[query]
                for rs in m.MODEL_SEEDS:
                    epochs, lp_all = hft[rs]
                    lp_h = lp_all[-1]
                    preds = m.predict_cell(logps[rs], prev, x_mm, visible, support, query, "R1", {"M1+HFT": lp_h})
                    sup_f1 = [m.macro_f1(s[support].argmax(1), ys) for s in lp_all]
                    best_sup = max(range(len(epochs)), key=lambda k: (sup_f1[k], k))
                    qry_f1 = [m.macro_f1(s[query].argmax(1), truth) for s in lp_all]
                    best_qry = max(range(len(epochs)), key=lambda k: (qry_f1[k], k))
                    preds["HFT_last"] = lp_h[query].argmax(1)
                    preds["HFT_support"] = lp_all[best_sup][query].argmax(1)
                    preds["HFT_oracle"] = lp_all[best_qry][query].argmax(1)
                    for name, parts in (("HFT+R1", [lp_h]), ("HFT+R2", [lp_h, onehot]),
                                        ("R2+HFT", [logps[rs], onehot, lp_h])):
                        z = np.hstack(parts)
                        preds[name] = m.fit_lr(z[support], ys)(z[query])
                    cells.append({"year": year, "quarter": t, "model_seed": rs, "hft_seed": HFT_SEED[rs],
                                  "support_seed": seed, "support_epoch": int(epochs[best_sup]),
                                  "oracle_epoch": int(epochs[best_qry]),
                                  "arms": {a: {"mf1": m.macro_f1(p, truth), "acc": float((p == truth).mean())}
                                           for a, p in preds.items()}})
            print(json.dumps({"quarter": t, "cells": len(cells)}), flush=True)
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
            for a in ("persistence", "support_LR", "P", "M1", "HFT_last", "HFT_support", "HFT_oracle", "M1+HFT"):
                by_q.setdefault(a, {}).setdefault(c["quarter"], []).append(c["arms"][a]["mf1"])
        rows["by_quarter"] = {a: {q: round(float(np.mean(v)), 4) for q, v in d.items()} for a, d in by_q.items()}
        summary[str(year)] = rows
    out_path.write_text(json.dumps({"summary": summary, "cells": cells}, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
