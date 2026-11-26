"""How well the ports of TGAR and HFTCRNet reproduce the official results, recomputed from the stored outputs.

    python experiments/reproduction_tables.py [--data-dir data/interbank] [--output <new record>]

The official per-quarter results are results/further_results.md of AI4Risk/interbank at commit b23877d, the commit
of the panel (copy in results/reproduction/). A column q of that table scores the labels stored in file q, the
ratings of quarter q + 1, so it corresponds to our target quarter q + 1.
(a) native: the upstream training scripts on their own split (seed 1234, 2000 epochs), against the official column.
(b) ladder, Macro-F1 per development year: the official columns of the year's four targets, then our protocol runs
    with the query-selected, the support-selected and the last snapshot, and persistence.
(c) same window: the last snapshot on all banks, three seeds, against the official column, targets 2019Q1-2023Q2.
(d) Table I of the HFTCRNet paper against the mean of the repository's 21 columns.
Prints the tables; --output also writes them (results/reproduction/reproduction_tables.json was written so). Node
files are checked against data/interbank/SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "results" / "reproduction"
RAW = ROOT / "results" / "raw"
OFFICIAL_MD = REPRO / "further_results_b23877d.md"
NATIVE_COLUMNS = ("2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1", "2022Q2", "2022Q3")
TABLE_I = {"TGAR": (0.628, 0.569), "HFTCRNet": (0.678, 0.630), "GCN": (0.537, 0.435), "GAT": (0.540, 0.429)}
"""HFTCRNet paper, Table I (accuracy, Macro-F1)."""
SEEDS = (1234, 1235, 1236)


def quarter_shift(q: str, k: int) -> str:
    y, n = int(q[:4]), int(q[-1]) - 1 + k
    return f"{y + n // 4}Q{n % 4 + 1}"


def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    total = 0.0
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * p * r / (p + r) if p + r else 0.0
    return total / k


def official() -> dict:
    """{metric: {method: {column: value}}} for accuracy and Macro-F1; '-' entries are skipped."""
    out, header, table = {}, None, None
    for line in OFFICIAL_MD.read_text(encoding="utf-8").splitlines():
        if line.startswith("#####") or line.startswith("**"):
            table = "acc" if "Accuracy" in line else "macro_f1" if "Macro" in line else None
            header = None
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if table and cells and cells[0] == "Method":
            header = cells[1:]
        elif table and header and cells and cells[0] in ("GCN", "GAT", "TGAR", "HFTCRNet", "DPTAP"):
            out.setdefault(table, {})[cells[0]] = {h: float(v) for h, v in zip(header, cells[1:]) if v not in ("-", "")}
    return out


def checksums() -> dict[str, str]:
    lines = (ROOT / "data" / "interbank" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    return {name.lstrip("*"): digest for digest, name in (line.split(maxsplit=1) for line in lines if line.strip())}


SUMS = checksums()


def labels(data: Path, file_q: str) -> np.ndarray:
    path = data / "nodes" / f"{file_q}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SUMS[f"nodes/{file_q}.csv"]:
        raise SystemExit(f"{path}: not the panel in data/interbank/SHA256SUMS")
    frame = pd.read_csv(path)
    assert np.array_equal(frame["index"].to_numpy(), np.arange(len(frame)))
    return frame["rank_next_quarter"].to_numpy(np.int64) - 1


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def r4(x: float) -> str:
    """Four decimals, half up on the shortest decimal form: means of the official 4-decimal values end in 5."""
    return str(Decimal(repr(x)).quantize(Decimal("0.0001"), ROUND_HALF_UP))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "interbank")
    ap.add_argument("--output", type=Path, help="write the tables to this new file")
    args = ap.parse_args()
    if args.output is not None and args.output.exists():
        raise SystemExit(f"{args.output} exists")
    data = args.data_dir
    off = official()
    res = {"official_md_columns": sorted(off["macro_f1"]["TGAR"])}

    tg, hf = {}, {}
    for col in NATIVE_COLUMNS:
        rec = read(REPRO / "native" / "tgar" / f"native_{quarter_shift(col, 1)}_e2000.json")
        tg[col] = {"ours_f1": rec["macro_f1"], "ours_acc": rec["acc"], "official_f1": off["macro_f1"]["TGAR"][col],
                   "official_acc": off["acc"]["TGAR"][col], "run": rec["run"]}
        rec = read(REPRO / "native" / "hftcrnet" / f"native_{col}_s1234.json")
        hf[col] = {"ours_f1": rec["best_f1"], "ours_acc": rec["best_acc"], "official_f1": off["macro_f1"]["HFTCRNet"][col],
                   "official_acc": off["acc"]["HFTCRNet"][col], "run": rec["target"]}
    res["native"] = {}
    for name, rows in (("TGAR", tg), ("HFTCRNet", hf)):
        d_f1 = [abs(r["ours_f1"] - r["official_f1"]) for r in rows.values()]
        d_acc = [abs(r["ours_acc"] - r["official_acc"]) for r in rows.values()]
        res["native"][name] = {"rows": rows, "f1_mean_abs": float(np.mean(d_f1)), "f1_max_abs": float(np.max(d_f1)),
                               "acc_mean_abs": float(np.mean(d_acc)), "acc_max_abs": float(np.max(d_acc))}

    ev = {"TGAR": read(RAW / "reports/tgar_port/eval_tgar.json")["summary"]}
    hft = read(RAW / "reports/hftcrnet_port/y1920/eval_1920.json")["summary"]
    hft.update(read(RAW / "reports/hftcrnet_port/eval_dev.json")["summary"])
    ev["HFTCRNet"] = hft
    prefix = {"TGAR": "TGAR", "HFTCRNet": "HFT"}
    res["ladder"] = {}
    for name in ("TGAR", "HFTCRNet"):
        res["ladder"][name] = {}
        for y in ("2019", "2020", "2021", "2022"):
            cols = [quarter_shift(f"{y}Q{q}", -1) for q in (1, 2, 3, 4)]
            s = ev[name][y]
            res["ladder"][name][y] = {
                "official_aligned": float(np.mean([off["macro_f1"][name][c] for c in cols])),
                "oracle": s[f"{prefix[name]}_oracle"]["mf1"], "support": s[f"{prefix[name]}_support"]["mf1"],
                "epoch_2000": s[f"{prefix[name]}_last"]["mf1"], "persistence": s["persistence"]["mf1"]}

    run_2023 = RAW / "runs/fdic_y2023_20260928_023517/pulled/main/eval"
    dev_npz = {"TGAR": RAW / "reports/tgar_port/tgar_last_logp.npz"}
    new_npz = {"TGAR": run_2023 / "tgar_last_logp.npz"}
    for net, name in (("HFT", "HFTCRNet"), ("GCN", "GCN"), ("GAT", "GAT")):
        dev_npz[name] = RAW / "runs/a1g_exports_20260925_140506" / f"{net}_last_logp.npz"
        new_npz[name] = run_2023 / "nets" / f"{net}_last_logp.npz"
    targets = [f"{y}Q{q}" for y in range(2019, 2023) for q in (1, 2, 3, 4)] + ["2023Q1", "2023Q2"]
    window, overlap = {}, {}
    for t in targets:
        truth, prev = labels(data, quarter_shift(t, -1)), labels(data, quarter_shift(t, -2))
        col = quarter_shift(t, -1)
        row = {"official_column": col, "persistence": {"f1": macro_f1(prev, truth), "acc": float((prev == truth).mean())}}
        for name in ("TGAR", "HFTCRNet", "GCN", "GAT"):
            src = new_npz[name] if t.startswith("2023") else dev_npz[name]
            with np.load(src) as z:
                preds = [z[f"logp__{t}__{s}"].argmax(axis=1) for s in SEEDS]
                if not t.startswith("2023"):
                    with np.load(new_npz[name]) as z2:
                        overlap[f"{name}_{t}"] = all(np.array_equal(z[f"logp__{t}__{s}"], z2[f"logp__{t}__{s}"])
                                                     for s in SEEDS)
            row[name] = {"f1": float(np.mean([macro_f1(p, truth) for p in preds])),
                         "acc": float(np.mean([(p == truth).mean() for p in preds])),
                         "official_f1": off["macro_f1"].get(name, {}).get(col),
                         "official_acc": off["acc"].get(name, {}).get(col)}
        window[t] = row
    res["same_window"] = window
    res["same_window_dev_arrays_equal_2023_run"] = overlap

    res["table_i_vs_repository"] = {
        name: {"table_i": TABLE_I[name],
               "repository_mean": (float(np.mean(list(off["acc"][name].values()))),
                                   float(np.mean(list(off["macro_f1"][name].values())))),
               "columns": len(off["acc"][name])}
        for name in TABLE_I}
    if args.output is not None:
        args.output.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")

    print("(a) native reproduction")
    for name, v in res["native"].items():
        print(f"  {name}: F1 mean|d| {v['f1_mean_abs']:.4f} max {v['f1_max_abs']:.4f}; acc mean|d| {v['acc_mean_abs']:.4f}"
              f" max {v['acc_max_abs']:.4f}")
        for col, r in v["rows"].items():
            print(f"    {col}: ours {r['ours_f1']:.4f}/{r['ours_acc']:.4f} official "
                  f"{r['official_f1']:.4f}/{r['official_acc']:.4f}")
    print("(b) ladder (Macro-F1)")
    for name, v in res["ladder"].items():
        for key in ("official_aligned", "oracle", "support", "epoch_2000", "persistence"):
            print(f"  {name:9s} {key:17s}" + "".join(f"{r4(v[y][key]):>8s}" for y in v))
    print("(c) same window, all banks, Macro-F1 (ours, last snapshot, 3 seeds | official column t-1)")
    for t, r in window.items():
        cells = [f"{n} {r4(r[n]['f1'])}|{r[n]['official_f1'] if r[n]['official_f1'] is not None else '-'}"
                 for n in ("TGAR", "HFTCRNet", "GCN", "GAT")]
        print(f"  {t} col {r['official_column']}: persistence {r4(r['persistence']['f1'])}; " + "; ".join(cells))
    for n in ("TGAR", "HFTCRNet", "GCN", "GAT"):
        ours = [r[n]["f1"] for r in window.values()]
        offi = [r[n]["official_f1"] for r in window.values() if r[n]["official_f1"] is not None]
        print(f"  mean over {len(ours)}: {n} ours {r4(float(np.mean(ours)))} official {r4(float(np.mean(offi)))} "
              f"(n={len(offi)}); persistence {r4(float(np.mean([r['persistence']['f1'] for r in window.values()])))}")
    print("  development arrays equal to the 2023 run's copies:", sum(overlap.values()), "/", len(overlap))
    print("(d) Table I against the repository mean (acc, F1):", json.dumps(res["table_i_vs_repository"]))


if __name__ == "__main__":
    main()
