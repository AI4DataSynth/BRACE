"""Recompute build_report.json's descriptive statistics from the raw pages and the written files, independently of
build.py. Nothing is written except the comparison printed at the end.

    python recompute_report.py [--root DIR]      (DIR holds datasets/ and build_report.json; default this directory)

- Panel: the five panel steps, re-derived from the raw pages with pandas group-bys (not build.build_panel).
- Labels: per real quarter the class counts and the share of banks in the same class as the quarter before, read
  back from the node files (file(t-1).rank_next_quarter is the class at t); and the primary class re-derived from
  the c1-c4 feature columns of file(t), which must equal file(t-1).rank_next_quarter.
- Network: edges, density, out-degree, adjacent-quarter Jaccard, rows / columns meeting their targets and the
  unallocated totals, from the edge files and the interbank columns of the node files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REAL = [f"{y}Q{q}" for y in range(2007, 2015) for q in (1, 2, 3, 4)]
DATES = [f"{y}{md}" for y in range(2007, 2015) for md in ("0331", "0630", "0930", "1231")]
WRITTEN = REAL[4:]                                             # real 2008Q1-2014Q4 = file 2016Q1-2022Q4
SIZE_TOL = 1e-6
PANEL_FIELDS = ("CERT", "REPDTE", "FORMTFR", "ASSET", "LNLSGR", "RBC1AAJ", "NCLNLS", "NTLNLS", "NETINC")


def file_of(real: str) -> str:
    return f"{int(real[:4]) + 8}{real[4:]}"


def raw_rows() -> pd.DataFrame:
    manifest = json.loads((HERE / "raw" / "manifest.json").read_text(encoding="utf-8"))
    frames = []
    for name in sorted(manifest["pages"]):
        body = json.loads((HERE / "raw" / name).read_bytes())
        frames.append(pd.DataFrame([{f: r["data"].get(f) for f in PANEL_FIELDS} for r in body["data"]]))
    df = pd.concat(frames, ignore_index=True)
    df["REPDTE"] = df["REPDTE"].astype(str)
    for f in PANEL_FIELDS[2:]:
        df[f] = pd.to_numeric(df[f], errors="raise").astype(float)
    df["CERT"] = df["CERT"].astype(np.int64)
    return df


def panel_steps(df: pd.DataFrame) -> list[int]:
    counts = [df["CERT"].nunique()]
    full = df.groupby("CERT")["REPDTE"].nunique()
    keep = set(full[full == len(DATES)].index)
    counts.append(len(keep))
    keep -= set(df.loc[df["FORMTFR"] == 1, "CERT"])
    counts.append(len(keep))
    sub = df[df["CERT"].isin(keep)].copy()
    positive = ((sub["ASSET"] > 0) & (sub["LNLSGR"] > 0)).groupby(sub["CERT"]).all()
    keep = set(positive[positive].index)
    counts.append(len(keep))
    sub = sub[sub["CERT"].isin(keep)].sort_values(["CERT", "REPDTE"]).copy()
    sub["year"] = sub["REPDTE"].str[:4]
    first = sub["REPDTE"].str.endswith("0331").to_numpy()
    for f in ("NTLNLS", "NETINC"):          # year-to-date -> quarterly flow: Q1 as reported, later quarters differenced
        before = sub.groupby(["CERT", "year"])[f].shift(1)
        sub[f"q_{f}"] = np.where(first, sub[f], sub[f] - before)
    g = sub.groupby("CERT")
    sub["nco4"] = g["q_NTLNLS"].transform(lambda s: s.rolling(4).sum())
    sub["ni4"] = g["q_NETINC"].transform(lambda s: s.rolling(4).sum())
    sub["loans4"] = g["LNLSGR"].transform(lambda s: s.rolling(4).mean())
    sub["asset4"] = g["ASSET"].transform(lambda s: s.rolling(4).mean())
    comps = pd.DataFrame({"c1": -sub["RBC1AAJ"], "c2": sub["NCLNLS"] / sub["LNLSGR"],
                          "c3": sub["nco4"] / sub["loans4"].where(sub["loans4"] > 0),
                          "c4": -sub["ni4"] / sub["asset4"].where(sub["asset4"] > 0)})
    comps["CERT"], comps["REPDTE"] = sub["CERT"].values, sub["REPDTE"].values
    late = comps[comps["REPDTE"] >= "20080331"]
    ok = np.isfinite(late[["c1", "c2", "c3", "c4"]].to_numpy()).all(axis=1)
    counts.append(int(pd.Series(ok, index=late.index).groupby(late["CERT"]).all().sum()))
    return counts


def primary_from_components(frame: pd.DataFrame, certs: np.ndarray) -> np.ndarray:
    n = len(frame)
    cols = ("c1_neg_leverage", "c2_noncurrent_share", "c3_nco_4q", "c4_neg_roa_4q")
    composite = np.mean([rankdata(frame[c].to_numpy(), method="average") / n for c in cols], axis=0)
    order = np.lexsort((certs, composite))
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    return 1 + (pos * 4) // n


def label_stats(root: Path, name: str, certs: np.ndarray) -> tuple[dict, int]:
    nodes = {q: pd.read_csv(root / "datasets" / name / "nodes" / f"{file_of(q)}.csv") for q in WRITTEN}
    classes = {}
    for prev_q, q in zip(WRITTEN, WRITTEN[1:]):
        classes[q] = nodes[prev_q]["rank_next_quarter"].to_numpy().astype(np.int64)
    mismatches = 0
    if name == "primary":
        for q in WRITTEN[1:]:
            mismatches += int((primary_from_components(nodes[q], certs) != classes[q]).sum())
    out = {}
    for i, q in enumerate(WRITTEN[1:]):
        row = {"class_counts": np.bincount(classes[q], minlength=5)[1:].tolist()}
        if i > 0:
            row["same_as_previous_quarter"] = float((classes[q] == classes[WRITTEN[i]]).mean())
        out[q] = row
    return out, mismatches


def network_stats(root: Path) -> list[dict]:
    out, prev = [], None
    for q in WRITTEN:
        nodes = pd.read_csv(root / "datasets" / "primary" / "nodes" / f"{file_of(q)}.csv")
        n = len(nodes)
        a = np.expm1(nodes["log1p_interbank_assets"].to_numpy())
        il = np.expm1(nodes["log1p_interbank_liabilities"].to_numpy())
        l = il * (a.sum() / il.sum()) if il.sum() > 0 else il
        e = pd.read_csv(root / "datasets" / "primary" / "edges" / f"edge_{file_of(q)}.csv")
        src, dst, w = e["Sourceid"].to_numpy(), e["Targetid"].to_numpy(), e["Weights"].to_numpy()
        rows, cols = np.bincount(src, weights=w, minlength=n), np.bincount(dst, weights=w, minlength=n)
        outdeg = np.bincount(src, minlength=n)
        edges = set(zip(src.tolist(), dst.tolist()))
        has_a, has_l = a > 0, l > 0
        out.append({"quarter": q, "edges": len(e), "density": len(e) / (n * (n - 1)),
                    "self_loops": int((src == dst).sum()), "non_positive": int((w <= 0).sum()),
                    "duplicates": len(e) - len(edges),
                    "row_sum_met_share": float((np.abs(rows - a) <= SIZE_TOL * np.maximum(a, 1.0))[has_a].mean()),
                    "col_sum_met_share": float((np.abs(cols - l) <= SIZE_TOL * np.maximum(l, 1.0))[has_l].mean()),
                    "rows_over_target": int((rows > a * (1 + 1e-9) + 1e-9).sum()),
                    "cols_over_target": int((cols > l * (1 + 1e-9) + 1e-9).sum()),
                    "asset_deficit_left": float(a.sum() - w.sum()), "unallocated_share": float(1 - w.sum() / a.sum()),
                    "outdegree": {"mean": float(outdeg.mean()), "max": int(outdeg.max()),
                                  "share_zero": float((outdeg == 0).mean()),
                                  "q50_q90_q99": [float(x) for x in np.quantile(outdeg, [0.5, 0.9, 0.99])]},
                    "jaccard_with_previous": (len(edges & prev) / len(edges | prev)) if prev is not None else None})
        prev = edges
    return out


def close(x: float, y: float, rel: float = 1e-9) -> bool:
    return abs(x - y) <= rel * max(1.0, abs(x), abs(y))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE)
    root = p.parse_args().root.resolve()
    report = json.loads((root / "build_report.json").read_text(encoding="utf-8"))
    certs = pd.read_csv(root / "cert_map.csv")["CERT"].to_numpy()
    problems = []

    steps = panel_steps(raw_rows())
    theirs = [s["banks"] for s in report["panel_steps"]]
    print("panel steps recomputed", steps, "report", theirs)
    if steps != theirs:
        problems.append("panel steps")
    if steps[-1] != len(certs):
        problems.append("cert_map length")

    for name in ("primary", "secondary"):
        mine, mismatches = label_stats(root, name, certs)
        if mismatches:
            problems.append(f"{name}: {mismatches} bank-quarters where the class from c1-c4 differs from the label")
        rep = report["labels"][name]["per_real_quarter"]
        for q, row in mine.items():
            if row["class_counts"] != rep[q]["class_counts"]:
                problems.append(f"{name} {q} class counts {row['class_counts']} vs {rep[q]['class_counts']}")
            if "same_as_previous_quarter" in row and not close(row["same_as_previous_quarter"],
                                                                rep[q]["same_as_previous_quarter"]):
                problems.append(f"{name} {q} adjacent agreement")
        agree = [r["same_as_previous_quarter"] for r in mine.values() if "same_as_previous_quarter" in r]
        checked = mismatches if name == "primary" else "n/a (primary only)"
        print(f"labels {name}: {len(mine)} quarters, class-from-c1..c4 mismatches {checked}, "
              f"adjacent agreement {min(agree):.3f}-{max(agree):.3f}")

    mine = network_stats(root)
    rep = {s["quarter"]: s for s in report["network"]}
    for s in mine:
        r = rep[s["quarter"]]
        for key in ("edges",):
            if s[key] != r[key]:
                problems.append(f"network {s['quarter']} {key} {s[key]} vs {r[key]}")
        for key in ("density", "row_sum_met_share", "col_sum_met_share"):
            if not close(s[key], r[key]):
                problems.append(f"network {s['quarter']} {key} {s[key]} vs {r[key]}")
        if not close(s["asset_deficit_left"], r["asset_deficit_left"], 1e-6):
            problems.append(f"network {s['quarter']} unallocated {s['asset_deficit_left']} vs {r['asset_deficit_left']}")
        if s["jaccard_with_previous"] is not None and not close(s["jaccard_with_previous"], r["jaccard_with_previous"]):
            problems.append(f"network {s['quarter']} jaccard")
        if s["outdegree"] != r["outdegree"]:
            problems.append(f"network {s['quarter']} outdegree")
        for key in ("self_loops", "non_positive", "duplicates", "rows_over_target", "cols_over_target"):
            if s[key]:
                problems.append(f"network {s['quarter']} {key} = {s[key]}")
    share = [s["unallocated_share"] for s in mine]
    print(f"network: {len(mine)} quarters, edges {min(s['edges'] for s in mine)}-{max(s['edges'] for s in mine)}, "
          f"unallocated share {min(share):.4f}-{max(share):.4f}")
    print("PROBLEMS:", problems if problems else "none")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
