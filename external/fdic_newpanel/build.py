"""Build the second FDIC test panel (real 2012Q1-2018Q4) with the first panel's frozen rules.

    python build.py [--out DIR] [--window second|first] [--raw DIR] [--no-network]

Real quarters are written four years later (real 2012Q1 -> file 2016Q1); 2011 only feeds the rolling flows.
Panel filters, flow rules and label definitions are those of fdic_callreport/build.py. Nothing is re-estimated:
the 70 columns, the 2008-2010 clip bounds and fill medians and the secondary-label parameters are read from the
first panel's build_report.json (its sha256 is checked). Label summaries go only to sealed/label_report.json.

--window first rebuilds the first panel from its raw pages with the same code; the node files must equal the
first panel's (the check that the frozen parameters are applied exactly as before).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import candidates as C
import min_density as md

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
FIRST_PANEL = WORKSPACE / "external" / "fdic_callreport"
FIRST_REPORT = FIRST_PANEL / "build_report.json"
FIRST_REPORT_SHA256 = "c4e06620584c7b969c7f32dafd2071887311abf51ece8054608c9140cd329f6c"
AMENDMENT = HERE / "features_amendment.txt"
AMENDMENT_SHA256 = "3392a6db96b112ab965bc4a710f847a3cec4a1a9fb3544140cbb142e17044fb3"
FROZEN = WORKSPACE / "frozen" / "SOTA_v4_20260924"
FIRST_FILE_K = 4
NETWORK_SEED = 20260924
SIZE_TOL = 1e-6


@dataclass(frozen=True)
class Window:
    first_year: int     # the rolling-flow year; files start one year later
    shift: int          # file year = real year + shift
    raw: Path

    @property
    def real(self) -> list[str]:
        return [f"{y}Q{q}" for y in range(self.first_year, self.first_year + 8) for q in (1, 2, 3, 4)]

    @property
    def report_dates(self) -> list[str]:
        return [f"{y}{md_}" for y in range(self.first_year, self.first_year + 8)
                for md_ in ("0331", "0630", "0930", "1231")]

    def file_quarter(self, k: int) -> str:
        y, q = self.real[k].split("Q")
        return f"{int(y) + self.shift}Q{q}"


SECOND = Window(2011, 4, HERE / "raw")
FIRST = Window(2007, 8, FIRST_PANEL / "raw")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_parameters() -> dict:
    """Columns, clip bounds, fill medians and secondary-label parameters of the first panel."""
    if sha256(FIRST_REPORT) != FIRST_REPORT_SHA256:
        raise SystemExit("the first panel's build_report.json is missing or changed")
    if sha256(AMENDMENT) != AMENDMENT_SHA256:
        raise SystemExit("features_amendment.txt is missing or not the registered one")
    report = json.loads(FIRST_REPORT.read_text(encoding="utf-8"))
    columns = report["columns"]
    fixed = [name for name, _ in C.FIXED]
    kept = columns[len(fixed):]
    if columns[:len(fixed)] != fixed or len(columns) != 70 or list(report["clip_and_fill"]) != kept:
        raise SystemExit("unexpected column list in the first panel's report")
    known = {cand.cid for cand in C.CANDIDATES}
    if not set(kept) <= known:
        raise SystemExit("a kept column is not a registered candidate")
    clip = {cid: (float(v["clip"][0]), float(v["clip"][1]), float(v["pooled_median"]))
            for cid, v in report["clip_and_fill"].items()}
    return {"columns": columns, "kept": kept, "clip": clip, "secondary": report["secondary_label"]}


# ----------------------------------------------------------------------------------------------------------- load
def load_raw(window: Window) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((window.raw / "manifest.json").read_text(encoding="utf-8"))
    if manifest["fields"] != list(C.fields_needed()):
        raise SystemExit("raw/ was pulled with another field list")
    frames = []
    for name, page in sorted(manifest["pages"].items()):
        body = (window.raw / name).read_bytes()
        if hashlib.sha256(body).hexdigest() != page["sha256"]:
            raise SystemExit(f"{name} differs from the manifest")
        rows = [r["data"] for r in json.loads(body)["data"]]
        frames.append(pd.DataFrame.from_records(rows))
    df = pd.concat(frames, ignore_index=True)
    fields = list(C.fields_needed())
    for f in fields:
        if f not in df.columns:
            df[f] = np.nan
    df = df[fields].copy()
    df["REPDTE"] = df["REPDTE"].astype(str)
    for f in fields:
        if f == "REPDTE":
            continue
        numeric = pd.to_numeric(df[f], errors="coerce")
        bad = numeric.isna() & df[f].notna()
        if bad.any():
            raise SystemExit(f"{f}: {int(bad.sum())} non-numeric values")
        df[f] = numeric.astype(np.float64)
    df = df.copy()
    df["k"] = df["REPDTE"].map({d: k for k, d in enumerate(window.report_dates)})
    if df["k"].isna().any():
        raise SystemExit(f"a report date outside {window.real[0]}-{window.real[-1]}")
    df["k"] = df["k"].astype(int)
    df["CERT"] = df["CERT"].astype(np.int64)
    if df.duplicated(["CERT", "k"]).any():
        raise SystemExit("a CERT twice in one quarter")
    meta = {"pages": len(manifest["pages"]), "rows": int(len(df)), "bytes": int(manifest["total_bytes"]),
            "api_index": sorted({p["index"] for p in manifest["pages"].values()})}
    return df, meta


def to_arrays(df: pd.DataFrame, certs: np.ndarray, quarters: int) -> dict[str, np.ndarray]:
    """field -> (banks, quarters) array for the given CERTs (NaN where null or absent)."""
    sub = df[df["CERT"].isin(certs)]
    out = {}
    for f in C.fields_needed():
        if f in ("CERT", "REPDTE"):
            continue
        wide = sub.pivot(index="CERT", columns="k", values=f).reindex(index=certs, columns=range(quarters))
        out[f] = wide.to_numpy(dtype=np.float64)
    return out


# ----------------------------------------------------------------------------------------------- flow operators
def quarterly_flow(ytd: np.ndarray) -> np.ndarray:
    """Q1 flow = YTD Q1, Qk flow = YTD Qk - YTD Q(k-1)."""
    out = ytd.copy()
    for k in range(1, ytd.shape[1]):
        if k % 4 != 0:
            out[:, k] = ytd[:, k] - ytd[:, k - 1]
    return out


def f4(ytd: np.ndarray) -> np.ndarray:
    q = quarterly_flow(ytd)
    out = np.full_like(q, np.nan)
    for k in range(3, q.shape[1]):
        out[:, k] = q[:, k - 3:k + 1].sum(axis=1)                 # NaN if any of the four is missing
    return out


def a4(stock: np.ndarray) -> np.ndarray:
    out = np.full_like(stock, np.nan)
    for k in range(3, stock.shape[1]):
        out[:, k] = stock[:, k - 3:k + 1].mean(axis=1)
    return out


def total(arrays: dict[str, np.ndarray], terms: C.Terms) -> np.ndarray:
    """A signed sum of fields; missing when any term is missing."""
    out = np.zeros_like(next(iter(arrays.values())))
    for sign, f in terms:
        out = out + sign * arrays[f]
    return out


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def label_components(A: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"c1": -A["RBC1AAJ"],
            "c2": safe_div(A["NCLNLS"], A["LNLSGR"]),
            "c3": safe_div(f4(A["NTLNLS"]), a4(A["LNLSGR"])),
            "c4": -safe_div(f4(A["NETINC"]), a4(A["ASSET"]))}


def f4_terms(A: dict[str, np.ndarray], terms: C.Terms) -> np.ndarray:
    """F4 of a signed sum of year-to-date fields (the sum is de-cumulated as one item)."""
    return f4(total(A, terms))


def candidate_values(A: dict[str, np.ndarray], cand: C.Candidate) -> np.ndarray:
    num = total(A, cand.num) if cand.kind != "flow_ratio" and cand.kind != "flow_share" else None
    if cand.kind == "ratio":
        return safe_div(num, total(A, cand.den))
    if cand.kind == "flow_ratio":
        return safe_div(f4_terms(A, cand.num), a4(total(A, cand.den)))
    if cand.kind == "flow_share":
        return safe_div(f4_terms(A, cand.num), f4_terms(A, cand.den))
    if cand.kind == "growth":
        out = np.full_like(num, np.nan)
        base = num[:, :-4]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, 4:] = np.where(base > 0, num[:, 4:] / base - 1.0, np.nan)
        return out
    if cand.kind == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(num > 0, np.log(np.where(num > 0, num, 1.0)), np.nan)
    if cand.kind == "log_ratio":
        r = safe_div(num, total(A, cand.den))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r > 0, np.log(np.where(r > 0, r, 1.0)), np.nan)
    if cand.kind == "reported":
        return num
    raise ValueError(cand.kind)


def interbank(A: dict[str, np.ndarray], terms: C.Terms) -> np.ndarray:
    """A null term counts as 0; all-null gives 0; negative sums are clipped at 0."""
    stack = np.stack([sign * A[f] for sign, f in terms])
    return np.clip(np.nansum(stack, axis=0), 0.0, None)


# ---------------------------------------------------------------------------------------------------------- panel
def build_panel(df: pd.DataFrame, window: Window) -> tuple[np.ndarray, list[dict]]:
    span = f"{window.real[0]}-{window.real[-1]}"
    quarters = len(window.real)
    steps = []
    certs = np.sort(df["CERT"].unique())
    steps.append({"step": f"any financials row {span}", "banks": int(len(certs))})
    counts = df.groupby("CERT")["k"].nunique()
    certs = np.array(sorted(counts[counts == quarters].index))
    steps.append({"step": f"a row in every quarter {span}", "banks": int(len(certs))})
    tfr = df[df["FORMTFR"] == 1]["CERT"].unique()
    certs = certs[~np.isin(certs, tfr)]
    steps.append({"step": "never on the thrift form (FORMTFR = 1)", "banks": int(len(certs))})
    A = to_arrays(df, certs, quarters)
    ok = (A["ASSET"] > 0).all(axis=1) & (A["LNLSGR"] > 0).all(axis=1)
    certs = certs[ok]
    steps.append({"step": "ASSET > 0 and LNLSGR > 0 in every quarter", "banks": int(len(certs))})
    A = {f: v[ok] for f, v in A.items()}
    comps = label_components(A)
    finite = np.all([np.isfinite(c[:, FIRST_FILE_K:]).all(axis=1) for c in comps.values()], axis=0)
    certs = certs[finite]
    steps.append({"step": f"c1-c4 finite in every quarter {window.real[FIRST_FILE_K]}-{window.real[-1]}",
                  "banks": int(len(certs))})
    for prev, cur in zip(steps, steps[1:]):
        cur["removed"] = prev["banks"] - cur["banks"]
    return certs, steps


# --------------------------------------------------------------------------------------------------------- labels
def primary_classes(comps: dict[str, np.ndarray], certs: np.ndarray) -> np.ndarray:
    """Per quarter, average-tie percentile ranks, their mean, quartiles with ties broken by CERT."""
    n, nq = comps["c1"].shape
    out = np.zeros((n, nq), dtype=np.int64)
    for k in range(FIRST_FILE_K, nq):
        ranks = np.stack([rankdata(comps[c][:, k], method="average") / n for c in ("c1", "c2", "c3", "c4")])
        composite = ranks.mean(axis=0)
        order = np.lexsort((certs, composite))                  # composite first, then CERT
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n)
        out[:, k] = 1 + (pos * 4) // n
    return out


def secondary_classes(comps: dict[str, np.ndarray], params: dict) -> np.ndarray:
    """First-panel 2008 median/IQR standardisation, clip [-5, 5], fixed 2008 quartile cuts."""
    z = [np.clip((comps[c] - params[c]["median"]) / params[c]["iqr"], -5.0, 5.0) for c in ("c1", "c2", "c3", "c4")]
    composite = np.mean(z, axis=0)
    cuts = np.asarray(params["cuts"], dtype=np.float64)
    classes = 1 + (composite[:, :, None] > cuts[None, None, :]).sum(axis=2)
    classes[:, :FIRST_FILE_K] = 0
    return classes.astype(np.int64)


# ------------------------------------------------------------------------------------------------------- features
def clip_and_fill(values: dict[str, np.ndarray], kept: list[str], window: Window,
                  clip: dict[str, tuple[float, float, float]]) -> tuple[dict[str, np.ndarray], dict]:
    """First-panel clip bounds; per-quarter median fill; the first panel's pooled median if a quarter is empty."""
    out, info = {}, {}
    for cid in kept:
        v = values[cid]
        lo, hi, pooled_median = clip[cid]
        clipped = np.where(np.isfinite(v), np.clip(v, lo, hi), np.nan)
        filled = clipped.copy()
        fills, all_missing = {}, []
        for k in range(FIRST_FILE_K, v.shape[1]):
            col = clipped[:, k]
            miss = ~np.isfinite(col)
            if miss.all():
                filled[:, k] = pooled_median
                all_missing.append(window.real[k])
            elif miss.any():
                filled[miss, k] = float(np.median(col[~miss]))
            if miss.any():
                fills[window.real[k]] = int(miss.sum())
        out[cid] = filled
        info[cid] = {"clip": [lo, hi], "pooled_median": pooled_median, "filled_per_quarter": fills,
                     "quarters_all_missing": all_missing}
    return out, info


# -------------------------------------------------------------------------------------------------------- network
def build_network(ia: np.ndarray, il: np.ndarray, window: Window) -> tuple[dict[int, dict], list[dict]]:
    nets, stats = {}, []
    warm = None
    prev_edges: set | None = None
    n = ia.shape[0]
    for k in range(FIRST_FILE_K, ia.shape[1]):
        a = ia[:, k]
        l = md.equalise(a, il[:, k])
        t0 = time.time()
        res = md.estimate(a, l, seed=NETWORK_SEED + k, warm=warm)
        links = res.links
        rows, cols = np.zeros(n), np.zeros(n)
        for (i, j), x in links.items():
            rows[i] += x
            cols[j] += x
        has_a, has_l = a > 0, l > 0
        row_met = np.abs(rows - a) <= SIZE_TOL * np.maximum(a, 1.0)
        col_met = np.abs(cols - l) <= SIZE_TOL * np.maximum(l, 1.0)
        outdeg = np.bincount([i for i, _ in links], minlength=n)
        edges = set(links)
        jac = (len(edges & prev_edges) / len(edges | prev_edges)) if prev_edges is not None and edges | prev_edges \
            else None
        stats.append({"quarter": window.real[k], "file": window.file_quarter(k), "edges": len(links),
                      "density": len(links) / (n * (n - 1)), "iterations": res.iterations, "accepted": res.accepted,
                      "removals": res.removals, "warm_links_kept": res.warm_links_kept, "converged": res.converged,
                      "asset_deficit_left": res.asset_deficit, "liability_deficit_left": res.liability_deficit,
                      "banks_with_assets": int(has_a.sum()), "banks_with_liabilities": int(has_l.sum()),
                      "row_sum_met_share": float(row_met[has_a].mean()) if has_a.any() else None,
                      "col_sum_met_share": float(col_met[has_l].mean()) if has_l.any() else None,
                      "outdegree": {"mean": float(outdeg.mean()), "max": int(outdeg.max()),
                                    "share_zero": float((outdeg == 0).mean()),
                                    "q50_q90_q99": [float(x) for x in np.quantile(outdeg, [0.5, 0.9, 0.99])]},
                      "jaccard_with_previous": jac, "liability_scale": float(a.sum() / il[:, k].sum())
                      if il[:, k].sum() > 0 else None, "seconds": round(time.time() - t0, 1)})
        print(f"network {window.real[k]}: {len(links)} edges, {res.iterations} iterations, converged {res.converged}",
              flush=True)
        nets[k] = links
        warm, prev_edges = links, edges
    return nets, stats


# ---------------------------------------------------------------------------------------------------------- write
def write_datasets(out: Path, certs: np.ndarray, features: dict[str, np.ndarray], columns: list[str],
                   labels: dict[str, np.ndarray], nets: dict[int, dict] | None, window: Window) -> None:
    n = len(certs)
    quarters = len(window.real)
    for name, classes in labels.items():
        (out / name / "nodes").mkdir(parents=True, exist_ok=False)
        if nets is not None:
            (out / name / "edges").mkdir(parents=True, exist_ok=False)
        for k in range(FIRST_FILE_K, quarters):
            frame = pd.DataFrame({c: features[c][:, k] for c in columns})
            nxt = classes[:, k + 1].astype(np.float64) if k + 1 < quarters else np.full(n, np.nan)
            frame["rank_next_quarter"] = nxt
            frame["srisk_ratio"] = np.nan
            frame["srisk_value"] = np.nan
            frame.insert(0, "index", np.arange(n))
            frame.to_csv(out / name / "nodes" / f"{window.file_quarter(k)}.csv", index=False, lineterminator="\n")
            if nets is None:
                continue
            edge_rows = sorted(nets[k].items())
            edges = pd.DataFrame({"Sourceid": [i for (i, _), _ in edge_rows],
                                  "Targetid": [j for (_, j), _ in edge_rows],
                                  "Weights": [x for _, x in edge_rows]})
            edges.to_csv(out / name / "edges" / f"edge_{window.file_quarter(k)}.csv", index=False,
                         lineterminator="\n")


def verify_with_frozen_loader(out: Path, n: int, window: Window) -> tuple[dict, dict]:
    """(label-free shape check, sealed per-class counts): the frozen loader reads every file quarter and the sampler
    draws the supports of the test years (no method is run)."""
    sys.path.insert(0, str(FROZEN))
    import core_episode_protocol as cep

    shapes, sealed = {}, {}
    for name in ("primary", "secondary"):
        root = out / name
        per_q, supports = {}, {}
        for k in range(FIRST_FILE_K + 1, len(window.real)):
            q = window.file_quarter(k)
            loaded = cep.load_quarter(root, q)
            if loaded["x"].shape != (n, 70) or not np.array_equal(loaded["ids"], np.arange(n)):
                raise SystemExit(f"{name} {q}: loader read ids/shape {loaded['x'].shape}")
            per_q[q] = {"class_counts": np.bincount(loaded["y"], minlength=4).tolist()}
        for year in (2019, 2020, 2021, 2022):
            for qq in (1, 2, 3, 4):
                for seed in (43, 44, 45):
                    ep = cep.make_episode(root, f"{year}Q{qq}", seed, history=0)
                    ys = np.asarray(ep["target"]["y"])[np.asarray(ep["support"])]
                    supports[f"{year}Q{qq}/{seed}"] = {"support": int(len(ep["support"])),
                                                       "query": int(len(ep["query"])),
                                                       "per_class": np.bincount(ys, minlength=4).tolist()}
        shapes[name] = {"file_quarters_read": len(per_q), "episodes_drawn": len(supports), "x_shape": [n, 70]}
        short = sorted({k.split("/")[0] for k, v in supports.items() if min(v["per_class"]) < 100})
        sealed[name] = {"per_file_quarter": per_q, "supports": supports, "quarters_with_a_class_below_100": short}
    return shapes, sealed


def provenance() -> dict:
    import platform
    import scipy

    code = {p.name: sha256(p) for p in (HERE / "build.py", HERE / "candidates.py", HERE / "min_density.py")}
    return {"code_sha256": code, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "machine": platform.platform()}


def main(root: Path, window: Window = SECOND, network: bool = True) -> dict:
    """Writes datasets/, cert_map.csv, quarter_map.csv, build_report.json and sealed/label_report.json under root."""
    frozen = frozen_parameters()
    out = root / "datasets"
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first")
    report: dict = {"window": {"real": [window.real[0], window.real[-1]], "shift_years": window.shift},
                    "first_panel_report_sha256": FIRST_REPORT_SHA256, "amendment_sha256": AMENDMENT_SHA256,
                    "started_utc": utc_now(), "provenance": provenance()}
    df, report["raw"] = load_raw(window)
    certs, report["panel_steps"] = build_panel(df, window)
    A = to_arrays(df, certs, len(window.real))
    n = len(certs)
    comps = label_components(A)
    primary = primary_classes(comps, certs)
    secondary = secondary_classes(comps, frozen["secondary"])
    report["secondary_label"] = frozen["secondary"]
    values = {cand.cid: candidate_values(A, cand) for cand in C.CANDIDATES if cand.cid in frozen["kept"]}
    ia = interbank(A, C.INTERBANK_ASSETS)
    il = interbank(A, C.INTERBANK_LIABILITIES)
    with np.errstate(divide="ignore"):
        fixed = {"c1_neg_leverage": comps["c1"], "c2_noncurrent_share": comps["c2"], "c3_nco_4q": comps["c3"],
                 "c4_neg_roa_4q": comps["c4"], "log_asset": np.log(A["ASSET"]),
                 "log1p_interbank_assets": np.log1p(ia), "log1p_interbank_liabilities": np.log1p(il)}
    finished, report["clip_and_fill"] = clip_and_fill(values, frozen["kept"], window, frozen["clip"])
    columns = frozen["columns"]
    features = {**fixed, **finished}
    for c in columns:
        if not np.isfinite(features[c][:, FIRST_FILE_K:]).all():
            raise SystemExit(f"{c}: a non-finite value in a written quarter")
    nets = None
    if network:
        report["first_network_statistic_utc"] = utc_now()
        nets, report["network"] = build_network(ia, il, window)
    write_datasets(out, certs, features, columns, {"primary": primary, "secondary": secondary}, nets, window)
    pd.DataFrame({"index": np.arange(n), "CERT": certs}).to_csv(root / "cert_map.csv", index=False,
                                                                 lineterminator="\n")
    pd.DataFrame({"file_quarter": [window.file_quarter(k) for k in range(FIRST_FILE_K, len(window.real))],
                  "real_quarter": window.real[FIRST_FILE_K:]}).to_csv(root / "quarter_map.csv", index=False,
                                                                      lineterminator="\n")
    report["columns"] = columns
    sealed: dict = {"labels": {}}
    for name, classes in (("primary", primary), ("secondary", secondary)):
        per_q = {}
        for k in range(FIRST_FILE_K, len(window.real)):
            row = {"class_counts": np.bincount(classes[:, k], minlength=5)[1:].tolist()}
            if k > FIRST_FILE_K:
                row["same_as_previous_quarter"] = float((classes[:, k] == classes[:, k - 1]).mean())
            per_q[window.real[k]] = row
        below = sorted(q for q, r in per_q.items() if min(r["class_counts"]) < 200)
        sealed["labels"][name] = {"per_real_quarter": per_q, "quarters_with_a_class_below_200": below}
    if nets is not None:                                     # the frozen loader also reads the edge files
        report["frozen_loader"], sealed["frozen_loader"] = verify_with_frozen_loader(out, n, window)
    report["files_sha256"] = {p.relative_to(root).as_posix(): sha256(p)
                              for p in sorted(list(out.rglob("*.csv")) + [root / "cert_map.csv",
                                                                           root / "quarter_map.csv"])}
    report["finished_utc"] = utc_now()
    (root / "sealed").mkdir(exist_ok=True)
    (root / "sealed" / "label_report.json").write_text(json.dumps(sealed, indent=1), encoding="utf-8",
                                                        newline="\n")
    report["sealed_label_report_sha256"] = sha256(root / "sealed" / "label_report.json")
    (root / "build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE, help="directory for the outputs (default: this one)")
    parser.add_argument("--window", choices=("second", "first"), default="second")
    parser.add_argument("--raw", type=Path, help="raw pages (default: raw/ of the chosen window)")
    parser.add_argument("--no-network", action="store_true")
    args = parser.parse_args()
    chosen = SECOND if args.window == "second" else FIRST
    if args.raw is not None:
        chosen = Window(chosen.first_year, chosen.shift, args.raw.resolve())
    result = main(args.out.resolve(), chosen, network=not args.no_network)
    print("panel:", [(s["step"], s["banks"]) for s in result["panel_steps"]])
