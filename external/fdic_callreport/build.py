"""Build the FDIC bank panel in the AI4Risk/interbank file layout.

Feature spec: features_amendment.txt (this directory; its sha256 and its tables are checked first).

    python build.py [--out DIR]  (reads raw/; writes datasets/, cert_map.csv, quarter_map.csv and build_report.json
                                  in DIR, default this directory; refuses to overwrite an existing datasets/)

No method is run here; the frozen loader and support sampler only read the files back.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import candidates as C
import min_density as md

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
AMENDMENT = HERE / "features_amendment.txt"
AMENDMENT_SHA256 = "3392a6db96b112ab965bc4a710f847a3cec4a1a9fb3544140cbb142e17044fb3"
FROZEN = HERE.parents[1] / "frozen" / "SOTA_v4_20260924"
REAL = [f"{y}Q{q}" for y in range(2007, 2015) for q in (1, 2, 3, 4)]      # k = 0..31
FIRST_FILE_K = 4                                                          # real 2008Q1 -> file 2016Q1
SELECT_K = range(4, 16)                                                   # real 2008Q1-2010Q4
SECONDARY_K = range(4, 8)                                                 # real 2008Q1-2008Q4
N_KEEP = 63
MISSING_MAX = 0.05
SPEARMAN_MAX = 0.95
CLIP = (0.005, 0.995)
NETWORK_SEED = 20260924
SIZE_TOL = 1e-6


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def file_quarter(k: int) -> str:
    """Real quarter REAL[k] shifted by eight years."""
    y, q = REAL[k].split("Q")
    return f"{int(y) + 8}Q{q}"


def wrap(items: list[str], indent: str = "   ", width: int = 118) -> str:
    """A field list wrapped as in the feature spec, so that it can be found there verbatim."""
    out, line = [], indent
    for i, it in enumerate(items):
        tok = it + (", " if i < len(items) - 1 else "")
        if len(line) + len(tok) > width:
            out.append(line.rstrip())
            line = indent
        line += tok
    out.append(line.rstrip())
    return "\n" + "\n".join(out)


def check_amendment(path: Path = AMENDMENT) -> None:
    """Stop unless the feature spec has the expected sha256 and contains every table candidates.py renders."""
    text = path.read_bytes()
    if hashlib.sha256(text).hexdigest() != AMENDMENT_SHA256:
        raise SystemExit("features_amendment.txt is missing or has another sha256")
    body = text.decode("utf-8")
    for name, block in (("candidates", C.render_candidates()), ("interbank", C.render_interbank()),
                        ("fixed", C.render_fixed()), ("flow fields", wrap(sorted(C.FLOW_FIELDS))),
                        ("fields", wrap(list(C.fields_needed())))):
        if block not in body:
            raise SystemExit(f"candidates.py no longer renders the {name} table of features_amendment.txt")


# ----------------------------------------------------------------------------------------------------------- load
def load_raw(raw: Path = RAW) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if manifest["fields"] != list(C.fields_needed()):
        raise SystemExit("raw/ was pulled with another field list")
    frames = []
    for name, page in sorted(manifest["pages"].items()):
        body = (raw / name).read_bytes()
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
    df["k"] = df["REPDTE"].map({d: k for k, d in enumerate(
        f"{y}{md_}" for y in range(2007, 2015) for md_ in ("0331", "0630", "0930", "1231"))})
    if df["k"].isna().any():
        raise SystemExit("a report date outside 2007Q1-2014Q4")
    df["k"] = df["k"].astype(int)
    df["CERT"] = df["CERT"].astype(np.int64)
    if df.duplicated(["CERT", "k"]).any():
        raise SystemExit("a CERT twice in one quarter")
    meta = {"pages": len(manifest["pages"]), "rows": int(len(df)), "bytes": int(manifest["total_bytes"]),
            "api_index": sorted({p["index"] for p in manifest["pages"].values()})}
    return df, meta


def to_arrays(df: pd.DataFrame, certs: np.ndarray) -> dict[str, np.ndarray]:
    """field -> (banks, 32) array for the given CERTs (NaN where null or absent)."""
    sub = df[df["CERT"].isin(certs)]
    out = {}
    for f in C.fields_needed():
        if f in ("CERT", "REPDTE"):
            continue
        wide = sub.pivot(index="CERT", columns="k", values=f).reindex(index=certs, columns=range(len(REAL)))
        out[f] = wide.to_numpy(dtype=np.float64)
    return out


# ----------------------------------------------------------------------------------------------- flow functions
def quarterly_flow(ytd: np.ndarray) -> np.ndarray:
    """Year-to-date to quarterly flows: Q1 flow = YTD Q1, Qk flow = YTD Qk - YTD Q(k-1)."""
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


def f4_terms(A: dict[str, np.ndarray], terms: C.Terms) -> np.ndarray:
    """F4 of a signed sum of year-to-date fields (the sum is de-cumulated as one item)."""
    return f4(total(A, terms))


def interbank(A: dict[str, np.ndarray], terms: C.Terms) -> np.ndarray:
    """Interbank total: a null term counts as 0; all-null gives 0; negative sums are clipped at 0."""
    stack = np.stack([sign * A[f] for sign, f in terms])
    return np.clip(np.nansum(stack, axis=0), 0.0, None)


# ---------------------------------------------------------------------------------------------------------- panel
def build_panel(df: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    steps = []
    certs = np.sort(df["CERT"].unique())
    steps.append({"step": "any financials row 2007Q1-2014Q4", "banks": int(len(certs))})
    counts = df.groupby("CERT")["k"].nunique()
    certs = np.array(sorted(counts[counts == len(REAL)].index))
    steps.append({"step": "a row in every quarter 2007Q1-2014Q4", "banks": int(len(certs))})
    tfr = df[df["FORMTFR"] == 1]["CERT"].unique()
    certs = certs[~np.isin(certs, tfr)]
    steps.append({"step": "never on the thrift form (FORMTFR = 1)", "banks": int(len(certs))})
    A = to_arrays(df, certs)
    ok = (A["ASSET"] > 0).all(axis=1) & (A["LNLSGR"] > 0).all(axis=1)
    certs = certs[ok]
    steps.append({"step": "ASSET > 0 and LNLSGR > 0 in every quarter", "banks": int(len(certs))})
    A = {f: v[ok] for f, v in A.items()}
    comps = label_components(A)
    finite = np.all([np.isfinite(c[:, FIRST_FILE_K:]).all(axis=1) for c in comps.values()], axis=0)
    certs = certs[finite]
    steps.append({"step": "c1-c4 finite in every quarter 2008Q1-2014Q4", "banks": int(len(certs))})
    for prev, cur in zip(steps, steps[1:]):
        cur["removed"] = prev["banks"] - cur["banks"]
    return certs, steps


# --------------------------------------------------------------------------------------------------------- labels
def primary_classes(comps: dict[str, np.ndarray], certs: np.ndarray) -> np.ndarray:
    """Per quarter: average-tie percentile ranks, their mean, quartiles with ties broken by CERT."""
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


def secondary_classes(comps: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Secondary label: 2008 pooled median/IQR standardisation, clip [-5, 5], fixed 2008 quartile cuts."""
    ks = list(SECONDARY_K)
    params = {}
    z = []
    for c in ("c1", "c2", "c3", "c4"):
        pooled = comps[c][:, ks].ravel()
        q25, med, q75 = np.quantile(pooled, [0.25, 0.5, 0.75])
        iqr = q75 - q25
        if not iqr > 0:
            raise SystemExit(f"{c}: zero IQR over 2008")
        params[c] = {"median": float(med), "iqr": float(iqr)}
        z.append(np.clip((comps[c] - med) / iqr, -5.0, 5.0))
    composite = np.mean(z, axis=0)
    cuts = np.quantile(composite[:, ks].ravel(), [0.25, 0.5, 0.75])
    params["cuts"] = [float(x) for x in cuts]
    classes = 1 + (composite[:, :, None] > cuts[None, None, :]).sum(axis=2)
    classes[:, :FIRST_FILE_K] = 0
    return classes.astype(np.int64), params


# ------------------------------------------------------------------------------------------------------- features
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    both = np.isfinite(x) & np.isfinite(y)
    if both.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[both]), rankdata(y[both])
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def select(values: dict[str, np.ndarray], fixed: dict[str, np.ndarray]) -> tuple[list[str], list[dict]]:
    """Missing-share and |Spearman| screen in candidate order, on the columns of real 2008Q1-2010Q4 only."""
    ks = list(SELECT_K)
    pooled = {name: v[:, ks].ravel() for name, v in {**fixed, **values}.items()}
    kept_all = list(fixed)
    kept: list[str] = []
    steps = []
    for cand in C.CANDIDATES:
        x = pooled[cand.cid]
        miss = float(np.mean(~np.isfinite(x)))
        row = {"candidate": cand.cid, "missing_share": miss}
        if miss > MISSING_MAX:
            row["decision"] = "dropped: missing"
            steps.append(row)
            continue
        best, with_ = 0.0, None
        for other in kept_all:
            rho = spearman(x, pooled[other])
            if np.isfinite(rho) and abs(rho) > abs(best):
                best, with_ = rho, other
        row.update({"max_abs_spearman": abs(best), "with": with_})
        if abs(best) >= SPEARMAN_MAX:
            row["decision"] = "dropped: redundant"
        else:
            row["decision"] = "kept"
            kept.append(cand.cid)
            kept_all.append(cand.cid)
        steps.append(row)
        if len(kept) == N_KEEP:
            break
    return kept, steps


def clip_and_fill(values: dict[str, np.ndarray], kept: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    """2008Q1-2010Q4 pooled clip bounds and medians; per-quarter median fill."""
    ks = list(SELECT_K)
    out, info = {}, {}
    for cid in kept:
        v = values[cid]
        pooled = v[:, ks].ravel()
        pooled = pooled[np.isfinite(pooled)]
        lo, hi = np.quantile(pooled, CLIP)
        clipped = np.where(np.isfinite(v), np.clip(v, lo, hi), np.nan)
        pooled_median = float(np.median(np.clip(pooled, lo, hi)))
        filled = clipped.copy()
        fills, all_missing = {}, []
        for k in range(FIRST_FILE_K, v.shape[1]):
            col = clipped[:, k]
            miss = ~np.isfinite(col)
            if miss.all():
                filled[:, k] = pooled_median
                all_missing.append(REAL[k])
            elif miss.any():
                filled[miss, k] = float(np.median(col[~miss]))
            if miss.any():
                fills[REAL[k]] = int(miss.sum())
        out[cid] = filled
        info[cid] = {"clip": [float(lo), float(hi)], "pooled_median": pooled_median, "filled_per_quarter": fills,
                     "quarters_all_missing": all_missing}
    return out, info


# -------------------------------------------------------------------------------------------------------- network
def build_network(ia: np.ndarray, il: np.ndarray) -> tuple[dict[int, dict], list[dict]]:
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
        stats.append({"quarter": REAL[k], "file": file_quarter(k), "edges": len(links),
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
        print(f"network {REAL[k]}: {len(links)} edges, {res.iterations} iterations, converged {res.converged}",
              flush=True)
        nets[k] = links
        warm, prev_edges = links, edges
    return nets, stats


# ---------------------------------------------------------------------------------------------------------- write
def write_datasets(out: Path, certs: np.ndarray, features: dict[str, np.ndarray], columns: list[str],
                   labels: dict[str, np.ndarray], nets: dict[int, dict]) -> None:
    n = len(certs)
    for name, classes in labels.items():
        (out / name / "nodes").mkdir(parents=True, exist_ok=False)
        (out / name / "edges").mkdir(parents=True, exist_ok=False)
        for k in range(FIRST_FILE_K, len(REAL)):
            frame = pd.DataFrame({c: features[c][:, k] for c in columns})
            nxt = classes[:, k + 1].astype(np.float64) if k + 1 < len(REAL) else np.full(n, np.nan)
            frame["rank_next_quarter"] = nxt
            frame["srisk_ratio"] = np.nan
            frame["srisk_value"] = np.nan
            frame.insert(0, "index", np.arange(n))
            frame.to_csv(out / name / "nodes" / f"{file_quarter(k)}.csv", index=False, lineterminator="\n")
            links = nets[k]
            edge_rows = sorted(links.items())
            edges = pd.DataFrame({"Sourceid": [i for (i, _), _ in edge_rows],
                                  "Targetid": [j for (_, j), _ in edge_rows],
                                  "Weights": [x for _, x in edge_rows]})
            edges.to_csv(out / name / "edges" / f"edge_{file_quarter(k)}.csv", index=False, lineterminator="\n")


def verify_with_frozen_loader(out: Path, n: int) -> dict:
    """The frozen loader reads every file quarter and the sampler draws the supports (no method is run)."""
    sys.path.insert(0, str(FROZEN))
    import core_episode_protocol as cep

    report = {}
    for name in ("primary", "secondary"):
        root = out / name
        per_q, supports = {}, {}
        for k in range(FIRST_FILE_K + 1, len(REAL)):
            q = file_quarter(k)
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
        short = sorted({k.split("/")[0] for k, v in supports.items() if min(v["per_class"]) < 100})
        report[name] = {"per_file_quarter": per_q, "supports": supports, "quarters_with_a_class_below_100": short}
    return report


def provenance() -> dict:
    import platform
    import scipy

    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "build.py", HERE / "candidates.py", HERE / "min_density.py")}
    return {"code_sha256": code, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "machine": platform.platform()}


def main(root: Path = HERE) -> dict:
    """Writes datasets/, cert_map.csv, quarter_map.csv and build_report.json under root (default: this directory;
    another root is for the determinism check, a second build compared file by file)."""
    check_amendment()
    out = root / "datasets"
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first")
    report: dict = {"amendment_sha256": AMENDMENT_SHA256, "started_utc": utc_now(), "provenance": provenance()}
    df, report["raw"] = load_raw()
    certs, report["panel_steps"] = build_panel(df)
    A = to_arrays(df, certs)
    n = len(certs)
    comps = label_components(A)
    primary = primary_classes(comps, certs)
    secondary, report["secondary_label"] = secondary_classes(comps)
    report["first_feature_statistic_utc"] = utc_now()
    values = {cand.cid: candidate_values(A, cand) for cand in C.CANDIDATES}
    ia = interbank(A, C.INTERBANK_ASSETS)
    il = interbank(A, C.INTERBANK_LIABILITIES)
    with np.errstate(divide="ignore"):
        fixed = {"c1_neg_leverage": comps["c1"], "c2_noncurrent_share": comps["c2"], "c3_nco_4q": comps["c3"],
                 "c4_neg_roa_4q": comps["c4"], "log_asset": np.log(A["ASSET"]),
                 "log1p_interbank_assets": np.log1p(ia), "log1p_interbank_liabilities": np.log1p(il)}
    kept, report["selection"] = select(values, fixed)
    if len(kept) < N_KEEP:
        report["stopped"] = f"only {len(kept)} candidates kept (< {N_KEEP}); nothing written"
        (root / "build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        raise SystemExit(report["stopped"])
    finished, report["clip_and_fill"] = clip_and_fill(values, kept)
    columns = [name for name, _ in C.FIXED] + kept
    features = {**fixed, **finished}
    for c in columns:
        if not np.isfinite(features[c][:, FIRST_FILE_K:]).all():
            raise SystemExit(f"{c}: a non-finite value in a written quarter")
    report["first_network_statistic_utc"] = utc_now()
    nets, report["network"] = build_network(ia, il)
    write_datasets(out, certs, features, columns, {"primary": primary, "secondary": secondary}, nets)
    pd.DataFrame({"index": np.arange(n), "CERT": certs}).to_csv(root / "cert_map.csv", index=False,
                                                                 lineterminator="\n")
    pd.DataFrame({"file_quarter": [file_quarter(k) for k in range(FIRST_FILE_K, len(REAL))],
                  "real_quarter": REAL[FIRST_FILE_K:]}).to_csv(root / "quarter_map.csv", index=False,
                                                               lineterminator="\n")
    report["columns"] = columns
    report["labels"] = {}
    for name, classes in (("primary", primary), ("secondary", secondary)):
        per_q = {}
        for k in range(FIRST_FILE_K, len(REAL)):
            row = {"class_counts": np.bincount(classes[:, k], minlength=5)[1:].tolist()}
            if k > FIRST_FILE_K:
                row["same_as_previous_quarter"] = float((classes[:, k] == classes[:, k - 1]).mean())
            per_q[REAL[k]] = row
        below = sorted(q for q, r in per_q.items() if min(r["class_counts"]) < 200)
        report["labels"][name] = {"per_real_quarter": per_q, "quarters_with_a_class_below_200": below}
    report["frozen_loader"] = verify_with_frozen_loader(out, n)
    report["files_sha256"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(list(out.rglob("*.csv")) + [root / "cert_map.csv",
                                                                           root / "quarter_map.csv"])}
    report["finished_utc"] = utc_now()
    (root / "build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE, help="directory for the outputs (default: this one)")
    result = main(parser.parse_args().out.resolve())
    print("panel:", [(s["step"], s["banks"]) for s in result["panel_steps"]])
    print("kept:", len(result["columns"]) - 7, "candidates")
