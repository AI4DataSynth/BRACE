"""Frozen SOTA v4 runner: SL+PT+D (vehicle19's arm abl-F1), with every arm of v1-v3 and the fallback SL+P+D.

    python frozen/SOTA_v4_20260924/sota_v4_frozen.py --data-dir upstream/interbank/datasets \\
        --tgar frozen/SOTA_v4_20260924/inputs/tgar_last_logp.npz --year 2021 --output-dir runs/sota_v4 \\
        --check-v16 frozen/SOTA_v4_20260924/selection/vehicle16_full.json \\
        --check-v18 frozen/SOTA_v4_20260924/selection/vehicle18.json \\
        --check-v19 frozen/SOTA_v4_20260924/selection/vehicle19_ablation_s1234_2021.json \\
        --check-v20 frozen/SOTA_v4_20260924/selection/vehicle20_s1234_2021.json

The seven method modules in PINNED are hash-checked before import, and the TGAR input (the TGAR protocol runs' last
snapshots, written by inputs/export_last_logp.py) must share the frames' bank order. Every check compares Macro-F1,
accuracy and the prediction hash to the last bit:
  --check-v16  every v1 arm against vehicle16's record;
  --check-v18  SL+PT, SL+PT+I2b and SL+PT+I2b-D against vehicle18's;
  --check-v19  every arm but the fallback against vehicle19's ablation record of the year, SL+PT+D against its
               abl-F1; the record's sha256 must be the year's in VEHICLE19_RECORDS (checked before the year runs);
  --check-v20  every arm against vehicle20's seed-base-1234 record of the year, SL+PT+D against its abl-F1 and
               SL+P+D against its v4-abl-T; the record's sha256 must be the year's in VEHICLE20_RECORDS.
Years from 2024 on are refused, and no data file after the evaluation year is read, not even to hash it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PINNED = {
    "mainline_m1.py": "8080d40d0cce5e31c88bfbe125f1f6a582374f229fe3b48c02bfb93440567c2e",
    "core_episode_protocol.py": "5b834079c765cbbab5e49e86a822734973a1045b03ae8603c0ce6ba82de34913",
    "decoding.py": "31f4033c651e557aa605594f83eab2fb81bdcb1379a1e0c1ea0bae70c641eabb",
    "sota_method.py": "6f529c5d7088acbdd7aecf7dd7762100d9f9e009ae5f17249580b20c0cc79da0",
    "sota_v2_method.py": "d919096409207de2edd428d47d353ac83e995187bac2c5f95b6c2343abc7e675",
    "sota_v3_method.py": "ace5440d3c5987bffae2f38eaf3ee3728a4108a520c26a811d5b11ba6edc7d2e",
    "sota_v4_method.py": "eeacdb63ba955a3d35c682d590b4e28b3bcdcd21602e6b9d67c828704574d704",
}
"""sha256 of the method modules; the first six are shared with SOTA v3."""
FROZEN = {"variant": "lag", "window": "last3", "main": "SL+PT+D", "tgar_epoch": 2000, "pseudo_count": 100.0}
VEHICLE19_RECORDS = {
    2019: "e910914ad393a8f8e78efd27536eaf21c54b8d906b316a1cc2c708c20c99cba9",
    2020: "a50a0089a71390c2f02f62324459dc56b96c07bdffdcdbff454b61548df15a16",
    2021: "3b9ab15efbc5f3355e6b796a113612a3d2b52c9e8f2b180dda6f4428266c8b37",
    2022: "0c6dd99138c954481919cb9b52d04ba97e03705173cb5dc889956c3b53fdfe4a",
}
"""sha256 of vehicle19's ablation records, one per year: --check-v19 accepts only these."""
V19_NAMES = {"SL+PT+D": "abl-F1"}
"""v4 arm -> vehicle19's name for it."""
VEHICLE20_RECORDS = {
    2019: "9f69a4cbaf3f7bc932269351edd5f63ce97d802224b905a46b96704a8b4e03fd",
    2020: "c4ab8562d804e1a1625a0f4c4e586849335d63e8036d9d942776e962a10a65dc",
    2021: "f8ffcf805077f9bd1591f1ca3d9c401ccb297e7374fb7ab6b7d015435a0ce90d",
    2022: "9e7f6fe76b6d0efec34c3faa168f34aed8b1b55a9e54f53e1e3cbb2da9637093",
}
"""sha256 of vehicle20's seed-base-1234 records, one per year: --check-v20 accepts only these."""
V20_NAMES = {"SL+PT+D": "abl-F1", "SL+P+D": "v4-abl-T"}
"""v4 arm -> vehicle20's name for it."""
RESERVED_YEAR = 2024                      # 2023 is the last year run
YEARS = (2019, 2020, 2021, 2022, 2023)
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
QUARTER = re.compile(r"(\d{4}Q[1-4])")
FIELDS = ("mf1", "acc", "pred_sha256")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_year(year: int) -> None:
    if year >= RESERVED_YEAR:
        raise SystemExit(f"{year} is reserved: the frozen runner does not run it")
    if year not in YEARS:
        raise SystemExit(f"--year must be one of {YEARS}")


def frozen_modules(where: Path = HERE):
    """mainline_m1 and sota_v4_method imported from the frozen copies, after every pinned hash is checked."""
    for name, digest in PINNED.items():
        got = sha256_file(where / name)
        if got != digest:
            raise SystemExit(f"{name} is not the frozen copy (sha256 {got})")
    sys.path.insert(0, str(where))
    import core_episode_protocol
    import decoding
    import mainline_m1
    import sota_method
    import sota_v2_method
    import sota_v3_method
    import sota_v4_method
    for module in (mainline_m1, core_episode_protocol, decoding, sota_method, sota_v2_method, sota_v3_method,
                   sota_v4_method):
        if Path(module.__file__).resolve().parent != where:
            raise SystemExit(f"{module.__name__} came from {module.__file__}, not from the frozen copy")
    if sota_v4_method.PSEUDO_COUNT != FROZEN["pseudo_count"]:
        raise SystemExit("the MAP-EM pseudo-count is not the frozen one")
    if sota_v4_method.MAIN != FROZEN["main"]:
        raise SystemExit("the main arm is not the frozen one")
    return mainline_m1, sota_v4_method


def load_tgar(path: Path, ids: np.ndarray, year: int) -> tuple[dict[tuple[str, int], np.ndarray], dict]:
    """The TGAR last-snapshot export, checked against its manifest and the frames' bank order. Only the arrays
    of target quarters up to {year}Q4 are loaded."""
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    digest = sha256_file(path)
    if digest != manifest["output_sha256"] or manifest["epoch"] != FROZEN["tgar_epoch"]:
        raise SystemExit("the TGAR export is not the one its manifest names")
    arrays = {}
    with np.load(path) as z:
        if not np.array_equal(z["ids"].astype(np.int64), np.asarray(ids).astype(np.int64)):
            raise SystemExit("the TGAR export's bank order differs from the frames")
        for key in z.files:
            if key.startswith("logp__"):
                _, t, seed = key.split("__")
                if t > f"{year}Q4":
                    continue
                a = z[key]
                if a.shape != (len(ids), 4) or a.dtype != np.float32:
                    raise SystemExit(f"TGAR array {key}: shape {a.shape}, dtype {a.dtype}")
                arrays[(t, int(seed))] = a
    return arrays, {"path": str(path), "sha256": digest, "manifest_sha256": sha256_file(path.with_suffix(".json")),
                    "arrays": len(arrays)}


def data_files(data_dir: Path, year: int) -> dict[str, str]:
    """sha256 of every data file the run may open: files named after a quarter up to {year}Q4,
    plus files named after no quarter. Later files are not read at all."""
    last = f"{year}Q4"
    out = {}
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        found = QUARTER.search(path.name)
        if found and found.group(1) > last:
            continue
        out[path.relative_to(data_dir).as_posix()] = sha256_file(path)
    return out


def check(cells: list[dict], year: int, record: Path, arms: tuple[str, ...],
          renamed: dict[str, str] | None = None) -> dict:
    """Every cell must equal the record on every named arm and field, to the bit. `renamed` maps an arm here to
    the record's name for it."""
    renamed = renamed or {}
    ref = {(c["quarter"], c["model_seed"], c["support_seed"]): c["arms"]
           for c in json.loads(record.read_text(encoding="utf-8"))["cells"] if c["year"] == year}
    if not ref:
        return {"checked": 0, "note": f"the record has no {year} cells"}
    ours = {(c["quarter"], c["model_seed"], c["support_seed"]): c["arms"] for c in cells}
    if set(ref) != set(ours):
        raise RuntimeError(f"{year}: the cells here and in the record differ: {sorted(set(ours) ^ set(ref))[:5]}")
    for key, got in ours.items():
        for arm in arms:
            theirs = renamed.get(arm, arm)
            for field in FIELDS:
                if got[arm][field] != ref[key][theirs][field]:
                    raise RuntimeError(f"{year} {key} {arm}.{field}: {got[arm][field]!r} here, "
                                       f"{ref[key][theirs][field]!r} in the record ({theirs})")
    return {"checked": len(ours), "arms": list(arms), "fields": list(FIELDS), "renamed": renamed,
            "record_sha256": sha256_file(record)}


def verify_records(year: int, v19: Path | None, v20: Path | None) -> None:
    """The vehicle19 / vehicle20 records given must be the year's pinned ones; checked before the year runs."""
    for name, path, digests in (("vehicle19", v19, VEHICLE19_RECORDS), ("vehicle20", v20, VEHICLE20_RECORDS)):
        if path is not None and sha256_file(path) != digests[year]:
            raise SystemExit(f"{path} is not {name}'s {year} record (sha256 {sha256_file(path)})")


def acceptance(cells: list[dict], year: int, method, v16: Path | None, v18: Path | None, v19: Path | None,
               v20: Path | None) -> dict[str, dict]:
    """Every check given, each on every cell of the year: v1's arms against vehicle16, v2's and v3's against
    vehicle18, every arm but the fallback against vehicle19 and every arm against vehicle20."""
    import sota_method
    verify_records(year, v19, v20)
    plan = {"check_v16": (v16, sota_method.ARMS, None), "check_v18": (v18, method.v3.V3_ARMS, None),
            "check_v19": (v19, tuple(a for a in method.ARMS if a != method.FALLBACK), V19_NAMES),
            "check_v20": (v20, method.ARMS, V20_NAMES)}
    out = {}
    for name, (record, arms, renamed) in plan.items():
        if record is None:
            out[name] = {"checked": 0}
            continue
        out[name] = check(cells, year, record, arms, renamed)
        if out[name]["checked"] != len(cells):
            raise RuntimeError(f"{name}: {out[name]['checked']} of {len(cells)} cells compared")
    for name, required in (("check_v19", (method.MAIN,)), ("check_v20", (method.MAIN, method.FALLBACK))):
        if out[name]["checked"] and not set(required) <= set(out[name]["arms"]):
            raise RuntimeError(f"{name} did not compare {required}")
    return out


def environment() -> dict:
    import pandas
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "pandas": pandas.__version__, "node": platform.node(),
            "thread_variables": {k: os.environ.get(k) for k in THREAD_VARIABLES},
            "threadpools": sorted((p["user_api"], p["internal_api"], p["num_threads"]) for p in threadpool_info())}


def run(m, method, data_dir: Path, tgar_path: Path, year: int) -> tuple[dict, dict[str, np.ndarray]]:
    """SOTA v1's frozen loop for one year, with the TGAR input added for every cell."""
    from sklearn.preprocessing import MinMaxScaler

    frames = m.Frames(data_dir)
    tgar, tgar_meta = load_tgar(tgar_path, frames.ids, year)
    train_q = m.training_quarters(year, FROZEN["window"])
    models = {rs: m.fit_p(frames, train_q, FROZEN["variant"], rs) for rs in m.MODEL_SEEDS}
    canary = m.fit_canary(frames, year, train_q, FROZEN["variant"], models[m.MODEL_SEEDS[0]], None, None)
    cells, arrays = [], {}
    for t in m.quarters_of(year):
        prev_q = m.previous_quarter(t)
        prev, truth_all = frames.y(prev_q), frames.y(t)
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        logps = {rs: np.log(np.clip(model.predict_proba(m.p_inputs(frames, t, FROZEN["variant"])), 1e-6, 1.0))
                 for rs, model in models.items()}
        arrays[f"truth__{t}"] = truth_all.astype(np.int8)
        for seed in m.SUPPORT_SEEDS:
            episode = m.make_episode(data_dir, t, seed, history=0)
            support, query = np.asarray(episode["support"]), np.asarray(episode["query"])
            if not (np.array_equal(episode["source"]["ids"], frames.ids)
                    and np.array_equal(episode["target"]["y"], truth_all)
                    and np.array_equal(episode["source"]["y"], prev)):
                raise RuntimeError(f"{t}/{seed}: episode rows or labels differ from the frames")
            if len(np.intersect1d(support, query)) or len(support) + len(query) != len(frames.ids):
                raise RuntimeError(f"{t}/{seed}: support/query is not a partition")
            visible = truth_all.copy()
            visible[query] = -1
            truth = truth_all[query]
            arrays[f"support__{t}__{seed}"] = support
            arrays[f"query__{t}__{seed}"] = query
            for rs in m.MODEL_SEEDS:
                logp_tgar = tgar[(t, method.TGAR_SEED[rs])]
                preds, diagnostics = method.predict_cell(logps[rs], logp_tgar, prev, x_mm, visible, support, query)
                cells.append({"year": year, "quarter": t, "model_seed": rs, "support_seed": seed,
                              "tgar_seed": method.TGAR_SEED[rs],
                              "arms": {a: m.score(preds[a], truth) for a in method.ARMS},
                              "diagnostics": diagnostics})
                for a in method.ARMS:
                    arrays[f"pred__{a}__{t}__{rs}__{seed}"] = preds[a].astype(np.int8)
        print(json.dumps({"year": year, "quarter": t, "cells": len(cells)}), flush=True)
    record = {"method": "SOTA v4 = SL+PT+D, frozen 2026-09-24", "frozen": FROZEN, "year": year,
              "training_quarters": train_q, "model_seeds": list(m.MODEL_SEEDS),
              "support_seeds": list(m.SUPPORT_SEEDS), "tgar": tgar_meta,
              "p_iterations": {str(rs): int(model.n_iter_) for rs, model in models.items()},
              "canary": canary, "cells": cells}
    return record, arrays


def summary(cells: list[dict], main: str) -> dict:
    """Per arm: the mean Macro-F1 over the 9 cells (model seed x support seed, each the mean of the
    4 quarters), the main method minus the arm averaged over those cells, and how many cells it wins."""
    by: dict[str, dict[tuple, list]] = {}
    for c in cells:
        for arm, s in c["arms"].items():
            by.setdefault(arm, {}).setdefault((c["model_seed"], c["support_seed"]), []).append(s["mf1"])
    means = {arm: {k: float(np.mean(v)) for k, v in d.items()} for arm, d in by.items()}
    out = {}
    for arm, d in means.items():
        diffs = [means[main][k] - d[k] for k in sorted(d)]
        out[arm] = {"mf1": float(np.mean(list(d.values()))), "main_minus": float(np.mean(diffs)),
                    "main_wins": int(sum(x > 0 for x in diffs))}
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tgar", type=Path, required=True, help="TGAR last-snapshot export (with its .json manifest)")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--check-v16", type=Path, help="SOTA v1's selection record (selection/vehicle16_full.json)")
    p.add_argument("--check-v18", type=Path, help="vehicle18's record (selection/vehicle18.json)")
    p.add_argument("--check-v19", type=Path,
                   help="vehicle19's ablation record of the year (selection/vehicle19_ablation_s1234_<year>.json)")
    p.add_argument("--check-v20", type=Path,
                   help="vehicle20's seed-base-1234 record of the year (selection/vehicle20_s1234_<year>.json)")
    args = p.parse_args(argv)
    check_year(args.year)
    verify_records(args.year, args.check_v19, args.check_v20)
    m, method = frozen_modules()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"sota_v4_frozen_{args.year}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists; a run never overwrites a record")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    data_before = data_files(args.data_dir, args.year)
    record, arrays = run(m, method, args.data_dir, args.tgar, args.year)
    record.update(acceptance(record["cells"], args.year, method, args.check_v16, args.check_v18, args.check_v19,
                             args.check_v20))
    record["summary"] = summary(record["cells"], method.MAIN)
    record["modules"] = {name: sha256_file(HERE / name) for name in (*PINNED, Path(__file__).name)}
    record["data"] = data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    record["environment"] = environment()
    record["started_at_utc"] = started_at
    record["seconds"] = round(time.monotonic() - started, 1)
    np.savez_compressed(f"{stem}_arrays.npz", **arrays)
    record["arrays_sha256"] = sha256_file(Path(f"{stem}_arrays.npz"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": f"{stem}.json", "check_v16": record["check_v16"]["checked"],
                      "check_v18": record["check_v18"]["checked"], "check_v19": record["check_v19"]["checked"],
                      "check_v20": record["check_v20"]["checked"],
                      "summary": {a: round(s["mf1"], 4) for a, s in record["summary"].items()},
                      "seconds": record["seconds"]}), flush=True)
    return record


if __name__ == "__main__":
    main()
