"""Baseline completion part B: select the GBDT configurations, recompute the part-B arms and read v4 against them.

  python reports/analyze_step4b.py select --run runs/step4b_<ts> --registration <rule.txt> --write <selected.json>
  python reports/analyze_step4b.py read --run runs/step4b_<ts> --registration <rule.txt> --selected <selected.json> \\
      --part-a runs/step4a_<ts> --write-json <out.json>

Every run record must name the pinned scripts (PINNED), the lightgbm / tabpfn versions and checkpoint, and the sha256
of the rule file given here.

select: from the GBDT search logs (HGB seed 0 only), every configuration's mean Macro-F1 over its 48 development
  episodes for every arm; per arm the best configuration (ties: the lower configuration index; for the D* arms the
  larger c first).
read: the final GBDT records and the TabPFN records. Every saved prediction re-scored (explicit left-to-right
  Macro-F1); every MAP-EM arm recomputed from the saved posteriors with analyze_step4a's own EM; R2 refitted here
  (agreement reported, the refit runs on another machine); the final runs' scores against the search log's (bit for
  bit); the reading (iii) v4 against B+ together with A1 and every part-B arm, (iv) v4 against each part-B arm.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_step4a as A  # noqa: E402
import build_strength_report as bsr  # noqa: E402

YEARS = A.YEARS
FAMILIES = ("plain", "nfa")
CS = A.CS
C_ORDER = A.C_ORDER
N_CONFIGS = 100
SEARCH_EPISODES = 48
EPISODES_PER_ARM = 144
PINNED = {"lgbm_runner": "6affe431015192336451e4216293798d71ff959082157ce9caf726edc23ef13e",
          "tabpfn_runner": "c8a9e51f38cae24dad2f4fb7088602abe3e8f32f9d5bfedfb692f57230e65c34",
          "common": "f54b5c00f276971960f50c8579598efaab02882b4f3d1d5abba7991fbcca19d3"}
"""sha256 of scripts/step4b_lgbm.py, step4b_tabpfn.py and step4b_common.py, the versions that produced the records."""
LIGHTGBM_VERSION, TABPFN_VERSION = "4.7.0", "2.0.9"
CKPT_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
MIN_R2_CELL_AGREEMENT, MAX_R2_DISAGREEMENT = 0.99, 0.001
"""R2 refitted here against the saved R2 posteriors; the same thresholds as part A's TGAR agreement check."""


def check_record(rec: dict, path: Path, registration: str, **expected) -> None:
    """Provenance of one run record: the pinned scripts and packages, and the fields `expected`."""
    runner = "tabpfn_runner" if "tabpfn" in rec else "lgbm_runner"
    if rec["runner_sha256"] != PINNED[runner] or rec["common_sha256"] != PINNED["common"]:
        raise SystemExit(f"{path.name}: not the pinned scripts")
    if rec["registration_sha256"] != registration:
        raise SystemExit(f"{path.name}: ran under another rule file")
    if runner == "lgbm_runner" and rec["lightgbm"] != LIGHTGBM_VERSION:
        raise SystemExit(f"{path.name}: lightgbm {rec['lightgbm']}")
    if runner == "tabpfn_runner" and (rec["tabpfn"], rec["ckpt_sha256"]) != (TABPFN_VERSION, CKPT_SHA256):
        raise SystemExit(f"{path.name}: tabpfn {rec['tabpfn']} / checkpoint {rec['ckpt_sha256'][:12]}")
    for key, value in expected.items():
        if rec[key] != value:
            raise SystemExit(f"{path.name}: {key} = {rec[key]!r}, expected {value!r}")


FIXED_ARMS = ("G+Dinf", "G+D100", "G+R2+Dinf", "G+R2+D100")
STAR_ARMS = {"G+D*": "G+D", "G+R2+D*": "G+R2+D"}
TABPFN_STRUCTURES = ("sl", "lag")


def c_name(c: float) -> str:
    return A.c_name(c)


def search_scores(run: Path, registration: str) -> dict:
    """family -> config -> arm -> {(t, 0, s): mf1}; every (config, year, t, s) exactly once, HGB seed 0 only, from
    records of the pinned scripts."""
    out: dict = {f: defaultdict(lambda: defaultdict(dict)) for f in FAMILIES}
    for path in sorted(run.glob("out/search_*.jsonl")):
        rec = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        family, year = path.stem.split("_")[1], int(path.stem.split("_")[2])
        check_record(rec, path, registration, mode="search", family=family, year=year, model_seeds=[0])
        if A.sha256(path) != rec["scores_sha256"]:
            raise SystemExit(f"{path.name}: not the scores its record names")
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = (r["quarter"], r["model_seed"], r["support_seed"])
            for arm, (mf1, _) in r["scores"].items():
                slot = out[r["family"]][str(r["config"])][arm]
                if key in slot:
                    raise SystemExit(f"{path.name}: {r['config']} {arm} {key} given twice")
                slot[key] = mf1
    for f in FAMILIES:
        expected = {str(j) for j in range(N_CONFIGS)} | {"default"}
        if set(out[f]) != expected:
            raise SystemExit(f"{f}: configurations {sorted(expected - set(out[f]))[:5]}... missing")
        for cfg, arms in out[f].items():
            for arm, eps in arms.items():
                if len(eps) != SEARCH_EPISODES or any(k[1] != 0 for k in eps):
                    raise SystemExit(f"{f} {cfg} {arm}: {len(eps)} episodes, not {SEARCH_EPISODES} of seed 0")
    return out


def select(scores: dict) -> dict:
    """Per family, each arm's configuration with the best search mean (tie rules as in the module docstring)."""
    result = {}
    for f in FAMILIES:
        means = {cfg: {arm: float(np.mean(list(eps.values()))) for arm, eps in arms.items()}
                 for cfg, arms in scores[f].items()}
        tuned = [str(j) for j in range(N_CONFIGS)]
        chosen = {}
        for arm in FIXED_ARMS:
            best = max(means[c][arm] for c in tuned)
            chosen[arm] = {"config": next(c for c in tuned if means[c][arm] == best), "c": arm.split("+D")[-1],
                           "mean_mf1": best}
        for star, stem in STAR_ARMS.items():
            best, pick = -1.0, None
            for c in reversed(C_ORDER):                        # the larger c first on a tie
                for cfg in tuned:                               # then the lower configuration index
                    v = means[cfg][f"{stem}{c_name(c)}"]
                    if v > best:
                        best, pick = v, (cfg, c_name(c))
            chosen[star] = {"config": pick[0], "c": pick[1], "mean_mf1": best}
        configs = sorted({v["config"] for v in chosen.values()} | {"default"}, key=lambda x: (x == "default", x))
        result[f] = {"arms": chosen, "configs": configs,
                     "default_means": {arm: means["default"][arm] for arm in means["default"]},
                     "search_curve": {arm: [means[str(j)][arm] for j in range(N_CONFIGS)] for arm in
                                      (*FIXED_ARMS, *(f"G+D{c_name(c)}" for c in CS),
                                       *(f"G+R2+D{c_name(c)}" for c in CS))}}
    return {"families": result}


def r2_refit(post_all: np.ndarray, prev: np.ndarray, ys: np.ndarray, support: np.ndarray,
             query: np.ndarray) -> np.ndarray:
    """mainline R2 (StandardScaler + LR(C=1, lbfgs, max_iter 5000)) on [log clip(p), onehot Y_(t-1)], refitted
    here."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x = np.hstack([np.log(np.clip(post_all, 1e-6, 1.0)), np.eye(4)[prev]])
    scaler = StandardScaler().fit(x[support])
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(x[support]), ys)
    return clf.predict_proba(scaler.transform(x[query]))


def check_gbdt(run: Path, sel: dict, scores: dict, part_a_arrays: dict, tally: dict, registration: str,
               r2_cells: list) -> dict:
    """family -> config -> arm -> {(t, rs, s): mf1} from the final runs, after every check."""
    out: dict = {f: defaultdict(lambda: defaultdict(dict)) for f in FAMILIES}
    for f in FAMILIES:
        for y in YEARS:
            stem = run / "out" / f"final_{f}_{y}"
            rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            check_record(rec, Path(f"{stem}.json"), registration, mode="final", family=f, year=y,
                         model_seeds=[0, 1, 2])
            if A.sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"] or \
                    A.sha256(Path(f"{stem}.jsonl")) != rec["scores_sha256"]:
                raise SystemExit(f"{stem}: files are not the ones its record names")
            if [str(c["index"]) for c in rec["configs"]] != [str(c) for c in sel["families"][f]["configs"]]:
                raise SystemExit(f"{stem}: refitted configurations differ from the selection")
            if set(rec["canary"]) != {str(c) for c in sel["families"][f]["configs"]} or \
                    not all(v["identical"] for v in rec["canary"].values()):
                raise SystemExit(f"{stem}: a canary is missing or failed")
            pa = part_a_arrays[y]
            with np.load(f"{stem}_arrays.npz") as z:
                for line in Path(f"{stem}.jsonl").read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    cfg, t, rs, s = str(r["config"]), r["quarter"], r["model_seed"], r["support_seed"]
                    key = (t, rs, s)
                    support, query = pa[f"support__{t}__{s}"], pa[f"query__{t}__{s}"]
                    truth = pa[f"truth__{t}"][query].astype(np.int64)
                    prev = pa[f"prev__{t}"].astype(np.int64)
                    ys = pa[f"truth__{t}"][support].astype(np.int64)
                    post_all = z[f"post__{cfg}__{t}__{rs}"]
                    r2 = z[f"r2post__{cfg}__{t}__{rs}__{s}"]
                    mine = r2_refit(post_all, prev, ys, support, query)
                    differing = int((mine.argmax(1) != r2.argmax(1)).sum())
                    r2_cells.append((f, y, cfg, key, differing, len(query)))
                    tally["r2_banks_differing"] += differing
                    tally["r2_banks"] += len(query)
                    tally["r2_max_abs_diff"] = max(tally["r2_max_abs_diff"], float(np.abs(mine - r2).max()))
                    for arm, (mf1, acc) in r["scores"].items():
                        if rs == 0 and scores[f][cfg][arm][key] != mf1:
                            raise SystemExit(f"{stem} {cfg} {arm} {key}: final differs from the search log")
                        tally["seed0_equal_to_search"] += rs == 0
                        pred = z[f"pred__{cfg}__{arm}__{t}__{rs}__{s}"].astype(np.int64)
                        if (bsr.macro_f1(pred, truth), A.accuracy(pred, truth)) != (mf1, acc):
                            raise SystemExit(f"{stem} {cfg} {arm} {key}: re-scored value differs")
                        tally["gbdt_rescored"] += 1
                        base = r2 if arm.startswith("G+R2+") else post_all[query]
                        c = float(arm.split("+D")[-1])
                        tally["gbdt_em_banks_differing"] += int((A.map_em(base, c)[1].argmax(1) != pred).sum())
                        out[f][cfg][arm][key] = mf1
    return out


def check_tabpfn(run: Path, part_a_arrays: dict, tally: dict, registration: str) -> dict:
    """structure -> arm -> {(t, rs, s): mf1}, after every check."""
    out: dict = {st: defaultdict(dict) for st in TABPFN_STRUCTURES}
    for st in TABPFN_STRUCTURES:
        for y in YEARS:
            stem = run / "out" / f"tabpfn_{st}_{y}"
            rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            check_record(rec, Path(f"{stem}.json"), registration, structure=st, year=y)
            if len(rec["cells"]) != 36:
                raise SystemExit(f"{stem}: {len(rec['cells'])} cells")
            if A.sha256(Path(f"{stem}_arrays.npz")) != rec["arrays_sha256"]:
                raise SystemExit(f"{stem}: arrays are not the ones its record names")
            pa = part_a_arrays[y]
            with np.load(f"{stem}_arrays.npz") as z:
                for c in rec["cells"]:
                    t, rs, s = c["quarter"], c["model_seed"], c["support_seed"]
                    query = pa[f"query__{t}__{s}"]
                    if not np.array_equal(z[f"query__{t}__{s}"], query):
                        raise SystemExit(f"{stem} {t}/{s}: query differs from part A's")
                    truth = pa[f"truth__{t}"][query].astype(np.int64)
                    post = z[f"post__TabPFN-{st}__{t}__{rs}__{s}"]
                    for arm, (mf1, acc) in c["scores"].items():
                        pred = z[f"pred__{arm}__{t}__{rs}__{s}"].astype(np.int64)
                        if (bsr.macro_f1(pred, truth), A.accuracy(pred, truth)) != (mf1, acc):
                            raise SystemExit(f"{stem} {arm} {t}/{rs}/{s}: re-scored value differs")
                        cc = float(arm.split("+D")[-1])
                        tally["tabpfn_em_banks_differing"] += int((A.map_em(post, cc)[1].argmax(1) != pred).sum())
                        tally["tabpfn_rescored"] += 1
                        out[st][arm][(t, rs, s)] = mf1
    return out


def part_b_episodes(sel: dict, gbdt: dict, tabpfn: dict) -> tuple[dict, dict]:
    """(arm name -> {(t, rs, s): mf1}, how each was chosen) for every part-B arm of the reading."""
    arms, how = {}, {}
    names = {"plain": "LGBM", "nfa": "LGBM+NFA"}
    for f in FAMILIES:
        for arm, v in sel["families"][f]["arms"].items():
            src = f"{STAR_ARMS[arm]}{v['c']}" if arm in STAR_ARMS else arm
            name = f"{names[f]}(tuned){arm[1:]}"
            arms[name] = gbdt[f][v["config"]][src]
            how[name] = {"config": v["config"], "c": v["c"]}
        for arm in FIXED_ARMS:
            name = f"{names[f]}(default){arm[1:]}"
            arms[name] = gbdt[f]["default"][arm]
            how[name] = {"config": "default"}
    for st in TABPFN_STRUCTURES:
        for c in ("inf", "100"):
            arms[f"TabPFN-{st}+D{c}"] = tabpfn[st][f"TabPFN-{st}+D{c}"]
        means = {c: float(np.mean(list(tabpfn[st][f"TabPFN-{st}+D{c_name(c)}"].values()))) for c in C_ORDER}
        best = max(means.values())
        pick = [c for c in C_ORDER if means[c] == best][-1]          # ties -> the larger c
        arms[f"TabPFN-{st}+D*"] = tabpfn[st][f"TabPFN-{st}+D{c_name(pick)}"]
        how[f"TabPFN-{st}+D*"] = {"c": c_name(pick), "c_curve": {c_name(c): v for c, v in means.items()}}
    for name, eps in arms.items():
        if len(eps) != EPISODES_PER_ARM:
            raise SystemExit(f"{name}: {len(eps)} episodes")
    return arms, how


def read(args) -> None:
    registration = A.sha256(args.registration)
    sel = json.loads(args.selected.read_text(encoding="utf-8"))
    scores = search_scores(args.run, registration)
    if select(scores) != sel:
        raise SystemExit("the selection file is not what the search logs give")
    records, arrays = A.load_part_a(args.part_a)
    tally = defaultdict(float)
    tally.update({"r2_max_abs_diff": 0.0})
    r2_cells: list = []
    gbdt = check_gbdt(args.run, sel, scores, arrays, tally, registration, r2_cells)
    tabpfn = check_tabpfn(args.run, arrays, tally, registration)
    # thresholds: the MAP-EM arms must be reproduced exactly (part A reproduced all 6,048 arms with 0 differing
    # banks); R2 refitted on this machine must meet part A's agreement thresholds for refitted LR models
    if tally["gbdt_em_banks_differing"] or tally["tabpfn_em_banks_differing"]:
        raise SystemExit(f"MAP-EM recomputation differs: {tally['gbdt_em_banks_differing']} GBDT and "
                         f"{tally['tabpfn_em_banks_differing']} TabPFN banks")
    worst = min(1.0 - d / n for *_, d, n in r2_cells)
    if worst < MIN_R2_CELL_AGREEMENT or tally["r2_banks_differing"] / tally["r2_banks"] > MAX_R2_DISAGREEMENT:
        raise SystemExit(f"R2 refit: worst cell agreement {worst:.4f}, overall disagreement "
                         f"{tally['r2_banks_differing'] / tally['r2_banks']:.2e}")
    tally["r2_worst_cell_agreement"] = worst
    b_arms, how = part_b_episodes(sel, gbdt, tabpfn)
    episodes = A.strength_episodes(HERE.parent)
    part_a, a_tally = A.recompute(records, arrays, episodes)
    ep = {}
    for key, arms in episodes.items():
        row = {a: v for a, v in arms.items() if a in bsr.B_PLUS}
        row["v4"] = arms[bsr.MAIN]
        row.update(part_a[key])
        for name, eps in b_arms.items():
            row[name] = eps[key]
        ep[key] = row
    d_star = {}
    for b in A.BASES:
        arm, _ = A.select(ep, [f"{b}+D{c_name(c)}" for c in C_ORDER], larger_on_tie=True)
        d_star[b] = arm
        for key in ep:
            ep[key][f"{b}+D*"] = ep[key][arm]
    a1 = tuple(x for b in A.BASES for x in (f"{b}+D100", f"{b}+D*"))
    b_names = tuple(b_arms)
    result = {
        "selection": {f: {a: v for a, v in sel["families"][f]["arms"].items()} for f in FAMILIES},
        "how": how, "recomputation": dict(tally), "part_a_recomputation": a_tally,
        "reading_iii": A.criterion(ep, tuple(bsr.B_PLUS) + a1 + b_names),
        "reading_iii_without_A1": A.criterion(ep, tuple(bsr.B_PLUS) + b_names),
        "reading_iv": {a: A.criterion(ep, (a,)) for a in b_names},
        "yearly": {a: A.yearly(ep, a) for a in b_names},
        "v4_yearly": {str(y): float(np.mean(list(A.cell_means(ep, "v4", y).values()))) for y in YEARS},
    }
    if args.write_json.exists():
        raise SystemExit(f"{args.write_json} exists")
    args.write_json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({"recomputation": result["recomputation"],
                      "reading_iii": {y: {k: v for k, v in r.items() if k != "strongest_by_cell"}
                                      if isinstance(r, dict) else r for y, r in result["reading_iii"].items()}},
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--registration", type=Path, required=True)
    s.add_argument("--write", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--registration", type=Path, required=True)
    r.add_argument("--selected", type=Path, required=True)
    r.add_argument("--part-a", type=Path, required=True)
    r.add_argument("--write-json", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "select":
        if args.write.exists():
            raise SystemExit(f"{args.write} exists")
        sel = select(search_scores(args.run, A.sha256(args.registration)))
        args.write.write_text(json.dumps(sel, indent=1), encoding="utf-8", newline="\n")
        for f in FAMILIES:
            print(f, {a: (v["config"], v["c"]) for a, v in sel["families"][f]["arms"].items()},
                  "configs", sel["families"][f]["configs"])
    else:
        read(args)


if __name__ == "__main__":
    main()
