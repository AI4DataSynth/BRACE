"""Exploration X17 (development years): the brace selection rule applied by code, and leave-one-year-out estimates of how
much of a pick's margin is selection.

Candidates: every stack x decoder (Dadapt10/30, Wopt10/30) of X15 (the tags given), X16, X18 (the tags given, when its
pickle exists), X20 (grid, em, when their pickles exist), X21 and X23. Comparison sets: base = the full set U part C U
X13's hs arms U part A's 12 completed graph-net A1 arms (a1g); matched = every non-stack arm under the same decoder
(single components raw and +BCTS, part A's bases, T2, X16's SLP0 / SLPr, X20's Gplain, X23's TabPFN-hssl arms).
The rule: graph-free stacks only (no TGAR component, by the explicit component table COMPONENTS; T3H1 / T4H are
graph-free); gates: against base every year mean d > 0 and >= 7/9 cells positive, and against base + matched every
year mean d > 0; rank by the worst year's mean d against base, a gap below 0.0005 from the best is a tie, ties ->
fewer components -> larger mean Macro-F1 over the years. Leave one year out: the whole procedure (gates + rank) on the
other three years, the pick read in the held-out year; also the whole pool without gates (rank only). Sign test: per
year, the pick's episodes against the base arm with the best mean Macro-F1 that year. The source set is asserted and
the pick's per-cell readings are written.

    python reports/migration/explore_x17_loyo.py <part C run dir> <x15 tag>[,<x15 tag>...]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports"))
sys.path.insert(0, str(ROOT / "reports" / "migration"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_step4a as A  # noqa: E402
import analyze_step4c as S  # noqa: E402
import analyze_v7 as AV  # noqa: E402
import explore_x14_stack_hs as X14  # noqa: E402
import explore_x15_decoders as X15  # noqa: E402

YEARS = ("2019", "2020", "2021", "2022")
# explicit component table: a stack is graph-free when none of its components uses TGAR (TR2, SLPT0, SLPTr); its
# component count is the table's.
_G7H1 = ("SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1")
_S7T = ("SLPT0", "SLPTr", "M2_0", "M2r", "TR2", "TabPFN-lag", "TabPFN-sl")
COMPONENTS = {"G4": _G7H1[:4], "G6": _G7H1[:6], "G7H1": _G7H1, "G8grid": _G7H1 + ("Gplain",),
              "G8em": _G7H1 + ("Gplain",), "S7T": _S7T, "S8H1": _S7T + ("TabPFN-hs1",),
              "S8H2": _S7T + ("TabPFN-hs2",), "T3H1": ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1"),
              "T4H": ("TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hs2")}
COMPONENTS.update({f"G7H1W{r}": _G7H1 for r in ("oofgrid", "oof", "lastq", "both")})          # X21
COMPONENTS.update({f"G8W{r}": _G7H1 + ("Gplain",) for r in ("oofgrid", "oof", "lastq", "both")})
COMPONENTS.update({f"G7H1SW{r}": _G7H1 + ("TabPFN-hssl",) for r in ("oofgrid", "both")})      # X23
COMPONENTS.update({f"G8SW{r}": _G7H1 + ("Gplain", "TabPFN-hssl") for r in ("oofgrid", "both")})
TGAR_COMPONENTS = {"TR2", "SLPT0", "SLPTr"}
N_COMPONENTS = {k: len(v) for k, v in COMPONENTS.items()}
GRAPH_FREE = tuple(k for k, v in COMPONENTS.items() if not TGAR_COMPONENTS & set(v))
EXPECTED_SOURCES = {"x13", "x15_hs1", "x15_hs1_hs2", "x16", "x18_hs1", "x20_grid", "x21", "x23", "a1g"}
TIE = 0.0005


def stack_of(cand: str) -> str:
    return cand.split(":", 1)[1].split("+")[0]


def load_sources(tags: list[str]) -> dict:
    mig = ROOT / "reports" / "migration"
    sources = {"x13": pickle.loads((mig / "x13_arms.pkl").read_bytes())}
    for tag in tags:
        sources[f"x15_{tag}"] = pickle.loads((mig / f"x15_arms_{tag}.pkl").read_bytes())
    if (mig / "x16_arms.pkl").exists():
        sources["x16"] = pickle.loads((mig / "x16_arms.pkl").read_bytes())["arms"]
    for tag in tags:
        if (mig / f"x18_arms_{tag}.pkl").exists():
            sources[f"x18_{tag}"] = pickle.loads((mig / f"x18_arms_{tag}.pkl").read_bytes())["arms"]
    for rule in ("grid", "em"):
        if (mig / f"x20_arms_{rule}.pkl").exists():
            sources[f"x20_{rule}"] = pickle.loads((mig / f"x20_arms_{rule}.pkl").read_bytes())["arms"]
    for name in ("x21", "x23"):
        if (mig / f"{name}_arms.pkl").exists():
            sources[name] = pickle.loads((mig / f"{name}_arms.pkl").read_bytes())["arms"]
    if (mig / "a1g_arms.pkl").exists():      # part A's 12 graph-net A1 arms (HFT/GCN/GAT +R1/R2 +D100/D*): base arms
        sources["a1g"] = pickle.loads((mig / "a1g_arms.pkl").read_bytes())
    return sources


def select(readings: dict, mean_mf1: dict, years: tuple[str, ...], rule: bool) -> str | None:
    """The brace rule on `years` (rule=True), or the whole pool with no gates, rank only (rule=False)."""
    pool = []
    for c, r in readings.items():
        if rule:
            if stack_of(c) not in GRAPH_FREE:
                continue
            if not all(r["base"][y]["state"] == "HOLDS" for y in years):
                continue
            if not all(r["matched"][y]["mean_d"] > 0 for y in years):
                continue
        pool.append(c)
    if not pool:
        return None
    worst = {c: min(readings[c]["base"][y]["mean_d"] for y in years) for c in pool}
    top = max(worst.values())
    tied = [c for c in pool if top - worst[c] < TIE]
    return min(tied, key=lambda c: (N_COMPONENTS[stack_of(c)], -float(np.mean([mean_mf1[c][y] for y in years])), c))


def short(crit: dict) -> tuple:
    return crit["state"], round(crit["mean_d"], 4), crit["cells_positive"], round(crit["min_d"], 4)


def sign_test(ep: dict, cand: str, base: tuple[str, ...]) -> dict:
    out = {}
    for y in YEARS:
        rows = {k: row for k, row in ep.items() if k[0].startswith(y)}
        best = max(base, key=lambda a: float(np.mean([row[a] for row in rows.values()])))
        diff = [row[cand] - row[best] for row in rows.values()]
        wins, losses = sum(x > 0 for x in diff), sum(x < 0 for x in diff)
        out[y] = {"strongest_base_arm": best, "episodes": len(diff), "wins": wins, "losses": losses,
                  "ties": len(diff) - wins - losses, "mean_diff": round(float(np.mean(diff)), 4),
                  "sign_test_p": round(float(binomtest(wins, wins + losses, 0.5).pvalue), 4) if wins + losses else None,
                  "wilcoxon_p": round(float(wilcoxon(diff).pvalue), 4) if any(diff) else None}
    return out


def main() -> None:
    part_c = Path(sys.argv[1])
    tags = sys.argv[2].split(",")
    ep, full_set, part_c_arms = X14.comparison(part_c)
    sources = load_sources(tags)
    # provenance checks: the exact source set, a1g's 12 arms, X21 and X23 completed (their JSON is written only at
    # the end; X21's only after its oofgrid arms reproduced X16 / X20 exactly)
    if set(sources) - {"x20_em"} != EXPECTED_SOURCES:
        raise SystemExit(f"candidate sources {sorted(sources)} are not the rule's {sorted(EXPECTED_SOURCES)}")
    if len(sources["a1g"]) != 12:
        raise SystemExit("a1g: not part A's 12 arms")
    mig = ROOT / "reports" / "migration"
    x21_rec = json.loads((mig / "X21_local.json").read_text(encoding="utf-8"))
    if len(x21_rec["reproduction"]) != 8 or any(v != 0.0 for v in x21_rec["reproduction"].values()):
        raise SystemExit(f"X21 did not reproduce X16 / X20: {x21_rec['reproduction']}")
    if not (mig / "X23_local.json").exists():
        raise SystemExit("X23 has not completed")
    for prefix, src in sources.items():
        for name, eps in src.items():
            for key, (mf1, _) in eps.items():
                ep[key][f"{prefix}:{name}"] = mf1
    x13 = sources["x13"]
    stars = {st: X14.u_star(x13, st) for st in S.STRUCTURES}
    hs_u = tuple(f"x13:{stars[st]}" for st in S.STRUCTURES) + tuple(f"x13:TabPFN-{st}+Uadapt30" for st in S.STRUCTURES)
    a1g = tuple(f"a1g:{a}" for a in sorted(sources.get("a1g", {})))
    base = full_set + part_c_arms + hs_u + a1g
    candidates, matched = [], {}
    for prefix, src in sources.items():
        if prefix in ("x13", "a1g"):
            continue
        for name in src:
            stack, dec = name.split("+")[0], name.rsplit("+", 1)[1]
            if dec not in X15.DECODERS:
                continue
            if stack in N_COMPONENTS:
                candidates.append(f"{prefix}:{name}")
            else:
                matched.setdefault(dec, set()).add(f"{prefix}:{name}")
    readings = {}
    for cand in sorted(set(candidates)):
        dec = cand.rsplit("+", 1)[1]
        main_ep = AV.as_main(ep, cand)
        readings[cand] = {"base": A.criterion(main_ep, base),
                          "matched": A.criterion(main_ep, base + tuple(sorted(matched[dec])))}
    mean_mf1 = {c: {y: float(np.mean([row[c] for key, row in ep.items() if key[0].startswith(y)])) for y in YEARS}
                for c in readings}
    out: dict = {"sources": sorted(sources), "n_base_arms": len(base), "a1g_arms_in_base": len(a1g),
                 "n_candidates": len(readings),
                 "n_graph_free": sum(stack_of(c) in GRAPH_FREE for c in readings),
                 "n_matched_by_decoder": {d: len(v) for d, v in sorted(matched.items())}}
    pick = select(readings, mean_mf1, YEARS, rule=True)
    out["pick"] = pick
    if pick is not None:
        out["pick_readings"] = {y: {"base": short(readings[pick]["base"][y]),
                                    "base+matched": short(readings[pick]["matched"][y]),
                                    "mean_mf1": round(mean_mf1[pick][y], 4)} for y in YEARS}
        out["pick_sign_test"] = sign_test(ep, pick, base)
        dec = pick.rsplit("+", 1)[1]
        pick_ep = AV.as_main(ep, pick)
        out["pick_cells"] = {}
        for label, arms_set in (("base", base), ("base+matched", base + tuple(sorted(matched[dec])))):
            for y in YEARS:
                mine = A.cell_means(pick_ep, "v4", int(y))
                per = {a: A.cell_means(pick_ep, a, int(y)) for a in arms_set}
                out["pick_cells"].setdefault(label, {})[y] = {
                    f"{k[0]}/{k[1]}": (round(mine[k] - max(per[a][k] for a in arms_set), 4),
                                       max(arms_set, key=lambda a: per[a][k])) for k in sorted(mine)}
    out["held_out"] = {}
    for held in YEARS:
        rest = tuple(y for y in YEARS if y != held)
        row = {}
        for form, rule in (("rule", True), ("pool_no_gates", False)):
            p = select(readings, mean_mf1, rest, rule)
            row[form] = None if p is None else {
                "pick": p, "worst_margin_other_years": round(min(readings[p]["base"][y]["mean_d"] for y in rest), 4),
                "held_vs_base": short(readings[p]["base"][held]),
                "held_vs_base+matched": short(readings[p]["matched"][held])}
        out["held_out"][held] = row
    out["rule_holds_in_held_out_years"] = sum(
        1 for r in out["held_out"].values() if r["rule"] is not None and r["rule"]["held_vs_base"][0] == "HOLDS")
    order = sorted(readings, key=lambda c: -min(readings[c]["base"][y]["mean_d"] for y in YEARS))
    out["all_years"] = {c: {y: short(readings[c]["base"][y]) + short(readings[c]["matched"][y]) for y in YEARS}
                        for c in order}
    (ROOT / "reports" / "migration" / "X17_local.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                   newline="\n")
    print("sources", out["sources"])
    print("candidates", out["n_candidates"], "graph-free", out["n_graph_free"], "matched", out["n_matched_by_decoder"])
    print("PICK", pick)
    if pick is not None:
        for y, v in out["pick_readings"].items():
            print("  ", y, v)
        for y, v in out["pick_sign_test"].items():
            print("   sign", y, v)
    for held, r in out["held_out"].items():
        print("held out", held)
        for form, v in r.items():
            print("   ", form, v)
    print("rule holds in held-out years:", out["rule_holds_in_held_out_years"], "/ 4")
    print("graph-free candidates by worst-year margin vs base (base: mean d(cells) | +matched: mean d(cells)):")
    for c in [c for c in order if stack_of(c) in GRAPH_FREE][:16]:
        print(f"  {c:44s}", "  ".join(f"{y[2:]}:{t[1]:+.4f}({t[2]})|{t[5]:+.4f}({t[6]})"
                                     for y, t in out["all_years"][c].items()))
    print("top 8 overall:")
    for c in order[:8]:
        print(f"  {c:44s}", "  ".join(f"{y[2:]}:{t[1]:+.4f}({t[2]})|{t[5]:+.4f}({t[6]})"
                                     for y, t in out["all_years"][c].items()))


if __name__ == "__main__":
    main()
