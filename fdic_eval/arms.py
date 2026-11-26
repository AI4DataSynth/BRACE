"""Recompute every arm of the development comparison sets on one panel, per episode: query predictions (int8, in part
A's query__<t>__<s> order), Macro-F1 and accuracy, with brace and the report-only arms (v4, v1-v3) beside them. The
families are in arms_families.py, the run map format in README_arms.md.

    python fdic_eval/arms.py run <run map> --out <dir> --work <scratch dir> [--jobs 2] [--reuse]
    python fdic_eval/arms.py year <run map> --year <y> --work <scratch dir>     (one year; `run` starts these)
    python fdic_eval/arms.py merge <run map> --out <dir> --work <scratch dir>

Writes <out>/arms_<panel>.npz: pred__<t>__<rs>__<s> (arms x query banks, int8, rows in the JSON's arm_order),
query__<t>__<s> (part A's query rows) and truth__<t>__<s> (their labels, int8); <out>/arms_<panel>.json: per arm its
set, family, graph use, source, development names and each episode's [Macro-F1, accuracy], plus the comparison sets,
D* (the c used and the panel's own best), check tallies, the sha256 of every input file and imported module, and the
environment. Per-year intermediate files go to --work (keep it outside the repository); nothing else is written.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import fdic_common as C
import arms_families as F
from fdic_common import A, MW, X14, X18, bsr

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
STAR_FAMILIES = {
    # family -> (the fixed c the set holds, name of a fixed-c arm, name of the D* arm)
    "part_a": (("100",), lambda b, c: f"{b}+D{c}", lambda b, c: f"{b}+D*"),
    "part_b": (("inf", "100"), lambda st, c: f"TabPFN-{st}+D{c}", lambda st, c: f"TabPFN-{st}+D*"),
    "v8": (("100",), lambda b, c: f"v8:{b}+D{c}", lambda b, c: f"v8:{b}+D*"),
    "part_c": (("inf", "100"), lambda st, c: f"TabPFN-{st}+D{c}", lambda st, c: f"TabPFN-{st}+D*"),
    "hs_u": ((), None, lambda st, c: f"x13:TabPFN-{st}+U{c}"),              # X14.u_star: named by its c
    "a1g": (("100",), lambda b, c: f"a1g:{b}+D{c}", lambda b, c: f"a1g:{b}+D*"),
}
SOURCE = {
    "b_plus_nongraph": "saved predictions re-scored with build_strength_report.macro_f1 = the record (and its "
                       "prediction sha256), = part A's record copy (sha256)",
    "b_plus_graph": "build_strength_report.rescore on the evaluator's record, its seed pairing and non-graph copies "
                    "checked as build_strength_report.join; predictions from its npz (record sha256)",
    "b_plus_hft": "bootstrap_strength.record_cells on the eval records; the export's predictions (manifest checked) "
                  "re-scored with build_strength_report.macro_f1 = the eval record",
    "b_plus_o": "the O fill run's saved predictions, O's own scorer (sklearn f1_score macro, labels 0-3) = its record; "
                "shared by the three model seeds",
    "part_a": "part A's saved b+D<c> predictions re-scored = its record (analyze_step4a.recompute; sha256), MAP-EM "
              "recomputed with analyze_step4a.map_em; D* from the D* table",
    "part_b": "analyze_step4b.check_record, the final runs of the development selected.json, r2_refit agreement, "
              "MAP-EM recomputed, names from analyze_step4b.part_b_episodes; TabPFN D* from the D* table",
    "v8": "v8 tier 1 (FDIC: the components run) saved Prec / M2r +D<c> predictions = its cell scores (sha256)",
    "part_c": "analyze_step4c.check_record / check_source_prior / em_with_source; Dbal = analyze_step4c.balanced",
    "hs_u": "explore_x13_hs_uniform.decode_uniform on part C's posteriors (recorded predictions); U* from the table",
    "a1g": "complete_partA_graph_nets.load_logp / arms_of (+ its agreement checks); D* from the D* table",
    "matched": "explore_x14_stack_hs components (lines 149-173; SLP0 / SLPr: analyze_v8.sl_model / own_oof as "
               "explore_x21.build; Gplain: analyze_v7.scaled_lr as explore_x20; hssl as explore_x23) -> "
               "explore_x14_stack_hs.bcts -> explore_x15_decoders.decoders (Wopt10, recorded predictions)",
    "brace_run": "brace's frozen run (stage 2 record and arrays), re-scored = its record",
    "brace_stand_in": "G8S both weights (mixture_weights.weights, X25; em: explore_x18.weights_weighted, X23) -> "
                   "explore_x14_stack_hs.bcts -> explore_x15_decoders.decoders Wopt10, on the matched family's "
                   "components",
    "v4": "the non-graph baselines' file (vehicle19 abl-F1 / the frozen v4 runner's SL+PT+D), re-scored = its record",
}


def year_file(work: Path, y: int) -> Path:
    return work / f"arms_year_{y}.pkl"


def stand_ins(rm: dict) -> dict[str, dict]:
    out = {}
    if rm["brace"]["mode"] == "stand_in":
        out["brace"] = rm["brace"]
    for name, spec in rm.get("report_arms", {}).items():
        if spec.get("mode") == "stand_in":
            out[name] = spec
    return out


def plain(d):
    """Nested defaultdicts -> dicts (a defaultdict with a lambda factory cannot be pickled)."""
    if isinstance(d, dict):
        return {k: plain(v) for k, v in d.items()}
    return d


# ------------------------------------------------------------------------------------------------ one year
def cmd_year(args) -> None:
    rm = C.load_runmap(args.runmap)
    if args.year not in rm["years"]:
        raise SystemExit(f"{args.year} is not a year of the run map")
    started = time.monotonic()
    inputs = C.Inputs()
    keep = F.G8S if stand_ins(rm) else ()
    evidence = F.declared_evidence(rm, F.check_declared(rm), args.year)       # each declaration probed first
    Y, out, kept = F.run_year(rm, args.year, inputs, keep)
    episodes = {(t, s): (Y.query(t, s), Y.truth(t, s).astype(np.int8))
                for t in C.quarters_of(args.year) for s in C.SUPPORT_SEEDS}
    payload = {"year": args.year, "runmap_sha256": rm["_sha256"], "modules": C.module_hashes(),
               "environment": C.environment(), "arms": plain(out.arms), "c_arms": plain(out.c_arms),
               "components": kept, "episodes": episodes, "tally": plain(Y.tally), "inputs": dict(inputs.sha),
               "declared_evidence": evidence, "seconds": round(time.monotonic() - started, 1)}
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    tmp = year_file(work, args.year).with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(year_file(work, args.year))
    print(json.dumps({"year": args.year, "arms": len(out.arms), "seconds": payload["seconds"]}), flush=True)


# ------------------------------------------------------------------------------------------------ merge
def choose_d_star(c_arms: dict, mode: str, keys: list) -> tuple[dict, dict]:
    """The c of every D* arm: the development table ("fixed") or the panel's own best mean over its episodes (ties ->
    the larger c, as in development)."""
    used, best = {}, {}
    for family, bases in c_arms.items():
        for base, slots in bases.items():
            have = [k for k in keys if all(k in slots[c] for c in C.C_NAMES)]     # a declared-missing year lacks some
            if not have or any(set(slots[c]) != set(have) for c in C.C_NAMES):
                raise SystemExit(f"{family} {base}: its c do not cover the same episodes")
            curve = {c: float(np.mean([slots[c][k][1] for k in have])) for c in C.C_NAMES}
            top = max(curve.values())
            pick = [c for c in C.C_NAMES if curve[c] == top][-1]
            best.setdefault(family, {})[base] = {"c": pick, "curve": curve, "episodes": len(have),
                                                 "development_c": F.DEV_D_STAR[family][base]}
            used.setdefault(family, {})[base] = F.DEV_D_STAR[family][base] if mode == "fixed" else pick
    if mode not in ("fixed", "panel_best"):
        raise SystemExit(f"d_star_mode {mode!r}")
    return used, best


def stand_in(parts: list[dict], rule: str) -> tuple[dict, dict]:
    """brace's form on the matched family's components: G8S, the "both" weights (support out of fold + quarter t-1's
    query rows, class-balanced halves; the first quarter falls back to the out-of-fold rows alone), certified
    (mixture_weights.weights: explore_x25) or EM (explore_x18.weights_weighted: explore_x23), then
    explore_x14_stack_hs.bcts and explore_x15_decoders.decoders' Wopt10."""
    comps = {}
    for p in parts:
        comps.update(p["components"])
    if rule not in ("certified", "em"):
        raise SystemExit(f"stand-in weights {rule!r}")
    label = "G8SWbothcert+BCTS" if rule == "certified" else "G8SWboth+BCTS"
    arm, kkt, fallback = {}, [], []
    for key in sorted(comps):
        t, rs, s = key.split("__")
        k3 = (t, int(rs), int(s))
        e = comps[key]
        ys, truth = e["ys"], e["truth"]
        o = [e["o"][n] for n in F.G8S]
        prev_key = f"{X18.previous(t)}__{rs}__{s}"
        if prev_key in comps:
            prev = comps[prev_key]
            w_s, w_p = X18.balanced(ys), X18.balanced(prev["truth"])
            problem = ([np.vstack([a, prev["q"][n]]) for a, n in zip(o, F.G8S)],
                       np.concatenate([ys, prev["truth"]]), np.concatenate([w_s / w_s.sum(), w_p / w_p.sum()]))
        else:
            fallback.append(key)
            problem = (o, ys, np.ones(len(ys)))
        if rule == "certified":
            w, cert = MW.weights(*problem)
            kkt.append(cert["kkt_support"])
        else:
            w = X18.weights_weighted(*problem)
        post_q = sum(wj * e["q"][n] for wj, n in zip(w, F.G8S))
        post_o = sum(wj * oo for wj, oo in zip(w, o))
        arm[k3] = C.decoders(X14.bcts(post_q, post_o, ys), truth, label, k3)[f"{label}+Wopt10"]
    info = {"episodes": len(arm), "fallback_episodes": fallback, "weights": rule,
            "max_kkt_support": max(kkt) if kkt else None, "em_stats": dict(X18.EM_STATS)}
    return arm, info


def base_order(rm: dict, sel: dict, d_star: dict, graph_free: bool) -> list[tuple[str, str, bool]]:
    """The base set in the development comparison's order (analyze_brace_frozen_dev.py: full set, part C, hsU, a1g):
    (name, family, graph)."""
    out = [(a, "b_plus", a not in bsr.NONGRAPH) for a in bsr.B_PLUS]
    out += [(f"{b}+{x}", "part_a", b.startswith("TGAR")) for b in A.BASES for x in ("D100", "D*")]
    for f in ("plain", "nfa"):
        name = F.PART_B_NAMES[f]
        out += [(f"{name}(tuned){arm[1:]}", "part_b", f in F.GRAPH_FAMILIES_B) for arm in sel["families"][f]["arms"]]
        out += [(f"{name}(default){arm[1:]}", "part_b", f in F.GRAPH_FAMILIES_B) for arm in F.B.FIXED_ARMS]
    out += [(f"TabPFN-{st}+{x}", "part_b", False) for st in F.B.TABPFN_STRUCTURES for x in ("Dinf", "D100", "D*")]
    out += [(f"v8:{b}+{x}", "v8", False) for b in ("Prec", "M2r") for x in ("D100", "D*")]
    out += [(f"TabPFN-{st}+{x}", "part_c", False) for st in F.STRUCTURES for x in ("Dinf", "D100", "D*", "Dbal")]
    u = {**F.DEV_D_STAR["hs_u"], **d_star.get("hs_u", {})}          # a structure declared missing every year: dev c
    out += [(f"x13:TabPFN-{st}+U{u[st]}", "hs_u", False) for st in F.STRUCTURES]
    out += [(f"x13:TabPFN-{st}+Uadapt30", "hs_u", False) for st in F.STRUCTURES]
    out += sorted((f"a1g:{b}+{x}", "a1g", True) for net in F.NETS_A1G for b in (f"{net}+R1", f"{net}+R2")
                  for x in ("D100", "D*"))
    return [row for row in out if not (graph_free and row[2])]


def source_of(name: str, family: str, graph: bool) -> str:
    if family != "b_plus":
        return SOURCE[family]
    if not graph:
        return SOURCE["b_plus_nongraph"]
    if name == "O":
        return SOURCE["b_plus_o"]
    return SOURCE["b_plus_hft" if name.startswith("HFT") else "b_plus_graph"]


def assemble(arms: dict, c_arms: dict, d_star: dict) -> dict:
    """Every arm with a c: the fixed-c arms the set holds and the D* arm, from the c-indexed predictions."""
    final = dict(arms)
    for family, bases in c_arms.items():
        fixed, fixed_name, star_name = STAR_FAMILIES[family]
        for base, slots in bases.items():
            for c in fixed:
                final[fixed_name(base, c)] = slots[c]
            c_star = d_star[family][base]
            final[star_name(base, c_star)] = slots[c_star]
    return final


def completeness(final: dict, expected: dict, keys: list, years: list[int]) -> dict:
    """Per expected arm: the episodes it lacks, the episodes whose predictions are unusable, the years it is complete
    in (every episode has a Macro-F1)."""
    out = {}
    for n in expected:
        eps = final.get(n, {})
        lacks = [k for k in keys if k not in eps]
        out[n] = {"missing": [C.ep_key(*k) for k in lacks],
                  "predictions_unusable": [C.ep_key(*k) for k in keys if k in eps and eps[k][0] is None],
                  "years_complete": [y for y in years if not any(int(k[0][:4]) == y for k in lacks)]}
    return out


def unexplained_arms(expected: dict, state: dict, final: dict, keys: list, declared: dict, graph_free: bool,
                     reads: dict) -> list:
    """The arms whose missing episodes are not exactly what the run map states. A graph arm of a graph_free_only run
    is not computed at all; every other arm must lack exactly the whole years in which an input it reads
    (reads[arm], arms_families.arm_inputs) is declared missing: no fewer (a declared input read after all) and no more
    (an arm skipped without a declaration)."""
    out = []
    for n in expected:
        if graph_free and expected[n]["graph"] and n not in final:
            continue
        lacks = set(state[n]["missing"])
        want_years = {y for f in reads[n] for y in declared.get(f, [])}
        want = {C.ep_key(*k) for k in keys if int(k[0][:4]) in want_years}
        if lacks != want:
            out.append(n)
    return out


def outputs(rm: dict, out_dir: Path) -> tuple[Path, Path]:
    """arms_<panel>.npz and .json, which are written once: an existing one stops the run before anything is done."""
    npz, target = out_dir / f"arms_{rm['panel']}.npz", out_dir / f"arms_{rm['panel']}.json"
    if npz.exists() or target.exists():
        raise SystemExit(f"{target.name} / {npz.name} exist in {out_dir}: a record is written once")
    return npz, target


def load_spec() -> tuple[dict, str]:
    """fdic_eval/arms_spec.json (the comparison sets fixed before evaluation, see arms_spec.py) and its sha256."""
    path = Path(__file__).resolve().parent / "arms_spec.json"
    if not path.exists():
        raise SystemExit(f"{path}: missing")
    return json.loads(path.read_text(encoding="utf-8")), C.sha256_file(path)


def check_spec(rm: dict, sel: dict, selected_sha256: str) -> str:
    """The run must match fdic_eval/arms_spec.json: the comparison sets (at the development D*; a panel_best U*
    renames one hsU arm), the D* table, part B's development selection and, in mode run, brace's package
    (MANIFEST.sha256). Returns the spec's sha256."""
    spec, spec_sha = load_spec()
    registered = {"base": [n for n, _, _ in base_order(rm, sel, {}, False)], "matched": F.matched_names(False),
                  "b13": list(bsr.B)}
    wrong = [what for what, bad in (
        ("the comparison sets", registered != spec["sets"]),
        ("the D* table", F.DEV_D_STAR != spec["d_star"]),
        ("part B's selection (selected.json sha256)", selected_sha256 != spec["part_b_selected"]["sha256"]),
        ("the brace package (run map brace.manifest_sha256)",
         rm["brace"]["mode"] == "run" and rm["brace"]["manifest_sha256"] != spec["brace"]["manifest_sha256"])) if bad]
    if wrong:
        raise SystemExit(f"not arms_spec.json's: {', '.join(wrong)}")
    return spec_sha


def check_parts(parts: list[dict], modules: dict, env: dict) -> dict[str, str]:
    """The year workers ran the merge's code (every imported module's sha256) in the merge's environment, and a file
    read by two of them is the same file. Returns every input's sha256."""
    for p in parts:
        if p["modules"] != modules:
            diff = sorted(k for k in set(p["modules"]) | set(modules) if p["modules"].get(k) != modules.get(k))
            raise SystemExit(f"year {p['year']} ran other code: {diff}")
        if p["environment"] != env:
            diff = sorted(k for k in set(env) | set(p["environment"]) if env.get(k) != p["environment"].get(k))
            raise SystemExit(f"year {p['year']} ran in another environment: {diff}")
    inputs: dict[str, str] = {}
    for p in parts:
        for k, v in p["inputs"].items():
            if inputs.setdefault(k, v) != v:
                raise SystemExit(f"{k}: year {p['year']} read {v[:12]}, another year read {inputs[k][:12]}")
    return inputs


def cmd_merge(args) -> None:
    rm = C.load_runmap(args.runmap)
    work, out_dir = Path(args.work), Path(args.out)
    npz, target = outputs(rm, out_dir)
    started = time.monotonic()
    graph_free = bool(rm.get("graph_free_only", False))
    parts = []
    for y in rm["years"]:
        p = pickle.loads(year_file(work, y).read_bytes())
        if p["runmap_sha256"] != rm["_sha256"] or p["year"] != y:
            raise SystemExit(f"{year_file(work, y)}: written from another run map")
        parts.append(p)
    modules = C.module_hashes()
    env = C.environment()
    inputs = check_parts(parts, modules, env)
    merge_inputs = C.Inputs()
    sel = F.selected(rm, merge_inputs)
    for k, v in merge_inputs.sha.items():
        if inputs.setdefault(k, v) != v:
            raise SystemExit(f"{k}: the merge read {v[:12]}, a year worker read {inputs[k][:12]}")
    spec_sha = check_spec(rm, sel, merge_inputs.sha256(C.resolve(rm["part_b"]["selected"])))
    arms, c_arms, episodes = {}, {}, {}
    for p in parts:
        for name, eps in p["arms"].items():
            slot = arms.setdefault(name, {})
            if set(slot) & set(eps):
                raise SystemExit(f"{name}: an episode from two years")
            slot.update(eps)
        for family, bases in p["c_arms"].items():
            for base, cs in bases.items():
                for c, eps in cs.items():
                    c_arms.setdefault(family, {}).setdefault(base, {}).setdefault(c, {}).update(eps)
        episodes.update(p["episodes"])
    keys = C.episodes_of(rm["years"])
    d_star, panel_best = choose_d_star(c_arms, rm.get("d_star_mode", "fixed"), keys)
    final = assemble(arms, c_arms, d_star)
    info: dict = {}
    for name, spec in stand_ins(rm).items():
        if rm["years"] != list(C.YEARS_ALLOWED):
            raise SystemExit("a brace stand-in needs the four years (quarter t-1's rows cross the years)")
        final[name], info[name] = stand_in(parts, spec["weights"])
    expected: dict = {}                     # every arm of the development sets (a graph-free run computes a part)
    for name, family, graph in base_order(rm, sel, d_star, False):
        expected[name] = {"set": "base", "family": family, "graph": graph, "source": source_of(name, family, graph)}
    for name in F.matched_names(False):
        graph = name.startswith(tuple(F.T_COMPONENTS)) or name.startswith("A:TGAR")
        expected[name] = {"set": "matched", "family": "matched", "graph": graph, "source": SOURCE["matched"],
                          "development_names": F.matched_dev_names(name)}
    expected["brace"] = {"set": "brace", "family": "brace", "graph": False,
                      "source": SOURCE["brace_run" if rm["brace"]["mode"] == "run" else "brace_stand_in"],
                      **({"stand_in": info["brace"]} if "brace" in info else {})}
    if "v4" in rm:
        expected["v4"] = {"set": "v4", "family": "report", "graph": rm["v4"].get("graph", True),
                          "source": SOURCE["v4"], "arm": rm["v4"]["arm"]}
    for name, spec in rm.get("report_arms", {}).items():
        if spec.get("mode") == "stand_in":
            expected[name] = {"set": "report", "family": "brace", "graph": False, "source": SOURCE["brace_stand_in"],
                              "stand_in": info[name]}
        else:
            expected[name] = {"set": "report", "family": "report", "graph": spec.get("graph", True),
                              "source": SOURCE["v4"], "arm": spec["arm"]}
    sets = {"base": [n for n in expected if expected[n]["set"] == "base"],
            "matched": [n for n in expected if expected[n]["set"] == "matched"],
            "b13": list(bsr.B)}
    declared = F.check_declared(rm)
    reads = {n: sorted(F.arm_inputs(rm, n, expected[n]["family"])) for n in expected}
    state = completeness(final, expected, keys, rm["years"])
    not_computed = sorted(n for n in expected if n not in final)
    partial = {n: v["missing"] for n, v in state.items() if n in final and v["missing"]}
    unexplained = unexplained_arms(expected, state, final, keys, declared, graph_free, reads)
    if unexplained:
        raise SystemExit(f"arms whose missing episodes are not exactly their declared inputs' years: {unexplained}")
    order = [n for n in expected if n in final]                  # every arm computed in at least one episode
    registry = {n: expected[n] for n in order}
    extra = sorted(set(final) - set(expected))
    arrays: dict = {}
    for t, rs, s in keys:
        rows = []
        for n in order:
            got = final[n].get((t, rs, s))
            n_q = len(episodes[(t, s)][0])
            rows.append(np.full(n_q, -1, np.int8) if got is None or got[0] is None else got[0].astype(np.int8))
        arrays[f"pred__{C.ep_key(t, rs, s)}"] = np.stack(rows)
    for (t, s), (query, truth) in sorted(episodes.items()):
        arrays[f"query__{t}__{s}"] = query
        arrays[f"truth__{t}__{s}"] = truth
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = rm["panel"]
    outputs(rm, out_dir)                                           # checked again right before writing
    np.savez_compressed(npz, **arrays)
    for name in order:
        registry[name]["episodes"] = {C.ep_key(*k): [final[name][k][1], final[name][k][2]]
                                      for k in keys if k in final[name]}
        registry[name]["years_complete"] = state[name]["years_complete"]
        registry[name]["episodes_missing"] = state[name]["missing"]
        registry[name]["predictions_unusable"] = state[name]["predictions_unusable"]
        registry[name]["shared_across_model_seeds"] = name == "O"
        registry[name]["reads_declarable"] = reads[name]
    record = {
        "panel": panel, "years": rm["years"], "graph_free_only": graph_free, "declared_missing": declared,
        "declared_evidence": {str(p["year"]): p["declared_evidence"] for p in parts},
        "arms_spec_sha256": spec_sha,
        "run_map": {"path": rm["_path"], "sha256": rm["_sha256"],
                    "content": {k: v for k, v in rm.items() if not k.startswith("_")}},
        "arm_order": order, "arms": registry, "not_computed": not_computed, "incomplete_arms": partial,
        "predictions_unusable": {n: v["predictions_unusable"] for n, v in state.items() if v["predictions_unusable"]},
        "sets": sets, "graph": {n: v["graph"] for n, v in expected.items()},
        "not_in_any_set": extra, "d_star_mode": rm.get("d_star_mode", "fixed"), "d_star": d_star,
        "d_star_panel_best": panel_best, "episodes": [C.ep_key(*k) for k in keys],
        "prediction_rows": "pred__<t>__<rs>__<s>: one row per arm_order entry; -1 where the arm lacks the episode "
                           "or its predictions are unusable",
        "checks": {str(p["year"]): p["tally"] for p in parts},
        "worker_seconds": {str(p["year"]): p["seconds"] for p in parts},
        "inputs_sha256": dict(sorted(inputs.items())), "modules_sha256": modules, "environment": env,
        "arrays_sha256": C.sha256_file(npz), "merge_seconds": round(time.monotonic() - started, 1)}
    target.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(target), "arms": len(order), "base": len(sets["base"]),
                      "matched": len(sets["matched"]), "episodes": len(keys), "not_computed": len(not_computed),
                      "incomplete": sorted(partial), "predictions_unusable": sorted(record["predictions_unusable"]),
                      "d_star_differs_from_panel_best": {f"{f}/{b}": v["c"] for f, bs in panel_best.items()
                                                         for b, v in bs.items() if v["c"] != d_star[f][b]}},
                     indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ run
def cmd_run(args) -> None:
    rm = C.load_runmap(args.runmap)
    outputs(rm, Path(args.out))                     # an existing record stops the run before the years start
    F.check_declared(rm)                            # so do a bad declaration and a run the spec would refuse
    pre = C.Inputs()
    check_spec(rm, F.selected(rm, pre), pre.sha256(C.resolve(rm["part_b"]["selected"])))
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pending = [y for y in rm["years"] if not (args.reuse and year_file(work, y).exists())]
    running, failed = [], []
    while pending or running:
        while pending and len(running) < args.jobs:
            y = pending.pop(0)
            log = open(work / f"arms_year_{y}.log", "w", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "year",
                                     str(Path(args.runmap).resolve()), "--year", str(y), "--work", str(work)],
                                    stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT))
            running.append((y, proc, log))
            print(f"year {y} started (pid {proc.pid})", flush=True)
        time.sleep(5)
        for item in list(running):
            y, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"year {y} ended with {proc.returncode}", flush=True)
                if proc.returncode != 0:
                    failed.append(y)
    if failed:
        for y in failed:
            tail = (work / f"arms_year_{y}.log").read_text(encoding="utf-8").splitlines()[-15:]
            print(f"--- year {y} log tail ---", *tail, sep="\n")
        raise SystemExit(f"years {failed} failed")
    cmd_merge(args)


def main(argv: list[str] | None = None) -> None:
    C.module_hashes()                   # the code as imported; the records' hashes are checked against it
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "year", "merge"):
        p = sub.add_parser(name)
        p.add_argument("runmap", type=Path)
        p.add_argument("--work", type=Path, required=True)
        if name != "year":
            p.add_argument("--out", type=Path, required=True)
        if name == "year":
            p.add_argument("--year", type=int, required=True)
        if name == "run":
            p.add_argument("--jobs", type=int, default=2)
            p.add_argument("--reuse", action="store_true", help="keep year files already in --work")
    args = ap.parse_args(argv)
    if any(os.environ.get(v) != "4" for v in THREAD_VARIABLES):
        # workers and merge (stand-in weights, BCTS, decoders) all use 4 threads; the merge compares environments
        raise SystemExit(f"set {', '.join(THREAD_VARIABLES)} to 4 before arms.py {args.cmd}")
    {"run": cmd_run, "year": cmd_year, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
