"""The arms of one year of one panel. Each family follows the development code path named below and calls the
development functions themselves (imported by fdic_common); the glue here reads the files the run map names in place
of the development scripts' fixed paths and hash pins. Per arm and episode (t, rs, s): the query predictions (int8, in
part A's query__<t>__<s> order), Macro-F1 and accuracy (build_strength_report.macro_f1, summed left to right; O: its
own sklearn scorer). Nothing here writes a file.

  nongraph  B+ persistence, persistence+R, support_LR, P and the v4 report arm: the saved predictions (the non-graph
            baselines run on the development panel, the frozen v4 runner on FDIC) re-scored equal to their record (and
            its prediction sha256), and equal (prediction sha256) to part A's record copies.
  graph     TGAR / GCN / GAT: build_strength_report.rescore on the evaluator's record (its seed pairing and non-graph
            copies checked as build_strength_report.join does), predictions from its npz; HFT:
            bootstrap_strength.record_cells on the eval records, predictions from the export (manifest checked),
            re-scored equal to the eval record; O: the fill run's saved predictions, re-scored with O's own scorer.
  part_a    A1: part A's saved b+D<c> predictions re-scored against its record (analyze_step4a.recompute) and MAP-EM
            recomputed with analyze_step4a.map_em (differing banks counted).
  part_b    analyze_step4b.check_record, the final runs of the development selected.json (no search on FDIC), every
            used prediction re-scored against the run's scores, MAP-EM recomputed, analyze_step4b.r2_refit agreement;
            names from analyze_step4b.part_b_episodes.
  v8        the Prec / M2r +D<c> predictions of v8 tier 1 (FDIC: the components run) against its cell scores.
  part_c    analyze_step4c.check_record / check_source_prior / em_with_source, +Dbal = analyze_step4c.balanced.
  hs_u      explore_x13_hs_uniform.decode_uniform on part C's posteriors (every U<c>, Uadapt30).
  a1g       complete_partA_graph_nets.load_logp / arms_of, with its agreement checks.
  matched   explore_x14_stack_hs's components (lines 149-173) -> explore_x14_stack_hs.bcts ->
            explore_x15_decoders.decoders (Wopt10); SLP0 / SLPr from analyze_v8.sl_model / own_oof on analyze_v8.Nodes
            (explore_x16 / x21), Gplain from analyze_v7.scaled_lr (explore_x20 / x21), TabPFN-hssl as explore_x23.
Arms with a D* keep every c (c_arms); the merge picks D* (the development c, or the panel's best).

A producer failure that cannot be repaired is declared in the run map, never inferred:
"declared_missing": {<input>: {"years": [...], "reason": "..."}} with <input> a file of the run map (not part_a) or
one of DECLARABLE, each for the years it fails in (check_declared has the rules). The families skip exactly the arms
that read a declared input in that year (a matched arm: when one of its components does; arm_inputs is the same map,
which the merge checks every arm against); any other missing input stops the run. Only a failure may be declared:
before a year is computed, the year is run once per declared input with that one declaration withdrawn, up to the last
family that reads the input, and must fail in a family that reads it (declared_evidence). An HFTCRNet (year, arm)
whose exported predictions the export's manifest marks unusable keeps its evaluation record's Macro-F1 and accuracy,
without predictions (the bootstrap leaves it out of that year, as bootstrap_strength does).
"""
from __future__ import annotations

import json
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

import fdic_common as C
from fdic_common import A, A8, AV, B, BS, CPG, S, X14, X17, X23, bsr

X9B = X14.X9B
NETS_A1G = CPG.NETS                                   # HFT, GCN, GAT
PART_B_NAMES = {"plain": "LGBM", "nfa": "LGBM+NFA"}
GRAPH_FAMILIES_B = ("nfa",)                           # LightGBM on neighbour features reads the graph
STRUCTURES = tuple(S.STRUCTURES)                      # hs1, hs2
X15_COMPONENTS = ("SLPT0", "M2_0", "TR2", "SLPTr", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hs2")
"""explore_x14_stack_hs's q / o dict (hs2 with the hs1_hs2 tag): every one raw and +BCTS is a matched arm."""
T_COMPONENTS = frozenset(X17.TGAR_COMPONENTS)         # TR2, SLPT0, SLPTr: read TGAR
G8S = tuple(X23.STACKS["G8S"])                        # brace's nine components, in its order
DEV_D_STAR = {
    "part_a": {"persistence+R": "300", "support_LR": "300", "P": "1000", "M2": "300", "TGAR+R1": "300",
               "TGAR+R2": "300"},
    "part_b": {"sl": "300", "lag": "100"},
    "v8": {"Prec": "1000", "M2r": "300"},
    "part_c": {"hs1": "inf", "hs2": "inf"},
    "hs_u": {"hs1": "1000", "hs2": "1000"},
    "a1g": {"HFT+R1": "300", "HFT+R2": "300", "GCN+R1": "1000", "GCN+R2": "300", "GAT+R1": "300", "GAT+R2": "100"},
}
"""Each base's development D* (the c with the best mean Macro-F1 over the 144 development episodes, ties -> the larger
c): reports/baseline_completion/partA_recomputed.json, partB_reading.json (TabPFN), X2 (v8), partC_reading.json,
X14's U*, partA_graph_nets.json. d_star_mode "fixed" (the default) reads every panel at these c."""


def matched_names(graph_free: bool) -> list[str]:
    """The 33 distinct matched arms (Wopt10) in a fixed order; graph-free: without the ones that read TGAR (25)."""
    out = [f"A:{b}+Wopt10" for b in X9B.BASES if not (graph_free and b.startswith("TGAR"))]
    for comp in X15_COMPONENTS:
        if graph_free and comp in T_COMPONENTS:
            continue
        out += [f"{comp}+Wopt10", f"{comp}+BCTS+Wopt10"]
    out += ["T2+BCTS+Wopt10", "SLP0+Wopt10", "SLP0+BCTS+Wopt10", "SLPr+Wopt10", "SLPr+BCTS+Wopt10",
            "Gplain+Wopt10", "Gplain+BCTS+Wopt10", "TabPFN-hssl+Wopt10", "TabPFN-hssl+BCTS+Wopt10"]
    return out


def matched_dev_names(name: str) -> list[str]:
    """The development comparison's names of a matched arm (analyze_brace_frozen_dev.py: x15 under both tags, x16,
    x20_grid, x23)."""
    if name.startswith(("SLP0", "SLPr")):
        return [f"x16:{name}"]
    if name.startswith("Gplain"):
        return [f"x20_grid:{name}"]
    if name.startswith("TabPFN-hssl"):
        return [f"x23:{name}"]
    if name.startswith("TabPFN-hs2"):
        return [f"x15_hs1_hs2:{name}"]
    return [f"x15_hs1:{name}", f"x15_hs1_hs2:{name}"]


def component_is_graph(name: str) -> bool:
    return name in T_COMPONENTS


DECLARABLE = ("b_plus.gnn.GCN", "b_plus.gnn.GAT", "b_plus.hft", "b_plus.o_fill", "a1g.HFT", "a1g.GCN", "a1g.GAT", "nodes",
              "brace")
"""Besides the run map's files (not part_a). TGAR is not declarable: part A's runner reads the TGAR export and every
year's TGAR evaluation (eval_tgar), and the bank order (ids) and a1g's positive control read the export, so without
TGAR nothing can be computed (part A defines every episode)."""
PROBE_FAILURES = (SystemExit, OSError, KeyError, ValueError, IndexError, EOFError, AssertionError, RuntimeError,
                  zipfile.BadZipFile)
"""What a failed input raises when the families read it: a check's SystemExit, a missing or unreadable file, a missing
array or field, malformed contents, a development function's own refusal (complete_partA_graph_nets.lr_proba raises
RuntimeError when a logistic regression does not converge). A C.CodeFault (a RuntimeError: a guard of this package that
no input can trip) is re-raised, and anything else (a TypeError, say) is a fault of the code: both stop the run."""
FAMILY_ORDER = ("nongraph", "graph_evals", "a1g", "brace_run", "part_a", "part_b", "v8", "part_c", "hs_u", "matched")
"""run_year's order of the fam_<name> functions. a1g and brace read nothing the later families compute: they come right
after the graph evaluations, so that a probe of their inputs stops early."""
FAMILY_NOTE = "arms family: "
"""The note run_year adds to an exception raised inside a family (failure_site reads it)."""


def reader_families(rm: dict) -> dict[str, set[str]]:
    """Every input a family reads (declarable or not) -> the families that read it in this run map when it is not
    declared: directly, or through a file whose record links to it (Year.file loads a link target in the family that
    loads the linking file). The families' reads, restated: run_year checks every year's actual reads against it."""
    graph = not rm.get("graph_free_only", False)
    out: dict[str, set[str]] = defaultdict(set)

    def add(family: str, *keys: str) -> None:
        for k in keys:
            out[k].add(family)
    add("nongraph", rm["b_plus"]["nongraph"]["file"])            # v4 and the report arms: the same file
    if graph:
        add("graph_evals", "b_plus.gnn.GCN", "b_plus.gnn.GAT", "b_plus.hft", "b_plus.o_fill")
        add("a1g", *(f"a1g.{net}" for net in NETS_A1G))
    if rm["brace"]["mode"] == "run":
        add("brace_run", "brace", rm["brace"]["cpu_file"], rm["brace"]["tab_file"])
    add("part_b", *(f"part_b_{f}" for f in B.FAMILIES if graph or f not in GRAPH_FAMILIES_B),
        *(f"tabpfn_{st}" for st in B.TABPFN_STRUCTURES))
    add("v8", rm["v8_matched"]["file"])
    for family in ("part_c", "hs_u"):
        add(family, *(f"part_c_{st}" for st in STRUCTURES))
    for comp in X15_COMPONENTS + ("SLP0", "SLPr", "Gplain", "TabPFN-hssl"):
        if graph or comp not in T_COMPONENTS:
            add("matched", *component_inputs(rm, comp))
    add("matched", *rm.get("fold_checks", []))
    changed = True
    while changed:                                    # the readers of a file read the files it links to
        changed = False
        for name, spec in rm["files"].items():
            for other in spec.get("links", {}).values():
                if not out[name] <= out[other]:
                    out[other] |= out[name]
                    changed = True
    return {k: v for k, v in out.items() if v}


def last_reader(rm: dict, key: str) -> str | None:
    """The last family (FAMILY_ORDER) that reads `key` in this run map; None when none does."""
    families = reader_families(rm).get(key)
    return max(families, key=FAMILY_ORDER.index) if families else None


def check_declared(rm: dict) -> dict[str, list[int]]:
    """The run map's declared_missing, every key, year and reason checked (a typo must not skip anything silently);
    returns {input: sorted years}. Each input is declared for the years it fails in, a1g's exports and brace too (what
    cannot be repaired is missing in that year). An input must be one this run map reads (reader_families: not a graph
    input of a graph_free_only run, not brace but in mode run) and whose source it configures. A file whose record links
    to a declared file must itself be declared in those years (its link cannot be checked; nothing is inferred), and brace
    in every year its stage-1a or 1b file is (it reads them)."""
    raw = rm.get("declared_missing") or {}
    allowed = declarable(rm)
    readers = reader_families(rm)
    brace = rm["brace"]
    declared = {}
    for key, spec in raw.items():
        if key not in allowed:
            raise SystemExit(f"declared_missing: {key!r} is not a declarable input ({sorted(allowed)})")
        if not isinstance(spec, dict) or set(spec) != {"years", "reason"} or not str(spec["reason"]).strip():
            raise SystemExit(f'declared_missing: {key!r} must be {{"years": [...], "reason": "<why it failed>"}}')
        years = spec["years"]
        if not years or any(y not in rm["years"] for y in years) or len(set(years)) != len(years):
            raise SystemExit(f"declared_missing: {key!r} years {years} are not distinct years of the run map")
        if key == "brace" and brace["mode"] != "run":
            raise SystemExit("declared_missing: brace is declarable in mode run only (a stand-in follows its components)")
        if not readers.get(key):
            raise SystemExit(f"declared_missing: {key!r} is not read by this run map (graph_free_only, or no family "
                             "reads it)")
        declared_paths(rm, key, years[0])             # its source is configured
        declared[key] = sorted(years)
    links = {name: list(spec.get("links", {}).values()) for name, spec in rm["files"].items()}
    if brace["mode"] == "run":
        links["brace"] = [brace["cpu_file"], brace["tab_file"]]
    for name, targets in links.items():
        for other in targets:
            lacking = sorted(set(declared.get(other, [])) - set(declared.get(name, [])))
            if lacking:
                how = "reads" if name == "brace" else "links to"
                raise SystemExit(f"declared_missing: {name} {how} {other}, declared missing in {lacking}; "
                                 f"declare {name} in those years too")
    return declared


def declared_paths(rm: dict, key: str, year: int) -> list:
    """The files a declarable input would be read from in `year` (the evidence of a declaration)."""
    try:
        return _declared_paths(rm, key, year)
    except (KeyError, TypeError):
        raise SystemExit(f"declared_missing: {key!r}: the run map configures no source for it") from None


def _declared_paths(rm: dict, key: str, year: int) -> list:
    if key in rm["files"]:
        spec = rm["files"][key]
        d, stem = C.resolve(spec["dir"]), spec["stem"].format(y=year)
        return [d / f"{stem}.json", d / f"{stem}_arrays.npz"]
    bp = rm["b_plus"]
    if key.startswith("b_plus.gnn."):
        p = C.resolve(bp["gnn"][key.split(".")[-1]])
        return [p, p.with_suffix(".npz")]
    if key == "b_plus.hft":
        preds = [C.resolve(p) for p in bp["hft"]["preds"]]
        return [C.resolve(p) for p in bp["hft"]["evals"]] + preds + [p.with_suffix(".json") for p in preds]
    if key == "b_plus.o_fill":
        root = C.resolve(bp["o_fill"])
        return [root / f"{t}_s{s}" / f for t in C.quarters_of(year) for s in C.SUPPORT_SEEDS
                for f in ("run_record.json", "query_predictions.npz")]
    if key.startswith("a1g."):
        stem = C.resolve(rm["a1g"]["dir"]) / rm["a1g"]["stem"].format(net=key.split(".")[1])
        return [stem.with_suffix(".json"), stem.with_suffix(".npz")]
    if key == "nodes":
        n = rm["nodes"]
        return [C.resolve(n["dir"]) / n["pattern"].format(q=A8.previous_quarter(t)) for t in C.quarters_of(year)]
    if key == "brace":
        d, stem = C.resolve(rm["brace"]["dir"]), rm["brace"].get("stem", "brace_frozen")
        return [d / f"{stem}.json", d / f"{stem}_arrays.npz"]
    raise SystemExit(f"declared_missing: no paths known for {key!r}")


def link_exemption(rm: dict, declared: dict, key: str, year: int) -> str | None:
    """Why `key` is not probed on its own in `year`, or None: a file whose record names another file's arrays (its
    link) cannot be read while that file is declared (check_declared requires it declared too), and brace cannot be read
    while its stage-1a / 1b file is declared."""
    if key in rm["files"]:
        for field, other in rm["files"][key].get("links", {}).items():
            if year in declared.get(other, []):
                return f"not probed: its record's {field} names {other}, declared missing in {year}"
    if key == "brace" and rm["brace"]["mode"] == "run":
        for other in (rm["brace"]["cpu_file"], rm["brace"]["tab_file"]):
            if year in declared.get(other, []):
                return f"not probed: brace reads {other}, declared missing in {year}"
    return None


def withdrawn(rm: dict, key: str, year: int) -> dict:
    """The probe's run map: `year` alone, with every declaration of that year but `key`'s."""
    keep = {k: {**v, "years": [year]} for k, v in rm["declared_missing"].items() if k != key and year in v["years"]}
    return {**rm, "years": [year], "declared_missing": keep}


def probe_year(rm: dict, year: int, until: str) -> C.Inputs:
    """The year's families on `rm` up to the family `until` (nothing kept, nothing written); returns what they read."""
    inputs = C.Inputs()
    run_year(rm, year, inputs, (), until=until)
    return inputs


def _in_root(filename: str) -> bool:
    """A frame's file is this package's or the development code's (not a library's, not a frozen module's)."""
    try:
        p = Path(filename)
        return p.is_file() and p.resolve().is_relative_to(C.ROOT)
    except (OSError, ValueError):
        return False


def failure_site(e: BaseException) -> dict:
    """Where a probe failed: the family (run_year's note; None before the families: part A, the bank order), the
    innermost frame in this package or the development code, and the innermost frame of all."""
    notes = [n[len(FAMILY_NOTE):] for n in getattr(e, "__notes__", ()) if n.startswith(FAMILY_NOTE)]
    frames = traceback.extract_tb(e.__traceback__)
    ours = [fs for fs in frames if _in_root(fs.filename)]

    def at(fs) -> str:
        return f"{Path(fs.filename).name}:{fs.name}:{fs.lineno}"
    return {"family": notes[0] if notes else None, "at": at(ours[-1]) if ours else None,
            "raised_in": at(frames[-1]) if frames else None}


def declared_evidence(rm: dict, declared: dict, year: int, probe=probe_year) -> dict:
    """For every input declared missing in `year`: its reason, what is on disk (each path's sha256, None when absent)
    and the failure it is declared for. Only a failure may be declared: the year is run with that one declaration
    withdrawn (the year's other declarations kept), up to the last family that reads the input, and must fail there
    with one of PROBE_FAILURES, in a family that reads the input; the failure and its site are recorded. A year that
    runs through, fails in a family that does not read the input (or before the families), or does not read it at all
    stops the run; a C.CodeFault propagates. Not probed (recorded why): a file whose link target is declared that year,
    and brace when its stage-1a / 1b file is (see link_exemption)."""
    readers = reader_families(rm)
    out = {}
    for key, years in declared.items():
        if year not in years:
            continue
        paths = declared_paths(rm, key, year)
        ev = {"reason": rm["declared_missing"][key]["reason"],
              "paths": {str(p): (C.sha256_file(p) if p.is_file() else None) for p in paths}}
        exempt = link_exemption(rm, declared, key, year)
        if exempt:
            ev["probe"] = exempt
            out[key] = ev
            continue
        trial = withdrawn(rm, key, year)
        try:
            check_declared(trial)
        except SystemExit as e:
            raise SystemExit(f"declared_missing: {key} {year} cannot be probed on its own ({e})") from None
        until = last_reader(rm, key)
        try:
            read = probe(trial, year, until)
        except C.CodeFault:
            raise
        except PROBE_FAILURES as e:
            site = failure_site(e)
            if site["family"] not in readers[key]:
                where = site["family"] or "no family (before the families)"
                raise SystemExit(f"declared_missing: {key} {year}: the year fails without the declaration, but in "
                                 f"{where}, which does not read {key}: {type(e).__name__}: {e}"[:900]) from None
            ev["probe"] = f"fails without the declaration: {type(e).__name__}: {e}"[:600]
            ev["probe_failed_at"] = site
            ev["probe_until"] = until
        else:
            if not {C.Inputs.name(p) for p in paths} & set(read.sha):
                raise SystemExit(f"declared_missing: {key} {year}: not read in {year} with the year's other "
                                 "declarations (they skip every arm that reads it); only an input the run would read "
                                 "may be declared")
            raise SystemExit(f"declared_missing: {key} {year}: the year runs through with {key} read (the year's "
                             "other declarations kept); only a failure the run would otherwise hit may be declared")
        out[key] = ev
    return out


def declarable(rm: dict) -> set[str]:
    return (set(rm["files"]) - {"part_a"}) | set(DECLARABLE)


def arm_inputs(rm: dict, name: str, family: str) -> set[str]:
    """The declarable inputs an arm reads, by its family (the families' skips, restated: the merge requires every arm
    to lack exactly the years in which one of them is declared). Part A and TGAR are not declarable: an arm built from
    them alone reads nothing declarable."""
    return _reads(rm, name, family) & declarable(rm)


def _reads(rm: dict, name: str, family: str) -> set[str]:
    if family == "b_plus":
        if name in bsr.NONGRAPH:
            return {rm["b_plus"]["nongraph"]["file"]}
        if name == "O":
            return {"b_plus.o_fill"}
        net = name.split("_")[0].split("+")[0]
        return {"HFT": {"b_plus.hft"}, "TGAR": set()}.get(net, {f"b_plus.gnn.{net}"})
    if family == "part_a":
        return set()
    if family == "part_b":
        if name.startswith("TabPFN-"):
            return {f"tabpfn_{name.split('+')[0].removeprefix('TabPFN-')}"}
        return {"part_b_nfa" if name.startswith(PART_B_NAMES["nfa"]) else "part_b_plain"}
    if family == "v8":
        return {rm["v8_matched"]["file"]}
    if family in ("part_c", "hs_u"):
        return {f"part_c_{name.removeprefix('x13:').split('+')[0].removeprefix('TabPFN-')}"}
    if family == "a1g":
        return {f"a1g.{name.removeprefix('a1g:').split('+')[0]}"}
    if family == "matched":
        return {f for comp in label_components(name.removesuffix("+Wopt10")) for f in component_inputs(rm, comp)}
    if family == "brace":
        if rm["brace"]["mode"] == "run" and name == "brace":
            return {"brace"}
        return {f for comp in G8S for f in component_inputs(rm, comp)}      # a stand-in: the G8S components
    if family == "report":
        return {rm["b_plus"]["nongraph"]["file"]}                         # v4, v1-v3 (fam_nongraph enforces it)
    raise SystemExit(f"{name}: no inputs known for the family {family!r}")


def selected(rm: dict, inputs: C.Inputs) -> dict:
    """Part B's development selection (selected.json); its sha256 must be selected_sha256 when the run map pins it."""
    path = C.resolve(rm["part_b"]["selected"])
    pin = rm["part_b"].get("selected_sha256")
    if pin is not None and inputs.sha256(path) != pin:
        raise SystemExit(f"{path}: not the pinned selection {pin[:12]}")
    return inputs.read_json(path)


def component_inputs(rm: dict, comp: str) -> list[str]:
    """The declarable inputs a matched component reads."""
    comps = rm["components"]
    if comp in ("SLP0", "SLPr"):
        return [comps["P0_all" if comp == "SLP0" else "Prec_all"]["file"], "nodes", rm["nodes"]["recorded"]["file"]]
    q = comps[comp]["q"]
    return [q["refit_local"]["file"] if "refit_local" in q else q["file"], comps[comp]["o"]["file"]]


def label_components(label: str) -> tuple[str, ...]:
    """The components one calibrated posterior of the matched family is built from (A:<base>: part A only)."""
    if label.startswith("A:"):
        return ()
    if label == "T2+BCTS":
        return tuple(X9B.STACKS["T2"])
    return (label.removesuffix("+BCTS"),)


# ------------------------------------------------------------------------------------------------ one year
class Store:
    """name -> (t, rs, s) -> (prediction int8, Macro-F1, accuracy); c_arms: family -> base -> c -> the same."""

    def __init__(self):
        self.arms: dict = defaultdict(dict)
        self.c_arms: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    @staticmethod
    def scored(pred, truth, where: str, expect=None, scorer=C.score) -> tuple:
        pred = C.check_pred(pred, len(truth), where)
        mf1, acc = scorer(pred, truth)
        if expect is not None and (mf1, acc) != tuple(expect):
            raise SystemExit(f"{where}: re-scored ({mf1!r}, {acc!r}), the record has {tuple(expect)!r}")
        return pred, mf1, acc

    def put(self, name: str, k3: tuple, pred, truth, where: str, expect=None, scorer=C.score) -> tuple:
        if k3 in self.arms[name]:
            raise C.CodeFault(f"{name} {k3}: given twice")
        self.arms[name][k3] = self.scored(pred, truth, where, expect, scorer)
        return self.arms[name][k3]

    def put_c(self, family: str, base: str, c: str, k3: tuple, pred, truth, where: str, expect=None) -> tuple:
        slot = self.c_arms[family][base][c]
        if k3 in slot:
            raise C.CodeFault(f"{family} {base} D{c} {k3}: given twice")
        slot[k3] = self.scored(pred, truth, where, expect)
        return slot[k3]

    def put_unusable(self, name: str, k3: tuple, mf1: float, acc: float) -> None:
        """An episode whose Macro-F1 and accuracy come from its record but whose predictions are unusable."""
        if k3 in self.arms[name]:
            raise C.CodeFault(f"{name} {k3}: given twice")
        self.arms[name][k3] = (None, float(mf1), float(acc))


class Year:
    """One year of one panel: the run map's files (loaded on first use: record, expectations and links checked) and
    part A's episodes, which every arm is scored on. `reads` records which family (run_year sets `family`) queried or
    loaded each input; a declarable input queried or loaded by a family reader_families does not give it is a
    C.CodeFault on the spot (a probe's stopping point relies on that table)."""

    def __init__(self, rm: dict, year: int, inputs: C.Inputs):
        self.rm, self.year, self.inputs = rm, year, inputs
        self.graph_free = bool(rm.get("graph_free_only", False))
        self.declared = check_declared(rm)
        self.files: dict[str, C.YearFile] = {}
        self._memo: dict = {}
        self.tally: dict = defaultdict(lambda: defaultdict(int))
        self.family: str | None = None
        self.reads: dict[str, set] = defaultdict(set)
        self._readers, self._declarable = reader_families(rm), declarable(rm)
        self.part_a = self.file("part_a")
        self.cells_a = self.part_a.cells()
        if set(self.cells_a) != set(self.episodes()):
            raise SystemExit(f"part_a {year}: its cells are not the year's 36 episodes")

    def _read(self, key: str) -> None:
        """Record who reads `key`; inside run_year (a family set), a declarable input must be one of its reads."""
        if self.family is not None and key in self._declarable and self.family not in self._readers.get(key, set()):
            raise C.CodeFault(f"{key}: read in the family {self.family}, which reader_families does not give it "
                              f"(its readers: {sorted(self._readers.get(key, set()))})")
        self.reads[key].add(self.family)

    def missing(self, key: str, year: int | None = None) -> bool:
        """Is `key` declared missing (run map declared_missing) in this year? Counted in the tally when it is."""
        y = self.year if year is None else year
        self._read(key)
        out = y in self.declared.get(key, [])
        if out:
            self.tally["declared_missing_skipped"][key] += 1
        return out

    def file(self, name: str, year: int | None = None) -> C.YearFile:
        y = self.year if year is None else year
        if y in self.declared.get(name, []):
            raise C.CodeFault(f"{name} {y}: declared missing, yet read (a family did not check)")
        self._read(name)
        if (name, y) not in self.files:
            spec = self.rm["files"].get(name)
            if spec is None:
                raise SystemExit(f"the run map names no file {name!r}")
            yf = C.YearFile(name, spec, y, self.inputs)
            self.files[(name, y)] = yf
            for field, other in spec.get("links", {}).items():
                if C.dotted(yf.rec, field) != self.file(other, y).sha:
                    raise SystemExit(f"{name} {y}: its {field} is not {other}'s arrays")
        return self.files[(name, y)]

    def episodes(self) -> list[tuple[str, int, int]]:
        return C.episodes_of([self.year])

    def _m(self, key, make):
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def support(self, t: str, s: int) -> np.ndarray:
        return self._m(("support", t, s), lambda: self.part_a.get(f"support__{t}__{s}"))

    def query(self, t: str, s: int) -> np.ndarray:
        return self._m(("query", t, s), lambda: self.part_a.get(f"query__{t}__{s}"))

    def truth_all(self, t: str) -> np.ndarray:
        return self._m(("truth", t), lambda: self.part_a.get(f"truth__{t}").astype(np.int64))

    def prev(self, t: str) -> np.ndarray:
        return self._m(("prev", t), lambda: self.part_a.get(f"prev__{t}").astype(np.int64))

    def ys(self, t: str, s: int) -> np.ndarray:
        return self._m(("ys", t, s), lambda: self.truth_all(t)[self.support(t, s)])

    def truth(self, t: str, s: int) -> np.ndarray:
        return self._m(("tq", t, s), lambda: self.truth_all(t)[self.query(t, s)])

    def same_episode(self, yf: C.YearFile, t: str, s: int, support: bool = False) -> None:
        """The file's saved query (and support) of (t, s) are part A's."""
        if not np.array_equal(yf.get(f"query__{t}__{s}"), self.query(t, s)):
            raise SystemExit(f"{yf.name} {t}/{s}: the query is not part A's")
        if support and not np.array_equal(yf.get(f"support__{t}__{s}"), self.support(t, s)):
            raise SystemExit(f"{yf.name} {t}/{s}: the support is not part A's")
        self.tally["episodes_checked"][yf.name] += 1

    def registration(self, section: str) -> str:
        spec = self.rm[section]
        if "registration" in spec:
            return self.inputs.sha256(C.resolve(spec["registration"]))
        return spec["registration_sha256"]


# ------------------------------------------------------------------------------------------------ B+
def fam_nongraph(Y: Year, out: Store) -> None:
    spec = Y.rm["b_plus"]["nongraph"]
    if Y.missing(spec["file"]):
        return
    f = Y.file(spec["file"])
    cells = f.cells()
    tally = Y.tally["nongraph"]
    arms = dict(spec["arms"])
    reports = {**({"v4": Y.rm["v4"]} if "v4" in Y.rm else {}),
               **{n: r for n, r in Y.rm.get("report_arms", {}).items() if "file" in r}}
    for name, r in reports.items():                 # v4 and v1-v3 are arms of the same non-graph package
        if r["file"] != spec["file"]:
            raise SystemExit(f"the report arm {name} must come from the non-graph baselines' file")
        arms[name] = r["arm"]
    copies = {"persistence": "persistence", "persistence+R": "persistence+R", "support_LR": "support_LR", "P": "P",
              "v4": A.V4}                                        # part A's record copies (A.recompute's list)
    for t in C.quarters_of(Y.year):
        if not np.array_equal(f.get(f"truth__{t}").astype(np.int64), Y.truth_all(t)):
            raise SystemExit(f"{f.name} {t}: labels differ from part A's")
        for s in C.SUPPORT_SEEDS:
            Y.same_episode(f, t, s)
    for t, rs, s in Y.episodes():
        k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
        for name, src in arms.items():
            ref = cells[k3]["arms"][src]
            pred, _, _ = out.put(name, k3, f.get(f"pred__{src}__{key}"), truth, f"{f.name} {src} {key}",
                                 expect=(ref["mf1"], ref["acc"]))
            sha = C.pred_sha256(pred)
            if "pred_sha256" in ref:
                if sha != ref["pred_sha256"]:
                    raise SystemExit(f"{f.name} {src} {key}: not the predictions its record hashed")
                tally["prediction_sha256_vs_record"] += 1
            copy = Y.cells_a[k3]["arms"].get(copies[name]) if name in copies else None
            if copy is not None and "pred_sha256" in copy:
                if sha != copy["pred_sha256"]:
                    raise SystemExit(f"{name} {key}: differs from part A's record copy {copies[name]}")
                tally["prediction_sha256_vs_part_a_copy"] += 1
            tally["rescored"] += 1


def fam_graph_evals(Y: Year, out: Store) -> None:
    """TGAR / GCN / GAT (build_strength_report.rescore + join's checks), then HFT and O."""
    spec = Y.rm["b_plus"]
    tally = Y.tally["graph"]
    for net in ("TGAR", "GCN", "GAT"):
        if net != "TGAR" and Y.missing(f"b_plus.gnn.{net}"):          # TGAR is not declarable
            continue
        path = C.resolve(spec["tgar"] if net == "TGAR" else spec["gnn"][net])
        Y.inputs.sha256(path)
        npz_sha = Y.inputs.sha256(path.with_suffix(".npz"))
        if net == "TGAR" and npz_sha != Y.part_a.rec.get("eval_tgar_sha256"):
            raise SystemExit(f"{path.with_suffix('.npz').name}: not the TGAR evaluation part A read (its record's "
                             "eval_tgar_sha256)")
        cells = [c for c in bsr.cells_of(path) if int(c["quarter"][:4]) == Y.year]
        if len({(c["quarter"], c["model_seed"], c["support_seed"]) for c in cells}) != 36 or len(cells) != 36:
            raise SystemExit(f"{path.name} {Y.year}: not the year's 36 episodes")
        tally[f"{net}_rescored_record_arms"] += bsr.rescore(path, cells)
        with np.load(path.with_suffix(".npz")) as z:
            for c in cells:
                t, rs, s = c["quarter"], c["model_seed"], c["support_seed"]
                k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
                if c[f"{net.lower()}_seed"] != 1234 + rs:
                    raise SystemExit(f"{path.name} {key}: run seed {c[f'{net.lower()}_seed']}, not 1234 + {rs}")
                if not (np.array_equal(z[f"query__{t}__{s}"], Y.query(t, s))
                        and np.array_equal(z[f"truth__{t}"].astype(np.int64), Y.truth_all(t))):
                    raise SystemExit(f"{path.name} {t}/{s}: query or labels differ from part A's")
                for a in bsr.NONGRAPH:
                    if a in out.arms and c["arms"][a]["mf1"] != out.arms[a][k3][1]:
                        # the graph evaluation refits these LRs on another machine, where lbfgs can label a bank
                        # differently; the arm itself is read from the non-graph source, so a mismatch is only counted
                        tally[f"copy_differs_from_nongraph_source {net} {a} {key}"] += 1
                        continue
                for arm in bsr.net_arms(net):
                    sc = c["arms"][arm]
                    pred, _, _ = out.put(arm, k3, z[f"pred__{arm}__{key}"], truth, f"{path.name} {arm} {key}",
                                         expect=(sc["mf1"], sc["acc"]))
                    if "pred_sha256" in sc:
                        if C.pred_sha256(pred) != sc["pred_sha256"]:
                            raise SystemExit(f"{path.name} {arm} {key}: not the predictions its record hashed")
                        tally["prediction_sha256_vs_record"] += 1
    fam_hft(Y, out)
    fam_o(Y, out)


def fam_hft(Y: Year, out: Store) -> None:
    if Y.missing("b_plus.hft"):
        return
    spec = Y.rm["b_plus"]["hft"]
    tally = Y.tally["graph"]
    evals = {}
    for p in spec["evals"]:
        path = C.resolve(p)
        evals[Y.inputs.sha256(path)] = BS.record_cells(path, "hft_seed")
    holding = []
    for p in spec["preds"]:
        path = C.resolve(p)
        manifest = Y.inputs.read_json(path.with_suffix(".json"))
        if manifest["output_sha256"] != Y.inputs.sha256(path) or manifest["eval_json_sha256"] not in evals:
            raise SystemExit(f"{path.name}: not the export its manifest names, or from an eval record not given")
        with np.load(path) as z:
            if f"pred__HFT_last__{Y.year}Q1__0__43" in z.files:
                holding.append((path, manifest))
    if len(holding) != 1:
        raise SystemExit(f"HFT {Y.year}: {len(holding)} exports hold its predictions")
    path, manifest = holding[0]
    cells = evals[manifest["eval_json_sha256"]]
    dropped = {tuple(x) for x in manifest["unusable_year_arm"]}
    with np.load(path) as z:
        for t, rs, s in Y.episodes():
            k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
            if not (np.array_equal(z[f"query__{t}__{s}"], Y.query(t, s))
                    and np.array_equal(z[f"truth__{t}"].astype(np.int64), Y.truth_all(t))):
                raise SystemExit(f"{path.name} {t}/{s}: query or labels differ from part A's")
            for arm in bsr.net_arms("HFT"):
                if (str(Y.year), arm) in dropped:              # the eval record's values, predictions unusable
                    sc = cells[k3][arm]
                    out.put_unusable(arm, k3, sc["mf1"], sc["acc"])
                    tally[f"HFT_predictions_unusable_{arm}"] += 1
                    continue
                sc = cells[k3][arm]
                out.put(arm, k3, z[f"pred__{arm}__{key}"], truth, f"{path.name} {arm} {key}",
                        expect=(sc["mf1"], sc["acc"]))
                tally["HFT_rescored_equal_to_eval"] += 1


def fam_o(Y: Year, out: Store) -> None:
    if Y.missing("b_plus.o_fill"):
        return
    root = C.resolve(Y.rm["b_plus"]["o_fill"])
    tally = Y.tally["graph"]
    for t in C.quarters_of(Y.year):
        for s in C.SUPPORT_SEEDS:
            d = root / f"{t}_s{s}"
            rec = Y.inputs.read_json(d / "run_record.json")
            if (rec["target"], rec["support_seed"]) != (t, s):
                raise SystemExit(f"{d.name}: the record is for {rec['target']} / {rec['support_seed']}")
            if rec["predictions_sha256"] != Y.inputs.sha256(d / "query_predictions.npz"):
                raise SystemExit(f"{d.name}: not the predictions its record names")
            with np.load(d / "query_predictions.npz") as oz:
                if not (np.array_equal(oz["query"], Y.query(t, s)) and np.array_equal(oz["truth"], Y.truth(t, s))):
                    raise SystemExit(f"O {t} {s}: query or labels differ from part A's")
                pred = oz["predictions"]
            qm = rec["query_metrics"]
            for rs in C.MODEL_SEEDS:           # O has no model seed: O(t, s) sits in every model seed's cell
                out.put("O", (t, rs, s), pred, Y.truth(t, s), f"O {t}_s{s}", expect=(qm["macro_f1"], qm["accuracy"]),
                        scorer=C.score_o)
            tally["O_rescored_equal_to_record"] += 1


# ------------------------------------------------------------------------------------------------ part A, B
def fam_part_a(Y: Year, out: Store) -> None:
    tally = Y.tally["part_a"]
    bases = [b for b in A.BASES if not (Y.graph_free and b.startswith("TGAR"))]
    for t, rs, s in Y.episodes():
        k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
        cell = Y.cells_a[k3]
        for b in bases:
            post = Y.part_a.get(f"post__{b}__{key}")
            for c in C.C_ORDER:
                arm = f"{b}+D{A.c_name(c)}"
                sc = cell["arms"][arm]
                pred, _, _ = out.put_c("part_a", b, A.c_name(c), k3, Y.part_a.get(f"pred__{arm}__{key}"), truth,
                                       f"part_a {arm} {key}", expect=(sc["mf1"], sc["acc"]))
                if C.pred_sha256(pred) != sc["pred_sha256"]:
                    raise SystemExit(f"part_a {arm} {key}: not the predictions its record hashed")
                tally["em_banks_differing"] += int((A.map_em(post, c)[1].argmax(axis=1) != pred).sum())
                tally["rescored"] += 1


def fam_part_b(Y: Year, out: Store) -> None:
    tally = Y.tally["part_b"]
    sel = selected(Y.rm, Y.inputs)
    registration = Y.registration("part_b")
    families = tuple(f for f in B.FAMILIES
                     if not (Y.graph_free and f in GRAPH_FAMILIES_B) and not Y.missing(f"part_b_{f}"))
    structures = tuple(st for st in B.TABPFN_STRUCTURES if not Y.missing(f"tabpfn_{st}"))
    used: dict = {f: defaultdict(set) for f in families}          # family -> config -> the arms the reading uses
    names: dict = {}
    for f in families:
        for arm, v in sel["families"][f]["arms"].items():         # analyze_step4b.part_b_episodes' naming
            src = f"{B.STAR_ARMS[arm]}{v['c']}" if arm in B.STAR_ARMS else arm
            names[f"{PART_B_NAMES[f]}(tuned){arm[1:]}"] = (f, str(v["config"]), src)
            used[f][str(v["config"])].add(src)
        for arm in B.FIXED_ARMS:
            names[f"{PART_B_NAMES[f]}(default){arm[1:]}"] = (f, "default", arm)
            used[f]["default"].add(arm)
    gbdt: dict = {f: defaultdict(lambda: defaultdict(dict)) for f in families}
    preds: dict = {}
    r2_cells = []
    for f in families:
        yf = Y.file(f"part_b_{f}")
        B.check_record(yf.rec, yf.rec_path, registration, mode="final", family=f, year=Y.year, model_seeds=[0, 1, 2])
        jsonl = yf.rec_path.with_suffix(".jsonl")
        if Y.inputs.sha256(jsonl) != yf.rec["scores_sha256"]:
            raise SystemExit(f"{jsonl.name}: not the scores its record names")
        if [str(c["index"]) for c in yf.rec["configs"]] != [str(c) for c in sel["families"][f]["configs"]]:
            raise SystemExit(f"{yf.name} {Y.year}: refitted configurations differ from the selection")
        if set(yf.rec["canary"]) != {str(c) for c in sel["families"][f]["configs"]} or \
                not all(v["identical"] for v in yf.rec["canary"].values()):
            raise SystemExit(f"{yf.name} {Y.year}: a canary is missing or failed")
        seen = set()
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cfg, t, rs, s = str(r["config"]), r["quarter"], r["model_seed"], r["support_seed"]
            k3, key = (t, rs, s), C.ep_key(t, rs, s)
            if (cfg, k3) in seen:
                raise SystemExit(f"{jsonl.name}: {cfg} {k3} twice")
            seen.add((cfg, k3))
            if (t, s) not in Y._memo.setdefault(("b_episode", f), set()):
                Y.same_episode(yf, t, s, support=True)
                Y._memo[("b_episode", f)].add((t, s))
            truth, prev, ys = Y.truth(t, s), Y.prev(t), Y.ys(t, s)
            post_all = yf.get(f"post__{cfg}__{t}__{rs}")
            r2 = yf.get(f"r2post__{cfg}__{t}__{rs}__{s}")
            mine = B.r2_refit(post_all, prev, ys, Y.support(t, s), Y.query(t, s))
            r2_cells.append((int((mine.argmax(1) != r2.argmax(1)).sum()), len(truth)))
            for arm in sorted(used[f][cfg]):
                mf1, acc = r["scores"][arm]
                pred = out.scored(yf.get(f"pred__{cfg}__{arm}__{key}"), truth, f"{yf.name} {cfg} {arm} {key}",
                                  expect=(mf1, acc))
                base = r2 if arm.startswith("G+R2+") else post_all[Y.query(t, s)]
                c = float(arm.split("+D")[-1])
                tally["em_banks_differing"] += int((A.map_em(base, c)[1].argmax(1) != pred[0]).sum())
                tally["rescored"] += 1
                gbdt[f][cfg][arm][k3] = mf1
                preds[(f, cfg, arm, k3)] = pred
        if len(seen) != 36 * len(sel["families"][f]["configs"]):
            raise SystemExit(f"{jsonl.name}: {len(seen)} lines")
    if r2_cells:
        differing = sum(d for d, _ in r2_cells)
        rows = sum(n for _, n in r2_cells)
        worst = min(1.0 - d / n for d, n in r2_cells)
        if worst < B.MIN_R2_CELL_AGREEMENT or differing / rows > B.MAX_R2_DISAGREEMENT:
            raise SystemExit(f"part B's R2 refit: worst cell agreement {worst:.4f}, disagreement "
                             f"{differing / rows:.2e}")
        tally["r2_refit_rows"], tally["r2_refit_differing"] = rows, differing
        Y.tally["part_b_r2_worst_cell_agreement"] = {"value": worst}
    tabpfn: dict = {st: defaultdict(dict) for st in structures}
    for st in structures:
        yf = Y.file(f"tabpfn_{st}")
        B.check_record(yf.rec, yf.rec_path, registration, structure=st, year=Y.year)
        if len(yf.rec["cells"]) != 36:
            raise SystemExit(f"{yf.name} {Y.year}: {len(yf.rec['cells'])} cells")
        for c in yf.rec["cells"]:
            t, rs, s = c["quarter"], c["model_seed"], c["support_seed"]
            k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
            if not np.array_equal(yf.get(f"query__{t}__{s}"), Y.query(t, s)):
                raise SystemExit(f"{yf.name} {t}/{s}: query differs from part A's")
            post = yf.get(f"post__TabPFN-{st}__{key}")
            for arm, (mf1, acc) in c["scores"].items():
                cc = arm.split("+D")[-1]
                pred, _, _ = out.put_c("part_b", st, cc, k3, yf.get(f"pred__{arm}__{key}"), truth,
                                       f"{yf.name} {arm} {key}", expect=(mf1, acc))
                tally["em_banks_differing"] += int((A.map_em(post, float(cc))[1].argmax(1) != pred).sum())
                tally["rescored"] += 1
                tabpfn[st][arm][k3] = mf1
    if tally["em_banks_differing"]:                  # analyze_step4b.read stops on any difference (line 270)
        raise SystemExit(f"part B: MAP-EM recomputation differs on {tally['em_banks_differing']} banks")
    # the development function names the arms; every LightGBM arm must be the one built here
    with C.patched(B, "EPISODES_PER_ARM", 36), C.patched(B, "FAMILIES", families), \
            C.patched(B, "TABPFN_STRUCTURES", structures):
        b_arms, _ = B.part_b_episodes(sel, gbdt, tabpfn)
    for name, (f, cfg, arm) in names.items():
        for k3 in Y.episodes():
            pred, mf1, acc = preds[(f, cfg, arm, k3)]
            if b_arms[name][k3] != mf1:
                raise SystemExit(f"{name} {k3}: not analyze_step4b.part_b_episodes' arm")
            out.arms[name][k3] = (pred, mf1, acc)
    tally["names_checked_against_part_b_episodes"] = len(names)


def fam_v8(Y: Year, out: Store) -> None:
    if Y.missing(Y.rm["v8_matched"]["file"]):
        return
    yf = Y.file(Y.rm["v8_matched"]["file"])
    cells = yf.cells()
    tally = Y.tally["v8"]
    for t, rs, s in Y.episodes():
        k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
        for b in ("Prec", "M2r"):
            for c in C.C_NAMES:
                arm = f"{b}+D{c}"
                sc = cells[k3]["scores"][arm]
                pred, _, _ = out.put_c("v8", b, c, k3, yf.get(f"pred__{arm}__{key}"), truth, f"{yf.name} {arm} {key}",
                                       expect=(sc["mf1"], sc["acc"]))
                if "pred_sha256" in sc:
                    if C.pred_sha256(pred) != sc["pred_sha256"]:
                        raise SystemExit(f"{yf.name} {arm} {key}: not the predictions its record hashed")
                    tally["prediction_sha256_vs_record"] += 1
                tally["rescored"] += 1


# ------------------------------------------------------------------------------------------------ part C, hsU
def part_a_neighbours(Y: Year) -> dict:
    """{year: part A arrays} for analyze_step4c.labels_of: this year and, when the run map has it, the one before."""
    out = {Y.year: Y.part_a}
    if Y.year - 1 in C.YEARS_ALLOWED:
        out[Y.year - 1] = Y.file("part_a", Y.year - 1)
    return out


def fam_part_c(Y: Year, out: Store) -> None:
    tally = Y.tally["part_c"]
    spec = Y.rm["part_c"]
    registration = Y.registration("part_c")
    extra = None
    if spec.get("data_audit"):
        path = C.resolve(spec["data_audit"])
        Y.inputs.sha256(path)
        extra = {q: S.audit_counts(path, q) for q in spec.get("audit_quarters", ["2018Q3"])}
    neighbours = part_a_neighbours(Y)
    counts: dict = defaultdict(int)
    for st in STRUCTURES:
        if Y.missing(f"part_c_{st}"):
            continue
        yf = Y.file(f"part_c_{st}")
        S.check_record(yf.rec, yf.rec_path, registration, st, Y.year, Y.part_a.rec)
        for cell in yf.rec["cells"]:
            t, rs, s = cell["quarter"], cell["model_seed"], cell["support_seed"]
            k3, key = (t, rs, s), C.ep_key(t, rs, s)
            where = f"{yf.name} {key}"
            Y.same_episode(yf, t, s, support=True)
            truth_all, support, truth = Y.truth_all(t), Y.support(t, s), Y.truth(t, s)
            S.check_source_prior(cell, neighbours, S.STRUCTURES[st], truth_all, support, counts, where, extra)
            source = np.asarray(cell["source_prior"], np.float64)
            post = yf.get(f"post__TabPFN-{st}__{key}")
            if set(cell["scores"]) != {f"TabPFN-{st}+D{c}" for c in C.C_NAMES}:
                raise SystemExit(f"{where}: arms {sorted(cell['scores'])}")
            for arm, (mf1, acc) in cell["scores"].items():
                cc = arm.split("+D")[-1]
                pred, _, _ = out.put_c("part_c", st, cc, k3, yf.get(f"pred__{arm}__{key}"), truth, f"{where} {arm}",
                                       expect=(mf1, acc))
                tally["em_banks_differing"] += int((S.em_with_source(post, source, float(cc)).argmax(1) != pred).sum())
                tally["rescored"] += 1
            out.put(f"TabPFN-{st}+Dbal", k3, S.balanced(post, source), truth, f"{where} Dbal")
    for k, v in counts.items():
        tally[k] = v
    if tally["em_banks_differing"]:                  # analyze_step4c.recompute stops on any difference (line 187)
        raise SystemExit(f"part C: MAP-EM recomputation differs on {tally['em_banks_differing']} banks")


def fam_hs_u(Y: Year, out: Store) -> None:
    for st in STRUCTURES:
        if Y.missing(f"part_c_{st}"):
            continue
        yf = Y.file(f"part_c_{st}")
        for t, rs, s in Y.episodes():
            k3, key, truth = (t, rs, s), C.ep_key(t, rs, s), Y.truth(t, s)
            post = np.asarray(yf.get(f"post__TabPFN-{st}__{key}"), np.float64)          # explore_x13, line 72
            res = C.decode_uniform(post, truth, f"TabPFN-{st}", k3)
            for c in C.C_NAMES:
                pred, mf1, acc = res[f"TabPFN-{st}+U{c}"]
                out.c_arms["hs_u"][st][c][k3] = (pred, mf1, acc)
            out.arms[f"x13:TabPFN-{st}+Uadapt30"][k3] = res[f"TabPFN-{st}+Uadapt30"]
            Y.tally["hs_u"]["decoded"] += 1


# ------------------------------------------------------------------------------------------------ a1g
def check_tgar_export(Y: Year, path, what: str) -> None:
    """The bank order and a1g's positive control read the TGAR export part A read (its record's tgar.sha256)."""
    want = (Y.part_a.rec.get("tgar") or {}).get("sha256")
    if want is None or Y.inputs.sha256(path) != want:
        raise SystemExit(f"{what} {path}: not the TGAR export part A read (its record's tgar.sha256)")


def fam_a1g(Y: Year, out: Store, ids: np.ndarray) -> None:
    spec = Y.rm["a1g"]
    tally = Y.tally["a1g"]
    part_a = {Y.year: Y.part_a}
    root = C.resolve(spec["dir"])
    years = (Y.year,)
    with C.patched(CPG, "YEARS", years):
        if spec.get("tgar_export"):                   # not declarable: part A and the bank order read it too
            # complete_partA_graph_nets' positive control: the same code on the TGAR export reproduces part A's
            # saved TGAR+R1/R2 +Dinf predictions (its agreement thresholds)
            check_tgar_export(Y, C.resolve(spec["tgar_export"]), "a1g tgar_export")
            logp, _ = CPG.load_logp(C.resolve(spec["tgar_export"]), ids)
            tgar = CPG.arms_of("TGAR", logp, part_a)

            def saved_tgar(key, arm):
                k = f"pred__{arm}__{key[0]}__{key[1]}__{key[2]}"
                return Y.part_a.get(k).astype(np.int64) if Y.part_a.has(k) else None
            Y.tally["a1g_positive_control_TGAR"] = CPG.agreement(tgar, saved_tgar, "TGAR positive control")
        for net in NETS_A1G:
            if Y.missing(f"a1g.{net}"):
                continue
            stem = root / spec["stem"].format(net=net)
            manifest = Y.inputs.read_json(stem.with_suffix(".json"))
            npz = stem.with_suffix(".npz")
            if Y.inputs.sha256(npz) != manifest["output_sha256"] or manifest["arrays"] != 60:   # 20 quarters x 3 seeds
                raise SystemExit(f"{net}: the export is not its manifest's")
            logp, _ = CPG.load_logp(npz, ids)
            mine = CPG.arms_of(net, logp, part_a)
            for k3, cell in mine.items():
                truth = Y.truth(k3[0], k3[2])
                for b in (f"{net}+R1", f"{net}+R2"):
                    for c in C.C_NAMES:
                        out.put_c("a1g", b, c, k3, cell[f"{b}+D{c}"], truth, f"a1g {b}+D{c} {k3}")
                        tally["scored"] += 1
            if net == "HFT":                  # its eval saved Macro-F1 only: +Dinf within HFT_TOL of it
                diffs = []
                for k3 in mine:
                    for b in ("HFT+R1", "HFT+R2"):
                        if k3 in out.arms.get(b, {}):
                            diffs.append(abs(out.c_arms["a1g"][b]["inf"][k3][1] - out.arms[b][k3][1]))
                Y.tally["a1g_HFT_vs_eval"] = {"compared": len(diffs), "max_abs_mf1_diff": max(diffs) if diffs else None}
                if diffs and max(diffs) > CPG.HFT_TOL:
                    raise SystemExit(f"a1g HFT +Dinf against its eval: {max(diffs)}")
            elif not any(f"{net}+R{r}" in out.arms for r in (1, 2)):
                Y.tally[f"a1g_{net}_vs_B+"] = {"skipped": "its B+ arms are declared missing this year"}
            else:
                def saved_net(key, arm, net=net):
                    if not arm.endswith("+Dinf"):
                        return None
                    base = arm[:-len("+Dinf")]
                    got = out.arms.get(base, {}).get(key)
                    return None if got is None else got[0].astype(np.int64)
                Y.tally[f"a1g_{net}_vs_B+"] = CPG.agreement(mine, saved_net, f"{net} vs its B+ arm")


# ------------------------------------------------------------------------------------------------ matched
def reader(Y: Year, spec: dict, t: str, rs: int, s: int) -> np.ndarray:
    return Y.file(spec["file"]).get(spec["key"].format(t=t, rs=rs, s=s, key=C.ep_key(t, rs, s)))


def check_folds(Y: Year, t: str, s: int) -> None:
    """Every out-of-fold source's saved split is the episode's one split (step_v7.folds = StratifiedKFold(5, shuffle,
    random_state 0) on the support labels, recomputed here as explore_x23.load_hssl does)."""
    ys = Y.ys(t, s)
    fold = np.full(len(ys), -1)
    for f, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ys)), ys)):
        fold[test] = f
    for name in Y.rm.get("fold_checks", []):
        if name not in Y.rm["files"]:
            raise SystemExit(f"fold_checks: {name!r} is not a file of the run map")
        if Y.missing(name):
            continue
        if not np.array_equal(fold, Y.file(name).get(f"fold__{t}__{s}")):
            raise SystemExit(f"{name} {t}/{s}: its split is not the episode's")
        Y.tally["matched"]["folds_checked"] += 1


def available_components(Y: Year) -> tuple[str, ...]:
    """The matched family's components this year: no graph ones on a graph-free run, none that reads a declared
    missing input."""
    out = []
    for comp in X15_COMPONENTS + ("SLP0", "SLPr", "Gplain", "TabPFN-hssl"):
        if Y.graph_free and comp in T_COMPONENTS:
            continue
        if any(Y.missing(f) for f in component_inputs(Y.rm, comp)):
            continue
        out.append(comp)
    return tuple(out)


def fam_matched(Y: Year, out: Store, ids: np.ndarray, keep: tuple[str, ...]) -> dict:
    """The matched arms (Wopt10) of every episode; returns the components `keep` (query and out-of-fold, float64) with
    each episode's support and query labels, for the brace stand-in (only when every one of them is available)."""
    comps = Y.rm["components"]
    tally = Y.tally["matched"]
    avail = set(available_components(Y))
    tally["components_available"] = len(avail)
    sel = selected(Y.rm, Y.inputs)
    gplain_cfg = str(sel["families"]["plain"]["arms"]["G+R2+D*"]["config"])
    nodes_spec = Y.rm["nodes"]
    nodes = None
    if avail & {"SLP0", "SLPr"}:
        rec_file = Y.file(nodes_spec["recorded"]["file"])
        nodes = A8.Nodes(C.resolve(nodes_spec["dir"]), rec_file.rec[nodes_spec["recorded"].get("field", "data")],
                         nodes_spec["pattern"], ids)
    x_mm: dict = {}
    kept: dict = {}
    names = set(matched_names(Y.graph_free))
    for t, rs, s in Y.episodes():
        k3, key = (t, rs, s), C.ep_key(t, rs, s)
        support, query, ys, truth = Y.support(t, s), Y.query(t, s), Y.ys(t, s), Y.truth(t, s)
        if rs == 0:
            check_folds(Y, t, s)
        onehot = np.eye(4)[Y.prev(t)]
        q, o = {}, {}
        for comp in X15_COMPONENTS + ("TabPFN-hssl",):
            if comp in avail:
                q[comp], o[comp] = reader(Y, comps[comp]["q"], t, rs, s), reader(Y, comps[comp]["o"], t, rs, s)
        # SLP0 / SLPr: explore_x21.build (= explore_x16's fits)
        for comp, src in (("SLP0", "P0_all"), ("SLPr", "Prec_all")):
            if comp not in avail:
                continue
            if t not in x_mm:
                q_prev = A8.previous_quarter(t)
                x_mm[t] = MinMaxScaler().fit_transform(nodes.x(q_prev))      # Nodes stops at A8.LAST_NODE_FILE
                Y.inputs.sha256(C.resolve(nodes_spec["dir"]) / nodes_spec["pattern"].format(q=q_prev))
            p_all = reader(Y, comps[src], t, rs, s)
            sl = np.hstack([x_mm[t], onehot, np.log(np.clip(np.asarray(p_all, np.float64), 1e-6, 1.0))])
            q[comp] = A8.sl_model(sl[support], ys, sl[query])
            o[comp] = A8.own_oof(A8.sl_model, sl[support], ys)
        # Gplain: explore_x20 / x21 (R2 refitted here with analyze_v7.scaled_lr), or the file's
        if "Gplain" in avail:
            gq = comps["Gplain"]["q"]
            if "refit_local" in gq:
                spec = gq["refit_local"]
                p47 = Y.file(spec["file"]).get(spec["key"].format(config=gplain_cfg, t=t, rs=rs, s=s))
                g = np.hstack([np.log(np.clip(p47, 1e-6, 1.0)), onehot])
                q["Gplain"] = AV.scaled_lr(g[support], ys, g[query])
            else:
                q["Gplain"] = reader(Y, gq, t, rs, s)
            o["Gplain"] = reader(Y, comps["Gplain"]["o"], t, rs, s)
        cal: dict = {}
        # explore_x14_stack_hs lines 158-170: T2 after BCTS, every component raw and after BCTS, part A's bases raw
        if set(X9B.STACKS["T2"]) <= avail:
            w = A8.weights_vectorised([o[n] for n in X9B.STACKS["T2"]], ys)
            post_q = sum(wj * np.asarray(q[n], np.float64) for wj, n in zip(w, X9B.STACKS["T2"]))
            post_o = sum(wj * np.asarray(o[n], np.float64) for wj, n in zip(w, X9B.STACKS["T2"]))
            cal["T2+BCTS"] = X14.bcts(post_q, post_o, ys)
        for comp in X15_COMPONENTS:
            if comp in q:
                cal[f"{comp}+BCTS"] = X14.bcts(q[comp], o[comp], ys)
                cal[comp] = np.asarray(q[comp], np.float64)
        for b in X9B.BASES:
            if not (Y.graph_free and b.startswith("TGAR")):
                cal[f"A:{b}"] = np.asarray(Y.part_a.get(f"post__{b}__{key}"), np.float64)
        # explore_x16 / x20 (lines 95-97 / 95-96): SLP0, SLPr, Gplain after BCTS and raw
        for comp in ("SLP0", "SLPr", "Gplain"):
            if comp in q:
                cal[f"{comp}+BCTS"] = X14.bcts(q[comp], o[comp], ys)
                cal[comp] = np.asarray(q[comp], np.float64)
        # explore_x23 lines 92-104: hssl cast to float64 first
        if "TabPFN-hssl" in q:
            q_h, o_h = np.asarray(q["TabPFN-hssl"], np.float64), np.asarray(o["TabPFN-hssl"], np.float64)
            cal["TabPFN-hssl"] = q_h
            cal["TabPFN-hssl+BCTS"] = X14.bcts(q_h, o_h, ys)
        for label, post in cal.items():
            name = f"{label}+Wopt10"
            if name not in names or not set(label_components(label)) <= avail:
                raise C.CodeFault(f"{name}: not a matched arm of this run")
            pred, mf1, acc = C.decoders(post, truth, label, k3)[name]
            out.put(name, k3, pred, truth, f"matched {name} {key}", expect=(mf1, acc))
            tally["decoded"] += 1
        if keep and set(keep) <= avail:
            kept[key] = {"q": {n: np.asarray(q[n], np.float64) for n in keep},
                         "o": {n: np.asarray(o[n], np.float64) for n in keep}, "ys": ys, "truth": truth}
    return kept


def brace_manifest(spec: dict, inputs: C.Inputs) -> dict[str, str]:
    """The frozen brace package's MANIFEST.sha256 (its sha256 pinned by the run map and arms_spec.json), parsed as
    run_brace.check_manifest parses it: {file name: sha256}."""
    path = C.resolve(spec["manifest"])
    if inputs.sha256(path) != spec["manifest_sha256"]:
        raise SystemExit(f"{path}: not the registered brace package's MANIFEST.sha256")
    manifest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            manifest[name.lstrip("*").removeprefix("./")] = sha
    return manifest


def fam_brace_run(Y: Year, out: Store) -> None:
    """brace itself: the frozen run's stage-2 record and arrays (pred__<t>__<rs>__<s>), re-scored equal to the record
    and hashed equal to its pred_sha256. The run must come from the pinned package (every record's manifest = the
    pinned MANIFEST.sha256, parsed as run_brace does), a real frozen stage 2 over C.YEARS_ALLOWED; the stage-1a / 1b arrays
    it read (its record's inputs) must be the run map's cpu_file / tab_file; the run's episodes (stage 1a: support,
    query, query labels) must be part A's."""
    if Y.missing("brace"):
        return
    spec = Y.rm["brace"]
    d = C.resolve(spec["dir"])
    stem = spec.get("stem", "brace_frozen")
    rec = Y.inputs.read_json(d / f"{stem}.json")
    npz = d / f"{stem}_arrays.npz"
    if rec["arrays_sha256"] != Y.inputs.sha256(npz):
        raise SystemExit(f"{stem}: the arrays are not the ones its record names")
    if rec.get("smoke") is not False or rec.get("mode") != "frozen" or rec.get("years") != list(C.YEARS_ALLOWED) \
            or rec.get("stage") != "stack":
        raise SystemExit(f"{stem}: not a real frozen stage-2 run over the years {list(C.YEARS_ALLOWED)}")
    for k, v in spec.get("expect", {}).items():
        if C.dotted(rec, k) != v:
            raise SystemExit(f"{stem}: {k} = {C.dotted(rec, k)!r}, expected {v!r}")
    # run_brace.run_stack: inputs[<year>] = the stage-1a (cpu) and stage-1b (tabpfn) arrays' sha256 it read
    cpu, tab = Y.file(spec["cpu_file"]), Y.file(spec["tab_file"])
    manifest = brace_manifest(spec, Y.inputs)
    for what, r in ((stem, rec), (cpu.name, cpu.rec), (tab.name, tab.rec)):
        if r.get("manifest") != manifest:
            raise SystemExit(f"{what} {Y.year}: written by another package than the registered brace (its manifest)")
    if cpu.rec.get("stage") != "cpu" or tab.rec.get("stage") != "tabpfn" or \
            tab.rec.get("cpu_arrays_sha256") != cpu.sha:
        raise SystemExit(f"{cpu.name} / {tab.name} {Y.year}: not brace's stage 1a / the stage 1b that read it")
    Y.tally["brace"]["manifests_checked"] += 3
    read = (rec.get("inputs") or {}).get(str(Y.year))
    if read is None:
        raise SystemExit(f"{stem}: its record names no inputs of {Y.year}")
    if read.get("cpu") != cpu.sha or read.get("tabpfn") != tab.sha:
        raise SystemExit(f"{stem} {Y.year}: stage 2 read other stage-1a / 1b arrays than {cpu.name} / {tab.name}")
    Y.tally["brace"]["inputs_checked"] += 1
    for t in C.quarters_of(Y.year):
        for s in C.SUPPORT_SEEDS:
            Y.same_episode(cpu, t, s, support=True)
            if not np.array_equal(cpu.get(f"truthq__{t}__{s}").astype(np.int64), Y.truth(t, s)):
                raise SystemExit(f"{cpu.name} {t}/{s}: the query labels are not part A's")
    with np.load(npz) as z:
        for t, rs, s in Y.episodes():
            key = C.ep_key(t, rs, s)
            e = rec["episodes"][key]
            pred, _, _ = out.put("brace", (t, rs, s), z[f"pred__{key}"], Y.truth(t, s), f"{stem} {key}",
                                 expect=(e["mf1"], e["acc"]))
            if C.pred_sha256(pred) != e.get("pred_sha256"):
                raise SystemExit(f"{stem} {key}: not the predictions its record hashed (or no hash)")
            Y.tally["brace"]["prediction_sha256_vs_record"] += 1
            Y.tally["brace"]["rescored_equal_to_record"] += 1


def run_year(rm: dict, year: int, inputs: C.Inputs, keep: tuple[str, ...],
             until: str | None = None) -> tuple[Year, Store, dict]:
    """The families of `year` in FAMILY_ORDER (graph_evals and a1g only when the run map is not graph-free, brace_run in
    brace mode run), all of them or, for a probe, those up to `until`. An exception raised inside a family carries its
    name (a note, FAMILY_NOTE); every input a family queried or loaded must be one reader_families gives it
    (Year._read stops on the spot, and the whole year is checked again at the end)."""
    if until is not None and until not in FAMILY_ORDER:
        raise C.CodeFault(f"run_year: no family {until!r}")
    Y = Year(rm, year, inputs)
    out = Store()
    ids = C.load_ids(rm["ids"], inputs)
    if "npz" in rm["ids"]:
        check_tgar_export(Y, C.resolve(rm["ids"]["npz"]), "ids")
    graph, brace_run = not Y.graph_free, rm["brace"]["mode"] == "run"
    kept: dict = {}
    steps = (("nongraph", True, lambda: fam_nongraph(Y, out)),
             ("graph_evals", graph, lambda: fam_graph_evals(Y, out)),
             ("a1g", graph, lambda: fam_a1g(Y, out, ids)),
             ("brace_run", brace_run, lambda: fam_brace_run(Y, out)),
             ("part_a", True, lambda: fam_part_a(Y, out)),
             ("part_b", True, lambda: fam_part_b(Y, out)),
             ("v8", True, lambda: fam_v8(Y, out)),
             ("part_c", True, lambda: fam_part_c(Y, out)),
             ("hs_u", True, lambda: fam_hs_u(Y, out)),
             ("matched", True, lambda: kept.update(fam_matched(Y, out, ids, keep))))
    if tuple(name for name, _, _ in steps) != FAMILY_ORDER:
        raise C.CodeFault("run_year's families are not FAMILY_ORDER")
    for name, applies, call in steps:
        if applies:
            Y.family = name
            try:
                call()
            except BaseException as e:
                e.add_note(f"{FAMILY_NOTE}{name}")
                raise
        if name == until:
            break
    Y.family = None
    table, allowed = reader_families(rm), declarable(rm)
    stray = {k: sorted(f - table.get(k, set()), key=str) for k, f in Y.reads.items()
             if k in allowed and f - table.get(k, set())}
    if stray:
        raise C.CodeFault(f"families read inputs reader_families does not give them: {stray}")
    return Y, out, kept
