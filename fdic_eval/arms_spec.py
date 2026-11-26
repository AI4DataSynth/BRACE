"""The comparison sets, fixed before evaluation: every base arm (87) and matched arm (33 arms under 56 development
names) with its family, whether it reads the graph, its producer on the FDIC panel and the parameters fixed on the
development years; the B13 report set; the pins the arms depend on (part B's development selection, the D* table, brace's
package). Built from the code that computes the arms (arms.base_order, arms_families.matched_names / matched_dev_names
/ DEV_D_STAR) and written once to arms_spec.json; arms.py refuses a run whose sets, D* table or selection differ from
the file, and analyze_fdic.py refuses arms written against another spec file.

    python fdic_eval/arms_spec.py write        (writes fdic_eval/arms_spec.json; refuses to overwrite)
    python fdic_eval/arms_spec.py check        (the file = what the code builds now)
    python fdic_eval/arms_spec.py markdown     (tables A and B as markdown)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import arms as AR
import arms_families as F
import fdic_common as C
from fdic_common import B, bsr

HERE = Path(__file__).resolve().parent
SPEC = HERE / "arms_spec.json"
SELECTED = "runs/step4b_20260924_220902/selected.json"
SELECTED_SHA256 = "d6e2eb9ba4a1f8336ee1355f011cec58ba98ef056618f31777c46e4ac181a442"
BRACE_PACKAGE = {"dir": "frozen/BRACE_2023_20260928", "manifest": "frozen/BRACE_2023_20260928/MANIFEST.sha256",
              "manifest_sha256": "52f5e4dc2c7eacee35af9d38649cb10129ed683d8f86901df5ed45e09164785d",
              "form": "frozen: stage 1a (cpu) -> 1b (tabpfn) -> 2 (stack --mode frozen), no --compat"}
RUN = "<RUN>"                            # the FDIC evaluation run directory
PRODUCER = {
    "nongraph": "frozen v4 runner frozen/SOTA_v4_20260924/sota_v4_frozen.py -> <RUN>/v4/sota_v4_frozen_<y>",
    "TGAR": "scripts/tgar/train_tgar.py --mode protocol (seeds 1234-1236) -> scripts/tgar/eval_tgar.py -> "
            "<RUN>/eval/eval_tgar.json|.npz",
    "GCN": "scripts/tgar/train_tgar.py --mode protocol --net GCN (seeds 1234-1236) -> scripts/tgar/eval_variant.py "
           "--net GCN --seed-base 1234 -> <RUN>/eval/eval_GCN.json|.npz",
    "GAT": "scripts/tgar/train_tgar.py --mode protocol --net GAT (seeds 1234-1236) -> scripts/tgar/eval_variant.py "
           "--net GAT --seed-base 1234 -> <RUN>/eval/eval_GAT.json|.npz",
    "HFT": "scripts/hftcrnet/train_hft.py --mode protocol (seeds 1234-1236) -> scripts/hftcrnet/eval_hft.py + "
           "export_hft_preds.py -> <RUN>/eval/eval_hft.json, <RUN>/eval/hft_preds.npz|.json",
    "O": "scripts/run_core_dptap_development.py -> run_core_dptap_2022.py -> run_o_fill.py -> <RUN>/o/fill",
    "part_a": "fdic_eval/run_part_a.py (step4a on the TGAR export and eval_tgar) -> <RUN>/part_a/step4a_<y>",
    "lgbm": "scripts/step4b_lgbm.py --mode final --selected <development selected.json> -> "
            "<RUN>/part_b/final_<plain|nfa>_<y>",
    "tabpfn_b": "scripts/step4b_tabpfn.py --structure <sl|lag> -> <RUN>/part_b/tabpfn_<st>_<y>",
    "v8": "fdic_eval/run_components.py tier1 -> <RUN>/comp/comp_<y>",
    "part_c": "scripts/step4c_tabpfn_hs.py --structure <hs1|hs2> -> <RUN>/part_c/tabpfn_<st>_<y>",
    "hs_u": "arms layer: explore_x13_hs_uniform.decode_uniform on part C's posteriors (<RUN>/part_c/tabpfn_<st>_<y>)",
    "a1g": "fdic_eval/export_nets_last_logp.py (the protocol runs' last snapshots) -> <RUN>/eval/nets/<net>_last_logp; "
           "arms layer: complete_partA_graph_nets.load_logp / arms_of",
}
COMPONENT_PRODUCER = {
    "SLPT0": "q, o: part A <RUN>/part_a/step4a_<y> (post_slpt, oof_slpt)",
    "M2_0": "q: part A (post__M2); o: <RUN>/comp/comp_<y> (oof__M2_0)",
    "TR2": "q: part A (post__TGAR+R2); o: <RUN>/comp/comp_<y> (oof__TR2)",
    "SLPTr": "q, o: <RUN>/comp/comp_<y> (post__SLPTr, oof__SLPTr)",
    "M2r": "q, o: <RUN>/comp/comp_<y> (post__M2r, oof__M2r)",
    "TabPFN-lag": "q: <RUN>/part_b/tabpfn_lag_<y>; o: brace stage 1b <BRACE_OUT>/tabpfn_<y> (o__TabPFN-lag)",
    "TabPFN-sl": "q: <RUN>/part_b/tabpfn_sl_<y>; o: brace stage 1b <BRACE_OUT>/tabpfn_<y> (o__TabPFN-sl)",
    "TabPFN-hs1": "q: <RUN>/part_c/tabpfn_hs1_<y>; o: brace stage 1b <BRACE_OUT>/tabpfn_<y> (o__TabPFN-hs1)",
    "TabPFN-hs2": "q: <RUN>/part_c/tabpfn_hs2_<y>; o: scripts/explore_x8_tabpfn_ctx_oof.py -> <RUN>/x8/x8_hs2_<y>",
    "TabPFN-hssl": "q, o: brace stage 1b <BRACE_OUT>/tabpfn_<y> (q__TabPFN-hssl, o__TabPFN-hssl)",
    "Gplain": "q: arms layer, analyze_v7.scaled_lr on part B plain config 47's posteriors "
              "(<RUN>/part_b/final_plain_<y>); o: fdic_eval/run_components.py gplain -> <RUN>/comp/gplain_<y>",
    "SLP0": "arms layer: analyze_v8.sl_model / own_oof on the panel's node features of quarter t-1 and P0 from brace "
            "stage 1a <BRACE_OUT>/cpu_<y> (p0)",
    "SLPr": "arms layer: analyze_v8.sl_model / own_oof on the panel's node features of quarter t-1 and Prec from brace "
            "stage 1a <BRACE_OUT>/cpu_<y> (prec)",
}
STACK_TAIL = "arms layer: explore_x14_stack_hs.bcts (when +BCTS) -> explore_x15_decoders.decoders Wopt10"


def c_text(c: str) -> str:
    return "c = ∞" if c == "inf" else f"c = {c}"


def base_entry(name: str, family: str, graph: bool, sel: dict) -> dict:
    """One base arm: its producer (a key of PRODUCER) and the parameters fixed on the development years."""
    d_star = F.DEV_D_STAR
    if family == "b_plus":
        key = "nongraph" if name in bsr.NONGRAPH else ("O" if name == "O" else name.split("_")[0].split("+")[0])
        fixed = ("—" if key == "nongraph" else "one run per (quarter, support seed), shared by the model seeds"
                 if key == "O" else "run seed 1234 + model seed")
    elif family == "part_a":
        b, x = name.rsplit("+", 1)
        key = "part_a"
        fixed = c_text(d_star["part_a"][b]) + " (D*)" if x == "D*" else c_text(x.removeprefix("D"))
    elif family == "part_b" and name.startswith("TabPFN-"):
        st, x = name.removeprefix("TabPFN-").split("+", 1)
        key = "tabpfn_b"
        fixed = c_text(d_star["part_b"][st]) + " (D*)" if x == "D*" else c_text(x.removeprefix("D"))
    elif family == "part_b":
        f = "nfa" if name.startswith(F.PART_B_NAMES["nfa"]) else "plain"
        arm = "G" + name.split(")", 1)[1]
        key = "lgbm"
        if "(tuned)" in name:
            v = sel["families"][f]["arms"][arm]
            fixed = f"selected.json {f} {arm}: config {v['config']}, {c_text(str(v['c']))}"
        else:
            fixed = f"LightGBM defaults, {c_text(arm.rsplit('+D', 1)[1])}"
    elif family == "v8":
        b, x = name.removeprefix("v8:").split("+", 1)
        key = "v8"
        fixed = c_text(d_star["v8"][b]) + " (D*)" if x == "D*" else c_text(x.removeprefix("D"))
    elif family == "part_c":
        st, x = name.removeprefix("TabPFN-").split("+", 1)
        key = "part_c"
        fixed = {"Dbal": "balanced decoding (analyze_step4c.balanced)",
                 "D*": c_text(d_star["part_c"][st]) + " (D*)"}.get(x, c_text(x.removeprefix("D")))
    elif family == "hs_u":
        key = "hs_u"
        fixed = "U* = U1000" if name.endswith("U1000") else "Uadapt30"
    elif family == "a1g":
        b, x = name.removeprefix("a1g:").rsplit("+", 1)
        key = "a1g"
        fixed = c_text(d_star["a1g"][b]) + " (D*)" if x == "D*" else c_text(x.removeprefix("D"))
    else:
        raise SystemExit(f"{name}: family {family!r}")
    return {"name": name, "family": family, "graph": graph, "producer_key": key, "producer": PRODUCER[key],
            "fixed": fixed}


def matched_entry(name: str) -> dict:
    label = name.removesuffix("+Wopt10")
    comps = F.label_components(label)
    if label.startswith("A:"):
        producer = f"q: part A (post {label[2:]}); " + STACK_TAIL
        fixed = "raw posterior; Wopt10"
    else:
        producer = "; ".join(f"{c}: {COMPONENT_PRODUCER[c]}" for c in comps) + "; " + STACK_TAIL
        fixed = ("T2 weights (analyze_v8.weights_vectorised on the out-of-fold posteriors), BCTS, Wopt10"
                 if label == "T2+BCTS" else ("BCTS, Wopt10" if label.endswith("+BCTS") else "raw posterior, Wopt10"))
        if "Gplain" in comps:
            fixed += "; Gplain = part B plain config 47 (selected.json G+R2+D*), R2 refitted"
    graph = any(c in F.T_COMPONENTS for c in comps) or label.startswith("A:TGAR")
    return {"name": name, "development_names": F.matched_dev_names(name), "components": list(comps),
            "graph": graph, "producer": producer, "fixed": fixed}


def build() -> dict:
    inputs = C.Inputs()
    path = C.resolve(SELECTED)
    if inputs.sha256(path) != SELECTED_SHA256:
        raise SystemExit(f"{SELECTED}: not the registered development selection")
    sel = inputs.read_json(path)
    base = [base_entry(n, fam, g, sel) for n, fam, g in AR.base_order({}, sel, {}, False)]
    matched = [matched_entry(n) for n in F.matched_names(False)]
    names = [m["name"] for m in base]
    if len(base) != 87 or len(set(names)) != 87 or len(matched) != 33 or \
            sum(len(m["development_names"]) for m in matched) != 56 or not set(bsr.B) <= set(names):
        raise SystemExit("the sets are not 87 base arms, 33 matched arms under 56 names, B13 within base")
    return {"about": "fdic_eval/arms_spec.py: the registered comparison sets (fdic_step6_rule appendix A, B)",
            "part_b_selected": {"path": SELECTED, "sha256": SELECTED_SHA256},
            "d_star": F.DEV_D_STAR, "brace": BRACE_PACKAGE,
            "sets": {"base": names, "matched": [m["name"] for m in matched], "b13": list(bsr.B)},
            "b13_in_base": [names.index(a) + 1 for a in bsr.B], "part_b_fixed_arms": list(B.FIXED_ARMS),
            "producers": PRODUCER, "component_producers": COMPONENT_PRODUCER, "stack_tail": STACK_TAIL,
            "base": base, "matched": matched}


def load() -> tuple[dict, str]:
    """arms_spec.json and its sha256 (what arms.py and analyze_fdic.py check against)."""
    if not SPEC.exists():
        raise SystemExit(f"{SPEC}: missing (python fdic_eval/arms_spec.py write)")
    return json.loads(SPEC.read_text(encoding="utf-8")), C.sha256_file(SPEC)


def markdown(spec: dict) -> str:
    """Tables A and B: the producers once (by key), then one row per arm."""
    def cell(s: str) -> str:
        """<placeholders> as {placeholders} (a markdown renderer would take <...> for a tag), pipes escaped."""
        return re.sub(r"<([^<>]+)>", r"{\1}", str(s)).replace("|", "\\|")
    out = ["## Producers of tables A and B ({RUN} = FDIC evaluation run directory, {y} = year, {st} = structure)", "",
           "| Key | Producer (on FDIC) |", "|---|---|"]
    out += [f"| `{k}` | {cell(v)} |" for k, v in spec["producers"].items()]
    out += ["", "Components of the matched arms (q = query posterior, o = out-of-fold posterior):", "",
            "| Component | Source |", "|---|---|"]
    out += [f"| `{k}` | {cell(v)} |" for k, v in spec["component_producers"].items()]
    out += ["", f"Every matched arm: {cell(spec['stack_tail'])}.", "",
            f"Spec: `fdic_eval/arms_spec.json`; part B's development selection `{spec['part_b_selected']['path']}` "
            f"(sha256 `{spec['part_b_selected']['sha256']}`).", "",
            "## Table A: base set, 87 arms", "",
            "| # | Arm | Family | Graph | Producer | Fixed on the development years | B13 |",
            "|---|---|---|---|---|---|---|"]
    for i, m in enumerate(spec["base"], 1):
        out.append(f"| {i} | `{m['name']}` | {m['family']} | {'yes' if m['graph'] else 'no'} | `{m['producer_key']}` | "
                   f"{cell(m['fixed'])} | {'yes' if m['name'] in spec['sets']['b13'] else ''} |")
    out += ["", "## Table B: matched arms (33 arms under 56 names, Wopt10)", "",
            "| # | Arm | Development names | Components | Graph | Fixed on the development years |",
            "|---|---|---|---|---|---|"]
    for i, m in enumerate(spec["matched"], 1):
        comps = ", ".join(f"`{c}`" for c in m["components"]) or f"part A (post `{m['name'][2:].split('+Wopt10')[0]}`)"
        out.append(f"| {i} | `{m['name']}` | {', '.join(f'`{d}`' for d in m['development_names'])} | {comps} | "
                   f"{'yes' if m['graph'] else 'no'} | {cell(m['fixed'])} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    C.module_hashes()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("write", "check", "markdown"))
    args = ap.parse_args(argv)
    if args.cmd == "write":
        if SPEC.exists():
            raise SystemExit(f"{SPEC} exists (written once)")
        SPEC.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"written {SPEC} sha256 {C.sha256_file(SPEC)}")
    elif args.cmd == "check":
        spec, sha = load()
        if spec != build():
            raise SystemExit(f"{SPEC} is not what the code builds now")
        print(f"{SPEC.name} sha256 {sha}: equal to what the code builds")
    else:
        print(markdown(load()[0]))


if __name__ == "__main__":
    main()
