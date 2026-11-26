"""Generate all six LaTeX tables of the DASFAA paper from verified result records."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[3]
REC = WS / "results"
FIGDATA = WS / "paper" / "figures" / "data" / "figdata.json"
OUT = Path(__file__).resolve().parents[1]

PUBLISHED = [
    "TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support",
    "GAT_last", "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf",
]
MARGIN = 0.005
DEV = (2019, 2020, 2021, 2022)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def from_arms(rec: dict, arm: str) -> dict:
    out = {}
    for key, (mf1, acc) in rec["arms"][arm]["episodes"].items():
        q, rho, s = key.split("__")
        out[(q, int(rho), int(s))] = (mf1, acc)
    return out


def from_diag(rec: dict, arm: str) -> dict:
    out = {}
    for key, v in rec["diagnostics"][arm].items():
        q, rho, s = key.split("|")
        out[(q, int(rho), int(s))] = (v["macro_f1"], v["accuracy"])
    return out


def year_mean(eps: dict, year: int, k: int = 0) -> float:
    vals = [v[k] for (q, _, _), v in eps.items() if q.startswith(str(year))]
    assert len(vals) == 36, (year, len(vals))
    return float(np.mean(vals))


def cells(eps: dict, year: int) -> dict:
    c: dict = {}
    for (q, rho, s), v in eps.items():
        if q.startswith(str(year)):
            c.setdefault((rho, s), []).append(v[0])
    assert len(c) == 9 and all(len(x) == 4 for x in c.values()), year
    return {k: float(np.mean(v)) for k, v in c.items()}


def reading(cand: dict, refs: list, year: int) -> tuple:
    cc = cells(cand, year)
    rc = [cells(r, year) for r in refs]
    d = np.array([cc[k] - max(r[k] for r in rc) for k in sorted(cc)])
    if d.mean() > 0 and (d > 0).sum() >= 7:
        verdict = "superior"
    elif d.mean() >= -MARGIN and (d >= -MARGIN).sum() >= 7:
        verdict = "non-inferior"
    else:
        verdict = "neither"
    return float(d.mean()), int((d > 0).sum()), float(d.min()), verdict


def pts(x: float, sign: bool = False) -> str:
    s = f"{100 * x:+.2f}" if sign else f"{100 * x:.2f}"
    return s.replace("-", "$-$") if sign else s


def r2(x: float) -> float:
    return float(Decimal(f"{x:.6f}").quantize(Decimal("0.01"), ROUND_HALF_UP))


def mark(values: list, is_pct: bool = False) -> list:
    scale = 1.0 if is_pct else 100.0
    scaled = [None if v is None else r2(scale * v) for v in values]
    valid = sorted({v for v in scaled if v is not None}, reverse=True)
    out = []
    for v in scaled:
        if v is None:
            out.append("--")
            continue
        s = f"{v:.2f}"
        if valid and v == valid[0]:
            s = rf"\best{{{s}}}"
        elif len(valid) > 1 and v == valid[1]:
            s = rf"\runnerup{{{s}}}"
        out.append(s)
    return out


def data_table() -> str:
    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Property & Interbank & FDIC-1 & FDIC-2 \\",
        r"\midrule",
        r"Source & AI4Risk & U.S.\ Call Reports & U.S.\ Call Reports \\",
        r"Banks / features & 4,548 / 70 & 5,657 / 70 & 4,887 / 70 \\",
        r"Years (dev / test) & 2016--23 (19--22 / 23) & 2008--14 (-- / 11--14) & 2012--18 (-- / 15--18) \\",
        r"Rating rule & \makecell[t]{Agency-derived, imputed,\\quarterly re-ranked} & Composite quartiles & Composite quartiles \\",
        r"Class shares (\%) & $\approx$17 / 36 / 34 / 12 & 25 / 25 / 25 / 25 & 25 / 25 / 25 / 25 \\",
        r"Quarterly change (\%) & 15--69 & 17--30 & 21--29 \\",
        r"Support / query & $\le$400 / $\approx$4,150 & 400 / 5,257 & 400 / 4,487 \\",
        r"Est.\ edges / quarter & $\approx$12.3k & 18.5k--27.8k & 21.1k--27.3k \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def components_table() -> str:
    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lllcc@{}}",
        r"\toprule",
        r"Component & Input features (dim.) & Context & Mean wt. & Active (\%) \\",
        r"\midrule",
        r"$A(P_{\mathrm{pool}})$ & $\phi^{\mathrm{lev}}$, $\boldsymbol{\ell}$ (78) & $\mathcal{S}_t$ & 0.042 & 38 \\",
        r"$A(P_{\mathrm{rec}})$ & $\phi^{\mathrm{lev}}$, $\boldsymbol{\ell}$ (78) & $\mathcal{S}_t$ & 0.083 & 57 \\",
        r"$R(P_{\mathrm{pool}})$ & $\boldsymbol{\ell}$, $\mathbf{e}_{y_{t-1}}$ (8) & $\mathcal{S}_t$ & 0.003 & 11 \\",
        r"$R(P_{\mathrm{rec}})$ & $\boldsymbol{\ell}$, $\mathbf{e}_{y_{t-1}}$ (8) & $\mathcal{S}_t$ & 0.013 & 14 \\",
        r"$R(P_{\mathrm{lgb}})$ & $\boldsymbol{\ell}$, $\mathbf{e}_{y_{t-1}}$ (8) & $\mathcal{S}_t$ & 0.044 & 54 \\",
        r"\addlinespace[1.5pt]",
        r"TabPFN-Lag & $\phi^{\mathrm{lag}}$ (148) & $\mathcal{S}_t$ & 0.227 & 81 \\",
        r"TabPFN-Level & $\phi^{\mathrm{lev}}$ (74) & $\mathcal{S}_t$ & 0.110 & 51 \\",
        r"TabPFN-Lag+H & $\phi^{\mathrm{lag}}$, flag (149) & $\mathcal{D}^{\mathrm{H}}_t$ & 0.329 & 85 \\",
        r"TabPFN-Level+H & $\phi^{\mathrm{lev}}$, flag (75) & $\mathcal{D}^{\mathrm{H}}_t$ & 0.148 & 61 \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def main_table(H: dict, b26: dict, blimix: dict, bultra: dict, hgnn: dict) -> str:
    groups = [
        ("Graph models (estimated $\\mathcal{G}_{t-2}\\to\\mathcal{G}_{t-1}$)", [
            ("TGAR~\\cite{tgar}", "TGAR_support"),
            ("HFTCRNet~\\cite{hftcrnet}", "HFT_support"),
            ("GCN~\\cite{kipf2017gcn}", "GCN_support"),
            ("GAT~\\cite{velickovic2018gat}", "GAT_support"),
            ("BWGNN\\textsuperscript{\\textdagger}~\\cite{tang2022bwgnn}", hgnn["BWGNN_support"]),
            ("GraphSAGE\\textsuperscript{\\textdagger}~\\cite{hamilton2017graphsage}", hgnn["GraphSAGE_support"]),
            ("GPR-GNN\\textsuperscript{\\textdagger}~\\cite{chien2021gprgnn}", hgnn["GPRGNN_support"]),
        ]),
        ("Tabular \\& reference baselines (argmax)", [
            ("Persistence", "persistence"),
            ("Support LR", "support_LR"),
            ("LightGBM, default", "LGBM(default)+Dinf"),
            ("LightGBM, tuned", "LGBM(tuned)+Dinf"),
            ("TabPFN v2, lag rows", "TabPFN-lag+Dinf"),
            ("TabPFN v2, level rows", "TabPFN-sl+Dinf"),
        ]),
        ("Output-aligned single-learner controls", [
            ("LightGBM, tuned + R2 + D*", "LGBM(tuned)+R2+D*"),
            ("TabPFN v2, lag + Stage 2", "TabPFN-lag+BCTS+Wopt10"),
        ]),
        ("Ours (Stage-1 history/multi-view + Stage-2 calibration \\& F1)", [
            ("BRACE", "brace"),
            ("BRACE-2.6\\textsuperscript{\\textdagger}", b26),
            ("BRACE-LimiX\\textsuperscript{\\textdagger}", blimix),
            ("BRACE-Ultra-Bank\\textsuperscript{\\textdaggerdbl}", bultra),
        ]),
    ]
    rows = []
    for _, members in groups:
        for label, arm in members:
            if isinstance(arm, str):
                eps = from_arms(H, arm)
                dev_m = [year_mean(eps, y, 0) for y in DEV]
                dev_a = [year_mean(eps, y, 1) for y in DEV]
                vals = [*dev_m, float(np.mean(dev_m)), float(np.mean(dev_a)),
                        year_mean(eps, 2023, 0), year_mean(eps, 2023, 1)]
            else:
                dev_m = [arm[y][0] for y in DEV]
                dev_a = [arm[y][1] for y in DEV]
                vals = [*dev_m, float(np.mean(dev_m)), float(np.mean(dev_a)),
                        arm[2023][0], arm[2023][1]]
            rows.append((label, vals))
    cols = list(zip(*[v for _, v in rows]))
    marked = [mark(list(c)) for c in cols]
    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.9pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Annual dev MF1} & \multicolumn{2}{c}{2019--22 Mean} & \multicolumn{2}{c}{2023 (held out)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Method & 2019 & 2020 & 2021 & 2022 & MF1 & Acc & MF1 & Acc \\",
        r"\midrule",
    ]
    i = 0
    for name, members in groups:
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{name}}}}} \\")
        for label, _ in members:
            cells_ = [marked[j][i] for j in range(len(cols))]
            lines.append(f"{label} & " + " & ".join(cells_) + r" \\")
            i += 1
        lines.append(r"\addlinespace[1.5pt]")

    brace = from_arms(H, "brace")
    pub_refs = [from_arms(H, a) for a in PUBLISHED]
    s2_ref = [from_arms(H, "TabPFN-lag+BCTS+Wopt10")]

    def summary_lead_row(row_label: str, ref_list: list) -> str:
        dev_reads = [reading(brace, ref_list, y) for y in DEV]
        y23_m, y23_k, _, _ = reading(brace, ref_list, 2023)
        dev_mean_d = float(np.mean([r[0] for r in dev_reads]))
        dev_wins = int(sum(r[1] for r in dev_reads))
        parts = [f"{pts(r[0], True)}" for r in dev_reads]
        parts.append(rf"\multicolumn{{2}}{{c}}{{{pts(dev_mean_d, True)} ({dev_wins}/36)}}")
        parts.append(rf"\multicolumn{{2}}{{c}}{{{pts(y23_m, True)} ({y23_k}/9)}}")
        return f"{row_label} & " + " & ".join(parts) + r" \\"

    lines[-1] = r"\midrule"
    lines.append(summary_lead_row("BRACE $-$ best pub.", pub_refs))
    lines.append(summary_lead_row("BRACE $-$ Stage-2 TabPFN", s2_ref))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def heldout_table(H: dict, vs_pub18_23: dict) -> str:
    brace = from_arms(H, "brace")
    sets = H["sets"]
    rows = [
        ("Base (primary)", sets["base"]),
        ("Base $\\cup$ matched", sets["base"] + sets["matched"]),
        ("Published (preregistered)", PUBLISHED),
    ]
    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{5.2pt}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Comparison set & Arms & Mean $d$ & Cells $d>0$ & Min.\ $d$ & Verdict \\",
        r"\midrule",
    ]
    for label, arms in rows:
        refs = [from_arms(H, a) for a in arms]
        m, k, lo, v = reading(brace, refs, 2023)
        lines.append(f"{label} & {len(arms)} & {pts(m, True)} & {k}/9 & {pts(lo, True)} & {v} \\\\")
    m18 = vs_pub18_23["mean_d"]
    k18 = vs_pub18_23["cells_positive"]
    lo18 = vs_pub18_23["min_d"]
    v18 = vs_pub18_23["verdict"]
    lines.append(
        f"Published + ind./hetero/spec.\\ GNNs\\textsuperscript{{\\textdagger}} & {vs_pub18_23['arms']} & "
        f"{pts(m18, True)} & {k18}/9 & {pts(lo18, True)} & {v18} \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def fdic_table(F1: dict, F2: dict, T2: dict) -> str:
    def cell(r: tuple) -> str:
        m, k, _, v = r
        tag = {"superior": "S", "non-inferior": "N", "neither": "--"}[v]
        return rf"{pts(m, True)}\textsuperscript{{{tag}}}"

    pub1 = [from_arms(F1, a) for a in PUBLISHED]
    pub2 = [from_arms(F2, a) for a in PUBLISHED]
    base1 = [from_arms(F1, a) for a in F1["sets"]["base"]]
    b1 = from_arms(F1, "brace")
    b2 = from_arms(F2, "brace")
    b26 = from_diag(T2, "BRACE-2.6")
    for y in DEV:
        assert abs(year_mean(b2, y) - year_mean(from_diag(T2, "BRACE"), y)) < 1e-12
    empty = ["--"] * 4
    rows = [
        ("Persistence", [pts(year_mean(from_arms(F1, "persistence"), y)) for y in DEV],
         [pts(year_mean(from_arms(F2, "persistence"), y)) for y in DEV]),
        ("BRACE", [pts(year_mean(b1, y)) for y in DEV], [pts(year_mean(b2, y)) for y in DEV]),
        ("BRACE-2.6", empty, [pts(year_mean(b26, y)) for y in DEV]),
        None,
        ("BRACE vs.\\ base", [cell(reading(b1, base1, y)) for y in DEV], empty),
        ("BRACE vs.\\ pub.", [cell(reading(b1, pub1, y)) for y in DEV],
         [cell(reading(b2, pub2, y)) for y in DEV]),
        ("BRACE-2.6 vs.\\ pub.", empty, [cell(reading(b26, pub2, y)) for y in DEV]),
        ("BRACE-2.6 vs.\\ BRACE", empty, [cell(reading(b26, [b2], y)) for y in DEV]),
    ]
    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{FDIC-1} & \multicolumn{4}{c}{FDIC-2} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Method / Reading & 2011 & 2012 & 2013 & 2014 & 2015 & 2016 & 2017 & 2018 \\",
        r"\midrule",
    ]
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        label, a, b = r
        lines.append(f"{label} & " + " & ".join(a + b) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def gad_table(gad: dict) -> str:
    datasets = gad["datasets"]
    pb = gad["protocol_b"]
    ps = gad["protocol_s"]
    wu_b = gad["weights_b_12tfm"]["TrainVal"]
    wu_s = gad["weights_ultra"]["S"]["TrainVal"]

    # (label, val_budget_str, store, key)
    block_b = [
        ("TFM4GAD-v2.5~\\cite{liu2026tfm4gad}", "0", pb, "TFM4GAD-TabPFNv2.5", True),
        ("TFM4GAD-LimiX~\\cite{liu2026tfm4gad}", "0", pb, "TFM4GAD-LimiX-16M", True),
        ("BRACE-Ultra (12c, TO)", "0", pb, "BRACE-Ultra-12TFM-TrainOnly", True),
        ("GADBench max~\\cite{tang2023gadbench}", "100", pb, "GADBench-best", True),
        ("SignGAD~\\cite{huang2026signgad}", "100", pb, "SignGAD", True),
        ("BRACE ($\\mathrm{C0}$)\\textsuperscript{\\S}", "100", pb, "BRACE-C0", False),
        ("BRACE-Ultra (12c)", "100", pb, "BRACE-Ultra-12TFM-TrainVal", True),
    ]
    block_s = [
        ("TFM4GAD-LimiX~\\cite{liu2026tfm4gad}", "0", ps, "TFM4GAD-LimiX-16M", True),
        ("TFM4GAD-v2.5~\\cite{liu2026tfm4gad}", "0", ps, "TFM4GAD-TabPFNv2.5", True),
        ("BRACE-Ultra (TO)\\textsuperscript{*}", "0", ps, "BRACE-Ultra-TrainOnly", True),
        ("SpaceGNN~\\cite{dong2025spacegnn}", "33\\%", ps, "SpaceGNN", True),
        ("ConsisGAD~\\cite{chen2024consisgad}", "33\\%", ps, "ConsisGAD-pub", True),
        ("SignGAD~\\cite{huang2026signgad}", "33\\%", ps, "SignGAD", True),
        ("BRACE ($\\mathrm{C0}$)", "33\\%", ps, "BRACE-v2", True),
        ("BRACE-Ultra\\textsuperscript{*}", "33\\%", ps, "BRACE-Ultra-TrainVal", True),
    ]

    def build_block_rows(spec_list: list) -> list[str]:
        raw_rows = []
        for label, val_tag, store, key, ranked in spec_list:
            au_list = [store[key][d]["auroc"]["mean"] for d in datasets]
            ap_list = [store[key][d]["auprc"]["mean"] for d in datasets]
            vals = [*au_list, *ap_list, float(np.mean(au_list)), float(np.mean(ap_list))]
            raw_rows.append((label, val_tag, vals, ranked))
        n_cols = len(raw_rows[0][2])
        marked = []
        for c_idx in range(n_cols):
            col_vals = [r[2][c_idx] for r in raw_rows]
            rank_vals = [r[2][c_idx] if r[3] else None for r in raw_rows]
            ranked_strs = mark(rank_vals, is_pct=True)
            col_out = []
            for r_idx, (_, _, _, is_rk) in enumerate(raw_rows):
                if is_rk:
                    col_out.append(ranked_strs[r_idx])
                else:
                    col_out.append(f"{r2(col_vals[r_idx]):.2f}")
            marked.append(col_out)
        n_ds = len(datasets)
        out_lines = []
        for idx, (label, val_tag, _, _) in enumerate(raw_rows):
            cells_ = [f"{marked[j][idx]}/{marked[n_ds + j][idx]}" for j in range(n_ds)]
            cells_.append(marked[2 * n_ds][idx])
            cells_.append(marked[2 * n_ds + 1][idx])
            out_lines.append(f"{label} & {val_tag} & " + " & ".join(cells_) + r" \\")
        return out_lines

    lines = [
        r"\scriptsize",
        r"\setlength{\tabcolsep}{0.95pt}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Dataset AUROC / AUPRC (\%)} & \multicolumn{2}{c}{4-Graph Mean} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
        r"Method & Val & Amazon & YelpChi & T-Finance & T-Social & ROC & PRC \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{(a) Protocol B: 10 GADBench splits (100 train labels; Val = validation labels used)}} \\",
    ]
    lines.extend(build_block_rows(block_b))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{@{}l}{\emph{(b) Protocol S: 5 seeds on pinned split (86/459/393/578 train; disjoint S-test)}} \\")
    lines.extend(build_block_rows(block_s))
    lines.append(r"\midrule")
    wt_cells = [f"{wu_b[d]['graph_share_pct']:.1f}/{wu_s[d]['graph_share_pct']:.1f}\\%" for d in datasets]
    b_avg_w = float(np.mean([wu_b[d]["graph_share_pct"] for d in datasets]))
    s_avg_w = float(np.mean([wu_s[d]["graph_share_pct"] for d in datasets]))
    lines.append("Graph wt.\\ (TV, B/S) & -- & " + " & ".join(wt_cells) + rf" & \multicolumn{{2}}{{c}}{{{b_avg_w:.1f}/{s_avg_w:.1f}\%}} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def check(H: dict, F2: dict, T2: dict, b26: dict, blimix: dict, gad: dict) -> None:
    expect = {
        ("brace", 2023): (0.7615, 0.7836),
        ("TGAR_support", 2019): (0.5228, None),
        ("HFT_support", 2023): (0.6678, None),
        ("TabPFN-lag+Dinf", 2023): (0.7523, 0.7743),
        ("persistence", 2023): (0.6895, 0.6958),
    }
    for (arm, y), (mf1, acc) in expect.items():
        eps = from_arms(H, arm)
        assert round(year_mean(eps, y), 4) == mf1, (arm, y, year_mean(eps, y))
        if acc is not None:
            assert round(year_mean(eps, y, 1), 4) == acc, (arm, y)
    assert round(b26[2023][0], 4) == 0.7679 and round(b26[2023][1], 4) == 0.7901
    assert round(blimix[2023][0], 4) == 0.7615 and round(blimix[2023][1], 4) == 0.7843
    assert [round(blimix[y][0], 4) for y in DEV] == [0.6826, 0.6586, 0.7014, 0.7601]
    brace = from_arms(H, "brace")
    m, k, lo, v = reading(brace, [from_arms(H, a) for a in H["sets"]["base"]], 2023)
    assert (round(m, 4), k, round(lo, 4), v) == (0.0057, 9, 0.0007, "superior"), (m, k, lo, v)
    m, k, _, v = reading(from_diag(T2, "BRACE-2.6"), [from_arms(F2, a) for a in PUBLISHED], 2020)
    assert (round(m, 4), k, v) == (0.0009, 8, "superior"), (m, k, v)
    assert [round(gad["weights_s"]["BRACE"][d]["graph_share_pct"], 1) for d in gad["datasets"]] == [
        2.2, 96.5, 66.6, 100.0
    ]


def main() -> None:
    H = load(REC / "holdout2023" / "arms" / "arms_fdic_y2023.json")
    F1 = load(REC / "fdic" / "arms" / "arms_fdic_primary.json")
    F2 = load(REC / "fdic_new_panel" / "arms" / "arms_fdicnew_primary.json")
    T2 = load(REC / "fdic_new_panel" / "test_fdic_new_panel_20261007.json")
    T23 = load(REC / "tests_2021_2023" / "test_2023_20261003.json")
    dev26 = load(REC / "brace26" / "dev_summary.json")["yearly"]
    b26 = {y: (dev26[str(y)]["macro_f1"], dev26[str(y)]["accuracy"]) for y in DEV}
    e23 = from_diag(T23, "BRACE-2.6")
    b26[2023] = (year_mean(e23, 2023), year_mean(e23, 2023, 1))

    bl_raw = load(REC / "limix" / "bank_limix_summary.json")["yearly"]
    blimix = {y: (bl_raw[str(y)]["BRACE_LimiX"]["macro_f1"], bl_raw[str(y)]["BRACE_LimiX"]["accuracy"])
              for y in (*DEV, 2023)}
    figdata = load(FIGDATA)
    gad = figdata["gad"]
    ub_v35 = figdata["ultra_bank"]["stacked"]["BRACE_Ultra_Bank_v35_18c"]
    bultra = {y: (ub_v35["mf1"][i], ub_v35["acc"][i]) for i, y in enumerate(DEV)}
    bultra[2023] = (None, None)
    hg_arms = figdata["hetero_gnn"]["protocol1"]["arms"]
    hgnn = {
        k: {y: (hg_arms[k]["mf1"][i], hg_arms[k]["acc"][i]) for i, y in enumerate((*DEV, 2023))}
        for k in ("BWGNN_support", "GraphSAGE_support", "GPRGNN_support")
    }
    vs_pub18_23 = figdata["hetero_gnn"]["protocol1"]["brace_vs_pub18_2023"]

    check(H, F2, T2, b26, blimix, gad)

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tab_data.tex": data_table(),
        "tab_components.tex": components_table(),
        "tab_main.tex": main_table(H, b26, blimix, bultra, hgnn),
        "tab_heldout.tex": heldout_table(H, vs_pub18_23),
        "tab_fdic.tex": fdic_table(F1, F2, T2),
        "tab_gad.tex": gad_table(gad),
    }
    for name, content in outputs.items():
        assert all(ord(ch) < 128 for ch in content), f"Non-ASCII in {name}"
        (OUT / name).write_text(content, encoding="utf-8", newline="\n")
    print("Generated tables:", ", ".join(outputs))


if __name__ == "__main__":
    main()
