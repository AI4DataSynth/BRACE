"""Collect verified numbers behind all figures and text of the DASFAA paper into data/figdata.json."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[3]
ROOT = WS
RES = ROOT / "results"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT = DATA_DIR / "figdata.json"

YEARS = [2019, 2020, 2021, 2022, 2023]
DEV = YEARS[:4]
CAL1, CAL2 = [2011, 2012, 2013, 2014], [2015, 2016, 2017, 2018]
CELLS = [[rs, s] for rs in (0, 1, 2) for s in (43, 44, 45)]
MARGIN, MIN_CELLS = -0.005, 7
PUBLISHED = [
    "TGAR_last", "TGAR_support", "HFT_last", "HFT_support", "GCN_last", "GCN_support", "GAT_last",
    "GAT_support", "LGBM(default)+Dinf", "LGBM(tuned)+Dinf", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf",
]
GRAPH, TABULAR = PUBLISHED[:8], PUBLISHED[8:]
OTHERS = ["persistence", "support_LR"]
VARIANTS = [
    "no_bcts", "ts", "bcts_argmax", "bcts_mapem10_argmax", "plain_argmax", "w_support", "w_prev",
    "w_both_unbalanced", "w_equal", "only_tabpfn", "only_lr", "drop_recency", "drop_history_context",
]
COMPONENTS = ["SLP0", "SLPr", "M2_0", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "Gplain", "TabPFN-hssl"]
SCORES = ["nll", "brier", "ece", "nll_prior", "brier_prior", "ece_prior"]
TFM = {
    "C0": "TabPFN v2", "C1": "TabPFN-2.5", "C2": "TabPFN-2.5, synthetic-only", "C3": "TabPFN-2.6",
    "C4": "TabPFN-3", "C5": "TabPFN-3.5",
}
SUPPORT_REFS = ["persistence", "support_LR", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf"]
ERROR_METRICS = [
    "f1_0", "f1_1", "f1_2", "f1_3", "mae", "qwk", "change_rate_true", "change_rate_pred",
    "change_precision",
]
GAD_DATASETS = ["Amazon", "YelpChi", "T-Finance", "T-Social"]
GAD_SHORT = {"Amazon": "amazon", "YelpChi": "yelp", "T-Finance": "tfinance", "T-Social": "tsocial"}


def load(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def load_ws(rel: str) -> dict:
    return json.loads((WS / rel).read_text(encoding="utf-8"))


def mean(values) -> float:
    return float(np.mean(values))


def from_scoring(diag: dict) -> dict:
    return {k.replace("|", "__"): [v["macro_f1"], v["accuracy"]] for k, v in diag.items()}


def year_mean(eps: dict, year: int, i: int = 0) -> float:
    vals = [v[i] for k, v in eps.items() if int(k[:4]) == year]
    assert len(vals) == 36, (year, len(vals))
    return mean(vals)


def cell_means(eps: dict, year: int, i: int = 0) -> list:
    by: dict = {}
    for key, v in eps.items():
        t, rs, s = key.split("__")
        if int(t[:4]) == year:
            by.setdefault((int(rs), int(s)), []).append((t, v[i]))
    assert sorted(by) == [tuple(c) for c in CELLS] and all(len(x) == 4 for x in by.values())
    return [mean([v for _, v in sorted(by[tuple(c)])]) for c in CELLS]


def verdict(d: list) -> str:
    if np.mean(d) > 0 and sum(x > 0 for x in d) >= MIN_CELLS:
        return "SUPERIOR"
    if np.mean(d) >= MARGIN and sum(x >= MARGIN for x in d) >= MIN_CELLS:
        return "NON_INFERIOR"
    return "NEITHER"


def lead(cand: dict, refs: list, years: list) -> dict:
    out = {"d": [], "mean_d": [], "cells_positive": [], "min_d": [], "verdict": []}
    for y in years:
        best = [max(col) for col in zip(*(cell_means(r, y) for r in refs))]
        d = [a - b for a, b in zip(cell_means(cand, y), best)]
        out["d"].append(d)
        out["mean_d"].append(mean(d))
        out["cells_positive"].append(sum(x > 0 for x in d))
        out["min_d"].append(min(d))
        out["verdict"].append(verdict(d))
    return out


def means(eps: dict, years: list) -> dict:
    return {"mf1": [year_mean(eps, y) for y in years], "acc": [year_mean(eps, y, 1) for y in years]}


def max_gap(a: dict, b: dict) -> float:
    return max(abs(x[i] - b[k][i]) for k, x in a.items() for i in (0, 1))


def teaser(h: dict, gs: dict, p1: dict) -> dict:
    arms = h["arms"]
    mf1 = {a: [year_mean(arms[a]["episodes"], y) for y in YEARS] for a in PUBLISHED + ["brace", "persistence"]}
    hetero_6 = ["BWGNN_last", "BWGNN_support", "GraphSAGE_last", "GraphSAGE_support", "GPRGNN_last", "GPRGNN_support"]
    for a in hetero_6:
        mf1[a] = [float(p1["yearly_arms"][a][str(y)]["mf1"]) for y in YEARS]
    out = {"years": YEARS, "brace": mf1["brace"], "persistence": mf1["persistence"]}
    for name, group in (("best_graph", GRAPH + hetero_6), ("best_pub12_graph", GRAPH), ("best_tabular", TABULAR)):
        best = [max(group, key=lambda a: mf1[a][i]) for i in range(len(YEARS))]
        out[name] = [mf1[a][i] for i, a in enumerate(best)]
        out[name + "_arm"] = best
    quarters = [f"{y}Q{q}" for y in YEARS for q in (1, 2, 3, 4)]
    t = gs["targets"]
    out["quarters"] = quarters
    out["own_prev_acc"] = [t[q]["neighbours"]["own_previous_acc"] for q in quarters]
    out["neigh_major_acc"] = [t[q]["neighbours"]["neighbour_majority_acc"] for q in quarters]
    for key, src in (("chance", "chance"), ("edge_homophily", "edge_homophily"),
                     ("adj_homophily", "adjusted_homophily"), ("label_info", "label_informativeness")):
        out[key] = [t[q]["y_t"][src] for q in quarters]
    return out


def main_table(h: dict, dev26: dict, t23: dict, bl: dict, p1: dict) -> dict:
    arms = h["arms"]
    out = {a: means(arms[a]["episodes"], YEARS) for a in PUBLISHED + OTHERS + ["brace"]}
    for a in ("BWGNN_support", "BWGNN_last", "GraphSAGE_support", "GraphSAGE_last", "GPRGNN_support", "GPRGNN_last"):
        ya = p1["yearly_arms"][a]
        out[a] = {
            "mf1": [float(ya[str(y)]["mf1"]) for y in YEARS],
            "acc": [float(ya[str(y)]["acc"]) for y in YEARS],
        }
    eps = from_scoring(t23["diagnostics"]["BRACE-2.6"])
    assert abs(year_mean(eps, 2023) - t23["annual"]["BRACE-2.6"]["2023"]["mean"]) < 1e-12
    h23 = {k: v for k, v in arms["brace"]["episodes"].items() if k.startswith("2023")}
    assert max_gap(from_scoring(t23["diagnostics"]["BRACE"]), h23) < 1e-9
    dev = [dev26["yearly"][str(y)] for y in DEV]
    out["brace26"] = {"mf1": [x["macro_f1"] for x in dev] + [year_mean(eps, 2023)],
                      "acc": [x["accuracy"] for x in dev] + [year_mean(eps, 2023, 1)]}
    limix_yr = [bl["yearly"][str(y)]["BRACE_LimiX"] for y in YEARS]
    out["brace_limix"] = {"mf1": [x["macro_f1"] for x in limix_yr],
                          "acc": [x["accuracy"] for x in limix_yr]}
    return out


def fdic(rec: dict, calendar: list, cands: dict) -> dict:
    arms = rec["arms"]
    years = [int(y) for y in rec["years"]]
    refs = [arms[a]["episodes"] for a in PUBLISHED]
    names = PUBLISHED + OTHERS
    return {
        "years": years,
        "calendar_years": calendar,
        "cell_order": CELLS,
        "lead": {k: lead(e, refs, years) for k, e in cands.items()},
        "arms": {**{k: means(e, years) for k, e in cands.items()},
                 **{a: means(arms[a]["episodes"], years) for a in names}},
    }


def ablation(ab: dict) -> dict:
    assert ab["scores"][2:] == SCORES

    def row(name: str) -> dict:
        vb = ab["vs_brace"][name]
        return {
            m: {
                "dev": {"mean_d": mean([vb[str(y)][m]["mean_d"] for y in DEV]),
                        "cells_below": sum(vb[str(y)][m]["cells_below"] for y in DEV)},
                "2023": {"mean_d": vb["2023"][m]["mean_d"], "cells_below": vb["2023"][m]["cells_below"]},
            }
            for m in ("mf1", "acc")
        }

    cal = {}
    for name in ("brace", "no_bcts", "ts"):
        yr = ab["yearly"][name]
        cal[name] = {"dev": {k: mean([yr[str(y)][k] for y in DEV]) for k in SCORES},
                     "2023": {k: yr["2023"][k] for k in SCORES}}
    return {
        "variants": VARIANTS,
        "rows": {v: row(v) for v in VARIANTS},
        "drop_one": {c: row(f"drop_{c}") for c in COMPONENTS},
        "single": {c: row(f"single_{c}") for c in COMPONENTS},
        "calibration": cal,
    }


def graph(gp: dict, ga: dict, tg: dict) -> dict:
    dev = gp["development_mf1_by_setting"]
    smooth, correct = [0.0, 0.2, 0.5, 0.8], [0.0, 0.5, 0.9]
    grid = [[dev[f"{c}_{s}"] for c in correct] for s in smooth]
    cs = {
        "alpha_smooth": smooth, "alpha_correct": correct, "dev_mf1": grid,
        "delta_mf1": [[v - dev["0.0_0.0"] for v in row] for row in grid],
        "chosen": gp["chosen_on_development_years"],
    }

    retrain = {"years": DEV, "methods": {}}
    for method, graphs in ga["methods"].items():
        keys = list(graphs["empty_selfloop"][str(DEV[0])]["last"]["cells"])
        block = {"cell_order": [[int(x) for x in k.split(":")] for k in keys]}
        for g, by_year in graphs.items():
            block[g] = {}
            for r in ("last", "support", "oracle"):
                rows = [by_year[str(y)][r] for y in DEV]
                assert all(list(x["cells"]) == keys for x in rows)
                block[g][r] = {
                    "delta_mf1": [x["delta"]["mf1"] for x in rows],
                    "delta_acc": [x["delta"]["acc"] for x in rows],
                    "cells_mf1": [[x["cells"][k]["delta"]["mf1"] for k in keys] for x in rows],
                    "cells_acc": [[x["cells"][k]["delta"]["acc"] for k in keys] for x in rows],
                }
        retrain["methods"][method] = block

    keys = [f"{rs}/{s}" for rs, s in CELLS]
    tabpfn = {"years": DEV, "cell_order": CELLS, "decoders": {}}
    for dec in ("Dinf", "BCTS+Wopt10"):
        rows = [tg["years"][str(y)]["decoders"][dec] for y in DEV]
        tabpfn["decoders"][dec] = {
            "cells_mf1": [[x["graph_minus_baseline"]["macro_f1_by_cell"][k] for k in keys] for x in rows],
            "mean_mf1": [x["graph_minus_baseline"]["macro_f1_mean"] for x in rows],
            "mean_acc": [x["graph_minus_baseline"]["accuracy"] for x in rows],
            "graph_mf1": [x["graph"]["macro_f1"] for x in rows],
            "baseline_mf1": [x["baseline"]["macro_f1"] for x in rows],
        }

    vs = [gp["versus"][str(y)]["probe_B - probe_A"] for y in YEARS]
    probe = {"years": YEARS, "cells": vs[0]["mf1"]["cells"]}
    for m in ("mf1", "acc"):
        probe[m] = {k: [x[m][k] for x in vs] for k in ("mean_d", "cells_above", "cells_below")}
    return {"cs": cs, "retrain": retrain, "tabpfn_graph": tabpfn, "probe": probe}


def support(ss: dict, dev_arms: dict) -> dict:
    keys = [f"{rs}/{s}" for rs, s in CELLS]
    out = {
        "k": [int(k) for k in ss["sizes"]], "years": DEV, "cell_order": CELLS,
        "brace_mf1": [], "lead": [], "mean_lead": [], "cells_positive": [],
    }
    for k in ss["sizes"]:
        yrs = [ss["sizes"][k]["years"][str(y)] for y in DEV]
        cells = [[min(x["brace_difference"][m]["d_by_cell"][c] for m in SUPPORT_REFS) for c in keys] for x in yrs]
        out["brace_mf1"].append([x["methods"]["BRACE"]["mf1"] for x in yrs])
        out["lead"].append(cells)
        out["mean_lead"].append([mean(c) for c in cells])
        out["cells_positive"].append([sum(v > 0 for v in c) for c in cells])
    i = out["k"].index(100)
    ref = lead(dev_arms["brace"]["episodes"], [dev_arms[a]["episodes"] for a in SUPPORT_REFS], DEV)
    for j, y in enumerate(DEV):
        assert max(abs(a - b) for a, b in zip(ref["d"][j], out["lead"][i][j])) < 1e-12
        assert abs(year_mean(dev_arms["brace"]["episodes"], y) - out["brace_mf1"][i][j]) < 1e-12
    return out


def tfm(sr: dict, dev26: dict, nt: dict, bl: dict) -> dict:
    out = {
        "years": DEV,
        "arm": "hs1+BCTS+Wopt10",
        "names": {**TFM, "TABICL": "TabICL v2", "LIMIX": "LimiX-16M"},
        "mf1": {c: [sr["results"][c][str(y)]["hs1+BCTS+Wopt10"]["macro_f1"] for y in DEV] for c in TFM},
    }
    out["mf1"]["TABICL"] = [nt["results"]["tabicl"][str(y)]["hs1+BCTS+Wopt10"]["macro_f1"] for y in DEV]
    out["mf1"]["LIMIX"] = [bl["yearly"][str(y)]["single_backbone"]["hs1+BCTS+Wopt10"]["macro_f1"] for y in DEV]
    out["limix_hssl_mf1"] = [bl["yearly"][str(y)]["single_backbone"]["hssl+BCTS+Wopt10"]["macro_f1"] for y in DEV]

    yr = [dev26["yearly"][str(y)] for y in DEV]
    out["brace26"] = {"mf1": [x["macro_f1"] for x in yr], "acc": [x["accuracy"] for x in yr]}
    for ref in ("vs_brace", "vs_brace25"):
        out["brace26"][ref] = {
            "mean_d": [x[ref]["mean_d"] for x in yr],
            "cells_positive": [x[ref]["cells_positive"] for x in yr],
        }

    lyr = [bl["yearly"][str(y)] for y in YEARS]
    out["brace_limix"] = {
        "years": YEARS,
        "mf1": [x["BRACE_LimiX"]["macro_f1"] for x in lyr],
        "acc": [x["BRACE_LimiX"]["accuracy"] for x in lyr],
        "vs_brace": {
            "mean_d": [x["vs_BRACE_v2"]["mean_d"] for x in lyr],
            "cells_positive": [x["vs_BRACE_v2"]["cells_positive"] for x in lyr],
        },
        "vs_published": {
            "mean_d": [x["vs_published_max"]["mean_d"] for x in lyr],
            "cells_positive": [x["vs_published_max"]["cells_positive"] for x in lyr],
        },
    }
    return out


def error(pa: dict) -> dict:
    quarters = list(pa["quarterly"])
    return {
        "years": YEARS,
        "arms": {a: {m: [pa["yearly"][str(y)][a][m][0] for y in YEARS] for m in ERROR_METRICS}
                 for a in ("brace", "TabPFN-lag+Dinf")},
        "quarters": quarters,
        "quarterly_mf1": {a: [pa["quarterly"][q][a]["mf1"] for q in quarters] for a in pa["arms"] if a != "O"},
    }


def runtime(rt: dict) -> dict:
    producers = {}
    for name, by_year in rt["producers"].items():
        devices = {by_year[str(y)]["device"] for y in YEARS}
        assert len(devices) == 1
        producers[name] = {"device": devices.pop(), "seconds": [by_year[str(y)]["seconds"] for y in YEARS]}
    return {"years": YEARS, "producers": producers, "brace_stacking": rt["brace_stacking"]}


def readings(rec: dict, an: dict, years: list, calendar: list) -> dict:
    arms = rec["arms"]
    members = {
        "base": rec["sets"]["base"],
        "base+matched": rec["sets"]["base"] + rec["sets"]["matched"],
        "published": PUBLISHED,
    }
    sets = {}
    for name, names in members.items():
        r = lead(arms["brace"]["episodes"], [arms[a]["episodes"] for a in names], years)
        row = {"arms": len(names), **{k: r[k] for k in ("mean_d", "cells_positive", "min_d", "verdict")}}
        if name != "published":
            got = an["readings"][name]
            assert got["arms"] == len(names)
            ys = [got["years"][str(y)] for y in years]
            for j, g in enumerate(ys):
                assert r["d"][j] == [g["d_by_cell"][f"{rs}/{s}"] for rs, s in CELLS]
                assert r["verdict"][j] == ("SUPERIOR" if g["SUPERIOR"] else
                                           "NON_INFERIOR" if g["NON_INFERIOR"] else "NEITHER")
            row.update({k: [g[k] for g in ys] for k in ("mean_d", "cells_positive", "min_d")})
        sets[name] = row
    boot = {}
    for name in ("base", "base+matched"):
        b = [an["bootstrap"]["years"][str(y)]["brace"][name] for y in years]
        boot[name] = {k: [x[k] for x in b]
                      for k in ("ci95", "share_d_positive", "share_criterion_holds", "share_non_inferior_holds")}
    return {
        "years": years,
        "calendar_years": calendar,
        "sets": sets,
        "bootstrap": {"resamples": an["bootstrap"]["resamples"], "sets": boot},
    }


def repro(rp: dict) -> dict:
    native = {}
    for model, v in rp["native"].items():
        cols = list(v["rows"])
        native[model] = {k: v[k] for k in ("f1_mean_abs", "f1_max_abs", "acc_mean_abs", "acc_max_abs")}
        native[model]["columns"] = cols
        for k in ("ours_f1", "official_f1", "ours_acc", "official_acc"):
            native[model][k] = [v["rows"][c][k] for c in cols]
    ladder = {"years": DEV}
    for model, by_year in rp["ladder"].items():
        ladder[model] = {k: [by_year[str(y)][k] for y in DEV]
                         for k in ("official_aligned", "oracle", "support", "epoch_2000", "persistence")}
    w = rp["same_window"]
    targets = list(w)
    window = {
        "targets": targets,
        "official_column": [w[t]["official_column"] for t in targets],
        "persistence": [w[t]["persistence"]["f1"] for t in targets],
    }
    window["mean_persistence"] = mean(window["persistence"])
    for model in ("TGAR", "HFTCRNet", "GCN", "GAT"):
        ours, off = [w[t][model]["f1"] for t in targets], [w[t][model]["official_f1"] for t in targets]
        window[model] = {
            "f1": ours, "official_f1": off, "mean_f1": mean(ours),
            "mean_official_f1": mean([x for x in off if x is not None]),
        }
    return {"native": native, "ladder": ladder, "same_window": window}


def build_ultra_bank() -> dict:
    ub = load_ws("results/ultra_bank/summary.json")
    stacked = {}
    keep_stacked = [
        "BRACE_v2", "BRACE_25", "BRACE_LimiX", "BRACE_26",
        "BRACE_CF_13", "BRACE_CF_16_TabICL", "BRACE_CF_16_v35",
        "BRACE_26_plus_net_hssl", "BRACE_26_plus_net_both",
        "BRACE_Ultra_Bank_15c", "BRACE_Ultra_Bank_plus_NetR2_16c",
        "BRACE_Ultra_Bank_v2_19c", "BRACE_Ultra_Bank_v35_18c",
    ]
    for k in keep_stacked:
        v = ub["stacked_models"][k]
        stacked[k] = {
            "n_components": int(v["n_components"]),
            "four_year_mean_mf1": float(v["four_year_mean_mf1"]),
            "four_year_mean_acc": float(v["four_year_mean_acc"]),
            "mf1": [float(v["yearly"][str(y)]["mf1"]) for y in DEV],
            "acc": [float(v["yearly"][str(y)]["acc"]) for y in DEV],
            "max_kkt_violation": float(v["max_kkt_violation"]),
            "max_bcts_grad": float(v["max_bcts_grad"]),
            "family_mean_weights": {fk: float(fv) for fk, fv in v["family_mean_weights"].items()},
            "vs_BRACE_26": {
                "mean_mf1_diff": float(v["vs_BRACE_26"]["mean_mf1_diff"]),
                "ep_wins_of_144": int(v["vs_BRACE_26"]["ep_wins_of_144"]),
            } if v.get("vs_BRACE_26") else None,
            "vs_BRACE_v2": {
                "mean_mf1_diff": float(v["vs_BRACE_v2"]["mean_mf1_diff"]),
                "ep_wins_of_144": int(v["vs_BRACE_v2"]["ep_wins_of_144"]),
            } if v.get("vs_BRACE_v2") else None,
        }
    standalone = {}
    for k, v in ub["standalone_bcts_wopt10"].items():
        standalone[k] = {
            "mean_mf1": float(v["mean_mf1"]),
            "mean_acc": float(v["mean_acc"]),
            "mf1": [float(v["yearly"][str(y)]["mf1"]) for y in DEV],
            "acc": [float(v["yearly"][str(y)]["acc"]) for y in DEV],
        }
    return {"years": DEV, "stacked": stacked, "standalone": standalone}


def build_hetero_gnn(p1: dict, p2: dict, gpr: dict) -> dict:
    p1_arms = {}
    for k in (
        "BWGNN_support", "BWGNN_last", "BWGNN+R2", "M1+BWGNN",
        "GraphSAGE_support", "GraphSAGE_last", "GraphSAGE+R2", "M1+GraphSAGE",
        "GPRGNN_support", "GPRGNN_last", "GPRGNN+R2", "M1+GPRGNN",
    ):
        ya = p1["yearly_arms"][k]
        p1_arms[k] = {
            "mf1": [float(ya[str(y)]["mf1"]) for y in YEARS],
            "acc": [float(ya[str(y)]["acc"]) for y in YEARS],
            "dev_mean_mf1": float(ya["dev_2019_2022_mean"]["mf1"]),
            "dev_mean_acc": float(ya["dev_2019_2022_mean"]["acc"]),
        }
    vs_het6 = p1["cellwise_set_comparisons"]["BRACE"]["vs_new_6_hetero_gnn_arms"]
    vs_pub18 = p1["cellwise_set_comparisons"]["BRACE"]["vs_expanded_18_published_arms"]
    assert sum(int(vs_pub18[str(y)]["cells_where_new_gnn_exceeded_pub12_max"]) for y in YEARS) == 0
    p2_arms = {}
    for k in ("MLP", "BWGNN", "GPRGNN", "GraphSAGE", "GCN"):
        ya = p2["yearly_arms"][k]
        p2_arms[k] = {
            "mf1": [float(ya[str(y)]["mf1"]) for y in YEARS],
            "acc": [float(ya[str(y)]["acc"]) for y in YEARS],
            "dev_mean_mf1": float(ya["dev_2019_2022_mean"]["mf1"]),
            "dev_mean_acc": float(ya["dev_2019_2022_mean"]["acc"]),
        }
    cell_keys = [f"{rs}/{s}" for rs, s in CELLS]
    gnn_minus_mlp = {}
    for k in ("BWGNN", "GPRGNN", "GraphSAGE", "GCN"):
        gp = p2["gnn_minus_mlp_paired"][k]
        by_y = gp["by_year"]
        gnn_minus_mlp[k] = {
            "dev_mean_d": float(gp["dev_2019_2022_mean_d_gnn_minus_mlp"]),
            "y2023_mean_d": float(gp["heldout_2023_mean_d_gnn_minus_mlp"]),
            "mean_d": [float(by_y[str(y)]["mean_d"]) for y in YEARS],
            "cells_positive": [int(by_y[str(y)]["cells_positive"]) for y in YEARS],
            "cells_d": [[float(by_y[str(y)]["d_by_cell"][ck]) for ck in cell_keys] for y in YEARS],
        }
    p1_sup = gpr["protocol1_published_70d"]["dev_2019_2022_support_selected_episodes"]
    p2_val = gpr["protocol2_transductive_sl_74d"]["dev_2019_2022_best_val_episodes"]
    return {
        "years": YEARS,
        "protocol1": {
            "arms": p1_arms,
            "brace_vs_hetero6_2023": {
                "mean_d": float(vs_het6["2023"]["mean_d"]),
                "min_d": float(vs_het6["2023"]["min_d"]),
                "cells_positive": int(vs_het6["2023"]["cells_positive"]),
            },
            "brace_vs_pub18_2023": {
                "arms": int(vs_pub18["2023"]["arms"]),
                "mean_d": float(vs_pub18["2023"]["mean_d"]),
                "min_d": float(vs_pub18["2023"]["min_d"]),
                "cells_positive": int(vs_pub18["2023"]["cells_positive"]),
                "verdict": str(vs_pub18["2023"]["verdict"]).lower(),
            },
        },
        "protocol2": {
            "arms": p2_arms,
            "gnn_minus_mlp": gnn_minus_mlp,
        },
        "gpr_gamma": {
            "p1_dev_odd_hops_sum": float(p1_sup["odd_hops_signed_sum_mean"]),
            "p1_dev_even_hops_sum": float(p1_sup["even_hops_k2_to_k10_signed_sum_mean"]),
            "p1_dev_gamma0": float(p1_sup["per_step"]["gamma_0"]["mean"]),
            "p2_dev_gamma0": float(p2_val["per_step"]["gamma_0"]["mean"]),
            "p2_dev_prop_sum": float(p2_val["propagation_k1_to_k10_signed_sum_mean"]),
        },
    }


def build_gad() -> dict:
    gs = load("gad/summary.json")
    gl = load_ws("results/limix/gad_s_limix_summary.json")
    rem = json.loads((DATA_DIR / "gad_remote_verified.json").read_text(encoding="utf-8"))

    # 1. Protocol S rows from interbank-rating/results/gad/summary.json (already in %)
    proto_s: dict = {}
    weights_v2: dict = {}
    for r in gs["rows"]:
        ds = r["dataset"]
        key = r["key"]
        assert r["n"] == 5 and r["seeds"] == [0, 1, 2, 3, 4]
        ddof1_scale = float(np.sqrt(5.0 / 4.0)) if gs.get("std_ddof", 0) == 0 else 1.0
        proto_s.setdefault(key, {})[ds] = {
            m: {"mean": float(r["metrics"][m]["mean"]), "std": float(r["metrics"][m]["std"]) * ddof1_scale}
            for m in ("auroc", "auprc", "macro_f1")
        }
        if key == "BRACE-v2":
            ws = []
            for s_key, rel in sorted(r["records"].items()):
                rec = json.loads((ROOT / rel).read_text(encoding="utf-8"))
                ws.append(rec["versions"]["v2"]["mixture"]["weights"])
            mw = np.mean(ws, axis=0)
            weights_v2[ds] = {
                "components": ["TabPFN-ego", "TabPFN-graph", "LR-ego", "LR-graph"],
                "mean": [float(x) for x in mw],
                "ego_share_pct": float(100.0 * (mw[0] + mw[2])),
                "graph_share_pct": float(100.0 * (mw[1] + mw[3])),
            }

    # 2. BRACE-LimiX Protocol S rows + mixture weights
    weights_limix: dict = {}
    for ds_label, ds_short in GAD_SHORT.items():
        for key in ("BRACE-LimiX-v2", "BRACE-LimiX-ego", "LimiX-ego", "LimiX-graph"):
            cell = gl["cells"][ds_short][key]
            assert cell["auroc"]["n"] == 5
            proto_s.setdefault(key, {})[ds_label] = {
                m: {"mean": 100.0 * float(cell[m]["mean"]), "std": 100.0 * float(cell[m]["std"])}
                for m in ("auroc", "auprc", "macro_f1")
            }
        ws_l = []
        for s in range(5):
            rec_l = load_ws(f"results/limix/gad_out/{ds_short}/seed_{s}/record.json")
            ws_l.append(rec_l["versions"]["v2"]["mixture"]["weights"])
        mw_l = np.mean(ws_l, axis=0)
        weights_limix[ds_label] = {
            "components": ["LimiX-ego", "LimiX-graph", "LR-ego", "LR-graph"],
            "mean": [float(x) for x in mw_l],
            "ego_share_pct": float(100.0 * (mw_l[0] + mw_l[2])),
            "graph_share_pct": float(100.0 * (mw_l[1] + mw_l[3])),
        }

    # 3. Remote verified GAD-specific baselines on Protocol S (GTAN, DGA-GNN, ConsisGAD, SpaceGNN)
    by_grp = defaultdict(list)
    for rec in rem["records"]:
        by_grp[(rec["protocol"], rec["method"], rec["graph_input"], rec["dataset"])].append(rec)

    def summarize_remote(proto: str, method: str, g_in: str, ds_short: str, expected_n: int) -> dict:
        recs = sorted(by_grp[(proto, method, g_in, ds_short)], key=lambda x: x["seed"])
        assert len(recs) == expected_n and [x["seed"] for x in recs] == list(range(expected_n)), (
            proto, method, g_in, ds_short, len(recs)
        )
        out_m: dict = {}
        for m in ("auroc", "auprc", "macro_f1"):
            arr = 100.0 * np.array([x["test"][m] for x in recs], dtype=float)
            out_m[m] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1))}
        if all("rec_at_k" in x["test"] for x in recs):
            arr_rk = 100.0 * np.array([x["test"]["rec_at_k"] for x in recs], dtype=float)
            out_m["rec_at_k"] = {"mean": float(np.mean(arr_rk)), "std": float(np.std(arr_rk, ddof=1))}
        return out_m

    def summarize_remote_available(proto: str, method: str, g_in: str, ds_short: str, expected_seeds: list[int]) -> dict:
        recs = sorted(by_grp[(proto, method, g_in, ds_short)], key=lambda x: x["seed"])
        assert [x["seed"] for x in recs] == expected_seeds, (
            proto, method, g_in, ds_short, [x["seed"] for x in recs], expected_seeds
        )
        out_m: dict = {"n": len(recs), "seeds": expected_seeds}
        for m in ("auroc", "auprc", "macro_f1"):
            arr = 100.0 * np.array([x["test"][m] for x in recs], dtype=float)
            out_m[m] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}
        return out_m

    for ds_label, ds_short in GAD_SHORT.items():
        g_consis = "hetero" if ds_short in ("amazon", "yelp") else "homo"
        proto_s.setdefault("ConsisGAD", {})[ds_label] = summarize_remote("S", "consis", g_consis, ds_short, 5)
        proto_s.setdefault("GTAN", {})[ds_label] = summarize_remote("S", "gtan", "", ds_short, 5)
        proto_s.setdefault("SpaceGNN", {})[ds_label] = summarize_remote("S", "space", "", ds_short, 5)
        # Use multi-head-fixed DGA-GNN wherever multi-head attention applies (yelp, tsocial)
        if ("S", "dgagnn_fix", "", ds_short) in by_grp:
            chosen_dga = summarize_remote("S", "dgagnn_fix", "", ds_short, 5)
        else:
            chosen_dga = summarize_remote("S", "dgagnn", "", ds_short, 5)
        proto_s.setdefault("DGA-GNN", {})[ds_label] = chosen_dga

    # DiG-In-GNN on Protocol S (Amazon n=4 [seed 4 empty-batch NaN], YelpChi n=5, T-Finance n=5, T-Social TLE/NaN)
    proto_s["DiG-In-GNN"] = {
        "Amazon": summarize_remote_available("S", "dig", "hetero", "amazon", [0, 1, 2, 3]),
        "YelpChi": summarize_remote_available("S", "dig", "hetero", "yelp", [0, 1, 2, 3, 4]),
        "T-Finance": summarize_remote_available("S", "dig", "homo", "tfinance", [0, 1, 2, 3, 4]),
        "T-Social": {"n": 0, "status": "TLE_and_code_unsupported"},
    }

    # 4. SignGAD on Protocol S (refit_off, fair 1% / 0.01% label budget, n=5)
    sign_map = {"amazon": "Amazon", "yelpchi": "YelpChi", "tfinance": "T-Finance", "tsocial": "T-Social"}
    with (WS / "results/gad_protocols/signgad_summary.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["protocol"] == "S" and row["variant"] == "refit_off":
                ds_label = sign_map[row["dataset"]]
                assert int(row["n_verified"]) == 5
                proto_s.setdefault("SignGAD", {})[ds_label] = {
                    "auroc": {"mean": float(row["auroc_mean_percent"]), "std": float(row["auroc_sd_percent"])},
                    "auprc": {"mean": float(row["auprc_mean_percent"]), "std": float(row["auprc_sd_percent"])},
                    "macro_f1": {"mean": float(row["macro_f1_mean_percent"]), "std": float(row["macro_f1_sd_percent"])},
                }

    # 5. Protocol G (SignGAD refit protocol, n=10): BRACE C0/C4 from formal/summary.csv + SignGAD published Table 1
    proto_g: dict = {"BRACE-C0": {}, "BRACE-C4": {}, "ConsisGAD": {}, "DGA-GNN": {}, "GTAN": {}}
    with (WS / "results/gad_protocols/gad_v3_formal_summary.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["protocol"] == "G" and row["scope"] == "formal":
                ds_label = {v: k for k, v in GAD_SHORT.items()}[row["dataset"]]
                cfg = f"BRACE-{row['configuration']}"
                assert int(row["n"]) == 10
                proto_g[cfg][ds_label] = {
                    "auroc": {"mean": 100.0 * float(row["test_auroc_mean"]), "std": 100.0 * float(row["test_auroc_std"])},
                    "auprc": {"mean": 100.0 * float(row["test_auprc_mean"]), "std": 100.0 * float(row["test_auprc_std"])},
                    "macro_f1": {"mean": 100.0 * float(row["test_macro_f1_mean"]), "std": 100.0 * float(row["test_macro_f1_std"])},
                }
    for ds_label, ds_short in GAD_SHORT.items():
        g_consis = "hetero" if ds_short in ("amazon", "yelp") else "homo"
        proto_g["ConsisGAD"][ds_label] = summarize_remote("G", "consis", g_consis, ds_short, 10)
        if ("G", "dgagnn_fix", "", ds_short) in by_grp:
            proto_g["DGA-GNN"][ds_label] = summarize_remote("G", "dgagnn_fix", "", ds_short, 10)
        else:
            proto_g["DGA-GNN"][ds_label] = summarize_remote("G", "dgagnn", "", ds_short, 10)
        if ds_short == "tsocial":
            proto_g["GTAN"][ds_label] = summarize_remote_available("G", "gtan", "", "tsocial", [0, 1, 3, 4, 5, 6, 7, 8, 9])
        else:
            proto_g["GTAN"][ds_label] = summarize_remote_available("G", "gtan", "", ds_short, list(range(10)))

    proto_g["SignGAD-pub"] = {
        "Amazon": {"auroc": {"mean": 97.41, "std": 0.54}, "macro_f1": {"mean": 91.17, "std": 0.35}},
        "YelpChi": {"auroc": {"mean": 92.68, "std": 0.84}, "macro_f1": {"mean": 81.55, "std": 0.37}},
        "T-Finance": {"auroc": {"mean": 96.79, "std": 0.48}, "macro_f1": {"mean": 90.42, "std": 0.26}},
        "T-Social": {"auroc": {"mean": 98.37, "std": 0.25}, "macro_f1": {"mean": 93.72, "std": 0.61}},
    }

    v4_g_sum = load_ws("results/brace_ultra/summary_protocol_G.json")["summary"]
    for src_arm, dst_key in (
        ("BRACE_Ultra", "BRACE-Ultra-10TFM"),
        ("BRACE_Ultra_12TFM", "BRACE-Ultra-12TFM"),
        ("BRACE_Ultra_RefitLabel", "BRACE-Ultra-RefitLabel"),
        ("BRACE_Ultra_10TFM_RefitLabel", "BRACE-Ultra-10TFM-RefitLabel"),
        ("Abl_BRACE_Ultra_12TFM_NoBCTS", "BRACE-Ultra-12TFM-NoBCTS"),
    ):
        proto_g[dst_key] = {}
        for ds_label, ds_short in GAD_SHORT.items():
            cell_g = v4_g_sum[ds_short][src_arm]
            assert cell_g["seeds"] == list(range(10)) and cell_g["metrics"]["auroc"]["n"] == 10
            proto_g[dst_key][ds_label] = {
                k: {"mean": float(cell_g["metrics"][k]["mean_pct"]), "std": float(cell_g["metrics"][k]["std_ddof1_pct"])}
                for k in ("auroc", "auprc", "macro_f1", "rec_at_k")
            }

    # 6. Published ConsisGAD Table 1/2 reference on Protocol S (n=5)
    proto_s["ConsisGAD-pub"] = {
        "Amazon": {"auroc": {"mean": 93.91, "std": 0.58}, "auprc": {"mean": 83.33, "std": 0.34}, "macro_f1": {"mean": 90.03, "std": 0.53}},
        "YelpChi": {"auroc": {"mean": 83.36, "std": 0.53}, "auprc": {"mean": 47.33, "std": 0.58}, "macro_f1": {"mean": 69.72, "std": 0.30}},
        "T-Finance": {"auroc": {"mean": 95.33, "std": 0.30}, "auprc": {"mean": 86.63, "std": 0.44}, "macro_f1": {"mean": 90.97, "std": 0.63}},
        "T-Social": {"auroc": {"mean": 94.31, "std": 0.20}, "auprc": {"mean": 58.38, "std": 2.10}, "macro_f1": {"mean": 78.08, "std": 0.54}},
    }

    # 7. Official reproduced TFM4GAD on Protocol S (n=5) and Protocol B (n=10)
    tfm_s = load_ws("results/tfm4gad_repro/summary_protocol_S.json")["reproduced_cells"]
    tfm_b = load_ws("results/tfm4gad_repro/summary_protocol_B.json")["reproduced_cells"]
    for bb in ("LimiX-16M", "TabPFNv2", "TabPFNv2.5"):
        m_key = f"TFM4GAD-{bb}"
        for ds_label, ds_short in GAD_SHORT.items():
            ck = f"tsocial_rsvd_L_4bb8a51__{bb}" if ds_short == "tsocial" and f"tsocial_rsvd_L_4bb8a51__{bb}" in tfm_s else f"{ds_short}__{bb}"
            if ck in tfm_s:
                agg = tfm_s[ck]["aggregate"]
                proto_s.setdefault(m_key, {})[ds_label] = {
                    "auroc": {"mean": float(agg["AUROC"]["mean"]), "std": float(agg["AUROC"]["std_ddof1"])},
                    "auprc": {"mean": float(agg["AUPRC"]["mean"]), "std": float(agg["AUPRC"]["std_ddof1"])},
                    "macro_f1": {"mean": float(agg["MacroF1_val_opt"]["mean"]), "std": float(agg["MacroF1_val_opt"]["std_ddof1"])},
                    "rec_at_k": {"mean": float(agg["RecK_brace"]["mean"]), "std": float(agg["RecK_brace"]["std_ddof1"])},
                }

    proto_b: dict = {
        "GADBench-best": {
            "Amazon": {"auroc": {"mean": 95.20, "std": 0.80}, "auprc": {"mean": 85.60, "std": 1.60}, "rec_at_k": {"mean": 79.30, "std": 1.00}},
            "YelpChi": {"auroc": {"mean": 69.30, "std": 3.60}, "auprc": {"mean": 27.40, "std": 3.50}, "rec_at_k": {"mean": 31.00, "std": 4.80}},
            "T-Finance": {"auroc": {"mean": 95.00, "std": 0.70}, "auprc": {"mean": 81.10, "std": 2.70}, "rec_at_k": {"mean": 74.50, "std": 3.20}},
            "T-Social": {"auroc": {"mean": 93.60, "std": 1.40}, "auprc": {"mean": 58.20, "std": 14.60}, "rec_at_k": {"mean": 58.20, "std": 12.40}},
        },
        "SignGAD": {},
        "BRACE-C0": {},
    }
    with (WS / "results/gad_protocols/signgad_summary.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["protocol"] == "B" and row["variant"] == "refit_off":
                ds_label = sign_map[row["dataset"]]
                want_g = "hetero" if row["dataset"] in ("amazon", "yelpchi") else "homo"
                if row["graph_input"] == want_g:
                    assert int(row["n_verified"]) == 10
                    proto_b["SignGAD"][ds_label] = {
                        "auroc": {"mean": float(row["auroc_mean_percent"]), "std": float(row["auroc_sd_percent"])},
                        "auprc": {"mean": float(row["auprc_mean_percent"]), "std": float(row["auprc_sd_percent"])},
                        "macro_f1": {"mean": float(row["macro_f1_mean_percent"]), "std": float(row["macro_f1_sd_percent"])},
                        "rec_at_k": {"mean": float(row["recall_at_k_mean_percent"]), "std": float(row["recall_at_k_sd_percent"])},
                    }
    with (WS / "results/gad_protocols/gad_v3_formal_summary.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["protocol"] == "B" and row["configuration"] == "C0" and row["scope"] == "formal":
                ds_label = {v: k for k, v in GAD_SHORT.items()}[row["dataset"]]
                assert int(row["n"]) == 10
                proto_b["BRACE-C0"][ds_label] = {
                    "auroc": {"mean": 100.0 * float(row["test_auroc_mean"]), "std": 100.0 * float(row["test_auroc_std"])},
                    "auprc": {"mean": 100.0 * float(row["test_auprc_mean"]), "std": 100.0 * float(row["test_auprc_std"])},
                    "macro_f1": {"mean": 100.0 * float(row["test_macro_f1_mean"]), "std": 100.0 * float(row["test_macro_f1_std"])},
                    "rec_at_k": {"mean": 100.0 * float(row["test_rec_at_k_mean"]), "std": 100.0 * float(row["test_rec_at_k_std"])},
                }
    for bb in ("LimiX-2M", "LimiX-16M", "TabPFNv2", "TabPFNv2.5"):
        m_key = f"TFM4GAD-{bb}"
        for ds_label, ds_short in GAD_SHORT.items():
            ck = f"tsocial_rsvd_L_4bb8a51__{bb}" if ds_short == "tsocial" and f"tsocial_rsvd_L_4bb8a51__{bb}" in tfm_b else f"{ds_short}__{bb}"
            if ck in tfm_b and tfm_b[ck]["n_splits"] == 10:
                agg = tfm_b[ck]["aggregate"]
                proto_b.setdefault(m_key, {})[ds_label] = {
                    "auroc": {"mean": float(agg["AUROC"]["mean"]), "std": float(agg["AUROC"]["std_ddof1"])},
                    "auprc": {"mean": float(agg["AUPRC"]["mean"]), "std": float(agg["AUPRC"]["std_ddof1"])},
                    "macro_f1_05": {"mean": float(agg["MacroF1_05"]["mean"]), "std": float(agg["MacroF1_05"]["std_ddof1"])},
                    "macro_f1": {"mean": float(agg["MacroF1_val_opt"]["mean"]), "std": float(agg["MacroF1_val_opt"]["std_ddof1"])},
                    "rec_at_k": {"mean": float(agg["RecK_brace"]["mean"]), "std": float(agg["RecK_brace"]["std_ddof1"])},
                }

    # Locally executed 10-split specialized GAD baselines on Protocol B (cols 10..19)
    for ds_label, ds_short in GAD_SHORT.items():
        g_consis = "hetero" if ds_short in ("amazon", "yelp") else "homo"
        proto_b.setdefault("ConsisGAD-local", {})[ds_label] = summarize_remote("B", "consis", g_consis, ds_short, 10)
        proto_b.setdefault("SpaceGNN-local", {})[ds_label] = summarize_remote("B", "space", "homo", ds_short, 10)
        proto_b.setdefault("GTAN-local", {})[ds_label] = summarize_remote("B", "gtan", "", ds_short, 10)
        if ("B", "dgagnn_fix", "", ds_short) in by_grp:
            proto_b.setdefault("DGA-GNN-local", {})[ds_label] = summarize_remote("B", "dgagnn_fix", "", ds_short, 10)
        else:
            proto_b.setdefault("DGA-GNN-local", {})[ds_label] = summarize_remote("B", "dgagnn", "", ds_short, 10)

    # 8. BRACE-Ultra (BRACE-v4) on Protocol B (n=10) and Protocol S (n=5), plus HomoCollapse ablations & KKT weights
    v4_full = load_ws("results/brace_ultra/formal_summary.json")
    v4_cells = v4_full["cells"]
    weights_ultra: dict = {"B": {"TrainOnly": {}, "TrainVal": {}}, "S": {"TrainOnly": {}, "TrainVal": {}}}

    def pack_v4(cell_arm: dict) -> dict:
        m = cell_arm["metrics"]
        return {
            k: {"mean": float(m[k]["mean_pct"]), "std": float(m[k]["std_ddof1_pct"])}
            for k in ("auroc", "auprc", "macro_f1", "rec_at_k")
        }

    for proto_code, target_dict in (("B", proto_b), ("S", proto_s)):
        for ds_label, ds_short in GAD_SHORT.items():
            ds_block = v4_cells[proto_code][ds_short]
            for mode_tag, key_suffix in (("TrainOnly", "TrainOnly"), ("TrainVal", "TrainVal")):
                arm_name = f"BRACE_Ultra__{mode_tag}"
                target_dict.setdefault(f"BRACE-Ultra-{key_suffix}", {})[ds_label] = pack_v4(ds_block[arm_name])
                mw = ds_block[arm_name]["mean_weights"]
                ego_pct = 100.0 * float(mw.get("TabPFNv2-ego", 0.0))
                weights_ultra[proto_code][key_suffix][ds_label] = {
                    "ego_share_pct": ego_pct,
                    "graph_share_pct": 100.0 - ego_pct,
                    "mean_weights": {wk: float(wv) for wk, wv in mw.items()},
                }
            homo_key = f"{ds_short}_homo"
            if homo_key in v4_cells[proto_code]:
                for mode_tag in ("TrainOnly", "TrainVal"):
                    target_dict.setdefault(f"BRACE-Ultra-HomoCollapse-{mode_tag}", {})[ds_label] = pack_v4(
                        v4_cells[proto_code][homo_key][f"Abl_HomoCollapse_BRACE_Ultra__{mode_tag}"]
                    )
            if proto_code == "B" and ds_short in ("amazon", "yelp", "tfinance"):
                target_dict.setdefault("ZeroScreen-Uniform4-TrainOnly", {})[ds_label] = pack_v4(
                    ds_block["Abl_CrossFound_EgoJoint4_Uniform_NoBCTS__TrainOnly"]
                )
                target_dict.setdefault("ZeroScreen-SingleJoint-LimiX-TrainOnly", {})[ds_label] = pack_v4(
                    ds_block["Abl_SingleView_Joint_LimiX16M__TrainOnly"]
                )

    # 9. Round-2 100% S-val-free Protocol B (4 graphs x 10 splits) & Controlled Edge-Rewiring Curves
    b_zs = load_ws("results/brace_round2/b_zeroscreen_summary.json")
    rw_sum = load_ws("results/brace_round2/rewire_summary.json")
    weights_b_12tfm: dict = {"TrainOnly": {}, "TrainVal": {}}
    for ds_label, ds_short in GAD_SHORT.items():
        zc = b_zs["cells"][ds_short]
        for mode_tag in ("TrainOnly", "TrainVal"):
            for src_arm, dst_key in (
                (f"BRACE_Ultra_12TFM__{mode_tag}", f"BRACE-Ultra-12TFM-{mode_tag}"),
                (f"BRACE_Ultra_16Pool__{mode_tag}", f"BRACE-Ultra-16Pool-{mode_tag}"),
            ):
                assert zc[src_arm]["metrics"]["auprc"]["n"] == 10
                proto_b.setdefault(dst_key, {})[ds_label] = pack_v4(zc[src_arm])
            if ds_short in ("amazon", "yelp", "tfinance"):
                ns_arm = f"B_NestedSelect__{mode_tag}"
                assert zc[ns_arm]["metrics"]["auprc"]["n"] == 10
                proto_b.setdefault(f"B-NestedSelect-{mode_tag}", {})[ds_label] = pack_v4(zc[ns_arm])
            c12 = zc[f"BRACE_Ultra_12TFM__{mode_tag}"]
            gw_pct = float(c12["graph_weight_pct_mean"])
            weights_b_12tfm[mode_tag][ds_label] = {
                "ego_share_pct": round(100.0 - gw_pct, 2),
                "graph_share_pct": gw_pct,
                "graph_share_sd1_pct": float(c12["graph_weight_pct_sd1"]),
                "view_weight_pct_mean": {vk: float(vv) for vk, vv in c12["view_weight_pct_mean"].items()},
            }

    rewire_curves: dict = {"rhos_pct": [0, 25, 50, 75, 100], "datasets": {}}
    for ds_short, ds_label in (("yelp", "YelpChi"), ("tfinance", "T-Finance"), ("amazon", "Amazon")):
        rc_ds = rw_sum["curves"][ds_short]
        ds_entry: dict = {"TrainOnly": {}, "TrainVal": {}}
        for mode_tag in ("TrainOnly", "TrainVal"):
            r_keys = ["0.00", "0.25", "0.50", "0.75", "1.00"]
            ds_entry[mode_tag] = {
                "graph_wt": [float(rc_ds[rk]["modes"][mode_tag]["graph_wt_mean_pct"]) for rk in r_keys],
                "graph_wt_sd": [float(rc_ds[rk]["modes"][mode_tag]["graph_wt_sd1_pct"]) for rk in r_keys],
                "ultra_auprc": [float(rc_ds[rk]["modes"][mode_tag]["ultra_12tfm"]["auprc"]["mean_pct"]) for rk in r_keys],
                "ultra_auprc_sd": [float(rc_ds[rk]["modes"][mode_tag]["ultra_12tfm"]["auprc"]["std_ddof1_pct"]) for rk in r_keys],
                "ego_auprc": [float(rc_ds[rk]["modes"][mode_tag]["ego_3tfm"]["auprc"]["mean_pct"]) for rk in r_keys],
                "joint_auprc": [float(rc_ds[rk]["modes"][mode_tag]["joint_3tfm"]["auprc"]["mean_pct"]) for rk in r_keys],
                "delta_ultra_auprc": [float(rc_ds[rk]["modes"][mode_tag]["delta_ultra_minus_ego_auprc_mean_pct"]) for rk in r_keys],
                "delta_ultra_auprc_sd": [float(rc_ds[rk]["modes"][mode_tag]["delta_ultra_minus_ego_auprc_sd1_pct"]) for rk in r_keys],
                "delta_joint_auprc": [float(rc_ds[rk]["modes"][mode_tag]["delta_joint_minus_ego_auprc_mean_pct"]) for rk in r_keys],
                "delta_joint_auprc_sd": [float(rc_ds[rk]["modes"][mode_tag]["delta_joint_minus_ego_auprc_sd1_pct"]) for rk in r_keys],
                "ultra_mf1": [float(rc_ds[rk]["modes"][mode_tag]["ultra_12tfm"]["macro_f1"]["mean_pct"]) for rk in r_keys],
                "ego_mf1": [float(rc_ds[rk]["modes"][mode_tag]["ego_3tfm"]["macro_f1"]["mean_pct"]) for rk in r_keys],
                "joint_mf1": [float(rc_ds[rk]["modes"][mode_tag]["joint_3tfm"]["macro_f1"]["mean_pct"]) for rk in r_keys],
                "delta_ultra_mf1": [float(rc_ds[rk]["modes"][mode_tag]["delta_ultra_minus_ego_mf1_mean_pct"]) for rk in r_keys],
                "delta_joint_mf1": [float(rc_ds[rk]["modes"][mode_tag]["delta_joint_minus_ego_mf1_mean_pct"]) for rk in r_keys],
            }
        rewire_curves["datasets"][ds_label] = ds_entry

    return {
        "datasets": GAD_DATASETS,
        "stats": {
            "Amazon": {"nodes": 11944, "edges": 9557648, "train_pct": 1.0, "relations": 3, "components": 1},
            "YelpChi": {"nodes": 45954, "edges": 8051348, "train_pct": 1.0, "relations": 3, "components": 26},
            "T-Finance": {"nodes": 39357, "edges": 42445086, "train_pct": 1.0, "relations": 1, "components": 4},
            "T-Social": {"nodes": 5781065, "edges": 146211016, "train_pct": 0.01, "relations": 1, "components": 3437},
        },
        "protocol_b": proto_b,
        "protocol_s": proto_s,
        "weights_s": {"BRACE": weights_v2, "BRACE_LimiX": weights_limix},
        "weights_ultra": weights_ultra,
        "weights_b_12tfm": weights_b_12tfm,
        "rewire": rewire_curves,
        "protocol_g": proto_g,
        "ultra_certificates": {
            "max_kkt_residual": float(max(v4_full["max_kkt_residual"], b_zs["max_kkt_residual"], rw_sum["max_kkt_residual"])),
            "max_bcts_grad": float(max(v4_full["max_bcts_grad"], b_zs["max_bcts_grad"], rw_sum["max_bcts_grad"])),
        },
    }


def build() -> dict:
    h = load("holdout2023/arms/arms_fdic_y2023.json")
    f1 = load("fdic/arms/arms_fdic_primary.json")
    f2 = load("fdic_new_panel/arms/arms_fdicnew_primary.json")
    t2 = load("fdic_new_panel/test_fdic_new_panel_20261007.json")
    t23 = load("tests_2021_2023/test_2023_20261003.json")
    dev26 = load("brace26/dev_summary.json")
    bl = load_ws("results/limix/bank_limix_summary.json")
    p1 = load_ws("results/interbank_hetero_gnn/summary_protocol1_published.json")
    p2 = load_ws("results/interbank_hetero_gnn/summary_protocol2_transductive_sl.json")
    gpr = load_ws("results/interbank_hetero_gnn/gpr_gamma_stats.json")
    nt = load("new_tfm/summary.json")

    brace2 = f2["arms"]["brace"]["episodes"]
    cands2 = {"brace": brace2, "brace26": from_scoring(t2["diagnostics"]["BRACE-2.6"])}
    assert max_gap(from_scoring(t2["diagnostics"]["BRACE"]), brace2) < 1e-9
    assert all(set(e) == set(brace2) for e in cands2.values()) and t2["years"] == f2["years"]
    assert t2["cell_order"] == CELLS
    fdic2 = fdic(f2, CAL2, cands2)

    return {
        "teaser": teaser(h, load("graph/graph_statistics.json"), p1),
        "main": main_table(h, dev26, t23, bl, p1),
        "cells_interbank": {
            "years": YEARS, "cell_order": CELLS,
            **lead(h["arms"]["brace"]["episodes"], [h["arms"][a]["episodes"] for a in PUBLISHED], YEARS),
        },
        "cells_interbank_base": {
            "years": YEARS, "cell_order": CELLS,
            **lead(h["arms"]["brace"]["episodes"], [h["arms"][a]["episodes"] for a in h["sets"]["base"]], YEARS),
        },
        "fdic1": fdic(f1, CAL1, {"brace": f1["arms"]["brace"]["episodes"]}),
        "fdic2": fdic2,
        "ablation": ablation(load("ablation/stage2_ablation.json")),
        "graph": graph(load("graph/graph_probes.json"), load("graph/graph_ablation_summary.json"),
                       load("graph/tabpfn_graph_summary.json")),
        "support": support(load("ablation/support_size.json"), load("dev/arms_dev.json")["arms"]),
        "tfm": tfm(load("tabpfn_series/series_summary.json"), dev26, nt, bl),
        "error": error(load("ablation/prediction_analyses.json")),
        "runtime": runtime(load("ablation/runtime.json")),
        "readings": {
            "criteria": {"margin": MARGIN, "min_cells": MIN_CELLS},
            "interbank": readings(h, load("holdout2023/analysis_fdic_y2023.json"), YEARS, YEARS),
            "fdic1": readings(f1, load("fdic/analysis_fdic_primary.json"), DEV, CAL1),
        },
        "repro": repro(load("reproduction/reproduction_tables.json")),
        "ultra_bank": build_ultra_bank(),
        "hetero_gnn": build_hetero_gnn(p1, p2, gpr),
        "gad": build_gad(),
    }


def s4(x: float) -> str:
    return f"{x:.4f}"


def p4(x: float) -> str:
    return f"{x:+.4f}"


def r4(x: float) -> str:
    return str(Decimal(repr(x)).quantize(Decimal("0.0001"), ROUND_HALF_UP))


def rows(table: str) -> list:
    return [line.split() for line in table.strip().splitlines()]


def check(fig: dict) -> None:
    m, ci = fig["main"], fig["cells_interbank"]
    assert s4(m["brace"]["mf1"][4]) == "0.7615" and s4(m["brace"]["acc"][4]) == "0.7836"
    assert s4(m["brace26"]["mf1"][4]) == "0.7679" and s4(m["brace26"]["acc"][4]) == "0.7901"
    assert [s4(v) for v in m["brace_limix"]["mf1"]] == "0.6826 0.6586 0.7014 0.7601 0.7615".split()
    assert [s4(v) for v in m["brace_limix"]["acc"]] == "0.7374 0.6603 0.7734 0.8201 0.7843".split()
    assert s4(mean(m["brace_limix"]["mf1"][:4])) == "0.7007"
    assert p4(ci["mean_d"][4]) == "+0.0089" and ci["cells_positive"][4] == 9
    for arm, *vals in rows("""
        brace 0.6795 0.6580 0.6969 0.7599 0.7615
        TGAR_support 0.5228 0.6051 0.5755 0.6404 0.6381
        HFT_support 0.5147 0.6039 0.5711 0.6464 0.6678
        GAT_support 0.4405 0.5475 0.5304 0.5621 0.5723
        GCN_support 0.4011 0.4753 0.4870 0.5140 0.5222
        LGBM(tuned)+Dinf 0.4488 0.5515 0.6193 0.6069 0.5637
        TabPFN-lag+Dinf 0.6413 0.6306 0.6642 0.7305 0.7523
        TabPFN-sl+Dinf 0.6387 0.6284 0.6536 0.7258 0.7507
        persistence 0.5109 0.5980 0.5728 0.6654 0.6895
        support_LR 0.6012 0.6077 0.5892 0.7070 0.7237"""):
        assert [s4(v) for v in m[arm]["mf1"]] == vals, arm

    tf = fig["tfm"]
    assert s4(mean(tf["mf1"]["TABICL"])) == "0.6807"
    assert s4(mean(tf["mf1"]["LIMIX"])) == "0.6863"
    assert s4(mean(tf["limix_hssl_mf1"])) == "0.6911"

    f1, f2 = fig["fdic1"], fig["fdic2"]
    assert [p4(v) for v in f1["lead"]["brace"]["mean_d"]] == "+0.0006 +0.0015 +0.0016 +0.0010".split()
    assert f1["lead"]["brace"]["verdict"].count("SUPERIOR") == 3
    assert [p4(v) for v in f2["lead"]["brace"]["mean_d"]] == "-0.0001 +0.0003 +0.0002 -0.0004".split()
    assert [p4(v) for v in f2["lead"]["brace26"]["mean_d"]] == "+0.0001 +0.0009 +0.0013 +0.0008".split()

    gad = fig["gad"]
    ws = gad["weights_s"]["BRACE"]
    assert [f"{ws[d]['graph_share_pct']:.1f}" for d in GAD_DATASETS] == ["2.2", "96.5", "66.6", "100.0"]
    ps = gad["protocol_s"]
    assert [f"{ps['BRACE-v2'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["96.28", "85.56", "95.51", "94.16"]
    assert [f"{ps['BRACE-LimiX-v2'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["89.00", "89.05", "95.71", "94.28"]
    assert [f"{ps['BRACE-v2-ego'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["96.28", "77.45", "93.98", "69.18"]
    assert [f"{ps['ConsisGAD'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["92.43", "83.75", "95.07", "94.55"]
    assert [f"{ps['SpaceGNN'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["86.54", "71.67", "94.09", "93.16"]
    assert [f"{ps['SignGAD'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["90.22", "80.70", "87.52", "90.91"]
    pg = gad["protocol_g"]
    for d in GAD_DATASETS:
        assert pg["BRACE-C4"][d]["auroc"]["mean"] > pg["SignGAD-pub"][d]["auroc"]["mean"]
        assert pg["BRACE-C4"][d]["macro_f1"]["mean"] > pg["SignGAD-pub"][d]["macro_f1"]["mean"]
        assert pg["BRACE-Ultra-RefitLabel"][d]["auroc"]["mean"] > pg["SignGAD-pub"][d]["auroc"]["mean"]
        assert pg["BRACE-Ultra-RefitLabel"][d]["macro_f1"]["mean"] > pg["SignGAD-pub"][d]["macro_f1"]["mean"]

    # Verify BRACE-Ultra-Bank numbers
    ub = fig["ultra_bank"]
    assert s4(ub["stacked"]["BRACE_CF_13"]["four_year_mean_mf1"]) == "0.7037"
    assert s4(ub["stacked"]["BRACE_Ultra_Bank_15c"]["four_year_mean_mf1"]) == "0.7038"
    assert s4(ub["stacked"]["BRACE_Ultra_Bank_plus_NetR2_16c"]["four_year_mean_mf1"]) == "0.7039"
    assert s4(ub["stacked"]["BRACE_Ultra_Bank_v35_18c"]["four_year_mean_mf1"]) == "0.7045"
    assert s4(ub["stacked"]["BRACE_Ultra_Bank_v35_18c"]["four_year_mean_acc"]) == "0.7502"
    assert [s4(v) for v in ub["stacked"]["BRACE_Ultra_Bank_v35_18c"]["mf1"]] == "0.6873 0.6612 0.7062 0.7634".split()
    assert s4(ub["standalone"]["TabPFN-net_sl"]["mean_mf1"]) == "0.6862"
    assert s4(ub["standalone"]["TabPFN-net_hssl"]["mean_mf1"]) == "0.6922"

    # Verify Interbank heterophilous/spectral GNN numbers across Protocol 1 & Protocol 2
    hg = fig["hetero_gnn"]
    assert [r4(v) for v in m["BWGNN_support"]["mf1"]] == "0.5178 0.6084 0.5820 0.6612 0.6590".split()
    assert [r4(v) for v in m["GraphSAGE_support"]["mf1"]] == "0.5000 0.5876 0.5718 0.6117 0.6202".split()
    assert [r4(v) for v in m["GPRGNN_support"]["mf1"]] == "0.3261 0.3115 0.2705 0.2147 0.3054".split()
    assert r4(hg["protocol1"]["arms"]["BWGNN_support"]["dev_mean_mf1"]) == "0.5923"
    assert r4(hg["protocol1"]["arms"]["GraphSAGE_support"]["dev_mean_mf1"]) == "0.5678"
    assert r4(hg["protocol1"]["arms"]["GPRGNN_support"]["dev_mean_mf1"]) == "0.2807"
    assert r4(hg["protocol2"]["arms"]["MLP"]["dev_mean_mf1"]) == "0.6470"
    assert r4(hg["protocol2"]["arms"]["BWGNN"]["dev_mean_mf1"]) == "0.6157"
    assert r4(hg["protocol2"]["arms"]["GPRGNN"]["dev_mean_mf1"]) == "0.6082"
    assert r4(hg["protocol2"]["arms"]["GraphSAGE"]["dev_mean_mf1"]) == "0.6032"
    assert r4(hg["protocol2"]["arms"]["GCN"]["dev_mean_mf1"]) == "0.5614"
    assert all(x < 0 for k in ("BWGNN", "GPRGNN", "GraphSAGE", "GCN") for x in hg["protocol2"]["gnn_minus_mlp"][k]["mean_d"])

    # Verify BRACE-Ultra GAD & TFM4GAD numbers across Protocol B and Protocol S
    pb = gad["protocol_b"]
    assert [f"{pb['BRACE-Ultra-TrainOnly'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["96.22", "81.06", "95.41", "96.81"]
    assert [f"{pb['BRACE-Ultra-TrainOnly'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["87.01", "44.79", "82.73", "85.48"]
    assert [f"{pb['BRACE-Ultra-TrainVal'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["96.42", "81.42", "95.72", "97.08"]
    assert [f"{pb['BRACE-Ultra-TrainVal'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["87.72", "45.53", "83.95", "87.69"]
    assert [f"{pb['TFM4GAD-LimiX-16M'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["85.49", "31.48", "84.83", "87.01"]
    assert [f"{pb['TFM4GAD-TabPFNv2.5'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["87.25", "31.70", "79.52", "87.27"]
    assert f"{mean([pb['BRACE-Ultra-TrainOnly'][d]['auroc']['mean'] for d in GAD_DATASETS]):.2f}" == "92.38"
    assert f"{mean([pb['BRACE-Ultra-TrainOnly'][d]['auprc']['mean'] for d in GAD_DATASETS]):.2f}" == "75.00"
    assert f"{mean([pb['BRACE-Ultra-TrainVal'][d]['auroc']['mean'] for d in GAD_DATASETS]):.2f}" == "92.66"
    assert f"{mean([pb['BRACE-Ultra-TrainVal'][d]['auprc']['mean'] for d in GAD_DATASETS]):.2f}" == "76.22"
    assert [f"{pb['BRACE-Ultra-12TFM-TrainOnly'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["86.98", "44.69", "83.11", "85.45"]
    assert [f"{pb['BRACE-Ultra-12TFM-TrainVal'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["87.51", "45.58", "84.06", "87.68"]
    assert f"{mean([pb['BRACE-Ultra-12TFM-TrainOnly'][d]['auprc']['mean'] for d in GAD_DATASETS]):.2f}" == "75.06"
    assert f"{mean([pb['BRACE-Ultra-12TFM-TrainOnly'][d]['auroc']['mean'] for d in GAD_DATASETS]):.2f}" == "92.34"
    assert f"{mean([pb['BRACE-Ultra-12TFM-TrainVal'][d]['auprc']['mean'] for d in GAD_DATASETS]):.2f}" == "76.21"
    assert f"{mean([pb['BRACE-Ultra-12TFM-TrainVal'][d]['auroc']['mean'] for d in GAD_DATASETS]):.2f}" == "92.65"
    y_tv = gad["rewire"]["datasets"]["YelpChi"]["TrainVal"]
    y_to = gad["rewire"]["datasets"]["YelpChi"]["TrainOnly"]
    assert y_tv["graph_wt"] == [99.58, 88.19, 79.91, 79.67, 49.83]
    assert y_to["graph_wt"] == [99.52, 94.63, 92.18, 80.32, 57.24]
    assert y_tv["delta_ultra_auprc"] == [12.84, 3.10, 0.58, -1.12, -2.13]
    assert y_tv["delta_joint_auprc"] == [12.17, 1.89, -0.92, -3.07, -4.67]

    assert [f"{ps['BRACE-Ultra-TrainVal'][d]['auroc']['mean']:.2f}" for d in GAD_DATASETS] == ["96.10", "90.61", "95.96", "97.29"]
    assert [f"{ps['BRACE-Ultra-TrainVal'][d]['auprc']['mean']:.2f}" for d in GAD_DATASETS] == ["87.13", "66.22", "85.16", "90.93"]
    assert [f"{ps['BRACE-Ultra-TrainVal'][d]['macro_f1']['mean']:.2f}" for d in GAD_DATASETS] == ["90.87", "78.05", "89.71", "94.33"]
    assert f"{mean([ps['BRACE-Ultra-TrainVal'][d]['auroc']['mean'] for d in GAD_DATASETS]):.2f}" == "94.99"
    assert f"{mean([ps['BRACE-Ultra-TrainVal'][d]['auprc']['mean'] for d in GAD_DATASETS]):.2f}" == "82.36"
    assert f"{mean([ps['BRACE-Ultra-TrainVal'][d]['macro_f1']['mean'] for d in GAD_DATASETS]):.2f}" == "88.24"


def dump(obj, ind: int = 0) -> str:
    pad = " " * ind
    if isinstance(obj, dict):
        items = [f"{pad} {json.dumps(k)}: {dump(v, ind + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}" if items else "{}"
    if isinstance(obj, list) and any(isinstance(v, (dict, list)) for v in obj):
        return "[\n" + ",\n".join(pad + " " + dump(v, ind + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj, allow_nan=False)


if __name__ == "__main__":
    fig = build()
    check(fig)
    text = dump(fig) + "\n"
    assert json.loads(text) == fig and not any(s in text for s in ("\\", ".json", ".npz", "results/"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {', '.join(fig)}; all checks passed")
    print("BRACE-LimiX GAD graph shares:", {
        d: round(fig["gad"]["weights_s"]["BRACE_LimiX"][d]["graph_share_pct"], 1) for d in GAD_DATASETS
    })
