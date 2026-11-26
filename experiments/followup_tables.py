"""Print the tables of the follow-up analyses in RESULTS.md from their records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ("2019", "2020", "2021", "2022")
YEARS = DEV + ("2023",)
E1_ROWS = (
    "no_bcts", "ts", "bcts_argmax", "bcts_mapem10_argmax", "plain_argmax",
    "w_support", "w_prev", "w_both_unbalanced", "w_equal",
    "only_tabpfn", "only_lr", "drop_recency", "drop_history_context",
)
E2_ARMS = ("brace", "TabPFN-lag+Dinf", "support_LR", "TGAR_support", "HFT_support", "persistence")


def read(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def mean(values):
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def ablation(ab):
    print("## Stage-2 ablation: variant - BRACE, mean d (cells below)")
    print("variant | dev MF1 | 2023 MF1 | dev acc | 2023 acc")
    for name in E1_ROWS + tuple(n for n in ab["vs_brace"] if n.startswith(("drop_", "single_")) and n not in E1_ROWS):
        by_year = ab["vs_brace"][name]
        cols = []
        for metric in ("mf1", "acc"):
            dev = mean([by_year[y][metric]["mean_d"] for y in DEV])
            below = sum(by_year[y][metric]["cells_below"] for y in DEV)
            test = by_year["2023"][metric]
            cols.append((f"{dev:+.4f} ({below}/36)", f"{test['mean_d']:+.4f} ({test['cells_below']}/9)"))
        print(f"{name} | {cols[0][0]} | {cols[0][1]} | {cols[1][0]} | {cols[1][1]}")
    print()
    print("## Probability quality, mean over episodes (dev = mean of the four years)")
    print("variant | period | NLL | Brier | ECE | NLL prior | Brier prior | ECE prior")
    for name in ("brace", "no_bcts", "ts"):
        yearly = ab["yearly"][name]
        for label, years in (("dev", DEV), ("2023", ("2023",))):
            vals = [mean([yearly[y][k] for y in years]) for k in ab["scores"][2:]]
            print(f"{name} | {label} | " + " | ".join(f"{v:.4f}" for v in vals))
    print()
    print("reproduced episodes:", ab["reproduced"])
    print()


def matched(ab, arms_dev, arms_2023):
    print("## Single components against the matched arms of the evaluation records")
    print("variant | arm | identical predictions | Macro-F1 variant - arm per year")
    for name, check in ab["matched_check"].items():
        diffs = []
        for y in YEARS:
            record = arms_2023 if y == "2023" else arms_dev
            arm = check["2023" if y == "2023" else "dev"]["arm"]
            ours = ab["episodes"][name]
            theirs = record["arms"][arm]["episodes"]
            keys = [k for k in ours if k.startswith(y)]
            diffs.append(mean([ours[k][0] for k in keys]) - mean([theirs[k][0] for k in keys]))
        same = ", ".join(f"{p} {c['identical']}/{c['episodes']}" for p, c in check.items())
        print(f"{name} | {check['dev']['arm']} | {same} | " + " ".join(f"{d:+.4f}" for d in diffs))
    print()


def fmt(value):
    return "-" if value is None else f"{value:.4f}"


def predictions(pa):
    arms = [a for a in E2_ARMS if a in pa["arms"]]
    print("## Per-year metrics")
    for metric in ("mf1", "acc", "f1_3", "recall_3", "worst_recall", "mae", "qwk",
                   "change_rate_true", "change_rate_pred", "change_precision", "acc_changed", "acc_unchanged"):
        print(metric + " | " + " | ".join(YEARS))
        for arm in arms:
            print(f"  {arm} | " + " | ".join(fmt(pa["yearly"][y][arm][metric][0]) for y in YEARS))
    print()
    print("## Per-class F1, BRACE - TabPFN-lag+Dinf")
    for k in range(4):
        diffs = [pa["yearly"][y]["brace"][f"f1_{k}"][0] - pa["yearly"][y]["TabPFN-lag+Dinf"][f"f1_{k}"][0]
                 for y in YEARS]
        print(f"  class {k} | " + " | ".join(f"{d:+.3f}" for d in diffs))
    print()
    print("## Best arm per metric and year")
    for metric in ("mae", "qwk", "change_precision", "worst_recall", "f1_3", "recall_3"):
        lower = metric == "mae"
        best = []
        for y in YEARS:
            scores = {a: pa["yearly"][y][a][metric][0] for a in pa["arms"]}
            scores = {a: s for a, s in scores.items() if s is not None}
            pick = min(scores, key=scores.get) if lower else max(scores, key=scores.get)
            best.append(pick)
        print(metric, best)
    print()
    print("## Quarters where BRACE has the highest Macro-F1 among", len(pa["arms"]), "arms")
    first = []
    for quarter, by_arm in pa["quarterly"].items():
        top = max(by_arm, key=lambda a: by_arm[a]["mf1"])
        first.append(top == "brace")
        if top != "brace":
            print(f"  {quarter}: {top} {by_arm[top]['mf1']:.4f} vs BRACE {by_arm['brace']['mf1']:.4f}")
    print(f"  BRACE first in {sum(first)} of {len(first)}")
    print()
    print("## Two-level bootstrap, BRACE - arm, Macro-F1: point [2.5%, 97.5%] share above 0")
    for period in ("2019-2022", "2023"):
        print(period)
        for arm, b in pa["bootstrap"][period].items():
            print(f"  {arm} | {b['point']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] {b['share_above']:.3f}")
    print("max diff to record:", pa["max_diff_to_record"])
    print()


def graph(gs, gp):
    print("## Graph statistics per target quarter (labels Y_t unless noted)")
    print("quarter | edges | isolated | homophily | chance | adj. homophily | LI | adj. hom. Y_t-1 | LI Y_t-1"
          " | neighbour majority | own previous | Jaccard")
    for quarter, t in gs["targets"].items():
        yt, yp, nb = t["y_t"], t["y_prev"], t["neighbours"]
        print(f"{quarter} | {t['edges']} | {t['isolated']} | {yt['edge_homophily']:.3f} | {yt['chance']:.3f}"
              f" | {yt['adjusted_homophily']:+.3f} | {yt['label_informativeness']:.3f}"
              f" | {yp['adjusted_homophily']:+.3f} | {yp['label_informativeness']:.3f}"
              f" | {nb['neighbour_majority_acc']:.3f} | {nb['own_previous_acc']:.3f}"
              f" | {t['jaccard_with_previous_file']:.3f}")
    for label, prefix in (("dev", ("2019", "2020", "2021", "2022")), ("2023", ("2023",))):
        ts = [t for q, t in gs["targets"].items() if q.startswith(prefix)]
        for key in ("edge_homophily", "chance", "adjusted_homophily", "label_informativeness"):
            vals = [t["y_t"][key] for t in ts]
            print(f"  {label} {key}: {min(vals):.3f} .. {max(vals):.3f}")
        for key in ("neighbour_majority_acc", "own_previous_acc"):
            vals = [t["neighbours"][key] for t in ts]
            print(f"  {label} {key}: {min(vals):.3f} .. {max(vals):.3f}")
        for key in ("edges", "isolated", "jaccard_with_previous_file"):
            vals = [t[key] for t in ts]
            print(f"  {label} {key}: {min(vals)} .. {max(vals)}")
        below = sum(t["neighbours"]["neighbour_majority_acc"] < t["neighbours"]["own_previous_acc"] for t in ts)
        negative = sum(t["y_t"]["adjusted_homophily"] < 0 for t in ts)
        print(f"  {label} neighbour majority below own previous rating: {below}/{len(ts)};"
              f" adjusted homophily < 0: {negative}/{len(ts)}")
    print()
    print("## Correct and Smooth on BRACE: development-year mean Macro-F1 by (alpha_correct, alpha_smooth)")
    base = gp["development_mf1_by_setting"]["0.0_0.0"]
    for setting, value in gp["development_mf1_by_setting"].items():
        print(f"  {setting} | {value:.4f} | {value - base:+.4f}")
    chosen = gp["chosen_on_development_years"]
    print("chosen:", chosen, "| 2023 at the chosen setting:", gp["yearly"]["2023"][f"cs_{chosen}"])
    print()
    print("## Neighbour-label probe, B - A (cells above / below of", gp["versus"]["2019"]["probe_B - probe_A"]["mf1"]["cells"], ")")
    for y in YEARS:
        v = gp["versus"][y]["probe_B - probe_A"]
        a, b = gp["yearly"][y]["probe_A"], gp["yearly"][y]["probe_B"]
        print(f"  {y} | A {a[0]:.4f} ({a[1]:.4f}) | B {b[0]:.4f} ({b[1]:.4f})"
              f" | MF1 {v['mf1']['mean_d']:+.4f} ({v['mf1']['cells_above']}/{v['mf1']['cells_below']})"
              f" | acc {v['acc']['mean_d']:+.4f} ({v['acc']['cells_above']}/{v['acc']['cells_below']})")
    print("reproduced episodes:", gp["reproduced"])
    print()


def graph_ablation(ga):
    print("## Graph models retrained without their graph: variant - original, Macro-F1 (cells above / cells)")
    print("model | graph | readout | " + " | ".join(DEV) + " | mean MF1 | mean acc")
    for method, variants in ga["methods"].items():
        for name, years in variants.items():
            for readout in ("last", "support", "oracle"):
                rows = [years[y][readout] for y in DEV]
                cells = [f"{r['delta']['mf1']:+.4f} ({sum(c['delta']['mf1'] > 0 for c in r['cells'].values())}"
                         f"/{len(r['cells'])})" for r in rows]
                print(f"{method} | {name} | {readout} | " + " | ".join(cells)
                      + f" | {mean([r['delta']['mf1'] for r in rows]):+.4f} | {mean([r['delta']['acc'] for r in rows]):+.4f}")
    print()


def tabpfn_graph(tg):
    print("## TabPFN v2 with lag inputs and graph columns: graph - lag, Macro-F1 (cells above / cells)")
    print("decoder | " + " | ".join(DEV) + " | mean MF1 | mean acc")
    for decoder in ("Dinf", "BCTS+Wopt10"):
        rows = [tg["years"][y]["decoders"][decoder] for y in DEV]
        d = [r["graph_minus_baseline"] for r in rows]
        cells = [f"{x['macro_f1_mean']:+.4f} ({sum(v > 0 for v in x['macro_f1_by_cell'].values())}"
                 f"/{len(x['macro_f1_by_cell'])})" for x in d]
        print(f"{decoder} | " + " | ".join(cells)
              + f" | {mean([x['macro_f1_mean'] for x in d]):+.4f} | {mean([x['accuracy'] for x in d]):+.4f}")
        for group in ("graph", "baseline"):
            print(f"  {group} Macro-F1 | " + " | ".join(f"{r[group]['macro_f1']:.4f}" for r in rows))
    print()


def new_tfm(nt):
    print("## TabICL and TabPFN-2.5 in place of TabPFN v2: Macro-F1 difference (cells above / cells)")
    print("model | inputs+decoder | reference | " + " | ".join(DEV) + " | mean")
    for model, by_year in nt["results"].items():
        for arm in by_year[DEV[0]]:
            rows = [by_year[y][arm] for y in DEV]
            for ref in ("BRACE", f"v2 {arm}"):
                v = [r["versus"][ref] for r in rows]
                print(f"{model} | {arm} | {ref} | "
                      + " | ".join(f"{x['mean_d']:+.4f} ({x['cells_positive']}/{len(x['d_by_cell'])})" for x in v)
                      + f" | {mean([x['mean_d'] for x in v]):+.4f}")
            print(f"{model} | {arm} | Macro-F1 | " + " | ".join(f"{r['macro_f1']:.4f}" for r in rows))
    print("## TabPFN v2 decoded the same way - BRACE, Macro-F1 per year")
    for arm in nt["results"][nt["models"][0]][DEV[0]]:
        refs = [nt["references"][y] for y in DEV]
        d = [r[f"v2 {arm}"]["macro_f1"] - r["BRACE"]["macro_f1"] for r in refs]
        above = [sum(c["macro_f1"] > r["BRACE"]["cells"][k]["macro_f1"] for k, c in r[f"v2 {arm}"]["cells"].items())
                 for r in refs]
        print(f"  v2 {arm} | " + " | ".join(f"{x:+.4f} ({a}/9)" for x, a in zip(d, above)) + f" | {mean(d):+.4f}")
    print("## BCTS+Wopt10 - Dinf, Macro-F1 per year")
    for model, by_year in nt["results"].items():
        for st in ("lag", "sl", "hs1"):
            gain = [by_year[y][f"{st}+BCTS+Wopt10"]["macro_f1"] - by_year[y][f"{st}+Dinf"]["macro_f1"] for y in DEV]
            print(f"  {model} {st} | " + " | ".join(f"{g:+.4f}" for g in gain))
    for st in ("lag", "sl", "hs1"):
        refs = [nt["references"][y] for y in DEV]
        gain = [r[f"v2 {st}+BCTS+Wopt10"]["macro_f1"] - r[f"v2 {st}+Dinf"]["macro_f1"] for r in refs]
        print(f"  v2 {st} | " + " | ".join(f"{g:+.4f}" for g in gain))
    print()


def support_size(ss):
    others = ("persistence", "support_LR", "TabPFN-lag+Dinf", "TabPFN-sl+Dinf")
    print("## Support size: BRACE Macro-F1, BRACE - cellwise max over the other methods (cells above / cells)")
    print("k | " + " | ".join(DEV) + " | mean d | smallest class")
    for k, size in ss["sizes"].items():
        cols, ds = [], []
        for y in DEV:
            year = size["years"][y]
            diff = year["brace_difference"]
            cells = [min(diff[m]["d_by_cell"][c] for m in others) for c in diff[others[0]]["d_by_cell"]]
            ds.append(mean(cells))
            above = sum(c > 0 for c in cells)
            cols.append(f"{year['methods']['BRACE']['mf1']:.4f}, {ds[-1]:+.4f} ({above}/{len(cells)})")
        smallest = [min(min(c) for q, v in size["support_counts"].items() if q.startswith(y) for c in v.values())
                    for y in DEV]
        print(f"{k} | " + " | ".join(cols) + f" | {mean(ds):+.4f} | " + ", ".join(map(str, smallest)))
    print()


def main():
    ab = read("results/ablation/stage2_ablation.json")
    ablation(ab)
    matched(ab, read("results/dev/arms_dev.json"), read("results/holdout2023/arms/arms_fdic_y2023.json"))
    predictions(read("results/ablation/prediction_analyses.json"))
    graph(read("results/graph/graph_statistics.json"), read("results/graph/graph_probes.json"))
    graph_ablation(read("results/graph/graph_ablation_summary.json"))
    tabpfn_graph(read("results/graph/tabpfn_graph_summary.json"))
    new_tfm(read("results/new_tfm/summary.json"))
    support_size(read("results/ablation/support_size.json"))


if __name__ == "__main__":
    main()
