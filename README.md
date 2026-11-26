# BRACE: Calibrated Multi-View Tabular Ensembles for Interbank Credit Rating and Graph Anomaly Detection

Official code, evaluation records, technical supplement, and reproducible paper pipeline for **BRACE** (*Bank Rating with Calibrated Ensembles*) and its cross-foundation spectral-wavelet extension **BRACE-Ultra**.

> **Supplementary Material & Full Baseline Breakdown :**
> - **[`paper/main.pdf` (Appendix A--D)](paper/main.pdf)** & **[`SUPPLEMENT.md`](SUPPLEMENT.md)**: Exact component-nullspace deflation ($M_\perp = M - 2U_0 U_0^\top$) and 4-view schemas; complete per-dataset `AUROC ± std / AUPRC ± std` tables unpacking `GADBench max` across **all 25 individual GADBench baselines + 4 locally verified 10-split specialized GAD baselines** (Protocol B), **all 18 published ConsisGAD baselines + 19 locally verified series** (Protocol S), **Protocol G** (10 seeds), **14-cell `TFM4GAD` reproduction alignment** (`0.00--0.13` pts max diff) & upstream commit audit (`4bb8a51` / `5bb1367`), controlled edge-rewiring trajectories, and banking bootstrap 95% CIs.
> - **[`RESULTS.md`](RESULTS.md)** & **[`PREREGISTRATION.md`](PREREGISTRATION.md)**: Complete banking/GAD summary tables, preregistered confirmatory criteria, and data-isolation disclosures.

## Overview

1. **Baseline BRACE (Partial-Disclosure Interbank Credit Rating, `frozen/BRACE_2023_20260928/`)**
   - Stage 1 cross-fits nine component posteriors without reading the estimated minimum-density interbank graph: five support-fitted multinomial logistic heads realigning three historical gradient-boosted models (`P_pool`, `P_rec`, `P_lgb`) to current quarterly cutoffs, plus four frozen `TabPFN v2` in-context posteriors (`Lag`, `Level`, `Lag+H`, `Level+H`, prepending all $N$ prior-quarter transitions).
   - Stage 2 solves a KKT-certified class-balanced log-score linear pool via active-set Newton steps, recalibrates posteriors via bias-corrected temperature scaling (BCTS), adapts to support-to-query label shift via regularized MAP-EM, and optimizes class offsets on a soft-count Macro-F1 surrogate.
   - Beats all 12 preregistered published baselines, six added heterophilous/spectral GNN arms (`BWGNN`, `GraphSAGE`, `GPR-GNN`), and matched Stage-2-calibrated `TabPFN v2` across 2019--2023 (`76.15` vs. `66.78` HFTCRNet, `65.90` BWGNN, and `75.58` Stage-2 TabPFN Macro-F1 on preregistered held-out 2023; `+0.57` over all 87 Base arms and `+0.40` over all 120 Base + Matched arms across 9/9 cells) and stays superior or non-inferior across eight zero-prior-shift U.S. FDIC Call Report test years (`FDIC-1` 2011--2014 and `FDIC-2` 2015--2018).

2. **BRACE-Ultra-Bank (`experiments/ultra_bank/`)**
   - Strictly isolated to 2016--2022 development episodes (`2023` and `FDIC` hard-blocked and verified by corruption canaries).
   - Combines cross-foundation posteriors (`TabPFN-2.6`, `TabPFN-3.5`, `LimiX-16M`, and `CPU_5`) with causal directed lending/borrowing transition matrices ($P_{\mathrm{lend}}, P_{\mathrm{borrow}}$) and $C=2$ Beta spectral wavelets on the symmetrized $\log(1+|W|)$ Laplacian (`net-sl`, `net-hssl`), reaching **`70.45` Macro-F1** (`75.02%` accuracy) across 144 episodes in 2019--2022.

3. **BRACE-Ultra on Observed Anomaly Graphs (`experiments/brace_ultra/`)**
   - Builds four label-free, branch-free views across multi-relation and multi-component graphs up to 5.78M nodes (`Amazon`, `YelpChi`, `T-Finance`, `T-Social`): `ego`, `rel-lowpass`, `spec-wavelet` ($C=3$ Beta wavelets via 3 SpMMs, per-relation $C=2$ band/high-pass filters when $R>1$, multi-damping PageRank, and exact connected-component nullspace-deflated `LapPE`), and `joint-fusion`.
   - Pools cross-foundation TFMs (`TabPFN v2`, `TabPFN-2.5`, `LimiX-16M`; unscreened $M=12$ symmetric $3 \times 4$ `12c` pool on Protocol B, $M=10$ `S-val`-selected pool on disjoint Protocol S) with KKT-certified log-score pooling and box-constrained BCTS under both **Train-Only (`Val=0`)** (`94.70 / 80.69` vs. `92.03 / 73.61` four-graph mean AUROC/AUPRC for `TFM4GAD` on Protocol S; `92.34 / 75.06` vs. `89.90 / 72.20` on Protocol B `12c`) and **Train+Val** (`94.99 / 82.36` on Protocol S; `92.65 / 76.21` on Protocol B `12c`), while adaptively down-weighting rewired edges (`experiments/brace_round2/`).

---

## Repository Layout

| Path | Description |
|---|---|
| `frozen/BRACE_2023_20260928/` | Frozen baseline `BRACE` runner (`run_brace.py`: stages `cpu`, `tabpfn`, `stack`) evaluated on 2023 and `FDIC-1` |
| `frozen/BRACE26_20260929/` | Frozen `BRACE-2.6` runner and `brace_stack.py` KKT/BCTS/MAP-EM/F1 solver |
| `frozen/weights_sources.json` | Pinned SHA256 hashes and sources of frozen foundation model checkpoints |
| `scripts/` | Producers for comparison baselines: Support LR, LightGBM, TabPFN v2, history-context models, and ports of `TGAR`, `HFTCRNet`, `GCN`, and `GAT` |
| `fdic_eval/` & `external/` | Builders and confirmatory evaluation layer for external U.S. FDIC Call Report panels (`FDIC-1` and `FDIC-2`) |
| `analysis/` & `evaluation/` | Bit-exact recomputation scripts (`analysis/recompute.py`, `published_compare.py`, `lead_table.py`) |
| `experiments/brace26/` & `tabpfn_series/` | TabPFN family screening and `BRACE-2.6` evaluation scripts |
| `experiments/limix/` | `LimiX-16M` adapter and runners for Interbank (`BRACE-LimiX`) and GAD |
| `experiments/ultra_bank/` | `BRACE-Ultra-Bank` causal exposure wavelets (`interbank_net_views.py`), cross-foundation stacking, and canary unit tests |
| `experiments/interbank_hetero_gnn/` | Ego-separating `GraphSAGE`, Beta-wavelet `BWGNN`, and signed-polynomial `GPR-GNN` baselines on Interbank (Protocol 1 published & Protocol 2 transductive `sl`) |
| `experiments/gad/` & `gad_protocols/` | Supervised GAD protocol (`Protocol S`, `B`, `G`), GNN baselines, and baseline `BRACE (C0 / C4)` |
| `experiments/brace_ultra/` | `BRACE-Ultra` 4-view nullspace-deflated spectral-wavelet bank, 10/12-TFM pools (`Protocol B`, `S`, `G`), KKT/BCTS solver, and unit tests |
| `experiments/brace_round2/` | Unscreened `12c`/`16c` Protocol B verification (40 splits) and controlled within-dataset edge-rewiring experiments |
| `experiments/tfm4gad_repro/` | Reproduction and spectral-forensics scripts for `TFM4GAD` across `Protocol B` and `Protocol S` |
| `results/` | Complete verified JSON/CSV/NPZ evaluation summaries and KKT certificates backing all tables and figures |
| `data/` | Input panel SHA256 manifests (`data/interbank/SHA256SUMS`) |
| `paper/` | Preprint manuscript (`main.tex`, `sections/`, `refs.bib`, `main.pdf` with merged technical appendix) and automated data-to-PDF build scripts |

See `RESULTS.md` for summary tables, `SUPPLEMENT.md` for exact spectral-wavelet and nullspace-deflation formulas, and `PREREGISTRATION.md` for preregistered confirmatory criteria and data-isolation disclosures.

---

## Quickstart: Recomputing Verified Results and Paper Artifacts

### 1. Recompute Interbank & FDIC Confirmatory Evaluations from Stored Predictions

```bash
python analysis/recompute.py results/holdout2023
python analysis/recompute.py results/fdic
python analysis/recompute.py results/dev
python analysis/published_compare.py results/holdout2023/arms/arms_fdic_y2023.json
```

Each `recompute.py` run verifies every arm's per-episode Macro-F1 and accuracy, cellwise leads $d$, superiority/non-inferiority verdicts, and paired episode sign tests bitwise against the archived records (`RECOMPUTE_OK`).

### 2. Rebuild Paper Data JSON, LaTeX Tables, Figures, and LNCS PDF

All numerical values in `paper/` are extracted programmatically from `results/` with assertion checks:

```bash
python paper/figures/src/extract.py
python paper/tables/src/make_tables.py
python paper/figures/src/build_all.py
python paper/build_paper.py
python paper/verify_submission.py
```

---

## Running Models from Data

### Baseline BRACE on Interbank (`2019--2023`)

Place the AI4Risk interbank panel under `data/interbank/` (verified against `data/interbank/SHA256SUMS`) and run:

```bash
python frozen/BRACE_2023_20260928/run_brace.py cpu --data-dir data/interbank --year <year> --output-dir out/brace
python frozen/BRACE_2023_20260928/run_brace.py tabpfn --data-dir data/interbank --year <year> --output-dir out/brace --ckpt <tabpfn-v2-classifier.ckpt>
python frozen/BRACE_2023_20260928/run_brace.py stack --output-dir out/brace --mode frozen
```

### External U.S. FDIC Call Report Panels

Build `FDIC-1` (2011--2014) and `FDIC-2` (2015--2018) directly from public FDIC BankFind Suite records via `external/fdic_callreport/pull.py` + `build.py` and `external/fdic_newpanel/pull.py` + `build.py`.

### BRACE-Ultra-Bank & BRACE-Ultra (GAD)

See module instructions in:
- `experiments/ultra_bank/README.md` (causal exposure wavelets + cross-foundation bank rating on 2019--2022)
- `experiments/interbank_hetero_gnn/README.md` (`GraphSAGE`, `BWGNN`, and `GPR-GNN` under published and confound-free transductive `sl` protocols on 2019--2023)
- `experiments/brace_ultra/README.md` (4-view nullspace-deflated spectral wavelets + 10-TFM pooling on GADBench)
- `experiments/brace_round2/README.md` (unscreened `12c`/`16c` Protocol B verification and controlled edge-rewiring curves)
- `experiments/tfm4gad_repro/README.md` (`TFM4GAD` Protocol B/S reproduction and spectral forensics)

---

## Third-Party Checkpoints and Licenses

Model checkpoints (`TabPFN v2`, `TabPFN-2.5`, `TabPFN-2.6`, `TabPFN-3.5`, `LimiX-16M`, `TabICLv2`) are not bundled in git; exact repository sources, revisions, and SHA256 digests are recorded in `frozen/weights_sources.json` and `experiments/tabpfn_series/weights_manifest.json`. Upstream `TGAR` and `HFTCRNet` reference implementations under `scripts/*/upstream/` retain their original GPL-3.0 licenses.

---

## Citation

```bibtex
@article{wei2026brace,
  title   = {BRACE: Calibrated Multi-View Tabular Ensembles for Interbank Credit Rating and Graph Anomaly Detection},
  author  = {Wei, Zihe and Yang, Zilong and Xiang, Sheng},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/AI4DataSynth/BRACE}
}
```
