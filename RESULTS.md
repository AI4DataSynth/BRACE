# Complete Summary of Verified Experimental Results (`RESULTS.md`)

Every table and metric below is programmatically verified from the archived prediction and summary artifacts in `results/` (`python paper/figures/src/extract.py` and `python paper/tables/src/make_tables.py`). For exact spectral operator formulas, per-split standard deviations, and the full **25 GADBench + 4 local Protocol B + 18 ConsisGAD + 19 local Protocol S + Protocol G** baseline breakdown, see **[`SUPPLEMENT.md`](SUPPLEMENT.md)** and **[`paper/main.pdf` (Appendix A--D)](paper/main.pdf)**.

---

## 1. RQ1: Partial-Disclosure Interbank Credit Rating (`2019--2023`, Tables 3 & 4)

Query Macro-F1 (`MF1`) and Accuracy (`Acc`) $\times 100$ across 36 partial-disclosure episodes per year (`9` cells $\times 4$ quarters). `2023` is the preregistered held-out test year for frozen `BRACE`. `BRACE-Ultra-Bank` was developed and evaluated strictly on `2019--2022` with `2023` and `FDIC` sealed (`R2`: support head $R(\cdot)$; `D*`: dev MAP-EM at $c^\star=300$, plain argmax).

| Method | 2019 MF1 | 2020 MF1 | 2021 MF1 | 2022 MF1 | 2019--22 MF1 | 2019--22 Acc | 2023 MF1 | 2023 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TGAR | 52.28 | 60.51 | 57.55 | 64.04 | 58.59 | 67.66 | 63.81 | 68.49 |
| HFTCRNet | 51.47 | 60.39 | 57.11 | 64.64 | 58.40 | 63.93 | 66.78 | 68.01 |
| GCN | 40.11 | 47.53 | 48.70 | 51.40 | 46.93 | 60.65 | 52.22 | 58.90 |
| GAT | 44.05 | 54.75 | 53.04 | 56.21 | 52.01 | 63.77 | 57.23 | 63.29 |
| BWGNN (post-2023) | 51.78 | 60.84 | 58.20 | 66.12 | 59.23 | 66.82 | 65.90 | 68.54 |
| GraphSAGE (post-2023) | 50.00 | 58.76 | 57.18 | 61.17 | 56.78 | 67.31 | 62.02 | 67.35 |
| GPR-GNN (post-2023) | 32.61 | 31.15 | 27.05 | 21.47 | 28.07 | 48.22 | 30.54 | 46.24 |
| Persistence | 51.09 | 59.80 | 57.28 | 66.54 | 58.68 | 63.41 | 68.95 | 69.58 |
| Support LR | 60.12 | 60.77 | 58.92 | 70.70 | 62.63 | 66.86 | 72.37 | 75.11 |
| LightGBM, default (argmax) | 36.05 | 56.95 | 61.37 | 56.62 | 52.75 | 57.66 | 53.57 | 51.78 |
| LightGBM, tuned (argmax) | 44.88 | 55.15 | 61.93 | 60.69 | 55.66 | 62.11 | 56.37 | 55.02 |
| TabPFN v2, lag rows (argmax) | 64.13 | 63.06 | 66.42 | 73.05 | 66.67 | 70.90 | 75.23 | 77.43 |
| TabPFN v2, level rows (argmax) | 63.87 | 62.84 | 65.36 | 72.58 | 66.16 | 70.53 | 75.07 | 77.34 |
| LightGBM, tuned + R2 + D* (dev MAP-EM c*=300, argmax) | 60.30 | 63.08 | 67.56 | 74.69 | 66.41 | 71.33 | 74.07 | 77.19 |
| TabPFN v2, lag + Stage 2 | 67.31 | 65.04 | 67.90 | 74.45 | 68.67 | 73.75 | 75.58 | 77.85 |
| **BRACE** (frozen) | 67.95 | 65.80 | 69.69 | 75.99 | 69.86 | 74.62 | 76.15 | 78.36 |
| **BRACE-2.6** (post-2023) | 68.50 | 65.92 | 70.64 | 76.32 | 70.34 | 74.98 | 76.79 | 79.01 |
| **BRACE-LimiX** (post-2023) | 68.26 | 65.86 | 70.14 | 76.01 | 70.07 | 74.78 | 76.15 | 78.43 |
| **BRACE-Ultra-Bank** (18c, 2023 sealed) | **68.73** | **66.12** | 70.62 | **76.34** | **70.45** | **75.02** | -- | -- |
| `BRACE - best pub.` (cellwise lead) | +3.80 | +2.74 | +3.27 | +2.94 | +3.18 (36/36) | -- | +0.89 (9/9) | -- |
| `BRACE - Stage-2 TabPFN` (cellwise lead) | +0.65 | +0.76 | +1.79 | +1.54 | +1.18 (35/36) | -- | +0.56 (9/9) | -- |

### Confirmatory Held-Out `2023` Comparison Sets (Table 4)

| Comparison Set | Arms | Mean Cellwise Lead $\bar{d}$ (MF1 pts) | Cells $d > 0$ | Worst Cell $\min d$ | Verdict |
|---|---:|---:|---:|---:|---|
| `Base` (primary preregistered) | 87 | `+0.57` (`95% CI [+0.30, +0.68]`) | `9/9` | `+0.07` | **Superior** |
| `Base + Matched` | 120 | `+0.40` (`95% CI [+0.15, +0.47]`) | `9/9` | `+0.06` | **Superior** |
| `Published` (preregistered) | 12 | `+0.89` | `9/9` | `+0.29` | **Superior** |
| `Published + hetero/spec. GNNs` (post-2023) | 18 | `+0.89` | `9/9` | `+0.29` | **Superior** |

---

## 2. RQ2: Zero-Shift External Transfer on Balanced U.S. FDIC Call Reports (`2011--2018`, Table 5)

Balanced quartile grades (`25/25/25/25%`, zero support-to-query prior shift; `FDIC-1` = 2011--2014, `FDIC-2` = 2015--2018; `S` = Superior, `N` = Non-inferior at preregistered $-0.5$ MF1 margin; worst cell across all 72 readings is $\ge -0.23$ MF1 pts).

| Method / Cellwise Reading | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 80.52 | 80.39 | 78.57 | 77.27 | 75.99 | 76.06 | 75.60 | 75.71 |
| **BRACE** (frozen) | 80.61 | 80.44 | 78.75 | 77.34 | 76.03 | 76.08 | 75.73 | 75.72 |
| **BRACE-2.6** | -- | -- | -- | -- | 76.05 | 76.14 | 75.84 | 75.85 |
| `BRACE vs. Base` (87 arms) | -0.06 (N) | +0.01 (S) | -0.06 (N) | -0.01 (N) | -- | -- | -- | -- |
| `BRACE vs. Published` (12 arms) | +0.06 (N) | +0.15 (S) | +0.16 (S) | +0.10 (S) | -0.01 (N) | +0.03 (N) | +0.02 (N) | -0.04 (N) |
| `BRACE-2.6 vs. Published` (12 arms) | -- | -- | -- | -- | +0.01 (N) | +0.09 (S) | +0.13 (S) | +0.08 (N) |
| `BRACE-2.6 vs. BRACE` | -- | -- | -- | -- | +0.02 (N) | +0.06 (S) | +0.11 (S) | +0.12 (S) |

---

## 3. RQ3: Stage-2 Calibration, Decoding & Component Ablations (Fig. 4 & Section 5.3)

### Calibration Scores (`results/ablation/stage2_ablation.json`)

| Variant | Dev (2019--22) ECE | Dev Brier | Dev NLL | 2023 ECE | 2023 Brier | 2023 NLL |
|---|---:|---:|---:|---:|---:|---:|
| **BRACE (BCTS)** | **0.0411** | **0.3843** | **0.6582** | **0.0328** | **0.3245** | **0.5751** |
| Temperature scaling only (no bias) | 0.0382 | 0.3754 | 0.6429 | 0.0297 | 0.3149 | 0.5586 |
| Uncalibrated pool (no BCTS) | 0.0427 | 0.3761 | 0.6439 | 0.0364 | 0.3158 | 0.5595 |

### Stage-2 & Stage-1 Ablation Deltas Relative to Full `BRACE` (pts)

| Ablation Variant | 2019--22 $\Delta$MF1 | 2023 $\Delta$MF1 | 2019--22 $\Delta$Acc | 2023 $\Delta$Acc |
|---|---:|---:|---:|---:|
| Argmax (no F1 decoding) | -2.54 (36/36 below) | -0.48 (9/9 below) | -2.98 | -0.46 |
| Prior adapt (MAP-EM), then argmax | -2.35 (36/36 below) | -0.69 (6/9 below) | +0.45 | +0.59 |
| No calibration, argmax | -1.92 (36/36 below) | -0.15 (6/9 below) | -2.23 | +0.05 |
| No calibration (keep F1 decoding) | -0.65 (25/36 below) | -0.33 (4/9 below) | +0.59 | +0.62 |
| Temperature scaling only (no bias) | -0.51 (22/36 below) | -0.37 (5/9 below) | +0.63 | +0.70 |
| Support rows only in KKT pool | -0.08 (25/36 below) | +0.21 (1/9 below) | -0.07 | +0.22 |
| Prev.-quarter rows only in KKT pool | -0.20 (31/36 below) | -0.61 (9/9 below) | -0.17 | -0.32 |
| Unbalanced rows in KKT pool | -0.02 (22/36 below) | -0.05 (6/9 below) | -0.01 | -0.03 |
| Equal component weights | -0.41 (33/36 below) | -0.58 (9/9 below) | -0.41 | -0.28 |
| TabPFN components only (drop LR heads) | -0.23 (31/36 below) | -0.19 (8/9 below) | -0.19 | -0.21 |
| Logistic heads only (drop TabPFN) | -1.55 (36/36 below) | -1.80 (9/9 below) | -1.60 | -1.28 |
| Drop recency heads | -0.05 (23/36 below) | -0.02 (3/9 below) | -0.06 | -0.03 |
| Drop history-context TabPFN views | -0.41 (30/36 below) | -0.03 (4/9 below) | -0.30 | +0.08 |

---

## 4. RQ4: Five Controlled GNN Falsifications on Estimated Exposure Graphs (Fig. 5 & Section 5.4)

1. **Negative rating homophily on $\mathcal{G}_{t-1}$ (`results/graph/graph_statistics.json`)**: Adjusted homophily is negative across all 20 quarters (`-0.165` to `-0.015`) with near-zero label informativeness (`0.001` to `0.054`).
2. **Confound-free transductive evaluation (`Protocol 2`, 74-dim `sl` inputs, 80/20 support split, 300 balanced epochs, `results/interbank_hetero_gnn/summary_protocol2_transductive_sl.json`)**:
   - `MLP` (256-unit, graph-free): **`64.70` dev MF1 / `72.91` in 2023**
   - `BWGNN`: `61.57` dev / `70.73` in 2023 (`-3.14` dev MF1 vs. MLP)
   - `GPR-GNN`: `60.82` dev / `70.89` in 2023 (`-3.88` dev MF1 vs. MLP; odd-hop sum negative in `144/144` dev episodes on 70 ratios, mean `-0.594`; given $\mathbf{e}_{y_{t-1}}$, ego $\gamma_0$ rises `0.100 -> +0.377` while $\sum_{k=1}^{10} \gamma_k$ cancels `0.900 -> 0.128`)
   - `GraphSAGE`: `60.32` dev / `70.00` (`69.97`) in 2023 (`-4.38` dev MF1 vs. MLP)
   - `GCN`: `56.14` dev / `65.27` in 2023 (`-8.56` dev MF1 vs. MLP)
3. **Correct & Smooth (`results/graph/graph_probes.json`)**: Degrades predictions by `-0.99` MF1 pts at $\alpha_s = 0.2$ and `-7.68` MF1 pts at $\alpha_s = 0.5$.
4. **Self-loops or random edge rewiring in `TGAR` and `HFTCRNet` (`results/graph/graph_ablation_summary.json`)**: Shifts 2019--2022 dev MF1 by `$\le 0.37$` pts across readouts.
5. **Appending 154 neighbor/exposure columns directly to lag-row `TabPFN v2` (`results/graph/tabpfn_graph_summary.json`)**: Shifts 2019--2022 dev MF1 by `-0.19` pts (argmax) and `+0.01` pts (`BCTS + F1 decode`).

---

## 5. RQ5: Support-Budget Scaling, Six TFM Backbones & `BRACE-Ultra-Bank` (Fig. 6 & Section 5.5)

- **Support-budget scaling (`k` banks/class, 2019--2022 mean MF1, `results/ablation/support_size.json`)**:
  - `k = 10`: `BRACE` `63.61` (`+0.70` over best baseline)
  - `k = 25`: `BRACE` `67.97` (`+2.67`, winning from `k=25` upward in `141/144` cells)
  - `k = 50`: `BRACE` `69.08` (`+2.74`)
  - `k = 100` (default): `BRACE` `69.86` (`+3.18`)
  - `k = 200`: `BRACE` `69.84` (`+3.41`)
- **Single-view `Lag+H` + Stage 2 across 6 TFM backbones (`2019--2022` dev MF1)**:
  - `TabICL v2`: `68.07` | `LimiX-16M`: `68.63` (`69.11` on `Level+H`) | `TabPFN v2`: `68.95` | `TabPFN-3.5`: `69.64` | `TabPFN-2.5`: `69.71` | `TabPFN-2.6`: `70.05`
- **Cross-foundation & exposure-wavelet stacking (`results/ultra_bank/summary.json`, `2023` sealed)**:
  - Standalone causal network views (`TabPFN-2.5`): `net-sl` `68.62` (`+0.37` vs. graph-free `v2.5-sl`), `net-hssl` `69.22` (`+0.11` vs. graph-free `v2.5-hssl`)
  - Graph-free cross-foundation pools: `BRACE-LimiX` `70.07` (`76.15` on 2023), `BRACE-2.6` `70.34` (`76.79` on 2023), `BRACE-CF-13` `70.37` (`20.4%` LimiX KKT weight), `BRACE-CF-16 (+TabPFN-3.5)` `70.43`
  - **`BRACE-Ultra-Bank` (with directed counterparty momentum & $\log(1+|W|)$ Beta wavelets)**: `15c` `70.38` (`8.2%` KKT wavelet weight, `+0.01` vs. `13c`), `16c w/ net head` `70.39`, **`18c (+TabPFN-3.5)` `70.45` MF1 / `75.02%` Acc** (`5.6%` KKT wavelet weight, `+0.02` vs. `16c`, `+0.59` vs. `BRACE`, winning `115/144` episodes).

---

## 6. RQ6: Observed Graph Anomaly Detection (`GADBench`, Table 6 & Fig. 7)

Test AUROC (`ROC`) and AUPRC (`PRC`) in `%` across `Amazon` (11.9k nodes, $R=3$, $C_{\mathrm{comp}}=1$), `YelpChi` (46.0k nodes, $R=3$, $C_{\mathrm{comp}}=26$), `T-Finance` (39.4k nodes, $R=1$, $C_{\mathrm{comp}}=4$), and `T-Social` (5.78M nodes, 146.2M edges, $R=1$, $C_{\mathrm{comp}}=3{,}437$). Full per-split standard deviations, **all 25 individual GADBench baselines**, **4 locally verified 10-split Protocol B specialized baselines** (`DGA-GNN`, `GTAN`, `SpaceGNN`, `ConsisGAD`), **all 18 published ConsisGAD baselines**, **all 19 locally verified Protocol S series** (`MLP, GCN, GIN, GraphSAGE, GAT, GATv2, GTAN, DGA-GNN, DiG-In-GNN, SpaceGNN, ConsisGAD(GNN), ConsisGAD, SignGAD, TFM4GAD`), and the **14-cell `TFM4GAD` reproduction audit** (`0.00--0.13` pts max diff) are tabulated in **[`SUPPLEMENT.md` Section 3](SUPPLEMENT.md)** and `results/gad_protocols/published_gad_baselines.json`.

### 6.1 Protocol B (`10` Official GADBench Splits `cols 10..19`; `100` Train Labels)

| Method | Val | Amazon ROC / PRC | YelpChi ROC / PRC | T-Finance ROC / PRC | T-Social ROC / PRC | 4-Graph Mean ROC / PRC |
|---|---:|---:|---:|---:|---:|---:|
| TFM4GAD-TabPFNv2.5 | 0 | 96.13 / 87.25 | 71.65 / 31.70 | 94.46 / 79.52 | **97.17** / 87.27 | 89.85 / 71.43 |
| TFM4GAD-LimiX-16M | 0 | 96.14 / 85.49 | 70.52 / 31.48 | **95.96** / **84.83** | 96.98 / 87.01 | 89.90 / 72.20 |
| **BRACE-Ultra (`12c`, TO, unscreened)** | 0 | 96.23 / 86.98 | 80.84 / 44.69 | 95.49 / 83.11 | 96.80 / 85.45 | 92.34 / 75.06 |
| GADBench max (25-method col. envelope) | 100 | 95.20 / 85.60 | 69.30 / 27.40 | 95.00 / 81.10 | 93.60 / 58.20 | 88.28 / 63.08 |
| DGA-GNN (local) | 100 | 84.29 / 51.16 | 57.63 / 18.65 | 92.73 / 74.71 | 78.73 / 10.57 | 78.34 / 38.77 |
| GTAN (local) | 100 | 89.80 / 76.54 | 64.69 / 24.90 | 94.24 / 80.53 | 82.66 / 21.85 | 82.85 / 50.96 |
| SpaceGNN (local) | 100 | 92.01 / 82.01 | 64.82 / 24.22 | 92.97 / 80.30 | 92.27 / 61.14 | 85.52 / 61.92 |
| ConsisGAD (local) | 100 | 93.06 / 80.45 | 74.15 / 32.50 | 94.16 / 78.93 | 92.95 / 41.56 | 88.58 / 58.36 |
| SignGAD (`refit_off`) | 100 | 93.79 / 72.61 | 75.53 / 38.13 | 92.46 / 76.85 | 93.61 / 56.08 | 88.85 / 60.92 |
| BRACE (`C0`, S-val pool, unranked ref) | 100 | 96.58 / 87.93 | 79.34 / 42.54 | 94.86 / 80.66 | 94.73 / 54.15 | 91.38 / 66.32 |
| **BRACE-Ultra (`12c`, unscreened)** | 100 | **96.45** / **87.51** | **81.35** / **45.58** | 95.73 / 84.06 | 97.06 / **87.68** | **92.65** / **76.21** |
| BRACE-Ultra (`16c`, TO / TV) | 0 / 100 | 96.13/86.85 (96.45/87.49) | 80.35/43.97 (81.36/45.81) | 95.49/83.11 (95.69/84.09) | 96.83/86.10 (96.99/87.73) | 92.20/75.01 (92.62/76.28) |
| BRACE-Ultra (HomoCollapse, 10-TFM) | 100 | 96.47 / 87.54 | 72.68 / 34.21 | 95.72 / 83.95 | 97.08 / 87.69 | 90.49 / 73.35 |

### 6.2 Protocol S (`5` Seeds on Pinned ConsisGAD Split; Disjoint `S-Test`)

| Method | Val | Amazon ROC / PRC | YelpChi ROC / PRC | T-Finance ROC / PRC | T-Social ROC / PRC | 4-Graph Mean ROC / PRC |
|---|---:|---:|---:|---:|---:|---:|
| TFM4GAD-LimiX-16M | 0 | 91.81 / 62.43 | 81.32 / 44.40 | 95.81 / 84.45 | 97.58 / 90.22 | 91.63 / 70.37 |
| TFM4GAD-TabPFNv2.5 | 0 | 94.68 / 78.72 | 81.06 / 43.45 | 94.25 / 80.07 | **98.14** / **92.20** | 92.03 / 73.61 |
| **BRACE-Ultra (TO, S-val 10-TFM pool)** | 0 | 95.71 / 83.89 | 90.35 / 65.24 | 95.64 / 83.18 | 97.11 / 90.46 | 94.70 / 80.69 |
| DiG-In-GNN (local) | 33% | 90.13 / 69.38 (`n=4`) | 74.15 / 35.66 | 92.23 / 80.66 | TLE / NaN | -- |
| SpaceGNN | 33% | 86.54 / 71.23 | 71.67 / 30.34 | 94.09 / 80.36 | 93.16 / 70.93 | 86.37 / 63.21 |
| ConsisGAD (published) | 33% | 93.91 / 83.33 | 83.36 / 47.33 | 95.33 / **86.63** | 94.31 / 58.38 | 91.73 / 68.92 |
| SignGAD (`refit_off`) | 33% | 90.22 / 54.05 | 80.70 / 44.48 | 87.52 / 70.15 | 90.91 / 59.70 | 87.34 / 57.09 |
| BRACE (`C0`) | 33% | **96.28** / **87.19** | 85.56 / 54.86 | 95.51 / 82.59 | 94.16 / 50.15 | 92.88 / 68.70 |
| **BRACE-Ultra (S-val 10-TFM pool)** | 33% | 96.10 / 87.13 | **90.61** / **66.22** | **95.96** / 85.16 | 97.29 / 90.93 | **94.99** / **82.36** |

### 6.3 Protocol G (`10` Seeds under SignGAD's `1%/49.5%/49.5%` Refit Split; `ROC / PRC / MF1`)

| Method | Amazon | YelpChi | T-Finance | T-Social | Mean ROC / MF1 |
|---|---:|---:|---:|---:|---:|
| GTAN (local, `n=9` on T-Social) | 94.75 / 83.63 / 90.54 | 89.96 / 69.29 / 78.15 | 96.35 / 87.15 / 90.70 | 98.68 / 90.70 / 92.50 | 94.94 / 87.97 |
| ConsisGAD (local) | 96.93 / 86.34 / 91.27 | 90.71 / 65.69 / 77.45 | 97.02 / 88.47 / 91.15 | 96.11 / 68.43 / 81.55 | 95.19 / 85.36 |
| DGA-GNN (local) | 96.90 / 87.64 / 91.60 | 96.11 / 86.50 / 87.43 | 97.48 / 90.33 / 92.37 | 99.80 / 97.44 / 96.32 | 97.57 / 91.93 |
| SignGAD (published Tab. 1) | 97.41 / -- / 91.17 | 92.68 / -- / 81.55 | 96.79 / -- / 90.42 | 98.37 / -- / 93.72 | 96.31 / 89.22 |
| BRACE (`C0`) | 98.46 / 90.63 / 91.90 | 95.17 / 82.61 / 85.11 | 97.20 / 89.82 / 92.53 | 95.77 / 61.24 / 80.87 | 96.65 / 87.60 |
| **BRACE (`C4`)** | 98.98 / 92.50 / 92.60 | 97.38 / 90.74 / 90.30 | 98.16 / 92.06 / 93.34 | 99.72 / 97.35 / 96.38 | **98.56 / 93.16** |
| **BRACE-Ultra (10-TFM)** | 98.73 / 92.04 / 92.64 | 97.69 / 91.98 / 91.01 | 97.97 / 92.04 / 93.42 | 98.02 / 92.20 / 94.51 | **98.10 / 92.90** |
| **BRACE-Ultra (`12c`)** | 98.73 / 91.99 / 92.70 | 97.73 / 92.08 / 91.00 | 97.96 / 92.05 / 93.38 | 97.98 / 92.19 / 94.51 | **98.10 / 92.90** |
| **BRACE-Ultra (+RefitLabel)** | 98.73 / 92.00 / 92.71 | 97.80 / 92.13 / 91.02 | 98.07 / 92.12 / 93.28 | 99.70 / 96.97 / 95.68 | **98.58 / 93.17** |

### 6.4 Controlled Within-Dataset Edge Rewiring (`Protocol B` Splits `0..4`, `12c`, Fig. 7)

- **YelpChi ($R=3$)**: Rewiring $\rho \in \{0, 25, 50, 75, 100\}\%$ of edges to Erdős–Rényi graphs lowers KKT graph weight **monotonically** under both `Train+Val` (`99.58% -> 88.19% -> 79.91% -> 79.67% -> 49.83%`, lifting `ego` $120\times$ from `0.42%` to `50.17%`) and `Val=0` (`99.52% -> 94.63% -> 92.18% -> 80.32% -> 57.24%`), halving `JointFusion-only` loss relative to `Ego-3TFM` at `100%` noise (`-2.13` vs. `-4.67` AUPRC; `-0.74` vs. `-2.46` TV and `-0.12` vs. `-1.64` `Val=0` Macro-F1).
- **T-Finance (mean degree `1,078`)**: Retaining $\approx 270$ true neighbors at $\rho = 75\%$ preserves `+7.11` AUPRC pts over `Ego-3TFM` (`84.05` vs. `76.94`), keeping `84.91%--94.41%` graph weight through `75%` before dropping to `74.18%` at `100%` (`-2.23` vs. `-4.06` AUPRC for `JointFusion-only`).
- **Amazon**: Graph weight drops `52.34% -> 37.27%` by `100%` rewiring (`Delta AUPRC` in `[-0.12, +0.69]`).
