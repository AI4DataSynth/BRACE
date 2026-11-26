# Technical Supplement: Spectral Operators, View Schemas, Full GAD Baseline Breakdown, and Reproduction Alignment

This document records the exact mathematical specifications, feature dimensions, complete individual baseline tables (unpacking `GADBench max` on Protocol B and detailing all published and locally reproduced baselines across Protocols B, S, and G), upstream `TFM4GAD` commit forensics, controlled edge-rewiring trajectories, and banking bootstrap CIs referenced in Sections 3.3, 4, and 5 of the main LNCS paper.

---

## 1. Exact Component-Nullspace Deflation for Disconnected Graphs (`views_v4.py`)

Let $\mathcal{G} = (\mathcal{V}, \{\mathcal{E}_r\}_{r=1}^R)$ be an undirected union graph with self-loops $\tilde{A} = A_{\mathrm{sym}} + I$, node degrees $\tilde{d}_v = d_v + 1$, and normalized Laplacian
$$\tilde{L} = I - \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}.$$

If $\mathcal{G}$ decomposes into $C_{\mathrm{comp}}$ connected components ($C_{\mathrm{comp}} = 1$ on `Amazon`, $4$ on `T-Finance`, $26$ on `YelpChi`, and $3{,}437$ on `T-Social`), then $\tilde{L}$ possesses an exact $C_{\mathrm{comp}}$-dimensional zero eigenspace ($\lambda = 0$) spanned by the analytically known degree-scaled orthonormal indicator matrix $U_0 \in \mathbb{R}^{|\mathcal{V}| \times C_{\mathrm{comp}}}$:
$$(u_c)_v = \sqrt{\frac{\tilde{d}_v}{\sum_{j \in c} \tilde{d}_j}} \, \mathbb{I}[v \in c], \qquad c \in \{1, \dots, C_{\mathrm{comp}}\}.$$

Equivalently, the shifted positive semi-definite operator $M = 2I - \tilde{L} \succeq 0$ attains its maximum eigenvalue $\mu = 2$ with multiplicity $C_{\mathrm{comp}}$. Calling `eigsh(M, k=17, which="LA")` and slicing `[1:17]` skips only one zero mode, leaving $\min(C_{\mathrm{comp}}, 17) - 1$ trivial zero modes in the 16-column slice (all 16 columns on `YelpChi` and `T-Social`, and 3 of 16 on `T-Finance`) and aliasing near-zero Ritz vectors under finite Lanczos tolerances (`tol=1e-4`).

**BRACE-Ultra** applies the exact orthogonal deflation operator
$$M_\perp \mathbf{z} = M\mathbf{z} - 2 U_0 (U_0^\top \mathbf{z}),$$
mapping $\mathrm{span}(U_0)$ to $0$ while leaving every non-trivial eigenvector ($\mu_j < 2$) invariant. Running Lanczos (`eigsh(M_perp, k=16, which="LA")`) recovers the 16 lowest nonzero Laplacian eigenvectors (`min_lambda = 1.137e-5` on `T-Social`, `4.764e-3` on `YelpChi`), with deterministic sign fixing (setting the largest-magnitude coordinate positive).

---

## 2. Four-View Feature Schemas, Candidate Pools, and Bank Exposure Views

Let $d$ denote the raw node attribute dimension, $R$ the number of edge relations, and $I_R = \mathbb{I}[R > 1]$. All four node views are strictly label-free and mask-free:

| View | Dimension Formula | Actual Cols (`Amazon / YelpChi / T-Finance / T-Social`) | Operators Included |
|---|---|---:|---|
| `ego` | $d$ | `25 / 32 / 10 / 10` | Raw node attributes $\mathbf{X}$ |
| `rel-lowpass` | $(4R + 4)d + 2R$ | `406 / 518 / 82 / 82` | $\mathbf{X}$; per-relation log in/out degrees, 1-hop mean $\boldsymbol{\mu}_{i,r}$, std, max, and ego residual $\mathbf{x}_i - \boldsymbol{\mu}_{i,r}$; union 2-hop mean; 1/2-hop self-loop SAGE means |
| `spec-wavelet` | $(5 + 2R I_R)d + 39 + 4R I_R$ | `326 / 403 / 89 / 89` | $\mathbf{X}$; 3-SpMM $C=3$ Beta spectral wavelets $\mathcal{W}_{p,3-p}(\tilde{L})\mathbf{X}$ ($p \in \{0..3\}$); per-relation $C=2$ band/high-pass Beta wavelets when $R>1$; mass-conserving PageRank at $\alpha \in \{0.50, 0.85, 0.95\}$; exact two-step return $\mathrm{diag}(P^2)$; ego density; component-deflated `LapPE(k=16)` |
| `joint-fusion` | $(6 + 2R)d + 39 + 4R I_R \le 450$ | `351 / 435 / 119 / 119` | Concatenation of $\mathbf{X}$, 2-hop SAGE mean, per-relation $\boldsymbol{\mu}_{i,r}$ and $\mathbf{x}_i - \boldsymbol{\mu}_{i,r}$, union $C=3$ Beta wavelets, structural stats, and deflated `LapPE(k=16)` |

- **Protocol B Unscreened 12-TFM Pool (`12c`, no `S-val` pool selection)**: Full symmetric $3 \times 4$ Cartesian product of (`TabPFN v2`, `TabPFN-2.5`, `LimiX-16M`) $\times$ (`ego`, `rel-lowpass`, `spec-wavelet`, `joint-fusion`) with single-pass full-context TFM inference (selected over positive-anchored bagging on Protocol S dev runs; Protocol B train/OOF splits have 20% positives, above the 8% bagging trigger); `16c` appends the four $\ell_2$ logistic regression views.
- **Protocol S 10-TFM Pool (`*`, selected on `S-val`, 0 overlap with `S-test`)**: `TabPFN v2` on all 4 views plus `TabPFN-2.5` and `LimiX-16M` on `rel-lowpass`, `spec-wavelet`, and `joint-fusion`.
- **Directed Bank Exposure Views (`BRACE-Ultra-Bank`, 2016--2022 only; 2023/FDIC sealed)**: Row-normalized lending/borrowing matrices $P_{\mathrm{lend}}, P_{\mathrm{borrow}}$ encode counterparty rating momentum $P_{\mathrm{lend}}(\mathbf{e}_{y_{t-1}} - \mathbf{e}_{y_{t-2}})$ and $P_{\mathrm{borrow}}(\mathbf{e}_{y_{t-1}} - \mathbf{e}_{y_{t-2}})$, while symmetrized $\log(1+|W|)$ defines $\tilde{L}$ ($\tilde{L}_{ii}=1$ on isolates) for $C=2$ Beta wavelets and deflated `LapPE(k=8)`. Combined with $[-1,1]$ cross-sectional rank scaling, this produces `net-sl` (150 cols) and `net-hssl` (135 cols), pooled with `TabPFN-2.6`, `TabPFN-3.5`, `LimiX-16M`, and `CPU_5` ($M=15$--$18$).

---

## 3. Complete GAD Baseline Breakdown, Protocol Alignment, and Reproduction Verification

All locally executed GAD runs are independently verified by a second-path script against frozen `experiments/gad/metrics.py` (`SHA256 = fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718`) with `max_metric_abs_diff = 0.0`.

### 3.1 Cross-Family Empirical Summary Across the Four Graphs
1. **Graph-free tabular & tree learners (`MLP`, `KNN`, `SVM`, `RF`, `XGBoost`, `XGBOD`, `NA`)**: Strong on attribute-informative `Amazon` (`81.90%--85.60%` Protocol B AUPRC), but collapse to `3.60%--7.00%` AUPRC on 5.78M-node `T-Social` (`6.12%` under Protocol S `MLP`) and cap at `19.30%--27.40%` on camouflaged `YelpChi`.
2. **Tree-graph hybrids (`RF-Graph`, `XGB-Graph`, `BGNN`)**: 1-hop neighbor features lift `T-Finance` (`78.30%--81.10%` B AUPRC) and `T-Social` (`40.60%--58.20%` B AUPRC; `XGB-Graph` is the top single GADBench model by 4-Graph Mean at `84.68 / 57.03`), yet homogeneous smoothing stalls at `17.60%--24.80%` on `YelpChi`.
3. **Homophilous message-passing GNNs (`GCN`, `SGC`, `GIN`, `GraphSAGE`, `GAT`, `GATv2`, `GT`, `PNA`)**: Severe over-smoothing on heterophilous/camouflaged edges causes `GCN` (`32.80%` / `16.40%` B AUPRC; `46.06%` / `17.14%` S AUPRC) to trail a graph-free `MLP` on both `Amazon` and `YelpChi`.
4. **Spectral, heterophilous & fraud GNNs (`BernNet`, `AMNet`, `BWGNN`, `GHRN`, `GAS`, `DCI`, `PC-GNN`, `GAT-sep`, `CARE-GNN`, `GraphConsis`, `H2-FDetector`, `GDN`, `GAGA`, `GTAN`, `DGA-GNN`, `ConsisGAD`, `SpaceGNN`) and agentic `SignGAD`**: Recover high-frequency and relational fraud signals on `T-Finance` (`77.79%--86.63%` S AUPRC) and `YelpChi` (`ConsisGAD` `47.33%--47.48%` S, `SignGAD` `38.13%` B / `44.48%` S), while `SpaceGNN` reaches `58.99%` (B) / `70.93%` (S) on `T-Social`, yet still hit OOM (`CARE-GNN`, `GraphConsis`, `H2-FDetector` on `T-Social`), overfit scarce labels (`DGA-GNN` `29.01%` S/Amazon), or trail TFM priors by `11--30+` AUPRC points on `T-Social`.
5. **Single-backbone graph-flattened TFMs (`TFM4GAD`) vs. `BRACE-Ultra`**: `TFM4GAD` lifts `T-Social` to `83.26%--87.27%` (B) and `90.22%--92.20%` (S) AUPRC, but collapses `YelpChi`'s 3 relations (`30.72%--31.96%` B AUPRC), seesaws across backbones (`LimiX-16M` `62.43%` on S/Amazon; `TabPFN-2.5` `79.52%` on B/T-Finance), and leaves `3,437` component zero modes un-deflated on `T-Social`. `BRACE-Ultra` eliminates all three bottlenecks.

### 3.2 Unpacking `GADBench max` and Full Protocol B Table (`10` Official Splits `cols 10..19`)
In main-text Table 6(a), `GADBench max` (`95.20/85.60`, `69.30/27.40`, `95.00/81.10`, `93.60/58.20`; Mean `88.28/63.08`) is the **columnwise per-dataset, per-metric maximum** across all 25 individual baselines in GADBench Table 11 (`Amazon`: `XGBOD` 95.20 ROC / `NA` 85.60 PRC; `YelpChi`: `NA` 69.30 ROC / `RF` 27.40 PRC; `T-Finance`: `RF-Graph` 95.00/81.10; `T-Social`: `BGNN` 93.60/58.20). All our Protocol B runs use the exact same published mask columns `10..19` (`col = 10 + seed`, verified by SHA256). Even under collapsed homogeneous inputs matching GADBench Table 11 (`BRACE-Ultra HomoCollapse`: `96.47/87.54` on `Amazon`, `72.68/34.21` on `YelpChi`, Mean `90.49/73.35`), `BRACE-Ultra` beats all 25 GADBench baselines and the `GADBench max` envelope (`^p` marks published Table 2 cells where 10-split `T-Social` was not re-run for secondary backbones).

| Method | Val | Amazon ROC / PRC | YelpChi ROC / PRC | T-Finance ROC / PRC | T-Social ROC / PRC | 4-Graph Mean |
|---|---:|---:|---:|---:|---:|---:|
| MLP (GADBench Tab. 11) | 100 | 92.20±2.30 / 83.00±1.60 | 64.70±3.20 / 23.60±2.30 | 89.90±1.40 / 53.40±13.90 | 59.10±5.20 / 3.90±0.80 | 76.48 / 40.98 |
| KNN (GADBench Tab. 11) | 100 | 89.50±0.90 / 76.20±1.20 | 60.30±3.30 / 19.30±1.70 | 87.70±0.90 / 49.10±6.50 | 56.90±2.80 / 3.80±0.40 | 73.60 / 37.10 |
| SVM (GADBench Tab. 11) | 100 | 89.40±4.70 / 62.20±21.50 | 65.80±3.00 / 25.60±2.00 | 83.40±9.90 / 20.60±10.80 | 57.60±5.40 / 3.60±0.60 | 74.05 / 28.00 |
| RF (GADBench Tab. 11) | 100 | 94.90±0.80 / 81.90±4.20 | 68.00±3.80 / 27.40±3.50 | 93.00±0.90 / 74.90±1.50 | 67.30±3.60 / 7.00±1.30 | 80.80 / 47.80 |
| XGBoost (GADBench Tab. 11) | 100 | 94.20±1.00 / 84.00±1.80 | 67.00±5.10 / 26.40±4.20 | 92.40±1.10 / 70.90±5.00 | 65.70±2.80 / 6.10±1.30 | 79.83 / 46.85 |
| XGBOD (GADBench Tab. 11) | 100 | 95.20±0.80 / 85.00±3.20 | 66.80±5.20 / 26.80±3.80 | 92.50±1.00 / 70.30±4.40 | 61.00±4.60 / 4.80±1.00 | 78.88 / 46.73 |
| NA (GADBench Tab. 11) | 100 | 94.90±1.30 / 85.60±1.60 | 69.30±3.60 / 27.30±3.80 | 92.00±1.20 / 73.90±1.50 | 64.90±3.10 / 6.40±1.30 | 80.28 / 48.30 |
| GCN (GADBench Tab. 11) | 100 | 82.00±0.30 / 32.80±1.20 | 51.20±3.70 / 16.40±2.60 | 88.30±2.50 / 60.50±10.80 | 71.60±10.40 / 8.40±3.80 | 73.28 / 29.53 |
| SGC (GADBench Tab. 11) | 100 | 80.20±1.50 / 29.50±2.60 | 51.10±2.90 / 16.10±1.90 | 74.50±12.30 / 31.30±18.60 | 64.80±5.60 / 4.70±1.10 | 67.65 / 20.40 |
| GIN (GADBench Tab. 11) | 100 | 91.60±1.70 / 75.40±4.30 | 62.90±7.30 / 23.70±5.40 | 84.50±4.50 / 44.80±7.10 | 70.40±7.40 / 6.20±1.70 | 77.35 / 37.53 |
| GraphSAGE (GADBench Tab. 11) | 100 | 81.40±2.00 / 42.50±6.10 | 58.90±4.30 / 20.90±3.50 | 68.90±5.50 / 11.70±5.20 | 72.00±2.90 / 7.80±1.30 | 70.30 / 20.73 |
| GAT (GADBench Tab. 11) | 100 | 92.40±1.90 / 81.60±1.70 | 65.60±4.00 / 25.00±2.90 | 85.00±4.50 / 28.90±8.60 | 75.40±4.80 / 9.20±2.00 | 79.60 / 36.18 |
| GT (GADBench Tab. 11) | 100 | 88.60±2.20 / 71.60±5.50 | 64.50±4.30 / 23.70±3.00 | 73.50±7.20 / 17.20±10.90 | 71.40±2.10 / 8.60±1.50 | 74.50 / 30.28 |
| PNA (GADBench Tab. 11) | 100 | 79.10±2.90 / 34.60±3.80 | 53.20±5.50 / 16.80±2.70 | 78.40±9.70 / 27.40±9.70 | 84.40±3.50 / 22.80±5.50 | 73.78 / 25.40 |
| BGNN (GADBench Tab. 11) | 100 | 83.70±2.50 / 39.00±5.90 | 54.40±1.20 / 17.60±1.30 | 93.70±0.70 / 75.80±2.20 | 93.60±1.40 / 58.20±14.60 | 81.35 / 47.65 |
| GAS (GADBench Tab. 11) | 100 | 91.60±1.90 / 80.70±1.70 | 61.10±5.20 / 21.70±3.30 | 88.70±1.10 / 45.70±13.40 | 72.10±8.80 / 8.60±2.40 | 78.38 / 39.18 |
| DCI (GADBench Tab. 11) | 100 | 89.40±3.00 / 72.50±7.90 | 64.10±5.30 / 24.00±4.80 | 88.00±3.20 / 51.00±7.20 | 74.20±3.30 / 7.40±2.50 | 78.93 / 38.73 |
| PCGNN (GADBench Tab. 11) | 100 | 93.20±1.20 / 81.90±1.90 | 65.10±4.80 / 25.00±3.50 | 92.00±1.10 / 58.10±11.30 | 69.10±2.40 / 8.00±1.60 | 79.85 / 43.25 |
| GAT-sep (GADBench Tab. 11) | 100 | 91.40±2.40 / 80.90±2.60 | 65.00±4.50 / 24.40±3.70 | 86.30±3.90 / 34.20±10.10 | 74.50±3.70 / 10.40±1.90 | 79.30 / 37.48 |
| BernNet (GADBench Tab. 11) | 100 | 92.10±2.40 / 81.20±2.40 | 65.00±3.70 / 23.90±2.70 | 91.20±1.00 / 51.80±12.40 | 59.80±6.30 / 4.20±1.20 | 77.03 / 40.28 |
| AMNet (GADBench Tab. 11) | 100 | 92.80±2.10 / 82.40±2.20 | 64.80±5.20 / 23.90±3.50 | 92.60±0.90 / 60.20±8.20 | 53.70±3.40 / 3.10±0.30 | 75.98 / 42.40 |
| BWGNN (GADBench Tab. 11) | 100 | 91.80±2.30 / 81.70±2.20 | 64.30±3.40 / 23.70±2.90 | 92.10±2.70 / 60.90±13.80 | 77.50±4.30 / 15.90±6.20 | 81.43 / 45.55 |
| GHRN (GADBench Tab. 11) | 100 | 90.90±1.90 / 80.70±1.70 | 64.50±3.10 / 23.80±2.80 | 92.60±0.70 / 63.40±10.40 | 78.70±3.00 / 16.20±4.60 | 81.68 / 46.03 |
| RF-Graph (GADBench Tab. 11) | 100 | 92.50±1.30 / 70.70±5.10 | 61.60±2.70 / 23.60±2.50 | 95.00±0.70 / 81.10±2.70 | 88.60±1.60 / 51.30±6.20 | 84.43 / 56.68 |
| XGB-Graph (GADBench Tab. 11) | 100 | 94.70±0.90 / 84.40±1.10 | 64.00±3.50 / 24.80±3.10 | 94.80±0.60 / 78.30±3.10 | 85.20±1.80 / 40.60±7.60 | 84.68 / 57.03 |
| GADBench max (columnwise envelope) | 100 | 95.20±0.80 / 85.60±1.60 | 69.30±3.60 / 27.40±3.50 | 95.00±0.70 / 81.10±2.70 | 93.60±1.40 / 58.20±14.60 | 88.28 / 63.08 |
| ConsisGAD (TFM4GAD Tab. 2) | 100 | 92.31±2.16 / 78.68±5.65 | 66.08±3.80 / 25.85±2.93 | 94.31±0.76 / 79.68±4.73 | 93.07±1.90 / 41.29±4.97 | 86.44 / 56.38 |
| SpaceGNN (TFM4GAD Tab. 2) | 100 | 91.08±2.50 / 81.14±2.29 | 66.81±2.75 / 25.73±2.35 | 93.41±0.96 / 81.03±3.46 | 94.72±0.65 / 58.99±5.69 | 86.51 / 61.72 |
| DGA-GNN (local) | 100 | 84.29±2.51 / 51.16±6.79 | 57.63±5.84 / 18.65±3.42 | 92.73±1.28 / 74.71±5.88 | 78.73±4.19 / 10.57±3.36 | 78.34 / 38.77 |
| GTAN (local) | 100 | 89.80±3.04 / 76.54±7.50 | 64.69±4.60 / 24.90±3.87 | 94.24±0.67 / 80.53±3.86 | 82.66±4.23 / 21.85±6.00 | 82.85 / 50.96 |
| SpaceGNN (local) | 100 | 92.01±0.85 / 82.01±1.45 | 64.82±3.29 / 24.22±2.32 | 92.97±1.46 / 80.30±3.98 | 92.27±1.59 / 61.14±7.89 | 85.52 / 61.92 |
| ConsisGAD (local) | 100 | 93.06±1.52 / 80.45±3.89 | 74.15±4.16 / 32.50±5.02 | 94.16±1.42 / 78.93±7.85 | 92.95±1.77 / 41.56±10.25 | 88.58 / 58.36 |
| SignGAD (`refit_off`, ours) | 100 | 93.79±1.02 / 72.61±4.63 | 75.53±4.17 / 38.13±4.82 | 92.46±0.82 / 76.85±2.94 | 93.61±0.69 / 56.08±5.31 | 88.85 / 60.92 |
| TFM4GAD-LimiX-2M | 0 | 95.65±1.32 / 83.67±5.47 | 70.76±4.58 / 31.85±5.11 | 95.69±0.44 / 83.47±2.77 | 96.44±1.01 / 83.26±4.33^p | 89.63 / 70.56 |
| TFM4GAD-TabPFNv2 | 0 | 95.90±1.09 / 86.63±2.09 | 70.95±5.04 / 30.74±5.06 | 95.41±0.70 / 82.70±2.86 | 96.93±0.60 / 86.14±3.08^p | 89.80 / 71.55 |
| TFM4GAD-TabPFNv2.5 | 0 | 96.13±1.04 / 87.25±1.70 | 71.65±3.67 / 31.70±4.11 | 94.46±1.09 / 79.52±3.47 | 97.17±0.57 / 87.27±2.61 | 89.85 / 71.43 |
| TFM4GAD-LimiX-16M | 0 | 96.14±1.08 / 85.49±4.47 | 70.52±5.24 / 31.48±5.54 | 95.96±0.43 / 84.83±1.75 | 96.98±0.66 / 87.01±2.30 | 89.90 / 72.20 |
| BRACE-Ultra (HomoCollapse, 10-TFM) | 100 | 96.47±1.02 / 87.54±2.53 | 72.68±3.66 / 34.21±4.68 | 95.72±0.58 / 83.95±2.04 | 97.08±0.51 / 87.69±3.15 | 90.49 / 73.35 |
| BRACE (`C0`, S-val ref) | 100 | 96.58±0.92 / 87.93±2.29 | 79.34±1.48 / 42.54±3.89 | 94.86±0.75 / 80.66±1.78 | 94.73±0.65 / 54.15±7.31 | 91.38 / 66.32 |
| **BRACE-Ultra (12c, TO)** | 0 | 96.23±0.82 / 86.98±1.75 | 80.84±2.39 / 44.69±5.83 | 95.49±0.68 / 83.11±2.22 | 96.80±0.82 / 85.45±5.80 | **92.34 / 75.06** |
| BRACE-Ultra (16c, TO) | 0 | 96.13±0.91 / 86.85±2.16 | 80.35±2.57 / 43.97±5.68 | 95.49±0.68 / 83.11±2.22 | 96.83±0.76 / 86.10±4.50 | 92.20 / 75.01 |
| BRACE-Ultra (10-TFM ref, TO) | 0 | 96.22±0.85 / 87.01±1.91 | 81.06±2.61 / 44.79±6.13 | 95.41±0.68 / 82.73±2.51 | 96.81±0.82 / 85.48±5.72 | 92.38 / 75.00 |
| **BRACE-Ultra (12c)** | 100 | 96.45±0.81 / 87.51±1.80 | 81.35±2.09 / 45.58±5.39 | 95.73±0.59 / 84.06±2.06 | 97.06±0.53 / 87.68±3.15 | **92.65 / 76.21** |
| BRACE-Ultra (16c) | 100 | 96.45±0.75 / 87.49±1.85 | 81.36±2.16 / 45.81±5.34 | 95.69±0.58 / 84.09±2.05 | 96.99±0.62 / 87.73±2.99 | 92.62 / 76.28 |
| BRACE-Ultra (10-TFM ref) | 100 | 96.42±0.83 / 87.72±1.70 | 81.42±2.10 / 45.53±5.42 | 95.72±0.58 / 83.95±2.04 | 97.08±0.51 / 87.69±3.15 | 92.66 / 76.22 |

### 3.3 Cell-by-Cell `TFM4GAD` Protocol B Reproduction Alignment (`0.00--0.13` pts Max Diff) and Upstream Spectral Commits
Across all 14 reproduced 10-split `(dataset, backbone)` cells (`ddof=0` first to match upstream script, sample `ddof=1` in parentheses), every mean matches published `TFM4GAD` Table 2 within `0.00--0.13` percentage points:

| Dataset | Backbone | Repro. AUROC | Pub. AUROC | Delta ROC | Repro. AUPRC | Pub. AUPRC | Delta PRC |
|---|---|---:|---:|---:|---:|---:|---:|
| Amazon | `LimiX-2M` | 95.65±1.25 (1.32) | 95.65±1.25 | +0.00 | 83.67±5.19 (5.47) | 83.67±5.19 | +0.00 |
| Amazon | `LimiX-16M` | 96.14±1.02 (1.08) | 96.14±1.02 | -0.00 | 85.49±4.24 (4.47) | 85.50±4.24 | -0.01 |
| Amazon | `TabPFNv2` | 95.90±1.03 (1.09) | 95.94±1.03 | -0.04 | 86.63±1.99 (2.09) | 86.76±1.91 | -0.13 |
| Amazon | `TabPFNv2.5` | 96.13±0.99 (1.04) | 96.12±0.99 | +0.01 | 87.25±1.62 (1.70) | 87.28±1.61 | -0.03 |
| YelpChi | `LimiX-2M` | 70.76±4.34 (4.58) | 70.83±4.36 | -0.07 | 31.85±4.85 (5.11) | 31.96±4.88 | -0.11 |
| YelpChi | `LimiX-16M` | 70.52±4.97 (5.24) | 70.54±4.93 | -0.02 | 31.48±5.25 (5.54) | 31.57±5.16 | -0.09 |
| YelpChi | `TabPFNv2` | 70.95±4.78 (5.04) | 70.91±4.92 | +0.04 | 30.74±4.80 (5.06) | 30.72±4.89 | +0.02 |
| YelpChi | `TabPFNv2.5` | 71.65±3.48 (3.67) | 71.64±3.62 | +0.01 | 31.70±3.89 (4.11) | 31.69±4.13 | +0.01 |
| T-Finance | `LimiX-2M` | 95.69±0.42 (0.44) | 95.69±0.40 | -0.00 | 83.47±2.62 (2.77) | 83.49±2.66 | -0.02 |
| T-Finance | `LimiX-16M` | 95.96±0.40 (0.43) | 96.01±0.40 | -0.05 | 84.83±1.66 (1.75) | 84.92±1.63 | -0.09 |
| T-Finance | `TabPFNv2` | 95.41±0.67 (0.70) | 95.38±0.66 | +0.03 | 82.70±2.72 (2.86) | 82.75±2.75 | -0.05 |
| T-Finance | `TabPFNv2.5` | 94.46±1.04 (1.09) | 94.52±1.04 | -0.06 | 79.52±3.29 (3.47) | 79.55±3.37 | -0.03 |
| T-Social | `LimiX-16M` | 96.98±0.63 (0.66) | 96.98±0.63 | -0.00 | 87.01±2.18 (2.30) | 87.01±2.18 | -0.00 |
| T-Social | `TabPFNv2.5` | 97.17±0.54 (0.57) | 97.16±0.56 | +0.01 | 87.27±2.48 (2.61) | 87.19±2.48 | +0.08 |

- **Commit `4bb8a5147a8589fe775ea8aa610d0e5a18ab0614` (initial release)**: `{LimiX,TabPFN}/tfm4gad/augment.py#L283-L285` runs `randomized_svd(L, n_components=k+1)` when $n > 100{,}000$ (`T-Social`), extracting highest-frequency modes ($\sigma \in [1.80, 1.82]$).
- **Commit `5bb1367f719bf5ff399c7d49908adc7976f7cd12` (`PR #1`)**: Calls `eigsh(2*I - L, k=k+1, which="LA", tol=1e-4)` and slices `[:, 1:k+1]` without deflating the $C_{\mathrm{comp}} = 3{,}437$ component zero modes ($\mu = 2$).

### 3.4 Complete Protocol S Comparison (`5` Seeds on Pinned Split, Disjoint `S-test`)

> Footnote: `^u` `n=4` (`seed 4` hit upstream empty-positive-batch `NaN` in `DiG-In-GNN`); on `T-Social`, `DiG-In-GNN` hit 24h `TLE` on 4 seeds and empty-batch `NaN` on `seed 1`.

| Method | Val | Amazon ROC / PRC | YelpChi ROC / PRC | T-Finance ROC / PRC | T-Social ROC / PRC | 4-Graph Mean |
|---|---:|---:|---:|---:|---:|---:|
| MLP (ConsisGAD Tab. 1--2) | 33% | 92.39±0.72 / 79.37±1.83 | 72.18±0.39 / 31.09±0.52 | 92.17±0.64 / 52.79±5.41 | 66.95±0.71 / 6.00±0.33 | 80.92 / 42.31 |
| GCN (ConsisGAD Tab. 1--2) | 33% | 87.34±0.59 / 48.06±2.73 | 54.65±0.53 / 17.07±0.44 | 89.29±0.19 / 53.94±3.22 | 83.30±1.60 / 23.79±2.43 | 78.65 / 35.72 |
| GraphSAGE (ConsisGAD Tab. 1--2) | 33% | 90.12±0.48 / 73.17±4.65 | 73.70±0.52 / 34.57±0.78 | 89.42±1.36 / 49.08±6.34 | 71.45±2.24 / 8.73±0.91 | 81.17 / 41.39 |
| GAT (ConsisGAD Tab. 1--2) | 33% | 80.74±3.64 / 45.46±11.09 | 70.14±1.91 / 28.90±1.98 | 87.40±4.41 / 45.60±14.62 | 73.46±3.32 / 13.47±2.83 | 77.94 / 33.36 |
| GIN (ConsisGAD Tab. 1--2) | 33% | 84.35±0.75 / 39.96±2.00 | 56.98±0.82 / 18.34±0.64 | 81.29±1.66 / 21.66±3.98 | 78.70±2.19 / 16.24±5.53 | 75.33 / 24.05 |
| GATv2 (ConsisGAD Tab. 1--2) | 33% | 85.39±3.19 / 62.74±15.12 | 72.83±0.75 / 31.87±1.47 | 73.25±10.00 / 18.70±15.26 | 79.89±4.80 / 16.74±2.10 | 77.84 / 32.51 |
| CARE-GNN (ConsisGAD Tab. 1--2) | 33% | 89.68±0.76 / 50.56±3.96 | 72.11±1.23 / 31.09±1.71 | 91.45±0.40 / 72.27±1.09 | OOM | -- |
| GraphConsis (ConsisGAD Tab. 1--2) | 33% | 64.23±13.83 / 21.38±10.37 | 78.91±0.88 / 38.40±2.63 | 92.61±0.47 / 70.70±1.85 | OOM | -- |
| PC-GNN (ConsisGAD Tab. 1--2) | 33% | 91.18±0.66 / 77.92±1.49 | 75.17±0.44 / 36.60±0.91 | 91.74±0.85 / 74.77±0.98 | 64.68±0.64 / 4.30±0.09 | 80.69 / 48.40 |
| BWGNN(homo) (ConsisGAD Tab. 1--2) | 33% | 88.56±0.87 / 79.26±1.11 | 72.15±0.59 / 30.93±1.48 | 93.08±1.57 / 77.79±3.87 | 84.40±3.01 / 49.96±3.75 | 84.55 / 59.49 |
| BWGNN(hetero) (ConsisGAD Tab. 1--2) | 33% | 84.64±1.31 / 64.00±7.00 | 77.62±2.37 / 39.87±1.79 | -- | -- | -- |
| H2-FDetector (ConsisGAD Tab. 1--2) | 33% | 83.81±2.57 / 49.37±4.46 | 72.38±1.13 / 32.37±3.25 | OOM | OOM | -- |
| GHRN(homo) (ConsisGAD Tab. 1--2) | 33% | 88.35±2.03 / 74.50±4.57 | 72.03±0.90 / 30.76±1.24 | 91.93±0.93 / 65.94±4.38 | 84.20±3.91 / 37.04±11.02 | 84.13 / 52.06 |
| GHRN(hetero) (ConsisGAD Tab. 1--2) | 33% | 84.40±2.77 / 60.84±9.80 | 75.33±1.44 / 34.53±2.83 | -- | -- | -- |
| GDN (ConsisGAD Tab. 1--2) | 33% | 92.16±0.12 / 81.87±0.17 | 75.92±0.51 / 38.04±0.83 | 88.75±1.79 / 54.27±4.31 | 67.69±1.49 / 7.51±0.79 | 81.13 / 45.42 |
| GAGA (ConsisGAD Tab. 1--2) | 33% | 82.61±6.87 / 56.59±6.60 | 71.61±2.13 / 31.96±3.37 | 92.36±1.45 / 64.34±6.01 | 78.92±1.26 / 23.72±4.81 | 81.38 / 44.15 |
| ConsisGAD(GNN) (ConsisGAD Tab. 1--2) | 33% | 92.01±0.71 / 78.49±0.40 | 80.95±0.36 / 43.25±0.31 | 94.72±0.11 / 83.92±0.15 | 93.54±0.35 / 53.40±1.28 | 90.31 / 64.77 |
| ConsisGAD (ConsisGAD Tab. 1--2) | 33% | 93.91±0.58 / 83.33±0.34 | 83.36±0.53 / 47.33±0.58 | 95.33±0.30 / 86.63±0.44 | 94.31±0.20 / 58.38±2.10 | 91.73 / 68.92 |
| MLP (local) | 33% | 91.36±0.97 / 77.46±2.26 | 72.36±0.22 / 31.81±0.43 | 92.24±0.36 / 58.70±2.10 | 66.52±1.18 / 6.12±0.46 | 80.62 / 43.52 |
| GCN (local) | 33% | 87.03±0.89 / 46.06±2.47 | 54.83±0.86 / 17.14±0.67 | 88.70±0.51 / 53.24±5.64 | 82.66±0.76 / 21.38±0.72 | 78.30 / 34.46 |
| GIN (local) | 33% | 84.26±0.42 / 45.53±2.46 | 58.04±0.78 / 18.94±0.69 | 81.72±0.30 / 35.76±4.55 | 77.80±2.62 / 12.11±2.75 | 75.45 / 28.09 |
| GraphSAGE (local) | 33% | 90.68±0.82 / 75.27±2.06 | 73.25±0.27 / 34.07±0.64 | 90.49±0.82 / 56.19±4.66 | 71.69±0.80 / 9.20±0.77 | 81.53 / 43.68 |
| GAT (local) | 33% | 79.53±8.47 / 43.68±16.19 | 69.97±0.83 / 28.43±1.13 | 72.42±13.34 / 21.00±19.41 | 72.35±5.37 / 11.07±1.84 | 73.57 / 26.05 |
| GATv2 (local) | 33% | 83.49±4.74 / 52.04±19.10 | 73.16±0.74 / 32.34±1.34 | 88.05±4.10 / 45.84±14.94 | 73.44±4.38 / 13.47±4.24 | 79.54 / 35.92 |
| GTAN (local) | 33% | 85.68±7.04 / 68.16±15.11 | 72.35±1.07 / 31.55±1.15 | 91.72±0.51 / 77.82±3.63 | 85.57±4.09 / 33.81±7.82 | 83.83 / 52.84 |
| DGA-GNN (local) | 33% | 68.05±13.18 / 29.01±10.85 | 64.75±6.48 / 24.66±6.81 | 92.45±0.92 / 78.62±0.92 | 84.94±5.02 / 26.46±10.33 | 77.55 / 39.69 |
| DiG-In-GNN (local) | 33% | 90.13±1.21 / 69.38±0.50^u | 74.15±0.48 / 35.66±1.84 | 92.23±0.88 / 80.66±0.17 | TLE / NaN | -- |
| SpaceGNN (local) | 33% | 86.54±4.35 / 71.23±8.86 | 71.67±0.93 / 30.34±0.71 | 94.09±0.84 / 80.36±6.44 | 93.16±3.11 / 70.93±6.76 | 86.37 / 63.21 |
| ConsisGAD(GNN) (local) | 33% | 90.90±0.32 / 77.21±1.06 | 81.26±0.47 / 44.58±0.51 | 95.48±0.30 / 85.94±0.84 | 94.61±0.28 / 50.16±1.14 | 90.57 / 64.47 |
| ConsisGAD (local) | 33% | 92.43±0.45 / 81.49±1.15 | 83.75±0.39 / 47.48±1.17 | 95.07±0.39 / 85.07±2.35 | 94.55±0.10 / 49.20±0.85 | 91.45 / 65.81 |
| SignGAD (`refit_off`, local) | 33% | 90.22±1.07 / 54.05±2.17 | 80.70±2.19 / 44.48±2.27 | 87.52±0.05 / 70.15±0.05 | 90.91±0.46 / 59.70±0.19 | 87.34 / 57.09 |
| TFM4GAD-LimiX-16M (local) | 0 | 91.81±0.50 / 62.43±2.49 | 81.32±0.30 / 44.40±0.45 | 95.81±0.13 / 84.45±0.29 | 97.58±0.08 / 90.22±0.21 | 91.63 / 70.37 |
| TFM4GAD-TabPFNv2.5 (local) | 0 | 94.68±0.24 / 78.72±1.29 | 81.06±0.32 / 43.45±0.49 | 94.25±0.07 / 80.07±0.08 | 98.14±0.03 / 92.20±0.03 | 92.03 / 73.61 |
| BRACE (`C0`) | 33% | 96.28±0.12 / 87.19±0.33 | 85.56±0.92 / 54.86±2.00 | 95.51±0.09 / 82.59±0.39 | 94.16±0.04 / 50.15±0.45 | 92.88 / 68.70 |
| BRACE-LimiX | 33% | 89.00±0.52 / 51.06±0.85 | 89.05±0.61 / 65.86±1.00 | 95.71±0.07 / 84.33±0.37 | 94.28±0.12 / 50.92±1.15 | 92.01 / 63.04 |
| **BRACE-Ultra (TO)*** | 0 | 95.71±0.75 / 83.89±4.29 | 90.35±0.24 / 65.24±1.79 | 95.64±0.17 / 83.18±0.85 | 97.11±0.07 / 90.46±0.32 | **94.70 / 80.69** |
| **BRACE-Ultra*** | 33% | 96.10±0.37 / 87.13±0.67 | 90.61±0.13 / 66.22±1.29 | 95.96±0.12 / 85.16±0.60 | 97.29±0.05 / 90.93±0.20 | **94.99 / 82.36** |

### 3.5 Protocol G Comparison (`10` Seeds under SignGAD's `1%/49.5%/49.5%` Refit Split; `AUROC / AUPRC / Macro-F1`)

> `BRACE-Ultra (10-TFM / 12c)` evaluates the frozen 4-view cross-foundation pools under `fit = train U refit` (`KKT <= 1e-7` and BCTS fit on 5-fold `fit` OOF, Macro-F1 threshold selected on `calibration`), while `BRACE-Ultra (+RefitLabel)` appends fold-safe incoming-neighbor label statistics on `joint-fusion` (`TabPFN v2`, `TabPFN-2.5`, `LimiX-16M`, and balanced-subsample `ExtraTrees`). Footnote: `^t` `n=9` completed seeds (`0,1,3..9`); `seed 2` hit the 24h `TLE` cap.

| Method | Amazon | YelpChi | T-Finance | T-Social | Mean ROC / MF1 |
|---|---:|---:|---:|---:|---:|
| GTAN (local, n=10) | 94.75±1.95 / 83.63±2.86 / 90.54±0.62 | 89.96±0.75 / 69.29±1.81 / 78.15±0.91 | 96.35±0.68 / 87.15±1.72 / 90.70±0.80 | 98.68±0.37 / 90.70±2.63 / 92.50±1.71^t | 94.94 / 87.97 |
| ConsisGAD (local, n=10) | 96.93±0.15 / 86.34±0.52 / 91.27±0.26 | 90.71±0.51 / 65.69±2.30 / 77.45±0.73 | 97.02±0.13 / 88.47±0.38 / 91.15±0.42 | 96.11±0.19 / 68.43±4.80 / 81.55±1.58 | 95.19 / 85.36 |
| DGA-GNN (local, n=10) | 96.90±0.42 / 87.64±0.44 / 91.60±0.27 | 96.11±0.16 / 86.50±0.69 / 87.43±0.42 | 97.48±0.21 / 90.33±0.27 / 92.37±0.19 | 99.80±0.06 / 97.44±0.60 / 96.32±0.51 | 97.57 / 91.93 |
| SignGAD (published Tab. 1, n=10) | 97.41±0.54 / -- / 91.17±0.35 | 92.68±0.84 / -- / 81.55±0.37 | 96.79±0.48 / -- / 90.42±0.26 | 98.37±0.25 / -- / 93.72±0.61 | 96.31 / 89.22 |
| BRACE (C0, n=10) | 98.46±0.10 / 90.63±0.13 / 91.90±0.60 | 95.17±0.12 / 82.61±0.41 / 85.11±0.28 | 97.20±0.07 / 89.82±0.13 / 92.53±0.13 | 95.77±0.22 / 61.24±5.86 / 80.87±0.67 | 96.65 / 87.60 |
| **BRACE (C4, n=10)** | 98.98±0.03 / 92.50±0.13 / 92.60±0.36 | 97.38±0.12 / 90.74±0.37 / 90.30±0.16 | 98.16±0.02 / 92.06±0.06 / 93.34±0.11 | 99.72±0.01 / 97.35±0.09 / 96.38±0.09 | **98.56 / 93.16** |
| BRACE-Ultra (10-TFM, n=10) | 98.73±0.03 / 92.04±0.18 / 92.64±0.17 | 97.69±0.12 / 91.98±0.43 / 91.01±0.32 | 97.97±0.02 / 92.04±0.05 / 93.42±0.09 | 98.02±0.43 / 92.20±0.94 / 94.51±0.66 | 98.10 / 92.90 |
| BRACE-Ultra (12c, n=10) | 98.73±0.04 / 91.99±0.21 / 92.70±0.15 | 97.73±0.12 / 92.08±0.44 / 91.00±0.40 | 97.96±0.02 / 92.05±0.05 / 93.38±0.17 | 97.98±0.48 / 92.19±0.93 / 94.51±0.65 | 98.10 / 92.90 |
| **BRACE-Ultra (+RefitLabel, n=10)** | 98.73±0.04 / 92.00±0.20 / 92.71±0.15 | 97.80±0.11 / 92.13±0.45 / 91.02±0.37 | 98.07±0.03 / 92.12±0.16 / 93.28±0.24 | 99.70±0.05 / 96.97±0.59 / 95.68±0.52 | **98.58 / 93.17** |

---

## 4. Controlled Edge-Rewiring Curves (`5` Protocol B Splits `0..4`, `12c`) and Banking Bootstrap CIs

| Dataset | Mode | Metric | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---:|---:|---:|---:|---:|
| YelpChi | Train+Val | KKT graph wt. / `12c` PRC | 99.58% / 46.28 | 88.19% / 36.54 | 79.91% / 34.02 | 79.67% / 32.32 | 49.83% / 31.30 |
| YelpChi | Train+Val | `12c - Ego` / `JF-only - Ego` PRC | +12.84 / +12.17 | +3.10 / +1.89 | +0.58 / -0.92 | -1.12 / -3.07 | -2.13 / -4.67 |
| YelpChi | Val=0 | KKT graph wt. / `12c` PRC | 99.52% / 45.96 | 94.63% / 35.16 | 92.18% / 31.41 | 80.32% / 32.22 | 57.24% / 30.47 |
| T-Finance | Train+Val | KKT graph wt. / `12c` PRC | 84.91% / 85.07 | 87.50% / 84.82 | 94.41% / 84.57 | 87.03% / 84.05 | 74.18% / 74.70 |
| T-Finance | Train+Val | `12c - Ego` / `JF-only - Ego` PRC | +8.13 / +7.19 | +7.88 / +7.44 | +7.64 / +7.68 | +7.11 / +6.71 | -2.23 / -4.06 |
| Amazon | Train+Val | KKT graph wt. / `12c` PRC | 52.34% / 87.59 | 61.45% / 87.71 | 60.26% / 87.69 | 51.98% / 87.16 | 37.27% / 87.97 |

**Banking Bootstrap 95% CIs and Non-Inferiority Margin Sensitivity (`2,000` cluster-bootstrap resamples across `9` cells/year)**:
- **Interbank 2023 (held out)**: `BRACE` vs. `Base` (87 arms) $\bar{d} = +0.57$ (`95% CI [+0.30, +0.68]`, `9/9` cells $> 0$, $\min d = +0.07$); vs. `Base + Matched` (120 arms) $\bar{d} = +0.40$ (`95% CI [+0.15, +0.47]`, `9/9` cells $> 0$, $\min d = +0.06$).
- **Balanced FDIC-1 (2011--2014)**: `BRACE` vs. `Base` (87 arms) yearly 95% CIs are `[-0.18, -0.03]`, `[-0.12, +0.02]`, `[-0.17, -0.02]`, and `[-0.12, +0.01]` MF1 pts, with all `36/36` cells satisfying $d \ge -0.23$ MF1 pts.
- **Balanced FDIC-2 (2015--2018)**: `BRACE-2.6` vs. `Published` (12 arms) satisfies $d \ge -0.16$ MF1 pts across all `36/36` cells, confirming that every non-inferiority verdict holds under margins more than $2\times$ tighter than the preregistered $-0.5$ MF1 threshold.
