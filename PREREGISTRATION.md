# Evaluation Design, Confirmatory Criteria, and Data-Isolation Boundaries

## 1. Baseline BRACE and BRACE-2.6 on Banking Panels

- **Interbank panel (`2016Q1--2023Q4`, 4,548 banks, 70 lagged ratios)**:
  - All method design and selection for baseline `BRACE` occurred on `2019--2022` (36 episodes/year: 4 quarters $\times$ 3 support seeds `43, 44, 45` $\times$ 3 model seeds `0, 1, 2`, grouped into 9 quarterly-averaged seed-pair cells).
  - Frozen `BRACE` (`frozen/BRACE_2023_20260928/`) was evaluated once on `FDIC-1` (U.S. Call Reports 2011--2014, 5,657 banks) and once on held-out `2023` of the Interbank panel against pre-frozen `Base` (87 arms), `Base + Matched` (120 arms), and `Published` (12 arms).
- **Confirmatory decision rule (preregistered benchmark criteria)**:
  - We preregistered operational criteria chosen for this benchmark across the 9 seed-pair cells of each target year, where $d$ denotes candidate cell mean Macro-F1 minus cellwise reference maximum. Piaggio et al. (*JAMA* 2012) provide general guidance on prespecifying and reporting non-inferiority margins.
  - **Superior**: $\bar{d} > 0$ and $d > 0$ in $\ge 7/9$ cells.
  - **Non-inferior**: $\bar{d} \ge -0.005$ ($-0.5$ Macro-F1 points) and $d \ge -0.005$ in $\ge 7/9$ cells.
  - **Bootstrap CIs and margin sensitivity (`SUPPLEMENT.md` Section 6)**: On held-out `2023`, 2,000-resample bootstrap 95% CIs on $\bar{d}$ are `[+0.30, +0.68]` MF1 pts vs. `Base` (87 arms) and `[+0.15, +0.47]` vs. `Base + Matched` (120 arms). On `FDIC-1` vs. `Base` (87 arms), yearly 95% CIs are `[-0.18, -0.03]`, `[-0.12, +0.02]`, `[-0.17, -0.02]`, `[-0.12, +0.01]` MF1 pts, and all `36/36` cells satisfy $d \ge -0.23$ MF1 pts (`FDIC-2` `BRACE-2.6` vs. `Published`: all `36/36` cells satisfy $d \ge -0.16$ MF1 pts), so every non-inferiority verdict holds under margins more than $2\times$ tighter than $-0.5$ pts.
- **Post-2023 backbone evaluations**:
  - `BRACE-2.6` and `BRACE-LimiX` were run after `2023` had been read; `BRACE-2.6`'s registered held-out test is the second external U.S. Call Report panel `FDIC-2` (2015--2018, 4,887 banks; `evaluation/registration_fdic_new_panel_test.md`).

## 2. BRACE-Ultra-Bank Isolation (`experiments/ultra_bank/`)

- `BRACE-Ultra-Bank` was developed and evaluated strictly on `2016Q1--2022Q4` (`144` development episodes across `2019--2022`).
- Path and quarter guards (`SEALED_FROM = '2023Q1'`) block any access to `2023` or `FDIC` files.
- Causal guards (`QuarterGuard`) and end-to-end query-label corruption canaries (`test_interbank_net_views.py`) verify bitwise invariance when future quarters or target query labels are corrupted.

## 3. BRACE-Ultra on Observed Anomaly Graphs (`experiments/brace_ultra/` & `experiments/brace_round2/`)

- All four node views (`ego`, `rel-lowpass`, `spec-wavelet`, `joint-fusion`) are strictly label-free and mask-free (`FORBIDDEN_NDATA_KEYS` enforced in `views_v4.py` and verified by label/mask poisoning tests in `test_brace_v4.py`).
- **Protocol S**: The 10-TFM pool (`CF_TFM10_BRACE_Ultra`, `results/brace_ultra/frozen_v4_spec.json`) was selected via 2-fold cross-fitting on `Protocol S` validation splits (`0` node overlap with `Protocol S` test across all 4 datasets). `BRACE-Ultra (TO)` uses `Val=0` at per-seed fitting while retaining that `S-val`-selected 10-TFM pool.
- **Protocol B**: Because `Protocol B` test masks overlap `Protocol S` validation nodes ($199{,}990$--$199{,}998$ of the $200\mathrm{k}$ `T-Social` `S-val` subset), primary Protocol B evaluation (`experiments/brace_round2/run_b_zeroscreen.py`) uses the **unscreened symmetric $3 \times 4$ 12-TFM pool (`12c`, `BRACE_Ultra_12TFM`)** and **16-component pool (`16c`, `12 TFM + 4 LR`)** with no `S-val` component selection (`pacb=False` full-context TFM configuration retained from `BRACE-Ultra`), fitting KKT weights, BCTS calibration, and thresholds strictly on each `Protocol B` split's training (`Val=0`) or training+validation (`Val=100`) data.
