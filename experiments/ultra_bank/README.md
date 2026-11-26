# BRACE-Ultra-Bank (`experiments/ultra_bank/`)

Cross-foundation stacking and causal directed/spectral exposure views (`net_sl`, `net_hssl`) on the 2016--2022 Interbank development panel (`2023` and `FDIC` strictly sealed).

## Modules

- `interbank_net_views.py`: `CausalBankPanel`, `QuarterGuard`, row-normalized lending/borrowing operators ($P_{\mathrm{lend}}, P_{\mathrm{borrow}}$), symmetrized $\log(1+|W|)$ Laplacian $\tilde{L}$ with canonical `LapPE(k=8)`, rank-scaled CAMELS counterparty channels, and $C=2$ Beta wavelets.
- `run_cpu_net_lr.py`: Linear network controls (`NetSLPr`, `NetR2`) under 5-fold stratified OOF.
- `run_tabpfn_net.py`: GPU inference runner for `TabPFN-net_sl` and `TabPFN-net_hssl` across 144 development episodes (`2019--2022`).
- `step12_verify_and_cf.py` & `step4_evaluate_and_verify.py`: Cross-foundation certified stacking (`BRACE-CF-13`, `BRACE-Ultra-Bank 15c/16c/18c`), ablations, KKT/BCTS certificate checks, and independent confusion-matrix Macro-F1 verification.
- `test_interbank_net_views.py`: Causality, path-seal, wavelet partition-of-unity, and end-to-end query-label corruption canary tests.
