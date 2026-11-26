# BRACE-Ultra on Observed Anomaly Graphs (`experiments/brace_ultra/`)

Cross-foundation spectral-wavelet pooling across `Amazon`, `YelpChi`, `T-Finance`, and `T-Social` under `Protocol B` ($n=10$ GADBench splits), `Protocol S` ($n=5$ seeds on the pinned ConsisGAD split per graph), and `Protocol G` ($n=10$ seeds on SignGAD's fixed $1\%/49.5\%/49.5\%$ refit split per graph).

## Modules

- `views_v4.py`: Label-free, mask-free 4-view constructor (`ego`, `rel_lowpass`, `spec_wavelet`, `joint_fusion`), 3-SpMM degree-3 Beta wavelets, per-relation $C=2$ band/high-pass filters, multi-damping PageRank, and connected-component nullspace-deflated `LapPE(k=16)`.
- `models_v4.py`: Stage-1 cross-fitting adapters for `TabPFN v2`, `TabPFN-2.5`, and `LimiX-16M`.
- `solver_v4.py`: Active-set Newton KKT simplex solver (`<= 1e-7`) and L-BFGS-B box-constrained BCTS (`T in [0.1, exp(10)]`) supporting `Train-Only` and `Train+Val` modes.
- `metrics_v4.py`: AUROC, AUPRC, Macro-F1, and deterministic Recall@K.
- `build_all_views.py`, `run_s_dev.py`, `freeze_v4.py`, `run_formal_v4.py`, `verify_v4.py`: End-to-end view caching, Protocol S validation screening, pool freezing (`results/brace_ultra/frozen_v4_spec.json`), formal Protocol B/S evaluation, and independent recomputation audit.
- `run_g_ultra.py`, `verify_g_ultra.py`: Protocol G runner (`fit = train U refit`, fold-safe neighbor-label features, KKT active-support query, calibration threshold selection) and independent second-path verifier (`results/brace_ultra/summary_protocol_G.json`).
- `test_brace_v4.py`, `test_g_ultra.py`: Unit tests verifying label/mask invariance, corruption canaries, component nullspace deflation, Beta wavelet partition of unity, and KKT/BCTS optimality.
