# Interbank Heterophilous and Spectral GNN Baselines (`experiments/interbank_hetero_gnn/`)

Evaluates ego-separating `GraphSAGE`, $d=2$ Beta spectral-wavelet `BWGNN`, and $K=10$ signed polynomial `GPR-GNN` across all 180 Interbank episodes (`2019--2023`):

1. **Protocol 1 (`run_protocol1.py`)**: Matches the inductive published-GNN protocol (`t-2` training graph, `t-1` inference graph, 2000 epochs, 20-epoch snapshots selected on support Macro-F1 and final epoch, plus `+R2` and `M1+` recalibration controls).
2. **Protocol 2 (`run_protocol2.py`)**: Confound-free transductive evaluation directly on unweighted $\mathcal{G}_{t-1}$ with identical 74-dim `sl = [MinMax(X_{t-1}), onehot(Y_{t-1})]` inputs, `80/20` stratified support splits, and 300 class-balanced epochs against a 256-unit graph-free `MLP`.
3. **Verification (`verify_interbank_hetero_gnn.py`, `test_models_and_protocol.py`)**: Independent NumPy confusion-matrix recomputation across all 6,840 arm-episode pairs and deterministic query-label poisoning canary checks.
