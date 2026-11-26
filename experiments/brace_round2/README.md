# S-val-Free Protocol B Verification and Controlled Edge Rewiring (`experiments/brace_round2/`)

Contains the two Round-2 verification and causal-gating experiments for **BRACE-Ultra**:

1. **100% `S-val`-Free Protocol B Verification (`run_b_zeroscreen.py`)**:
   - Evaluates the symmetric $3 \times 4$ Cartesian TFM pool **`BRACE_Ultra_12TFM`** (`TabPFN v2`, `TabPFN-2.5`, `LimiX-16M` $\times$ `ego`, `rel_lowpass`, `spec_wavelet`, `joint_fusion`), **`BRACE_Ultra_16Pool`** (`12 TFM + 4 LR`), and per-split nested Protocol B pool selection (**`B_NestedSelect`**) across all 40 official `GADBench` splits (`seeds 0..9` on `Amazon`, `YelpChi`, `T-Finance`, `T-Social`), with zero use of `Protocol S` validation (`S-val`) labels.
2. **Controlled Within-Dataset Edge-Rewiring Perturbation (`rewire_graph.py`, `prebuild_rewire_views.py`, `run_rewire_exp.py`)**:
   - Holds dataset, node attributes $\mathbf{X}$, labels $\mathbf{y}$, splits (`0..4`), `BRACE_Ultra_12TFM` pool, and Stage-2 protocol fixed while rewiring $\rho \in \{0\%, 25\%, 50\%, 75\%, 100\%\}$ of edges in each relation toward loop-free, duplicate-free Erdős–Rényi graphs $G(N, |E_r|)$ across `YelpChi`, `T-Finance`, and `Amazon`.
3. **Verification & Invariant Unit Tests (`verify_round2.py`, `test_round2.py`)**:
   - Independent second-path recomputation against frozen `experiments/gad/metrics.py` (`SHA256 = fa3e631cd60d40f798b861699d44308cd34d7c2ea7d88d61b7ff818bd3d9b718`) across all 40 Protocol B zero-screen runs (`426` arm-runs: 12 arms $\times$ 30 non-`tsocial` splits + 6 arms $\times$ 10 `tsocial` splits + 6 legacy `B_NestedSelect` records on `tsocial/seed0..2` evaluated prior to skipping `tsocial` single-backbone sub-pools on `seed3..9`) and 75 edge-rewiring runs (`600` arm-runs), plus deterministic rewiring invariant tests.
