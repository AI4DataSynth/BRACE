# BRACE

BRACE is G8S with "both" mixture weights (with a KKT certificate), BCTS and Wopt10: a stack of nine component models,
none of which reads the interbank graph.

- Components: SLP0, SLPr, M2_0, M2r, TabPFN-lag, TabPFN-sl, TabPFN-hs1, Gplain, TabPFN-hssl.
- Per episode:
  1. mixture weights are fitted on the support's out-of-fold rows and the previous quarter's query rows, half each
     and class-balanced;
  2. the component posteriors are mixed linearly;
  3. the mixture is calibrated with BCTS;
  4. Wopt10 decodes the query prediction.

## Solver settings

| Solver | Setting |
|---|---|
| LogisticRegression | `tol = 1e-10`, `max_iter = 100000` |
| BCTS | analytic gradient, `gtol = 1e-10`, final gradient at most 1e-6 |
| Mixture weights | active-set Newton with a KKT certificate |

## Files

| File | Content |
|---|---|
| `core_episode_protocol.py`, `mainline_m1.py` | episodes, and the inputs and fit of P (the same files as in `SOTA_v4_20260924`) |
| `brace_components.py` | P0, Prec (read through `Guard`), LightGBM configuration 47, and the query and out-of-fold posteriors of the five LR components (SL, R2) |
| `brace_tabpfn.py` | the four TabPFN components (lag, sl, hs1, hssl) |
| `brace_stack.py` | mixture weights, BCTS (exact, and the finite-difference version for compat mode), MAP-EM, Wopt10, Macro-F1 |
| `run_brace.py` | runner with three stages: `cpu` (1a), `tabpfn` (1b, GPU), `stack` (2) |
| `check_local.py` | reproduction check against the cached development components: SLP0, SLPr and Gplain in compat mode, and the compat-mode stack |
| `check_dev.py` | reproduction check on the GPU machine: P0, Prec, LightGBM, M2_0, M2r, Gplain and the four TabPFN components against the development arrays |
| `test_brace.py` | unit tests, and an end-to-end smoke run on a synthetic panel |

Each function names the development function it was copied from.

## Running

Run stages 1a and 1b for every year from 2019 to 2023, then stage 2 once:

```
python run_brace.py cpu --data-dir <panel> --year <year> --output-dir <run>/out [--compat]
python run_brace.py tabpfn --data-dir <panel> --year <year> --output-dir <run>/out --ckpt <tabpfn-v2-classifier.ckpt>
python run_brace.py stack --output-dir <run>/out --mode frozen
```

- `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` must be 4; a real run must run at nice >= 10.
- Stage 1a needs scikit-learn 1.9.0 and LightGBM 4.7.0. Stage 1b needs tabpfn 2.0.9 with scikit-learn 1.6.1,
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and `CUDA_VISIBLE_DEVICES` set to one GPU; if that GPU has any compute process,
  stage 1b exits with status 75 and writes nothing.
- Stages 1b and 2 read only records written by this package; stage 2 needs all five years, from one panel.
- The runner checks every file listed in `MANIFEST.sha256` (sha256sum format) and refuses any other `.py` file in this
  folder. Records are never overwritten, and the data files are hashed before and after each stage.
- `--compat` also computes the LR components with the development solvers; `check_dev.py` compares them, after stages
  1a and 1b on the development years.
- `BRACE_SMOKE=1` skips the version, priority and GPU checks and marks the records as smoke runs.
- Tests: `python -m unittest test_brace -v` in this folder.

## Reproducibility

- TabPFN GPU inference is bitwise reproducible only on the same GPU model with the same library versions.
- The compat LR components differ at the 1e-10 level between machines with different scikit-learn, numpy and scipy
  versions.
