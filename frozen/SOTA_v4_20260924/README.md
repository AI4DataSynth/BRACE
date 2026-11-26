# SOTA v4: SL+PT+D

For each episode cell (target quarter t, HGB seed i, support seed s):

1. SL+PT: logistic regression (C = 1, balanced class weights, lbfgs, at most 5000 iterations, no scaling) fitted
   on the support rows of
   - MinMax(X_(t-1)) over every bank of the quarter;
   - onehot Y_(t-1);
   - log p_P of HGB seed i, clipped at 1e-6;
   - the log-probabilities of the TGAR protocol run with seed 1234+i at epoch 2000, clipped at 1e-6.
2. D: MAP-EM re-estimates the query's class prior from SL+PT's query posteriors (uniform training prior, 100
   pseudo-counts per class in the M-step, i.e. a Dirichlet prior on the class prior); the prediction is the argmax of
   the adjusted posteriors.

SOTA v3 (SL+PT+I2b-D) differs only in the last step: it decodes the adjusted posteriors by coordinate ascent on the
expected Macro-F1, where v4 takes the argmax. The arms of v1, v2 and v3 are computed beside v4 in the same run.

SL+P+D is the fallback for data on which TGAR cannot run: the same without the TGAR block. It is reported beside
the main arm so that its call chain is fixed and reproduced before any dataset needs it.

## Files

| File | Content |
|---|---|
| `sota_v4_frozen.py` | runner: checks the module hashes, runs every cell of one year, and optionally compares each cell with reference records |
| `sota_v4_method.py` | SL+PT+D and SL+P+D; calls `sota_v3_method.predict_cell` unchanged, refits SL+PT's posteriors with the same call and requires their argmax to equal SL+PT and their MAP-EM prior to equal v3's |
| `sota_v3_method.py` | v3: SL+PT+I2b-D and MAP-EM |
| `sota_v2_method.py` | v2: SL+PT and SL+PT+I2b, and the TGAR input |
| `sota_method.py` | v1: SL+P+I2b and the arms reported beside it |
| `decoding.py` | EM prior re-estimation and expected-Macro-F1 decoding (I2b) |
| `mainline_m1.py`, `core_episode_protocol.py` | episodes, and the inputs and fit of P |
| `inputs/tgar_last_logp.npz`, `inputs/tgar_last_logp.json` | TGAR log-probabilities (last snapshot of every protocol run) and their manifest |
| `inputs/export_last_logp.py` | writes the TGAR export from the protocol runs |
| `test_sota_v4_frozen.py` | unit tests; the acceptance tests read the reference records under `selection/` |

## Running

From the repository root:

```
python frozen/SOTA_v4_20260924/sota_v4_frozen.py --data-dir <panel> \
    --tgar frozen/SOTA_v4_20260924/inputs/tgar_last_logp.npz --year <year> --output-dir <out> \
    [--check-v16 <record>] [--check-v18 <record>] [--check-v19 <record>] [--check-v20 <record>]
```

- `--year` is one of 2019-2023; no data file after the evaluation year is read.
- Each `--check-*` compares Macro-F1, accuracy and the prediction hash of every cell with a reference record, bit for
  bit:
  - `--check-v16`: the eight v1 arms against vehicle16;
  - `--check-v18`: SL+PT, SL+PT+I2b and SL+PT+I2b-D against vehicle18;
  - `--check-v19`: every arm except the fallback against vehicle19's ablation record of the year, SL+PT+D as `abl-F1`;
  - `--check-v20`: every arm against vehicle20's record of the year (seed base 1234), SL+PT+D as `abl-F1` and SL+P+D
    as `v4-abl-T`.
- The vehicle19 and vehicle20 records are checked by sha256 before the year runs.
- Tests: `python -m unittest frozen/SOTA_v4_20260924/test_sota_v4_frozen.py`.
