# fdic_eval: arms and analysis

This folder is the evaluation layer. For one panel it recomputes every arm of the comparison sets from the producers'
saved outputs, calling the same development functions that produced the development readings, and then reads the
result. An episode is a (quarter t, model seed rs, support seed s); for every arm and episode the layer keeps the query
predictions (int8, in part A's `query__<t>__<s>` order), Macro-F1 and accuracy.

| File | Role |
|---|---|
| `arms.py` | `run` / `year` / `merge`: computes the arms and writes the arms record |
| `arms_families.py` | the arm families of one year; rules for declared-missing inputs |
| `fdic_common.py` | shared code: development imports, run map loading, record and array files, scorers, module hashes |
| `arms_spec.py`, `arms_spec.json` | the comparison sets (87 base arms, 33 matched arms under 56 development names, B13) with each arm's family, graph use, producer and fixed parameters; the D* table; the pins of part B's selection and of the BRACE package |
| `analyze_fdic.py` | readings from an arms record |
| `positive_control.py` | checks the layer against the development records |
| `runmap_fdic.template.json` | run map template for the FDIC panel |
| `run_part_a.py`, `run_components.py`, `export_nets_last_logp.py`, `tabpfn_nolimit.py` | producer-side helpers |
| `compare_control.py` | positive control of those helpers on the development panel |
| `test_fdic_eval.py` | unit tests |

## Inputs

### Run map

A JSON file naming the panel, its years and every family's producer output. Unknown keys are refused, and so is any
`<...>` placeholder left in it. Relative paths resolve against the repository root.

| Key | Content |
|---|---|
| `panel` | output name, `arms_<panel>.*` |
| `years` | increasing years of the panel |
| `files.<name>` | a per-year producer output: `dir` and `stem` (`{y}` = year). `<stem>.json` is the record, `<stem>_arrays.npz` the arrays, checked against the record's `arrays_sha256`. Optional `expect` (record fields that must hold given values) and `links` (record fields that must equal another file's arrays sha256) |
| `b_plus` | B+ sources: the non-graph baselines file and its arm names, the TGAR / GCN / GAT evaluation records, the HFT evaluations and prediction exports, O's fill directory |
| `part_b`, `part_c`, `v8_matched`, `a1g` | part B's development selection (sha256 pinned), part C, v8 tier 1, the a1g exports |
| `components` | the matched family's components, `q` and `o` as `{file, key}` |
| `nodes`, `ids`, `fold_checks` | node feature files, bank order, the out-of-fold sources whose saved splits are checked |
| `brace` | `{"mode": "run", ...}`: the frozen BRACE run's stage-2 record and arrays and its stage-1a / 1b files; or `{"mode": "stand_in", "weights": ...}` (`certified` or `em`), recomputed on the matched components, used as report arms on the development panel |
| `v4`, `report_arms` | report-only arms |
| `graph_free_only` | optional; `true` skips every arm that reads the graph (a development control) |
| `d_star_mode` | `fixed` (default, the development D*) or `panel_best` |
| `declared_missing` | optional, see Checks |

### Producer outputs

Written by the scripts under `scripts/`, the frozen v4 and BRACE packages under `frozen/`, and the helpers in this folder.
`python fdic_eval/arms_spec.py markdown` lists every producer and the arms it feeds.

## Outputs

- `arms_<panel>.npz`: `pred__<t>__<rs>__<s>` (arms x query banks, int8, rows in `arm_order`; -1 where an arm lacks the
  episode or its predictions are unusable), `query__<t>__<s>` and `truth__<t>__<s>`.
- `arms_<panel>.json`: per arm its set, family, graph use, source, per-episode `[Macro-F1, accuracy]` and missing
  episodes (matched arms also their development names); the comparison sets; D* (the c used and the panel's own
  best); per-year check tallies; declared-missing inputs with their evidence; the sha256 of every input file, of
  every imported module and of `arms_spec.json`; the environment.
- `analyze_fdic.py` writes the readings: per year and comparison set (base, base + matched, B13) the cell differences
  d, SUPERIOR / NON_INFERIOR, the primary and secondary tests and the branch, sign and Wilcoxon tests, and a
  bank-level paired bootstrap.

Each output is written once; an existing file stops the run.

## Checks

- Every arm is re-scored from its saved predictions and must equal its producer's record (Macro-F1, accuracy, and the
  prediction sha256 where recorded); the non-graph arms must also equal part A's copies.
- Every source's query, support and labels must be part A's; graph runs must use seed 1234 + model seed; exports must
  match their manifests; the TGAR evaluation and export must be the ones part A read.
- MAP-EM is recomputed (parts B and C stop on any differing bank, part A counts them); part B's R2 refit must agree
  within its thresholds; saved out-of-fold splits must equal `StratifiedKFold(5, shuffle, random_state 0)` on the
  support labels; a1g runs `complete_partA_graph_nets`' agreement checks.
- The development decoders store scores only, so they run with a recording scorer: every prediction they score is
  re-scored and must give the stored value.
- BRACE in mode `run`: its stage-2 predictions are re-scored and hashed against the record; every stage's record must
  carry the pinned `MANIFEST.sha256`; stage 2 must have read the stage-1a / 1b arrays the run map names.
- The year workers and the merge must run the same code (sha256 of every imported module; a file that changes on disk
  during the run stops it) in the same environment, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` set to 4. A file read by two workers must have one sha256.
- The comparison sets, D* table, part B selection and BRACE package must match `arms_spec.json`.
- Missing inputs are never inferred. An input that cannot be produced is listed in `declared_missing` with its years
  and a reason; the year is first run without that declaration and must fail in a family that reads the input. The
  arms that read it must then lack exactly those years. Any other missing input stops the run.

Macro-F1 is `build_strength_report.macro_f1` (explicit left-to-right sums; `sum()` is compensated from Python 3.12),
accuracy is `analyze_step4a.accuracy`. O keeps its own sklearn scorer, which wrote its development values.

The local refits (SLP0 / SLPr logistic regressions, Gplain, BCTS, Wopt decoding, BRACE stand-in weights) reproduce the
development values bit for bit on the machine that produced them; on other hardware lbfgs may stop elsewhere.

## Running

From the repository root:

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python fdic_eval/arms.py run <run map> --out <out>/arms --work <scratch dir> --jobs 4
python fdic_eval/analyze_fdic.py <out>/arms/arms_<panel>.json --write <out>/analysis_<panel>.json
```

- For an FDIC run, copy `runmap_fdic.template.json` outside the repository, set `panel` and fill the placeholders:
  `<RUN>` (the directory with the producer outputs: `part_a/`, `v4/`, `comp/`, `part_b/`, `part_c/`, `x8/`, `eval/`,
  `o/fill`), `<BRACE_OUT>` (the BRACE run's output directory), `<BRACE_DATA_DIR>` (the `--data-dir` string given to
  `run_brace.py`, verbatim), `<BRACE_PKG>` (the frozen BRACE package directory), `<SEL>` (`dev_inputs/selected.json`),
  `<NODES_DIR>` (the panel's node files) and the sha256 of `fdic_eval/run_part_a.py` and `scripts/step4a_parity.py`.
- `arms.py run` checks the run map and `arms_spec.json`, starts one `year` process per year (`--jobs` at a time) and
  then runs `merge`; `--reuse` keeps year files already in `--work`. `year` and `merge` can also be run on their own.
- `--work` holds the per-year intermediate files (about 80 MB each); keep it outside the repository.
- `analyze_fdic.py --brace <arm>` reads another candidate arm; `--no-bootstrap` skips the bootstrap.
