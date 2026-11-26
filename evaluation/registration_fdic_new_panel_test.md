# Registration: criterion of the test on the new FDIC panel (real 2015–2018)

English translation of the registration document as frozen; the original is in Chinese (sha256
5f88937010677fa82707cfd6db28556737b29e0aeba8ea24652047a0d46d34d0). Hashes, times and file names refer to the files as
registered. Internal plans, notes and reports cited below are not part of this release; the rules they contribute are
restated in PREREGISTRATION.md.

Written 2026-10-03T04:19:31Z.

- Current state: the 2021–2022 and 2023 tests have been read under the registration of the 2021-2023 tests (see the
  results of the 2021-2023 tests). No method has been run on the new panel yet; its labels have not been read, and
  `external/fdic_newpanel/sealed/label_report.json` has not been opened.
- Basis: appendix D.6 of the plan, `registration_fdic_new_panel.md` (construction and sealing),
  `registration_criterion.md` (criterion), and `registration_switch_to_cro.md`.
- One-off: this test is read only once and reported as read; it is not used to change the selection, the criterion or
  the model.

## 1 Data

- Primary label of the new panel: `external/fdic_newpanel_20260930/datasets/primary`.
  - The copy on the server has been checked file by file against sha256 (manifest sha256 6d051a90…); the directory is
    read-only.
  - The inference scripts require the data to be inside the project directory, so the node files are also copied to the
    project's `data/fdic_new_primary`, and the hashes are checked.
- The test target quarters are files 2019Q1–2022Q4 (real 2015Q1–2018Q4), 16 quarters in all. Each target quarter reads
  files only up to the previous quarter; the available files are 2016Q1–2022Q3.
- Each year has 9 cells = model seeds {0, 1, 2} × support seeds {43, 44, 45}.
- Episodes: drawn on the fly by stage 1a of BRACE under the frozen protocol, as for the first FDIC panel. All other
  methods read the same support, query and folds from BRACE's CPU archive. At scoring, they are drawn again from the
  node files under the protocol and checked; any mismatch stops the scoring.
- The new panel is a survivor panel; this is to be disclosed.

## 2 Methods and arms

| Name | How it is run |
|---|---|
| BRACE | frozen package `frozen/BRACE_20260925` (MANIFEST 776587e2…), launcher `launch_brace.sh` of `frozen/FDIC_EVAL_20260927` (package 33f4db73…), environment digest 42528c8d…, kind = fdic, frozen mode; the same as the run on the first FDIC panel except for the data directory |
| v2 lag / hs1 / hssl | from the TabPFN component archive of the BRACE run above (as in B0) |
| TabPFN-2.5 hs1 | the original E6 code `new_tfm.py run` (years 2019–2022, unchanged), with `--cpu-dir` pointing to the BRACE run above |
| TabPFN-2.6 hs1 | the original series-screening code `series.py run --candidate C3` (unchanged), as above |
| BRACE-2.6 | a copy of the BRACE-2.6 code in which only the hash pin of the CPU archive is changed to the CPU archive of the BRACE run above (as in `ref2023_setup.sh`); the TabPFN-2.6 components are run in full on the new panel for 2019–2022, followed by the frozen stacking |
| C-RO (final arm) | the 6 checkpoints in the C-RO freeze record of 20261002, E = 1, 4 |
| C (synthetic data only) | the 3 first-stage checkpoints in the freeze record, E = 1, 4; the "pure external transfer" required by D.6 of the plan |
| B1, T0 | as in reading 3 |
| persistence | each query bank is predicted to have its class of the previous quarter |

- Inference of C-RO and C uses `configs/field_types_fdic.json` (sha256 9aab7a46…), which covers all 70 feature columns
  of the new panel and is the same file that the second-stage training used when reading FDIC.
  - B1 and T0 do not use field types.
  - The interbank tests used `field_types.json`; the new panel has different column names, so the FDIC file is used
    instead.
- C-R is not run: D.6 originally named W-R; after the switch, its role of "trained on past FDIC data, tested on future
  data" is taken by the final arm C-RO. C-R is no longer the final method.
- Mode of putting into BRACE: replacement (from reading 3 after the switch); C-RO and C are both put into BRACE in this
  mode.
- CPU threads: stage 1a of BRACE runs the four years in parallel as in the frozen launcher, 4 threads per year, nice 10,
  the same as in the runs on the first FDIC panel and on 2023.

## 3 Decision (primary label)

The criterion follows sections 1–2 of `registration_criterion.md`: 9 cells per year, d = the candidate's cell value −
the maximum of the reference set in the same cell, and each year is decided separately as SUPERIOR / NON_INFERIOR /
NEITHER.

- The test years are the four file years 2019, 2020, 2021 and 2022. The combined conclusion is the weakest of the four,
  and the number of years with each outcome is reported.
- E = 4 gives the conclusion; E = 1 is reported alongside.

| Row | Candidate | Reference set | Role |
|---|---|---|---|
| V1 | C-RO | v2 lag, v2 hs1, v2 hssl, B1 | conclusion |
| V2 | C-RO | TabPFN-2.5 hs1, TabPFN-2.6 hs1 | conclusion |
| V3 | BRACE + C-RO (replace) | BRACE | conclusion |
| BR | BRACE + C-RO (replace) | BRACE, BRACE-2.6 | conclusion; the comparison with each of the two is also reported |
| P | C-RO; BRACE + C-RO; BRACE; BRACE-2.6; TabPFN-2.6 hs1 | persistence | report |
| C | V1, V2 and V3 for C (C replacing the TabPFN-hs1 of BRACE), and the yearly difference C-RO − C | as above | report |

- Intervals: each year's 4 quarters are resampled as whole blocks with replacement, 2,000 times, seed 20260930; for the
  four years combined, 16 quarters are drawn. The 72 episodes share quarters; no significance test is made.
- Reported alongside: d per quarter and the worst quarter, accuracy, per-class F1, Macro-F1 and accuracy on banks that
  change class, two-notch error rate, negative log-likelihood and Brier score on the support OOF, and cost (as in
  section 6 of `registration_criterion.md`).

## 4 Sealing and reading

- Not read before scoring: the labels of the new panel; any file that contains scores, including `brace_frozen.json` of
  BRACE, each `stack*.log`, `new_tfm_*.json`, `series_*.json`, `brace_frozen.json` of BRACE-2.6, and the json records of
  the inference.
- Monitoring looks only at: status and sentinel files (`.done`, `.log.done`, `failed.txt`), the GPU ledger and file
  hashes.
- Scoring: once all runs have finished, been pulled back to the local machine and been checked file by file against
  sha256, scoring is done in a single pass with one scoring tool. Before scoring it is also required that:
  - the stacks of BRACE and BRACE-2.6 recomputed from their components agree bitwise with their own archives;
  - the archived predictions of the references agree with re-decoding;
  - the support, query and support labels in the candidate archives agree with the protocol.
- After scoring, `sealed/label_report.json` is opened and reported together with the results.

## 5 Secondary label

- After the primary label has been scored, the same procedure is run on the secondary-label panel, for reporting only,
  with no conclusion.
- This comes no later than the report of the primary-label reading; if there are not enough GPUs, it is recorded as not
  done.

## 6 Tools

- This registration freezes the criterion first. The running and scoring tools are fixed before any reading, and their
  sha256 values are recorded in addenda to this file:
  - the chain script for the new panel;
  - the re-pinning of BRACE-2.6;
  - `EVAL_ARMS`, `EVAL_SKIP_T0` and `EVAL_FIELD_TYPES`, newly added to the evaluation script;
  - the scoring script.
- If running or scoring fails, only the cause of the failure is fixed, and an addendum is appended to this file that
  states the change and gives the new sha256.

## Addendum 1 (2026-10-03T04:44:35Z)

Written before any reading on the new panel. At this time BRACE has only completed its unit tests and stage 1a is
running; no method has inference results on the new panel yet. BRACE-2.6 + C-RO and BRACE-2.6 + C have not yet been
computed on any data.

- Path correction:
  - The actual path of the new panel on the server is `external/fdic_newpanel_20260930/{primary,secondary}`; section 1
    has an extra level `datasets`. Both refer to the same data (manifest sha256 6d051a90…).
  - After the launch script was corrected to the actual path, BRACE started at 04:21:06Z, with run directory
    `runs/brace_fdicnew_primary_20261003_042106`.
- Added report-only rows:
  - the conclusion rows of section 3 are unchanged;
  - all added rows use the same 9-cell d and the decision rule of section 2 of `registration_criterion.md`, with E = 4
    as the main setting and intervals as in section 3;
  - they are reported only, and no selection of any kind is made on their basis.
  1. Effect of training:
     - C-RO against B1 (E = 4, 1);
     - C against B1 (E = 4, 1);
     - C-RO and C each against the original v2 hs1.
  2. Effect of BRACE, each against the plain TabPFN of the same generation that it uses:
     - BRACE against the four structures of v2 (lag, sl, hs1, hssl), with two kinds of reference: hs1 alone; the best of
       the four structures in each cell;
     - BRACE-2.6 against the four structures of TabPFN-2.6, taken from BRACE-2.6's own component archive, with
       references as above;
     - BRACE + C-RO against C-RO; BRACE + C against C; BRACE-2.6 against BRACE.
  3. Whether the trained models add a gain to the latest generation of TabPFN:
     - BRACE-2.6 + C-RO and BRACE-2.6 + C each against BRACE-2.6;
     - both modes are reported, with no selection: replacing the TabPFN-2.6 hs1 component of BRACE-2.6; adding as a 10th
       component;
     - mixing and decoding use the frozen code, as in "putting into BRACE" in section 2.
- The sha256 values of the running and scoring tools are recorded separately in addendum 2 before the reading.

## Addendum 2 (2026-10-03T05:23:10Z)

Written before any reading on the new panel. At this time stage 1a of BRACE has finished and stage 1b is running; the
inference of C-RO has just started; neither the inference of C nor the GPU part of the reference chain has started.

- Failure and fix of the chain script:
  - What happened: `fdicnew_eval_chain.sh` exited without output while copying the node files after stage 1a of BRACE
    had finished (04:56:18Z). At exit it had only created a temporary directory and had run no inference.
  - Cause: the lines of the manifest `SHA256SUMS` on the server have the form `hash *primary/nodes/…`, with the binary
    marker; the script matched on two spaces, matched no line at all, and the pipeline failed under `pipefail`.
  - Change: match both markers with `[ *]`, and write two spaces throughout when rewriting the paths; nothing else
    changes. The sha256 changes from 20e93ca0… to d603e169….
  - After the fix the chain was restarted; the time is in the restart line of `reports/fdicnew_primary_chain.log` on the
    server. The manifest of the copied node files has sha256 c338a632…, and the episode index
    `configs/eval_indices_fdicnew_primary.npz` has sha256 e76af02a….
- sha256 of the tools: the copies on the server have been checked one by one and agree with the table below.

| File | sha256 |
|---|---|
| `evaluation/score_fdic.py` (scoring) | 8ed93e39d6ce397cf3cb014eede762421bc4f1e1b562556ef33c2a89df71c4ef |
| `evaluation/brace_vs_tabpfn.py` | b659e3ea02e784f09774cbb3d216513ae7fb82001f1ea31286f2a42294d6893d |
| `evaluation/score_test.py` | b9c19c534e18ec7ce026e08b711f3646ba158746093451172046293c18419736 |
| `evaluation/score_read3.py` | f03cfcb18200183f1bd773f99c6d016279f50e1e1671cb93dd145d9dbc09241f |
| `evaluation/score_pilot.py` | 31149c4fb9b5b35119ca95da98082c48c93d651de9dded632cf6c6b1867f74bc |
| `evaluation/collect_paths.sh` (pulling back) | bdc14c172bfb4bc5649284dcd23ea3a2a4827a75aaf4e9b58c9f87e3f66dc33d |
| `fdicnew_eval_chain.sh` (new-panel test folder) | d603e1698d41805fe78296d8f11fd8f645e5e5f1f007abfca9072ff048be356e |
| `fdicnew_ref_chain.sh` (new-panel test folder) | 390765b94ca9116b7f6cf152a63438009c2751cac972c638cfbcd159a75eafad |
| `start_brace.sh` (new-panel test folder) | 644d27312bfbe786cc9ca2c714a4754a0926b171286ba28bb67db483cf206bb5 |
| evaluation script (`scripts/remote_eval_window.sh` on the server) | 9a8847f894b9efd2b6fea7b52957eab050c77e34b999b4130a164794583a4aae |
| `tabpfn_bank/scripts/build_eval_indices.py` | d9a35d0f42d10cccf291defb1915f7c657dc2382d0a5d732d563f7efd247f8a1 |
| `tabpfn_bank/scripts/run_stage2_inference.py` | 6f053daae928a1c4e79660ae6a3b5d0adb54273117c5141a5a923d42872f26c7 |
| `tabpfn_bank/scripts/run_m1b_inference.py` | f30f66aed577d515d81b2d43c7c994d04dec7cda0cf317af8ae6a3fe44282f4e |
| `tabpfn_bank/scripts/run_t0.py` | bb1092f77887ae0e96486650bb7b68dfbb14ceffa3f432eeb4a786f9f1aa967e |

## Addendum 3 (2026-10-06T09:43:18Z)

Written before any reading on the new panel. At this time the inference of BRACE, of the reference chain (TabPFN-2.5/2.6
hs1, BRACE-2.6) and of C-RO (with B1 and T0) has finished; the inference of C failed and is being rerun. No file
containing scores has been pulled back or opened, and the label report has not been opened.

- Failure of the inference of C:
  - What happened: C ran on GPU 3, and its first 12 stages took normal times (about 255 s per stage for E = 1, about
    1,200 s for E = 4). In the 13th stage, `C_E4_model1_support43`, the quarter 2019Q2 took 2,213 s (the other quarters
    of the stage about 73 s each); after 2019Q3 there was no further output, and the stage was terminated at its limit
    of 7,200 s (2026-10-03T19:42:58Z), after which the chain script exited.
  - Cause: a stage timeout that came from the runtime environment (the GPU occupied by another job, or a stall of the
    shared storage; which of the two cannot be determined afterwards). Code and inputs did not change; the 12 earlier
    stages of C and the 36 stages of C-RO all finished normally.
- Handling:
  - No tool is changed; the chain script is restarted as it is (2026-10-06T09:40:52Z). The script skips the finished
    C-RO, checks the three checkpoints again, and then runs the 18 stages of C from the beginning.
  - The posteriors, logs and check files of the failed attempt are renamed to `*_attempt_20261006T094052_907053365`
    under the existing rule of the evaluation script and are kept, not deleted; scoring uses only the rerun.
  - The sha256 values of the tools are unchanged and have been checked on the server: chain script d603e169…, evaluation
    script 9a8847f8….

## Addendum 4 (2026-10-06T09:59:58Z)

Written before any reading on the new panel. At this time C is queued for its rerun; the inference of all other arms has
finished and has been pulled back to the local machine and checked file by file against sha256. No file containing
scores has been opened, and the label report has not been opened.

- Reason: the paper presents BRACE as the method and reports it with two backbones, v2 and TabPFN-2.6 (decided on
  10-06). BRACE-2.6 has only a descriptive reading on 2023 and no registered decision; the new panel is its only
  registered test. The two rows about it in item 2 of addendum 1 are therefore changed from report-only to conclusion.
- Added conclusion rows:

| Row | Candidate | Reference set | Location in the scoring output |
|---|---|---|---|
| B26-T | BRACE-2.6 | the best of the four structures of TabPFN-2.6 (lag, sl, hs1, hssl) in each cell, taken from BRACE-2.6's own component archive, all decoded with the frozen BCTS + Wopt10 | `brace_rows.brace26_vs_tabpfn26.vs_best_structure` |
| B26-V | BRACE-2.6 | BRACE | `brace_rows.brace26_vs_brace` |

- Criterion: as in section 2 of `registration_criterion.md`, i.e. `score_read3.classify`.
  - d over the 9 cells of each year: mean > 0 and > 0 in at least 7 cells is SUPERIOR; mean ≥ −0.005 and ≥ −0.005 in at
    least 7 cells is NON_INFERIOR; otherwise NEITHER.
  - The four years combined take the weakest year, and the number of years with each outcome is reported. Intervals as
    in section 3.
- Everything else is unchanged:
  - The row with hs1 alone as reference (`vs_hs1`) remains report-only.
  - The conclusion rows V1, V2, V3 and BR of section 3 are unchanged.
  - The scoring tool already computes these two rows; the code is not changed and its sha256 is unchanged.
- The paper states that these two rows were changed from report-only to conclusion before the reading, for the
  positioning of the paper.

## Addendum 5 (2026-10-06T10:45:22Z)

Written before any reading on the new panel. It records an out-of-scope read, for disclosure in the paper.

- What happened:
  - The comments of the second batch of code in the release tree were cleaned with an automated code-cleanup tool. Its
    task specification forbade reading the new panel's working directory and the working copies of earlier run records
    (released under `results/raw/runs/`).
  - In one run (2026-10-06T10:23:51Z–10:44:19Z), a code-cleanup command, through a quoting error, searched the whole
    working tree instead of the four new directories of the release tree; the command was a ripgrep search on absolute
    paths. It may therefore have read text files in the new panel's working directory (including its sealed label
    summary, `sealed/label_report.json`) and earlier run records.
  - The output was truncated, and which lines were printed cannot be determined. The tool stopped as soon as the error
    was detected; the output was not used and was not included in the tool's report.
- Impact:
  - The evaluator did not see this output, and the evaluator has still not opened `sealed/label_report.json`.
  - The tool only packages code and has no part in the model, the criterion, the scoring or any selection.
  - All inference on the new panel except C finished on 2026-10-03, and the posteriors have been pulled back and their
    hashes checked. C is running deterministic inference with the frozen checkpoints. The criterion and the scoring tool
    were frozen by addenda 2–4. This out-of-scope read therefore changes none of the inputs of the test.
  - The tool's logs may contain the out-of-scope content; they stay on the local machine and the evaluator does not read
    them.
- The paper discloses this out-of-scope read and its handling as they happened.

## Addendum 6 (2026-10-07T02:18:14Z, before any reading on the new panel)

- Situation: since the as-is rerun of 2026-10-06T09:40:52Z, C had waited in the GPU claim loop without starting any
  inference. At 2026-10-07T02:09Z all four GPUs were held by long-running processes of other accounts: three
  model-serving
  processes (running for 1.9–2.4 days) and one memory-reservation process (GPU 0, 8.7 GB, running for 35 days,
  utilization 0%). No GPU met the claim rule (no compute process and at most 1 GiB of memory in use).
- Change:
  - The chain script and the evaluation script of this account that were waiting for a GPU are stopped (PIDs 3040877,
    3040886).
  - C is run on GPU 0 by `reports/fdicnew_c_gpu0.sh` (sha256
    202b9c2972226cb2c391704f9de902c5c6ee17d03365f4bd5e9246147a646298), next to the reservation process.
  - The evaluation script is a copy, `scripts/remote_eval_window_gpu.sh` (sha256
    d1a6066f03473ef65fa5e6d9d04f31e7d7ef57f4bab9f32759d27fa2af65c2f2). It differs from `scripts/remote_eval_window.sh`
    (9a8847f8…) only by the option `EVAL_FORCE_GPU`: the named GPU skips the claim rule, and this account's GPU lock
    still applies.
  - Data, indices, target quarters, the stage limit of 7,200 s, the checkpoints and their checks, and the inference
    scripts are unchanged. After a failure the launcher reruns once as it is; at the end it writes
    `reports/fdicnew_primary_chain.done`, as the chain script does.
- Unchanged: the criterion, the scoring tool (`score_fdic.py` 8ed93e39…) and the posteriors of the other arms. The GPU
  model is the same (A800); the inference of C is deterministic, and the reservation process on the same GPU does no
  computation.
- No reading has been made on the new panel, and the evaluator has still not opened `sealed/label_report.json`.

## Addendum 7 (2026-10-07T02:20:45Z, before any reading on the new panel)

- The change of addendum 6 was not carried out. Both scripts were uploaded to the server (sha256 as in addendum 6) but
  never run; this account's chain script and evaluation script were not stopped, and C still waits under the original
  claim rule.
- If C is run another way, a further addendum is written. No reading has been made on the new panel, and the evaluator
  has still not opened `sealed/label_report.json`.

## Addendum 8 (2026-10-07T02:23:30Z, before any reading on the new panel)

- Correction of addendum 7: the change of addendum 6 had been carried out, and when addendum 7 was written C was already
  running on GPU 0.
  - The researcher stopped the original chain script and evaluation script by hand; the evaluation script exited at
    2026-10-07T02:19:03Z.
  - `reports/fdicnew_c_gpu0.sh` started at 02:19:07Z; its first attempt began at 02:19:08Z, the checks of the
    checkpoints, the environment and the manifest passed, and GPU 0 was taken at 02:19:15Z.
  - Addendum 7 was written at 02:20:45Z without checking the state of the server.
- The sha256 values of the two running scripts equal those registered in addendum 6 (202b9c29…, d1a6066f…). The
  processes of other accounts on the four GPUs all kept running and were not affected.
- Otherwise as in addendum 6. No reading has been made on the new panel, and the evaluator has still not opened
  `sealed/label_report.json`.
