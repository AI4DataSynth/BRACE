# Specification: published methods on the new FDIC panel (post hoc)

English translation of the specification and its addendum as written; the originals are in Chinese (sha256
1b7c29c3cd7f1f0254118502c9b72522466f376ba86e460fec04616485f45282 and
30274c9db8104858b32baa0615cd90b4fa465659f56427e2b7564ca025544dad). Hashes, times and file names refer to the files as
written; the method is called BRACE throughout. Internal notes cited below are not part of this release.

Written 2026-10-07T08:46:39Z, before any published method was run on the new panel.

- Status: a post hoc supplement, not part of the registered test on the new panel
  (`registration_fdic_new_panel_test.md`); it changes none of that test's decisions. The registered test was scored on
  2026-10-07 (`test_fdic_new_panel_20261007.json`, sha256 a3e2985e553af469ecec4541123fedd0225fa967894aa3bf0ba3aa99cf2cfb90).
  The comparison with published methods on the first panel was likewise outside its registration (header of
  `published_compare.py`).
- This document is not changed once written; changes during the run go into the addendum. It is copied to
  `registration/fdic_step6_rule.md` in the run directory on both machines, and its sha256 is the driver's `FDIC_REGSHA`.

## 1 What is compared

- Arms: the 16 of the first panel's comparison, as listed in `published_compare.py`.
  - 12 published methods: TGAR_last, TGAR_support, HFT_last, HFT_support, GCN_last, GCN_support, GAT_last,
    GAT_support, LGBM(default)+Dinf, LGBM(tuned)+Dinf, TabPFN-lag+Dinf, TabPFN-sl+Dinf.
  - 3 simple baselines: persistence, support_LR, P.
  - The group's O (DPTAP).
  - The lead table also lists TabPFN-hs1+Dinf and v4, as the first panel's `lead_table.md` does.
- Our three methods, all frozen and all already read on the new panel, are not changed here:
  - BRACE, from the arms record, as on the first panel;
  - BRACE-2.6;
  - BRACE + C-RO (E = 4, replace).
  - The per-episode Macro-F1 and accuracy of the last two come from `diagnostics` in the registered scoring record.
    BRACE's per-episode values in the scoring record and in the arms record may differ by at most 1e-9; otherwise the
    comparison stops until the cause is found.
- Criterion and output: `published_compare.py` (sha256 4fe529cab9790c0f467b0d4ef415e94361cc4ead14c9a75717698cb772a4a4cf),
  unchanged:
  - per year and arm: Macro-F1, our method minus the arm, the cells of 9 and the episodes of 36 our method leads;
  - against the cellwise best of the 12 published methods and of all 16 arms, with the first panel's criterion: mean
    > 0 and at least 7/9 cells > 0 is SUPERIOR; mean ≥ −0.005 and at least 7/9 cells ≥ −0.005 is NON_INFERIOR;
    otherwise neither.
  - BRACE-2.6 and BRACE + C-RO take BRACE's place through a comparison script of the working tree (sha256
    b0da45c06f863769267d41f49e6338b8ad3a384e462cf1a667ba24b8ed8b35d4), with the same rules. The script was checked on the
    first panel: its output for BRACE equals the fdic_primary section of `published_compare.out` line by line. In this
    release, `analysis/substitute_brace.py` with `analysis/published_compare.py` and `analysis/lead_table.py` give the
    same numbers.
- Reporting: every arm and every year as read, in the results document and in the placeholder of RESULTS. No arm is
  dropped and the criterion is not changed. `analyze_fdic.py` implements the first panel's registered criterion and
  branches and is not run.

## 2 How it runs

- Code:
  - A800 (main side): `frozen/FDIC_EVAL_20261007_forcegpu`, MANIFEST sha256
    d5ef3db11dd8a210bf60e6e1444312a85542fe6dab0e2b583b8480b3ed6e79b1. It is a copy of `FDIC_EVAL_20260927b`
    (f8fa959837a47cece768473f4a9a8a086c2e8aac1df00c9e6d8c5f047468a743), the first panel's main-side package, with only
    `fdic_eval/launch/gpu_pool.sh` changed (11a4f299… to df31899f…); see section 3.
  - The graph machine (graph side): `frozen/FDIC_EVAL_20260927` (33f4db732fe96327b32c3e3d88d0b8eb3ce291b4a92761d076faa4af46dd72a3),
    unchanged, as on the first panel.
  - Local arms layer: the same `FDIC_EVAL_20260927`, unchanged.
  - BRACE's run on the new panel: `results/raw/runs/fdicnew_brace_20261006T094903Z`. The arms layer takes it in as
    `brace_cpu` and `brace_tab`, as on the first panel.
  - The .venv digests on both sides should equal the first panel's (A800 42528c8d…, graph machine 683b231e…). If the
    graph machine's has changed, the run starts with the new digest, and the results are reported with the difference
    stated.
- Data: the 56 files of the new panel's primary label, i.e. everything under `datasets/primary/` in the build report
  `build_report.json`. The driver expects a label directory of the form `<panel>/datasets/<label>`, so each machine
  gets a read-only view directory `external/fdic_newpanel_20260930_eval/datasets/primary`. The files are byte-identical;
  the manifest is written from the build report (sha256 9e586d5ce6f2bebea44afa80a9d3585c0184deaa24b4f4140d357a26dd8028b1,
  the `FDIC_PANEL_SUMS_SHA`). The secondary label is not run, as the new panel's test on it was not done.
- Settings as on the first panel:
  - driver parameters from the first panel's `driver_params.txt`: 3 GPU workers on the main side, 2 on the graph side;
    at most 10 CPU jobs, each with 4 threads at nice 10; POLL 60 s; GPU pool deadline 336 h;
  - seeds: graph models 1234–1236, support 43–45, model seeds 0–2; 36 episodes a year;
  - tuned LightGBM uses configuration 80, selected on the development panel; on FDIC it is only fitted, not tuned; D∞
    is no prior correction;
  - O is fixed at step 500. O's development chain reads the query labels of files 2021 and 2022 to log development
    curves, but selects nothing.
- The only change to the driver parameters: `FDIC_RELAY_HOURS` from 12 to 72. The graph machine cannot be reached now
  and the main side starts first; the parameter only sets how long the main side waits for the relay and does not
  affect results.
- No parameter is tuned on the new panel, and nothing is chosen from intermediate results. During the run only status
  files are read (`DRIVER_DONE`, `*.log.done`, the status lines of the driver log); logs and outputs that contain scores
  are not opened before the arms layer has run.

## 3 GPU

- All four GPUs of the A800 machine hold processes of other accounts (2026-10-07T08:40Z): GPU 0 a memory-reservation
  process (8.7 GB, running for 36 days, 0% utilisation), GPUs 1–3 two model-serving processes and one computing
  process. The frozen `gpu_pool.sh` uses only fully free cards.
- Following the precedent of addendum 6 of the new panel's registration (C ran on GPU 0 beside the reservation
  process), the copied package's `gpu_pool.sh` reads a file `FORCE_GPU` in the run directory: the card named there
  needs only ≤ 5% utilisation (measured twice, POLL/6 seconds apart), not the absence of compute processes or < 512 MiB
  of memory; this account's card claims are used as before; every other card is judged by the original rule.
- `FORCE_GPU` is 0 here. The check is repeated before every job, so once the reservation process starts computing, no
  new job goes to that card; a running job is not interrupted. GPUs 1–3 are in use and are not used.
- The graph machine's two RTX 4090 cards are shared with two other accounts and only free cards are used, by the
  frozen rule. The graph machine cannot be reached now (last attempt 2026-10-07T08:35:22Z) and is retried every 10
  minutes. The graph side runs only there: its .venv holds torch_geometric, and the development and first-panel graph
  models ran there. If it is still unreachable after 3 days, an addendum follows.

## 4 Where the frozen code may stop (handling fixed in advance)

1. The arms layer's check of the non-graph copies (`FDIC_EVAL_20260927/fdic_eval/arms_families.py`, lines 612–614):
   the support_LR and other arms refitted on the graph side may differ from the A800's by one bank (lbfgs at its
   default tolerance; the first panel's secondary label stopped here). If the frozen arms layer stops here, it is rerun
   from a local copy in which only these three lines are replaced by lines 612–618 of
   `HOLDOUT2023_EVAL_20260928/fdic_eval/arms_families.py` (a921e80879ff1c8fbbb139356bfe7cf5846f19c008d5de2ba2a83436b4934e9e):
   count, record in checks, go on. The copy's sha256 goes into the addendum. These arms are read from the non-graph
   source anyway and are not affected.
2. The 0.0 expectation of x8 (line 24 of the run map template) not met: `x8_hs2` of that year is declared missing. It
   affects only the matched family; neither the published arms nor BRACE read it.
3. The a1g checks (`CPG.agreement`, `HFT_TOL`) not passed: `a1g.<net>` of that year is declared missing. The published
   GCN, GAT and HFT arms read b_plus and are not affected.
4. Technical failures (out of memory, lost connections): as in section 9 of the first panel's registration,
   `reset_jobs.sh` and then `resume_run.sh` continue the run unchanged, recorded in the addendum. A failed TGAR job
   cannot be declared missing and is rerun.
5. A failed check at the driver's first start: the cause is found and the run restarts in a new run directory,
   recorded in the addendum.

## Addendum 1 (2026-10-07T08:59:17Z, before any reading of a published method)

- Situation: the graph machine cannot be reached. From the local machine, connections have been closed since
  2026-10-07T07:30Z; at 08:54Z a direct connection from the A800 machine to its port forward was refused, so the
  forward has no machine behind it and the local network is not the cause.
- Change: the graph side no longer waits for the graph machine and runs on the A800 machine, starting now. This replaces
  "if it is still unreachable after 3 days, an addendum follows" in section 3.
  - Code: the main side's package `FDIC_EVAL_20261007_forcegpu` (d5ef3db1…). It differs from `FDIC_EVAL_20260927`
    (33f4db73…), the first panel's graph-side package, in three places only: the commands of the main-side hs2 and x8
    jobs in `drive_fdic.sh`, the added `fdic_eval/tabpfn_nolimit.py`, and the card choice in `gpu_pool.sh`. The
    training, evaluation and export code of the graph models is byte-identical, and so is the graph side's job list.
  - Environment: the A800 machine's .venv (42528c8d…) with `staging_ports_20260924_174918/extra_site` (`FDIC_EXTRA`,
    providing pyg_lib), i.e. torch 2.6.0+cu124 and torch_geometric 2.8.0.post1. This is the environment of the earlier
    smoke run of the graph models on the A800 machine (`smoke_graph_dev.sh`). On the first panel, the graph side ran on
    the RTX 4090 cards of the graph machine with its .venv (683b231e…). Code, seeds and hyperparameters are the same;
    only the GPU model and the library versions differ.
  - Run directory `runs/fdicnew_graph_primary_20261007_084439`; driver parameters as on the main side (2 GPU workers on
    the graph side, as on the first panel's graph side); `FORCE_GPU` is 0, with the rule of section 3. The two drivers
    share this account's card claims, so GPU 0 holds one job of ours at a time.
  - Relay: `relay_graph.sh` of the same package, unchanged, started on the A800 machine with `bash -c` as the remote
    command on both ends (the script's own switches `FDIC_GPU1_CMD` and `FDIC_A800_CMD`); it checks and copies the
    graph side's 7 evaluation and export jobs to the main side as usual. No other machine and no key is involved.
  - If the graph machine comes back during the run, nothing is moved back.
- Effect: item 1 of section 4, the check of the non-graph copies, now compares the A800 machine with itself, so the
  cross-machine lbfgs difference cannot occur; the rule stays as written.
- No published method has been read on the new panel.
