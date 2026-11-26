# Registration: TabPFN-Bank criterion freeze (section 9.5 of the plan)

English translation of the registration document as frozen; the original is in Chinese (sha256
dedb89c2a7b8b54ce1ed2ed3fe28bd5208de557d1e04daf87ba72bb1e0b44cb4). Hashes, times and file names refer to the files as
registered. Internal plans, notes and reports cited below are not part of this release; the rules they contribute are
restated in PREREGISTRATION.md.

Registered (UTC): 2026-09-30T00:19:38Z. At this time only the first read of 2019–2020 has been made (the pilot reading;
see the pilot results). The models of reading 2 are being trained, and no posterior of reading 2 exists yet.

This registration freezes the criterion shared by reading 3 and the registered 2021–2022 test, and adds the details that
the plan did not fix. Reading 2 selects under section 9.4 of the plan and has its own tool description; it is not
changed here.

## 1 Cells and differences

- Each year has 9 cells; a cell is the Macro-F1 of one pair (model seed m ∈ {0, 1, 2}, support seed s ∈ {43, 44, 45})
  averaged over the 4 target quarters.
  - For the candidate, model seed m is the model continued-trained with training seed m, and inference also uses model
    seed m.
  - B1 and the reference models use model seed m.
- Macro-F1 is computed as in the pilot: a missing class counts with F1 0 for that class; query labels are taken from
  `rank_next_quarter` in the t−1 file; decoding is the frozen BCTS + Wopt10.
- d = the candidate's cell value − the maximum of the reference set in the same cell.

## 2 Decision

Each year is decided separately:

- SUPERIOR: the mean of d over the 9 cells > 0, and d > 0 in at least 7 cells;
- NON_INFERIOR: mean d ≥ −0.005, and d ≥ −0.005 in at least 7 cells;
- if neither holds, the year is recorded as NEITHER.

The conclusion for the two years combined is the weaker of the two. "Superior" is written only if both years are
SUPERIOR; "non-inferior" only if both years are at least NON_INFERIOR.

## 3 Reference sets

| Decision | Reference set (all with BCTS + Wopt10) | Archive |
|---|---|---|
| V1 against the same base | v2 lag, v2 hs1, v2 hssl (as in B0, from the BRACE development-year archive), B1 | `tabpfn_{year}_arrays.npz` in the BRACE development-year archive; B1 is run for inference on the same 9 cells |
| V2 against the strongest off-the-shelf models | S\* = {TabPFN-2.5 hs1, TabPFN-2.6 hs1} | `new_tfm_tabpfn25_{year}_arrays.npz` of E6; `series_C3_{year}_arrays.npz` of C3 in the series screening |
| V3 combination | BRACE | the stacked predictions in the BRACE development-year archive |

- Under the rule fixed in advance for the series screening, TabPFN-2.6 has been selected as the winner
  (`experiments/tabpfn_series/selection_rule.md`), so it joins S\* under section 9.1 of the plan.
- BRACE-2.6 replaced BRACE-2.5; it is compared only on 2023 (row BR of section 9.1 of the plan) and does not enter V3.
- The reference models are taken as archived, with their official default usage, and are not rerun.

## 4 Ensemble size of the candidate

- The main decisions use E = 4, the reporting setting of section 8.3 of the plan, which matches how v2 is used in BRACE.
- The same three decisions with E = 1 are reported alongside, not as conclusions.

## 5 Putting the candidate into BRACE (section 8.4 of the plan, V3)

- Two modes:
  - replace the TabPFN-hs1 component of BRACE;
  - add the candidate as a 10th component.
- Mixing and decoding both use the frozen code, unchanged. The candidate has to supply the query probabilities of the
  previous quarter in time order, including 2018Q4 (for fitting the mixing weights of 2019Q1) and 2020Q4 (for 2021Q1).
- On reading 3, one mode is chosen by the rule of section 9.4 of the plan: the one with the larger worst-year margin M
  over BRACE; if the M of the two modes differ by less than 0.001, replacement is chosen.
- The chosen mode is used in the registered 2021–2022 test; no selection is made there.
- A small stack of only the 4 TabPFN components is reported as well.

## 6 Quantities reported alongside

- d per quarter and the worst quarter;
- accuracy and per-class F1;
- Macro-F1 and accuracy on banks that change class (class this quarter different from the previous quarter);
- two-notch error rate: the share of predictions that differ from the true class by ≥ 2;
- negative log-likelihood and Brier score on the support OOF, from the model's raw OOF probabilities (before BCTS; BCTS
  is fitted on the same OOF rows, so evaluating after calibration would be in-sample);
- cost: number of parameters, GPU hours of training and inference, peak GPU memory.

## 7 Intervals

- The 72 episodes share quarters and are not independent samples; no significance test is made.
- Descriptive intervals use resampling of whole quarters as blocks:
  - draw 4 of each year's 4 target quarters with replacement, recompute the mean d over the 9 cells, repeat 2,000 times,
    and take the 2.5% and 97.5% quantiles;
  - for the two years combined, draw 8 quarters;
  - random seed 20260930.

## 8 Order and use of the readings

- Reading 3 (2019–2020): made only for the winner of reading 2. It is a reading after a selection on the same validation
  years, so its decisions are marked "after selection"; it is used only to decide the combination mode of section 8.4 of
  the plan and to give an estimate before release, and the model is not modified any further.
- Registered 2021–2022 test: carried out by the evaluator and read once under sections 1–7 of this registration; nothing
  is modified on the basis of it.
- 2023: looked at once, together with BRACE-2.6, after both lines are frozen, under a separate registration made in
  advance.

## Addendum 1 (2026-09-30T00:48:41Z)

No posterior of reading 2 had been produced at registration, and this is still the case. This addendum corrects a
factual error in section 5; the criterion is unchanged.

- Section 5 says "including 2018Q4 (for fitting the mixing weights of 2019Q1)", which does not match the frozen code.
  The stacking stage of the frozen `run_brace.py` adds the query rows of the previous quarter only when that quarter
  belongs to the same run (`prev_t in quarters`); otherwise it uses only the OOF rows of the support.
- The V3 reference, the BRACE development-year run `results/raw/runs/brace_dev_20260925_170858/out/brace_frozen.json`,
  covers 2019–2022 in one run: only the 9 episodes of 2019Q1 use OOF rows only (`fallback_episodes` in the record), and
  2020Q1, 2021Q1 and 2022Q1 all use the previous quarter.
- The candidate is put into BRACE on the same basis as the reference:
  - reading 3 runs 2019–2020 in one run; 2019Q1 uses OOF rows only, and 2018Q4 is not needed;
  - the registered 2021–2022 test runs 2019–2022 in one run; 2021Q1 uses 2020Q4, and the candidate's 2020Q4
    probabilities are taken from the archive of reading 3;
  - components are ordered as in G8S: the replace mode puts the candidate in the position of TabPFN-hs1, and the add
    mode puts the candidate in position 10;
  - in cell (m, s), the other components of BRACE are taken from the archive of model seed m, and the candidate is the
    model of training seed m.

## Addendum 2 (2026-10-02T02:16:05Z)

At this time reading 3 has no posterior yet, and reading 2b has not been evaluated either. This addendum states how two
first-stage training runs of reading 3 that crashed midway are handled; the criterion is unchanged.

- What happened:
  - `reports/read3/C_seed1` exited at step 41,733 and `C_seed2` at step 42,770 (of 44,736 steps), at 2026-10-01 12:41Z
    and 13:16Z. In the same period the second-stage run `reports/read2b/C-R_seed0` exited at step 3,690 (14:52Z).
  - The logs of all three contain only `timeout: the monitored command dumped core`, with no Python exception. v2-R and
    C-RO, running in the same period, completed their 5,000 steps.
  - The tasks of the three crash steps were regenerated on CPU from the same seeds, and generation was normal; all three
    are large tasks of the generic_temporal family (247–261 columns, context of 5,727–6,265 rows).
  - The program and the Python environment are on NFS (soft mount, timeo=30, retrans=2); the code and environment files
    did not change during the runs. The cause has not been determined. The resumed training enables faulthandler, so
    another crash will leave the signal and the call stack.
- Handling, by resumption from checkpoints under section 7.1 of the plan:
  - Both runs resume from their latest checkpoints and train to step 44,736. The checkpoints are at steps 41,600 and
    42,600 and contain the optimizer, gradient-accumulation and random-number states. The script is
    `tabpfn_bank/scripts/remote_resume_train.sh` (sha256
    22090c73a9b33993168def89766c17b30ba8ae0d361a26a6575c8f4551f12b68).
  - The task of each step is determined by "training seed × 10,000,000 + step", independent of whether training was
    resumed.
  - If a run fails and stops at a new step, it is resumed again automatically, at most 3 times; two failures at the same
    step stop it.
  - The wall-clock limit is still 54,000 s per run: the limit of the resumed segment is 54,000 s minus the wall clock
    already used, 14,745 s for seed 1 and 12,909 s for seed 2.
  - The second-stage C-R is resumed under addendum 3 of the registration of the second training stage and reading 2b.
- Record check: for a step recorded twice, the later entry is kept, and the original rule is then applied: steps
  1–44,736 are all present, the last entry is step 44,736, and there is no truncation event and no non-finite loss. The
  tool is `evaluation/check_read3_records.py` (sha256 98792a6bd5a1dee7b29addff6fd7aebd33c999e293c1bad78f40fcf67ad5e107);
  records without resumption are still checked with the original function, with unchanged output.
- GPU hours: the crashed segments count as recorded in the ledger, 80,346 s for seeds 1 and 2 together and 7,844 s for
  C-R; each resumed segment is recorded as a separate entry with `resumed: true`. The limit in appendix D.8 of the plan
  for "the first stage of seeds 1 and 2 of the winner" is 30 GPU hours; 22.3 hours of crashed segments plus about 1.5
  hours of resumed segments stay within it.

## Addendum 3 (2026-10-02T02:40:20Z)

At this time reading 3 still has no posterior. This addendum adds two specifications; the criterion is unchanged.

1. The wall-clock limit is cumulative over the whole run. `remote_resume_train.sh` gives every resumption the same
   `MAX_SECONDS` and does not accumulate it across resumptions. A further check is therefore added at the end: for each
   training seed, the sum of `gpu_seconds` over its `continued-train` entries in the ledger (the crashed segment plus
   each resumed segment) must not exceed 54,000 s; if it does, the run is treated as truncated, rerun and not scored.
2. Number of retries: "at most 3 times" in addendum 2 means that each launch of the resume script runs the training
   process at most 3 times in total (this number is `attempts` in the ledger), i.e. at most 2 further automatic
   resumptions.
3. The first-stage models are kept separately. A read-only copy of the checkpoints of C at the end of the first stage,
   for training seeds 0, 1 and 2, is stored with its sha256 in the run's `reports/keep_stage1/` on the server. The
   second stage only reads from the original checkpoints and does not write back to them.
