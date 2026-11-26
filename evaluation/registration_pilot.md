# Registration: TabPFN-Bank pilot reading (first reading of 2019–2020)

English translation of the registration document as frozen; the original is in Chinese (sha256
9269ff35d6fa50f8090aeb849e47efc5c9aa83d807a483210df1bdfeddfeff4e). Hashes, times and file names refer to the files as
registered. Internal plans, notes and reports cited below are not part of this release; the rules they contribute are
restated in PREREGISTRATION.md.

Registered (UTC): 2026-09-29T11:25:16Z. At registration there is no pilot posterior yet, and the query labels of
2019–2020 have not been used to score any model.

## 1 What is read

- Three arms: C, C-stat, B1.
- 8 episodes: 2019Q1–2020Q4 × support seed 43 × model seed 0, E=1.
- C and C-stat use training seed 0 and the same number of steps. The backbone learning rate is chosen by a probe that
  uses synthetic data only and is taken from `probe/result.json`.
- The archive is the query and OOF posteriors in the run's `reports/pilot/posteriors/` on the server. After they are
  pulled back to the local machine, their sha256 is checked first.

## 2 How it is computed

Computed with `evaluation/score_pilot.py` (sha256 `77a5437716b45080f31a7ad8c4e4329eda3e4c82d83e57208133da03b0fb7669`):

- Checks and re-decoding:
  - rebuild support and query with the frozen protocol and check them item by item against the archive;
  - check the support labels against the node files;
  - re-decode the archived probabilities with the frozen `brace_stack` (BCTS + Wopt10) and compare with the archived
    predictions.
- Scoring:
  - query labels are taken from `rank_next_quarter` in the t−1 file;
  - Macro-F1 is computed for each episode and averaged by year;
  - C − B1 is reported as the two-year mean and for the worst year.
- Attribution: C − C-stat is used only for attribution and does not enter the decision.
- Tests: the script's tests use only 2017–2018 target quarters (`evaluation/test_score_pilot.py`, 5 tests pass).

## 3 Decision (section 10.1 of the plan, verbatim)

Moving on to the full stage requires all of the following:

1. Engineering:
   - all tests of M0 and M1 pass;
   - with the plug-ins switched off, the difference from B1 is within the error of repeated inference;
   - no non-finite values;
   - after decoding, the predicted share of every class is ≥ 1%.
2. Effect: the two-year mean of C − B1 ≥ +0.003, and the worst year ≥ −0.003.
3. Cost:
   - peak GPU memory of the stage-D training < 65 GiB;
   - the evaluation of reading 3, extrapolated from measurements, ≤ 20 GPU hours.

## 4 The single revision if the pilot fails

The plan allows only one change. The revision is determined by the rules below, without reference to any other reading:

- Effect fails, engineering and cost both pass → revise the coverage of the prior:
  - the training prior becomes `tabpfn_bank/configs/prior_m1a_candidate13.json`:
    - hash `sha256:d2a9860c96c05ba045b47103cc4e42f02c948040e52407e53d457be55a95b5a0`;
    - file sha256 `06b2350aad6678ded337fb38845a92edbc54966b7a292d905bf539222813f12f`.
  - It has passed the 5.9 check and is the 16th of the 16 configurations; see `tabpfn_bank/reports/M1a_screen13.json`.
  - C-stat becomes the stationary version of candidate 13, i.e. the same set of changes that turns `prior_v2.json` into
    `prior_v2_stationary.json` is applied to candidate 13.
  - Learning rate, steps, seeds and evaluation are all unchanged.
- After decoding some class has a share < 1%, or non-finite values appear, and this is not an implementation error → the
  backbone learning rate goes down one step (3e-6 → 1e-6 → 3e-7).
- Implementation error → fix and rerun; this counts as a second pilot.
- Cost fails → not one of the three kinds of revision; it is recorded and the work stops at the pilot.

A second pilot has its own budget, ≤10 GPU hours. If it still fails, the line stops and is written up as a negative
result; the main line keeps BRACE and the off-the-shelf models.

## 5 Basis of candidate 13

- Data used: only the real migrations of the design period 2016Q3–2018Q3.
- Differences from prior_v2:
  - score noise [0.02, 0.3] → [0.02, 1.2];
  - collective re-rating allows ±2 notches (`collective_max_notch` 2, `collective_two_step_rate` [0, 0.8]);
  - event rate [0, 0.3] → [0, 0.9];
  - reversal rate [0, 0.3] → [0, 0.5].
- Reasons:
  - six of the nine quarters show block moves in which a whole group of banks moves two notches, e.g. class 0→2 makes up
    39% in 2016Q3 and class 3→1 46% in 2017Q4;
  - in calm quarters the off-diagonal mass is spread over all cells, and two-notch moves are about half of the class
    changes;
  - after a large class change, the share that returns to the original class in the next quarter is 9%–51%.
- Percentiles of the nine real quarters in the bank four-class pool (candidate 12 → candidate 13):
  - two-notch rate 65–90 → 46–82;
  - class-change rate 27–99 → 19–98;
  - persistence Macro-F1 3–80 → 6–87.

## 6 Reporting

- All readings are reported as obtained, including unfavourable ones.
- The scoring definition is not changed after the reading.
- This counts as the first read of 2019–2020 under section 9.3 of the plan.

## Addendum 1 (2026-09-29T17:57:09Z, before any pilot posterior was read)

- Scoring script updated: `evaluation/score_pilot.py` now has sha256
  `31149c4fb9b5b35119ca95da98082c48c93d651de9dded632cf6c6b1867f74bc`, and its 7 tests pass (`test_score_pilot.py` sha256
  `8c9e2a54bdead75e18c2a585a1624bb6dd0169c481b72e0da79f38700c404b8f`). The computation of Macro-F1, of C − B1 and of the
  GO effect decision is unchanged; only the following is added.
  - Accuracy and per-class F1 of each episode, accuracy by year, and the yearly accuracy difference C − B1. These are
    reported only and do not enter the decision.
  - The engineering decision looks only at C. The same readings for C-stat and B1 are reported but do not affect GO.
- Unit of "the share of every class ≥ 1%": section 10.1 of the plan does not state the unit; it is set here as the
  decoded predictions of the 8 pilot episodes pooled; the smallest share in each episode and the episodes below 1% are
  listed separately.
  - Basis (no query label used): decoding the frozen v2 components on the same 8 episodes, the lowest single-episode
    share of the rarest class is lag 1.40%, hs1 1.43%, hssl 1.38% and sl 0.90%, all in 2019Q1–Q3. See
    `evaluation/v2_decoded_shares.py` and `.json` (sha256
    `36d86493af21f533d3a2ce75c619487e4ae124db8d68f71464de2f9fd5374136`).
  - Judged per episode, the untrained base itself could therefore be judged collapsed. A class that is under-predicted
    in some quarters already enters the effect decision through Macro-F1, with F1 0 for that class.
  - The revision condition "after decoding some class has a share < 1%" in section 4 is judged on the same unit.

## Addendum 2 (2026-09-29T19:20:53Z, before any pilot posterior was read)

After three point-by-point audits (audit notes A-C), the implementation and settings of the pilot change as follows. At
registration there is still no pilot posterior.

1. Two fixes to the prior generator (`tabpfn_bank/reports/M1a_revision.md`, section 9):
   - the magnitude of the flow columns is now set once per column;
   - structural zeros become a persistent mask, with 0–20% redrawn each quarter.
2. 5.9 recheck and training prior:
   - Rerun on the fixed generator with the original commands and seeds: prior_v2 fails on the class-change rate of the
     temporal pool (99th percentile 0.779, real 2017Q3 0.803); candidate 13 passes in both pools.
   - As section 5.9 of the plan screens on statistics only, the training prior of C becomes candidate 13
     (`configs/prior_m1a_candidate13.json`, hash `sha256:d2a9860c…`).
   - C-stat now uses `configs/prior_m1a_candidate13_stationary.json`:
     - hash `sha256:fdb9184dd1bbdef1ad8cb47207636421125029052c8fd5385102f892a285bba4`;
     - file sha256 `60d561c972abbd0ebf3d4c25579eea37ea8651404e280d3be6c3565eadbe0975`;
     - its changes relative to candidate 13 are the same as those of prior_v2_stationary relative to prior_v2.
   - No configuration is added; all 16 configuration slots remain used.
3. Fixes on the training side (`tabpfn_bank/reports/M1b.md`, last section):
   - the per-episode model seed now does act on the positional embedding of v2;
   - plug-in initialization is controlled by the run seed, and C and C-stat have the same initial values;
   - the profile is timed with the backbone trainable and includes replay evaluation and checkpoint saving.
4. Learning rate and steps: the profile and the probe of the deployed version are discarded and rerun on candidate 13
   with the fixed code.
   - Result: the run's `reports/m1b_remote/probe/result.json` (on the server, sha256 4d90749a…) selects a backbone
     learning rate of 3e-6 (bank CE at the three levels 1.0441, 1.0380 and 1.0258 in turn; generic CE in no case above
     the starting value 1.4858; the same as in the deployed version, still at the upper end of the plan's grid, and the
     grid is not extended);
   - the run's `reports/m1b_remote/profile/profile.json` (on the server, sha256 4f3ae053…) gives 0.961 s per step,
     overhead included (training 0.880, replay evaluation and saving amortized 0.081), and 7,958 pilot steps;
   - the replay CE at step 200 of the probe warm-up is 1.4858; after another 200 steps at each of the three levels it is
     1.4837–1.4857; the starting value is 1.4861.
5. Update of the revision rule of section 4: candidate 13 is already used as the pilot prior, the item "revise the
   coverage of the prior" is no longer available, and the 16 configuration slots are used up. Of the other two kinds
   allowed by section 10.1 of the plan, changes of the "probability definition" would mostly be absorbed by BCTS in
   decoding, so the single revision becomes:
   - effect fails, engineering and cost both pass → the backbone learning rate goes down one step;
   - after decoding some class has a share < 1% (on the unit of addendum 1), or non-finite values appear, and this is
     not an implementation error → the backbone learning rate goes down one step;
   - the steps are 3e-6 → 1e-6 → 3e-7 → 1e-7, the same as those of the pause rule during training; if the pause rule has
     already lowered the rate by one step during the pilot, it goes down one more step from the lowered value;
   - implementation error → fix and rerun; this counts as a second pilot;
   - cost fails → record it and stop at the pilot.
6. Checks before scoring, on the training records only, not on the posteriors:
   - neither C nor C-stat was truncated by the wall clock, and the final step of both is 7,958;
   - the prior hashes in the records agree with those above.
   - If these do not hold, nothing is scored; the cause is fixed and the runs are repeated. No validation year has been
     read at that point, so this does not count as a reading.
7. The scoring script is the same as in addendum 1, unchanged.
