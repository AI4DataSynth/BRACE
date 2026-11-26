# Registration: switch of the final arm to C-RO

English translation of the registration document as frozen; the original is in Chinese (sha256
90cd133ff609fbbf600bc9f2c77c92a00a038754e1841b3ced7c6b452639a54d). Hashes, times and file names refer to the files as
registered. Internal plans, notes and reports cited below are not part of this release; the rules they contribute are
restated in PREREGISTRATION.md.

Written 2026-10-02T16:05:14Z.

## Changes

- Reading 2b selected C as registered, and reading 3 was scored and frozen on that basis (the freeze record of
  20261002). The following changes are now made:
  - that freeze is void; the file is kept, not deleted;
  - the final arm becomes C-RO: starting from C, a second stage of 5,000 steps on real data only (FDIC 2008–2014 71%,
    public data 29%).
- Basis: in reading 2b, C-RO, which was report-only, is above B1 in both years (+0.0114 / +0.0106), and its worst-year
  margin is larger than those of C (+0.0083) and C-R (+0.0073). The registration made C-RO report-only and excluded it
  from the selection, so this is a switch made after the 2019–2020 results had been seen.

## Resulting limitations

- 2019–2020 has been read four times, and C-RO was also selected after these two years had been seen; the numbers of
  these two years cannot be taken as unbiased estimates for C-RO. The paper must describe how the switch came about.
- From now on, evidence for C-RO comes only from data that have never been used in any selection: the registered
  2021–2022 test, 2023, and the new FDIC panel. Each is registered separately before it is read, reported as read, and
  not used for any further switch.

## Execution

- Training seed 0 of C-RO already exists (`reports/read2b/C-RO_seed0`). Seeds 1 and 2 start from the first-stage
  checkpoints of C seeds 1 and 2 and each run the same second stage once (`scripts/remote_stage2_train.sh W-RO C <seed>
  …`), with output to `reports/read3/C-RO_seed{1,2}`; they are run by `reports/cro_seeds.sh` from 2026-10-02T16:03Z. The
  starting points agree in sha256 with the first-stage copies in `reports/keep_stage1/`.
- Once all three seeds are available, C-RO is run for inference on the 72 episodes of 2019–2020 (E = 1, 4) and reported
  on the same basis as reading 3, and the mode of putting it into BRACE is decided; this is recorded as "after the
  switch" and is not a test. C-RO is then frozen.
- GPU budget under D.8 of the plan: about 6 hours for the second stage of seeds 1 and 2 and about 2.5 hours for the
  evaluation; any part of the total above 120 hours is recorded as additional.
