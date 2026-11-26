# Registration: pull and build of the new FDIC test panel (real 2015–2018)

English translation of the registration document as frozen; the original is in Chinese (sha256
574883286ba1c74b77f4169404d3f0426d004e4321d9b0f552eae9acf2c4e1eb). Hashes, times and file names refer to the files as
registered. Internal plans, notes and reports cited below are not part of this release; the rules they contribute are
restated in PREREGISTRATION.md.

Registered (UTC): 2026-09-30T04:24:08Z. Based on appendix D.6 of the plan and the project's FDIC decision of 2026-09-30.
This registration is written before any data after 2014 are pulled; until now this project has not requested any report
date after 2014Q4.

## 1 Purpose

- After 2023 has been read, the one-off external test shared by all final methods and references. The criterion of the
  test is registered separately before reading.
- Before reading, only label-free checks are made.

## 2 Pull (`external/fdic_newpanel/pull.py`, sha256 e5d9fbb5217c…)

- The endpoint is the first panel's: FDIC BankFind financials (https://api.fdic.gov/banks/financials), with the same
  paging and the same field list (`candidates.fields_needed()`; `candidates.py` and `features_amendment.txt` are copied
  unchanged from the first panel, sha256 eb6c9eb9… and 3392a6db…).
- Report dates are real 2011Q1–2018Q4, 32 quarters. The code checks before each request; report dates before 2011Q1 or
  after 2018Q4 are never requested.
- Limits: 50 MB per response, 1 GB in total.

## 3 Build (`external/fdic_newpanel/build.py`, sha256 5b23c708e794…)

- File quarter = real quarter + 4 years: real 2012Q1 is written as file 2016Q1, …, real 2018Q4 as file 2022Q4. The test
  years are files 2019–2022, i.e. real 2015–2018. 2011 feeds only the rolling four-quarter flows and is not written.
- Panel rules as for the first panel: a row in every quarter 2011Q1–2018Q4; never on the thrift form (FORMTFR = 1);
  total assets and gross loans above 0 in every quarter; the four label components finite in 2012Q1–2018Q4. Like the
  first panel it is a survivor panel, which is disclosed.
- Features: the first panel's 70 columns in the same order, not selected again. The 63 candidate columns use the clip
  bounds fixed by the first panel on 2008–2010; after clipping, missing values are filled with the quarter's median, or
  with the first panel's pooled median when the whole quarter is missing. The 7 fixed columns are not clipped.
- Primary label: each quarter, the percentile rank of each of the four components (ties get the average rank); the mean
  of the ranks is split into quartiles, ties of the mean ordered by CERT.
- Secondary label: the first panel's 2008 medians, IQRs and class cuts (fixed values); clipped to [−5, 5], averaged,
  then classed.
- These fixed parameters are all read from the first panel's `build_report.json` (sha256 c4e06620…); none is estimated
  again on the new data.
- Interbank network: the same minimum-density estimate as for the first panel, seed 20260924 plus the quarter's
  position, warm-started from the previous quarter's links.
- Check of the build code: the same code rebuilds the first panel from its raw data (`--window first --no-network`); the
  node files must equal the first panel's byte for byte.

## 4 Sealing

- Label-related summaries (class distribution per quarter, adjacent-quarter same-class share, the class counts of each
  support drawn by the frozen sampler) are written only to `external/fdic_newpanel/sealed/label_report.json`, which is
  not opened before the test.
- The build report and the screen output hold only label-free content: bank counts of the panel steps, fill counts,
  network statistics, file hashes, and the shapes read by the loader.
- The checks after the build look only at the bank count, the rows and columns of each quarter's file, whether the
  features are finite, and the hashes; the `rank_next_quarter` column is not read.
- This work is done by the evaluator alone.

## 5 Relation to the training data

- The second training stage of TabPFN-Bank uses real 2008–2014 of the first panel (registration of the second stage and
  reading 2b). Files 2016–2018 of the new panel (real 2012–2014) overlap the training data in time and serve only as
  historical context at test time; the test labels come only from real 2015–2018 and entered no training or selection.
- BRACE and the other methods have used real 2011–2014 on the first panel; the new panel likewise uses only the labels
  of
  2015–2018, for the test.

## Addendum 1 (2026-09-30T04:30:23Z)

- The pull is complete: 32 pages (one per quarter), 302 MB in total, report dates 2011Q1–2018Q4, no report date outside
  them requested; `raw/manifest.json` has sha256 5795c61a6ea82d1d5eef0c9c5d1cb7ba59e1a1d708f0ecaf93af37a4eba25b20.
- One change to `build.py` after registration: without the network (`--no-network`), the read-back check of the frozen
  loader is skipped, because the loader also reads the edge files. The real build estimates the network and makes this
  check, with the results written separately as in section 4.
- The reproduction check passed: the same code rebuilds the first panel from its raw data (`--window first
  --no-network`); the 56 node files (28 quarters for each of the primary and secondary labels), `cert_map.csv` and
  `quarter_map.csv` equal the first panel's byte for byte, and so do the bank counts of the panel steps and the fill
  counts.
- Final code: `build.py` sha256 c3ebbad8f02d79de8aa8342db3026287d8d893f8050601d59f59f212026c43b9, `pull.py` sha256
  e5d9fbb5217cabf9daa04ee57474d1e44ab657fae79d1e0df24f44310df98b3b.

## Addendum 2 (2026-09-30T06:57:10Z)

The build is complete. Only the label-free checks of section 4 were made; `sealed/label_report.json` has not been
opened, and only its sha256 was checked against the one recorded in the build report.

- Build: finished at 2026-09-30T06:56:08Z with the code finalized in addendum 1 (`build.py` c3ebbad8f02d…,
  `candidates.py` eb6c9eb9d0df…, `min_density.py` 3b18462fafff…). Build report `build_report.json` sha256
  335da783eb6a16e9…, sealed file sha256 f7b35f723dc5cfe8….
- Bank counts of the panel steps: any financials row in 2011Q1–2018Q4, 7,685; a row in every quarter, 5,456; never on
  the thrift form, 4,973; ASSET and LNLSGR positive in every quarter, 4,902; c1–c4 finite in every quarter of
  2012Q1–2018Q4, 4,887. The first panel has 5,657 banks.
- Check script `external/fdic_newpanel/check_label_free.py` (sha256 b21d7320b849cf60…; tried first on the first panel,
  0 failures); result `label_free_check.json` (sha256 bdf22dbc44fe2b40…), 0 failures:
  - 28 node files for each of the primary and secondary labels (files 2016Q1–2022Q4, i.e. real 2012Q1–2018Q4), each with
    4,887 rows and 70 feature columns, all features finite, indices 0–4,886; read without the `rank_next_quarter`
    column;
  - the features and the edge files of the primary and secondary labels are byte-identical; the two differ only in the
    label column;
  - all 114 file hashes recorded in the build report match; the edge files have no self-loops, the weights are positive
    and the indices are in range;
  - for each label the frozen loader reads 27 file quarters and draws 48 episodes (each quarter of files 2019–2022 ×
    support seeds 43–45), feature shape (4887, 70).
- Network: in 27 of the 28 quarters the estimate ran the full 100,000 iterations without converging (26 of 28 for the
  first panel); 8,374–27,309 edges; 3,985–4,258 banks with links per quarter. The new panel's network starts cold in
  2012Q1, so in 2012–2013 it is sparser than the first panel's network for the same real quarter (8,374 edges against
  27,564 in 2012Q1); by 2014Q4 the two are close (21,114 against 21,510). The test target quarters are files 2019–2022
  (real 2015–2018).
- The criterion of the test is registered separately, after the joint reading of 2023 and before the new panel is read.
