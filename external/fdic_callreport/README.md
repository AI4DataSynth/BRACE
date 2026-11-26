# FDIC bank panel (external validation)

A quarterly panel of US banks built from public FDIC Call Report data (BankFind financials API, public domain), in the
file layout of AI4Risk/interbank. It is used only as an external test set.

- Build: `build.py`; build report: `build_report.json`.
- Feature spec: `features_amendment.txt` (candidate list, interbank fields, selection rules). Its tables are rendered
  from `candidates.py`; `pull.py` and `build.py` check its sha256 before they run.

## Source and quarters

- Endpoint `https://api.fdic.gov/banks/financials`, fetched page by page by `pull.py`. Each response is stored in
  `raw/` with its sha256 in `raw/manifest.json`: 32 pages, 247,399 rows, 355,500,170 bytes.
- Real quarters 2007Q1–2014Q4. 2007 is used only for the rolling four-quarter flows.
- File quarter = real quarter + 8 years, so the protocol code runs unchanged: real 2008Q1 is written as file 2016Q1,
  ..., real 2014Q4 as file 2022Q4. The evaluation years 2019–2022 are real 2011–2014. Mapping: `quarter_map.csv`.
- `file(q).rank_next_quarter` is the class at q+1. File 2022Q4 has no next quarter, so its label column is NaN.
- Quarters after 2014Q4 are not used.

## Panel (balanced, survivors only)

| Step | Banks | Removed |
|---|---|---|
| Any row in 2007Q1–2014Q4 | 9,052 | — |
| A row in every quarter | 6,360 | 2,692 |
| Never on the thrift form (FORMTFR = 1) | 5,757 | 603 |
| Total assets > 0 and gross loans > 0 in every quarter | 5,673 | 84 |
| All four label components finite in 2008Q1–2014Q4 | 5,657 | 16 |

- Node index = position in CERT order; the mapping is `cert_map.csv`.
- Banks that failed or were acquired are not in the panel. 2008–2014 saw many US bank failures, so the panel leans
  towards banks that survived. No correction is applied.

## Labels

Four risk components; larger means riskier:

| Component | Definition |
|---|---|
| c1 | −tier 1 leverage ratio (RBC1AAJ) |
| c2 | noncurrent loans / gross loans (NCLNLS / LNLSGR) |
| c3 | rolling four-quarter net charge-offs / four-quarter average gross loans |
| c4 | −rolling four-quarter net income / four-quarter average assets |

Flows come from year-to-date fields: Q1 flow = YTD Q1, Qk flow = YTD Qk − YTD Q(k−1).

- Primary label:
  - each quarter, the percentile rank of each component within the panel (ties get the average rank); the composite
    is the mean of the four ranks; classes are the quartiles of the composite, ties ordered by CERT;
  - 1 = lowest risk, 4 = highest;
  - the classes are equal-sized by construction (1,415 / 1,414 / 1,414 / 1,414 every quarter), so there is no
    class-prior shift.
- Secondary label (reported only):
  - each component is standardised with its pooled 2008 median and IQR, clipped to [−5, 5], and the four are
    averaged; the class cuts are fixed at the pooled 2008 quartiles (−0.250 / 0.025 / 0.380);
  - class sizes move with the credit cycle (prior shift): per quarter, classes 1–4 hold 691–1,650, 833–1,690,
    1,103–1,466 and 947–3,009 banks.
- Share of banks in the same class as in the previous quarter: primary 0.701–0.833, secondary 0.707–0.852. In the
  AI4Risk data 25–54% of banks change class each quarter (same-class share 0.46–0.75).
- The frozen loader and support sampler read every quarter back. With either label, each of the 48 episodes of
  2019–2022 (16 quarters × 3 seeds) draws 100 support banks per class; no quarter is short of a class.

## Features (70 columns)

- The first 7 columns are fixed: c1–c4 (the same values the labels use), log(total assets), log1p(interbank assets),
  log1p(interbank liabilities).
- The other 63 come from the candidate list in `candidates.py` (120 candidates, fixed from the API's variable
  definitions before any data were pulled). The list is walked in order; 84 candidates were visited:
  1. dropped if missing for more than 5% of the panel bank-quarters of real 2008Q1–2010Q4 (3 dropped);
  2. dropped if |Spearman| ≥ 0.95, pooled over 2008Q1–2010Q4, with a column already kept, the 7 fixed columns
     included (18 dropped);
  3. the walk stops at 63 kept.
- Selection reads real 2008–2010 only. Two canary tests check this: shuffling 2011–2014 leaves the selection unchanged,
  and changing 2008–2010 changes it.
- Candidate columns are clipped at their pooled 2008–2010 0.5% / 99.5% quantiles, and missing values are filled with
  the quarter's median. Over all written quarters 1,110 bank-quarter cells are filled; no column is missing for a
  whole quarter.
- Flow features use rolling four-quarter values.
- Since c1–c4 are features, the class that the label rule gives from file(t−1)'s features is exactly persistence. A
  test asserts this, so no separate formula baseline is listed.

## Interbank network (minimum density)

- Interbank assets = CHUS + CHUSFBK + CHNUS + CHNUSFBK + LNDEPAC + FREPO.
- Interbank liabilities = TRNCBO + NTRCOMOT + TRNFC + NTRFC + DEPUSBKF + DEPFBKF + FREPP.
- Only claims on and liabilities to depository institutions are counted; balances at the Federal Reserve are left
  out. The feature spec gives the reason for each field.
- Banks with interbank assets: 5,046 in 2008Q1, falling to 3,706 in 2014Q4. Banks with interbank liabilities:
  3,345–3,698 per quarter.
- Each quarter a directed weighted network is estimated by minimum density (Anand, Craig & von Peter 2015):
  - parameters are the defaults of the R package NetworkRiskMeasures::min_dens: c = 1, λ = 1, α = δ = 1/total,
    θ = 1, remove.prob = 0.01, max.it = 1e5, abs.tol = 1e-3;
  - liabilities are scaled so that their total equals the assets' total;
  - warm start: the previous quarter's links in descending order of their amount, each set to min(previous amount,
    remaining assets of the source, remaining liabilities of the target);
  - seed: `NETWORK_SEED + k` in `build.py`, k the quarter's position in 2007Q1–2014Q4.
- Implementation: `min_density.py`. Only the organisation of the sampling differs from the R code; the draw
  distribution is the same, and the tests compare it with the dense Q matrix.
- The statistics below are reported as they came out; no parameter was tuned.

| Real quarter | Edges | Density | Unallocated | Rows met | Columns met | Jaccard with previous | Converged |
|---|---|---|---|---|---|---|---|
| 2008Q1 | 11,040 | 3.5e-04 | 0.8% | 0.999 | 0.997 | — | no |
| 2008Q2 | 14,463 | 4.5e-04 | 0.4% | 0.998 | 0.998 | 0.30 | no |
| 2008Q3 | 17,099 | 5.3e-04 | 4.5% | 0.999 | 0.996 | 0.34 | no |
| 2008Q4 | 17,030 | 5.3e-04 | 2.0% | 0.998 | 0.998 | 0.36 | no |
| 2009Q1 | 19,061 | 6.0e-04 | 1.1% | 0.998 | 0.999 | 0.25 | no |
| 2009Q2 | 19,193 | 6.0e-04 | 4.2% | 0.998 | 0.994 | 0.32 | no |
| 2009Q3 | 20,619 | 6.4e-04 | 9.4% | 0.995 | 0.999 | 0.33 | no |
| 2009Q4 | 22,450 | 7.0e-04 | 3.7% | 0.999 | 0.992 | 0.33 | no |
| 2010Q1 | 24,834 | 7.8e-04 | 9.5% | 1.000 | 0.995 | 0.37 | no |
| 2010Q2 | 25,920 | 8.1e-04 | 4.9% | 0.999 | 0.997 | 0.41 | no |
| 2010Q3 | 25,865 | 8.1e-04 | 4.8% | 0.997 | 0.999 | 0.41 | no |
| 2010Q4 | 24,801 | 7.8e-04 | 4.3% | 0.998 | 0.997 | 0.38 | no |
| 2011Q1 | 26,338 | 8.2e-04 | 5.8% | 0.998 | 0.998 | 0.40 | no |
| 2011Q2 | 26,671 | 8.3e-04 | 8.5% | 0.999 | 0.993 | 0.46 | no |
| 2011Q3 | 27,781 | 8.7e-04 | 10.2% | 0.999 | 0.988 | 0.45 | no |
| 2011Q4 | 27,079 | 8.5e-04 | 5.6% | 0.999 | 0.987 | 0.44 | no |
| 2012Q1 | 27,564 | 8.6e-04 | 5.3% | 0.999 | 0.994 | 0.42 | no |
| 2012Q2 | 25,103 | 7.8e-04 | 5.3% | 0.997 | 0.994 | 0.41 | no |
| 2012Q3 | 25,839 | 8.1e-04 | 6.5% | 0.999 | 0.995 | 0.45 | no |
| 2012Q4 | 25,988 | 8.1e-04 | 4.2% | 0.996 | 0.999 | 0.40 | no |
| 2013Q1 | 23,547 | 7.4e-04 | 0.8% | 0.994 | 0.999 | 0.33 | no |
| 2013Q2 | 22,100 | 6.9e-04 | 1.1% | 0.997 | 0.996 | 0.30 | no |
| 2013Q3 | 18,519 | 5.8e-04 | 0.0% | 1.000 | 1.000 | 0.28 | yes |
| 2013Q4 | 22,150 | 6.9e-04 | 2.8% | 0.999 | 0.991 | 0.31 | no |
| 2014Q1 | 22,936 | 7.2e-04 | 1.1% | 0.997 | 0.996 | 0.40 | no |
| 2014Q2 | 22,050 | 6.9e-04 | 0.0% | 0.999 | 0.999 | 0.30 | no |
| 2014Q3 | 21,510 | 6.7e-04 | 0.5% | 0.997 | 0.991 | 0.27 | no |
| 2014Q4 | 21,510 | 6.7e-04 | 0.0% | 1.000 | 1.000 | 0.25 | yes |

- Unallocated = 1 − total edge weight / total interbank assets. Rows (columns) met: among banks with positive assets
  (liabilities), the share whose row (column) sum is within 1e-6 of its target.
- Over 99% of banks meet their row sums, so the unallocated amount sits with a few large banks that have both a large
  asset gap and a large liability gap; self-loops are not allowed.
- Out-degree: in 2008Q1 mean 1.95, max 2,861, 10.8% of banks at 0; in 2014Q4 mean 3.80, max 1,722, 34.5% at 0.

## Differences from the AI4Risk data, and limitations

1. The labels are rule-based risk proxies from public data, not agency ratings. The panel tests whether a method still
   holds on another public panel under another labelling rule; it says nothing about predicting Moody's ratings.
2. The primary classes are equal-sized, so there is no class-prior shift, and the MAP-EM prior correction of v4 may
   have less room to act than on AI4Risk. The secondary label keeps the prior shift and is reported only.
3. The label components are features, and the adjacent-quarter same-class share (0.70–0.83) is higher than on AI4Risk
   (0.46–0.75), so the persistence baseline is stronger here.
4. Survivor panel (see Panel).
5. The network is estimated, not observed bilateral exposure:
   - within R's default iteration budget, minimum density converges in only 2 of the 28 quarters; the others leave
     0–10.2% of interbank assets unallocated;
   - 11k–28k edges, a density 0.6–1.5 times that of the AI4Risk data (about 12k edges among 4,548 banks, density
     about 5.8e-4);
   - adjacent-quarter Jaccard 0.25–0.46, below the 0.51–0.61 of the AI4Risk data, so the network changes more from
     quarter to quarter;
   - the network is reported as estimated: no parameter was tuned and the algorithm was not changed.
6. The interbank fields are not pure: the counterparties of federal funds sold and purchased with (reverse) repos
   (FREPO/FREPP) are not all depository institutions.
7. Time shift: file year = real year + 8. Always read by file quarter; the real quarters are in `quarter_map.csv`.
8. Only 2007–2014 is included; later quarters are not used.

## Files and checks

- `datasets/primary/`:
  - `nodes/2016Q1.csv` … `2022Q4.csv`: `index`, the 70 features, `rank_next_quarter`, and `srisk_ratio`,
    `srisk_value` (both empty, kept only to match the original layout);
  - `edges/edge_2016Q1.csv` …: `Sourceid`, `Targetid`, `Weights`.
- `datasets/secondary/`: the same node features and edges; only `rank_next_quarter` holds the secondary label.
- `datasets_SHA256SUMS.txt`: sha256 of the 112 dataset files.
- `build_report.json`: the sha256 of all 114 written files (`files_sha256`: the dataset files, `cert_map.csv` and
  `quarter_map.csv`); the panel steps, label distributions, every selection step, clip bounds and fills, network
  statistics; the frozen-loader read-back; code hashes and package versions.
- `precheck_ports.py` writes `precheck_ports.json`: a read-only check of the file layout the ports assume, on both
  data roots.
- Determinism: a second full build on the same machine reproduces all 114 files bit for bit; the report differs only
  in its time fields.
- `recompute_report.py` does not call `build.py`. From the raw pages and the written files it re-derives the
  following and finds no difference from the report:
  - the five panel steps;
  - per-quarter class counts and adjacent-quarter agreement for both labels;
  - the primary label recomputed from c1–c4, equal to the label column everywhere (0 differences);
  - the network statistics.
- Tests: `test_min_density.py` (8), `test_fdic_pull.py` (9), `test_fdic.py` (rule tests, selection canaries, checks
  of the built data; the canaries need `raw/`, the built-data checks are skipped until `build.py` has run).

## Reproduction

From this directory:

```bash
python pull.py                   # real 2007Q1–2014Q4 only; at most 50 MB per response and 1 GB in total
python build.py                  # writes datasets/, cert_map.csv, quarter_map.csv, build_report.json
python -m unittest test_min_density test_fdic_pull test_fdic -v
python recompute_report.py
python precheck_ports.py
```

Build environment: Windows 11, Python 3.13.5, numpy 2.1.3, pandas 2.2.3, scipy 1.15.3. A full build takes about
57 minutes, about 55 of them for the networks.
