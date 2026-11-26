# FDIC bank panel, second window (external test, real 2015–2018)

A second quarterly panel of US banks from public FDIC Call Report data, built with the first panel's frozen rules
(`../fdic_callreport/`). It is the one-off external test shared by all final methods: the pull and build are registered
in `evaluation/registration_fdic_new_panel.md`, the criterion in `evaluation/registration_fdic_new_panel_test.md`. Its
label summaries were sealed in `sealed/label_report.json` until the test had been scored.

- Code: `pull.py`, `build.py`, `check_label_free.py`; `candidates.py`, `min_density.py` and `features_amendment.txt`
  are the first panel's, unchanged.
- Reports: `build_report.json` (label-free), `label_free_check.json`, `sealed/label_report.json`.

## Source and quarters

- Endpoint `https://api.fdic.gov/banks/financials`, fetched by `pull.py` with the first panel's paging and field list.
  Report dates real 2011Q1–2018Q4 only; the code refuses any other date. 32 pages, 209,684 rows, 301,705,580 bytes; the
  sha256 of each page is in `raw/manifest.json`.
- File quarter = real quarter + 4 years: real 2012Q1 is written as file 2016Q1, ..., real 2018Q4 as file 2022Q4. The
  test years 2019–2022 are real 2015–2018. 2011 only feeds the rolling four-quarter flows. Mapping: `quarter_map.csv`.

## Panel (balanced, survivors only)

| Step | Banks | Removed |
|---|---|---|
| Any row in 2011Q1–2018Q4 | 7,685 | — |
| A row in every quarter | 5,456 | 2,229 |
| Never on the thrift form (FORMTFR = 1) | 4,973 | 483 |
| Total assets > 0 and gross loans > 0 in every quarter | 4,902 | 71 |
| All four label components finite in 2012Q1–2018Q4 | 4,887 | 15 |

Node index = position in CERT order (`cert_map.csv`). As in the first panel, banks that failed or were acquired are not
in the panel.

## Frozen rules

Nothing is estimated on the new data. `build.py` checks the first panel's `build_report.json` by sha256 and reads from
it:

- the 70 feature columns, in the same order (no new selection);
- the clip bounds of the 63 candidate columns (pooled 2008–2010 quantiles of the first panel) and the pooled medians
  used when a column is missing for a whole quarter; otherwise missing values are filled with the quarter's median, as
  before; the 7 fixed columns are not clipped;
- the secondary label's 2008 medians, IQRs and class cuts (−0.250 / 0.025 / 0.380).

The primary label is the first panel's rule (quartiles of the mean within-quarter percentile rank of c1–c4, ties by
CERT). The network uses the same minimum-density estimate and warm start; the seed is `NETWORK_SEED + k` with k the
quarter's position, and the 2012Q1 network starts cold.

Check of the code: `python build.py --window first --no-network` rebuilds the first panel from its raw pages. The 56
node files (28 quarters, both labels), `cert_map.csv` and `quarter_map.csv` came out byte-identical to the first
panel's, and so did the bank counts of the panel steps and the fill counts.

## Labels

- Primary label: in every quarter 1,222 / 1,222 / 1,222 / 1,221 banks in classes 1–4, equal by construction, so there
  is no class-prior shift.
- Secondary label: class sizes move with the credit cycle; per quarter, classes 1–4 hold 903–2,328, 937–1,675,
  627–1,253 and 367–1,952 banks. Class 4 (highest risk) holds 1,952 banks in 2012Q1 and 367 at its lowest.
- Share of banks in the same class as in the previous quarter: primary 0.708–0.816 (real 2012Q3–2018Q4; 0.708–0.786 in
  the test quarters 2015–2018), secondary 0.758–0.834. The first panel has 0.701–0.833 and 0.707–0.852.
- The frozen loader and support sampler read every quarter back. With either label, each of the 48 episodes of files
  2019–2022 (16 quarters × 3 seeds) draws 100 support banks per class and leaves 4,487 query banks; no quarter is short
  of a class.
- The class counts per quarter and the support draws come from `sealed/label_report.json`, opened after the test was
  scored; recounted from the node files, they agree in every quarter. The report has no same-class shares, so these
  were computed from the node files after unsealing.

## Missing values

26,110 bank-quarter cells are filled with the quarter's median. 25,260 of them are in `m_trade_4q` (four-quarter
trading revenue): from real 2017Q1 its source field is null for 2,957–3,306 banks per quarter, so in files
2021Q1–2022Q4 the column holds the quarter's median for about two thirds of the panel. The other columns account for
850 cells, at most 36 per quarter. No column is missing for a whole quarter. The rule is the frozen one and was not
changed for this.

## Interbank network (minimum density)

- Interbank assets and liabilities: the first panel's fields (`../fdic_callreport/README.md`). Banks with interbank
  assets: 2,784–3,518 per quarter (3,518 in 2012Q1); with interbank liabilities: 2,829–3,110.
- Each quarter is estimated as for the first panel: the defaults of NetworkRiskMeasures::min_dens, liabilities scaled
  to the assets' total, warm start from the previous quarter's links. The 2012Q1 network starts cold.

| Real quarter | Edges | Density | Unallocated | Rows met | Columns met | Jaccard with previous | Converged |
|---|---|---|---|---|---|---|---|
| 2012Q1 | 8,374 | 3.5e-04 | 4.7% | 0.998 | 0.998 | — | no |
| 2012Q2 | 11,138 | 4.7e-04 | 2.0% | 0.998 | 0.998 | 0.45 | no |
| 2012Q3 | 14,036 | 5.9e-04 | 3.7% | 0.999 | 0.997 | 0.44 | no |
| 2012Q4 | 15,978 | 6.7e-04 | 2.4% | 0.998 | 0.998 | 0.39 | no |
| 2013Q1 | 16,990 | 7.1e-04 | 0.6% | 0.997 | 0.998 | 0.32 | no |
| 2013Q2 | 17,658 | 7.4e-04 | 1.6% | 0.998 | 0.997 | 0.35 | no |
| 2013Q3 | 15,038 | 6.3e-04 | 0.0% | 1.000 | 1.000 | 0.29 | yes |
| 2013Q4 | 19,483 | 8.2e-04 | 1.1% | 0.999 | 0.993 | 0.29 | no |
| 2014Q1 | 19,702 | 8.3e-04 | 0.4% | 0.998 | 0.995 | 0.37 | no |
| 2014Q2 | 19,394 | 8.1e-04 | 0.0% | 0.998 | 0.999 | 0.28 | no |
| 2014Q3 | 19,169 | 8.0e-04 | 1.3% | 0.999 | 0.991 | 0.28 | no |
| 2014Q4 | 21,114 | 8.8e-04 | 0.1% | 0.998 | 0.994 | 0.29 | no |
| 2015Q1 | 23,421 | 9.8e-04 | 0.0% | 0.998 | 0.997 | 0.38 | no |
| 2015Q2 | 22,393 | 9.4e-04 | 1.2% | 0.997 | 0.992 | 0.32 | no |
| 2015Q3 | 23,600 | 9.9e-04 | 0.8% | 0.997 | 0.993 | 0.37 | no |
| 2015Q4 | 24,502 | 1.0e-03 | 1.0% | 0.997 | 0.995 | 0.37 | no |
| 2016Q1 | 24,788 | 1.0e-03 | 1.5% | 0.999 | 0.986 | 0.38 | no |
| 2016Q2 | 26,719 | 1.1e-03 | 3.2% | 0.997 | 0.997 | 0.46 | no |
| 2016Q3 | 27,309 | 1.1e-03 | 2.1% | 0.999 | 0.993 | 0.43 | no |
| 2016Q4 | 25,741 | 1.1e-03 | 2.6% | 0.999 | 0.975 | 0.37 | no |
| 2017Q1 | 22,231 | 9.3e-04 | 0.0% | 0.998 | 0.998 | 0.29 | no |
| 2017Q2 | 21,835 | 9.1e-04 | 0.7% | 0.998 | 0.996 | 0.31 | no |
| 2017Q3 | 21,774 | 9.1e-04 | 0.1% | 0.997 | 0.995 | 0.40 | no |
| 2017Q4 | 23,147 | 9.7e-04 | 0.5% | 0.998 | 0.994 | 0.37 | no |
| 2018Q1 | 21,497 | 9.0e-04 | 2.9% | 0.998 | 0.994 | 0.35 | no |
| 2018Q2 | 21,059 | 8.8e-04 | 1.1% | 0.995 | 0.998 | 0.39 | no |
| 2018Q3 | 21,321 | 8.9e-04 | 0.8% | 0.997 | 0.997 | 0.41 | no |
| 2018Q4 | 22,738 | 9.5e-04 | 6.7% | 0.999 | 0.992 | 0.40 | no |

- Unallocated = 1 − total edge weight / total interbank assets, recomputed from the edge files and the interbank
  columns of the node files; it equals the deficit recorded in `build_report.json` in every quarter. Rows (columns)
  met: among banks with positive assets (liabilities), the share whose row (column) sum is within 1e-6 of its target.
- The estimate converges in 1 of the 28 quarters (2013Q3) within the iteration budget; the others leave 0.0–6.7% of
  interbank assets unallocated.
- Out-degree: in 2012Q1 mean 1.71, max 2,772, 28.0% of banks at 0; in 2018Q4 mean 4.65, max 2,859, 40.7% at 0.
- Because of the cold start, 2012–2013 are sparser than the first panel's networks for the same real quarters
  (8,374 edges against 27,564 in 2012Q1, 16,990 against 23,547 in 2013Q1); by 2014Q4 the two are close (21,114
  against 21,510). The test reads files 2019–2022 (real 2015–2018).

## Differences from the first panel, and limitations

1. Same construction and the same limitations as the first panel: rule-based labels from public data, survivors only,
   an estimated network, and interbank fields that include repos.
2. Files 2016–2018 (real 2012–2014) cover the same real quarters as the first panel's files 2020–2022, which the
   second training stage of TabPFN-Bank used. On this panel they serve only as context; every test label is real
   2015–2018.
3. Time shift: file year = real year + 4 (the first panel uses + 8). Always read by file quarter.
4. The test reads file quarters 2019Q1–2022Q4; each target quarter reads files only up to the previous quarter.

## Files and checks

- `datasets/` is not included; `pull.py` and `build.py` rebuild it. The layout is the first panel's
  (`datasets/primary/nodes/2016Q1.csv` ... `2022Q4.csv`, `edges/edge_2016Q1.csv` ...; `datasets/secondary/` differs
  only in `rank_next_quarter`).
- `build_report.json`: sha256 of all 114 written files (`files_sha256`), panel steps, clip bounds and fills, network
  statistics, the frozen-loader read-back, code hashes and package versions, and the sha256 of the sealed label
  report (f7b35f72…). It holds no label statistic.
- `check_label_free.py` writes `label_free_check.json` without reading the label column: 4,887 rows and 70 finite
  feature columns in each of the 56 node files, primary and secondary features and edges byte-identical, all 114
  hashes, edge-file sanity, and the frozen loader's read-back (27 file quarters, 48 episodes per label). 0 failures.
- `sealed/label_report.json`: the label summaries (class counts per quarter for both labels, and the per-class counts
  of each support drawn by the frozen sampler), written by `build.py` and opened only after the test was scored.

## Reproduction

From this directory:

```bash
python pull.py                   # real 2011Q1–2018Q4 only; at most 50 MB per response and 1 GB in total
python build.py                  # writes datasets/, cert_map.csv, quarter_map.csv, build_report.json, sealed/
python check_label_free.py
python build.py --window first --no-network --out <dir>   # the check against the first panel; needs its raw
                                                          # pages (../fdic_callreport/pull.py)
```

Build environment: Windows 11, Python 3.13.5, numpy 2.1.3, pandas 2.2.3, scipy 1.15.3. A full build took 146
minutes, 142 of them for the networks.
