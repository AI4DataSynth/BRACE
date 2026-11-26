# GAD results

The supervised ConsisGAD protocol (revision `36811c5`) uses one fixed stratified split (`random_state=2`) across seeds 0–4. Training fractions are Amazon: 1%, YelpChi: 1%, T-Finance: 1%, T-Social: 0.01%; Amazon uses the eligible nodes from index 3305 onward. Of the remaining nodes, 67% form the test set and the rest form the validation set. All reported metrics are evaluated on the test set; the Macro-F1 threshold is selected on validation data. Values are percentages, reported as mean ± population standard deviation (ddof=0).

Status: complete.

## Main results

### AUROC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| MLP | 91.36 ± 0.87 | 72.36 ± 0.20 | 92.24 ± 0.32 | 66.52 ± 1.05 |
| GCN | 87.03 ± 0.80 | 54.83 ± 0.77 | 88.70 ± 0.45 | 82.66 ± 0.68 |
| GraphSAGE | 90.68 ± 0.74 | 73.25 ± 0.24 | 90.49 ± 0.73 | 71.69 ± 0.72 |
| GAT | 79.53 ± 7.58 | 69.97 ± 0.74 | 72.42 ± 11.94 | 72.35 ± 4.80 |
| GIN | 84.26 ± 0.37 | 58.04 ± 0.70 | 81.72 ± 0.26 | 77.80 ± 2.34 |
| GATv2 | 83.49 ± 4.24 | 73.16 ± 0.67 | 88.05 ± 3.66 | 73.44 ± 3.92 |
| BRACE | 96.28 ± 0.10 | 85.56 ± 0.83 | 95.51 ± 0.08 | 94.16 ± 0.04 |

### AUPRC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| MLP | 77.46 ± 2.02 | 31.81 ± 0.38 | 58.70 ± 1.88 | 6.12 ± 0.41 |
| GCN | 46.06 ± 2.21 | 17.14 ± 0.60 | 53.24 ± 5.05 | 21.38 ± 0.65 |
| GraphSAGE | 75.27 ± 1.84 | 34.07 ± 0.57 | 56.19 ± 4.17 | 9.20 ± 0.69 |
| GAT | 43.68 ± 14.48 | 28.43 ± 1.01 | 21.00 ± 17.36 | 11.07 ± 1.64 |
| GIN | 45.53 ± 2.20 | 18.94 ± 0.62 | 35.76 ± 4.07 | 12.11 ± 2.46 |
| GATv2 | 52.04 ± 17.08 | 32.34 ± 1.20 | 45.84 ± 13.36 | 13.47 ± 3.79 |
| BRACE | 87.19 ± 0.29 | 54.86 ± 1.79 | 82.59 ± 0.35 | 50.15 ± 0.40 |

### Macro-F1

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| MLP | 87.05 ± 0.86 | 61.69 ± 0.12 | 83.62 ± 0.78 | 53.78 ± 0.56 |
| GCN | 73.47 ± 1.61 | 42.45 ± 11.33 | 77.70 ± 1.60 | 62.91 ± 2.11 |
| GraphSAGE | 84.98 ± 0.58 | 63.07 ± 0.27 | 79.78 ± 0.74 | 56.77 ± 1.09 |
| GAT | 65.46 ± 10.60 | 60.95 ± 0.67 | 61.71 ± 12.00 | 59.58 ± 1.95 |
| GIN | 69.79 ± 2.44 | 53.78 ± 0.39 | 74.37 ± 1.16 | 57.68 ± 3.64 |
| GATv2 | 73.77 ± 7.72 | 62.30 ± 0.59 | 77.30 ± 5.06 | 61.64 ± 2.83 |
| BRACE | 90.93 ± 0.67 | 72.32 ± 0.72 | 88.03 ± 0.39 | 77.76 ± 0.14 |

## ConsisGAD(GNN) backbone control

### AUROC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| ConsisGAD(GNN) | 90.90 ± 0.29 | 81.26 ± 0.42 | 95.48 ± 0.27 | 94.61 ± 0.25 |

### AUPRC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| ConsisGAD(GNN) | 77.21 ± 0.95 | 44.58 ± 0.46 | 85.94 ± 0.76 | 50.16 ± 1.02 |

### Macro-F1

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| ConsisGAD(GNN) | 87.14 ± 0.64 | 68.30 ± 0.39 | 89.75 ± 1.09 | 77.95 ± 0.26 |

## Comparison with published results

[ConsisGAD, Tables 1 and 2](https://proceedings.iclr.cc/paper_files/paper/2024/file/80eecea10dc05e23db2f90c9d4567153-Paper-Conference.pdf).

| Dataset | Method | Metric | Ours | Published | Delta (pp) | Tolerance (pp) |
|---|---|---|---:|---:|---:|---:|
| Amazon | MLP | AUROC | 91.36 ± 0.87 | 92.39 ± 0.72 | -1.03 | 1.73 |
| Amazon | MLP | AUPRC | 77.46 ± 2.02 | 79.37 ± 1.83 | -1.91 | 4.04 |
| Amazon | MLP | Macro-F1 | 87.05 ± 0.86 | 87.53 ± 1.61 | -0.48 | 3.22 |
| YelpChi | MLP | AUROC | 72.36 ± 0.20 | 72.18 ± 0.39 | +0.18 | 1.00 |
| YelpChi | MLP | AUPRC | 31.81 ± 0.38 | 31.09 ± 0.52 | +0.72 | 1.04 |
| YelpChi | MLP | Macro-F1 | 61.69 ± 0.12 | 61.61 ± 0.33 | +0.08 | 1.00 |
| T-Finance | MLP | AUROC | 92.24 ± 0.32 | 92.17 ± 0.64 | +0.07 | 1.28 |
| T-Finance | MLP | AUPRC | 58.70 ± 1.88 | 52.79 ± 5.41 | +5.91 | 10.82 |
| T-Finance | MLP | Macro-F1 | 83.62 ± 0.78 | 82.33 ± 0.54 | +1.29 | 1.55 |
| T-Social | MLP | AUROC | 66.52 ± 1.05 | 66.95 ± 0.71 | -0.43 | 2.10 |
| T-Social | MLP | AUPRC | 6.12 ± 0.41 | 6.00 ± 0.33 | +0.12 | 1.00 |
| T-Social | MLP | Macro-F1 | 53.78 ± 0.56 | 54.09 ± 0.61 | -0.31 | 1.22 |
| Amazon | GCN | AUROC | 87.03 ± 0.80 | 87.34 ± 0.59 | -0.31 | 1.60 |
| Amazon | GCN | AUPRC | 46.06 ± 2.21 | 48.06 ± 2.73 | -2.00 | 5.46 |
| Amazon | GCN | Macro-F1 | 73.47 ± 1.61 | 70.94 ± 2.43 | +2.53 | 4.86 |
| YelpChi | GCN | AUROC | 54.83 ± 0.77 | 54.65 ± 0.53 | +0.18 | 1.54 |
| YelpChi | GCN | AUPRC | 17.14 ± 0.60 | 17.07 ± 0.44 | +0.07 | 1.20 |
| YelpChi | GCN | Macro-F1 | 42.45 ± 11.33 | 35.59 ± 10.27 | +6.86 | 22.65 |
| T-Finance | GCN | AUROC | 88.70 ± 0.45 | 89.29 ± 0.19 | -0.59 | 1.00 |
| T-Finance | GCN | AUPRC | 53.24 ± 5.05 | 53.94 ± 3.22 | -0.70 | 10.09 |
| T-Finance | GCN | Macro-F1 | 77.70 ± 1.60 | 77.16 ± 1.20 | +0.54 | 3.20 |
| T-Social | GCN | AUROC | 82.66 ± 0.68 | 83.30 ± 1.60 | -0.64 | 3.20 |
| T-Social | GCN | AUPRC | 21.38 ± 0.65 | 23.79 ± 2.43 | -2.41 | 4.86 |
| T-Social | GCN | Macro-F1 | 62.91 ± 2.11 | 65.16 ± 0.92 | -2.25 | 4.22 |
| Amazon | GraphSAGE | AUROC | 90.68 ± 0.74 | 90.12 ± 0.48 | +0.56 | 1.47 |
| Amazon | GraphSAGE | AUPRC | 75.27 ± 1.84 | 73.17 ± 4.65 | +2.10 | 9.30 |
| Amazon | GraphSAGE | Macro-F1 | 84.98 ± 0.58 | 84.25 ± 2.26 | +0.73 | 4.52 |
| YelpChi | GraphSAGE | AUROC | 73.25 ± 0.24 | 73.70 ± 0.52 | -0.45 | 1.04 |
| YelpChi | GraphSAGE | AUPRC | 34.07 ± 0.57 | 34.57 ± 0.78 | -0.50 | 1.56 |
| YelpChi | GraphSAGE | Macro-F1 | 63.07 ± 0.27 | 63.33 ± 0.51 | -0.26 | 1.02 |
| T-Finance | GraphSAGE | AUROC | 90.49 ± 0.73 | 89.42 ± 1.36 | +1.07 | 2.72 |
| T-Finance | GraphSAGE | AUPRC | 56.19 ± 4.17 | 49.08 ± 6.34 | +7.11 | 12.68 |
| T-Finance | GraphSAGE | Macro-F1 | 79.78 ± 0.74 | 77.62 ± 1.87 | +2.16 | 3.74 |
| T-Social | GraphSAGE | AUROC | 71.69 ± 0.72 | 71.45 ± 2.24 | +0.24 | 4.48 |
| T-Social | GraphSAGE | AUPRC | 9.20 ± 0.69 | 8.73 ± 0.91 | +0.47 | 1.82 |
| T-Social | GraphSAGE | Macro-F1 | 56.77 ± 1.09 | 56.47 ± 0.64 | +0.30 | 2.18 |
| Amazon | GAT | AUROC | 79.53 ± 7.58 | 80.74 ± 3.64 | -1.21 | 15.15 |
| Amazon | GAT | AUPRC | 43.68 ± 14.48 | 45.46 ± 11.09 | -1.78 | 28.97 |
| Amazon | GAT | Macro-F1 | 65.46 ± 10.60 | 63.45 ± 12.82 | +2.01 | 25.64 |
| YelpChi | GAT | AUROC | 69.97 ± 0.74 | 70.14 ± 1.91 | -0.17 | 3.82 |
| YelpChi | GAT | AUPRC | 28.43 ± 1.01 | 28.90 ± 1.98 | -0.47 | 3.96 |
| YelpChi | GAT | Macro-F1 | 60.95 ± 0.67 | 61.22 ± 1.32 | -0.27 | 2.64 |
| T-Finance | GAT | AUROC | 72.42 ± 11.94 | 87.40 ± 4.41 | -14.98 | 23.87 |
| T-Finance | GAT | AUPRC | 21.00 ± 17.36 | 45.60 ± 14.62 | -24.60 | 34.73 |
| T-Finance | GAT | Macro-F1 | 61.71 ± 12.00 | 75.49 ± 5.63 | -13.78 | 24.00 |
| T-Social | GAT | AUROC | 72.35 ± 4.80 | 73.46 ± 3.32 | -1.11 | 9.60 |
| T-Social | GAT | AUPRC | 11.07 ± 1.64 | 13.47 ± 2.83 | -2.40 | 5.66 |
| T-Social | GAT | Macro-F1 | 59.58 ± 1.95 | 61.98 ± 2.06 | -2.40 | 4.12 |
| Amazon | GIN | AUROC | 84.26 ± 0.37 | 84.35 ± 0.75 | -0.09 | 1.50 |
| Amazon | GIN | AUPRC | 45.53 ± 2.20† | 39.96 ± 2.00 | +5.57 | 4.40 |
| Amazon | GIN | Macro-F1 | 69.79 ± 2.44 | 71.20 ± 1.37 | -1.41 | 4.89 |
| YelpChi | GIN | AUROC | 58.04 ± 0.70 | 56.98 ± 0.82 | +1.06 | 1.64 |
| YelpChi | GIN | AUPRC | 18.94 ± 0.62 | 18.34 ± 0.64 | +0.60 | 1.28 |
| YelpChi | GIN | Macro-F1 | 53.78 ± 0.39 | 53.58 ± 0.41 | +0.20 | 1.00 |
| T-Finance | GIN | AUROC | 81.72 ± 0.26 | 81.29 ± 1.66 | +0.43 | 3.32 |
| T-Finance | GIN | AUPRC | 35.76 ± 4.07† | 21.66 ± 3.98 | +14.10 | 8.14 |
| T-Finance | GIN | Macro-F1 | 74.37 ± 1.16† | 65.38 ± 3.05 | +8.99 | 6.10 |
| T-Social | GIN | AUROC | 77.80 ± 2.34 | 78.70 ± 2.19 | -0.90 | 4.69 |
| T-Social | GIN | AUPRC | 12.11 ± 2.46 | 16.24 ± 5.53 | -4.13 | 11.06 |
| T-Social | GIN | Macro-F1 | 57.68 ± 3.64 | 61.62 ± 5.93 | -3.94 | 11.86 |
| Amazon | GATv2 | AUROC | 83.49 ± 4.24 | 85.39 ± 3.19 | -1.90 | 8.49 |
| Amazon | GATv2 | AUPRC | 52.04 ± 17.08 | 62.74 ± 15.12 | -10.70 | 34.17 |
| Amazon | GATv2 | Macro-F1 | 73.77 ± 7.72 | 76.20 ± 13.69 | -2.43 | 27.38 |
| YelpChi | GATv2 | AUROC | 73.16 ± 0.67 | 72.83 ± 0.75 | +0.33 | 1.50 |
| YelpChi | GATv2 | AUPRC | 32.34 ± 1.20 | 31.87 ± 1.47 | +0.47 | 2.94 |
| YelpChi | GATv2 | Macro-F1 | 62.30 ± 0.59 | 62.23 ± 0.56 | +0.07 | 1.17 |
| T-Finance | GATv2 | AUROC | 88.05 ± 3.66 | 73.25 ± 10.00 | +14.80 | 20.00 |
| T-Finance | GATv2 | AUPRC | 45.84 ± 13.36 | 18.70 ± 15.26 | +27.14 | 30.52 |
| T-Finance | GATv2 | Macro-F1 | 77.30 ± 5.06 | 63.16 ± 9.02 | +14.14 | 18.04 |
| T-Social | GATv2 | AUROC | 73.44 ± 3.92 | 79.89 ± 4.80 | -6.45 | 9.60 |
| T-Social | GATv2 | AUPRC | 13.47 ± 3.79 | 16.74 ± 2.10 | -3.27 | 7.59 |
| T-Social | GATv2 | Macro-F1 | 61.64 ± 2.83 | 62.99 ± 1.34 | -1.35 | 5.65 |
| Amazon | ConsisGAD(GNN) | AUROC | 90.90 ± 0.29 | 92.01 ± 0.71 | -1.11 | 1.42 |
| Amazon | ConsisGAD(GNN) | AUPRC | 77.21 ± 0.95 | 78.49 ± 0.40 | -1.28 | 1.89 |
| Amazon | ConsisGAD(GNN) | Macro-F1 | 87.14 ± 0.64† | 85.53 ± 0.51 | +1.61 | 1.28 |
| YelpChi | ConsisGAD(GNN) | AUROC | 81.26 ± 0.42 | 80.95 ± 0.36 | +0.31 | 1.00 |
| YelpChi | ConsisGAD(GNN) | AUPRC | 44.58 ± 0.46† | 43.25 ± 0.31 | +1.33 | 1.00 |
| YelpChi | ConsisGAD(GNN) | Macro-F1 | 68.30 ± 0.39 | 67.62 ± 0.31 | +0.68 | 1.00 |
| T-Finance | ConsisGAD(GNN) | AUROC | 95.48 ± 0.27 | 94.72 ± 0.11 | +0.76 | 1.00 |
| T-Finance | ConsisGAD(GNN) | AUPRC | 85.94 ± 0.76† | 83.92 ± 0.15 | +2.02 | 1.51 |
| T-Finance | ConsisGAD(GNN) | Macro-F1 | 89.75 ± 1.09 | 89.73 ± 0.38 | +0.02 | 2.17 |
| T-Social | ConsisGAD(GNN) | AUROC | 94.61 ± 0.25† | 93.54 ± 0.35 | +1.07 | 1.00 |
| T-Social | ConsisGAD(GNN) | AUPRC | 50.16 ± 1.02† | 53.40 ± 1.28 | -3.24 | 2.56 |
| T-Social | ConsisGAD(GNN) | Macro-F1 | 77.95 ± 0.26 | 76.45 ± 1.06 | +1.50 | 2.12 |

† Absolute difference exceeds max(2 × published SD, 2 × reproduced SD, 1 percentage point).

## BRACE ablations

### AUROC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE, ego view only | 96.28 ± 0.11 | 77.45 ± 0.93 | 93.98 ± 0.18 | 69.18 ± 0.33 |
| TabPFN, ego view | 96.22 ± 0.15 | 78.54 ± 0.80 | 93.60 ± 0.15 | 67.06 ± 1.66 |
| TabPFN, graph view | 95.40 ± 0.14 | 86.18 ± 0.76 | 94.33 ± 0.20 | 94.62 ± 0.04 |

### AUPRC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE, ego view only | 87.21 ± 0.27 | 40.09 ± 1.57 | 76.18 ± 0.73 | 7.50 ± 0.16 |
| TabPFN, ego view | 87.48 ± 0.27 | 42.67 ± 1.47 | 76.09 ± 0.71 | 7.39 ± 0.26 |
| TabPFN, graph view | 82.12 ± 0.86 | 56.25 ± 1.50 | 79.66 ± 0.70 | 51.92 ± 0.58 |

### Macro-F1

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE, ego view only | 90.97 ± 0.61 | 65.65 ± 1.00 | 85.21 ± 0.50 | 56.26 ± 0.12 |
| TabPFN, ego view | 91.70 ± 0.33 | 67.14 ± 0.70 | 85.26 ± 0.51 | 56.25 ± 0.10 |
| TabPFN, graph view | 84.51 ± 0.67 | 71.98 ± 0.59 | 87.37 ± 0.28 | 77.79 ± 0.18 |

## Appendix: pre-registered BRACE v1

### AUROC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE v1 (pre-registered) | 84.49 ± 2.08 | 80.50 ± 0.49 | 93.43 ± 0.27 | 93.25 ± 0.05 |
| BRACE v1, ego view only | 84.49 ± 2.08 | 73.65 ± 0.10 | 92.78 ± 0.19 | 67.11 ± 0.00 |

### AUPRC

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE v1 (pre-registered) | 47.86 ± 7.59 | 45.95 ± 0.66 | 79.83 ± 0.72 | 44.72 ± 0.72 |
| BRACE v1, ego view only | 47.86 ± 7.59 | 34.62 ± 0.22 | 75.78 ± 0.72 | 6.39 ± 0.00 |

### Macro-F1

| Method | Amazon | YelpChi | T-Finance | T-Social |
|---|---:|---:|---:|---:|
| BRACE v1 (pre-registered) | 75.62 ± 1.13 | 68.40 ± 0.33 | 87.56 ± 0.28 | 75.91 ± 0.34 |
| BRACE v1, ego view only | 75.62 ± 1.13 | 62.76 ± 0.14 | 85.59 ± 0.46 | 54.08 ± 0.28 |

## Notes

- BRACE v2 was fixed after inspecting v1 results on Amazon and YelpChi, so it is a post hoc revision on those datasets. It is a prospective test on T-Finance and T-Social: its design was fixed before any BRACE run on either T dataset.
- In v2, mixture weights use training OOF and validation predictions, each half class-balanced; BCTS uses training OOF predictions only. Baselines select the best epoch by validation AUROC, and all rows select thresholds on validation data.
- TabPFN inference uses float32, which differs from the frozen BRACE default precision.
- T-Social prediction files remain on the servers; their sizes and SHA256 digests are retained in summary.json under prediction_manifests.
- Baseline rows come from `results/raw/runs/gad_formal_g1_20261029T141501Z` and `results/raw/runs/gad_formal_g2_20261029T153105Z`.
- BRACE, its ablations and the v1 appendix rows come from `results/raw/runs/brace_b2_20261029T170051Z`.

