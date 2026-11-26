# Public graph anomaly detection

The data, split, training and evaluation functions implement the supervised ConsisGAD protocol at revision
`36811c5`. The six primary architectures use official DGL layers. All features retain their source scale.

Create fixed splits with `python -m experiments.gad.data --data-dir DATA --split-dir SPLITS --datasets amazon yelp`.
The saved indices preserve the order returned by the two stratified splits. The training seed does not change them.
The T datasets require the source DGL graph files and a staging manifest; T-Finance node 27028 is assigned class 0
after recording the original label row. Zero indegree triggers self loops only for a T dataset.

Run `python -m experiments.gad.train --root ROOT --data-dir DATA --split-dir SPLITS --output-dir RUNS
--dataset amazon --model GCN --seed 0`. Paths may be absolute or relative to ROOT. The default is 100 epochs with
128 updates per epoch; `--epochs 2` produces explicitly labeled smoke artifacts.

An external model factory supplied as `--model-factory module:function` receives `(dataset, graph, input_dim)`
and returns a model accepting `forward(blocks)`, with two-class log softmax output. Each block carries its source
features. Validation and test predictions use the saved index order and the protocol batch size. This batching
is part of GraphConv normalization and must be retained when adding a model.

Each completed run contains `record.json`, `pred_best.npz` and `done`. The prediction archive contains node IDs,
labels and float32 probabilities for validation and test. Metrics are proportions in records. `recompute` checks
the predictions against the saved splits and independently calculates all metrics with scikit-learn.

Generate tables using `python -m experiments.gad.summary --records RUNS --output NEW_OUTPUT --datasets amazon yelp`.
Formal summaries require seeds 0 through 4 for every selected primary group. Add `--partial` only for descriptive
smoke or incomplete reports. The ConsisGAD backbone control is listed separately. Summary values are percentages,
with population standard deviations. Existing summaries are never overwritten.

Build the four-dataset baseline and BRACE tables with `python -m experiments.gad.tables --g1 G1_RUNS
--g2 G2_RUNS --brace BRACE_RUNS --output NEW_OUTPUT`. The output contains `summary.json` and `README.md`,
including per-seed values, record paths and published comparisons. Formal tables require seeds 0 through 4
for every row, including the separate backbone control and v1 appendix. Before G2 is collected, omit `--g2`
and add `--partial`; incomplete cells are explicitly listed. The output directory must not already exist.
