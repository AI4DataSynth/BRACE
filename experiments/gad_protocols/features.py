"""Incoming graph views and fold-safe neighbour label summaries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse


def relations_from_graph(graph):
    """Read edge IDs only; graph labels are never accessed."""
    result = []
    for relation in graph.canonical_etypes:
        source, target = graph.edges(etype=relation, order="eid")
        result.append(("::".join(relation), source.numpy(), target.numpy()))
    return result


def incoming_adjacency(node_count, source, target):
    """CSR rows are receiving nodes; repeated non-self edges retain multiplicity."""
    source, target = np.asarray(source), np.asarray(target)
    if source.shape != target.shape or source.ndim != 1:
        raise ValueError("Edge arrays must be equally sized vectors")
    if len(source) and (min(source.min(), target.min()) < 0
                        or max(source.max(), target.max()) >= node_count):
        raise ValueError("Edge ID outside node range")
    keep = source != target
    return sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.float64),
                              (target[keep], source[keep])), shape=(node_count, node_count))


def _matrix(node_count, relation):
    if sparse.issparse(relation[1]):
        matrix = relation[1].tocsr(copy=False)
        if matrix.shape != (node_count, node_count):
            raise ValueError("Relation shape differs from node count")
        if np.any(matrix.diagonal() != 0):
            matrix = matrix.copy()
            matrix.setdiag(0)
            matrix.eliminate_zeros()
        return matrix
    return incoming_adjacency(node_count, relation[1], relation[2])


def _allocate(shape, output_dir, name):
    if output_dir is None:
        return np.empty(shape, dtype=np.float32)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npy"
    if path.exists():
        raise FileExistsError(f"Refusing to replace view {name}")
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def _maximum(matrix, features, edge_block=1 << 20):
    """Segmented maxima with bounded gathers, including negative features."""
    output = np.zeros_like(features, dtype=np.float64)
    row = 0
    while row < matrix.shape[0]:
        edge_start = int(matrix.indptr[row])
        end = int(np.searchsorted(matrix.indptr, edge_start + edge_block, side="right") - 1)
        end = min(matrix.shape[0], max(row + 1, end))
        starts, stops = matrix.indptr[row:end], matrix.indptr[row + 1:end + 1]
        nonempty = np.flatnonzero(stops > starts)
        if len(nonempty):
            values = features[matrix.indices[edge_start:int(matrix.indptr[end])]]
            output[row + nonempty] = np.maximum.reduceat(values, starts[nonempty] - edge_start, axis=0)
        row = end
    return output


def build_views(ego, relations, output_dir=None):
    """Build v2 graph and enhanced graph+ without accessing labels.

    graph columns are ego, all relation means, then relation log in-degrees.
    graph+ appends all relation maxima, population standard deviations,
    ego-minus-mean differences, and a two-hop mean. Two-hop aggregation applies
    the incoming mean twice on the simple directed union of all relations;
    repeated edges across or within relations count once in this union.
    All self-loops are removed. Empty neighbourhood aggregates are zero.
    """
    ego = np.asarray(ego, dtype=np.float32)
    if ego.ndim != 2 or not np.isfinite(ego).all():
        raise ValueError("Features must be a finite node-by-feature matrix")
    node_count, width = ego.shape
    relations = list(relations.items()) if hasattr(relations, "items") else list(relations)
    if not relations:
        raise ValueError("At least one relation is required")
    count = len(relations)
    graph_width = width * (count + 1) + count
    graph = _allocate((node_count, graph_width), output_dir, "graph")
    enhanced = _allocate((node_count, graph_width + width * (3 * count + 1)), output_dir, "graph_plus")
    ego_output = _allocate(ego.shape, output_dir, "ego")
    ego_output[:] = ego
    graph[:, :width] = ego
    union = None
    values = ego.astype(np.float64)
    metadata = []
    for index, relation in enumerate(relations):
        matrix = _matrix(node_count, relation)
        degrees = np.asarray(matrix.sum(axis=1, dtype=np.float64)).reshape(-1)
        divisor = np.maximum(degrees, 1)[:, None]
        means = np.asarray(matrix @ values) / divisor
        graph[:, width * (index + 1):width * (index + 2)] = means
        graph[:, width * (count + 1) + index] = np.log1p(degrees)
        start = graph_width + index * width
        enhanced[:, start:start + width] = _maximum(matrix, ego)
        start += count * width
        variances = np.asarray(matrix @ np.square(values)) / divisor - np.square(means)
        enhanced[:, start:start + width] = np.sqrt(np.maximum(variances, 0))
        start += count * width
        enhanced[:, start:start + width] = values - means
        simple = matrix.copy()
        simple.data[:] = 1
        union = simple if union is None else union.maximum(simple)
        metadata.append({"name": relation[0], "edges_without_self_loops": int(degrees.sum()),
                         "zero_indegree": int((degrees == 0).sum())})
    enhanced[:, :graph_width] = graph
    divisor = np.maximum(np.asarray(union.sum(axis=1, dtype=np.float64)).reshape(-1), 1)[:, None]
    first = np.asarray(union @ values) / divisor
    enhanced[:, -width:] = np.asarray(union @ first) / divisor
    for array in (ego_output, graph, enhanced):
        if isinstance(array, np.memmap):
            array.flush()
    return {"ego": ego_output, "graph": graph, "graph+": enhanced,
            "metadata": {"relations": metadata, "self_loops_included": False,
                         "two_hop": "incoming_mean_twice_on_simple_relation_union",
                         "empty_aggregate": 0.0, "std_ddof": 0}}


def label_features(node_count, relations, labels, available_ids, query_ids=None):
    """Use only available labels; held-out and hidden labels cannot contribute.

    Every self edge is removed, so a labelled node never uses its own label.
    The caller supplies all fit IDs for final fitting/prediction and only the
    other folds' fit IDs for an OOF fit/prediction. Rows not in available_ids
    are never indexed in labels, including validation/calibration/test rows.
    Columns alternate anomaly proportion and log1p labelled-neighbour count.
    """
    available_ids = np.asarray(available_ids, dtype=np.int64)
    if available_ids.ndim != 1 or len(np.unique(available_ids)) != len(available_ids):
        raise ValueError("Available IDs must be a unique vector")
    if len(available_ids) and (available_ids.min() < 0 or available_ids.max() >= node_count):
        raise ValueError("Available label ID outside node range")
    visible = np.asarray(labels)[available_ids]
    if not np.isin(visible, [0, 1]).all():
        raise ValueError("Only observed binary labels may construct label features")
    known = np.zeros(node_count, dtype=np.float64)
    abnormal = np.zeros(node_count, dtype=np.float64)
    known[available_ids] = 1
    abnormal[available_ids] = visible
    relations = list(relations.items()) if hasattr(relations, "items") else list(relations)
    rows = np.arange(node_count) if query_ids is None else np.asarray(query_ids, dtype=np.int64)
    result = np.empty((len(rows), 2 * len(relations)), dtype=np.float32)
    for index, relation in enumerate(relations):
        matrix = _matrix(node_count, relation)
        counts = np.asarray(matrix @ known).reshape(-1)[rows]
        anomalies = np.asarray(matrix @ abnormal).reshape(-1)[rows]
        result[:, 2 * index] = anomalies / np.maximum(counts, 1)
        result[:, 2 * index + 1] = np.log1p(counts)
    return result
