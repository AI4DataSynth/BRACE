"""Build relation-preserving, label-free feature views for public graphs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .data import DATASETS, load_dataset, sha256
else:
    from data import DATASETS, load_dataset, sha256

EXPECTED_DIMENSIONS = {"amazon": (25, 103), "yelp": (32, 131),
                       "tfinance": (10, 21), "tsocial": (10, 21)}
ARRAY_KEYS = ("node_id", "ego", "graph", "ego_columns", "graph_columns")


def column_names(feature_dim: int, relations: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """List ego columns, relation means, then relation log in-degrees."""
    ego = [f"ego.feature_{index:03d}" for index in range(feature_dim)]
    means = [f"mean.{relation}.feature_{index:03d}" for relation in relations
             for index in range(feature_dim)]
    degrees = [f"log1p_indegree.{relation}" for relation in relations]
    return np.asarray(ego), np.asarray(ego + means + degrees)


def _self_loop_counts(graph, relation, chunk_size: int = 1 << 20):
    import torch

    counts = torch.zeros(graph.num_nodes(), dtype=torch.int64)
    src, dst = graph.edges(etype=relation, order="eid")
    for start in range(0, len(src), chunk_size):
        source, target = src[start:start + chunk_size], dst[start:start + chunk_size]
        nodes = source[source == target]
        counts.index_add_(0, nodes, torch.ones_like(nodes))
    return counts


def from_graph(graph, dataset: str, check_dimensions: bool = True) -> dict:
    """Aggregate incoming edges per original relation, excluding all self-loops.

    Double precision sums permit self-loop subtraction without a second graph
    allocation. Labels are never accessed. Isolated nodes have zero means and
    zero log in-degree.
    """
    import dgl.function as fn
    import torch

    if dataset not in EXPECTED_DIMENSIONS:
        raise ValueError(dataset)
    if len(graph.ntypes) != 1 or graph.device.type != "cpu":
        raise ValueError("Views require a CPU graph with one node type")
    features = graph.ndata["feature"].detach().to(dtype=torch.float32, device="cpu")
    ego = features.numpy().copy()
    node_count, feature_dim = ego.shape
    relations = list(graph.canonical_etypes)
    relation_names = [relation[1] for relation in relations]
    if len(set(relation_names)) != len(relation_names):
        relation_names = ["::".join(relation) for relation in relations]
    ego_columns, graph_columns = column_names(feature_dim, relation_names)
    graph_view = np.empty((node_count, len(graph_columns)), dtype=np.float32)
    graph_view[:, :feature_dim] = ego
    feature_values = features.to(dtype=torch.float64)
    relation_metadata = []
    with graph.local_scope():
        graph.ndata["_view_features"] = feature_values
        for index, relation in enumerate(relations):
            graph.update_all(fn.copy_u("_view_features", "_view_message"),
                             fn.sum("_view_message", "_view_sum"), etype=relation)
            sums = graph.ndata["_view_sum"]
            self_counts = _self_loop_counts(graph, relation)
            degrees = graph.in_degrees(etype=relation).to(dtype=torch.int64) - self_counts
            sums -= feature_values * self_counts[:, None]
            sums /= degrees.clamp(min=1)[:, None]
            start = feature_dim * (index + 1)
            graph_view[:, start:start + feature_dim] = sums.numpy()
            graph_view[:, feature_dim * (len(relations) + 1) + index] = (
                torch.log1p(degrees.to(dtype=torch.float64)).numpy())
            relation_metadata.append({"canonical_etype": list(relation),
                                      "excluded_self_loops": int(self_counts.sum()),
                                      "edges_without_self_loops": int(degrees.sum()),
                                      "zero_indegree": int((degrees == 0).sum())})
    if check_dimensions and (ego.shape[1], graph_view.shape[1]) != EXPECTED_DIMENSIONS[dataset]:
        raise ValueError(f"{dataset}: dimensions {(ego.shape[1], graph_view.shape[1])} "
                         f"!= {EXPECTED_DIMENSIONS[dataset]}")
    if not np.isfinite(graph_view).all():
        raise ValueError("Feature views contain non-finite values")
    return {"node_id": np.arange(node_count, dtype=np.int64), "ego": ego, "graph": graph_view,
            "ego_columns": ego_columns, "graph_columns": graph_columns,
            "metadata": {"dataset": dataset, "nodes": node_count, "relations": relation_metadata,
                         "ego_dim": feature_dim, "graph_dim": graph_view.shape[1],
                         "dtype": "float32", "self_loops_included": False}}


def build_views(data_dir: Path, dataset: str) -> dict:
    """Use the pinned public-data loader without collapsing relations."""
    import dgl
    import torch

    graph, source_metadata = load_dataset(Path(data_dir), dataset, multirelational=True)
    views = from_graph(graph, dataset)
    views["metadata"]["source"] = source_metadata
    views["metadata"]["versions"] = {"torch": torch.__version__, "dgl": dgl.__version__,
                                      "numpy": np.__version__}
    return views


def array_sha256(array: np.ndarray) -> str:
    """Hash a saved array's contiguous raw bytes."""
    digest = hashlib.sha256()
    values = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
    for start in range(0, len(values), 1 << 20):
        digest.update(values[start:start + (1 << 20)])
    return digest.hexdigest()


def save_views(path: Path, views: dict) -> str:
    """Save arrays, column names, metadata and each array's SHA-256 in one npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to replace existing feature views: {path.name}")
    hashes = {name: array_sha256(views[name]) for name in ARRAY_KEYS}
    np.savez_compressed(path, **{name: views[name] for name in ARRAY_KEYS},
                        metadata=np.asarray(json.dumps(views["metadata"], sort_keys=True)),
                        sha256=np.asarray(json.dumps(hashes, sort_keys=True)))
    return sha256(path)


def load_views(path: Path, verify: bool = True) -> dict:
    """Read views and check the stored array digests before use."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        views = {name: archive[name] for name in ARRAY_KEYS}
        views["metadata"] = json.loads(str(archive["metadata"]))
        hashes = json.loads(str(archive["sha256"]))
    if verify:
        for name in ARRAY_KEYS:
            if array_sha256(views[name]) != hashes[name]:
                raise ValueError(f"Feature view checksum mismatch: {name}")
    views["sha256"] = sha256(path)
    views["array_sha256"] = hashes
    return views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["amazon", "yelp"])
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    for dataset in args.datasets:
        views = build_views(args.data_dir, dataset)
        path = args.output_dir / f"{dataset}.npz"
        checksum = save_views(path, views)
        saved = load_views(path)
        for name in ARRAY_KEYS:
            np.testing.assert_array_equal(saved[name], views[name])
        print(json.dumps({"dataset": dataset, "sha256": checksum,
                          **views["metadata"]}), flush=True)


if __name__ == "__main__":
    main()
