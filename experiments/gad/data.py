"""Load public graphs and preserve the published stratified split order."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
EXPECTED = {
    "amazon": ((86, 8), (2822, 268), (5731, 545)),
    "yelp": ((459, 67), (15013, 2181), (30482, 4429)),
    "tfinance": ((393, 18), (12858, 589), (26106, 1196)),
    "tsocial": ((578, 17), (1907560, 57507), (3872927, 116756)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(data_dir: Path, dataset: str, multirelational: bool = False):
    import dgl
    import torch

    data_dir = Path(data_dir)
    if dataset not in DATASETS:
        raise ValueError(dataset)
    metadata = {"dataset": dataset, "multirelational": multirelational}
    if dataset in ("amazon", "yelp"):
        constructor = dgl.data.FraudAmazonDataset if dataset == "amazon" else dgl.data.FraudYelpDataset
        graph = constructor(raw_dir=str(data_dir), random_seed=7537, verbose=False)[0]
        if not multirelational:
            graph = dgl.to_homogeneous(graph, ndata=["feature", "label", "train_mask", "val_mask", "test_mask"])
            graph = dgl.add_self_loop(graph)
            expected_edges = 9569592 if dataset == "amazon" else 8097302
            if graph.num_edges() != expected_edges:
                raise ValueError(f"{dataset}: edges {graph.num_edges()} != {expected_edges}")
    else:
        staged = data_dir / "T_STAGED.json"
        if not staged.is_file():
            raise FileNotFoundError("T_STAGED.json is required before loading T datasets")
        staging = json.loads(staged.read_text(encoding="utf-8"))
        metadata["staging_manifest_sha256"] = sha256(staged)
        if not isinstance(staging, dict):
            raise ValueError("T_STAGED.json must contain the staged archive metadata")
        graph_path = data_dir / dataset
        if not graph_path.is_file():
            raise FileNotFoundError(f"Staged graph missing: {graph_path.name}; inspect T_STAGED.json")
        graph = dgl.load_graphs(str(graph_path))[0][0]
        if dataset == "tfinance":
            metadata["node_27028_original"] = graph.ndata["label"][27028].tolist()
            graph.ndata["label"] = graph.ndata["label"].argmax(1)
            graph.ndata["label"][27028] = 0
            metadata["node_27028_effective"] = 0
        graph.ndata["feature"] = graph.ndata["feature"].float()
        graph.ndata["label"] = graph.ndata["label"].reshape(-1).long()
        anomalies = int(graph.ndata["label"].sum())
        expected_anomalies = 1803 if dataset == "tfinance" else 174280
        if anomalies != expected_anomalies:
            raise ValueError(f"{dataset}: anomalies {anomalies} != {expected_anomalies}")
    relations = []
    zero_nodes = torch.ones(graph.num_nodes(), dtype=torch.bool)
    for etype in graph.canonical_etypes:
        src, dst = graph.edges(etype=etype)
        degrees = graph.in_degrees(etype=etype)
        zero_nodes &= degrees == 0
        relations.append({"relation": list(etype), "edges": graph.num_edges(etype),
                          "self_loops": int((src == dst).sum()), "zero_indegree": int((degrees == 0).sum())})
    metadata["relations_before"] = relations
    metadata["zero_indegree_before"] = int(zero_nodes.sum())
    metadata["self_loops_before"] = sum(item["self_loops"] for item in relations)
    metadata["self_loops_added"] = False
    if dataset in ("tfinance", "tsocial") and metadata["zero_indegree_before"]:
        graph = dgl.add_self_loop(graph)
        metadata["self_loops_added"] = True
    metadata.update(nodes=graph.num_nodes(), edges=sum(graph.num_edges(e) for e in graph.canonical_etypes),
                    feature_dim=graph.ndata["feature"].shape[1], anomalies=int(graph.ndata["label"].sum()),
                    feature_dtype=str(graph.ndata["feature"].dtype), normalized=False)
    metadata["self_loops_after"] = metadata["self_loops_before"] + (
        graph.num_nodes() if metadata["self_loops_added"] else 0)
    metadata["zero_indegree_after"] = 0 if metadata["self_loops_added"] else metadata["zero_indegree_before"]
    return graph, metadata


def make_split(labels: np.ndarray, dataset: str) -> dict[str, np.ndarray]:
    index = np.arange(len(labels))
    if dataset == "amazon":
        index = np.arange(3305, len(labels))
    training_ratio = 0.01 if dataset == "tsocial" else 1.0
    train_nids, valid_test_nids = train_test_split(index, stratify=labels[index],
                                                train_size=training_ratio / 100., random_state=2, shuffle=True)
    valid_nids, test_nids = train_test_split(valid_test_nids, stratify=labels[valid_test_nids],
                                          test_size=0.67, random_state=2, shuffle=True)
    result = {"train": train_nids, "val": valid_nids, "test": test_nids, "label": labels}
    for name, (size, anomalies) in zip(("train", "val", "test"), EXPECTED[dataset]):
        actual = (len(result[name]), int(labels[result[name]].sum()))
        allowed = (1196, 1197) if dataset == "tfinance" and name == "test" else (anomalies,)
        if actual[0] != size or actual[1] not in allowed:
            raise ValueError(f"{dataset}/{name}: {actual} != ({size}, {allowed})")
    return result


def load_split(split_dir: Path, dataset: str):
    path = Path(split_dir) / f"{dataset}.npz"
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in ("train", "val", "test", "label")}
    return arrays, sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--compare-dir", type=Path)
    args = parser.parse_args()
    args.split_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        path = args.split_dir / f"{dataset}.npz"
        if args.compare_dir:
            original, _ = load_split(args.compare_dir, dataset)
            arrays = make_split(original["label"], dataset)
            for key in ("train", "val", "test", "label"):
                if not np.array_equal(original[key], arrays[key]):
                    raise ValueError(f"{dataset}/{key}: split differs between environments")
            metadata = {"elementwise_equal": True}
        else:
            graph, metadata = load_dataset(args.data_dir, dataset)
            arrays = make_split(graph.ndata["label"].numpy(), dataset)
            del graph
        if path.exists():
            saved, _ = load_split(args.split_dir, dataset)
            if any(not np.array_equal(saved[k], arrays[k]) for k in arrays):
                raise ValueError(f"Refusing to replace different split {dataset}")
        else:
            np.savez_compressed(path, **arrays)
        metadata["split_sha256"] = sha256(path)
        metadata["split"] = {key: {"nodes": len(arrays[key]), "anomalies": int(arrays["label"][arrays[key]].sum())}
                             for key in ("train", "val", "test")}
        import sklearn
        metadata["versions"] = {"numpy": np.__version__, "sklearn": sklearn.__version__}
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"dataset": dataset, **metadata}), flush=True)


if __name__ == "__main__":
    main()
