"""Shared full-bank partial-disclosure few-shot episodes and original-head checks.

The original MASGL/DPTAP architectures and legacy loss are imported unchanged.
This script's model execution is a correctness smoke test, not a baseline score.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


EXCLUDED = {"index", "rank_next_quarter", "srisk_ratio", "srisk_value"}


def previous_quarter(quarter: str) -> str:
    year, q = map(int, quarter.split("Q"))
    return f"{year}Q{q-1}" if q > 1 else f"{year-1}Q4"


def load_quarter(root: Path, quarter: str, ids=None):
    """X_t and E_t come from t; Y_t comes from named field in file(t-1)."""
    frame = pd.read_csv(root / "nodes" / f"{quarter}.csv").set_index("index")
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate bank index in {quarter}")
    ids = frame.index.to_numpy() if ids is None else np.asarray(ids)
    if set(ids) != set(frame.index):
        raise ValueError(f"Bank universe changed in {quarter}")
    frame = frame.loc[ids]
    features = [c for c in frame.columns if c not in EXCLUDED]
    if len(features) != 70:
        raise ValueError(f"Expected 70 named features, found {len(features)}")
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite features in {quarter}")
    label_quarter = previous_quarter(quarter)
    labels = pd.read_csv(root / "nodes" / f"{label_quarter}.csv").set_index("index")
    raw_y = labels.loc[ids, "rank_next_quarter"].to_numpy(dtype=np.float64)
    if not np.isin(raw_y, [1, 2, 3, 4]).all():
        raise ValueError(f"Expected released 1-based labels in {label_quarter}")
    y = raw_y.astype(np.int64) - 1
    edges = pd.read_csv(root / "edges" / f"edge_{quarter}.csv")
    positions = {bank_id: idx for idx, bank_id in enumerate(ids)}
    pairs = [(positions[s], positions[t]) for s, t in zip(edges.Sourceid, edges.Targetid)]
    # Keep the original order: (s,t), (t,s), with duplicates and no weights.
    edge_index = np.asarray([e for s, t in pairs for e in [(s, t), (t, s)]], dtype=np.int64).T
    return {"quarter": quarter, "label_file_quarter": label_quarter, "ids": ids,
            "x": x, "y": y, "edge_index": edge_index, "features": features}


def fewshot_indices(labels, shot_num=100, seed=43, train_ratio=0.5):
    """Exact legacy np.random MT19937 draw sequence, without changing global RNG."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(len(labels))
    candidate = permutation[:int(len(labels) * train_ratio)]
    held_half = permutation[int(len(labels) * train_ratio):]
    by_class = [np.flatnonzero(labels[candidate] == c) for c in range(4)]
    count = min(shot_num, min(map(len, by_class)))
    if count == 0:
        raise ValueError("Original sampler cannot construct a nonempty four-class support")
    selected, remaining = [], []
    for positions in by_class:
        positions = rng.permutation(positions)
        selected.extend(candidate[positions[:count]].tolist())
        remaining.extend(candidate[positions[count:]].tolist())
    remaining.extend(held_half.tolist())
    return tuple(np.asarray(v, dtype=np.int64) for v in (selected, remaining, held_half))


def load_quarter_features(root: Path, quarter: str, ids):
    """Features only: history quarters are inputs, never targets, and file(t-1) need not exist for the earliest."""
    frame = pd.read_csv(root / "nodes" / f"{quarter}.csv").set_index("index")
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate bank index in {quarter}")
    ids = np.asarray(ids)
    if set(ids) != set(frame.index):
        raise ValueError(f"Bank universe changed in {quarter}")
    frame = frame.loc[ids]
    features = [c for c in frame.columns if c not in EXCLUDED]
    if len(features) != 70:
        raise ValueError(f"Expected 70 named features in {quarter}, found {len(features)}")
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite features in {quarter}")
    return {"quarter": quarter, "x": x, "features": features}


def make_episode(root: Path, target_quarter: str, seed: int, shot_num=100, history: int = 0):
    """`history` extra quarters before the source quarter, in the same coordinates.

    The scaler fitted on the source quarter is applied to source, target and every history quarter, so a bank's
    past and present share one affine map inside an episode.
    """
    source = load_quarter(root, previous_quarter(target_quarter))
    target = load_quarter(root, target_quarter, ids=source["ids"])
    if source["features"] != target["features"]:
        raise ValueError("Feature column ordering changed")
    history_quarters = []
    quarter = source["quarter"]
    for _ in range(history):
        quarter = previous_quarter(quarter)
        history_quarters.append(quarter)
    history_quarters.reverse()                       # oldest first
    extra = [load_quarter_features(root, q, source["ids"]) for q in history_quarters]
    for frame in extra:
        if frame["features"] != source["features"]:
            raise ValueError(f"Feature column ordering changed in {frame['quarter']}")
    scaler = MinMaxScaler().fit(source["x"])
    source["x"] = scaler.transform(source["x"]).astype(np.float32)
    target["x"] = scaler.transform(target["x"]).astype(np.float32)
    history_x = [scaler.transform(frame["x"]).astype(np.float32) for frame in extra]
    support, query, held_half = fewshot_indices(target["y"], shot_num, seed)
    return {"source": source, "target": target, "support": support, "query": query,
            "held_half": held_half, "support_seed": seed, "shot_num_per_class": shot_num,
            "history_x": history_x, "history_quarters": history_quarters}


def training_inputs(episode):
    """Only support X_t/Y_t is disclosed; all nodes have historical X_(t-1)/E_(t-1)."""
    import torch
    from torch_geometric.data import Data
    source, target = episode["source"], episode["target"]
    support = episode["support"]
    masked_y = np.full(len(target["y"]), -1, dtype=np.int64)
    masked_y[support] = target["y"][support]
    masked_x = np.zeros_like(target["x"])
    masked_x[support] = target["x"][support]
    q1 = Data(x=torch.from_numpy(source["x"].copy()), y=torch.from_numpy(source["y"].copy()),
              edge_index=torch.from_numpy(source["edge_index"].copy()))
    q2 = Data(x=torch.from_numpy(masked_x), y=torch.from_numpy(masked_y),
              edge_index=torch.empty((2, 0), dtype=torch.long))
    return q1, q2, torch.from_numpy(support.copy()), torch.from_numpy(episode["query"].copy())


def import_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def check_upstream_sampler(episode, path: Path, name: str):
    module = import_file(path, f"core_sampler_{name}")
    previous_state = np.random.get_state()
    try:
        np.random.seed(episode["support_seed"])
        actual = module.get_idxes(len(episode["target"]["y"]), episode["target"]["y"], episode["shot_num_per_class"])
    finally:
        np.random.set_state(previous_state)
    for key, values in zip(("support", "query", "held_half"), actual):
        np.testing.assert_array_equal(episode[key], values)
    return True


def episode_record(episode):
    source, target = episode["source"], episode["target"]
    support, query = episode["support"], episode["query"]
    return {"target_quarter": target["quarter"], "source_quarter": source["quarter"],
            "source_label_file": source["label_file_quarter"], "target_label_file": target["label_file_quarter"],
            "support_seed": episode["support_seed"], "nodes": len(target["ids"]),
            "support_count": len(support), "query_count": len(query), "held_half_count": len(episode["held_half"]),
            "support_class_counts": np.bincount(target["y"][support], minlength=4).tolist(),
            "query_class_counts": np.bincount(target["y"][query], minlength=4).tolist(),
            "source_classes_at_target_support": np.bincount(source["y"][support], minlength=4).tolist(),
            "source_directed_entries_after_symmetrization": source["edge_index"].shape[1],
            "target_directed_entries_after_symmetrization": target["edge_index"].shape[1]}


def original_downstream_smoke(episode, method, source_root, out, *, model_module=None, check_kind="labels"):
    import torch
    torch.set_num_threads(4)
    source_root = source_root.resolve()
    sys.path.insert(0, str(source_root))
    path = source_root / ("main_experiment/train/model.py" if method == "masgl" else "model.py")
    module = model_module or import_file(path, f"core_{method}_original_model")
    args = SimpleNamespace(device="cpu", _torch_device=torch.device("cpu"), gnn_type="GT", input_dim=70,
                           hid_dim=256, output_dim=4, num_layer=2, droprate=0.5, batch_size=4548,
                           aug_num_in=5, aug_num_hid=5, exp_obj=None, gnn_trainable=False,
                           model_path=str(out / f"{method}_random_initialization_for_smoke.pth"))
    torch.manual_seed(43)
    gnn = module._build_gnn(args) if method == "masgl" else module.GraphTransformer(
        input_dim=70, hid_dim=256, num_layer=2, drop_ratio=0.5)
    torch.save({"gnn": gnn.state_dict()}, args.model_path)
    del gnn
    model = module.DownstreamModel(args).cpu()
    for param in model.gnn.parameters():
        param.requires_grad_(False)
    initial_state = copy.deepcopy(model.state_dict())
    q1, clean_q2, support, query = training_inputs(episode)
    true_q2 = clean_q2.clone()
    true_q2.y = torch.from_numpy(episode["target"]["y"].copy())
    true_q2.x = torch.from_numpy(episode["target"]["x"].copy())
    true_q2.edge_index = torch.from_numpy(episode["target"]["edge_index"].copy())
    permuted_q2 = true_q2.clone()
    permuted_q2.y[query] = permuted_q2.y[query][torch.randperm(len(query), generator=torch.Generator().manual_seed(987))]
    if check_kind == "labels":
        labels_absent_q2 = true_q2.clone()
        labels_absent_q2.y[query] = -1
        variants = [("full_truth_original_api", true_q2), ("query_truth_permuted", permuted_q2), ("query_truth_absent", labels_absent_q2)]
    elif check_kind == "visibility":
        zero_x_q2 = true_q2.clone()
        zero_x_q2.x[query] = 0
        permuted_x_q2 = true_q2.clone()
        permuted_x_q2.x[query] = permuted_x_q2.x[query][torch.randperm(len(query), generator=torch.Generator().manual_seed(654))]
        no_edges_q2 = true_q2.clone()
        no_edges_q2.edge_index = torch.empty((2, 0), dtype=torch.long)
        variants = [("full_target_arrays_original_api", true_q2), ("target_query_x_zero", zero_x_q2),
                    ("target_query_x_permuted", permuted_x_q2), ("target_edges_absent", no_edges_q2),
                    ("canonical_partial_disclosure_boundary", clean_q2)]
    else:
        raise ValueError(check_kind)
    results = {}
    reference = None
    start = time.monotonic()
    for variant, q2 in variants:
        model.load_state_dict(initial_state)
        model.zero_grad(set_to_none=True)
        model.train()
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=5e-4)
        events = []
        original_compute = model.dire_prompt.compute
        def capture_delta(x):
            events.append(x.detach().clone())
            return original_compute(x)
        model.dire_prompt.compute = capture_delta
        torch.manual_seed(1234)  # Same dropout masks for the controlled intervention.
        loss = model(q1, q2, support, query)
        if not torch.isfinite(loss):
            raise ValueError(f"{method} {variant}: non-finite original loss")
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        if not grads or not all(torch.isfinite(v).all() for v in grads.values()):
            raise ValueError(f"{method} invalid gradients")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            probs, pred = model.inference(q1, q2, support, query, query)
        model.dire_prompt.compute = original_compute
        state = {"loss": loss.detach().clone(), "probs": probs.detach().clone(),
                 "grads": grads, "deltas": events, "weights": copy.deepcopy(model.state_dict())}
        if reference is None:
            reference = state
        else:
            torch.testing.assert_close(state["loss"], reference["loss"], rtol=0, atol=0)
            torch.testing.assert_close(state["probs"], reference["probs"], rtol=0, atol=0)
            for key in ("grads", "weights"):
                assert state[key].keys() == reference[key].keys()
                for name in state[key]:
                    torch.testing.assert_close(state[key][name], reference[key][name], rtol=0, atol=0)
            for observed, expected in zip(events, reference["deltas"]):
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        results[variant] = {"loss": loss.item(), "gradient_l2": float(torch.sqrt(sum(v.square().sum() for v in grads.values()))),
                            "gradient_tensors": len(grads), "captured_prototype_deltas": len(events),
                            "query_probability_shape": list(probs.shape), "all_probabilities_finite": bool(torch.isfinite(probs).all()),
                            "max_probability_rowsum_error": float((probs.sum(1)-1).abs().max()),
                            "equal_to_full_truth_loss_gradients_prototype_deltas_updated_weights_predictions": True}
    snapshot = out / "original_source_snapshot" / method
    for loaded in list(sys.modules.values()):
        file = getattr(loaded, "__file__", None)
        if file and Path(file).suffix == ".py" and Path(file).resolve().is_relative_to(source_root):
            relative = Path(file).resolve().relative_to(source_root)
            destination = snapshot / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
    return {"method": method, "state": "completed", "kind": "original_downstream_forward_backward_optimizer_inference_smoke",
            "target_quarter": episode["target"]["quarter"], "support_seed": episode["support_seed"],
            "initialization": "random GT backbone checkpoint explicitly created for correctness only; no semantic or pairwise pretraining",
            "backbone": "original GT 70->256, 2 layers, dropout 0.5, frozen parameters, original train-mode dropout",
            "loss": "unchanged upstream probabilities passed to cross_entropy", "check_kind": check_kind,
            "query_used_for_checkpoint_selection": False,
            "wall_seconds": time.monotonic()-start, "variants": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--masgl-root", type=Path, required=True)
    parser.add_argument("--dptap-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--support-seeds", type=int, nargs="+", default=[43, 44, 45])
    parser.add_argument("--model-smoke", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, out / Path(__file__).name)
    records, smoke_episode = [], None
    samplers = [("masgl", args.masgl_root / "common/utils/get_downstream_idxes.py"),
                ("dptap", args.dptap_root / "utils/get_downstream_idxes.py")]
    for year in [2021, 2022]:
        for q in range(1, 5):
            for seed in args.support_seeds:
                episode = make_episode(args.data_dir, f"{year}Q{q}", seed)
                repeated = fewshot_indices(episode["target"]["y"], 100, seed)
                for key, values in zip(("support", "query", "held_half"), repeated):
                    np.testing.assert_array_equal(episode[key], values)
                assert len(set(episode["support"]) & set(episode["query"])) == 0
                assert len(episode["support"]) + len(episode["query"]) == len(episode["target"]["ids"])
                record = episode_record(episode)
                record["upstream_sampler_exact_match"] = {name: check_upstream_sampler(episode, p, name) for name, p in samplers}
                record["repeat_exact_match"] = True
                records.append(record)
                np.savez_compressed(out / f"episode_{year}Q{q}_seed{seed}.npz", bank_ids=episode["target"]["ids"],
                                    support=episode["support"], query=episode["query"], held_half=episode["held_half"])
                if smoke_episode is None:
                    smoke_episode = episode
                print(json.dumps(record), flush=True)
    protocol = {"state": "completed", "kind": "full_bank_episode_protocol_validation", "episodes": records,
                "features": smoke_episode["source"]["features"],
                "task": "partial-disclosure few-shot: only support X_t/Y_t, query uses X_(t-1) and support-derived adaptation; Y_t from file(t-1)",
                "preprocessing": "source-quarter-only MinMaxScaler, missing feature cells zero as MASGL loader",
                "graph": "original unweighted undirected expansion; all banks; no semantic-cache coverage restriction",
                "epoch_selection_rule_for_subsequent_training": "develop on 2021, freeze epochs before 2022; no target-quarter query-based selection",
                "model_results": []}
    (out / "protocol_results.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.model_smoke:
        for method, root in [("masgl", args.masgl_root), ("dptap", args.dptap_root)]:
            try:
                result = original_downstream_smoke(smoke_episode, method, root, out)
            except Exception as exc:
                import traceback
                result = {"method": method, "state": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
            protocol["model_results"].append(result)
            (out / "protocol_results.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
        if any(r["state"] != "completed" for r in protocol["model_results"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
