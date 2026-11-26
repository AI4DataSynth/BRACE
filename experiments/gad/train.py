"""Train public graph baselines with fixed full-neighbor minibatch updates."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__:
    from .data import DATASETS, load_dataset, load_split
    from .metrics import find_threshold, score
    from .models import make_model
else:
    from data import DATASETS, load_dataset, load_split
    from metrics import find_threshold, score
    from models import make_model


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def relative_path(path, root):
    return Path(os.path.relpath(Path(path).resolve(), root)).as_posix()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded_command(root):
    arguments = list(sys.argv[1:])
    path_options = {
        "--root", "--data-dir", "--data", "--split-dir", "--split", "--output-dir", "--output", "--consis-repo"
    }
    for index, argument in enumerate(arguments):
        option, separator, value = argument.partition("=")
        if option not in path_options:
            continue
        value = value if separator else arguments[index + 1]
        normalized = "." if option == "--root" else relative_path(root / value, root)
        if separator:
            arguments[index] = option + "=" + normalized
        else:
            arguments[index + 1] = normalized
    return ["python", relative_path(__file__, root), *arguments]


def git_output(directory, *arguments):
    result = subprocess.run(
        ["git", "-C", str(directory), *arguments], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def code_record(root, factory):
    directory = Path(__file__).resolve().parent
    files = list(directory.glob("*.py"))
    if factory is not None:
        module = importlib.import_module(factory.split(":", 1)[0])
        files.append(Path(module.__file__).resolve())
    manifest_path = directory.parents[1] / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    return {
        "git_commit": manifest.get("git_commit") or git_output(directory, "rev-parse", "HEAD"),
        "git_status": manifest.get(
            "git_status", git_output(directory, "status", "--porcelain", "--untracked-files=no")
        ),
        "source_sha256": {
            relative_path(path, root): file_sha256(path) for path in sorted(set(files))
        },
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.seed(seed)
    dgl.random.seed(seed)


def set_split_masks(graph, split):
    for part in ("train", "val", "test"):
        mask = torch.zeros_like(graph.ndata["label"], dtype=torch.bool)
        mask[split[part]] = True
        graph.ndata[f"{part}_mask"] = mask


def l2_regularization(model):
    parameters = list(model.parameters())
    penalty = parameters[0].new_zeros(())
    for name, parameter in model.named_parameters():
        if parameter.ndim >= 2 and "weight" in name:
            penalty = penalty + 0.5 * parameter.square().sum()
    return penalty


def train_epoch(model, graph, loader, sampler, optimizer, labels, steps=128):
    model.train()
    iterator = iter(loader)
    loss_sum = 0.0
    for _ in range(steps):
        try:
            ids = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            ids = next(iterator)
        _, output_ids, blocks = sampler.sample_blocks(graph, ids)
        log_prob = model(blocks)
        loss = F.nll_loss(log_prob, labels[output_ids]) + 1e-5 * l2_regularization(model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach())
    return loss_sum / steps


@torch.no_grad()
def predict(model, graph, loader, sampler):
    model.eval()
    ids_list, probabilities = [], []
    for ids in loader:
        _, output_ids, blocks = sampler.sample_blocks(graph, ids)
        ids_list.append(output_ids.detach().cpu().numpy())
        probabilities.append(model(blocks).exp()[:, 1].detach().cpu().numpy().astype(np.float32))
    return np.concatenate(ids_list), np.concatenate(probabilities)


def build_model(args, graph):
    input_dim = graph.ndata["feature"].shape[1]
    if args.model_factory:
        module_name, function_name = args.model_factory.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
        return factory(args.dataset, graph, input_dim)
    return make_model(args.model, input_dim, mean_heads=args.mean_heads, input_projection=args.input_projection)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_seed(args, seed):
    run_dir = args.output_dir / args.dataset / args.model / f"seed{seed}"
    if (run_dir / "done").exists():
        print(f"skip {relative_path(run_dir, args.root)}: done", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run; use --device cpu only for local checks")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    split, split_sha = load_split(args.split_dir, args.dataset)
    multirelational = args.multirelational or bool(
        args.model_factory and "consis_adapter" in args.model_factory
    )
    graph, graph_metadata = load_dataset(args.data_dir, args.dataset, multirelational=multirelational)
    graph_labels = graph.ndata["label"].cpu().numpy().reshape(-1)
    if not np.array_equal(graph_labels, split["label"]):
        raise ValueError("Graph labels do not match the saved split labels")
    set_split_masks(graph, split)
    graph = graph.to(device)
    labels = torch.as_tensor(split["label"], dtype=torch.long, device=device)
    indices = {part: torch.as_tensor(split[part], dtype=torch.long, device=device) for part in ("train", "val", "test")}
    batch_size = 32 if args.dataset == "amazon" else 128
    eval_batch = 1024 if args.dataset == "tfinance" else 65536
    if len(indices["train"]) < batch_size:
        raise ValueError("Training split has no complete minibatch with drop_last=True")
    train_loader = DataLoader(indices["train"], batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(indices["val"], batch_size=eval_batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(indices["test"], batch_size=eval_batch, shuffle=False, num_workers=0)
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(1)
    model = build_model(args, graph).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    import scipy
    import sklearn

    record = {
        "dataset": args.dataset, "model": args.model, "seed": seed, "status": "running",
        "mode": "formal" if args.epochs == 100 else "smoke", "epochs_target": args.epochs,
        "iterations_per_epoch": 128, "split_sha256": split_sha, "host": args.host,
        "utc_started": utc_now(), "utc_finished": None, "model_factory": args.model_factory,
        "command": recorded_command(args.root),
        "code": code_record(args.root, args.model_factory), "graph": graph_metadata,
        "paths": {key: relative_path(getattr(args, key), args.root) for key in ("data_dir", "split_dir", "output_dir")},
        "run_dir": relative_path(run_dir, args.root),
        "environment": {
            "python": sys.version.split()[0], "torch": torch.__version__, "dgl": dgl.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_libraries": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                               if dist.metadata["Name"].lower() in
                               ("nvidia-cusparse-cu11", "nvidia-cuda-runtime-cu11")},
        },
        "training": {
            "optimizer": "Adam", "lr": 1e-3, "weight_decay": 0.0, "l2_coefficient": 1e-5,
            "loss": "NLL", "batch_size": batch_size, "eval_batch_size": eval_batch, "layers": 1,
            "shuffle": True, "drop_last": True, "torch_threads": 4, "loader_workers": 0,
            "mean_heads": args.mean_heads, "input_projection": args.input_projection,
            "multirelational": multirelational,
        },
        "epochs": [],
    }
    if hasattr(model, "reproduction_metadata"):
        record["external_model"] = model.reproduction_metadata
    if os.environ.get("CONSISGAD_ROOT"):
        record["paths"]["consis_repo"] = relative_path(os.environ["CONSISGAD_ROOT"], args.root)
    write_json(run_dir / "record.json", record)
    started = time.perf_counter()
    best_auroc = -float("inf")
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        loss = train_epoch(model, graph, train_loader, sampler, optimizer, labels)
        val_ids, val_prob = predict(model, graph, val_loader, sampler)
        if not np.array_equal(val_ids, split["val"]):
            raise ValueError("Validation predictions changed the saved split order")
        val_labels = split["label"][val_ids]
        threshold = float(find_threshold(val_labels, val_prob))
        val_metrics = score(val_labels, val_prob, threshold)
        improved = val_metrics["auroc"] > best_auroc
        if improved:
            test_ids, test_prob = predict(model, graph, test_loader, sampler)
            if not np.array_equal(test_ids, split["test"]):
                raise ValueError("Test predictions changed the saved split order")
            test_labels = split["label"][test_ids]
            test_metrics = score(test_labels, test_prob, threshold)
            best_auroc = val_metrics["auroc"]
            record.update(best_epoch=epoch, threshold=threshold, val_metrics=val_metrics, test_metrics=test_metrics)
            prediction_path = run_dir / "pred_best.npz"
            with prediction_path.with_suffix(".npz.tmp").open("wb") as stream:
                np.savez_compressed(
                    stream, val_ids=val_ids, val_labels=val_labels, val_prob=val_prob,
                    test_ids=test_ids, test_labels=test_labels, test_prob=test_prob,
                )
            os.replace(prediction_path.with_suffix(".npz.tmp"), prediction_path)
            record["prediction_sha256"] = file_sha256(prediction_path)
        synchronize(device)
        history = {
            "epoch": epoch, "train_loss": loss, "val_auroc": val_metrics["auroc"],
            "seconds": time.perf_counter() - epoch_started, "improved": improved,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
        }
        record["epochs"].append(history)
        write_json(run_dir / "record.json", record)
        print(json.dumps({"dataset": args.dataset, "model": args.model, "seed": seed, **history}), flush=True)
    record.update(status="completed", utc_finished=utc_now(), seconds=time.perf_counter() - started)
    write_json(run_dir / "record.json", record)
    (run_dir / "done").write_text(record["utc_finished"] + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", "--data", dest="data_dir", type=Path, default=Path("data"))
    parser.add_argument("--split-dir", "--split", dest="split_dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, default=Path("results"))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--model-factory", help="Importable module:function accepting dataset, graph, input_dim")
    parser.add_argument("--consis-repo", type=Path)
    parser.add_argument("--seed", type=int, choices=range(5))
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="server-a")
    parser.add_argument("--multirelational", action="store_true")
    parser.add_argument("--mean-heads", action="store_true")
    parser.add_argument("--input-projection", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.root = args.root.resolve()
    for key in ("data_dir", "split_dir", "output_dir"):
        path = getattr(args, key)
        setattr(args, key, (args.root / path).resolve())
    sys.path.insert(0, str(args.root))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if args.consis_repo:
        os.environ["CONSISGAD_ROOT"] = str((args.root / args.consis_repo).resolve())
    torch.set_num_threads(4)
    for seed in ([args.seed] if args.seed is not None else args.seeds):
        run_seed(args, seed)


if __name__ == "__main__":
    main()
