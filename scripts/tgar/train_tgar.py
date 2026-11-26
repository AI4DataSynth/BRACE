"""Train TGAR, GCN or GAT (upstream TGAR.py / GCN.py / GAT.py + Model, verbatim) for one target quarter, as
upstream train.py does (--net, TGAR by default).

  protocol  --target t = our target quarter (Y_t = file(t-1).rank_next_quarter) = upstream's run t: one graph
            of file(t-2) (training half, labelled by its own label = Y_(t-1)) and file(t-1) (test half, label
            never read). The eval-mode log-probabilities of the test half are saved every --snapshot-every
            epochs and the epoch is chosen later, on the support; upstream keeps the epoch with the best test
            accuracy instead.
  native    upstream's labels for both halves (tests only: with seed 1234 on the CPU the outputs equal
            train.py's own loop bit for bit). The native reproduction of the official table runs train.py
            itself (run_native_tgar.py).

Everything else is train.py: MinMax fitted on the training half, NeighborLoader(num_neighbors=[-1], one batch per
half), TGAR(hiddim 256, dropout 0.5, hidlayers 2, p 1, hyper_k 4) or GCN / GAT(hiddim 256, dropout 0.5,
hidlayers 2, p 1), Model (Adam lr 1e-2 hard-coded, weight decay 5e-4), seeding as in utils.preprocess with the seed
as a parameter. GCN and GAT runs carry the net in their file names (protocol_GCN_<t>_s<seed>).

Panel size: train.py hard-codes AI4Risk's bank count (utils.preprocess masks: arange(9096) split at 4548;
--batchsize default 4548). Here the half size n is read from the data (both files must hold n banks): masks
arange(2n) split at n, batch size n (`settings(n)`), which on AI4Risk are train.py's own numbers.

Run from the repository root:
  .venv/bin/python scripts/tgar/train_tgar.py --data-dir upstream/interbank/datasets \
      --mode protocol --target 2021Q1 --seed 1234 --output-dir <dir> [--net GCN]
Any data root in AI4Risk's layout works. A full-size protocol run needs a GPU; --allow-cpu permits the CPU, for
small test panels only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from sklearn.preprocessing import MinMaxScaler
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))
sys.path.insert(0, str(HERE))
from GAT import GAT  # noqa: E402  (upstream, verbatim)
from GCN import GCN  # noqa: E402  (upstream, verbatim)
from TGAR import TGAR, Model  # noqa: E402  (upstream, verbatim; train.py imports the identical Model from GCN.py)

from tgar_data import load_pair  # noqa: E402

TRAIN_PY = {"hiddim": 256, "droprate": 0.5, "hidlayers": 2, "p": 1, "hyper_k": 4, "batchsize": None,
            "num_neighbors": [-1], "lr": 1e-2, "weight_decay": 5e-4}
"""train.py's defaults (lr and weight decay are hard-coded in Model; --lr is parsed but unused). batchsize is the
data's half size, filled in by `settings`."""
UPSTREAM_BLOBS = {"TGAR.py": "5c66b6c34a2a7f7f499a02ff033d32dc7e94125f",
                  "train.py": "4eb29dd6b4b18c378bf5cbefb34a3b6ee1ef20bc",
                  "utils.py": "98070737b8ec0ceafcb12d76ffa6694fb1015742",
                  "GCN.py": "22a097245fc7e96047fc9a844eac89bb92b4cc33",
                  "GAT.py": "94870b02391a026eb08d6a99104497a69ca7718d"}
"""git blob sha1 at AI4Risk/interbank@b23877d8 methods/credit_rating/ (checked at start)."""
NETS = ("TGAR", "GCN", "GAT")
"""train.py's --net choices."""


def settings(n: int) -> dict:
    """TRAIN_PY for two halves of n banks: batch size n, one full batch per half (same key order as TRAIN_PY)."""
    return dict(TRAIN_PY, batchsize=n)


def run_stem(mode: str, target: str, seed: int, net: str = "TGAR") -> str:
    """A run's file stem; GCN and GAT stems carry the net name."""
    if net not in NETS:
        raise ValueError(f"unknown net {net}")
    return f"{mode}_{target}_s{seed}" if net == "TGAR" else f"{mode}_{net}_{target}_s{seed}"


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions() -> dict:
    try:
        import pyg_lib
        pyg = pyg_lib.__version__
    except ImportError:
        pyg = None
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__, "pyg_lib": pyg, "host": platform.node()}


def provenance(data_dir: Path, files: dict) -> dict:
    """sha256 of the port's code and of the four data files a run opens (their bytes; a protocol run still
    never uses the test file's label column)."""
    paths = [data_dir / "nodes" / f"{q}.csv" for q in files.values()] + \
            [data_dir / "edges" / f"edge_{q}.csv" for q in files.values()]
    return {"code": {p.name: sha256_file(p) for p in (HERE / "train_tgar.py", HERE / "tgar_data.py")},
            "data": {p.relative_to(data_dir).as_posix(): sha256_file(p) for p in paths}}


def check_upstream() -> None:
    for name, blob in UPSTREAM_BLOBS.items():
        if git_blob_sha1(HERE / "upstream" / name) != blob:
            raise SystemExit(f"upstream/{name} is not the upstream file")


def seed_everything(seed: int) -> None:
    """utils.preprocess(), with the seed as a parameter (it does not seed Python's random)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def macro_f1(pred: np.ndarray, truth: np.ndarray, k: int = 4) -> float:
    scores = []
    for c in range(k):
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(scores) / k


def make_net(name: str, n_features: int, n_labels: int, hiddim: int, batch_size: int) -> torch.nn.Module:
    """train.py's network for --net `name`, with its arguments (TGAR also takes train.py's batch size)."""
    common = {"hiddim": hiddim, "droprate": TRAIN_PY["droprate"], "hidlayers": TRAIN_PY["hidlayers"],
              "p": TRAIN_PY["p"]}
    if name == "TGAR":
        return TGAR(batch_size, n_features, n_labels, **common, hyper_k=TRAIN_PY["hyper_k"])
    if name == "GCN":
        return GCN(n_features, n_labels, **common)
    if name == "GAT":
        return GAT(n_features, n_labels, **common)
    raise ValueError(f"unknown net {name}")


def build(d: dict, device: torch.device, hiddim: int, net_name: str = "TGAR") -> tuple:
    """train.py from `load_data` to the loaders, in its order (the seed is set before this). The halves hold n banks
    each, n read from the data; the masks split arange(2n) at n and each loader takes one batch of n seeds."""
    n = d["n_train"]
    if d["n_test"] != n:
        raise RuntimeError(f"upstream's masks and batch assume two halves of one size, not {n} and {d['n_test']} banks")
    batch_size = settings(n)["batchsize"]
    mask = torch.arange(2 * n)
    train_mask, test_mask = mask[:n], mask[n:]
    scaler = MinMaxScaler()
    features = d["features"].numpy()
    scaler.fit(features[:int(0.5 * features.shape[0])])
    features_norm = torch.FloatTensor(scaler.transform(features))
    data = Data(x=features_norm, edge_index=d["edge_index"].t().contiguous(), y=d["labels"]).to(device)
    net = make_net(net_name, features.shape[1], len(d["label_to_index"]), hiddim, batch_size).to(device)
    model = Model(net, argparse.Namespace(), device)
    loader = NeighborLoader(data, num_neighbors=TRAIN_PY["num_neighbors"], batch_size=batch_size,
                            input_nodes=train_mask)
    testload = NeighborLoader(data, num_neighbors=TRAIN_PY["num_neighbors"], batch_size=batch_size,
                              input_nodes=test_mask)
    data.n_id = torch.arange(data.num_nodes)
    return model, loader, testload, n


def check_train_batch(batch, n: int) -> None:
    """A training batch holds training-half nodes only (the halves are disjoint) with real labels."""
    if int(batch.n_id.max()) >= n or bool((batch.y[:batch.batch_size] < 0).any()):
        raise RuntimeError("a training batch reached the test half")


def batch_logp(model: Model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Model.test's forward (eval mode, then back to train mode; train.py calls it under no_grad):
    the seed nodes' log-probabilities and ids."""
    with torch.no_grad():
        model.model.eval()
        out = model.model(batch)
        model.model.train()
    return out[:batch.batch_size].float().cpu(), batch.n_id[:batch.batch_size].cpu()


def half_logp(model: Model, load, first: int, n: int) -> np.ndarray:
    """One pass over a loader, as train.py's per-epoch test loop makes it, in node order."""
    outs, ids = zip(*(batch_logp(model, batch) for batch in load))
    if not torch.equal(torch.cat(ids), torch.arange(first, first + n)):
        raise RuntimeError("the loader's seed order is not the node order")
    return torch.cat(outs).numpy()


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("protocol", "native"), required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--small", action="store_true", help="hiddim 16, smoke test only")
    ap.add_argument("--net", choices=NETS, default="TGAR", help="train.py's --net (default TGAR)")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="allow a full-size protocol run on the CPU (small test panels only; the record's device "
                         "says cpu)")
    args = ap.parse_args(argv)
    check_upstream()
    if args.epochs % args.snapshot_every:
        raise SystemExit("--epochs must be a multiple of --snapshot-every (the last epoch is a snapshot)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / run_stem(args.mode, args.target, args.seed, args.net)
    if stem.with_suffix(".json").exists():
        raise SystemExit(f"{stem}.json exists")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not (args.small or args.allow_cpu) and args.mode == "protocol":
        raise SystemExit("no GPU visible: a full-size protocol run belongs on a GPU")
    d = load_pair(args.data_dir, args.target, args.mode)
    seed_everything(args.seed)
    hiddim = 16 if args.small else TRAIN_PY["hiddim"]
    model, loader, testload, n = build(d, device, hiddim, args.net)
    y_train = d["labels"][:n].numpy()
    y_test = d["labels"][n:].numpy() if args.mode == "native" else None
    snapshots, logps, train_mf1, test_acc = [], [], [], []
    for epoch in range(args.epochs):
        for batch in loader:
            check_train_batch(batch, n)
            model.fit(batch)
        # pass over the test loader every epoch, as train.py does: the sampler may draw from the RNG
        lp = half_logp(model, testload, n, n)
        if (epoch + 1) % args.snapshot_every == 0:
            snapshots.append(epoch + 1)
            logps.append(lp)
            # the batch just trained on (one batch = the whole training half): no extra loader pass
            out, ids = batch_logp(model, batch)
            if not torch.equal(ids, torch.arange(n)):
                raise RuntimeError("the training batch is not the training half in node order")
            train_mf1.append(macro_f1(out.numpy().argmax(1), y_train))
            if y_test is not None:
                test_acc.append(float((lp.argmax(1) == y_test).mean()))
        if (epoch + 1) % 200 == 0:
            print(json.dumps({"target": args.target, "seed": args.seed, "epoch": epoch + 1,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
    stack = np.stack(logps).astype(np.float32)
    if not np.isfinite(stack).all():
        raise RuntimeError("non-finite log-probabilities")
    np.savez_compressed(stem.with_suffix(".npz"), epochs=np.array(snapshots), logp=stack,
                        ids=np.array([int(i) for i in d["test_ids"]], dtype=np.int64))
    record = {"net": args.net, "mode": args.mode, "target": args.target, "seed": args.seed, "epochs": args.epochs,
              "snapshot_every": args.snapshot_every, "hiddim": hiddim, "train_py": settings(n),
              "plan": d["plan"], "label_to_index": d["label_to_index"], "started_at_utc": started_at,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "versions": versions(), "provenance": provenance(args.data_dir, d["plan"]),
              "torch": torch.__version__, "upstream_blobs": UPSTREAM_BLOBS, "seconds": time.monotonic() - started,
              "snapshots": snapshots, "train_mf1": train_mf1,
              "npz_sha256": hashlib.sha256(stem.with_suffix(".npz").read_bytes()).hexdigest()}
    if y_test is not None:
        record["test_acc"] = test_acc
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("net", "mode", "target", "seed", "seconds")}
                     | {"last_train_mf1": train_mf1[-1]}), flush=True)
    return record


if __name__ == "__main__":
    main()
