"""Train HFTCRNet (upstream model.py, verbatim) for one target quarter, with run.sh's settings.

  protocol  --target t = our target quarter (Y_t = file(t-1).rank_next_quarter). Trains on files
            [t-8, t-2] labelled by file(t-2) (= Y_(t-1)), predicts from files [t-7, t-1], and saves
            every bank's log-probabilities every --snapshot-every epochs. It reads no label of the
            predicted window, so it cannot select on it: selection happens later, on the support.
            Semi-supervised SRISK is off (upstream picks its pseudo-labels by test R^2).
  native    --target T = an official table column, exactly as upstream train.py + run.sh (labels of
            the next file, best test Macro-F1 over the epochs, SRISK pseudo-labels after epoch
            1000). Test-set selection: only to check the port against the official table.

Run from the repository root:
  .venv/bin/python scripts/hftcrnet/train_hft.py --data-dir upstream/interbank/datasets \
      --mode protocol --target 2021Q1 --seed 1234 --output-dir <dir>
Any data root in AI4Risk's layout works (--data-dir <root>): the number of banks is read from its node files
(bank ids 0..n-1 in file order). A full-size run needs a GPU; --allow-cpu lets one run on the CPU, which is only
meant for small test panels (the record's device then says cpu).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))
sys.path.insert(0, str(HERE))
from model import HFTCRNet, Model  # noqa: E402  (upstream, verbatim)

from hft_contagion import contagion_chains  # noqa: E402
from hft_data import load_labels, load_window, plan  # noqa: E402

RUN_SH = {"d_model": 256, "d_k": 64, "d_v": 64, "n_layers_lt3": 3, "n_layers_stcgt": 2, "n_layers_arct": 2,
          "n_heads": 4, "cross_trans_heads": 1, "lr": 1e-3}
"""run.sh's command line (train.py's own defaults differ; run.sh is what produced the table)."""
UPSTREAM_BLOBS = {"model.py": "74073acfe2cfe066acd7ddf949ea315c5f769711",
                  "generate_contagionlist.py": "b75486ebc89fd24fafbebd42d55800be6a4de561"}
"""git blob sha1 at AI4Risk/interbank@b23877d8 (checked at start: the port runs upstream's code)."""


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def seed_everything(seed: int) -> None:
    """upstream train.py init(), with the seed as a parameter."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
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


def build(args, device) -> dict:
    p = plan(args.target, args.mode)
    train, test = load_window(args.data_dir, p["train_last"]), load_window(args.data_dir, p["test_last"])
    if train["ids"] != test["ids"]:
        raise RuntimeError("train and test windows disagree on the row order")
    lab = load_labels(args.data_dir, p["train_label"])
    out = {"plan": p, "ids": test["ids"],
           "X": train["x"].to(device), "edge": [e.to(device) for e in train["edges"]],
           "Y": lab["labels"].to(device),
           # upstream passes [T, N] tensors and uses [-1]; only the last step exists here
           "sriskv": lab["sriskv"].unsqueeze(0).to(device), "sriskr": lab["sriskr"].unsqueeze(0).to(device),
           "sriskm": lab["mask"].unsqueeze(0).to(device),
           "C": contagion_chains(args.data_dir, p["train_last"], args.seed).unsqueeze(0).to(device),
           "X_test": test["x"].to(device), "edge_test": [e.to(device) for e in test["edges"]],
           "C_test": contagion_chains(args.data_dir, p["test_last"], args.seed).unsqueeze(0).to(device),
           "files": {"train": train["files"], "test": test["files"]}}
    if p["test_label"] is not None:
        test_lab = load_labels(args.data_dir, p["test_label"])
        out.update(Y_test=test_lab["labels"].to(device), sriskv_test=test_lab["sriskv"].unsqueeze(0).to(device),
                   sriskm_test=test_lab["mask"].unsqueeze(0).to(device))
    return out


def log_probs(model: Model, x, edge, c) -> np.ndarray:
    """Upstream `Model.test`'s forward (eval mode, then back to train mode), keeping log-probs."""
    model.gnn_model.eval()
    with torch.no_grad():
        out, _, _ = model.gnn_model(x, edge, c)
    model.gnn_model.train()
    return out.float().cpu().numpy()


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("protocol", "native"), required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--small", action="store_true", help="tiny model, smoke test only")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="allow a full-size run on the CPU (small test panels only; the record's device says cpu)")
    args = ap.parse_args(argv)
    for name, blob in UPSTREAM_BLOBS.items():
        if git_blob_sha1(HERE / "upstream" / name) != blob:
            raise SystemExit(f"upstream/{name} is not the upstream file")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"{args.mode}_{args.target}_s{args.seed}"
    if stem.with_suffix(".json").exists():
        raise SystemExit(f"{stem}.json exists")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not (args.small or args.allow_cpu):
        raise SystemExit("no GPU visible: a full-size run on the CPU is not what run.sh ran")
    d = build(args, device)
    srisk_labelled = int(d["sriskm"].sum())
    if srisk_labelled == 0:
        # No SRISK in the training label file (FDIC panel): upstream's two SRISK MSE terms would average over
        # nothing and make the loss NaN, so they count as 0 and the SRISK head is not trained. With any
        # SRISK-labelled bank (every development file) upstream's loss runs unchanged.
        _mse = torch.nn.functional.mse_loss

        def _mse_or_zero(a, b, *rest, **kw):
            return a.sum() * 0.0 if a.numel() == 0 else _mse(a, b, *rest, **kw)

        torch.nn.functional.mse_loss = _mse_or_zero
    hp = dict(RUN_SH, **({"d_model": 16, "d_k": 8, "d_v": 8} if args.small else {}))
    hp.update(num_nodes=d["X"].shape[0], in_channels=d["X"].shape[2], time_steps=d["X"].shape[1],
              epochs=args.epochs,
              # upstream: pseudo-labels after epoch 1000 (native); never in the protocol alignment
              semi_epoch=1000 if args.mode == "native" else args.epochs)
    ns = argparse.Namespace(**hp)
    net = HFTCRNet(ns.num_nodes, ns.in_channels, ns.time_steps, ns.d_model, ns.d_k, ns.d_v, ns.n_layers_lt3,
                   ns.n_layers_stcgt, ns.n_layers_arct, ns.n_heads, ns.cross_trans_heads)
    model = Model(net, ns)
    record = {"mode": args.mode, "target": args.target, "seed": args.seed, "epochs": args.epochs,
              "hyperparameters": hp, "plan": d["plan"], "files": d["files"], "started_at_utc": started_at,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "torch": torch.__version__, "upstream_blobs": UPSTREAM_BLOBS,
              "srisk_labelled_banks": srisk_labelled,
              "srisk_loss": "upstream" if srisk_labelled else "zero: no SRISK-labelled bank in the training label file"}
    snapshots, logps, train_mf1 = [], [], []
    srisk_temp = None
    y_train = d["Y"].cpu().numpy()
    for epoch in range(args.epochs):
        model.fit(d["X"], d["edge"], d["Y"], d["C"], d["X_test"][:, -1], d["sriskv"], d["sriskr"], srisk_temp,
                  d["sriskm"], epoch)
        if args.mode == "native":
            report, srisk_temp = model.eval(d["X_test"], d["edge_test"], d["Y_test"], d["C_test"],
                                            d["sriskv_test"], d["sriskm_test"])
        elif (epoch + 1) % args.snapshot_every == 0:
            snapshots.append(epoch + 1)
            logps.append(log_probs(model, d["X_test"], d["edge_test"], d["C_test"]))
            train_mf1.append(macro_f1(log_probs(model, d["X"], d["edge"], d["C"]).argmax(1), y_train))
        if (epoch + 1) % 200 == 0:
            print(json.dumps({"target": args.target, "seed": args.seed, "epoch": epoch + 1,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
    record["seconds"] = time.monotonic() - started
    if args.mode == "native":
        record.update(best_f1=model.b_f1, best_acc=model.b_acc, report=report)
    else:
        stack = np.stack(logps).astype(np.float32)
        if not np.isfinite(stack).all():
            raise RuntimeError("non-finite log-probabilities")
        np.savez_compressed(stem.with_suffix(".npz"), epochs=np.array(snapshots), logp=stack,
                            ids=np.array([int(i) for i in d["ids"]], dtype=np.int64))
        record.update(snapshots=snapshots, train_mf1=train_mf1,
                      npz_sha256=hashlib.sha256(stem.with_suffix(".npz").read_bytes()).hexdigest())
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("mode", "target", "seed", "seconds")}
                     | ({"best_f1": record["best_f1"], "best_acc": record["best_acc"]} if args.mode == "native"
                        else {"last_train_mf1": train_mf1[-1] if train_mf1 else None})), flush=True)
    return record


if __name__ == "__main__":
    main()
