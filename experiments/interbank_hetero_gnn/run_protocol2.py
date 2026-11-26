"""Protocol 2 runner: Transductive support-trained few-shot GNNs on G_{t-1} with 74-dim sl inputs.

Evaluates MLP (graph-free 2-layer 256-dim baseline), GCN, GraphSAGE, BWGNN, and GPRGNN across all
180 episodes (2019-2022 dev 144 episodes + 2023 post-hoc report-only 36 episodes, fixed hyperparameters
with zero tuning on 2023):
  - Graph: G_{t-1} (4,548 nodes, undirected edges from edge_{t-1}.csv)
  - Node features: sl = [MinMaxScaler().fit_transform(X_{t-1}), onehot(Y_{t-1})] (74 cols)
  - Support split: 80% sup_train / 20% sup_val stratified by Y_t[S_t], seed = 1000 * model_seed + support_seed
  - Query labels Y_t[Q_t] masked to -1 and excluded from training and validation
  - Optimizer: Adam(lr=1e-2, weight_decay=5e-4), 300 epochs, class-balanced nll_loss on sup_train,
    best sup_val Macro-F1 checkpoint (ties -> later epoch) evaluated on Q_t.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from data_protocol import (
    EVAL_YEARS,
    EYE,
    MODEL_SEEDS,
    SUPPORT_SEEDS,
    Frames,
    accuracy,
    assert_allowed_path,
    fewshot_indices,
    fit_lr,
    load_quarter_graph,
    macro_f1,
    previous_quarter,
    quarters_of,
    sha256_file,
    verify_dataset_sha256,
)
from models import make_model, seed_everything
from run_protocol1 import check_gpu_environment

P2_MODELS = ("MLP", "GCN", "GraphSAGE", "BWGNN", "GPRGNN")
P2_EPOCHS = 300
P2_LR = 1e-2
P2_WEIGHT_DECAY = 5e-4


def split_support_stratified(
    support: np.ndarray, visible_y: np.ndarray, model_seed: int, support_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    ys = visible_y[support]
    if (ys < 0).any():
        raise ValueError("support labels contain masked values")
    split_seed = 1000 * model_seed + support_seed
    sup_tr, sup_va = train_test_split(
        support, test_size=0.2, stratify=ys, random_state=split_seed
    )
    return np.asarray(sup_tr, dtype=np.int64), np.asarray(sup_va, dtype=np.int64)


def train_transductive_episode(
    net_name: str,
    sl_features: np.ndarray,
    edge_index_np: np.ndarray,
    visible_y: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    model_seed: int,
    support_seed: int,
    device: torch.device,
) -> dict:
    """Trains one transductive episode using only visible_y[support]; query entries in visible_y must be -1."""
    if not bool((visible_y[query] == -1).all()):
        raise RuntimeError("query labels must be masked to -1 before transductive training")
    sup_train, sup_val = split_support_stratified(support, visible_y, model_seed, support_seed)
    y_tr_np = visible_y[sup_train]
    y_va_np = visible_y[sup_val]
    if (y_tr_np < 0).any() or (y_va_np < 0).any():
        raise RuntimeError("masked label leaked into support split")

    counts = np.bincount(y_tr_np, minlength=4).astype(np.float64)
    if (counts <= 0).any():
        raise RuntimeError(f"empty class in sup_train: {counts}")
    class_weights = torch.tensor(len(y_tr_np) / (4.0 * counts), dtype=torch.float32, device=device)

    run_seed = 10000 + 1000 * model_seed + support_seed
    seed_everything(run_seed)
    data = Data(
        x=torch.tensor(sl_features, dtype=torch.float32, device=device),
        edge_index=torch.tensor(edge_index_np, dtype=torch.long, device=device).contiguous(),
    )
    sup_tr_t = torch.tensor(sup_train, dtype=torch.long, device=device)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long, device=device)

    model = make_model(net_name, sl_features.shape[1], 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=P2_LR, weight_decay=P2_WEIGHT_DECAY)

    best_val_mf1 = -1.0
    best_epoch = 0
    best_query_pred: np.ndarray | None = None
    best_gamma: np.ndarray | None = None
    last_query_pred: np.ndarray | None = None
    last_gamma: np.ndarray | None = None

    for ep in range(1, P2_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[sup_tr_t], y_tr_t, weight=class_weights)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            lp = model(data)
            val_pred = lp[sup_val].argmax(dim=1).cpu().numpy()
            val_mf1 = macro_f1(val_pred, y_va_np)
            if val_mf1 >= best_val_mf1:
                best_val_mf1 = val_mf1
                best_epoch = ep
                best_query_pred = lp[query].argmax(dim=1).cpu().numpy().astype(np.int8)
                if net_name == "GPRGNN":
                    best_gamma = model.gamma.detach().cpu().numpy().astype(np.float64).copy()
            if ep == P2_EPOCHS:
                last_query_pred = lp[query].argmax(dim=1).cpu().numpy().astype(np.int8)
                if net_name == "GPRGNN":
                    last_gamma = model.gamma.detach().cpu().numpy().astype(np.float64).copy()

    assert best_query_pred is not None and last_query_pred is not None
    res = {
        "best_epoch": best_epoch,
        "best_val_mf1": float(best_val_mf1),
        "pred": best_query_pred,
        "pred_last": last_query_pred,
    }
    if net_name == "GPRGNN":
        res["gamma_best"] = best_gamma
        res["gamma_last"] = last_gamma
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--sha256-file", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    data_dir = assert_allowed_path(args.data_dir)
    work_dir = assert_allowed_path(args.work_dir)
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    env_info = check_gpu_environment()
    verified_hashes = verify_dataset_sha256(data_dir, args.sha256_file)
    device = torch.device("cuda:0")
    frames = Frames(data_dir)

    episodes_out: dict[str, dict] = {}
    arrays: dict[str, np.ndarray] = {}
    gpr_gamma_p2: dict[str, dict] = {}
    model_wall_sec: dict[str, float] = {m: 0.0 for m in P2_MODELS}
    t_start = time.monotonic()

    for year in EVAL_YEARS:
        for t in quarters_of(year):
            prev_q = previous_quarter(t)
            g_prev = load_quarter_graph(data_dir, prev_q, ids=frames.ids)
            x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
            prev_y = frames.y(prev_q)
            sl = np.hstack([x_mm, EYE[prev_y]]).astype(np.float32)
            sl_f64 = np.hstack([x_mm, EYE[prev_y]])
            truth_all = frames.y(t)
            arrays[f"truth__{t}"] = truth_all.astype(np.int8)

            for s in SUPPORT_SEEDS:
                support, query, _ = fewshot_indices(truth_all, 100, s)
                arrays[f"support__{t}__{s}"] = support.astype(np.int64)
                arrays[f"query__{t}__{s}"] = query.astype(np.int64)
                visible_y = np.full(len(truth_all), -1, dtype=np.int64)
                visible_y[support] = truth_all[support]
                truth_q = truth_all[query]

                # Deterministic graph-free tabular reference arms on identical sl/prev inputs.
                pred_pers = prev_y[query].astype(np.int8)
                pred_suplr = fit_lr(sl_f64[support], visible_y[support], balanced=True, scale=False)(sl_f64[query]).astype(np.int8)

                for rs in MODEL_SEEDS:
                    ep_key = f"{t}__{rs}__{s}"
                    arm_scores: dict[str, list[float]] = {
                        "persistence": [macro_f1(pred_pers, truth_q), accuracy(pred_pers, truth_q)],
                        "support_LR": [macro_f1(pred_suplr, truth_q), accuracy(pred_suplr, truth_q)],
                    }
                    arrays[f"pred__persistence__{ep_key}"] = pred_pers
                    arrays[f"pred__support_LR__{ep_key}"] = pred_suplr
                    ep_meta: dict[str, dict] = {}

                    for net_name in P2_MODELS:
                        t_m = time.monotonic()
                        out = train_transductive_episode(
                            net_name, sl, g_prev["edge_index"], visible_y, support, query, rs, s, device
                        )
                        model_wall_sec[net_name] += time.monotonic() - t_m
                        pred_best = out["pred"]
                        pred_last = out["pred_last"]
                        arm_scores[net_name] = [macro_f1(pred_best, truth_q), accuracy(pred_best, truth_q)]
                        arm_scores[f"{net_name}_last"] = [macro_f1(pred_last, truth_q), accuracy(pred_last, truth_q)]
                        arrays[f"pred__{net_name}__{ep_key}"] = pred_best
                        arrays[f"pred__{net_name}_last__{ep_key}"] = pred_last
                        ep_meta[net_name] = {"best_epoch": out["best_epoch"], "best_val_mf1": out["best_val_mf1"]}
                        if net_name == "GPRGNN":
                            gpr_gamma_p2[ep_key] = {
                                "year": year,
                                "quarter": t,
                                "model_seed": rs,
                                "support_seed": s,
                                "best_epoch": out["best_epoch"],
                                "gamma_best": out["gamma_best"].tolist(),
                                "gamma_last": out["gamma_last"].tolist(),
                            }

                    episodes_out[ep_key] = {
                        "year": year,
                        "quarter": t,
                        "model_seed": rs,
                        "support_seed": s,
                        "selection": ep_meta,
                        "arms": arm_scores,
                    }
            print(
                json.dumps({
                    "protocol2_quarter": t,
                    "episodes_done": len(episodes_out),
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                }),
                flush=True,
            )

    preds_npz = results_dir / "protocol2_episode_preds.npz"
    np.savez_compressed(preds_npz, **arrays)
    eval_doc = {
        "protocol": "protocol2_transductive_sl",
        "years": list(EVAL_YEARS),
        "dev_years": [2019, 2020, 2021, 2022],
        "heldout_report_only_years": [2023],
        "models": list(P2_MODELS),
        "hyperparams": {
            "features": "sl = [MinMax(X_{t-1}), onehot(Y_{t-1})] (74 cols)",
            "graph": "undirected G_{t-1} from edge_{t-1}.csv",
            "support_split": "80% train / 20% val stratified by Y_t[S_t], seed = 1000*model_seed + support_seed",
            "epochs": P2_EPOCHS,
            "optimizer": "Adam(lr=1e-2, weight_decay=5e-4)",
            "loss": "class-balanced F.nll_loss on sup_train",
            "checkpoint_selection": "best sup_val Macro-F1 (ties -> later epoch)",
        },
        "environment": env_info,
        "verified_csv_count": len(verified_hashes),
        "wall_seconds_by_model": model_wall_sec,
        "total_wall_seconds": time.monotonic() - t_start,
        "episode_count": len(episodes_out),
        "preds_npz": preds_npz.name,
        "preds_npz_sha256": sha256_file(preds_npz),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "episodes": episodes_out,
    }
    (results_dir / "protocol2_eval.json").write_text(
        json.dumps(eval_doc, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (results_dir / "gpr_gamma_protocol2.json").write_text(
        json.dumps(gpr_gamma_p2, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"protocol2_status": "complete", "episodes": len(episodes_out)}), flush=True)


if __name__ == "__main__":
    main()
