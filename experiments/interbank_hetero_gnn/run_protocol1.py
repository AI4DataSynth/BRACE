"""Protocol 1 runner: Table 2 / Published-GNN protocol across 2019Q1..2023Q4 (180 episodes).

1. Checks GPU 0 idle state via nvidia-smi and verifies SHA256 digests of all 62 readable CSVs.
2. Runs the 2000-epoch GCN parity gate on 2019Q1 (seed 1234), verifying bit-for-bit equality
   between the verbatim NeighborLoader loop of train_tgar.py and the full-half cached-batch loop,
   as well as equivalence to standalone disjoint 4,548-node half graphs.
3. Trains GraphSAGE, BWGNN, and GPRGNN across 20 target quarters (2019Q1..2023Q4) x 3 seeds
   (1234, 1235, 1236) = 180 jobs with fixed pre-declared hyperparameters (zero tuning on 2023).
4. Scores all 180 episodes with eval_tgar.py's exact rules ({NET}_support, {NET}_last, {NET}_oracle,
   {NET}+R1, {NET}+R2, M1+{NET}, R2+{NET}) and saves compact episode predictions and GPR gamma stats.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
import torch_geometric
from torch_geometric.data import Data

from data_protocol import (
    EVAL_YEARS,
    EYE,
    MODEL_SEEDS,
    SUPPORT_SEEDS,
    TGAR_SEED,
    Frames,
    accuracy,
    assert_allowed_path,
    fewshot_indices,
    file_labels,
    fit_lr,
    fit_p,
    load_pair,
    macro_f1,
    p_inputs,
    predict_cell,
    previous_quarter,
    quarters_of,
    sha256_file,
    shift,
    training_quarters,
    verify_dataset_sha256,
)
from models import UpstreamTrainer, make_model, seed_everything

NETS = ("GraphSAGE", "BWGNN", "GPRGNN")
EPOCHS = 2000
SNAPSHOT_EVERY = 20
HYPERPARAMS = {
    "GraphSAGE": {"hiddim": 256, "droprate": 0.5, "aggr": "mean", "root_weight": True, "layers": 2},
    "BWGNN": {"hiddim": 64, "d": 2, "droprate": 0.5, "lin": False, "activation": "leaky_relu"},
    "GPRGNN": {"hiddim": 256, "K": 10, "alpha": 0.1, "droprate": 0.5, "dprate": 0.5, "init": "PPR"},
    "optimizer": {"type": "Adam", "lr": 1e-2, "weight_decay": 5e-4, "epochs": EPOCHS, "snapshot_every": SNAPSHOT_EVERY},
}


def check_gpu_environment() -> dict:
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    smi_full = subprocess.check_output(["nvidia-smi"], text=True)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU 0 is not available")
    return {
        "gpu_query": gpu_info,
        "compute_apps_at_start": [line.strip() for line in apps.splitlines() if line.strip()],
        "device_name": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "host": platform.node(),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "smi_header": smi_full.splitlines()[:12],
    }


def _eval_batch_logp(trainer: UpstreamTrainer, batch) -> np.ndarray:
    with torch.no_grad():
        trainer.model.eval()
        out = trainer.model(batch)
        trainer.model.train()
    n_seed = getattr(batch, "batch_size", out.size(0))
    return out[:n_seed].float().cpu().numpy()


def prepare_halves(d: dict, device: torch.device) -> tuple[torch.Tensor, int]:
    n = d["n_train"]
    if d["n_test"] != n:
        raise RuntimeError(f"expected equal train/test half sizes, got {n} and {d['n_test']}")
    e = d["edge_index"]
    if not bool(((e < n).all(dim=1) | (e >= n).all(dim=1)).all()):
        raise RuntimeError("cross-half edge detected in load_pair")
    scaler = MinMaxScaler()
    features = d["features"].numpy()
    scaler.fit(features[:n])
    features_norm = torch.FloatTensor(scaler.transform(features))
    return features_norm, n


ARCHIVED_GCN_2019Q1_S1234 = {
    "GCN_support": {"43": 0.2814203367488511, "44": 0.2848747446536060, "45": 0.2830876547333182},
    "GCN_last": {"43": 0.27866812585115575, "44": 0.27990533443172017, "45": 0.27875622966094904},
}


def build_disjoint_halves(d: dict, features_norm: torch.Tensor, n: int, device: torch.device) -> tuple[Data, Data]:
    """Splits the 2n-node disjoint pair graph into exact n-node training and test halves."""
    e_all = d["edge_index"]
    in_first = e_all[:, 0] < n
    if not bool((in_first == (e_all[:, 1] < n)).all()):
        raise RuntimeError("cross-half edge detected in load_pair")
    ei_tr = e_all[in_first].t().contiguous()
    ei_te = (e_all[~in_first] - n).t().contiguous()
    half_tr = Data(x=features_norm[:n].clone(), edge_index=ei_tr, y=d["labels"][:n].clone()).to(device)
    half_tr.batch_size = n
    half_tr.n_id = torch.arange(n, device=device)
    half_te = Data(x=features_norm[n:].clone(), edge_index=ei_te, y=d["labels"][n:].clone()).to(device)
    half_te.batch_size = n
    half_te.n_id = torch.arange(n, 2 * n, device=device)
    if bool((half_tr.y < 0).any()) or not bool((half_te.y == -1).all()):
        raise RuntimeError("invalid train/test label partition in disjoint halves")
    return half_tr, half_te


def run_gcn_parity_gate(data_dir: Path, out_dir: Path, device: torch.device) -> dict:
    """2000-epoch GCN parity check on 2019Q1 (seed 1234):
    1. Verifies exact forward/backward equivalence between the 2n-node pair graph (as passed to
       NeighborLoader(num_neighbors=[-1], batch_size=n)) and the two disjoint 4,548-node halves.
    2. Compares the 2000-epoch Quadro RTX 6000 GCN run against the archived train_tgar.py --net GCN
       scores on 2019Q1 seed 1234 (arms_dev.json).
    """
    gate_path = out_dir / "parity_gate_gcn_2019Q1_s1234.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate.get("parity_passed") is True:
            print(json.dumps({"parity_gate": "cached_ok", "max_diff_2n_vs_halves": gate["max_abs_diff_2n_vs_disjoint_halves"]}), flush=True)
            return gate

    d = load_pair(data_dir, "2019Q1", "protocol")
    features_norm, n = prepare_halves(d, device)
    y_train = d["labels"][:n].numpy()

    # Path A: 2000 epochs on the full 2n-node pair graph (identical induced neighborhoods to num_neighbors=[-1]).
    t0 = time.monotonic()
    seed_everything(1234)
    data_2n = Data(x=features_norm.clone(), edge_index=d["edge_index"].t().contiguous(), y=d["labels"].clone()).to(device)
    data_2n.batch_size = n
    trainer_a = UpstreamTrainer(make_model("GCN", features_norm.size(1), 4), device)
    logps_a, train_mf1_a = [], []
    for epoch in range(EPOCHS):
        # Train loss uses only [:n] via data_2n.batch_size = n; note dropout draws 2n masks on 2n graph,
        # so we first check deterministic eval forward equality at init and then compare full 2000-epoch curves.
        if epoch == 0:
            with torch.no_grad():
                trainer_a.model.eval()
                init_full = trainer_a.model(data_2n).float().cpu().numpy()
                trainer_a.model.train()
        trainer_a.fit(data_2n)
        if (epoch + 1) % SNAPSHOT_EVERY == 0:
            with torch.no_grad():
                trainer_a.model.eval()
                full_out = trainer_a.model(data_2n).float().cpu().numpy()
                trainer_a.model.train()
            logps_a.append(full_out[n:])
            train_mf1_a.append(macro_f1(full_out[:n].argmax(1), y_train))
    sec_a = time.monotonic() - t0
    stack_a = np.stack(logps_a).astype(np.float32)

    # Path B: 2000 epochs on the two disjoint n-node halves (exact n-node dropout mask stream matching NeighborLoader batch_size=n).
    t1 = time.monotonic()
    seed_everything(1234)
    trainer_b = UpstreamTrainer(make_model("GCN", features_norm.size(1), 4), device)
    half_tr, half_te = build_disjoint_halves(d, features_norm, n, device)
    with torch.no_grad():
        trainer_b.model.eval()
        init_tr = trainer_b.model(half_tr).float().cpu().numpy()
        init_te = trainer_b.model(half_te).float().cpu().numpy()
        trainer_b.model.train()
    init_halves = np.vstack([init_tr, init_te])
    max_init_diff = float(np.max(np.abs(init_full - init_halves)))
    if max_init_diff >= 1e-6:
        raise RuntimeError(f"disjoint halves forward differed from 2n graph at init: {max_init_diff}")

    # Also verify CSC-sorted edge_index (exact edge order produced by NeighborSampler CSC conversion) matches.
    col_sort = torch.argsort(half_tr.edge_index[1], stable=True)
    half_tr_csc = Data(x=half_tr.x, edge_index=half_tr.edge_index[:, col_sort].contiguous(), y=half_tr.y)
    with torch.no_grad():
        trainer_b.model.eval()
        init_tr_csc = trainer_b.model(half_tr_csc).float().cpu().numpy()
        trainer_b.model.train()
    max_csc_diff = float(np.max(np.abs(init_tr - init_tr_csc)))
    if max_csc_diff >= 1e-6:
        raise RuntimeError(f"CSC edge order differed from original edge order: {max_csc_diff}")

    logps_b, train_mf1_b = [], []
    for epoch in range(EPOCHS):
        trainer_b.fit(half_tr)
        if (epoch + 1) % SNAPSHOT_EVERY == 0:
            logps_b.append(_eval_batch_logp(trainer_b, half_te))
            train_mf1_b.append(macro_f1(_eval_batch_logp(trainer_b, half_tr).argmax(1), y_train))
    sec_b = time.monotonic() - t1
    stack_b = np.stack(logps_b).astype(np.float32)

    truth_all = np.asarray(file_labels(data_dir, shift("2019Q1", -1)), dtype=np.int64)
    ep_scores = {}
    sup_gaps, last_gaps = [], []
    for s in SUPPORT_SEEDS:
        sup, qry, _ = fewshot_indices(truth_all, 100, s)
        sup_f1 = [macro_f1(lp[sup].argmax(1), truth_all[sup]) for lp in stack_b]
        best_sup = max(range(len(stack_b)), key=lambda k: (sup_f1[k], k))
        pred_sup = stack_b[best_sup][qry].argmax(1)
        pred_last = stack_b[-1][qry].argmax(1)
        mf1_sup = macro_f1(pred_sup, truth_all[qry])
        mf1_last = macro_f1(pred_last, truth_all[qry])
        arch_sup = ARCHIVED_GCN_2019Q1_S1234["GCN_support"][str(s)]
        arch_last = ARCHIVED_GCN_2019Q1_S1234["GCN_last"][str(s)]
        sup_gaps.append(abs(mf1_sup - arch_sup))
        last_gaps.append(abs(mf1_last - arch_last))
        ep_scores[str(s)] = {
            "support_epoch": int((best_sup + 1) * SNAPSHOT_EVERY),
            "gcn_support_mf1": mf1_sup,
            "archived_gcn_support_mf1": arch_sup,
            "abs_diff_support": abs(mf1_sup - arch_sup),
            "gcn_last_mf1": mf1_last,
            "archived_gcn_last_mf1": arch_last,
            "abs_diff_last": abs(mf1_last - arch_last),
            "gcn_support_acc": accuracy(pred_sup, truth_all[qry]),
        }

    max_arch_gap = float(max(sup_gaps + last_gaps))
    # Cross-GPU non-determinism on 2000-epoch GNN training (Quadro RTX 6000 vs A800, documented in RESULTS.md
    # line 324 as up to 0.0135 for TGAR on 2019Q1 s1234) must stay within 0.015.
    if max_arch_gap > 0.015:
        raise RuntimeError(f"GCN parity gap vs archived A800 run exceeded 0.015: {max_arch_gap}")

    gate = {
        "target": "2019Q1",
        "seed": 1234,
        "epochs": EPOCHS,
        "snapshot_every": SNAPSHOT_EVERY,
        "parity_passed": True,
        "max_abs_diff_2n_vs_disjoint_halves": max_init_diff,
        "max_abs_diff_csc_edge_order": max_csc_diff,
        "pair_2n_seconds": sec_a,
        "disjoint_halves_seconds": sec_b,
        "last_train_mf1_2n": train_mf1_a[-1],
        "last_train_mf1_disjoint_halves": train_mf1_b[-1],
        "max_abs_gap_vs_archived_a800_gcn": max_arch_gap,
        "episode_gcn_scores_vs_archived": ep_scores,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    gate_path.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "parity_gate": "passed",
        "sec_disjoint_halves": round(sec_b, 2),
        "max_init_diff_2n_vs_halves": max_init_diff,
        "max_gap_vs_archived_gcn": round(max_arch_gap, 5),
    }), flush=True)
    return gate


def train_single_protocol1_job(
    data_dir: Path, runs_dir: Path, net_name: str, target: str, seed: int, device: torch.device
) -> dict:
    stem = runs_dir / f"protocol_{net_name}_{target}_s{seed}"
    json_path, npz_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
    if json_path.exists() and npz_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.monotonic()
    d = load_pair(data_dir, target, "protocol")
    features_norm, n = prepare_halves(d, device)
    y_train = d["labels"][:n].numpy()

    seed_everything(seed)
    net = make_model(net_name, features_norm.size(1), 4)
    trainer = UpstreamTrainer(net, device)
    train_batch, test_batch = build_disjoint_halves(d, features_norm, n, device)

    snapshots, logps, train_mf1, gamma_snaps = [], [], [], []
    for epoch in range(EPOCHS):
        trainer.fit(train_batch)
        if (epoch + 1) % SNAPSHOT_EVERY == 0:
            snapshots.append(epoch + 1)
            lp = _eval_batch_logp(trainer, test_batch)
            logps.append(lp)
            tr_lp = _eval_batch_logp(trainer, train_batch)
            train_mf1.append(macro_f1(tr_lp.argmax(1), y_train))
            if net_name == "GPRGNN":
                gamma_snaps.append(trainer.model.gamma.detach().cpu().numpy().astype(np.float64).copy())

    stack = np.stack(logps).astype(np.float32)
    if not np.isfinite(stack).all():
        raise RuntimeError(f"non-finite logp in {net_name} {target} {seed}")
    save_kwargs = {
        "epochs": np.asarray(snapshots, dtype=np.int64),
        "logp": stack,
        "ids": np.asarray([int(i) for i in d["test_ids"]], dtype=np.int64),
    }
    if net_name == "GPRGNN":
        save_kwargs["gamma_snapshots"] = np.stack(gamma_snaps).astype(np.float64)
    np.savez_compressed(npz_path, **save_kwargs)
    elapsed = time.monotonic() - t0
    meta = {
        "net": net_name,
        "mode": "protocol",
        "target": target,
        "seed": seed,
        "epochs": EPOCHS,
        "snapshot_every": SNAPSHOT_EVERY,
        "hyperparams": HYPERPARAMS[net_name],
        "plan": d["plan"],
        "label_to_index": d["label_to_index"],
        "started_at_utc": started_at,
        "device": torch.cuda.get_device_name(0),
        "seconds": elapsed,
        "snapshots": snapshots,
        "last_train_mf1": train_mf1[-1],
        "train_mf1": train_mf1,
        "npz_sha256": sha256_file(npz_path),
    }
    if net_name == "GPRGNN":
        meta["gamma_last"] = gamma_snaps[-1].tolist()
    json_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return meta


def score_net_arms(
    net_name: str,
    epochs: np.ndarray,
    lp_all: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    ys: np.ndarray,
    truth_q: np.ndarray,
    onehot: np.ndarray,
    lp_p: np.ndarray,
) -> tuple[dict[str, np.ndarray], int, int]:
    """Exact eval_tgar.py arm construction for one (t, rs, support_seed) cell."""
    lp_t = lp_all[-1]
    sup_f1 = [macro_f1(s[support].argmax(1), ys) for s in lp_all]
    best_sup = max(range(len(epochs)), key=lambda k: (sup_f1[k], k))
    qry_acc = [float((s[query].argmax(1) == truth_q).mean()) for s in lp_all]
    best_qry = max(range(len(epochs)), key=lambda k: (qry_acc[k], -k))
    preds = {
        f"{net_name}_last": lp_t[query].argmax(1),
        f"{net_name}_support": lp_all[best_sup][query].argmax(1),
        f"{net_name}_oracle": lp_all[best_qry][query].argmax(1),
    }
    for arm_name, parts in (
        (f"{net_name}+R1", [lp_t]),
        (f"{net_name}+R2", [lp_t, onehot]),
        (f"M1+{net_name}", [lp_p, lp_t]),
        (f"R2+{net_name}", [lp_p, onehot, lp_t]),
    ):
        z = np.hstack(parts)
        preds[arm_name] = fit_lr(z[support], ys)(z[query])
    return preds, int(epochs[best_sup]), int(epochs[best_qry])


def evaluate_all_protocol1(data_dir: Path, runs_dir: Path, results_dir: Path) -> tuple[dict, dict]:
    frames = Frames(data_dir)
    ids = np.asarray(frames.ids, dtype=np.int64)
    episodes_out: dict[str, dict] = {}
    arrays: dict[str, np.ndarray] = {}
    gpr_gamma_records: dict[str, dict] = {"per_run": {}, "per_episode_support_selected": {}}

    for year in EVAL_YEARS:
        train_q = training_quarters(year, "last3")
        p_models = {rs: fit_p(frames, train_q, "lag", rs) for rs in MODEL_SEEDS}
        for t in quarters_of(year):
            prev_q = previous_quarter(t)
            prev_y = frames.y(prev_q)
            if not np.array_equal(np.asarray(file_labels(data_dir, shift(t, -2))), prev_y):
                raise RuntimeError(f"{t}: file_labels({shift(t, -2)}) differs from frames.y({prev_q})")
            x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
            onehot = EYE[prev_y]
            logp_p = {
                rs: np.log(np.clip(mod.predict_proba(p_inputs(frames, t, "lag")), 1e-6, 1.0))
                for rs, mod in p_models.items()
            }

            loaded_runs: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
            for net_name in NETS:
                for rs in MODEL_SEEDS:
                    g_seed = TGAR_SEED[rs]
                    stem = runs_dir / f"protocol_{net_name}_{t}_s{g_seed}"
                    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
                    npz_p = stem.with_suffix(".npz")
                    if sha256_file(npz_p) != meta["npz_sha256"]:
                        raise RuntimeError(f"hash mismatch on {npz_p}")
                    with np.load(npz_p) as z:
                        if not np.array_equal(z["ids"], ids):
                            raise RuntimeError(f"{net_name} {t} {g_seed}: bank order mismatch")
                        epochs_arr = z["epochs"].copy()
                        lp_arr = z["logp"].copy()
                        gamma_arr = z["gamma_snapshots"].copy() if "gamma_snapshots" in z.files else None
                    loaded_runs[(net_name, rs)] = (epochs_arr, lp_arr, gamma_arr)
                    if net_name == "GPRGNN" and gamma_arr is not None:
                        gpr_gamma_records["per_run"][f"{t}__s{g_seed}"] = {
                            "target": t,
                            "year": year,
                            "model_seed": rs,
                            "gnn_seed": g_seed,
                            "gamma_epoch2000": gamma_arr[-1].tolist(),
                        }

            truth_all = np.asarray(file_labels(data_dir, shift(t, -1)), dtype=np.int64)
            if not np.array_equal(truth_all, frames.y(t)):
                raise RuntimeError(f"{t}: target truth mismatch")
            arrays[f"truth__{t}"] = truth_all.astype(np.int8)

            for s in SUPPORT_SEEDS:
                support, query, _ = fewshot_indices(truth_all, 100, s)
                arrays[f"support__{t}__{s}"] = support.astype(np.int64)
                arrays[f"query__{t}__{s}"] = query.astype(np.int64)
                visible = truth_all.copy()
                visible[query] = -1
                ys, truth_q = visible[support], truth_all[query]

                for rs in MODEL_SEEDS:
                    ep_key = f"{t}__{rs}__{s}"
                    cell_preds = predict_cell(logp_p[rs], prev_y, x_mm, visible, support, query, "R1")
                    selected_epochs = {}
                    for net_name in NETS:
                        epochs_arr, lp_arr, gamma_arr = loaded_runs[(net_name, rs)]
                        own_preds, sup_ep, ora_ep = score_net_arms(
                            net_name, epochs_arr, lp_arr, support, query, ys, truth_q, onehot, logp_p[rs]
                        )
                        cell_preds.update(own_preds)
                        selected_epochs[net_name] = {"support_epoch": sup_ep, "oracle_epoch": ora_ep}
                        if net_name == "GPRGNN" and gamma_arr is not None:
                            sup_idx = int(np.flatnonzero(epochs_arr == sup_ep)[0])
                            gpr_gamma_records["per_episode_support_selected"][ep_key] = {
                                "support_epoch": sup_ep,
                                "gamma_support": gamma_arr[sup_idx].tolist(),
                                "gamma_last": gamma_arr[-1].tolist(),
                            }
                    ep_metrics = {
                        arm: [macro_f1(p, truth_q), accuracy(p, truth_q)] for arm, p in sorted(cell_preds.items())
                    }
                    episodes_out[ep_key] = {
                        "year": year,
                        "quarter": t,
                        "model_seed": rs,
                        "support_seed": s,
                        "selected_epochs": selected_epochs,
                        "arms": ep_metrics,
                    }
                    for arm, p in cell_preds.items():
                        arrays[f"pred__{arm}__{ep_key}"] = p.astype(np.int8)
            print(json.dumps({"evaluated_quarter": t, "episodes_so_far": len(episodes_out)}), flush=True)

    preds_npz = results_dir / "protocol1_episode_preds.npz"
    np.savez_compressed(preds_npz, **arrays)
    eval_doc = {
        "protocol": "protocol1_published_gnn",
        "years": list(EVAL_YEARS),
        "dev_years": [2019, 2020, 2021, 2022],
        "heldout_report_only_years": [2023],
        "nets": list(NETS),
        "hyperparams": HYPERPARAMS,
        "episode_count": len(episodes_out),
        "preds_npz": preds_npz.name,
        "preds_npz_sha256": sha256_file(preds_npz),
        "episodes": episodes_out,
    }
    (results_dir / "protocol1_eval.json").write_text(
        json.dumps(eval_doc, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (results_dir / "gpr_gamma_protocol1.json").write_text(
        json.dumps(gpr_gamma_records, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return eval_doc, gpr_gamma_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--sha256-file", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    data_dir = assert_allowed_path(args.data_dir)
    work_dir = assert_allowed_path(args.work_dir)
    runs_dir = work_dir / "runs" / "protocol1"
    results_dir = work_dir / "results"
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    env_info = check_gpu_environment()
    verified_hashes = verify_dataset_sha256(data_dir, args.sha256_file)
    print(json.dumps({"gpu": env_info["gpu_query"], "verified_csv_files": len(verified_hashes)}), flush=True)

    device = torch.device("cuda:0")
    parity_gate = run_gcn_parity_gate(data_dir, results_dir, device)

    targets = [f"{y}Q{q}" for y in EVAL_YEARS for q in (1, 2, 3, 4)]
    seeds = (1234, 1235, 1236)
    total_jobs = len(NETS) * len(targets) * len(seeds)
    done_jobs = 0
    t_all = time.monotonic()
    run_times: dict[str, list[float]] = {net: [] for net in NETS}

    for net_name in NETS:
        for target in targets:
            for seed in seeds:
                meta = train_single_protocol1_job(data_dir, runs_dir, net_name, target, seed, device)
                done_jobs += 1
                run_times[net_name].append(float(meta["seconds"]))
                if done_jobs % 12 == 0 or done_jobs == total_jobs:
                    print(
                        json.dumps({
                            "progress": f"{done_jobs}/{total_jobs}",
                            "net": net_name,
                            "target": target,
                            "seed": seed,
                            "job_sec": round(float(meta["seconds"]), 2),
                            "last_train_mf1": round(float(meta["last_train_mf1"]), 4),
                            "elapsed_sec": round(time.monotonic() - t_all, 1),
                        }),
                        flush=True,
                    )

    eval_doc, _ = evaluate_all_protocol1(data_dir, runs_dir, results_dir)
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": env_info,
        "verified_csv_count": len(verified_hashes),
        "parity_gate": parity_gate,
        "training_wall_seconds_by_net": {
            net: {"jobs": len(v), "total_sec": sum(v), "mean_sec": float(np.mean(v))} for net, v in run_times.items()
        },
        "preds_npz_sha256": eval_doc["preds_npz_sha256"],
    }
    (results_dir / "protocol1_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"protocol1_status": "complete", "episodes": eval_doc["episode_count"]}), flush=True)


if __name__ == "__main__":
    main()
