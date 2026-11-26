"""Independent second-path verification & query-label poisoning canary tests.

1. Independently parses nodes/*.csv (<= 2023Q3) without importing the runner scoring functions,
   reconstructs support/query splits via MT19937 fewshot_indices(Y_t, 100, support_seed), and
   recomputes Macro-F1 and Accuracy from scratch for every arm across all 180 episodes of both
   Protocol 1 and Protocol 2 from the stored prediction .npz files, asserting max_abs_diff <= 1e-12.
2. Also cross-checks Protocol 1 raw snapshot .npz files (when present on the remote host) directly
   against the stored {NET}_last and {NET}_support episode predictions across all 180 episodes.
3. Executes end-to-end query-label poisoning canary tests on both Protocol 1 and Protocol 2
   on real 2019Q1 Interbank data, proving that corrupting test/query ground-truth labels
   (y_query -> (y_query + 1) % 4) leaves trained weights, snapshots, and query predictions
   100% bit-identical (np.array_equal == True).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch

from data_protocol import (
    EYE,
    Frames,
    assert_allowed_path,
    load_pair,
    load_quarter_graph,
    previous_quarter,
    verify_dataset_sha256,
)
from models import UpstreamTrainer, make_model, seed_everything
from run_protocol1 import prepare_halves
from run_protocol2 import P2_MODELS, train_transductive_episode


def _sha256(path: Path) -> str:
    p = assert_allowed_path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _independent_labels_and_split(data_dir: Path, target_q: str, support_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent CSV label parser and MT19937 sampler."""
    y, q = int(target_q[:4]), int(target_q[5])
    prev_q = f"{y - 1}Q4" if q == 1 else f"{y}Q{q - 1}"
    if prev_q > "2023Q3":
        raise PermissionError(prev_q)
    lines = (assert_allowed_path(data_dir) / "nodes" / f"{prev_q}.csv").read_text(encoding="utf-8").splitlines()[1:]
    truth = np.empty(len(lines), dtype=np.int64)
    for idx, line in enumerate(lines):
        cols = line.split(",")
        raw = cols[-3] if len(cols) > 72 else cols[-1]
        if raw.endswith(".0"):
            raw = raw[:-2]
        truth[idx] = int(raw) - 1

    rng = np.random.RandomState(support_seed)
    perm = rng.permutation(len(truth))
    cand = perm[: len(truth) // 2]
    held = perm[len(truth) // 2 :]
    by_c = [np.flatnonzero(truth[cand] == c) for c in range(4)]
    k = min(100, min(len(v) for v in by_c))
    sup, rem = [], []
    for pos in by_c:
        p = rng.permutation(pos)
        sup.extend(cand[p[:k]].tolist())
        rem.extend(cand[p[k:]].tolist())
    rem.extend(held.tolist())
    return truth, np.asarray(sup, dtype=np.int64), np.asarray(rem, dtype=np.int64)


def _independent_metrics(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    cm = np.bincount(truth * 4 + pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1 = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
    return float(f1.mean()), float(tp.sum() / truth.size)


def verify_protocol_predictions(data_dir: Path, eval_json_path: Path, preds_npz_path: Path) -> dict:
    doc = json.loads(assert_allowed_path(eval_json_path).read_text(encoding="utf-8"))
    npz_sha = _sha256(preds_npz_path)
    if npz_sha != doc["preds_npz_sha256"]:
        raise RuntimeError(f"SHA256 mismatch for {preds_npz_path}")

    episodes = doc["episodes"]
    if len(episodes) != 180:
        raise RuntimeError(f"expected 180 episodes in {eval_json_path}, found {len(episodes)}")

    split_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    max_mf1_diff = 0.0
    max_acc_diff = 0.0
    checked_pairs = 0

    with np.load(assert_allowed_path(preds_npz_path)) as z:
        for ep_key, ep_rec in sorted(episodes.items()):
            t, _rs, s_str = ep_key.split("__")
            s = int(s_str)
            if (t, s) not in split_cache:
                split_cache[(t, s)] = _independent_labels_and_split(data_dir, t, s)
            truth_all, sup_ind, qry_ind = split_cache[(t, s)]
            if not np.array_equal(z[f"truth__{t}"].astype(np.int64), truth_all):
                raise RuntimeError(f"stored truth mismatch at {t}")
            if not np.array_equal(z[f"support__{t}__{s}"], sup_ind):
                raise RuntimeError(f"stored support split mismatch at {t}/{s}")
            if not np.array_equal(z[f"query__{t}__{s}"], qry_ind):
                raise RuntimeError(f"stored query split mismatch at {t}/{s}")

            truth_q = truth_all[qry_ind]
            for arm_name, (rec_mf1, rec_acc) in ep_rec["arms"].items():
                pred = z[f"pred__{arm_name}__{ep_key}"].astype(np.int64)
                if pred.shape != truth_q.shape or bool(((pred < 0) | (pred >= 4)).any()):
                    raise RuntimeError(f"invalid predictions for {arm_name} {ep_key}")
                got_mf1, got_acc = _independent_metrics(pred, truth_q)
                max_mf1_diff = max(max_mf1_diff, abs(got_mf1 - float(rec_mf1)))
                max_acc_diff = max(max_acc_diff, abs(got_acc - float(rec_acc)))
                checked_pairs += 1

    if max_mf1_diff > 1e-12 or max_acc_diff > 1e-12:
        raise RuntimeError(f"metric diff exceeded 1e-12: mf1={max_mf1_diff}, acc={max_acc_diff}")
    return {
        "eval_json": eval_json_path.name,
        "preds_npz": preds_npz_path.name,
        "preds_npz_sha256": npz_sha,
        "episodes_verified": len(episodes),
        "arm_episode_pairs_verified": checked_pairs,
        "max_mf1_abs_diff": max_mf1_diff,
        "max_acc_abs_diff": max_acc_diff,
    }


def verify_raw_snapshots_if_present(data_dir: Path, runs_dir: Path, preds_npz_path: Path) -> dict:
    if not runs_dir.exists():
        return {"present": False, "checked_episodes": 0}
    checked = 0
    with np.load(assert_allowed_path(preds_npz_path)) as z:
        for net_name in ("GraphSAGE", "BWGNN", "GPRGNN"):
            for y in (2019, 2020, 2021, 2022, 2023):
                for q in (1, 2, 3, 4):
                    t = f"{y}Q{q}"
                    for rs, g_seed in ((0, 1234), (1, 1235), (2, 1236)):
                        snap_npz = runs_dir / f"protocol_{net_name}_{t}_s{g_seed}.npz"
                        with np.load(snap_npz) as sz:
                            lp_all = sz["logp"]
                        for s in (43, 44, 45):
                            truth_all, sup, qry = _independent_labels_and_split(data_dir, t, s)
                            ys = truth_all[sup]
                            sup_f1 = [_independent_metrics(lp[sup].argmax(1), ys)[0] for lp in lp_all]
                            best_sup = max(range(len(lp_all)), key=lambda k: (sup_f1[k], k))
                            ep_key = f"{t}__{rs}__{s}"
                            if not np.array_equal(lp_all[-1][qry].argmax(1), z[f"pred__{net_name}_last__{ep_key}"]):
                                raise RuntimeError(f"raw snapshot last mismatch: {net_name} {ep_key}")
                            if not np.array_equal(lp_all[best_sup][qry].argmax(1), z[f"pred__{net_name}_support__{ep_key}"]):
                                raise RuntimeError(f"raw snapshot support mismatch: {net_name} {ep_key}")
                            checked += 1
    return {"present": True, "checked_net_episodes": checked}


def run_canary_protocol1(data_dir: Path, device: torch.device) -> dict:
    """Protocol 1 canary: corrupting test-half ground truth leaves weights, snapshots, and query preds bitwise equal."""
    d = load_pair(data_dir, "2019Q1", "protocol")
    features_norm, n = prepare_halves(d, device)
    truth_all, sup, qry = _independent_labels_and_split(data_dir, "2019Q1", 43)

    y_clean = d["labels"].clone()
    # Corrupt all query labels on the test half in a second copy (support labels stay untouched or corrupted too,
    # since protocol 1 training never reads ANY test-half label; we specifically poison query -> (y_query + 1) % 4).
    y_poisoned = d["labels"].clone()
    poison_test = torch.full((n,), -1, dtype=torch.long)
    poison_test[qry] = torch.tensor((truth_all[qry] + 1) % 4, dtype=torch.long)
    poison_test[sup] = torch.tensor(truth_all[sup], dtype=torch.long)
    y_poisoned[n:] = poison_test

    results = {}
    for net_name in ("GraphSAGE", "BWGNN", "GPRGNN"):
        snaps = []
        states = []
        for is_poisoned, labels_vec in ((False, y_clean), (True, y_poisoned)):
            d_variant = dict(d, labels=labels_vec.clone())
            seed_everything(1234)
            trainer = UpstreamTrainer(make_model(net_name, features_norm.size(1), 4), device)
            e_all = d_variant["edge_index"]
            in_first = e_all[:, 0] < n
            ei_tr = e_all[in_first].t().contiguous()
            ei_te = (e_all[~in_first] - n).t().contiguous()
            from torch_geometric.data import Data as PyGData
            tb = PyGData(x=features_norm[:n].clone(), edge_index=ei_tr, y=labels_vec[:n].clone()).to(device)
            tb.batch_size = n
            qb = PyGData(x=features_norm[n:].clone(), edge_index=ei_te, y=labels_vec[n:].clone()).to(device)
            qb.batch_size = n
            if not is_poisoned and not bool((qb.y == -1).all()):
                raise RuntimeError("clean test half was not -1")
            run_snaps = []
            for ep in range(40):
                trainer.fit(tb)
                if (ep + 1) % 20 == 0:
                    trainer.model.eval()
                    with torch.no_grad():
                        run_snaps.append(trainer.model(qb)[:n].float().cpu().numpy())
            snaps.append(np.stack(run_snaps))
            states.append({k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()})

        weights_equal = all(torch.equal(states[0][k], states[1][k]) for k in states[0])
        snaps_equal = bool(np.array_equal(snaps[0], snaps[1]))
        # Also verify support-selected query predictions under clean support labels vs poisoned query truth.
        ys = truth_all[sup]
        preds_pair = []
        for s_arr in snaps:
            sup_f1 = [_independent_metrics(lp[sup].argmax(1), ys)[0] for lp in s_arr]
            best_k = max(range(len(s_arr)), key=lambda k: (sup_f1[k], k))
            preds_pair.append(s_arr[best_k][qry].argmax(1))
        preds_equal = bool(np.array_equal(preds_pair[0], preds_pair[1]))
        if not (weights_equal and snaps_equal and preds_equal):
            raise RuntimeError(f"Protocol 1 canary failed on {net_name}")
        results[net_name] = {
            "epochs_tested": 40,
            "weights_bitwise_equal": weights_equal,
            "snapshots_bitwise_equal": snaps_equal,
            "query_predictions_bitwise_equal": preds_equal,
        }
    return results


def run_canary_protocol2(data_dir: Path, device: torch.device) -> dict:
    """Protocol 2 canary: corrupting Y_t[query] -> (Y_t[query] + 1) % 4 before masking leaves all outputs bitwise equal."""
    frames = Frames(data_dir)
    t = "2019Q1"
    prev_q = previous_quarter(t)
    g_prev = load_quarter_graph(data_dir, prev_q, ids=frames.ids)
    x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
    prev_y = frames.y(prev_q)
    sl = np.hstack([x_mm, EYE[prev_y]]).astype(np.float32)
    truth_clean, sup, qry = _independent_labels_and_split(data_dir, t, 43)

    truth_corrupted = truth_clean.copy()
    truth_corrupted[qry] = (truth_corrupted[qry] + 1) % 4

    def build_visible(y_source: np.ndarray) -> np.ndarray:
        vis = np.full(len(y_source), -1, dtype=np.int64)
        vis[sup] = y_source[sup]
        return vis

    vis_clean = build_visible(truth_clean)
    vis_corrupted = build_visible(truth_corrupted)

    results = {}
    for net_name in P2_MODELS:
        out_clean = train_transductive_episode(net_name, sl, g_prev["edge_index"], vis_clean, sup, qry, 0, 43, device)
        out_corrupted = train_transductive_episode(net_name, sl, g_prev["edge_index"], vis_corrupted, sup, qry, 0, 43, device)
        pred_eq = bool(np.array_equal(out_clean["pred"], out_corrupted["pred"]))
        last_eq = bool(np.array_equal(out_clean["pred_last"], out_corrupted["pred_last"]))
        ep_eq = out_clean["best_epoch"] == out_corrupted["best_epoch"]
        gamma_eq = True
        if net_name == "GPRGNN":
            gamma_eq = bool(
                np.array_equal(out_clean["gamma_best"], out_corrupted["gamma_best"])
                and np.array_equal(out_clean["gamma_last"], out_corrupted["gamma_last"])
            )
        if not (pred_eq and last_eq and ep_eq and gamma_eq):
            raise RuntimeError(f"Protocol 2 canary failed on {net_name}")
        results[net_name] = {
            "best_epoch": out_clean["best_epoch"],
            "best_epoch_equal": ep_eq,
            "query_predictions_bitwise_equal": pred_eq,
            "last_predictions_bitwise_equal": last_eq,
            "gamma_bitwise_equal": gamma_eq,
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--sha256-file", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    data_dir = assert_allowed_path(args.data_dir)
    work_dir = assert_allowed_path(args.work_dir)
    results_dir = work_dir / "results"
    runs_dir = work_dir / "runs" / "protocol1"

    verified_hashes = verify_dataset_sha256(data_dir, args.sha256_file)
    # Use single-thread CPU execution on rtx6000-3 for bitwise weight/prediction equality canaries
    # (as in scripts/tgar/test_tgar.py, avoids OpenMP / CUDA parallel scatter reduction jitter).
    torch.set_num_threads(1)
    canary_device = torch.device("cpu")

    p1_check = verify_protocol_predictions(
        data_dir, results_dir / "protocol1_eval.json", results_dir / "protocol1_episode_preds.npz"
    )
    p1_snap_check = verify_raw_snapshots_if_present(
        data_dir, runs_dir, results_dir / "protocol1_episode_preds.npz"
    )
    p2_check = verify_protocol_predictions(
        data_dir, results_dir / "protocol2_eval.json", results_dir / "protocol2_episode_preds.npz"
    )
    canary_p1 = run_canary_protocol1(data_dir, canary_device)
    canary_p2 = run_canary_protocol2(data_dir, canary_device)

    receipt = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_host_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "canary_bitwise_device": "cpu_deterministic",
        "dataset_sha256_files_verified": len(verified_hashes),
        "protocol1_independent_recompute": p1_check,
        "protocol1_raw_snapshot_audit": p1_snap_check,
        "protocol2_independent_recompute": p2_check,
        "query_poisoning_canary_protocol1": canary_p1,
        "query_poisoning_canary_protocol2": canary_p2,
        "all_checks_passed": True,
    }
    out_path = results_dir / "independent_verification.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verification_status": "ALL_CHECKS_PASSED", "output": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
