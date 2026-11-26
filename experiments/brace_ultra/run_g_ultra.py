"""BRACE-Ultra (BRACE-v4) Formal Evaluation on Protocol G (SignGAD 1%/49.5%/49.5% Refit Split, 10 Seeds).

Strictly mirrors the Protocol G boundary in `gad_v3/{protocol.py, runtime.py, formal.py}`:
1. Fixed split (`seed=42` train/val/test, `seed=59` val -> 50% refit + 50% calibration; `fit = train U refit`),
   verified bit-for-bit by SHA256 against the archived Protocol G masks (`a2_g_masks.npz`).
2. Stage-1 label firewall: `calibration` and `test` labels are overwritten with `-1` before any Stage-1 function runs.
3. Exact D24 OOF plan: `mixture_ids = stratified_cap(fit, labels, 20000, seed)` with 5-fold `StratifiedKFold(seed)`;
   each OOF fold fits on `available = fit \\ held_ids` (`context_cap = 10000` on Amazon/YelpChi/T-Finance, `1024` on T-Social).
4. Exact Protocol G Stage-2 rule (`gad_v3/formal.py` lines 24-30):
   - Simplex mixture weights (`KKT <= 1e-7`) and BCTS (`grad <= 1e-6`) are fit strictly on `fit` OOF (`val=None, y_val=None`).
   - Only active KKT support components (`w_m > 0`) are queried on `calibration U test` (mathematically bit-identical to
     querying zero-weight components).
   - Macro-F1 decision threshold is selected on `calibration` (`find_threshold(y_calibration, p_calibration)`),
     and `test` is scored once.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metrics_v4 import find_threshold, score_all, summarize_seeds
from models_v4 import ComponentSpec, build_estimator
from run_s_dev import default_assets
from solver_v4 import predict_from_fit, solve_weights_and_bcts
from views_v4 import VIEW_NAMES

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")
G_SEEDS = tuple(range(10))
MIXTURE_CAP = 20000
DEFAULT_CONTEXT_CAP = 10000
TSOCIAL_CONTEXT_CAP = 1024
ET_TRAINING_CAP = 100000

# Pinned SHA256 digests from archived `gad_v3/formal/retrieved/records/G/{ds}/C4/seed0/record.json`
EXPECTED_G_MASK_SHA256 = {
    "amazon": {
        "train_ids": "058bb74dad393fba73fef00bd9af136fb51fc4f89fceed74a3613876d52bfc11",
        "val_ids": "6f798b6fd5d55f21575b65ee6e47f14845923ca0d16d591dab87c793900c3fb0",
        "test_ids": "1de1547509caffeb3510dd9a89b3b0e41db615bf15514f74622006cce7066aab",
        "fit_ids": "d5615054f3cfe73673cf14eb52c919e73d5732f16cbc0b99b6054d6687067c3b",
        "calibration_ids": "88757bcee22c023733f37ba7e8a73e53cd97a61a74a3d489c3c1c366ce4c312e",
    },
    "yelp": {
        "train_ids": "369f4e4e8bf3c2c17e3695b490fb908e7469cc168d593d6914bcb4ae6d27b446",
        "val_ids": "bd15725755bc550faaa3d3e4cf383a65eca67fee8d33627ddfde52d700e16620",
        "test_ids": "8a2c9e4d491b9a1366ec0780181c4b9dedff67c731ea09ddc02781135d7a097e",
        "fit_ids": "0996c58acb315384849e291460da0bb9699eeecbe9e20c668a3a5040ad6e309c",
        "calibration_ids": "8449ab8ac6d334226e467014afc43a7fdda0d8667b0feab2cd21f123f3976be6",
    },
    "tfinance": {
        "train_ids": "120655a0936c7dd6cde6e8532549452acdd40bb62b553090c4a757d077e4842b",
        "val_ids": "1a8295c2e8c730be1c3b94003ed5b8066e47762b613ba7a7ba9e9fe845476b50",
        "test_ids": "b68c784114c8298c6e159089ae6ce0e7da3725f7fd14b3468361a5f0dac1b9b3",
        "fit_ids": "a120d38a7e09fab936ff5970099511cb8a2da935390f0beefdd7b4cd5dbe9d30",
        "calibration_ids": "5a5c194d9fe6a0d9f8e4c477ebcd62903e34b0ab5957a0b82604bb0068040e61",
    },
    "tsocial": {
        "train_ids": "ec350e4b107a383beecd1e8920531d741f488b98eb095bb0be1729e1706ac15a",
        "val_ids": "308ad9a2ad453b1a268ef6ce79dd45f394ff1c86a7cf8edb0610c47db22bce18",
        "test_ids": "11cf38a3b7d9a4aa1c2fc21d52b7a5934773ea262d4e86d64eb83a53edadf077",
        "fit_ids": "64fa468d373ed3808181ae5e0a63ab0281b7af0353ddd51c0d874bccff6581ce",
        "calibration_ids": "19b0d45007df88d5a73ec6b9859de7b06b3aab84c43b5dcb0e4405be0e23c845",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_int64_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int64).tobytes()).hexdigest()


def stratified_cap(ids: np.ndarray, labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Exact replica of `gad_v3/components.py:stratified_cap`."""
    ids_arr = np.asarray(ids, dtype=np.int64)
    if cap < 2:
        raise ValueError("Cap must retain both classes")
    visible = np.asarray(labels)[ids_arr]
    if not np.isin(visible, [0, 1]).all() or len(np.unique(visible)) != 2:
        raise ValueError("Sampling requires two observed binary classes (0 and 1)")
    if len(ids_arr) <= cap:
        return ids_arr.copy()
    selected, _ = train_test_split(ids_arr, train_size=int(cap), stratify=visible, random_state=int(seed))
    return np.asarray(selected, dtype=np.int64)


def oof_plan_g(fit_ids: np.ndarray, stage1_labels: np.ndarray, seed: int) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Exact replica of `gad_v3/runtime.py:oof_plan`."""
    mixture = stratified_cap(fit_ids, stage1_labels, MIXTURE_CAP, seed)
    if np.bincount(stage1_labels[mixture], minlength=2).min() < 5:
        raise ValueError("Five-fold OOF needs at least five rows per class")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _, held_pos in splitter.split(np.zeros(len(mixture)), stage1_labels[mixture]):
        held_ids = mixture[held_pos]
        avail_ids = fit_ids[~np.isin(fit_ids, held_ids)]
        folds.append((avail_ids, held_pos, held_ids))
    return mixture, folds


def load_g_split(dataset: str, g_masks_npz: Path, verify_sha: bool = True) -> dict:
    """Load Protocol G split from `a2_g_masks.npz` and verify SHA256 against archived Protocol G records."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    z_prefix = "yelpchi" if dataset == "yelp" else dataset
    with np.load(g_masks_npz, allow_pickle=False) as z:
        labels = z[f"{z_prefix}__label"].astype(np.int64).copy()
        train_ids = np.sort(z[f"{z_prefix}__train"].astype(np.int64))
        val_ids = np.sort(z[f"{z_prefix}__val"].astype(np.int64))
        test_ids = np.sort(z[f"{z_prefix}__test"].astype(np.int64))
        refit_ids = np.sort(z[f"{z_prefix}__refit"].astype(np.int64))
        calib_ids = np.sort(z[f"{z_prefix}__calibration"].astype(np.int64))

    fit_ids = np.sort(np.concatenate([train_ids, refit_ids])).astype(np.int64)
    # Disjointness checks
    if len(np.intersect1d(fit_ids, calib_ids)) > 0:
        raise RuntimeError(f"fit and calibration overlap on {dataset}")
    if len(np.intersect1d(fit_ids, test_ids)) > 0:
        raise RuntimeError(f"fit and test overlap on {dataset}")
    if len(np.intersect1d(calib_ids, test_ids)) > 0:
        raise RuntimeError(f"calibration and test overlap on {dataset}")

    actual_shas = {
        "train_ids": sha256_int64_array(train_ids),
        "val_ids": sha256_int64_array(val_ids),
        "test_ids": sha256_int64_array(test_ids),
        "fit_ids": sha256_int64_array(fit_ids),
        "calibration_ids": sha256_int64_array(calib_ids),
    }
    if verify_sha and dataset in EXPECTED_G_MASK_SHA256:
        exp = EXPECTED_G_MASK_SHA256[dataset]
        for k, v in exp.items():
            if actual_shas[k] != v:
                raise RuntimeError(f"Protocol G mask SHA256 mismatch on {dataset}/{k}: {actual_shas[k]} != {v}")

    return {
        "dataset": dataset,
        "labels": labels,
        "train": train_ids,
        "val": val_ids,
        "refit": refit_ids,
        "fit": fit_ids,
        "calibration": calib_ids,
        "test": test_ids,
        "mask_sha256": actual_shas,
        "masks_file_sha256": sha256_file(g_masks_npz),
    }


def load_incoming_relations_npz(rel_npz_path: Path, n_nodes: int) -> list[tuple[str, sp.csr_matrix]]:
    """Load pre-extracted self-loop-free incoming CSR relation matrices `[dst, src]`."""
    with np.load(rel_npz_path, allow_pickle=False) as z:
        names = [str(x) for x in z["relation_names"].tolist()]
        rels: list[tuple[str, sp.csr_matrix]] = []
        for nm in names:
            data = z[f"{nm}__data"].astype(np.float64)
            indices = z[f"{nm}__indices"].astype(np.int32)
            indptr = z[f"{nm}__indptr"].astype(np.int64)
            csr = sp.csr_matrix((data, indices, indptr), shape=(n_nodes, n_nodes))
            if np.any(csr.diagonal() != 0):
                csr = csr.copy()
                csr.setdiag(0.0)
                csr.eliminate_zeros()
            rels.append((nm, csr))
    return rels


def compute_fold_safe_label_features(
    n_nodes: int,
    relations: list[tuple[str, sp.csr_matrix]],
    stage1_labels: np.ndarray,
    available_ids: np.ndarray,
) -> np.ndarray:
    """Exact replica of `gad_v3/features.py:label_features` (self-loops removed, strict binary guard)."""
    avail = np.asarray(available_ids, dtype=np.int64)
    if avail.ndim != 1 or len(np.unique(avail)) != len(avail):
        raise ValueError("available_ids must be a 1D array of unique node IDs")
    visible = np.asarray(stage1_labels)[avail]
    if not np.isin(visible, [0, 1]).all():
        raise ValueError("Stage-1 label firewall triggered: non-binary (-1) label accessed in label_features!")
    known = np.zeros(n_nodes, dtype=np.float64)
    abnormal = np.zeros(n_nodes, dtype=np.float64)
    known[avail] = 1.0
    abnormal[avail] = visible
    out = np.empty((n_nodes, 2 * len(relations)), dtype=np.float32)
    for idx, (_, csr) in enumerate(relations):
        counts = np.asarray(csr @ known).reshape(-1)
        anoms = np.asarray(csr @ abnormal).reshape(-1)
        out[:, 2 * idx] = anoms / np.maximum(counts, 1.0)
        out[:, 2 * idx + 1] = np.log1p(counts)
    return out


def all_g_components(include_refit_label: bool = True) -> dict[str, ComponentSpec]:
    specs: dict[str, ComponentSpec] = {}
    for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M"):
        for v in VIEW_NAMES:
            nm = f"{fam}-{v}"
            specs[nm] = ComponentSpec(nm, fam, v, pacb=False, n_estimators=4)
    if include_refit_label:
        for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M"):
            nm = f"{fam}-joint_fusion_label"
            specs[nm] = ComponentSpec(nm, fam, "joint_fusion_label", pacb=False, n_estimators=4)
        specs["ET-joint_fusion_label"] = ComponentSpec("ET-joint_fusion_label", "ET", "joint_fusion_label", pacb=False)
    return specs


def build_g_arms(frozen_spec: dict, include_refit_label: bool = True) -> dict[str, dict]:
    """Construct Protocol G arm definitions."""
    main_10: list[str] = list(frozen_spec["selected_components"])
    tfm_12: list[str] = [f"{fam}-{v}" for fam in ("TabPFNv2", "TabPFNv25", "LimiX16M") for v in VIEW_NAMES]
    arms = {
        "BRACE_Ultra": {"components": main_10, "uniform": False, "bcts": True},
        "BRACE_Ultra_12TFM": {"components": tfm_12, "uniform": False, "bcts": True},
        "Abl_BRACE_Ultra_12TFM_NoBCTS": {"components": tfm_12, "uniform": False, "bcts": False},
    }
    if include_refit_label:
        refit_extra = [
            "TabPFNv2-joint_fusion_label",
            "TabPFNv25-joint_fusion_label",
            "LimiX16M-joint_fusion_label",
            "ET-joint_fusion_label",
        ]
        arms["BRACE_Ultra_RefitLabel"] = {"components": tfm_12 + refit_extra, "uniform": False, "bcts": True}
        arms["BRACE_Ultra_10TFM_RefitLabel"] = {"components": main_10 + refit_extra, "uniform": False, "bcts": True}
    return arms


def _effective_chunk_size(spec: ComponentSpec, feat_dim: int, context_rows: int, base_chunk: int) -> int:
    if spec.family == "ET":
        return max(16384, base_chunk)
    if context_rows >= 8000 and feat_dim > 300:
        # YelpChi 10k context x 403..518 cols (predict_chunks_safe_g auto-halves on OOM)
        return 512 if spec.family == "LimiX16M" else 4096
    if context_rows >= 8000:
        # T-Finance 10k context x 82..121 cols
        return 4096 if spec.family == "LimiX16M" else 8192
    if context_rows <= 1500 and feat_dim <= 150:
        # T-Social 1,024 context x 10..121 cols (proven bs=8192/16384 on L4)
        return 8192 if spec.family == "LimiX16M" else 16384
    # Amazon 3,075 context x 25..412 cols
    return 4096 if spec.family == "LimiX16M" else 8192


def _slice_features(
    view_name: str,
    views: dict[str, np.ndarray],
    node_ids: np.ndarray,
    lf_matrix: np.ndarray | None = None,
) -> np.ndarray:
    if view_name != "joint_fusion_label":
        return np.ascontiguousarray(views[view_name][node_ids], dtype=np.float32)
    if lf_matrix is None:
        raise RuntimeError("joint_fusion_label requires lf_matrix")
    base = np.asarray(views["joint_fusion"][node_ids], dtype=np.float32)
    return np.ascontiguousarray(np.hstack([base, lf_matrix[node_ids]]), dtype=np.float32)


def predict_chunks_safe_g(
    model,
    view_name: str,
    views: dict[str, np.ndarray],
    node_ids: np.ndarray,
    chunk_size: int,
    lf_matrix: np.ndarray | None = None,
) -> np.ndarray:
    ids = np.asarray(node_ids, dtype=np.int64)
    out = np.empty((len(ids), 2), dtype=np.float64)
    is_kv_limix = getattr(model, "_supports_outer_batch_kv", False)
    cur_chunk = 65536 if is_kv_limix else max(128, int(chunk_size))
    pos = 0
    while pos < len(ids):
        sub_ids = ids[pos:pos + cur_chunk]
        x_blk = _slice_features(view_name, views, sub_ids, lf_matrix)
        try:
            probs = np.asarray(model.predict_proba(x_blk), dtype=np.float64)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_chunk > 128:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                cur_chunk = max(128, cur_chunk // 2)
                continue
            raise
        out[pos:pos + len(sub_ids)] = probs
        pos += len(sub_ids)
    if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Invalid component posterior probabilities")
    out = np.clip(out, 0.0, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


_VERIFIED_LIMIX_KV_SHAPES: set[tuple[str, int]] = set()


def _mha_cross_with_cached_kv(mha2, q_in, kv_l_cpu, copy_first_head_kv: bool):
    """Exact cross-attention against pre-projected 12-layer train KV cache (`0.0` FP32 diff)."""
    import torch
    from model import layer as limix_layer

    dev = q_in.device
    g1, nq, emb = q_in.shape
    eval_pos = kv_l_cpu.shape[1]
    s_step = max(1, 524_288 // max(1, nq, eval_pos)) if g1 * max(nq, eval_pos) > 2_000_000 else g1
    out = torch.empty((g1, nq, emb), dtype=q_in.dtype, device=dev)
    use_fa = bool(getattr(limix_layer, "HAVE_FLASH_ATTN", False) and mha2.qkv_proj_weight.device.type == "cuda")
    for s in range(0, g1, s_step):
        e = min(g1, s + s_step)
        qs = torch.einsum("... s, h d s -> ... h d", q_in[s:e], mha2.qkv_proj_weight[0])
        kvs = kv_l_cpu[s:e].to(dev)
        if copy_first_head_kv:
            kvs = kvs.expand(-1, -1, -1, mha2.num_heads, -1)
        if use_fa:
            try:
                att = mha2.compute_attention_by_flashattn(None, qs, kvs)
            except Exception:
                att = mha2.chunked_flash_attention(None, qs, kvs)
        else:
            att = mha2.compute_attention_by_torch(None, qs, kvs, None)
        att = att.reshape(e - s, nq, mha2.num_heads, mha2.head_dim)
        out[s:e] = torch.einsum("... h d, h d s -> ... s", att, mha2.out_proj_weight)
        del qs, kvs, att
    return out


def _limix_predict_batch_kv(adapter, x_test_batch: np.ndarray, query_chunk: int = 2048) -> np.ndarray | None:
    """Exact LimiX `_predict_cls` CPU preprocessing on `(x_train, x_test_batch)` + 12-layer KV-cached transformer query."""
    import copy
    from itertools import chain, repeat
    import random
    from sklearn.preprocessing import LabelEncoder
    import torch
    from model.encoders import calc_mean, calc_std

    pred = adapter.predictor
    if getattr(pred, "mask_prediction", False) or getattr(pred, "inference_with_DDP", False):
        return None
    for cfg_item in pred.inference_config:
        if cfg_item["retrieval_config"]["use_retrieval"]:
            return None

    m = pred.model
    dev = pred.device if isinstance(pred.device, torch.device) else torch.device(pred.device)
    is_cuda = dev.type == "cuda"
    eval_pos = len(adapter.y_train)

    random.seed(adapter.random_state)
    np.random.seed(adapter.random_state)
    torch.manual_seed(adapter.random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(adapter.random_state)
    raw_cfg = getattr(pred, "_limix_raw_config", getattr(pred, "inference_config", None))
    if hasattr(pred, "set_inference_config") and raw_cfg is not None:
        pred.set_inference_config(copy.deepcopy(raw_cfg), seed=adapter.random_state)
    elif hasattr(pred, "seed"):
        pred.seed = adapter.random_state

    np_rng = np.random.default_rng(pred.seed)
    x_tr_v, y_tr_v = pred.validate_data(
        adapter.x_train, adapter.y_train, reset=True, validate_separately=False,
        accept_sparse=False, dtype=None, ensure_all_finite=False,
    )
    x_te_v = pred.validate_data(
        x_test_batch, reset=True, validate_separately=False,
        accept_sparse=False, dtype=None, ensure_all_finite=False,
    )
    x_concat = np.concatenate([x_tr_v, x_te_v], axis=0)

    le = LabelEncoder()
    y_enc = le.fit_transform(y_tr_v)
    n_classes = len(le.classes_)
    noise = np_rng.random((pred.n_estimators * pred.class_shuffle_factor, n_classes))
    shufflings = np.argsort(noise, axis=1)
    uniqs = np.unique(shufflings, axis=0)
    balance_count = pred.n_estimators // len(uniqs)
    class_perms = list(chain.from_iterable(repeat(elem, balance_count) for elem in uniqs))
    cout = pred.n_estimators % len(uniqs)
    if cout > 0:
        class_perms += [uniqs[i] for i in np_rng.choice(len(uniqs), size=cout)]

    x_df = pred.convert_x_dtypes(x_concat)
    x_num = pred.convert_category2num(x_df).astype(np.float32)
    cat_idx = pred.get_categorical_features_indices(x_num)
    del x_concat, x_df

    m.to(dev)
    norm_mod = m.x_preprocess[2]
    if not norm_mod.train_only:
        return None
    for layer in m.transformer_encoder.layers:
        if not (layer.pre_norm and layer.layer_arch == "fmfmsm" and not layer.seq_attn_serial):
            return None

    pipe_probs = []
    for id_pipe, pipe in enumerate(pred.preprocess_pipelines):
        x_p = x_num.copy()
        y_p = class_perms[id_pipe][y_enc.copy()]
        cat_p = cat_idx.copy()
        for id_step, step in enumerate(pipe):
            x_p, cat_p = step.fit_transform(x_p, cat_p, pred.seeds[id_pipe * pred.preprocess_num + id_step], y=y_p)

        torch.manual_seed(pred.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(pred.seed)

        num_feature = x_p.shape[1]
        fpg = m.features_per_group
        pad_f = num_feature % fpg
        g_cnt = (num_feature + pad_f) // fpg

        with torch.autocast(device_type="cuda" if is_cuda else "cpu", enabled=bool(pred.mix_precision and is_cuda)), torch.inference_mode():
            xt_tr = torch.from_numpy(np.ascontiguousarray(x_p[:eval_pos], dtype=np.float32)).to(dev).unsqueeze(0)
            if pad_f > 0:
                xt_tr = torch.cat([xt_tr, torch.zeros((1, eval_pos, pad_f), dtype=xt_tr.dtype, device=dev)], dim=-1)
            xt_tr = xt_tr.reshape(1, eval_pos, g_cnt, fpg)
            mask_tr = torch.isnan(xt_tr)
            xt_tr = torch.where(mask_tr, float("nan"), xt_tr)

            nan_enc_mod = m.x_preprocess[0]
            nan_mean, _ = calc_mean(xt_tr, dim=1)
            nans_tr = torch.zeros_like(xt_tr)
            nans_tr[mask_tr] = nan_enc_mod.nan_value
            nans_tr[torch.isinf(xt_tr) & (torch.sign(xt_tr) == 1)] = nan_enc_mod.inf_value
            nans_tr[torch.isinf(xt_tr) & (torch.sign(xt_tr) == -1)] = nan_enc_mod.neg_info_value
            nan_or_inf_tr = mask_tr | torch.isinf(xt_tr)
            xt_tr = xt_tr.clone()
            xt_tr[nan_or_inf_tr] = nan_mean.unsqueeze(1).expand_as(xt_tr)[nan_or_inf_tr]

            vf_nan_mod = m.x_preprocess[1]
            if vf_nan_mod.num_features > nans_tr.shape[-1]:
                nans_tr = torch.cat(
                    [nans_tr, torch.zeros((*nans_tr.shape[:-1], vf_nan_mod.num_features - nans_tr.shape[-1]), dtype=nans_tr.dtype, device=dev)],
                    dim=-1,
                )

            lower = upper = None
            if norm_mod.remove_outliers:
                data_c = xt_tr.clone()
                dm, vn = calc_mean(data_c, dim=1)
                ds = calc_std(data_c, dim=1, mean_v=dm, value_num=vn)
                co = ds * norm_mod.std_sigma
                lower, upper = dm - co, dm + co
                data_c[(data_c > upper) | (data_c < lower)] = np.nan
                dm, vn = calc_mean(data_c, dim=1)
                ds = calc_std(data_c, dim=1, mean_v=dm, value_num=vn)
                co = ds * norm_mod.std_sigma
                lower, upper = dm - co, dm + co
                xt_tr = torch.maximum(-torch.log(1 + torch.abs(xt_tr)) + lower, xt_tr)
                xt_tr = torch.minimum(torch.log(1 + torch.abs(xt_tr)) + upper, xt_tr)

            norm_mean = norm_std = None
            if norm_mod.normalize_x:
                norm_mean, vn = calc_mean(xt_tr, dim=1)
                norm_std = calc_std(xt_tr, dim=1, mean_v=norm_mean, value_num=vn) + 1e-20
                if eval_pos == 1:
                    norm_std[:] = 1.0
                xt_tr = torch.clip((xt_tr - norm_mean.unsqueeze(1)) / norm_std.unsqueeze(1), min=-100, max=100)

            xt_row0 = xt_tr[:, 0:1, :].clone()
            valid_feat = ~torch.all(xt_tr == xt_row0, dim=1)
            if not bool(valid_feat.reshape(-1)[:num_feature].all()):
                for s_chk in range(eval_pos, len(x_p), 8192):
                    xb_c = torch.from_numpy(np.ascontiguousarray(x_p[s_chk:s_chk + 8192], dtype=np.float32)).to(dev).unsqueeze(0)
                    if pad_f > 0:
                        xb_c = torch.cat([xb_c, torch.zeros((1, xb_c.shape[1], pad_f), dtype=xb_c.dtype, device=dev)], dim=-1)
                    xb_c = xb_c.reshape(1, -1, g_cnt, fpg)
                    mc = torch.isnan(xb_c)
                    xb_c = torch.where(mc, float("nan"), xb_c)
                    ni_c = mc | torch.isinf(xb_c)
                    xb_c = xb_c.clone()
                    xb_c[ni_c] = nan_mean.unsqueeze(1).expand_as(xb_c)[ni_c]
                    if lower is not None:
                        xb_c = torch.maximum(-torch.log(1 + torch.abs(xb_c)) + lower, xb_c)
                        xb_c = torch.minimum(torch.log(1 + torch.abs(xb_c)) + upper, xb_c)
                    if norm_mean is not None:
                        xb_c = torch.clip((xb_c - norm_mean.unsqueeze(1)) / norm_std.unsqueeze(1), min=-100, max=100)
                    valid_feat = valid_feat | ~torch.all(xb_c == xt_row0, dim=1)
                    del xb_c

            vf_data_mod = m.x_preprocess[3]
            vf_num = torch.clip(valid_feat.sum(-1).unsqueeze(-1), min=1)
            if vf_data_mod.nan_normalize and vf_data_mod.sqrt_normalize:
                scale_factor = torch.sqrt(vf_data_mod.num_features / vf_num).unsqueeze(1)
            else:
                scale_factor = torch.ones((1, 1, g_cnt, 1), dtype=xt_tr.dtype, device=dev)
            xt_tr = xt_tr * scale_factor.expand_as(xt_tr)
            if vf_data_mod.num_features > xt_tr.shape[-1]:
                xt_tr = torch.cat(
                    [xt_tr, torch.zeros((*xt_tr.shape[:-1], vf_data_mod.num_features - xt_tr.shape[-1]), dtype=xt_tr.dtype, device=dev)],
                    dim=-1,
                )

            x_emb_tr = m.encoder_x({"data": xt_tr, "nan_encoding": nans_tr, "eval_pos": eval_pos})["data"]
            del xt_tr, nans_tr

            pos_emb = None
            if m.feature_positional_embedding_type == "subortho":
                with torch.amp.autocast(device_type="cuda" if is_cuda else "cpu", enabled=False):
                    embs = torch.randn((g_cnt, m.embed_dim // 4), device=dev, dtype=torch.float32)
                    torch.nn.init.orthogonal_(embs)
                pos_emb = m.feature_positional_embedding(embs.to(x_emb_tr.dtype))[None, None].clone()
                x_emb_tr = x_emb_tr + pos_emb

            y_gpu = torch.from_numpy(np.ascontiguousarray(y_p, dtype=np.float32)).unsqueeze(0).to(dev)
            yd_dummy = torch.cat([y_gpu, torch.tensor([[float("nan")]], device=dev, dtype=y_gpu.dtype)], dim=1).unsqueeze(-1)
            emb_y_all = m.mixed_y_embedding({"data": yd_dummy}, y_type=torch.zeros_like(yd_dummy), eval_pos=eval_pos)
            if not is_cuda:
                emb_y_all = emb_y_all.to(x_emb_tr.dtype)
            emb_y_tr = emb_y_all[:, :eval_pos].unsqueeze(2)
            y_mask_vec = emb_y_all[:, eval_pos:eval_pos + 1].unsqueeze(2).clone()
            del y_gpu, yd_dummy, emb_y_all

            cur = torch.cat([x_emb_tr, emb_y_tr], dim=2)
            del x_emb_tr, emb_y_tr

            kv_per_layer = []
            emb = m.embed_dim
            for layer in m.transformer_encoder.layers:
                cur = cur + layer.call_features_attention(layer.layer_norms[0](cur), None, eval_pos, index=0)[0]
                cur = cur + layer.mlp[0](layer.layer_norms[1](cur))
                cur = cur + layer.call_features_attention(layer.layer_norms[2](cur), None, eval_pos, index=1)[0]
                cur = cur + layer.mlp[1](layer.layer_norms[3](cur))

                idx2 = 1 if layer.seq_attn_isolated else 0
                norm4 = layer.layer_norms[4](cur)
                out_tr = layer.sequence_attentions[0](
                    x=norm4.transpose(1, 2),
                    x_kv=norm4.transpose(1, 2),
                    copy_first_head_kv=bool(layer.self_share_all_kv_heads),
                )[0].transpose(1, 2)

                mha2 = layer.sequence_attentions[idx2]
                x_kv_flat = norm4.transpose(1, 2).reshape(-1, eval_pos, emb)
                if layer.cross_share_all_kv_heads:
                    kv_proj = torch.einsum("... s, j h d s -> ... j h d", x_kv_flat, mha2.qkv_proj_weight[1:, :1])
                else:
                    kv_proj = torch.einsum("... s, j h d s -> ... j h d", x_kv_flat, mha2.qkv_proj_weight[1:])
                kv_per_layer.append(kv_proj.detach().cpu())
                del kv_proj, x_kv_flat, norm4

                cur = cur + out_tr
                del out_tr
                cur = cur + layer.mlp[2](layer.layer_norms[5](cur))
            del cur

            eff_qchunk = min(query_chunk, 1536) if g_cnt > 500 else query_chunk
            chunk_outs = []
            for qs_idx in range(eval_pos, len(x_p), eff_qchunk):
                xq_np = np.ascontiguousarray(x_p[qs_idx:qs_idx + eff_qchunk], dtype=np.float32)
                nq = len(xq_np)
                xq = torch.from_numpy(xq_np).to(dev).unsqueeze(0)
                if pad_f > 0:
                    xq = torch.cat([xq, torch.zeros((1, nq, pad_f), dtype=xq.dtype, device=dev)], dim=-1)
                xq = xq.reshape(1, nq, g_cnt, fpg)
                mq = torch.isnan(xq)
                xq = torch.where(mq, float("nan"), xq)

                nans_q = torch.zeros_like(xq)
                nans_q[mq] = nan_enc_mod.nan_value
                nans_q[torch.isinf(xq) & (torch.sign(xq) == 1)] = nan_enc_mod.inf_value
                nans_q[torch.isinf(xq) & (torch.sign(xq) == -1)] = nan_enc_mod.neg_info_value
                ni_q = mq | torch.isinf(xq)
                xq = xq.clone()
                xq[ni_q] = nan_mean.unsqueeze(1).expand_as(xq)[ni_q]
                if vf_nan_mod.num_features > nans_q.shape[-1]:
                    nans_q = torch.cat(
                        [nans_q, torch.zeros((*nans_q.shape[:-1], vf_nan_mod.num_features - nans_q.shape[-1]), dtype=nans_q.dtype, device=dev)],
                        dim=-1,
                    )

                if lower is not None:
                    xq = torch.maximum(-torch.log(1 + torch.abs(xq)) + lower, xq)
                    xq = torch.minimum(torch.log(1 + torch.abs(xq)) + upper, xq)
                if norm_mean is not None:
                    xq = torch.clip((xq - norm_mean.unsqueeze(1)) / norm_std.unsqueeze(1), min=-100, max=100)
                xq = xq * scale_factor.expand_as(xq)
                if vf_data_mod.num_features > xq.shape[-1]:
                    xq = torch.cat(
                        [xq, torch.zeros((*xq.shape[:-1], vf_data_mod.num_features - xq.shape[-1]), dtype=xq.dtype, device=dev)],
                        dim=-1,
                    )

                x_emb_q = m.encoder_x({"data": xq, "nan_encoding": nans_q, "eval_pos": 1})["data"]
                del xq, nans_q
                if pos_emb is not None:
                    x_emb_q = x_emb_q + pos_emb
                cur_q = torch.cat([x_emb_q, y_mask_vec.expand(1, nq, 1, -1)], dim=2)
                del x_emb_q

                for l_idx, layer in enumerate(m.transformer_encoder.layers):
                    cur_q = cur_q + layer.call_features_attention(layer.layer_norms[0](cur_q), None, 0, index=0)[0]
                    cur_q = cur_q + layer.mlp[0](layer.layer_norms[1](cur_q))
                    cur_q = cur_q + layer.call_features_attention(layer.layer_norms[2](cur_q), None, 0, index=1)[0]
                    cur_q = cur_q + layer.mlp[1](layer.layer_norms[3](cur_q))

                    idx2 = 1 if layer.seq_attn_isolated else 0
                    mha2 = layer.sequence_attentions[idx2]
                    norm4 = layer.layer_norms[4](cur_q)
                    q_in = norm4.transpose(1, 2).reshape(-1, nq, emb)
                    del norm4
                    out_q = _mha_cross_with_cached_kv(mha2, q_in, kv_per_layer[l_idx], bool(layer.cross_share_all_kv_heads))
                    out_q = out_q.reshape(1, g_cnt + 1, nq, emb).transpose(1, 2)
                    cur_q = cur_q + out_q
                    del out_q
                    cur_q = cur_q + layer.mlp[2](layer.layer_norms[5](cur_q))

                cur_q = m.encoder_out_norm(cur_q)
                test_out = cur_q[:, :, -1].clone()
                del cur_q
                cls_out, _ = m.y_decoder(test_out, torch.zeros((1, nq, 1), dtype=torch.float32, device=dev))
                out_p = cls_out.squeeze(0)
                if pred.softmax_temperature != 1:
                    out_p = out_p[:, :n_classes].float() / pred.softmax_temperature
                out_p = out_p[..., class_perms[id_pipe]]
                chunk_outs.append(torch.nn.functional.softmax(out_p, dim=1).float().cpu())
                del cls_out, out_p

            del kv_per_layer, x_p
            pipe_probs.append(torch.cat(chunk_outs, dim=0))
            if is_cuda:
                torch.cuda.empty_cache()

    prob = torch.stack(pipe_probs).mean(dim=0).numpy().astype(np.float64)
    prob = np.clip(prob, 0.0, None)
    prob /= prob.sum(axis=1, keepdims=True)
    return prob


class VerifiedFastLimiXAdapter:
    """Executes outer-batch (`<= 65,536`-row) LimiX preprocessing + 12-layer KV-cached transformer query.

    Note: `predict_chunks_safe_g` feeds up to `65,536` query rows per outer batch so preprocessing and 12-layer
    context KV projection execute once per outer block rather than per `512`-row micro-batch. On each fitted
    estimator, the first call self-verifies the 12-layer KV transformer forward pass on a `128`-row single-batch
    probe against `LimiXClassifierAdapter.predict_proba`, falling back to `base_adapter` if tolerances fail.
    """

    _supports_outer_batch_kv = True

    def __init__(self, base_adapter):
        self.base = base_adapter
        self.classes_ = None
        self._disabled = False
        self._verified = False

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.base.fit(x, y)
        self.classes_ = self.base.classes_
        self._disabled = False
        self._verified = False
        return self

    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        x_q = np.ascontiguousarray(x_test, dtype=np.float32)
        if self._disabled or not np.isfinite(x_q).all() or len(x_q) <= 256:
            return self.base.predict_proba(x_q)

        dev_str = str(getattr(self.base.predictor, "device", "cuda"))
        dev_key = (dev_str, int(x_q.shape[1]))
        if not self._verified:
            probe = np.ascontiguousarray(x_q[:128], dtype=np.float32)
            try:
                p_ref = self.base.predict_proba(probe)
                p_kv = _limix_predict_batch_kv(self.base, probe, query_chunk=64)
                if p_kv is not None and np.isfinite(p_kv).all():
                    abs_d = np.abs(p_ref - p_kv)
                    max_d = float(np.max(abs_d))
                    mean_d = float(np.mean(abs_d))
                    is_fp16_cuda = ("cuda" in dev_str) and bool(getattr(self.base.predictor, "mix_precision", True))
                    tol_max = 5e-3 if is_fp16_cuda else 1e-5
                    tol_mean = 5e-4 if is_fp16_cuda else 1e-6
                    ok = (max_d < tol_max) and (mean_d < tol_mean)
                    if dev_key not in _VERIFIED_LIMIX_KV_SHAPES:
                        print(
                            json.dumps({
                                "limix_kv_probe": f"{dev_str}:d={dev_key[1]}",
                                "max_diff": round(max_d, 7),
                                "mean_diff": round(mean_d, 7),
                                "ok": ok,
                            }),
                            flush=True,
                        )
                        if ok:
                            _VERIFIED_LIMIX_KV_SHAPES.add(dev_key)
                    if ok:
                        self._verified = True
                    else:
                        self._disabled = True
                else:
                    self._disabled = True
            except Exception as exc:
                print(json.dumps({"limix_kv_probe_err": str(exc)[:200]}), flush=True)
                self._disabled = True

        if not self._disabled:
            q_chk = 8192 if (len(self.base.y_train) <= 1500 and x_q.shape[1] <= 160) else 2048
            while q_chk >= 256:
                try:
                    res = _limix_predict_batch_kv(self.base, x_q, query_chunk=q_chk)
                    if res is not None and np.isfinite(res).all():
                        return res
                    self._disabled = True
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and q_chk > 256:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        q_chk //= 2
                        continue
                    raise

        # Safe chunked fallback if KV path ever disabled
        out = np.empty((len(x_q), len(self.classes_)), dtype=np.float64)
        step = 512
        pos = 0
        while pos < len(x_q):
            sub = x_q[pos:pos + step]
            try:
                out[pos:pos + len(sub)] = self.base.predict_proba(sub)
                pos += len(sub)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and step > 128:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    step = max(128, step // 2)
                    continue
                raise
        return out

class CachedTabPFNWrapper:
    """Wraps unmodified `build_estimator` (`ref_clf`) and enables `fit_with_cache` ONLY when
    verified within `1e-5` max abs diff on the actual query distribution (`probe = x_test[:128]`).
    """

    def __init__(self, ref_clf, ver, ckpt_path: str, device: str, seed: int, n_estimators: int):
        self.ref_clf = ref_clf
        self.ver = ver
        self.ckpt_path = ckpt_path
        self.device = device
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.fast_clf = None
        self.classes_ = None
        self._checked = False
        self._use_fast = False

    def fit(self, x: np.ndarray, y: np.ndarray):
        from tabpfn import TabPFNClassifier

        self.ref_clf.fit(x, y)
        self.classes_ = self.ref_clf.classes_
        self._checked = False
        self._use_fast = False
        try:
            clf_f = TabPFNClassifier.create_default_for_version(
                self.ver,
                model_path=self.ckpt_path,
                device=self.device,
                random_state=self.seed,
                n_estimators=self.n_estimators,
                ignore_pretraining_limits=True,
                fit_mode="fit_with_cache",
                n_preprocessing_jobs=4,
            )
            clf_f.fit(x, y)
            self.fast_clf = clf_f
        except Exception:
            self.fast_clf = None
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.fast_clf is None:
            return self.ref_clf.predict_proba(x)
        if not self._checked:
            self._checked = True
            probe = np.ascontiguousarray(x[:min(128, len(x))], dtype=np.float32)
            try:
                p_ref = np.asarray(self.ref_clf.predict_proba(probe), dtype=np.float64)
                p_fast = np.asarray(self.fast_clf.predict_proba(probe), dtype=np.float64)
                if np.isfinite(p_fast).all() and float(np.max(np.abs(p_ref - p_fast))) < 1e-5:
                    self._use_fast = True
                else:
                    self.fast_clf = None
                    self._use_fast = False
            except Exception:
                self.fast_clf = None
                self._use_fast = False
        if self._use_fast:
            return self.fast_clf.predict_proba(x)
        return self.ref_clf.predict_proba(x)


def _install_row_chunked_limix_encoder(predictor, row_step: int = 1024) -> None:
    """Chunk LimiX's strictly batch-independent SDPA, FFN MLP, input MLP, and 1D LayerNorm (`0.0` bit difference)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    m_root = predictor.model
    if m_root.__class__.__name__ == "FeaturesTransformer" and not m_root.mask_prediction and not getattr(m_root, "_ft_gc_patched", False):
        def _ft_fwd(
            x: torch.Tensor,
            y: torch.Tensor,
            eval_pos: int,
            y_type: torch.Tensor = None,
            task_type: str = "cls",
            calculate_sample_attention: bool = False,
            calculate_feature_attention: bool = False,
            _self=m_root,
            **kwargs,
        ):
            batch_size, seq_len, num_feature = x.shape
            xd = {"data": x, "mask": torch.isnan(x).to(torch.int32).to(x.device)}
            yd = {"data": y}
            feature_to_add = num_feature % _self.features_per_group
            if feature_to_add > 0:
                for k in xd:
                    xd[k] = torch.cat(
                        (xd[k], torch.zeros(batch_size, seq_len, feature_to_add, device=xd[k].device, dtype=xd[k].dtype)),
                        dim=-1,
                    )
            for k in xd:
                xd[k] = xd[k].reshape(batch_size, seq_len, xd[k].shape[2] // _self.features_per_group, _self.features_per_group)
            xd["eval_pos"] = eval_pos
            preprocessed_x = _self.process_4_x(_self.x_preprocess(xd))
            del xd
            x_emb_result = _self.encoder_x(preprocessed_x)["data"]
            del preprocessed_x
            for k in yd:
                yd[k] = yd[k].unsqueeze(-1)
                if yd[k].shape[1] < x_emb_result.shape[1]:
                    yd[k] = torch.cat(
                        (
                            yd[k],
                            torch.nan
                            * torch.zeros(
                                yd[k].shape[0],
                                x_emb_result.shape[1] - yd[k].shape[1],
                                yd[k].shape[2],
                                device=yd[k].device,
                                dtype=yd[k].dtype,
                            ),
                        ),
                        dim=1,
                    )
            yd["data"][:, eval_pos:] = torch.nan
            y_type = (
                torch.zeros_like(yd["data"], device=yd["data"].device)
                if task_type == "cls"
                else torch.ones_like(yd["data"], device=yd["data"].device)
            )
            embedded_y = _self.mixed_y_embedding(yd, y_type=y_type, eval_pos=eval_pos)
            del yd
            embedded_x = _self.add_embeddings(x_emb_result)
            del x_emb_result
            embedded_all = torch.cat((embedded_x, embedded_y.unsqueeze(2)), dim=2)
            del embedded_x, embedded_y
            if calculate_sample_attention or calculate_feature_attention:
                return _self.transformer_encoder(
                    embedded_all,
                    feature_atten_mask=None,
                    eval_pos=eval_pos,
                    calculate_sample_attention=calculate_sample_attention,
                    calculate_feature_attention=calculate_feature_attention,
                    **kwargs,
                )
            cur = embedded_all
            del embedded_all
            for l_idx, layer in enumerate(_self.transformer_encoder.layers):
                kwargs["layer_idx"] = l_idx
                cur = layer(cur, feature_atten_mask=None, eval_pos=eval_pos, **kwargs)[0]
            cur = _self.encoder_out_norm(cur)
            test_encoder_out = cur[:, eval_pos:, -1].clone()
            test_y_type = y_type[:, eval_pos:]
            del cur
            cls_output, reg_output = _self.y_decoder(test_encoder_out, test_y_type)
            return cls_output if task_type == "cls" else reg_output

        m_root.forward = _ft_fwd
        m_root._ft_gc_patched = True

    for mod in predictor.model.modules():
        if isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1 and not getattr(mod, "_ln_chunked", False):
            def _ln_fwd(x: torch.Tensor, _m=mod) -> torch.Tensor:
                if x.numel() <= 16_777_216 or x.ndim < 3:
                    return F.layer_norm(x, _m.normalized_shape, _m.weight, _m.bias, _m.eps)
                step = max(1, 16_777_216 // max(1, x[0, 0].numel()))
                c0 = F.layer_norm(x[:, :step], _m.normalized_shape, _m.weight, _m.bias, _m.eps)
                out = torch.empty(x.shape, dtype=c0.dtype, device=c0.device)
                out[:, :c0.shape[1]] = c0
                del c0
                for i in range(step, x.shape[1], step):
                    out[:, i:i + step] = F.layer_norm(x[:, i:i + step], _m.normalized_shape, _m.weight, _m.bias, _m.eps)
                return out

            mod.forward = _ln_fwd
            mod._ln_chunked = True

        if hasattr(mod, "numeric_mlp") and hasattr(mod, "fusion_network") and not getattr(mod, "_enc_chunked", False):
            orig_enc_fwd = mod.forward
            in_keys = list(mod.in_keys)
            out_key = mod.out_key

            def _enc_fwd(inp, _orig=orig_enc_fwd, _ik=in_keys, _ok=out_key, _step=row_step):
                seq_len = inp[_ik[0]].shape[1]
                if seq_len <= _step:
                    return _orig(inp)
                sub0 = dict(inp)
                for k in _ik:
                    sub0[k] = inp[k][:, :_step]
                r0 = _orig(sub0)[_ok]
                out = torch.empty((r0.shape[0], seq_len, *r0.shape[2:]), dtype=r0.dtype, device=r0.device)
                out[:, :r0.shape[1]] = r0
                del r0, sub0
                for s in range(_step, seq_len, _step):
                    sub = dict(inp)
                    for k in _ik:
                        sub[k] = inp[k][:, s:s + _step]
                    out[:, s:s + _step] = _orig(sub)[_ok]
                inp[_ok] = out
                return inp

            mod.forward = _enc_fwd
            mod._enc_chunked = True

        if mod.__class__.__name__ == "MLP" and hasattr(mod, "mlp") and not getattr(mod, "_ffn_chunked", False):
            orig_ffn = mod.mlp.forward

            def _ffn_fwd(x: torch.Tensor, _inner=orig_ffn) -> torch.Tensor:
                if x.numel() <= 16_777_216 or x.ndim < 3:
                    return _inner(x)
                step = max(1, 16_777_216 // max(1, x[0, 0].numel()))
                c0 = _inner(x[:, :step])
                out = torch.empty((*x.shape[:-1], c0.shape[-1]), dtype=c0.dtype, device=c0.device)
                out[:, :c0.shape[1]] = c0
                del c0
                for i in range(step, x.shape[1], step):
                    out[:, i:i + step] = _inner(x[:, i:i + step])
                return out

            mod.forward = _ffn_fwd
            mod._ffn_chunked = True

        if mod.__class__.__name__ == "MultiheadAttention" and not getattr(mod, "_mha_chunked", False):
            orig_mha = mod.forward

            def _chunked_mha(
                x,
                x_kv=None,
                copy_first_head_kv=False,
                attn_mask=None,
                calculate_sample_attention=False,
                calculate_feature_attention=False,
                _orig=orig_mha,
            ):
                if calculate_sample_attention or calculate_feature_attention or attn_mask is not None:
                    return _orig(
                        x,
                        x_kv=x_kv,
                        copy_first_head_kv=copy_first_head_kv,
                        attn_mask=attn_mask,
                        calculate_sample_attention=calculate_sample_attention,
                        calculate_feature_attention=calculate_feature_attention,
                    )
                s_dim = x.shape[1]
                seq_len = max(x.shape[2], x_kv.shape[2] if x_kv is not None else 1)
                if s_dim * seq_len <= 2_000_000:
                    return _orig(
                        x,
                        x_kv=x_kv,
                        copy_first_head_kv=copy_first_head_kv,
                        attn_mask=None,
                        calculate_sample_attention=False,
                        calculate_feature_attention=False,
                    )
                s_step = max(1, 524_288 // max(1, seq_len))
                if s_dim <= s_step:
                    return _orig(
                        x,
                        x_kv=x_kv,
                        copy_first_head_kv=copy_first_head_kv,
                        attn_mask=None,
                        calculate_sample_attention=False,
                        calculate_feature_attention=False,
                    )
                kv0 = x_kv[:, :s_step] if x_kv is not None else None
                o0 = _orig(
                    x[:, :s_step],
                    x_kv=kv0,
                    copy_first_head_kv=copy_first_head_kv,
                    attn_mask=None,
                    calculate_sample_attention=False,
                    calculate_feature_attention=False,
                )[0]
                out = torch.empty((o0.shape[0], s_dim, *o0.shape[2:]), dtype=o0.dtype, device=o0.device)
                out[:, :o0.shape[1]] = o0
                del o0
                for i in range(s_step, s_dim, s_step):
                    kvi = x_kv[:, i:i + s_step] if x_kv is not None else None
                    out[:, i:i + s_step] = _orig(
                        x[:, i:i + s_step],
                        x_kv=kvi,
                        copy_first_head_kv=copy_first_head_kv,
                        attn_mask=None,
                        calculate_sample_attention=False,
                        calculate_feature_attention=False,
                    )[0]
                return out, None, None

            mod.forward = _chunked_mha
            mod._mha_chunked = True


def _instantiate_g_model(spec: ComponentSpec, seed: int, assets: dict, *, use_query_cache: bool = False):
    if spec.family == "ET":
        return ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=int(seed),
            n_jobs=int(assets.get("cpu_threads", 4)),
        )
    if spec.family == "LimiX16M":
        base = build_estimator(spec, seed, assets, view_bounds=None)
        if hasattr(base, "predictor") and hasattr(base.predictor, "model"):
            _install_row_chunked_limix_encoder(base.predictor, row_step=1024)
        return VerifiedFastLimiXAdapter(base) if use_query_cache else base
    if not use_query_cache:
        return build_estimator(spec, seed, assets, view_bounds=None)
    if spec.family in ("TabPFNv2", "TabPFNv25"):
        from tabpfn.constants import ModelVersion
        ver = ModelVersion.V2 if spec.family == "TabPFNv2" else ModelVersion.V2_5
        ckpt = assets["ckpt_v2"] if spec.family == "TabPFNv2" else assets["ckpt_v25"]
        ref_clf = build_estimator(spec, seed, assets, view_bounds=None)
        return CachedTabPFNWrapper(
            ref_clf, ver, str(ckpt), assets.get("device", "cuda"), seed, spec.n_estimators
        )
    return build_estimator(spec, seed, assets, view_bounds=None)


def ensure_g_component(
    spec: ComponentSpec,
    dataset: str,
    seed: int,
    views: dict[str, np.ndarray],
    relations: list[tuple[str, sp.csr_matrix]] | None,
    fit_ids: np.ndarray,
    stage1_labels: np.ndarray,
    calib_ids: np.ndarray,
    test_ids: np.ndarray,
    cache_dir: Path,
    assets: dict,
    base_chunk_size: int,
    need_query: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    """Ensure 5-fold OOF (`mixture_ids`) is cached; materialize `calib` + `test` only when `need_query=True`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{spec.name}.npz"
    json_path = cache_dir / f"{spec.name}.json"

    mixture_ids, folds = oof_plan_g(fit_ids, stage1_labels, seed)
    context_cap = TSOCIAL_CONTEXT_CAP if dataset == "tsocial" else DEFAULT_CONTEXT_CAP
    n_nodes = len(stage1_labels)
    base_v = "joint_fusion" if spec.view == "joint_fusion_label" else spec.view
    feat_dim = views[base_v].shape[1] + (2 * len(relations) if (spec.view == "joint_fusion_label" and relations) else 0)

    if npz_path.is_file() and json_path.is_file():
        with np.load(npz_path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["mixture_ids"], mixture_ids)
            has_query = ("calib" in z.files) and ("test" in z.files)
            if not need_query or has_query:
                payload = {"mixture_ids": z["mixture_ids"], "oof": z["oof"]}
                if has_query:
                    payload["calib"] = z["calib"]
                    payload["test"] = z["test"]
                return payload, json.loads(json_path.read_text(encoding="utf-8"))

    # Step A: Compute OOF if not already cached
    if npz_path.is_file() and json_path.is_file():
        with np.load(npz_path, allow_pickle=False) as z:
            oof = z["oof"].copy()
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        t0 = time.perf_counter()
        oof = np.empty((len(mixture_ids), 2), dtype=np.float64)
        for avail_ids, held_pos, held_ids in folds:
            cap = ET_TRAINING_CAP if spec.family == "ET" else context_cap
            rows = stratified_cap(avail_ids, stage1_labels, cap, seed)
            lf_mat = (
                compute_fold_safe_label_features(n_nodes, relations, stage1_labels, avail_ids)
                if spec.view == "joint_fusion_label"
                else None
            )
            eff_chunk = _effective_chunk_size(spec, feat_dim, len(rows), base_chunk_size)
            x_tr = _slice_features(spec.view, views, rows, lf_mat)
            y_tr = stage1_labels[rows]
            if not np.isin(y_tr, [0, 1]).all():
                raise RuntimeError("Stage-1 label firewall triggered in OOF fit")
            clf = _instantiate_g_model(spec, seed, assets, use_query_cache=(len(held_ids) > 256))
            clf.fit(x_tr, y_tr)
            oof[held_pos] = predict_chunks_safe_g(clf, spec.view, views, held_ids, eff_chunk, lf_mat)
            del clf, x_tr, lf_mat
            gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        oof_sec = round(time.perf_counter() - t0, 3)
        meta = {
            "component": spec.name,
            "family": spec.family,
            "view": spec.view,
            "context_cap": ET_TRAINING_CAP if spec.family == "ET" else context_cap,
            "mixture_rows": int(len(mixture_ids)),
            "oof_seconds": oof_sec,
            "query_seconds": 0.0,
            "total_seconds": oof_sec,
        }
        if not need_query:
            tmp_npz = cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
            np.savez(tmp_npz, mixture_ids=mixture_ids, oof=oof)
            tmp_npz.replace(npz_path)
            tmp_js = cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
            tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
            tmp_js.replace(json_path)
            print(json.dumps({"g_oof_cached": f"{dataset}/seed{seed}/{spec.name}", "oof_sec": oof_sec}), flush=True)
            return {"mixture_ids": mixture_ids, "oof": oof}, meta

    # Step B: Fit on full `fit_ids` (capped at `context_cap`) and predict `calibration U test`
    t_q0 = time.perf_counter()
    cap_full = ET_TRAINING_CAP if spec.family == "ET" else context_cap
    full_rows = stratified_cap(fit_ids, stage1_labels, cap_full, seed)
    lf_full = (
        compute_fold_safe_label_features(n_nodes, relations, stage1_labels, fit_ids)
        if spec.view == "joint_fusion_label"
        else None
    )
    eff_chunk = _effective_chunk_size(spec, feat_dim, len(full_rows), base_chunk_size)
    x_full = _slice_features(spec.view, views, full_rows, lf_full)
    y_full = stage1_labels[full_rows]
    if not np.isin(y_full, [0, 1]).all():
        raise RuntimeError("Stage-1 label firewall triggered in full fit")
    query_ids = np.concatenate([calib_ids, test_ids])
    use_qcache = len(query_ids) > 256
    clf_full = _instantiate_g_model(spec, seed, assets, use_query_cache=use_qcache)
    clf_full.fit(x_full, y_full)
    query_post = predict_chunks_safe_g(clf_full, spec.view, views, query_ids, eff_chunk, lf_full)
    n_cal = len(calib_ids)
    calib_post = query_post[:n_cal]
    test_post = query_post[n_cal:]
    del clf_full, x_full, lf_full, query_post
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    q_sec = round(time.perf_counter() - t_q0, 3)
    meta["query_seconds"] = q_sec
    meta["total_seconds"] = round(float(meta["oof_seconds"]) + q_sec, 3)
    payload = {"mixture_ids": mixture_ids, "oof": oof, "calib": calib_post, "test": test_post}
    tmp_npz = cache_dir / f"{spec.name}.{os.getpid()}.tmp.npz"
    np.savez(tmp_npz, **payload)
    tmp_npz.replace(npz_path)
    tmp_js = cache_dir / f"{spec.name}.{os.getpid()}.tmp.json"
    tmp_js.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_js.replace(json_path)
    print(json.dumps({"g_query_cached": f"{dataset}/seed{seed}/{spec.name}", "query_sec": q_sec}), flush=True)
    return payload, meta


def run_one_g_case(
    dataset: str,
    seed: int,
    frozen_spec: dict,
    g_masks_npz: Path,
    views_root: Path,
    relations_dir: Path | None,
    cache_root: Path,
    formal_dir: Path,
    assets: dict,
    chunk_size: int = 2048,
    include_refit_label: bool = True,
    verify_mask_sha: bool = True,
) -> dict:
    out_dir = formal_dir / "G" / dataset / f"seed{seed}"
    rec_path = out_dir / "record.json"
    if rec_path.is_file() and (out_dir / "predictions.npz").is_file():
        print(json.dumps({"skip_completed_G": f"G/{dataset}/seed{seed}"}), flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    claim_dir = formal_dir / "G" / dataset / f".claim_seed{seed}"
    claim_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        claim_dir.mkdir(exist_ok=False)
    except FileExistsError:
        print(json.dumps({"skip_claimed_G": f"G/{dataset}/seed{seed}"}), flush=True)
        return {}

    try:
        t_case = time.perf_counter()
        split = load_g_split(dataset, g_masks_npz, verify_sha=verify_mask_sha)
        fit_ids = split["fit"]
        calib_ids = split["calibration"]
        test_ids = split["test"]

        # Strict Stage-1 label firewall: mask everything outside `fit` with -1!
        stage1_labels = np.full(len(split["labels"]), -1, dtype=np.int64)
        stage1_labels[fit_ids] = split["labels"][fit_ids]

        vdir = views_root / dataset
        views = {v: np.load(vdir / f"{v}.npy", mmap_mode="r") for v in VIEW_NAMES}

        has_rel = (
            include_refit_label
            and relations_dir is not None
            and (relations_dir / f"{dataset}.npz").is_file()
        )
        relations = (
            load_incoming_relations_npz(relations_dir / f"{dataset}.npz", len(stage1_labels))
            if has_rel
            else None
        )

        arm_defs = build_g_arms(frozen_spec, include_refit_label=has_rel)
        specs = all_g_components(include_refit_label=has_rel)
        needed_names: list[str] = []
        for adef in arm_defs.values():
            for cname in adef["components"]:
                if cname not in needed_names:
                    needed_names.append(cname)

        c_dir = cache_root / "G" / dataset / f"seed{seed}"
        comp_data: dict[str, dict[str, np.ndarray]] = {}
        comp_timings: dict[str, dict] = {}

        # Step 1: Compute 5-fold OOF on `mixture_ids` for all candidate components (ZERO calib/test queries yet!)
        for cname in needed_names:
            data, meta = ensure_g_component(
                specs[cname], dataset, seed, views, relations,
                fit_ids, stage1_labels, calib_ids, test_ids,
                c_dir, assets, chunk_size, need_query=False,
            )
            comp_data[cname] = data
            comp_timings[cname] = meta

        mixture_ids = comp_data[needed_names[0]]["mixture_ids"]
        y_oof = stage1_labels[mixture_ids]

        # Step 2: Fit Stage-2 simplex weights (KKT <= 1e-7) & BCTS (grad <= 1e-6) strictly on `fit` OOF (`val=None`)
        fitted_arms: dict[str, tuple[list[str], dict]] = {}
        active_query_needed: set[str] = set()
        for arm_name, adef in arm_defs.items():
            c_list = adef["components"]
            oof_stack = np.stack([comp_data[c]["oof"] for c in c_list])
            st = solve_weights_and_bcts(
                oof_stack, y_oof, c_list, val=None, y_val=None,
                uniform_weights=adef["uniform"], use_bcts=adef["bcts"],
            )
            fitted_arms[arm_name] = (c_list, st)
            for c_act in st["active_components"]:
                active_query_needed.add(c_act)

        # Step 3: Query `calibration U test` ONLY for active KKT components (`w_m > 0`)!
        ordered_active = [c for c in needed_names if c in active_query_needed]
        print(json.dumps({
            "g_active_support": f"G/{dataset}/seed{seed}",
            "active_count": len(ordered_active),
            "total_pool": len(needed_names),
            "active_components": ordered_active,
        }), flush=True)
        for cname in ordered_active:
            if "calib" not in comp_data[cname] or "test" not in comp_data[cname]:
                data, meta = ensure_g_component(
                    specs[cname], dataset, seed, views, relations,
                    fit_ids, stage1_labels, calib_ids, test_ids,
                    c_dir, assets, chunk_size, need_query=True,
                )
                comp_data[cname] = data
                comp_timings[cname] = meta

        # Step 4: Sole evaluation boundary reading `calibration` (threshold selection) and `test` (single evaluation)
        y_calib = split["labels"][calib_ids]
        y_test = split["labels"][test_ids]

        out_dir.mkdir(parents=True, exist_ok=True)
        pred_arrays: dict[str, np.ndarray] = {
            "mixture_ids": mixture_ids,
            "calibration_ids": calib_ids,
            "test_ids": test_ids,
        }
        arm_records: dict[str, dict] = {}

        for arm_name, (c_list, st) in fitted_arms.items():
            sparse_calib = {idx: comp_data[c_list[idx]]["calib"] for idx in st["active_indices"]}
            sparse_test = {idx: comp_data[c_list[idx]]["test"] for idx in st["active_indices"]}
            p_calib = predict_from_fit(st, sparse_calib, len(y_calib))
            p_test = predict_from_fit(st, sparse_test, len(y_test))
            threshold = find_threshold(y_calib, p_calib)
            sel_metrics = score_all(y_calib, p_calib, threshold, calib_ids)
            test_metrics = score_all(y_test, p_test, threshold, test_ids)

            pred_arrays[f"{arm_name}__oof_p1"] = st["cal_oof_p1"]
            pred_arrays[f"{arm_name}__calib_p1"] = p_calib
            pred_arrays[f"{arm_name}__test_p1"] = p_test

            arm_records[arm_name] = {
                "components": c_list,
                "weights": dict(zip(c_list, st["weights"])),
                "active_components": st["active_components"],
                "certificate": st["certificate"],
                "bcts": st["bcts"],
                "threshold": threshold,
                "threshold_source": "calibration",
                "weight_fit_source": "fit_oof",
                "bcts_fit_source": "fit_oof" if st["bcts"]["solver"] != "identity" else "none",
                "weight_fit_rows": int(len(mixture_ids)),
                "bcts_fit_rows": int(len(mixture_ids)),
                "selection": sel_metrics,
                "test": test_metrics,
            }

        pred_path = out_dir / "predictions.npz"
        tmp_pred = out_dir / f"predictions.{os.getpid()}.tmp.npz"
        np.savez(tmp_pred, **pred_arrays)
        tmp_pred.replace(pred_path)
        pred_sha = sha256_file(pred_path)

        gpu_name = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

        record = {
            "status": "completed",
            "host": socket.gethostname(),
            "gpu_name": gpu_name,
            "protocol": "G",
            "dataset": dataset,
            "seed": seed,
            "context_cap": TSOCIAL_CONTEXT_CAP if dataset == "tsocial" else DEFAULT_CONTEXT_CAP,
            "mixture_rows": int(len(mixture_ids)),
            "fit_rows": int(len(fit_ids)),
            "calibration_rows": int(len(calib_ids)),
            "test_rows": int(len(test_ids)),
            "mask_sha256": split["mask_sha256"],
            "masks_file_sha256": split["masks_file_sha256"],
            "predictions_sha256": pred_sha,
            "elapsed_seconds": round(time.perf_counter() - t_case, 3),
            "component_timings": comp_timings,
            "arms": arm_records,
        }
        tmp_rec = out_dir / f"record.{os.getpid()}.tmp.json"
        tmp_rec.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp_rec.replace(rec_path)
        print(json.dumps({
            "completed_G": f"G/{dataset}/seed{seed}",
            "sec": record["elapsed_seconds"],
            "10TFM_roc_prc_mf1": [
                round(arm_records["BRACE_Ultra"]["test"][k] * 100.0, 2)
                for k in ("auroc", "auprc", "macro_f1")
            ],
            "12TFM_roc_prc_mf1": [
                round(arm_records["BRACE_Ultra_12TFM"]["test"][k] * 100.0, 2)
                for k in ("auroc", "auprc", "macro_f1")
            ],
            "RefitLabel_roc_prc_mf1": (
                [round(arm_records["BRACE_Ultra_RefitLabel"]["test"][k] * 100.0, 2) for k in ("auroc", "auprc", "macro_f1")]
                if "BRACE_Ultra_RefitLabel" in arm_records
                else None
            ),
        }), flush=True)
        return record
    finally:
        shutil.rmtree(claim_dir, ignore_errors=True)


def aggregate_g_results(formal_dir: Path, out_dir: Path) -> dict:
    """Aggregate all completed Protocol G records into `summary_protocol_G.json` and `per_run_protocol_G.csv`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    per_run_rows: list[dict] = []

    for rec_path in sorted((formal_dir / "G").glob("*/seed*/record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        ds = rec["dataset"]
        seed = int(rec["seed"])
        for arm_name, arm_rec in rec["arms"].items():
            grouped.setdefault((ds, arm_name), []).append((seed, arm_rec["test"]))
            per_run_rows.append({
                "protocol": "G",
                "dataset": ds,
                "seed": seed,
                "arm": arm_name,
                "auroc_pct": round(arm_rec["test"]["auroc"] * 100.0, 4),
                "auprc_pct": round(arm_rec["test"]["auprc"] * 100.0, 4),
                "macro_f1_pct": round(arm_rec["test"]["macro_f1"] * 100.0, 4),
                "rec_at_k_pct": round(arm_rec["test"]["rec_at_k"] * 100.0, 4),
                "threshold": round(float(arm_rec["threshold"]), 4),
                "support_size": arm_rec["certificate"]["support_size"],
                "max_kkt_residual": arm_rec["certificate"]["max_kkt_residual"],
                "bcts_grad": arm_rec["bcts"]["grad"],
            })

    summary: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for (ds, arm_name), items in sorted(grouped.items()):
        items.sort(key=lambda x: x[0])
        agg = summarize_seeds([m for _, m in items])
        summary.setdefault(ds, {})[arm_name] = {
            "seeds": [s for s, _ in items],
            "metrics": agg,
        }
        csv_rows.append({
            "protocol": "G",
            "dataset": ds,
            "arm": arm_name,
            "n_seeds": agg["auroc"]["n"],
            "auroc_mean": agg["auroc"]["mean_pct"],
            "auroc_std": agg["auroc"]["std_ddof1_pct"],
            "auprc_mean": agg["auprc"]["mean_pct"],
            "auprc_std": agg["auprc"]["std_ddof1_pct"],
            "macro_f1_mean": agg["macro_f1"]["mean_pct"],
            "macro_f1_std": agg["macro_f1"]["std_ddof1_pct"],
            "rec_at_k_mean": agg["rec_at_k"]["mean_pct"],
            "rec_at_k_std": agg["rec_at_k"]["std_ddof1_pct"],
        })

    out_json = out_dir / "summary_protocol_G.json"
    out_json.write_text(json.dumps({"protocol": "G", "summary": summary}, indent=2) + "\n", encoding="utf-8", newline="\n")

    if csv_rows:
        with (out_dir / "summary_protocol_G.csv").open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    if per_run_rows:
        per_run_rows.sort(key=lambda r: (r["dataset"], r["arm"], r["seed"]))
        with (out_dir / "per_run_protocol_G.csv").open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(per_run_rows[0].keys()))
            w.writeheader()
            w.writerows(per_run_rows)

    print(json.dumps({"aggregated_protocol_G_groups": len(csv_rows)}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(G_SEEDS))
    _default_spec = THIS_DIR / "results/frozen_v4_spec.json"
    if not _default_spec.is_file():
        _default_spec = THIS_DIR.parents[1] / "results/brace_ultra/frozen_v4_spec.json"
    parser.add_argument("--frozen-spec", type=Path, default=_default_spec)
    parser.add_argument("--g-masks-npz", type=Path, required=True)
    parser.add_argument("--views-root", type=Path, required=True)
    parser.add_argument("--relations-dir", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--formal-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assets-json", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--no-refit-label", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_g_results(args.formal_dir, args.out_dir)
        return

    frozen_spec = json.loads(args.frozen_spec.read_text(encoding="utf-8"))
    if frozen_spec.get("status") != "FROZEN":
        raise RuntimeError("frozen_v4_spec.json is not FROZEN")

    assets = default_assets()
    if args.assets_json is not None:
        raw_assets = json.loads(args.assets_json.read_text(encoding="utf-8"))
        for k, v in raw_assets.items():
            assets[k] = Path(v) if k in ("shared_dir", "limix_repo", "ckpt_limix", "limix_config", "ckpt_v2", "ckpt_v25") else v

    for ds in args.datasets:
        for sd in args.seeds:
            if sd not in G_SEEDS:
                raise ValueError(f"Protocol G requires seed in 0..9, got {sd}")
            run_one_g_case(
                ds, sd, frozen_spec,
                g_masks_npz=args.g_masks_npz,
                views_root=args.views_root,
                relations_dir=args.relations_dir,
                cache_root=args.cache_root,
                formal_dir=args.formal_dir,
                assets=assets,
                chunk_size=args.chunk_size,
                include_refit_label=not args.no_refit_label,
            )

    aggregate_g_results(args.formal_dir, args.out_dir)


if __name__ == "__main__":
    main()
