import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import dgl
import dgl.function as fn
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.utils.extmath import randomized_svd
import torch

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
TFM4GAD_DIR = SHARED / "TFM4GAD" / "LimiX" / "tfm4gad"
sys.path.insert(0, str(TFM4GAD_DIR))

from augment import (
    augment_node_features,
    bwgnn_feature_augment,
    calculate_theta,
    compute_degree_encoding,
    compute_pagerank,
    get_laplacian_pe,
    sage_feature_augment,
)
from dataloader import load_data
from misc import get_training_config, set_seed

WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
DATA_DIR = WORK_DIR / "data_gadbench"
AUG_B_DIR = WORK_DIR / "aug_B"
CONFIG_PATH = TFM4GAD_DIR / "icl.conf.yaml"

EXPECTED_DIMS = {
    "amazon": 68,
    "yelp": 114,
    "tfinance": 48,
    "tsocial": 58,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bwgnn_feature_augment_fast(graph: dgl.DGLGraph, feat: torch.Tensor, num_layers: int = 2) -> torch.Tensor:
    """Equivalent BWGNN polynomial filter bank using d SpMMs instead of d*(d+1) SpMMs."""
    thetas = calculate_theta(d=num_layers)
    with graph.local_scope():
        d_invsqrt = torch.pow(graph.in_degrees().float().clamp(min=1), -0.5).unsqueeze(-1).to(feat.device)
        powers = [feat]
        cur = feat
        for _ in range(num_layers):
            graph.ndata["h"] = cur * d_invsqrt
            graph.update_all(fn.copy_u("h", "m"), fn.sum("m", "h"))
            cur = cur - graph.ndata.pop("h") * d_invsqrt
            powers.append(cur)

    results = []
    for theta in thetas:
        h = theta[0] * powers[0]
        for k in range(1, len(theta)):
            h = h + theta[k] * powers[k]
        results.append(h)
    return torch.cat(results, dim=-1)


def compute_tsocial_lappe_variants(g: dgl.DGLGraph, k: int, cache_dir: Path) -> dict[str, tuple[torch.Tensor, float]]:
    """Compute both commit 5bb1367 eigsh(2I-L) and commit 4bb8a51 randomized_svd(L) LapPE on T-Social."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    num_nodes = g.num_nodes()

    t0 = time.time()
    A = g.adj_external(scipy_fmt="csr")
    deg_inv_sqrt = 1.0 / np.sqrt(np.clip(g.in_degrees().numpy(), 1, None))
    D_half = sp.diags(deg_inv_sqrt, dtype=float)
    L = sp.eye(num_nodes) - D_half @ A @ D_half
    M = sp.csr_matrix(2 * sp.eye(num_nodes) - L)
    prep_sec = time.time() - t0
    print(f"[tsocial LapPE] Built sparse L and M=2I-L in {prep_sec:.2f}s", flush=True)

    out = {}

    # Variant 1: commit 5bb1367 default eigsh(2I - L, k=k+1, which="LA", tol=1e-4, v0=RandomState(0).rand(n))
    eigsh_cache = cache_dir / "tsocial_lap_pe_eigsh.pt"
    set_seed(0)
    t1 = time.time()
    v0 = np.random.RandomState(0).rand(num_nodes)
    eigvals, eigvecs = eigsh(M, k=k + 1, which="LA", tol=1e-4, v0=v0)
    pe_vecs_eigsh = eigvecs[:, np.argsort(-eigvals)][:, 1 : k + 1]
    rand_sign_eigsh = 2 * (np.random.rand(k) > 0.5) - 1.0
    pe_eigsh = torch.tensor(pe_vecs_eigsh * rand_sign_eigsh, dtype=torch.float32)
    eigsh_sec = time.time() - t1
    torch.save(pe_eigsh, eigsh_cache)
    lap_eigs = 2.0 - np.sort(eigvals)[::-1]
    print(
        f"[tsocial LapPE] eigsh(2I-L) converged in {eigsh_sec:.2f}s; smallest Laplacian eigvals={lap_eigs[:6].tolist()}",
        flush=True,
    )
    out["eigsh_5bb1367"] = (pe_eigsh, eigsh_sec)

    # Variant 2: commit 4bb8a51 original paper code: randomized_svd(L, n_components=k+1, random_state=0)
    rsvd_l_cache = cache_dir / "tsocial_lap_pe_rsvd_L_4bb8a51.pt"
    set_seed(0)
    t2 = time.time()
    U_L, Sigma_L, _ = randomized_svd(L, n_components=k + 1, random_state=0)
    pe_vecs_rsvd_L = U_L[:, 1 : k + 1]
    rand_sign_rsvd_L = 2 * (np.random.rand(k) > 0.5) - 1.0
    pe_rsvd_L = torch.tensor(pe_vecs_rsvd_L * rand_sign_rsvd_L, dtype=torch.float32)
    rsvd_l_sec = time.time() - t2
    torch.save(pe_rsvd_L, rsvd_l_cache)
    print(
        f"[tsocial LapPE] randomized_svd(L) [4bb8a51] done in {rsvd_l_sec:.2f}s; top singular vals of L={Sigma_L[:6].tolist()}",
        flush=True,
    )
    out["rsvd_L_4bb8a51"] = (pe_rsvd_L, rsvd_l_sec)

    # Variant 3: commit 5bb1367 randomized_svd(2I - L, n_components=k+1, random_state=0)
    rsvd_m_cache = cache_dir / "tsocial_lap_pe_rsvd_M_5bb1367.pt"
    set_seed(0)
    t3 = time.time()
    U_M, Sigma_M, _ = randomized_svd(M, n_components=k + 1, random_state=0)
    pe_vecs_rsvd_M = U_M[:, 1 : k + 1]
    rand_sign_rsvd_M = 2 * (np.random.rand(k) > 0.5) - 1.0
    pe_rsvd_M = torch.tensor(pe_vecs_rsvd_M * rand_sign_rsvd_M, dtype=torch.float32)
    rsvd_m_sec = time.time() - t3
    torch.save(pe_rsvd_M, rsvd_m_cache)
    print(
        f"[tsocial LapPE] randomized_svd(2I-L) [5bb1367] done in {rsvd_m_sec:.2f}s; 2-Sigma_M={(2.0 - Sigma_M[:6]).tolist()}",
        flush=True,
    )
    out["rsvd_M_5bb1367"] = (pe_rsvd_M, rsvd_m_sec)

    return out


def build_one(dataset: str, verify_bwgnn: bool = True) -> dict:
    AUG_B_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(0)
    conf = get_training_config(dataset, config_path=str(CONFIG_PATH))
    for key in ["pagerank", "laplacian_pe"]:
        if key in conf.get("augmentation", {}) and "cache_dir" in conf["augmentation"][key]:
            conf["augmentation"][key]["cache_dir"] = str(DATA_DIR / conf["augmentation"][key]["cache_dir"])

    t0 = time.time()
    g, x, y, train_masks, val_masks, test_masks = load_data(
        dataset,
        root=str(DATA_DIR),
        n_anomalies=conf.get("n_anomalies", 20),
        feat_trans=conf.get("feat_trans", "no"),
    )
    load_sec = time.time() - t0
    print(f"[{dataset}] Loaded graph ({g.num_nodes()} nodes, {g.num_edges()} edges) in {load_sec:.2f}s", flush=True)

    bwgnn_check = None
    if verify_bwgnn and dataset in ("amazon", "yelp"):
        d_cfg = conf["augmentation"]["neighbor"]["num_layers"]
        ref_cfg = bwgnn_feature_augment(g, x, num_layers=d_cfg)
        fast_cfg = bwgnn_feature_augment_fast(g, x, num_layers=d_cfg)
        diff_cfg = float((ref_cfg - fast_cfg).abs().max().item())
        ref_d3 = bwgnn_feature_augment(g, x, num_layers=3)
        fast_d3 = bwgnn_feature_augment_fast(g, x, num_layers=3)
        diff_d3 = float((ref_d3 - fast_d3).abs().max().item())
        assert diff_cfg < 1e-5 and diff_d3 < 1e-5, f"BWGNN fast diff too large: {diff_cfg}, {diff_d3}"
        bwgnn_check = {
            f"max_abs_diff_d{d_cfg}": diff_cfg,
            "max_abs_diff_d3": diff_d3,
        }
        print(f"[{dataset}] BWGNN fast equivalence verified: {bwgnn_check}", flush=True)

    masks_path = AUG_B_DIR / f"{dataset}_labels_masks.npz"
    np.savez_compressed(
        masks_path,
        y=y.cpu().numpy().ravel().astype(np.int64),
        train_masks=train_masks.cpu().numpy().astype(bool),
        val_masks=val_masks.cpu().numpy().astype(bool),
        test_masks=test_masks.cpu().numpy().astype(bool),
    )

    if dataset != "tsocial":
        # Remove any existing LapPE cache before fresh seed=0 run so sign-flip matches fresh official run
        lap_cache = Path(conf["augmentation"]["laplacian_pe"]["cache_dir"]) / f"{dataset}_lap_pe.pt"
        if lap_cache.exists():
            lap_cache.unlink()
        set_seed(0)
        t_aug = time.time()
        features = augment_node_features(g, x, conf["augmentation"])
        aug_sec = time.time() - t_aug
        feat_np = np.ascontiguousarray(features.cpu().numpy(), dtype=np.float32)
        assert feat_np.shape == (g.num_nodes(), EXPECTED_DIMS[dataset]), (
            f"Unexpected shape {feat_np.shape} != {(g.num_nodes(), EXPECTED_DIMS[dataset])}"
        )
        assert np.isfinite(feat_np).all(), f"Non-finite augmented features in {dataset}"
        out_npy = AUG_B_DIR / f"{dataset}.npy"
        np.save(out_npy, feat_np)
        meta = {
            "dataset": dataset,
            "protocol": "B",
            "num_nodes": int(g.num_nodes()),
            "num_edges": int(g.num_edges()),
            "raw_dim": int(x.shape[1]),
            "aug_dim": int(feat_np.shape[1]),
            "dtype": str(feat_np.dtype),
            "load_seconds": load_sec,
            "aug_seconds": aug_sec,
            "npy_path": str(out_npy),
            "npy_sha256": sha256_file(out_npy),
            "masks_path": str(masks_path),
            "masks_sha256": sha256_file(masks_path),
            "bwgnn_fast_equivalence": bwgnn_check,
            "config": conf,
        }
        (AUG_B_DIR / f"{dataset}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[{dataset}] Saved {out_npy} shape={feat_np.shape} in {aug_sec:.2f}s", flush=True)
        return meta
    else:
        aug_conf = conf["augmentation"]
        t_base = time.time()
        print("[tsocial] Computing fast BWGNN(d=3) neighbor augmentation...", flush=True)
        h_nbr = bwgnn_feature_augment_fast(g, x, num_layers=aug_conf["neighbor"]["num_layers"])
        print("[tsocial] Computing degree + PageRank...", flush=True)
        h_deg = compute_degree_encoding(g, log=aug_conf["degree"].get("log", True))
        pr_conf = aug_conf["pagerank"]
        h_pr = compute_pagerank(
            g,
            alpha=pr_conf.get("alpha", 0.85),
            max_iterations=pr_conf.get("max_iterations", 100),
            tol=pr_conf.get("tol", 1e-6),
            log=pr_conf.get("log", True),
            cache_dir=pr_conf["cache_dir"],
        )
        base_42 = torch.cat([h_nbr, h_deg, h_pr], dim=-1)
        base_sec = time.time() - t_base
        print(f"[tsocial] Base 42d features computed in {base_sec:.2f}s", flush=True)

        lappe_variants = compute_tsocial_lappe_variants(
            g, k=aug_conf["laplacian_pe"].get("k", 16), cache_dir=Path(aug_conf["laplacian_pe"]["cache_dir"])
        )
        variant_metas = {}
        for vname, (pe_tensor, pe_sec) in lappe_variants.items():
            full_feat = torch.cat([base_42, pe_tensor], dim=-1)
            feat_np = np.ascontiguousarray(full_feat.cpu().numpy(), dtype=np.float32)
            assert feat_np.shape == (g.num_nodes(), EXPECTED_DIMS["tsocial"])
            assert np.isfinite(feat_np).all(), f"Non-finite features in tsocial {vname}"
            suffix = "" if vname == "eigsh_5bb1367" else f"_{vname}"
            out_npy = AUG_B_DIR / f"tsocial{suffix}.npy"
            np.save(out_npy, feat_np)
            variant_metas[vname] = {
                "lappe_seconds": pe_sec,
                "total_aug_seconds": base_sec + pe_sec,
                "npy_path": str(out_npy),
                "npy_sha256": sha256_file(out_npy),
            }
            print(f"[tsocial] Saved {out_npy} ({vname}) shape={feat_np.shape}", flush=True)

        meta = {
            "dataset": "tsocial",
            "protocol": "B",
            "num_nodes": int(g.num_nodes()),
            "num_edges": int(g.num_edges()),
            "raw_dim": int(x.shape[1]),
            "aug_dim": EXPECTED_DIMS["tsocial"],
            "dtype": "float32",
            "load_seconds": load_sec,
            "base_42d_seconds": base_sec,
            "variants": variant_metas,
            "masks_path": str(masks_path),
            "masks_sha256": sha256_file(masks_path),
            "config": conf,
        }
        (AUG_B_DIR / "tsocial_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["amazon", "yelp", "tfinance"])
    args = parser.parse_args()

    summary = {}
    for ds in args.datasets:
        summary[ds] = build_one(ds)

    out_summary = WORK_DIR / "results" / "aug_B_build_log.json"
    existing = {}
    if out_summary.exists():
        existing = json.loads(out_summary.read_text(encoding="utf-8"))
    existing.update(summary)
    out_summary.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("BUILD_AUG_B_OK", list(summary.keys()))


if __name__ == "__main__":
    main()
