import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import dgl
import numpy as np
import torch

SHARED = Path(os.environ.get("BRACE_SHARED_ASSETS", "./shared_assets"))
TFM4GAD_DIR = SHARED / "TFM4GAD" / "LimiX" / "tfm4gad"
sys.path.insert(0, str(TFM4GAD_DIR))

from augment import (
    augment_node_features,
    compute_degree_encoding,
    compute_pagerank,
)
from misc import get_training_config, set_seed

WORK_DIR = Path(os.environ.get("TFM4GAD_WORK_DIR", "./work_tfm4gad"))
sys.path.insert(0, str(WORK_DIR / "scripts"))
from build_aug_B import EXPECTED_DIMS, bwgnn_feature_augment_fast, compute_tsocial_lappe_variants, sha256_file

PUBLIC_GAD_DATA = Path("./public_gad/data")
DATA_S_DIR = WORK_DIR / "data_protocol_s"
AUG_S_DIR = WORK_DIR / "aug_S"
PINNED_SPLITS_DIR = SHARED / "pinned_splits"
CONFIG_PATH = TFM4GAD_DIR / "icl.conf.yaml"


def setup_protocol_s_symlinks() -> None:
    """Create isolated directory with file-level symlinks to /public_gad/data so zero files/locks touch public_gad."""
    DATA_S_DIR.mkdir(parents=True, exist_ok=True)
    for item in PUBLIC_GAD_DATA.iterdir():
        if item.name.startswith("resume_") or item.name.startswith("transfer_") or item.name == "gadbench":
            continue
        dest = DATA_S_DIR / item.name
        if item.is_dir():
            if dest.is_symlink():
                dest.unlink()
            dest.mkdir(parents=True, exist_ok=True)
            for child in item.iterdir():
                clink = dest / child.name
                if not clink.exists() and not clink.is_symlink():
                    clink.symlink_to(child)
        else:
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(item)


def load_protocol_s_graph(dataset: str) -> tuple[dgl.DGLGraph, torch.Tensor, np.ndarray]:
    setup_protocol_s_symlinks()
    if dataset in ("amazon", "yelp"):
        cls = dgl.data.FraudAmazonDataset if dataset == "amazon" else dgl.data.FraudYelpDataset
        ds_obj = cls(raw_dir=str(DATA_S_DIR), random_seed=7537, verbose=False)
        g_het = ds_obj[0]
        g = dgl.to_homogeneous(g_het, ndata=["feature", "label"])
        x = g.ndata.pop("feature").float()
        _ = g.ndata.pop("label")
    elif dataset in ("tfinance", "tsocial"):
        g = dgl.load_graphs(str(DATA_S_DIR / dataset))[0][0]
        x = g.ndata.pop("feature").float()
        if "label" in g.ndata:
            _ = g.ndata.pop("label")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    g = dgl.to_bidirected(g)
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)
    g.name = f"{dataset}_S"

    with np.load(PINNED_SPLITS_DIR / f"{dataset}.npz", allow_pickle=False) as z:
        labels = z["label"].astype(np.int64).ravel()
    assert g.num_nodes() == len(labels), f"Node count mismatch: {g.num_nodes()} != {len(labels)}"
    return g, x, labels


def build_one_s(dataset: str, tsocial_lappe_mode: str = "eigsh_5bb1367") -> dict:
    AUG_S_DIR.mkdir(parents=True, exist_ok=True)
    cache_root = DATA_S_DIR / "tfm4gad_caches"
    cache_root.mkdir(parents=True, exist_ok=True)

    set_seed(0)
    conf = get_training_config(dataset, config_path=str(CONFIG_PATH))
    for key in ["pagerank", "laplacian_pe"]:
        if key in conf.get("augmentation", {}) and "cache_dir" in conf["augmentation"][key]:
            conf["augmentation"][key]["cache_dir"] = str(cache_root / conf["augmentation"][key]["cache_dir"])

    t0 = time.time()
    g, x, labels = load_protocol_s_graph(dataset)
    load_sec = time.time() - t0
    print(f"[S | {dataset}] Loaded graph ({g.num_nodes()} nodes, {g.num_edges()} edges) in {load_sec:.2f}s", flush=True)

    # Check ifaug_B already has identical graph+features on tsocial to avoid redundant 5.78M eigendecomp if bitwise equal
    aug_b_npy = WORK_DIR / "aug_B" / f"{dataset}.npy"

    if dataset != "tsocial":
        lap_cache = Path(conf["augmentation"]["laplacian_pe"]["cache_dir"]) / f"{g.name}_lap_pe.pt"
        if lap_cache.exists():
            lap_cache.unlink()
        set_seed(0)
        t_aug = time.time()
        features = augment_node_features(g, x, conf["augmentation"])
        aug_sec = time.time() - t_aug
        feat_np = np.ascontiguousarray(features.cpu().numpy(), dtype=np.float32)
        assert feat_np.shape == (g.num_nodes(), EXPECTED_DIMS[dataset])
        assert np.isfinite(feat_np).all()
        out_npy = AUG_S_DIR / f"{dataset}.npy"
        np.save(out_npy, feat_np)

        max_diff_vs_B = None
        if aug_b_npy.exists():
            b_arr = np.load(aug_b_npy, mmap_mode="r")
            if b_arr.shape == feat_np.shape:
                max_diff_vs_B = float(np.max(np.abs(feat_np - b_arr)))

        meta = {
            "dataset": dataset,
            "protocol": "S",
            "num_nodes": int(g.num_nodes()),
            "num_edges": int(g.num_edges()),
            "raw_dim": int(x.shape[1]),
            "aug_dim": int(feat_np.shape[1]),
            "load_seconds": load_sec,
            "aug_seconds": aug_sec,
            "npy_path": str(out_npy),
            "npy_sha256": sha256_file(out_npy),
            "max_abs_diff_vs_aug_B": max_diff_vs_B,
        }
        (AUG_S_DIR / f"{dataset}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[S | {dataset}] Saved {out_npy} shape={feat_np.shape} (diff_vs_B={max_diff_vs_B})", flush=True)
        return meta
    else:
        # For T-Social: verify whether Protocol S graph (edges + x) is bitwise identical to Protocol B tsocial!
        g_b = dgl.load_graphs(str(WORK_DIR / "data_gadbench" / "tsocial"))[0][0]
        x_b = g_b.ndata.pop("feature").float()
        g_b = dgl.add_self_loop(dgl.remove_self_loop(dgl.to_bidirected(g_b)))
        same_x = bool(torch.equal(x, x_b))
        u_s, v_s = g.edges()
        u_b, v_b = g_b.edges()
        same_edges = bool(torch.equal(u_s, u_b) and torch.equal(v_s, v_b))
        del g_b, x_b, u_s, v_s, u_b, v_b
        print(f"[S | tsocial] Graph equivalence vs Protocol B: same_x={same_x}, same_edges={same_edges}", flush=True)

        suffix = "" if tsocial_lappe_mode == "eigsh_5bb1367" else f"_{tsocial_lappe_mode}"
        src_b_npy = WORK_DIR / "aug_B" / f"tsocial{suffix}.npy"
        out_npy = AUG_S_DIR / "tsocial.npy"
        if same_x and same_edges and src_b_npy.exists():
            if out_npy.exists() or out_npy.is_symlink():
                out_npy.unlink()
            out_npy.symlink_to(src_b_npy)
            meta = {
                "dataset": "tsocial",
                "protocol": "S",
                "num_nodes": int(g.num_nodes()),
                "num_edges": int(g.num_edges()),
                "raw_dim": int(x.shape[1]),
                "aug_dim": EXPECTED_DIMS["tsocial"],
                "same_x_as_B": same_x,
                "same_edges_as_B": same_edges,
                "reused_aug_B_symlink": str(src_b_npy),
                "lappe_mode": tsocial_lappe_mode,
                "npy_sha256": sha256_file(src_b_npy),
            }
            (AUG_S_DIR / "tsocial_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[S | tsocial] Bitwise-identical graph+features verified; symlinked {out_npy} -> {src_b_npy}", flush=True)
            return meta

        # Fallback full computation if graph differed
        aug_conf = conf["augmentation"]
        t_aug = time.time()
        h_nbr = bwgnn_feature_augment_fast(g, x, num_layers=aug_conf["neighbor"]["num_layers"])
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
        lappe_dict = compute_tsocial_lappe_variants(g, k=16, cache_dir=Path(aug_conf["laplacian_pe"]["cache_dir"]))
        pe_tensor, _ = lappe_dict[tsocial_lappe_mode]
        feat_np = np.ascontiguousarray(torch.cat([h_nbr, h_deg, h_pr, pe_tensor], dim=-1).cpu().numpy(), dtype=np.float32)
        aug_sec = time.time() - t_aug
        np.save(out_npy, feat_np)
        meta = {
            "dataset": "tsocial",
            "protocol": "S",
            "num_nodes": int(g.num_nodes()),
            "num_edges": int(g.num_edges()),
            "raw_dim": int(x.shape[1]),
            "aug_dim": int(feat_np.shape[1]),
            "same_x_as_B": same_x,
            "same_edges_as_B": same_edges,
            "aug_seconds": aug_sec,
            "lappe_mode": tsocial_lappe_mode,
            "npy_path": str(out_npy),
            "npy_sha256": sha256_file(out_npy),
        }
        (AUG_S_DIR / "tsocial_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["amazon", "yelp", "tfinance"])
    parser.add_argument("--tsocial_lappe_mode", type=str, default="eigsh_5bb1367")
    args = parser.parse_args()

    out = {}
    for ds in args.datasets:
        out[ds] = build_one_s(ds, tsocial_lappe_mode=args.tsocial_lappe_mode)

    log_path = WORK_DIR / "results" / "aug_S_build_log.json"
    existing = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    existing.update(out)
    log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("BUILD_AUG_S_OK", list(out.keys()))


if __name__ == "__main__":
    main()
