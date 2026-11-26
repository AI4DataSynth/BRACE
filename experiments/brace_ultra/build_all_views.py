"""Build and verify all BRACE-Ultra (BRACE-v4) label-free view memmap banks on A800.

Verifies:
1. Protocol B homo vs hetero node/feature/label exact equality on Amazon and YelpChi (`D31`).
2. Exact bitwise equality of unlabeled `(features, self-loop-free relations)` between Protocol S and Protocol B
   across all 4 datasets (`Amazon`, `YelpChi`, `T-Finance`, `T-Social`).
3. Builds shared label-free `.npy` memmap banks for `amazon`, `yelp`, `tfinance`, `tsocial`,
   plus `amazon_homo` and `yelp_homo` (`homo_collapse=True`) for the multi-relation ablation.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

from dgl.data.utils import load_graphs
import numpy as np
import scipy.sparse as sp

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from models_v4 import compute_view_bounds
from views_v4 import VIEW_NAMES, build_v4_views, load_unlabeled_graph

DATASETS = ("amazon", "yelp", "tfinance", "tsocial")


def verify_b_homo_hetero_alignment(b_root: Path, dataset: str) -> dict:
    """Verify node count, features, and labels match elementwise between GADBench homo and hetero graphs."""
    homo_g = load_graphs(str(b_root / dataset))[0][0]
    het_g = load_graphs(str(b_root / "hetero" / dataset))[0][0]
    if homo_g.num_nodes() != het_g.num_nodes():
        raise ValueError(f"{dataset}: homo/hetero node count mismatch")
    hx = homo_g.ndata["feature"].detach().cpu().numpy()
    rx = het_g.ndata["feature"].detach().cpu().numpy()
    hy = homo_g.ndata["label"].detach().cpu().numpy().reshape(-1)
    ry = het_g.ndata["label"].detach().cpu().numpy().reshape(-1)
    if not np.array_equal(hx, rx) or not np.array_equal(hy, ry):
        raise ValueError(f"{dataset}: homo/hetero feature or label mismatch")
    return {"dataset": dataset, "nodes": int(homo_g.num_nodes()), "verified": True}


def clean_no_self(mat: sp.spmatrix) -> sp.csr_matrix:
    c = mat.tocsr(copy=True)
    c.setdiag(0)
    c.eliminate_zeros()
    c.sort_indices()
    return c


def verify_s_vs_b_graph_identity(
    s_feat: np.ndarray,
    s_rels: dict[str, sp.csr_matrix],
    b_feat: np.ndarray,
    b_rels: dict[str, sp.csr_matrix],
    dataset: str,
) -> dict:
    if not np.array_equal(s_feat, b_feat):
        raise RuntimeError(f"{dataset}: Protocol S vs Protocol B features differ!")
    if len(s_rels) != len(b_rels):
        raise RuntimeError(f"{dataset}: relation count differs ({len(s_rels)} vs {len(b_rels)})")
    rel_checks = {}
    for (sk, sm), (bk, bm) in zip(sorted(s_rels.items()), sorted(b_rels.items())):
        sc = clean_no_self(sm)
        bc = clean_no_self(bm)
        diff = int((sc != bc).nnz)
        if diff != 0:
            raise RuntimeError(f"{dataset}: relation {sk} vs {bk} differs on {diff} entries!")
        rel_checks[f"{sk}=={bk}"] = {"edges_no_self": int(sc.nnz), "diff_nnz": 0}
    return {"features_identical": True, "relations": rel_checks}


def save_bounds(view_dir: Path) -> None:
    bounds = {}
    for vname in VIEW_NAMES:
        arr = np.load(view_dir / f"{vname}.npy", mmap_mode="r")
        d_min, d_max = compute_view_bounds(arr)
        bounds[f"{vname}_min"] = d_min
        bounds[f"{vname}_max"] = d_max
    np.savez(view_dir / "bounds.npz", **bounds)


def build_one(
    name: str,
    s_root: Path,
    b_root: Path,
    out_root: Path,
    dataset: str,
    *,
    homo_collapse: bool = False,
    use_gpu_spmv: bool = True,
) -> dict:
    target_dir = out_root / name
    meta_path = target_dir / "metadata.json"
    bounds_path = target_dir / "bounds.npz"
    if meta_path.is_file() and bounds_path.is_file() and all((target_dir / f"{v}.npy").is_file() for v in VIEW_NAMES):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(json.dumps({"skip_existing_view": name, "dims": meta["view_dims"]}), flush=True)
        return meta

    t0 = time.perf_counter()
    d31_info = verify_b_homo_hetero_alignment(b_root, dataset) if dataset in ("amazon", "yelp") else None
    s_feat, s_rels, s_src = load_unlabeled_graph("S", dataset, s_root)
    b_feat, b_rels, b_src = load_unlabeled_graph("B", dataset, b_root)
    eq_info = verify_s_vs_b_graph_identity(s_feat, s_rels, b_feat, b_rels, dataset)
    del b_feat, b_rels
    gc.collect()

    built = build_v4_views(
        s_feat,
        s_rels,
        output_dir=target_dir,
        homo_collapse=homo_collapse,
        lap_k=16,
        use_gpu_spmv=use_gpu_spmv,
    )
    del s_feat, s_rels
    for v in VIEW_NAMES:
        del built[v]
    gc.collect()

    save_bounds(target_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({
        "bank_name": name,
        "dataset": dataset,
        "d31_homo_hetero_alignment": d31_info,
        "s_vs_b_identity": eq_info,
        "sources": {"S": s_src, "B": b_src},
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
    })
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"built_view": name, "dims": meta["view_dims"], "lappe_sec": round(meta["lappe"]["seconds"], 2),
                      "total_sec": meta["total_wall_seconds"]}), flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-root", type=Path, default=Path("./public_gad/data"))
    parser.add_argument("--b-root", type=Path, default=Path("./public_gad/data/gadbench"))
    parser.add_argument("--out-root", type=Path, default=Path("./brace_v4_exp/views"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--include-homo-ablation", action="store_true")
    parser.add_argument("--no-gpu-spmv", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in args.datasets:
        summary[ds] = build_one(
            ds, args.s_root, args.b_root, args.out_root, ds,
            homo_collapse=False, use_gpu_spmv=not args.no_gpu_spmv,
        )
        if args.include_homo_ablation and ds in ("amazon", "yelp"):
            summary[f"{ds}_homo"] = build_one(
                f"{ds}_homo", args.s_root, args.b_root, args.out_root, ds,
                homo_collapse=True, use_gpu_spmv=not args.no_gpu_spmv,
            )
    (args.out_root / "views_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
