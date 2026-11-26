"""Smoke-check LimiX-16M config, label ordering, speed, VRAM, and chunk invariance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from limix_wrapper import LimiXClassifierAdapter, get_predictor, inspect_limix, sha256_file


def make_separable(n_rows: int, n_features: int, n_classes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows, dtype=np.int64) % n_classes
    x = rng.normal(0.0, 0.25, size=(n_rows, n_features)).astype(np.float32)
    for c in range(n_classes):
        x[y == c, c] += 4.0
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()

    commit = subprocess.check_output(["git", "-C", str(args.repo_dir), "rev-parse", "HEAD"], text=True).strip()
    meta = inspect_limix(args.repo_dir, args.config_path)
    predictor = get_predictor(args.repo_dir, args.model_path, args.config_path, device="cuda")

    # 1. Verify class column alignment for K=4 and K=2.
    class_alignment = {}
    for k in (4, 2):
        x_tr, y_tr = make_separable(200, 40, k, seed=10 + k)
        x_te, y_te = make_separable(80, 40, k, seed=20 + k)
        probs = LimiXClassifierAdapter(predictor, random_state=0).fit(x_tr, y_tr).predict_proba(x_te)
        diag = {str(c): float(probs[y_te == c, c].mean()) for c in range(k)}
        acc = float((probs.argmax(axis=1) == y_te).mean())
        if min(diag.values()) < 0.8 or acc < 0.95:
            raise RuntimeError(f"Class alignment check failed for K={k}: diag={diag}, acc={acc}")
        class_alignment[f"k{k}"] = {"mean_true_class_prob": diag, "accuracy": acc}

    # 2. Real hs1 scale test: (4950, 149) train -> (129, 149) test, plus chunk invariance.
    rng = np.random.default_rng(123)
    x_tr_hs1 = rng.normal(size=(4950, 149)).astype(np.float32)
    y_tr_hs1 = rng.integers(0, 4, size=4950, dtype=np.int64)
    x_te_129 = rng.normal(size=(129, 149)).astype(np.float32)

    clf0 = LimiXClassifierAdapter(predictor, random_state=0).fit(x_tr_hs1, y_tr_hs1)
    t0 = time.perf_counter()
    p_whole_a = clf0.predict_proba(x_te_129)
    t_hs1 = time.perf_counter() - t0
    p_whole_b = clf0.predict_proba(x_te_129)
    repeat_noise = float(np.abs(p_whole_a - p_whole_b).max())

    clf1 = LimiXClassifierAdapter(predictor, random_state=1).fit(x_tr_hs1, y_tr_hs1)
    p_seed1 = clf1.predict_proba(x_te_129)
    seed_diff = float(np.abs(p_whole_a - p_seed1).max())

    chunks_37 = np.vstack([clf0.predict_proba(x_te_129[i:i + 37]) for i in range(0, 129, 37)])
    chunks_64 = np.vstack([clf0.predict_proba(x_te_129[i:i + 64]) for i in range(0, 129, 64)])
    diff_37 = float(np.abs(p_whole_a - chunks_37).max())
    diff_64 = float(np.abs(p_whole_a - chunks_64).max())

    # 3. Binary GAD YelpChi-scale test: (459, 131) -> (129, 131).
    x_tr_bin = rng.normal(size=(459, 131)).astype(np.float32)
    y_tr_bin = (rng.random(459) < 0.145).astype(np.int64)
    x_te_bin = rng.normal(size=(129, 131)).astype(np.float32)
    clf_bin = LimiXClassifierAdapter(predictor, random_state=0).fit(x_tr_bin, y_tr_bin)
    t1 = time.perf_counter()
    p_bin_whole = clf_bin.predict_proba(x_te_bin)
    t_bin = time.perf_counter() - t1
    p_bin_37 = np.vstack([clf_bin.predict_proba(x_te_bin[i:i + 37]) for i in range(0, 129, 37)])
    diff_bin_37 = float(np.abs(p_bin_whole - p_bin_37).max())

    report = {
        "repo_commit": commit,
        "model_path": str(args.model_path),
        "model_sha256": sha256_file(args.model_path),
        "config_path": str(args.config_path),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "config_inspection": {
            "config": meta["config"],
            "config_sha256": meta["config_sha256"],
            "init_signature": meta["init_signature"],
            "predict_signature": meta["predict_signature"],
        },
        "class_alignment": class_alignment,
        "hs1_scale_4950x149": {
            "seconds": round(t_hs1, 4),
            "repeat_noise_max_abs_diff": repeat_noise,
            "seed0_vs_seed1_max_abs_diff": seed_diff,
            "whole_vs_chunk37_max_abs_diff": diff_37,
            "whole_vs_chunk64_max_abs_diff": diff_64,
        },
        "gad_scale_459x131": {
            "seconds": round(t_bin, 4),
            "whole_vs_chunk37_max_abs_diff": diff_bin_37,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
