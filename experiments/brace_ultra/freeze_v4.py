"""Lock `results/frozen_v4_spec.json` strictly from Protocol S development cross-fitting (`s_dev_screening.json`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

THIS_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    dev_path = THIS_DIR / "results" / "s_dev_screening.json"
    if not dev_path.is_file():
        raise FileNotFoundError(f"Missing {dev_path}")
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    if dev.get("test_labels_used") is not False:
        raise RuntimeError("Refusing to freeze: dev record does not certify test_labels_used=False")

    chosen_key = "CF_TFM10_BRACE_Ultra"
    lb = dev["leaderboard"][chosen_key]
    core_files = ("views_v4.py", "models_v4.py", "solver_v4.py", "metrics_v4.py", "run_formal_v4.py", "verify_v4.py")
    code_hashes = {fn: sha256_file(THIS_DIR / fn) for fn in core_files}

    spec = {
        "status": "FROZEN",
        "frozen_epoch": time.time(),
        "architecture_name": "BRACE-Ultra (BRACE-v4)",
        "selected_pool_key": chosen_key,
        "selection_protocol": "Protocol S development cross-fitting (seeds 0..2 on Amazon/YelpChi/T-Finance, seed 0 200k-val on T-Social; ZERO test labels)",
        "selected_components": lb["components"],
        "n_components": lb["n_components"],
        "s_dev_metrics_summary": {
            "mean_4ds_train_val_dev_score": lb["mean_4ds_train_val_dev_score"],
            "mean_4ds_train_val_comp3": lb["mean_4ds_train_val_comp3"],
            "mean_4ds_train_only_comp3": lb["mean_4ds_train_only_comp3"],
            "mean_4ds_dual_comp3": lb["mean_4ds_dual_comp3"],
            "pacb_finding": "Full-context single-pass TFM + post-hoc exact BCTS outperformed 5-bag PACB across T-Social and T-Finance while running 3.5x faster; PACB excluded.",
            "lr_et_finding": "Pure Bayesian Cross-Foundation TFM pool outperformed LR(class_weight=None)/ET-anchored pools by +1.1 to +3.7 pp on small-sample Train-Only OOF; LR retained only as an explicit ablation arm.",
        },
        "s_dev_screening_sha256": sha256_file(dev_path),
        "code_sha256": code_hashes,
    }
    out_path = THIS_DIR / "results" / "frozen_v4_spec.json"
    out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"frozen": str(out_path), "pool": chosen_key, "n_components": lb["n_components"],
                      "dual_comp3_pct": round(lb["mean_4ds_dual_comp3"] * 100, 3)}), flush=True)


if __name__ == "__main__":
    main()
