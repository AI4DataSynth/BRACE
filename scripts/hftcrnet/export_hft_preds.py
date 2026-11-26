"""Bank-level query predictions of HFTCRNet's four arms in B, for the bootstrap (reports/bootstrap_strength.py).

eval_hft.py saves no predictions, so this recomputes them from the same protocol runs with eval_hft's own loading,
episode split and seed pairing, and the same arm computations as its main loop:
  HFT_last      argmax at the last snapshot
  HFT_support   the snapshot with the best support Macro-F1 (ties -> the later), its argmax
  HFT+R1 / +R2  mainline_m1.fit_lr on [log p_HFT] / [log p_HFT, onehot Y_(t-1)] (last snapshot), fitted on the support
Every prediction must re-score, exactly, to the Macro-F1 that eval_hft recorded for that cell and arm; a
mismatch is listed and that (arm, year) is marked unusable in the manifest. Nothing after file(t-1) is opened.

Run from the repository root (CPU):
  .venv/bin/python scripts/hftcrnet/export_hft_preds.py upstream/interbank/datasets <runs dir> <eval json> \
      <out.npz> [2019,2020]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_hft  # noqa: E402
from eval_hft import m  # noqa: E402  (the mainline eval_hft scored with)
from core_episode_protocol import previous_quarter  # noqa: E402
from hft_data import load_labels, shift  # noqa: E402

ARMS = ("HFT_last", "HFT_support", "HFT+R1", "HFT+R2")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root, runs, eval_json, out = (Path(a) for a in sys.argv[1:5])
    years = tuple(int(y) for y in sys.argv[5].split(",")) if len(sys.argv) > 5 else eval_hft.DEV_YEARS
    if not set(years) <= set(eval_hft.DEV_YEARS):
        raise SystemExit(f"development years only: {eval_hft.DEV_YEARS}")
    if out.exists():
        raise SystemExit(f"{out} exists")
    recorded = {(c["quarter"], c["model_seed"], c["support_seed"]): c["arms"]
                for c in json.loads(eval_json.read_text(encoding="utf-8"))["cells"] if c["year"] in years}
    frames = m.Frames(root)
    ids = np.asarray(frames.ids).astype(np.int64)
    arrays, mismatches, compared = {}, [], 0
    for year in years:
        for t in m.quarters_of(year):
            prev = frames.y(previous_quarter(t))
            if not np.array_equal(load_labels(root, shift(t, -2))["labels"].numpy(), prev):
                raise RuntimeError(f"{t}: the port's label of file {shift(t, -2)} differs from the frames")
            onehot = m.EYE[prev]
            hft = {rs: eval_hft.load_run(runs, t, eval_hft.HFT_SEED[rs], ids) for rs in m.MODEL_SEEDS}
            for seed in m.SUPPORT_SEEDS:
                truth_all, support, query = eval_hft.episode_split(root, t, seed)
                arrays[f"truth__{t}"], arrays[f"query__{t}__{seed}"] = truth_all.astype(np.int8), query
                visible = truth_all.copy()
                visible[query] = -1
                ys, truth = visible[support], truth_all[query]
                for rs in m.MODEL_SEEDS:
                    epochs, lp_all = hft[rs]
                    lp_h = lp_all[-1]
                    sup_f1 = [m.macro_f1(s[support].argmax(1), ys) for s in lp_all]
                    best_sup = max(range(len(epochs)), key=lambda k: (sup_f1[k], k))
                    preds = {"HFT_last": lp_h[query].argmax(1), "HFT_support": lp_all[best_sup][query].argmax(1)}
                    for name, parts in (("HFT+R1", [lp_h]), ("HFT+R2", [lp_h, onehot])):
                        z = np.hstack(parts)
                        preds[name] = m.fit_lr(z[support], ys)(z[query])
                    ref = recorded[(t, rs, seed)]
                    for arm, p in preds.items():
                        compared += 1
                        got = m.macro_f1(p, truth)
                        if got != ref[arm]["mf1"]:
                            mismatches.append({"quarter": t, "model_seed": rs, "support_seed": seed, "arm": arm,
                                               "recomputed": got, "recorded": ref[arm]["mf1"]})
                        arrays[f"pred__{arm}__{t}__{rs}__{seed}"] = p.astype(np.int8)
            print(json.dumps({"quarter": t, "compared": compared, "mismatches": len(mismatches)}), flush=True)
    np.savez_compressed(out, **arrays)
    unusable = sorted({(str(t[:4]), mm["arm"]) for mm in mismatches for t in [mm["quarter"]]})
    manifest = {"eval_json": str(eval_json), "eval_json_sha256": sha256_file(eval_json), "runs": str(runs),
                "years": list(years), "arms": list(ARMS), "compared": compared, "mismatches": mismatches,
                "unusable_year_arm": unusable, "script_sha256": sha256_file(Path(__file__)),
                "output_sha256": sha256_file(out)}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(out), "compared": compared, "mismatches": len(mismatches)}), flush=True)


if __name__ == "__main__":
    main()
