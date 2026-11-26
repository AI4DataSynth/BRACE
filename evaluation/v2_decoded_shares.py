"""Decoded grade shares of the archived v2 components on the pilot episodes (support seed 43, model seed 0).

Uses only posteriors and support labels, no query labels.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen" / "BRACE_2023_20260928"))
import brace_stack  # noqa: E402

ARCHIVE = ROOT / "results/raw/runs/brace_dev_20260925_170858/out"
COMPONENTS = ("TabPFN-lag", "TabPFN-hs1", "TabPFN-sl", "TabPFN-hssl")

shares = {}
for year in (2019, 2020):
    with np.load(ARCHIVE / f"cpu_{year}_arrays.npz") as cpu, np.load(ARCHIVE / f"tabpfn_{year}_arrays.npz") as tab:
        for component in COMPONENTS:
            for q in range(1, 5):
                key = f"{year}Q{q}__0__43"
                ys = cpu[f"ys__{year}Q{q}__43"].astype(np.int64)
                calibrated, _ = brace_stack.bcts_exact(tab[f"q__{component}__{key}"], tab[f"o__{component}__{key}"], ys)
                pred = np.asarray(brace_stack.wopt(calibrated)[0])
                shares[f"{component}|{year}Q{q}"] = (np.bincount(pred, minlength=4) / len(pred)).round(4).tolist()
result = {"shares": shares,
          "min_share_by_component": {c: min(min(v) for k, v in shares.items() if k.startswith(c + "|"))
                                     for c in COMPONENTS}}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(result["min_share_by_component"]))
