"""Pure-CPU background builder for rewired 4-view banks (zero GPU VRAM usage)."""
from __future__ import annotations

from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_rewire_exp import ensure_rewired_views


def main() -> None:
    clean_views = Path("./brace_v4_exp/views")
    b_root = Path("./public_gad/data/gadbench")
    out_views = Path("./brace_round2_exp/views_rewire")
    for ds in ("tfinance", "yelp", "amazon"):
        for rho in (0.25, 0.50, 0.75, 1.00):
            ensure_rewired_views(ds, rho, clean_views, b_root, out_views)
    print("ALL_REWIRE_VIEWS_PREBUILT", flush=True)


if __name__ == "__main__":
    main()
