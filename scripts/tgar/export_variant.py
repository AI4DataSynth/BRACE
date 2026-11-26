"""export_last_logp.py, unchanged, for TGAR's two further seed sets (bases 2234 and 3234): sets
export_last_logp's SEEDS to (base, base+1, base+2) and calls its main.

Run from the repository root:
  .venv/bin/python scripts/tgar/export_variant.py --seed-base 2234 <runs dir> <out.npz>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_last_logp  # noqa: E402

REGISTERED = (2234, 3234)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, required=True, choices=REGISTERED)
    ap.add_argument("runs")
    ap.add_argument("out")
    args = ap.parse_args(argv)
    export_last_logp.SEEDS = (args.seed_base, args.seed_base + 1, args.seed_base + 2)
    sys.argv = [str(HERE / "export_last_logp.py"), args.runs, args.out]
    export_last_logp.main()


if __name__ == "__main__":
    main()
