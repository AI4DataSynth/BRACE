"""eval_tgar.py, unchanged, for the pre-specified variants: the GCN and GAT protocol runs (seeds 1234+i) and TGAR's
two further seed sets (seeds 2234+i and 3234+i). Sets eval_tgar's NET and TGAR_SEED (seed base+i pairs with HGB
seed i) and calls eval_tgar.main.

Run from the repository root:
  .venv/bin/python scripts/tgar/eval_variant.py --net GCN --seed-base 1234 upstream/interbank/datasets <runs dir> \
      <out.json> [2019,2020]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_tgar  # noqa: E402

REGISTERED = {("GCN", 1234), ("GAT", 1234), ("TGAR", 2234), ("TGAR", 3234)}


def configure(net: str, seed_base: int) -> None:
    if (net, seed_base) not in REGISTERED:
        raise SystemExit(f"not a pre-specified variant: --net {net} --seed-base {seed_base}")
    eval_tgar.NET = net
    eval_tgar.TGAR_SEED = dict(zip(eval_tgar.m.MODEL_SEEDS, (seed_base, seed_base + 1, seed_base + 2)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=("TGAR", "GCN", "GAT"), required=True)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("rest", nargs="+", help="eval_tgar.py's own arguments: <data dir> <runs dir> <out.json> [years]")
    args = ap.parse_args(argv)
    configure(args.net, args.seed_base)
    sys.argv = [str(HERE / "eval_tgar.py"), *args.rest]
    eval_tgar.main()


if __name__ == "__main__":
    main()
