"""Run a TabPFN producer with TabPFN's pretraining-size guard off.

  python fdic_eval/tabpfn_nolimit.py <producer script> <its arguments>

tabpfn 2.0.9 refuses a context of more than 10,000 rows unless the estimator is built with
ignore_pretraining_limits=True. On CUDA the keyword only turns the size check's error into a warning (the same check
for more than 500 features); on CPU it would also let a large input through, but the producers run on CUDA. The FDIC
panel has 5,657 banks, so part C's hs2 context (every bank's rows for t-1 and t-2, plus the support) has 11,714 rows;
on the development panel (4,548 banks) it stayed under 10,000. The keyword's default is set to True and the producer
runs unchanged through runpy, so its __file__, and the sha256 it records of itself, are its own.
"""
from __future__ import annotations

import runpy
import sys

from tabpfn import TabPFNClassifier

TabPFNClassifier.__init__.__kwdefaults__["ignore_pretraining_limits"] = True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: tabpfn_nolimit.py <producer script> <its arguments>")
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
