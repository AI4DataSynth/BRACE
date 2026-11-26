"""SOTA brace reproduction check on the GPU machine.

After stages 1a (with --compat) and 1b on the development panel, the episodes, every bank's P0 / Prec / LightGBM 47
posteriors and the compat M2_0, M2r, Gplain and TabPFN components must equal the development arrays (DEV) bit for bit;
a TabPFN array that differs passes only if its largest difference is at most 4 times the nonzero repeat noise stage 1b
recorded for that structure and year. SLP0 and SLPr are checked by check_local.py; here only the argmax agreement of
their compat and frozen versions is reported.

    python check_dev.py <development root> <run out dir> <output json>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
YEARS = (2019, 2020, 2021, 2022)
QUARTERS = (1, 2, 3, 4)
MODEL_SEEDS, SUPPORT_SEEDS = (0, 1, 2), (43, 44, 45)
TABPFN = ("lag", "sl", "hs1", "hssl")
EXPECTED = {"P0": 48, "Prec": 48, "LightGBM47": 48, "support": 48, "query": 48,
            **{f"{c}/{s}": 144 for c in ("M2_0", "M2r", "Gplain", *(f"TabPFN-{st}" for st in TABPFN))
               for s in ("q", "o")}}
DEV = {
    "part_a": "runs/step4a_20260924_183349/out/step4a_{y}_arrays.npz",
    "v7": "runs/sota_v7_20260924_230143/out/v7_tier1_{y}_arrays.npz",
    "v8": "runs/sota_v8_20260925_025033/out/v8_tier1_{y}_arrays.npz",
    "v8t2": "runs/sota_v8_20260925_025033/out/v8_tier2_{y}_arrays.npz",
    "part_b": "runs/step4b_20260924_220902/out/final_plain_{y}_arrays.npz",
    "tab_lag": "runs/step4b_20260924_220902/out/tabpfn_lag_{y}_arrays.npz",
    "tab_sl": "runs/step4b_20260924_220902/out/tabpfn_sl_{y}_arrays.npz",
    "x2_lag": "runs/explore_x2_20260925_071409/out/x2_tabpfn_lag_{y}_arrays.npz",
    "x2_sl": "runs/explore_x2_20260925_071409/out/x2_tabpfn_sl_{y}_arrays.npz",
    "hs1_q": "runs/step4c_20260925_084800/out/tabpfn_hs1_{y}_arrays.npz",
    "hs1_o": "runs/explore_x8_20260925_095031/out/x8_hs1_{y}_arrays.npz",
    "hssl_q": "runs/explore_x22_20260925_133704/out/x22_hssl_query_n4_{y}_arrays.npz",
    "hssl_o": "runs/explore_x22_20260925_133704/out/x22_hssl_oof_n4_{y}_arrays.npz",
}


def manifest() -> dict[str, str]:
    """MANIFEST.sha256 as run_brace.check_manifest reads it (the records store this dictionary)."""
    out = {}
    for line in (HERE / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            out[name.lstrip("*").removeprefix("./")] = sha
    return out


def load_record(stem: Path, current: dict[str, str], stage: str) -> tuple[dict, dict]:
    """A real record of this package's stage `stage`, with the arrays it names."""
    rec = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    if hashlib.sha256(Path(f"{stem}_arrays.npz").read_bytes()).hexdigest() != rec["arrays_sha256"]:
        raise SystemExit(f"{stem}: the arrays are not the ones its record names")
    if rec["stage"] != stage or rec["environment"]["smoke"] or rec["manifest"] != current:
        raise SystemExit(f"{stem}: not a real {stage} record of this package")
    if stage == "cpu" and not rec["compat"]:
        raise SystemExit(f"{stem}: stage 1a ran without --compat")
    with np.load(f"{stem}_arrays.npz") as z:
        return rec, {k: z[k] for k in z.files}


class Tally:
    def __init__(self):
        self.rows: dict = {}

    def add(self, name: str, mine: np.ndarray, theirs: np.ndarray, noise: float | None = None,
            year: int | None = None) -> None:
        r = self.rows.setdefault(name, {"compared": 0, "bit_equal": 0, "max_abs_diff": 0.0, "failed": 0,
                                        "noise": {}})
        if noise is not None:
            r["noise"][str(year)] = noise
        r["compared"] += 1
        mine, theirs = np.asarray(mine), np.asarray(theirs)
        if mine.shape != theirs.shape:
            r["failed"] += 1
            return
        if np.array_equal(mine, theirs):
            r["bit_equal"] += 1
            return
        diff = float(np.abs(mine.astype(np.float64) - theirs.astype(np.float64)).max())
        r["max_abs_diff"] = max(r["max_abs_diff"], diff)
        if noise is None or noise == 0.0 or diff > 4 * noise:
            r["failed"] += 1


def main() -> None:
    root, out_dir, target = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    current = manifest()
    tally = Tally()
    agree = {"SLP0": [], "SLPr": []}
    repeat_noise = {}
    for y in YEARS:
        cpu_rec, cpu = load_record(out_dir / f"cpu_{y}", current, "cpu")
        tab_rec, tab = load_record(out_dir / f"tabpfn_{y}", current, "tabpfn")
        if tab_rec["cpu_arrays_sha256"] != cpu_rec["arrays_sha256"]:
            raise SystemExit(f"{y}: stage 1b did not read this stage 1a")
        noise = tab_rec["repeat"]
        repeat_noise[str(y)] = noise
        dev = {}
        for name, pattern in DEV.items():
            with np.load(root / pattern.format(y=y)) as z:
                dev[name] = {k: z[k] for k in z.files}
        for qn in QUARTERS:
            t = f"{y}Q{qn}"
            for rs in MODEL_SEEDS:
                tally.add("P0", cpu[f"p0__{t}__{rs}"], dev["v7"][f"p_all__{t}__{rs}"])
                tally.add("Prec", cpu[f"prec__{t}__{rs}"], dev["v8"][f"p_rec_all__{t}__{rs}"])
                tally.add("LightGBM47", cpu[f"p47__{t}__{rs}"], dev["part_b"][f"post__47__{t}__{rs}"])
            for s in SUPPORT_SEEDS:
                tally.add("support", cpu[f"support__{t}__{s}"], dev["part_a"][f"support__{t}__{s}"])
                tally.add("query", cpu[f"query__{t}__{s}"], dev["part_a"][f"query__{t}__{s}"])
                for rs in MODEL_SEEDS:
                    key = f"{t}__{rs}__{s}"
                    tally.add("M2_0/q", cpu[f"qc__M2_0__{key}"], dev["part_a"][f"post__M2__{key}"])
                    tally.add("M2_0/o", cpu[f"oc__M2_0__{key}"], dev["v7"][f"oof__M2__{key}"])
                    tally.add("M2r/q", cpu[f"qc__M2r__{key}"], dev["v8"][f"post__M2r__{key}"])
                    tally.add("M2r/o", cpu[f"oc__M2r__{key}"], dev["v8"][f"oof__M2r__{key}"])
                    tally.add("Gplain/q", cpu[f"qc__Gplain__{key}"], dev["part_b"][f"r2post__47__{t}__{rs}__{s}"])
                    tally.add("Gplain/o", cpu[f"oc__Gplain__{key}"], dev["v8t2"][f"oof__Gplain__{key}"])
                    for st, qsrc, osrc in (("lag", "tab_lag", "x2_lag"), ("sl", "tab_sl", "x2_sl"),
                                           ("hs1", "hs1_q", "hs1_o"), ("hssl", "hssl_q", "hssl_o")):
                        arm = f"TabPFN-{st}"
                        tally.add(f"{arm}/q", tab[f"q__{arm}__{key}"], dev[qsrc][f"post__{arm}__{key}"],
                                  noise[st]["max_abs_diff"], y)
                        tally.add(f"{arm}/o", tab[f"o__{arm}__{key}"], dev[osrc][f"oof__{arm}__{key}"],
                                  noise[st]["max_abs_diff"], y)
                    for n in ("SLP0", "SLPr"):
                        agree[n].append(float((cpu[f"qc__{n}__{key}"].argmax(1) == cpu[f"q__{n}__{key}"].argmax(1)).mean()))
        print(y, "checked", flush=True)
    out = {"comparisons": tally.rows,
           "compat_vs_frozen_argmax_agreement_min": {n: min(v) for n, v in agree.items()},
           "repeat_noise": repeat_noise, "manifest": current}
    counts = {n: r["compared"] for n, r in tally.rows.items()}
    ok = counts == EXPECTED and all(r["failed"] == 0 for r in tally.rows.values())
    out["expected_counts"] = EXPECTED
    out["passed"] = bool(ok)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit("check A (A800) failed")


if __name__ == "__main__":
    main()
