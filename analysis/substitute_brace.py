"""Arms records of the second FDIC panel with BRACE-2.6 or BRACE + C-RO (E = 4, replace) in BRACE's place, for
published_compare.py and lead_table.py. Their per-episode Macro-F1 and accuracy are those of the registered scoring of
the panel; BRACE's values there must equal BRACE's in the arms record.

    python analysis/substitute_brace.py <arms json> <scoring json> <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

METHODS = {"brace26": "BRACE-2.6", "brace_cro": "BRACE+C-RO:E4:replace"}
TOL = 1e-9


def episodes(scoring: dict, key: str) -> dict[str, list[float]]:
    return {k.replace("|", "__"): [v["macro_f1"], v["accuracy"]] for k, v in scoring["diagnostics"][key].items()}


def main() -> None:
    arms_path, scoring_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    rec = json.load(open(arms_path, encoding="utf-8"))
    scoring = json.load(open(scoring_path, encoding="utf-8"))
    brace = rec["arms"]["brace"]["episodes"]
    gap = max(abs(a - b) for k, v in episodes(scoring, "BRACE").items() for a, b in zip(v, brace[k]))
    print(f"BRACE, scoring record against arms record: largest difference {gap:.3g}")
    if gap > TOL:
        raise SystemExit("BRACE differs between the two records")
    out.mkdir(parents=True, exist_ok=True)
    arms = {a: {"episodes": v["episodes"]} for a, v in rec["arms"].items() if "episodes" in v}
    for name, key in METHODS.items():
        eps = episodes(scoring, key)
        if set(eps) != set(brace):
            raise SystemExit(f"{key}: episodes differ from BRACE's")
        sub = {"panel": f"{rec['panel']}, {key.split(':')[0]} in BRACE's place", "years": rec["years"],
               "arms": {**arms, "brace": {"episodes": eps}}}
        path = out / f"arms_{rec['panel']}_{name}.json"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(sub, fh)
        print("written", path)


if __name__ == "__main__":
    main()
