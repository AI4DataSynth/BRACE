"""Edge files 2016Q1-2022Q3 with the graph taken away, for retraining the graph models on the development years.

    python experiments/graph_variants.py --source data/interbank --output <dir> --variant empty --empty-mode selfloop
    python experiments/graph_variants.py --source data/interbank --output <dir> --variant rewired

empty: no edges, or with --empty-mode selfloop one self-loop of weight 1 per bank; neither TGAR nor HFTCRNet runs on
an empty edge list. rewired: the target column of each edge file is shuffled (seed + file index), which keeps every
bank's number of outgoing and incoming rows; the self-loops and repeated pairs this creates are dropped. Node files
are linked, not copied. The source is checked against its SHA256SUMS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path


FIRST_FILE = "2016Q1"
LAST_FILE = "2022Q3"
FIELDS = ("Sourceid", "Targetid", "Weights")


def quarters() -> list[str]:
    return [f"{year}Q{quarter}" for year in range(2016, 2023) for quarter in range(1, 5)
            if FIRST_FILE <= f"{year}Q{quarter}" <= LAST_FILE]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_checksums(path: Path) -> dict[str, str]:
    checksums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        value, name = line.split(maxsplit=1)
        checksums[name.lstrip("* ").replace("\\", "/")] = value
    return checksums


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path.name}: expected columns {FIELDS}")
        rows = list(reader)
    if any(set(row) != set(FIELDS) or any(row[field] is None for field in FIELDS) for row in rows):
        raise ValueError(f"{path.name}: malformed row")
    return rows


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rewire(rows: list[dict[str, str]], seed: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    targets = [row["Targetid"] for row in rows]
    random.Random(seed).shuffle(targets)
    kept = []
    seen = set()
    removed = {"self_loops": 0, "duplicate_edges": 0}
    for row, target in zip(rows, targets, strict=True):
        source = row["Sourceid"]
        if source == target:
            removed["self_loops"] += 1
        elif (source, target) in seen:
            removed["duplicate_edges"] += 1
        else:
            kept.append({"Sourceid": source, "Targetid": target, "Weights": row["Weights"]})
            seen.add((source, target))
    return kept, removed


def node_ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        next(reader)
        return [row[0] for row in reader]


def build(source: Path, output: Path, variant: str, seed: int, empty_mode: str = "empty") -> dict:
    if output.exists():
        raise FileExistsError(output)
    if variant not in ("empty", "rewired") or empty_mode not in ("empty", "selfloop"):
        raise ValueError(variant)
    if variant == "rewired" and empty_mode != "empty":
        raise ValueError("empty mode applies only to the empty variant")
    source = source.resolve()
    checksums = source_checksums(source / "SHA256SUMS")
    output.mkdir(parents=True)
    (output / "nodes").mkdir()
    (output / "edges").mkdir()
    records = {}
    generated = []
    for index, quarter in enumerate(quarters()):
        node_name = f"nodes/{quarter}.csv"
        edge_name = f"edges/edge_{quarter}.csv"
        original_edge = source / edge_name
        original_node = source / node_name
        if sha256(original_edge) != checksums[edge_name]:
            raise ValueError(f"{edge_name}: source checksum mismatch")
        if node_name in checksums and sha256(original_node) != checksums[node_name]:
            raise ValueError(f"{node_name}: source checksum mismatch")
        rows = read_rows(original_edge)
        if variant == "empty" and empty_mode == "empty":
            changed, removed = [], {"self_loops": 0, "duplicate_edges": 0}
        elif variant == "empty":
            changed = [{"Sourceid": item, "Targetid": item, "Weights": "1"} for item in node_ids(original_node)]
            removed = {"self_loops": 0, "duplicate_edges": 0}
        else:
            changed, removed = rewire(rows, seed + index)
        if os.name == "nt":
            os.link(original_node, output / node_name)
        else:
            (output / node_name).symlink_to(original_node)
        write_rows(output / edge_name, changed)
        records[quarter] = {"source_edges": len(rows), "output_edges": len(changed),
                            "removed": removed, "source_sha256": checksums[edge_name],
                            "output_sha256": sha256(output / edge_name)}
        generated.extend((node_name, edge_name))
    manifest = {"variant": variant, "empty_mode": empty_mode if variant == "empty" else None,
                "seed": seed if variant == "rewired" else None,
                "files": records,
                "degree_preservation": "before self-loop and duplicate removal" if variant == "rewired" else None}
    manifest_path = output / "variant_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    generated.append(manifest_path.name)
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(output / name)}  {name}\n" for name in generated), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("empty", "rewired"), required=True)
    parser.add_argument("--empty-mode", choices=("empty", "selfloop"), default="empty")
    parser.add_argument("--seed", type=int, default=20260928)
    args = parser.parse_args()
    result = build(args.source, args.output, args.variant, args.seed, args.empty_mode)
    print(json.dumps({"variant": result["variant"], "empty_mode": result["empty_mode"],
                      "files": len(result["files"]),
                      "output_edges": sum(item["output_edges"] for item in result["files"].values()),
                      "removed": {key: sum(item["removed"][key] for item in result["files"].values())
                                  for key in ("self_loops", "duplicate_edges")}}))


if __name__ == "__main__":
    main()
