"""Verify each TabPFN record against the pinned weight source declaration."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "weights_sources.json"
VERSIONS = ("v2", "v25", "v26")


def load_expected_weights(path: Path = SOURCES) -> dict[str, str]:
    expected = json.loads(path.read_text(encoding="utf-8"))
    if set(expected) != set(VERSIONS):
        raise SystemExit(f"{path.name}: expected exactly {VERSIONS}")
    for version, sha in expected.items():
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise SystemExit(f"{path.name}: invalid sha256 for {version}")
    return expected


def check_record_weight(record: dict, version: str, expected: dict[str, str] | None = None) -> str:
    """Return the pinned sha256, raising if this record used a different checkpoint."""
    declared = load_expected_weights() if expected is None else expected
    if version not in VERSIONS or version not in declared:
        raise SystemExit(f"unknown TabPFN weight source: {version}")
    actual = record.get("ckpt_sha256")
    pinned = declared[version]
    if actual != pinned:
        raise SystemExit(f"{version}: weight sha256 mismatch: {actual} != {pinned}")
    return pinned
