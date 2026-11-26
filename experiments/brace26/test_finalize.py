"""Focused checks for collection verification and exact stack replay."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize  # noqa: E402


class FinalizeChecks(unittest.TestCase):
    def test_manifest_checks_bytes_and_completion_sentinel(self):
        finalize.PULLED.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test_finalize_", dir=finalize.PULLED) as temporary:
            pulled = Path(temporary)
            results = pulled / "results"
            results.mkdir()
            (results / "all.done").write_bytes(b"")
            (pulled / "SHA256SUMS_SERVER").write_text(
                hashlib.sha256(b"").hexdigest() + "  results/all.done\n", encoding="utf-8")
            self.assertEqual(finalize.verify_pull(pulled)["results/all.done"], hashlib.sha256(b"").hexdigest())
            (results / "all.done").write_bytes(b"mutant")
            with self.assertRaisesRegex(SystemExit, "transfer hash mismatch"):
                finalize.verify_pull(pulled)

    def test_prediction_byte_mutant_is_red(self):
        episodes = {f"2019Q1__0__{index}": {} for index in range(144)}
        predictions = {f"pred__{key}": np.array([0, 1, 2, 3], dtype=np.int8) for key in episodes}
        with tempfile.TemporaryDirectory(prefix="test_finalize_", dir=finalize.HERE) as temporary:
            server = Path(temporary) / "brace_frozen_arrays.npz"
            np.savez_compressed(server, **predictions)
            record = {"arrays_sha256": finalize.sha256_file(server), "episodes": episodes}
            self.assertEqual(finalize.compare_predictions(predictions, server, record)["predictions_exact"], 144)
            mutant = dict(predictions)
            first = next(iter(mutant))
            mutant[first] = predictions[first].copy()
            mutant[first][0] = 3
            with self.assertRaisesRegex(SystemExit, "differs from server in 1 predictions") as caught:
                finalize.compare_predictions(mutant, server, record)
            print(f"MUTANT_RED: {caught.exception}")

    def test_deidentified_record_rejects_absolute_path(self):
        record = {key: {} for key in finalize.STACK_FIELDS}
        record.update({"stage": "stack", "mode": "frozen", "years": finalize.R.YEARS,
                       "inputs": {str(year): {"cpu": "a", "tabpfn": "b", "data_dir": "/home/name/data"}
                                  for year in finalize.R.YEARS},
                       "environment": {key: "1" for key in finalize.ENVIRONMENT_FIELDS}})
        record["environment"]["host"] = "remote-machine"
        clean = finalize.deidentify(record)
        self.assertNotIn("host", clean["environment"])
        self.assertTrue(all(row["data_dir"] == "data/interbank" for row in clean["inputs"].values()))
        record["episodes"] = {"bad": {"path": "/home/name/private"}}
        with self.assertRaisesRegex(SystemExit, "absolute path"):
            finalize.deidentify(record)


if __name__ == "__main__":
    unittest.main()
