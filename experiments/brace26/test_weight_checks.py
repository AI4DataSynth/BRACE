"""Weight source checks for mixed restacking and development summaries."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import restack
import summarize_dev
from weight_check import check_record_weight, load_expected_weights


class WeightChecks(unittest.TestCase):
    def setUp(self):
        self.expected = load_expected_weights()

    def test_pins_match_source_declarations(self):
        workspace = Path(__file__).resolve().parent.parent
        packages = {
            "v2": workspace / "interbank-rating" / "frozen" / "BRACE_2023_20260928" / "brace_tabpfn.py",
            "v25": workspace / "brace25" / "package" / "brace_tabpfn.py",
            "v26": workspace / "brace26" / "package" / "brace_tabpfn.py",
        }
        for version, path in packages.items():
            with self.subTest(version=version):
                match = re.search(r'^CKPT_SHA256 = "([0-9a-f]{64})"$',
                                  path.read_text(encoding="utf-8"), re.MULTILINE)
                self.assertIsNotNone(match)
                self.assertEqual(self.expected[version], match.group(1))
        series = json.loads((workspace / "tabpfn_series" / "weights_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(self.expected["v26"], series["candidates"]["C3"]["sha256"])

    def test_wrong_declared_source_is_red(self):
        record = {"ckpt_sha256": self.expected["v25"]}
        mutant = dict(self.expected, v25=self.expected["v26"])
        with self.assertRaisesRegex(SystemExit, "v25: weight sha256 mismatch") as caught:
            check_record_weight(record, "v25", mutant)
        print(f"MUTANT_RED declared_source: {caught.exception}")

    def test_mixed_restack_checks_every_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dirs = {version: root / version for version in self.expected}
            records = {}
            for year in restack.R.YEARS:
                records[f"cpu_{year}"] = ({"arrays_sha256": f"cpu-{year}", "data": {}}, {})
                for version in self.expected:
                    records[f"{version}/tabpfn_{year}"] = (
                        {"ckpt_sha256": self.expected[version], "cpu_arrays_sha256": f"cpu-{year}",
                         "data": {}, "arrays_sha256": f"array-{version}-{year}"},
                        {f"q__TabPFN-lag__{year}": 1})

            def load(path):
                if path.parent == root / "cpu":
                    return records[path.name]
                return records[f"{path.parent.name}/{path.name}"]

            args = SimpleNamespace(cpu_dir=root / "cpu", v2_dir=dirs["v2"], v25_dir=dirs["v25"],
                                   v26_dir=dirs["v26"], components="v2:lag,v25:sl,v26:hs1",
                                   output=root / "stack")
            patches = [mock.patch.object(restack.R, name, return_value=None)
                       for name in ("check_threads", "check_priority", "fresh", "same_package", "write_record")]
            patches += [mock.patch.object(restack.R, "check_manifest", return_value={}),
                        mock.patch.object(restack.R, "load_record", side_effect=load),
                        mock.patch.object(restack.R, "stack_stage", return_value=({}, {}, {}))]
            for patch in patches:
                patch.start()
                self.addCleanup(patch.stop)
            result = restack.run(args)
            self.assertEqual(result["components"], ("TabPFN-v2-lag", "TabPFN-v25-sl", "TabPFN-v26-hs1"))
            with mock.patch.object(restack, "load_expected_weights",
                                   return_value=dict(self.expected, v2=self.expected["v25"])):
                with self.assertRaisesRegex(SystemExit, "v2: weight sha256 mismatch") as caught:
                    restack.run(args)
                print(f"MUTANT_RED mixed_restack_declaration: {caught.exception}")
            for version, wrong in (("v2", "v25"), ("v25", "v26"), ("v26", "v2")):
                with self.subTest(version=version):
                    record = records[f"{version}/tabpfn_2021"][0]
                    record["ckpt_sha256"] = self.expected[wrong]
                    try:
                        with self.assertRaisesRegex(SystemExit, f"{version}: weight sha256 mismatch") as caught:
                            restack.run(args)
                        print(f"MUTANT_RED mixed_restack_{version}: {caught.exception}")
                    finally:
                        record["ckpt_sha256"] = self.expected[version]

    def test_summary_checks_every_mixed_record_and_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = {}
            for year in summarize_dev.YEARS:
                inputs[f"cpu_{year}"] = f"cpu-{year}"
                for version, sha in self.expected.items():
                    directory = root / version
                    directory.mkdir(exist_ok=True)
                    source = directory / f"tabpfn_{year}"
                    content = f"{version}-{year}".encode()
                    array_sha = hashlib.sha256(content).hexdigest()
                    source.with_name(source.name + "_arrays.npz").write_bytes(content)
                    source.with_suffix(".json").write_text(json.dumps({
                        "stage": "tabpfn", "year": year, "ckpt_sha256": sha,
                        "cpu_arrays_sha256": f"cpu-{year}", "arrays_sha256": array_sha,
                    }), encoding="utf-8")
                    inputs[f"{version}_{year}"] = array_sha
            stack = {"stage": "restack", "components": ["TabPFN-v2-lag", "TabPFN-v25-sl", "TabPFN-v26-hs1"],
                     "inputs": inputs}
            dirs = {version: root / version for version in self.expected}
            verified = summarize_dev.check_sources(stack, root, dirs)
            self.assertEqual(len(verified), 12)
            formal = {"stage": "stack", "components": ["TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hssl"],
                      "inputs": {str(year): {"cpu": inputs[f"cpu_{year}"],
                                             "tabpfn": inputs[f"v26_{year}"]}
                                 for year in summarize_dev.YEARS}}
            self.assertEqual(len(summarize_dev.check_sources(formal, root, {"v26": dirs["v26"]})), 4)
            with self.assertRaisesRegex(SystemExit, "v26: weight sha256 mismatch"):
                summarize_dev.check_sources(formal, root, {"v26": dirs["v26"]},
                                            dict(self.expected, v26=self.expected["v25"]))
            mutant = dict(self.expected, v2=self.expected["v25"])
            with self.assertRaisesRegex(SystemExit, "v2: weight sha256 mismatch") as caught:
                summarize_dev.check_sources(stack, root, dirs, mutant)
            print(f"MUTANT_RED summary_declaration: {caught.exception}")
            path = root / "v26" / "tabpfn_2022_arrays.npz"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(SystemExit, "v26/2022: TabPFN array hash mismatch"):
                summarize_dev.check_sources(stack, root, dirs)


if __name__ == "__main__":
    unittest.main()
