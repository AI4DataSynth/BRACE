"""Tests of pull.py with a fake API (python -m unittest test_fdic_pull -v, from this directory)."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

import candidates
import pull


def fake_api(rows_per_quarter: int, calls: list[str], bad_date: str | None = None) -> pull.Fetch:
    """An API that returns rows_per_quarter rows per report date, paged like the real one."""
    def fetch(url: str) -> bytes:
        calls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        repdte = q["filters"][0].split(":")[1]
        offset, limit = int(q["offset"][0]), int(q["limit"][0])
        n = max(0, min(limit, rows_per_quarter - offset))
        rows = [{"data": {"CERT": offset + i + 1, "REPDTE": bad_date or repdte}, "score": 0} for i in range(n)]
        return json.dumps({"meta": {"total": rows_per_quarter, "index": {"name": "risview_test"}},
                           "data": rows}).encode()
    return fetch


class Quarters(unittest.TestCase):
    def test_32_report_dates_2007q1_to_2014q4(self):
        qs = pull.quarters()
        self.assertEqual((len(qs), qs[0], qs[-1]), (32, "20070331", "20141231"))

    def test_a_reserved_quarter_is_refused_before_any_request(self):
        for date in ("20150331", "20061231", "2015033", "20220331"):
            with self.subTest(date), self.assertRaises(SystemExit):
                pull.page_url(date, 0, ("CERT",))

    def test_the_url_asks_for_exactly_the_registered_fields(self):
        url = pull.page_url("20080331", 0, candidates.fields_needed())
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        self.assertEqual(q["fields"][0].split(","), list(candidates.fields_needed()))
        self.assertEqual((q["filters"][0], q["limit"][0], q["format"][0]), ("REPDTE:20080331", "10000", "json"))


class Pull(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name) / "raw"

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_quarter_is_stored_once_and_a_rerun_fetches_nothing(self):
        calls: list[str] = []
        manifest = pull.pull(fake_api(3, calls), raw=self.raw, gap=0)
        self.assertEqual(len(calls), 32)
        self.assertEqual(len(manifest["pages"]), 32)
        self.assertEqual(sorted(p.name for p in self.raw.glob("*.json") if p.name != "manifest.json"),
                         sorted(manifest["pages"]))
        again: list[str] = []
        pull.pull(fake_api(3, again), raw=self.raw, gap=0)
        self.assertEqual(again, [])

    def test_a_changed_page_on_disk_is_fetched_again(self):
        pull.pull(fake_api(3, []), raw=self.raw, gap=0)
        (self.raw / "20100630_00000.json").write_bytes(b"{}")
        calls: list[str] = []
        pull.pull(fake_api(3, calls), raw=self.raw, gap=0)
        self.assertEqual(len(calls), 1)
        self.assertIn("REPDTE:20100630", urllib.parse.unquote(calls[0]))

    def test_paging_past_10000_rows(self):
        calls: list[str] = []
        with mock.patch.object(pull, "quarters", return_value=["20080331"]):
            manifest = pull.pull(fake_api(10_001, calls), raw=self.raw, gap=0)
        self.assertEqual(sorted(manifest["pages"]), ["20080331_00000.json", "20080331_10000.json"])
        self.assertEqual([p["rows"] for _, p in sorted(manifest["pages"].items())], [10_000, 1])

    def test_rows_of_another_report_date_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "another report date"):
            pull.pull(fake_api(3, [], bad_date="20150331"), raw=self.raw, gap=0)

    def test_the_total_size_limit_stops_the_pull(self):
        with mock.patch.object(pull, "MAX_TOTAL", 1000), self.assertRaisesRegex(SystemExit, "1 GB"):
            pull.pull(fake_api(3, []), raw=self.raw, gap=0)

    def test_a_missing_or_changed_amendment_stops_the_pull(self):
        with mock.patch.object(pull, "AMENDMENT_SHA256", "0" * 64), self.assertRaisesRegex(SystemExit, "amendment"):
            pull.pull(fake_api(3, []), raw=self.raw, gap=0)


if __name__ == "__main__":
    unittest.main()
