"""Pull the FDIC BankFind financials rows of real 2011Q1-2018Q4 for the second FDIC test panel.

    python pull.py            # resumes: a page whose stored response matches the manifest is not fetched again

Same request scheme and field list as the first panel (fdic_callreport/pull.py). No report date outside
2011Q1-2018Q4 is ever requested (checked before any request). One request per quarter and page (<= 10,000 rows),
at least MIN_GAP seconds apart. Every response is stored under raw/ exactly as returned; its sha256, size, URL, row
count and the API's index name go to raw/manifest.json. Limits: <= 50 MB per response and <= 1 GB in total; reaching
either stops the pull. features_amendment.txt must be on disk with its expected sha256 first, so the requested fields
are the ones it lists.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import candidates

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
MANIFEST = RAW / "manifest.json"
AMENDMENT = HERE / "features_amendment.txt"
AMENDMENT_SHA256 = "3392a6db96b112ab965bc4a710f847a3cec4a1a9fb3544140cbb142e17044fb3"
ENDPOINT = "https://api.fdic.gov/banks/financials"
FIRST, LAST = "20110331", "20181231"
PAGE = 10_000
MIN_GAP = 1.0
MAX_RESPONSE = 50 * 1024 * 1024
MAX_TOTAL = 1024 * 1024 * 1024
USER_AGENT = "fdic-callreport-panel-build/1.0 (academic research; polite paging)"

Fetch = Callable[[str], bytes]


def quarters() -> list[str]:
    """Report dates 2011Q1-2018Q4. Refuses to return anything outside FIRST..LAST."""
    out = [f"{y}{md}" for y in range(2011, 2019) for md in ("0331", "0630", "0930", "1231")]
    if out[0] != FIRST or out[-1] != LAST or any(not FIRST <= q <= LAST for q in out):
        raise SystemExit("quarter list outside 2011Q1-2018Q4")
    return out


def page_url(repdte: str, offset: int, fields: tuple[str, ...]) -> str:
    if not (FIRST <= repdte <= LAST) or len(repdte) != 8 or not repdte.isdigit():
        raise SystemExit(f"report date {repdte} is outside 2011Q1-2018Q4")
    params = {
        "filters": f"REPDTE:{repdte}",
        "fields": ",".join(fields),
        "sort_by": "CERT",
        "sort_order": "ASC",
        "limit": str(PAGE),
        "offset": str(offset),
        "format": "json",
    }
    return f"{ENDPOINT}?{urllib.parse.urlencode(params, safe=':,')}"


def http_fetch(url: str) -> bytes:
    """One GET with retries on network errors and 5xx (5, 10, 20, 40 s back-off)."""
    delay = 5.0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = resp.read(MAX_RESPONSE + 1)
            if len(body) > MAX_RESPONSE:
                raise SystemExit(f"response over 50 MB: {url}")
            return body
        except urllib.error.HTTPError as err:
            if err.code < 500 or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("unreachable")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_page(body: bytes, repdte: str, offset: int) -> tuple[int, int, str]:
    """(total, rows, index name) of one stored page, after checking it is the page it claims to be."""
    doc = json.loads(body)
    total = int(doc["meta"]["total"])
    rows = doc["data"]
    expected = max(0, min(PAGE, total - offset))
    if len(rows) != expected:
        raise SystemExit(f"{repdte} offset {offset}: {len(rows)} rows, expected {expected}")
    if any(str(r["data"].get("REPDTE")) != repdte for r in rows):
        raise SystemExit(f"{repdte} offset {offset}: a row of another report date")
    return total, len(rows), str(doc["meta"].get("index", {}).get("name", ""))


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"pages": {}}


def save_manifest(path: Path, manifest: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def pull(fetch: Fetch = http_fetch, raw: Path = RAW, gap: float = MIN_GAP) -> dict:
    """Fetch every page not yet stored and verified; return the manifest (raw/manifest.json)."""
    if sha256(AMENDMENT.read_bytes()) != AMENDMENT_SHA256:
        raise SystemExit("features_amendment.txt is missing or not the registered one")
    fields = candidates.fields_needed()
    raw.mkdir(exist_ok=True)
    manifest_path = raw / MANIFEST.name
    manifest = load_manifest(manifest_path)
    if manifest.get("fields", list(fields)) != list(fields):
        raise SystemExit("the stored pages were pulled with another field list")
    manifest["fields"] = list(fields)
    total_bytes = sum(p["bytes"] for p in manifest["pages"].values())
    last_request = 0.0
    for repdte in quarters():
        offset, total = 0, None
        while total is None or offset < total:
            name = f"{repdte}_{offset:05d}.json"
            path = raw / name
            entry = manifest["pages"].get(name)
            if entry and path.exists() and sha256(path.read_bytes()) == entry["sha256"]:
                total = entry["total"]
                offset += PAGE
                continue
            url = page_url(repdte, offset, fields)
            wait = gap - (time.monotonic() - last_request)
            if wait > 0:
                time.sleep(wait)
            body = fetch(url)
            last_request = time.monotonic()
            if len(body) > MAX_RESPONSE:
                raise SystemExit(f"response over 50 MB: {name}")
            if total_bytes + len(body) > MAX_TOTAL:
                raise SystemExit("raw data would pass 1 GB; stopped")
            total, rows, index = check_page(body, repdte, offset)
            path.write_bytes(body)
            total_bytes += len(body)
            manifest["pages"][name] = {"sha256": sha256(body), "bytes": len(body), "url": url, "total": total,
                                       "rows": rows, "index": index,
                                       "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            save_manifest(manifest_path, manifest)
            print(f"{name}: {rows} rows of {total}, {len(body) / 1e6:.1f} MB, total {total_bytes / 1e6:.0f} MB",
                  flush=True)
            offset += PAGE
    manifest["total_bytes"] = total_bytes
    save_manifest(manifest_path, manifest)
    return manifest


if __name__ == "__main__":
    result = pull()
    print(f"done: {len(result['pages'])} pages, {result['total_bytes'] / 1e6:.0f} MB", file=sys.stderr)
