"""Automated LNCS double-blind submission audit for `paper/`."""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

ROOT = Path(__file__).resolve().parent

FORBIDDEN_TRACE = re.compile(
    r"scratchpad|appdata[\\/]+local[\\/]+temp|(?:^|[\s\"'(=])/tmp/",
    re.IGNORECASE,
)

AI_CLICHES = re.compile(
    r"\b(?:delve|delves|delving|crucial|vital|pivotal|leverages|leveraging"
    r"|(?<!tier-1\s)leverage"
    r"|utilize|utilizes|utilizing|utilization|facilitate|facilitates|facilitating"
    r"|alleviate|alleviates|underscore|underscores|underscoring|showcase|showcases|showcasing"
    r"|tapestry|testament|groundbreaking|paradigm\s+shift|shed\s+light|pave\s+the\s+way"
    r"|at\s+first\s+glance|out\s+of\s+the\s+box|seamlessly|holistic|notably|importantly"
    r"|it\s+is\s+worth\s+noting)\b",
    re.IGNORECASE,
)


def main() -> None:
    failed = False
    text_files = (
        list(ROOT.glob("*.tex"))
        + list(ROOT.glob("*.bib"))
        + list((ROOT / "sections").glob("*.tex"))
        + list((ROOT / "tables").glob("*.tex"))
        + list((ROOT / "tables" / "src").glob("*.py"))
        + list((ROOT / "figures" / "src").glob("*.py"))
        + list((ROOT / "figures" / "src").glob("*.tex"))
    )
    for p in sorted(text_files):
        raw = p.read_bytes()
        if b"\r\n" in raw:
            print(f"[FAIL] CRLF in {p.relative_to(ROOT)}")
            failed = True
        txt = raw.decode("utf-8")
        if p.suffix in {".tex", ".bib"} and any(ord(c) > 127 for c in txt):
            bad_lines = [i for i, l in enumerate(txt.splitlines(), 1) if any(ord(c) > 127 for c in l)]
            print(f"[FAIL] Non-ASCII in {p.relative_to(ROOT)} lines {bad_lines}")
            failed = True
        m = FORBIDDEN_TRACE.search(txt)
        if m:
            print(f"[FAIL] Forbidden trace {m.group(0)!r} in {p.relative_to(ROOT)}")
            failed = True
        if p.parent.name == "sections":
            m2 = AI_CLICHES.search(txt)
            if m2:
                print(f"[FAIL] Cliché {m2.group(0)!r} in {p.relative_to(ROOT)}")
                failed = True

    pdf_path = ROOT / "main.pdf"
    doc = pymupdf.open(pdf_path)
    print(f"[INFO] main.pdf page count: {doc.page_count}")
    if doc.page_count > 16:
        print(f"[FAIL] Exceeds 16-page LNCS limit ({doc.page_count} pages)")
        failed = True
    doc.close()

    print("VERIFICATION FAILED" if failed else "ALL VERIFICATION CHECKS PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
