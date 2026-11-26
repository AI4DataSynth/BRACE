"""Compile paper_dasfaa/main.tex and check LNCS page limit, abstract words, and warnings."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("COMMAND FAILED:", " ".join(cmd))
        print(res.stdout[-2500:])
        print(res.stderr[-1500:])
        raise SystemExit(res.returncode)
    return res.stdout + "\n" + res.stderr


def count_abstract_words(tex_path: Path) -> int:
    txt = tex_path.read_text(encoding="utf-8")
    txt = re.sub(r"\\keywords\{.*?\}", "", txt, flags=re.S)
    txt = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", txt)
    txt = re.sub(r"\\%", "pct", txt)
    txt = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", txt)
    txt = re.sub(r"[{}~]", " ", txt)
    words = [w for w in txt.split() if re.search(r"[A-Za-z0-9]", w)]
    return len(words)


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={BUILD}", "main.tex"]
    run(pdflatex)
    shutil.copy2(ROOT / "refs.bib", BUILD / "refs.bib")
    res_bib = subprocess.run(["bibtex", "main"], cwd=BUILD, capture_output=True, text=True, encoding="utf-8")
    if res_bib.returncode != 0:
        print("BIBTEX OUTPUT:\n", res_bib.stdout, res_bib.stderr)
        raise SystemExit(res_bib.returncode)
    if "Warning--" in res_bib.stdout:
        print("BIBTEX WARNINGS:")
        for line in res_bib.stdout.splitlines():
            if "Warning--" in line:
                print(" ", line)
    run(pdflatex)
    run(pdflatex)

    pdf_path = ROOT / "main.pdf"
    shutil.copy2(BUILD / "main.pdf", pdf_path)
    if ROOT.name == "paper_dasfaa":
        shutil.copy2(pdf_path, ROOT / "DASFAA2027_Paper709.pdf")
    doc = pymupdf.open(pdf_path)
    pages = doc.page_count
    last_text = doc[-1].get_text().strip()
    doc.close()

    abs_words = count_abstract_words(ROOT / "sections" / "00_abstract.tex")
    log_txt = (BUILD / "main.log").read_text(encoding="utf-8", errors="replace")

    undef = [l for l in log_txt.splitlines() if "Undefined" in l or "undefined" in l]
    overfull = [l for l in log_txt.splitlines() if "Overfull \\hbox" in l or "Overfull \\vbox" in l]

    print(f"PDF pages: {pages} (limit: <= 16)")
    print(f"Abstract words: {abs_words} (limit: <= 200)")
    print(f"Undefined refs/cites: {len(undef)}")
    for u in undef:
        print(" ", u)
    print(f"Overfull boxes: {len(overfull)}")
    for o in overfull:
        print(" ", o)
    print(f"Last page lines: {len(last_text.splitlines())}")


if __name__ == "__main__":
    main()
