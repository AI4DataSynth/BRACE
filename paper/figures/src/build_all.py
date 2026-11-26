"""Build all 6 native LNCS figures and run check_figures.py quality gate."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

SRC = Path(__file__).resolve().parent
FIG = SRC.parent
CHECK = Path(os.environ["CHECK_FIGURES"]) if "CHECK_FIGURES" in os.environ else None


def run(cmd: list[str], cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        raise SystemExit(res.returncode)
    if res.stdout.strip():
        print(res.stdout.strip())


def main() -> None:
    py = sys.executable
    for script in ("fig1_teaser.py", "fig3_leads.py", "fig4_ablation.py", "fig5_graph.py", "fig6_backbones.py", "fig7_rewire.py"):
        print(f"Building {script}...")
        run([py, str(SRC / script)], cwd=SRC)

    print("Building fig2_framework.tex...")
    tbuild = FIG / "png" / "_tikz_build"
    tbuild.mkdir(parents=True, exist_ok=True)
    run([
        "pdflatex", "-interaction=nonstopmode", "-halt-on-error",
        f"-output-directory={tbuild}", str(SRC / "fig2_framework.tex"),
    ], cwd=SRC)
    pdf_out = FIG / "fig2_framework.pdf"
    shutil.copy2(tbuild / "fig2_framework.pdf", pdf_out)
    doc = pymupdf.open(pdf_out)
    doc[0].get_pixmap(dpi=350).save(FIG / "png" / "fig2_framework.png")
    doc.close()
    shutil.rmtree(tbuild, ignore_errors=True)

    if CHECK is not None and CHECK.exists():
        pdfs = sorted(FIG.glob("*.pdf"))
        svgs = sorted(FIG.glob("*.svg"))
        srcs = [p for p in sorted(SRC.glob("*")) if p.is_file() and p.name != "build_all.py"]
        print("Running check_figures.py --venue lncs...")
        run([py, str(CHECK), "--venue", "lncs", *[str(p) for p in (*pdfs, *svgs, *srcs)]])


if __name__ == "__main__":
    main()
