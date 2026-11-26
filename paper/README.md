# Preprint Manuscript & Reproducible Build Pipeline (`paper/`)

Springer LNCS preprint source (`llncs`, `splncs04.bst`) with merged Appendix A--D (`main.pdf`).

## Directory Structure

- `main.tex`, `refs.bib`, `main.pdf`: Master LaTeX entry, bibliography (49 verified entries), and compiled preprint PDF (main text + Appendix A--D).
- `sections/00_abstract.tex` .. `sections/08_appendix.tex`: Modular section sources.
- `figures/src/`:
  - `extract.py`: Aggregates and asserts all numerical metrics from `../results/` into `figures/data/figdata.json`.
  - `fig1_teaser.py`, `fig3_leads.py`, `fig4_ablation.py`, `fig5_graph.py`, `fig6_backbones.py`, `fig7_rewire.py`: Vector PDF figure generators (`style.py` configures TrueType font embedding and colorblind-safe palettes).
  - `fig2_framework.tex`: Standalone TikZ architecture diagram.
  - `build_all.py`: Rebuilds all seven PDF figures (`fig1`..`fig7`).
- `tables/src/make_tables.py`: Generates `tables/tab_*.tex` from `figures/data/figdata.json` and `../results/`.
- `build_paper.py`: Runs `pdflatex` + `bibtex` + `pdflatex` $\times 2$ into `build/`, copies `main.pdf`, and checks page count (`<= 16`), abstract word count (`<= 200`), undefined citations/references (`0`), and `Overfull \hbox` (`0`).
- `verify_submission.py`: Checks pure ASCII `.tex`/`.bib`, LF line endings, source cleanliness, and page limits.

## Recomputing & Recompiling from `results/`

```bash
python paper/figures/src/extract.py
python paper/tables/src/make_tables.py
python paper/figures/src/build_all.py
python paper/build_paper.py
python paper/verify_submission.py
```
