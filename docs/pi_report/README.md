# English PI report

`main.tex` documents the full-grid WRF-conditioned log-rainfall experiments.
It includes a TikZ architecture diagram, methods, evaluation definitions,
a concise execution guide: clone/pull, data-path setup, standalone training,
generation, evaluation, and the one-command end-to-end entry. The training source
is fixed at `4cca39a8c5d76125028398b540e11141c5bd0e88` (jobs 65036/65037).
Documentation changes do not modify running code snapshots. Predictive
results remain pending; dates and progress statements are snapshots.

Paste the complete main.tex into an Overleaf project and use pdfLaTeX or
XeLaTeX. TikZ, amsmath, booktabs and standard packages are required; no external
figures, CJK fonts, BibTeX files or shell-escape are needed. Locally:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The current editing environment has no available TeX compiler or connected
compiler session. Structural checks are possible, but a successful PDF
compilation is not claimed. Data and checkpoints are transferred separately.
