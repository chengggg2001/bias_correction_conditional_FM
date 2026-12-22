# PI report (Traditional Chinese)

`main.tex` is a self-contained methods and progress report for the two current
log-rainfall Flow Matching experiments. It includes the GitHub repository and
the exact training revision `6fdd4216c19587921f4cb048625c7444d2e9b114`, as well as
separate instructions for CPU tests, data preparation, Slurm training and
inference. Data and checkpoints are not distributed in Git.

Compile with XeLaTeX twice:

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Alternatively, upload `main.tex` to a blank Overleaf project, select XeLaTeX and
compile. It uses `ctexart` with the TeX-distributed Fandol fonts. No external
figures, custom fonts, BibTeX database or shell-escape are required.

The editing environment has no TeX compiler, so no compiled PDF or successful
TeX compilation is claimed. This report records a dated training snapshot;
new-model predictive results remain pending. Later documentation revisions do
not change the source archive used by the already submitted jobs.
