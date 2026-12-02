#!/usr/bin/env bash
# Build docs/paper1/ieee/main.pdf (pdflatex + bibtex; IEEEtran in ~/texmf if not system-wide). Builds in a scratch
# folder so LaTeX's auxiliary files stay out of the repo.
set -e
SRC="$(cd "$(dirname "$0")/.." && pwd)/docs/paper1/ieee"
B=$(mktemp -d); cp "$SRC"/main.tex "$SRC"/refs.bib "$B"/; cd "$B"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
cp main.pdf "$SRC/main.pdf"; grep "Output written" main.log
