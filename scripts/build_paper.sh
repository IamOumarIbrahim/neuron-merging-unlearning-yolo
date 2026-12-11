#!/usr/bin/env bash
# Build the paper: generated numbers, then latexmk, then the writing checks.
#   bash scripts/build_paper.sh           draft checks
#   bash scripts/build_paper.sh --final   also fail on any placeholder ([?], TODO, figure pending)
# Output: paper/main.pdf. Exit 1 if the build or any check fails.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

pixi run python scripts/paper_numbers.py
(
  cd paper
  latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
)
pixi run python scripts/paper_check.py "$@"
