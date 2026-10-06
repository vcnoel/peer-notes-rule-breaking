#!/usr/bin/env bash
# Build the paper and the experiment log. Run from bash (latexmk from PowerShell cannot find perl here).
#   bash paper/build.sh
# Fails if a macro has no backing result, or if either PDF has undefined references or citations.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
command -v "$PY" >/dev/null 2>&1 || PY=$HOME/miniconda3/envs/gemma_spectral/python.exe
"$PY" "$ROOT/scripts/summarise_route_power.py" >/dev/null
"$PY" "$ROOT/scripts/make_numbers.py"
cd "$ROOT/paper"
for doc in experiments paper; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null 2>&1 || {
    echo "latexmk failed on $doc.tex; last errors:"; grep -A3 "^!" "$doc.log" | head -20; exit 1; }
  if grep -E "undefined|Undefined control sequence" "$doc.log" | grep -v "^Package rerunfilecheck" | head -5 | grep -q .; then
    echo "$doc: undefined references, citations or macros:"; grep -E "undefined|Undefined control" "$doc.log" | head -10; exit 1
  fi
  echo "$doc.pdf ok ($(grep -c . "$doc.log") log lines)"
done
