#!/bin/sh
# Run every script of the book, four at a time. Timing studies run alone at the end.
cd "$(dirname "$0")" || exit 1
mkdir -p ../figures ../results ../tables ../build
ls ch*.py | grep -v -e ch16 -e ch21 | xargs -P 4 -I{} sh -c 'python {} > ../build/{}.log 2>&1 || echo "{} failed"'
for script in ch16_pybamm.py ch21_solvers.py; do
  python $script > ../build/$script.log 2>&1 || echo "$script failed"
done
