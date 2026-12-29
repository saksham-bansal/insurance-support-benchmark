#!/bin/sh
# Exercise only files tracked in the Git index, without runs/, data/ or network.
set -eu
cd "$(dirname "$0")/.."
py="${PYTHON:-$PWD/.venv312/bin/python}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$(git write-tree)" | tar -x -C "$tmp"
cd "$tmp"
export PYTHONPATH="$PWD/src"
files="reports/case_study.html docs/final_test_results.md results/serving/final_costs.json reports/serving.html results/serving/sensitivity.json results/serving/economics.json"
shasum -a 256 $files > expected
"$py" -m insurance_eval.economics
"$py" reports/build_serving.py
"$py" reports/build_final_results.py
"$py" reports/build_case_study.py
"${NODE:-node}" reports/check_serving.mjs
shasum -a 256 -c expected
