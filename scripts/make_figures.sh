#!/usr/bin/env bash
# Regenerate every figure and table of one experiment from its cached results.
#   bash scripts/make_figures.sh experiment=baseline
# Output: reports/figures/<run name>/*.{png,pdf}, reports/tables/<run name>_*.csv
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.cli task=figures "$@"
