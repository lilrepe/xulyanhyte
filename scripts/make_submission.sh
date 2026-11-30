#!/usr/bin/env bash
# Predict the hidden HC18 test set with the frozen configs/experiment/final.yaml and write
# reports/submissions/final_<run_id>.csv for grand-challenge. Resumable like the CV runs.
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.cli task=test experiment=final "$@"
