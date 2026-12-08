#!/usr/bin/env bash
# EDA of HC18: figures, numbers, and the figures embedded in docs/BAO_CAO_EDA_MO_HINH.html.
# Needs data/raw only (no trained model, no OpenCV). About 1-2 minutes on the laptop.
source "$(dirname "$0")/_env.sh"
PYTHONPATH="$HC18_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m hc18.viz.eda "$@"
