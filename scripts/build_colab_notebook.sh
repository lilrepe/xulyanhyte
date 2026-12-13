#!/usr/bin/env bash
# Rebuild notebooks/hc18_dl_colab.ipynb with the current DL code embedded (the repo is
# private, so the notebook carries its own copy). Run after every change to src/hc18/dl.
source "$(dirname "$0")/_env.sh"
"$PY" scripts/build_colab_notebook.py "$@"
