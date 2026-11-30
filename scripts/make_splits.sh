#!/usr/bin/env bash
# (Re)create configs/splits/folds_v1.csv. It is committed: only rerun on purpose,
# because new folds invalidate every cached model.
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.data.splits "$@"
