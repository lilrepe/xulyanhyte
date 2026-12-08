#!/usr/bin/env bash
# Pictures of docs/MO_HINH_DE_XUAT.html (proposed model). Needs data/raw only; a few seconds.
source "$(dirname "$0")/_env.sh"
PYTHONPATH="$HC18_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m hc18.viz.model_page "$@"
