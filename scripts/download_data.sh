#!/usr/bin/env bash
# Download HC18 from Zenodo into data/raw (md5-checked, idempotent).
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.data.download "$@"
