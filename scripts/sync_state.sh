#!/usr/bin/env bash
# Pull or push the W&B state of one experiment (runs do this automatically; this is manual).
#   bash scripts/sync_state.sh pull experiment=baseline
#   bash scripts/sync_state.sh push experiment=baseline
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.tracking.sync_cli "$@"
