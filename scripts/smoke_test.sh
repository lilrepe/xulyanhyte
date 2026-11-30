#!/usr/bin/env bash
# End-to-end check on a tiny subset, W&B off:
#   1st run computes everything, 2nd run must compute nothing (resume works), then figures.
source "$(dirname "$0")/_env.sh"
export WANDB_MODE=disabled
stats() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['total'])" "$STATE_DIR/last_run_stats.json"; }

"$PY" -m hc18.cli task=cv experiment=smoke "$@"
echo "first run computed $(stats) units"
"$PY" -m hc18.cli task=cv experiment=smoke "$@"
second="$(stats)"
if [ "$second" != "0" ]; then echo "FAIL: second run recomputed $second units" >&2; exit 1; fi
echo "second run computed 0 units: resume OK"
"$PY" -m hc18.cli task=figures experiment=smoke "$@"
echo "SMOKE TEST PASSED"
