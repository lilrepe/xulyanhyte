#!/usr/bin/env bash
# Run trials of a W&B sweep. Restart it on any machine to continue the sweep.
#   bash scripts/sweep_agent.sh <entity/project/sweep_id> [max_trials]
source "$(dirname "$0")/_env.sh"
export PATH="$(dirname "$PY"):$PATH" # the sweep command calls `python`: use the project's
"$PY" -m wandb agent ${2:+--count "$2"} "${1:?usage: sweep_agent.sh <sweep path> [count]}"
