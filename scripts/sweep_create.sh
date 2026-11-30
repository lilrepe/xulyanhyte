#!/usr/bin/env bash
# Create a W&B sweep; prints the sweep id to pass to sweep_agent.sh.
#   bash scripts/sweep_create.sh configs/sweeps/lgbm_bayes.yaml
source "$(dirname "$0")/_env.sh"
args=(--project "${WANDB_PROJECT:-hc18-classical}")
[ -n "${WANDB_ENTITY:-}" ] && args+=(--entity "$WANDB_ENTITY")
"$PY" -m wandb sweep "${args[@]}" "${1:?usage: sweep_create.sh <sweep.yaml>}"
