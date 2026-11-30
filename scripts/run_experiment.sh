#!/usr/bin/env bash
# Cross-validation run. Resumes automatically (local cache + W&B artifacts).
#   bash scripts/run_experiment.sh experiment=baseline
#   bash scripts/run_experiment.sh experiment=baseline classifier=random_forest run.time_budget_min=600
source "$(dirname "$0")/_env.sh"
set +e
"$PY" -m hc18.cli task=cv "$@"
code=$?
set -e
if [ "$code" -eq 3 ]; then
  echo ">>> Time budget reached: progress is saved. Run the same command again to continue."
fi
exit "$code"
