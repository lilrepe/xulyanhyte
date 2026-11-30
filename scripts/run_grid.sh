#!/usr/bin/env bash
# Ablation grid; finished points are skipped, so it is safe to rerun / split across machines.
#   bash scripts/run_grid.sh configs/grids/ablate_preprocess.yaml --shard 0/2   # machine A
#   bash scripts/run_grid.sh configs/grids/ablate_preprocess.yaml --shard 1/2   # machine B
#   bash scripts/run_grid.sh configs/grids/ablate_classifier.yaml --dry-run
source "$(dirname "$0")/_env.sh"
"$PY" -m hc18.pipeline.grid "$@"
