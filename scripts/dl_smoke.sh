#!/usr/bin/env bash
# End-to-end check of the DL code on CPU in about 2 minutes: 30 images, 2 folds, 2 epochs,
# small input, no ImageNet download. The numbers are meaningless; it must just finish.
source "$(dirname "$0")/_env.sh"
export HC18_RUNS_DIR="$HC18_CACHE_DIR/smoke/runs" HC18_REPORTS_DIR="$HC18_CACHE_DIR/smoke/reports"
rm -rf "$HC18_RUNS_DIR/dl_smoke"
"$PY" -m hc18.dl all --limit 30 --folds 0,1 input.width=192 input.height=128 \
  train.epochs=2 train.val_every=1 model.pretrained=false run_name=dl_smoke
echo "OK: DL smoke test finished"
