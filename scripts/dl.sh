#!/usr/bin/env bash
# Deep-learning model (U-Net ResNet-34). Needs a CUDA GPU for real runs; CPU works but is slow.
#   bash scripts/dl.sh all                      # 5-fold CV + report + test submission
#   bash scripts/dl.sh train --folds 0,1        # only some folds (resumes if interrupted)
#   bash scripts/dl.sh report                   # summary, tables, figures from finished folds
#   bash scripts/dl.sh test                     # reports/submissions/<run>_test.csv
#   bash scripts/dl.sh train train.epochs=40 run_name=unet_r34_e40   # config overrides
#   bash scripts/dl.sh all --config unet_r34_psw   # an experiment of docs/DE_XUAT_CAI_TIEN.md
#                                                  # (any configs/dl/<name>.yaml; results in models/dl/<name>/)
# Outputs: models/dl/<run_name>/ (checkpoints), reports/{tables,figures,submissions}/.
source "$(dirname "$0")/_env.sh"
exec "$PY" -m hc18.dl "$@"
