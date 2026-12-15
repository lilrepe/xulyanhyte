#!/usr/bin/env bash
# Run the whole ablation study (docs/DE_XUAT_CAI_TIEN.md) on a GPU workstation, one config
# after another, then build the comparison table and a zip of the results to send back.
#   bash scripts/dl_ablation.sh                         # all 8 runs (baseline first)
#   bash scripts/dl_ablation.sh unet_r34 unet_r34_psw   # only these
# Re-running the same command skips finished folds and resumes an interrupted one.
# Every run uses predict.uncertainty=true: it adds the uncertainty columns, the measured HC is
# the same with or without it. Logs: reports/logs/<run>.log. Guide: docs/HUONG_DAN_MAY_TRAM.md
#   DL_OVERRIDES="train.batch_size=4" bash scripts/dl_ablation.sh   # extra overrides for every run
# HC18_DATA_DIR / HC18_RUNS_DIR / HC18_REPORTS_DIR move data, checkpoints and results.
source "$(dirname "$0")/_env.sh"
DATA_DIR="${HC18_DATA_DIR:-data}"
REPORTS="${HC18_REPORTS_DIR:-reports}"
read -r -a EXTRA <<< "${DL_OVERRIDES:-}"

RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then
  RUNS=(unet_r34 unet_r34_psw unet_r34_hcloss unet_r34_ellipse unet_r34_levelset
        unet_r34_film unet_r34_usaug unet_r34_full)
fi
for run in "${RUNS[@]}"; do
  [ -f "configs/dl/$run.yaml" ] || { echo "Không có configs/dl/$run.yaml"; exit 2; }
done

# 1. GPU
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  if [ "${ALLOW_CPU:-0}" != "1" ]; then
    echo "torch không thấy GPU CUDA. Cài torch bản CUDA (https://pytorch.org/get-started/locally/)."
    echo "(ALLOW_CPU=1 để chạy trên CPU: mỗi run mất nhiều ngày, không nên.)"
    exit 1
  fi
fi
"$PY" -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

# 2. Data (md5-checked; skipped if already there)
if [ ! -d "$DATA_DIR/raw/training_set" ] || [ ! -d "$DATA_DIR/raw/test_set" ]; then
  bash scripts/download_data.sh
fi

# 3. Network-resolution cache, built once before the runs (512x352 for every config)
"$PY" - <<'PY'
from hc18.dl.config import DLPaths
from hc18.dl.data import load_cached
p = DLPaths.from_env()
for split in ("train", "test"):
    d = load_cached(p.raw, p.cache, split, 352, 512)
    print(f"cache {split}: {len(d.filenames)} images")
PY

# 4. The runs
mkdir -p "$REPORTS/logs"
failed=()
for run in "${RUNS[@]}"; do
  echo "================ $run  ($(date '+%Y-%m-%d %H:%M')) ================"
  set +e
  "$PY" -m hc18.dl all --config "$run" predict.uncertainty=true ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 \
    | tee -a "$REPORTS/logs/$run.log"
  status=${PIPESTATUS[0]}
  set -e
  if [ "$status" -ne 0 ]; then
    echo "!! $run dừng với mã $status (xem $REPORTS/logs/$run.log); chạy tiếp run sau"
    failed+=("$run")
  fi
done

# 5. Comparison table + zip to send back (tables, figures, submissions, logs; no checkpoints)
runs_csv=$(IFS=,; echo "${RUNS[*]}")
"$PY" -m hc18.dl.ablation --runs "$runs_csv" --zip "$REPORTS/ablation_results.zip" || true
if [ ${#failed[@]} -gt 0 ]; then
  echo "Run lỗi: ${failed[*]}. Sửa lỗi rồi chạy lại đúng lệnh này: phần đã xong được bỏ qua."
  exit 1
fi
echo "Xong. Gửi lại file $REPORTS/ablation_results.zip"
