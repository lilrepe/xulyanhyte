# Cài đặt và chạy (laptop / workstation)

Tài liệu này dành cho **pipeline cổ điển**. Mô hình học sâu của nhóm (`src/hc18/dl`) không cần uv: xem README, mục 6, hoặc [CLOUD_RUNBOOK.md](CLOUD_RUNBOOK.md) để chạy trên Colab.

Mọi lệnh chạy bằng **bash**: Git Bash trên Windows, terminal thường trên Linux. Không cần `make`.

## 1. Lần đầu

```bash
pip install --user uv            # một lần; không cần quyền admin (hoặc xem https://docs.astral.sh/uv/)
bash scripts/setup_env.sh        # cài Python 3.12 + thư viện đã khóa vào .venv, sinh requirements/lock.txt
cp .env.example .env             # điền WANDB_API_KEY (https://wandb.ai/authorize), WANDB_ENTITY nếu có team
bash scripts/download_data.sh    # HC18 từ Zenodo vào data/raw (~340 MB sau khi giải nén)
bash scripts/make_splits.sh      # chỉ khi configs/splits/folds_v1.csv chưa có (file này được commit)
bash scripts/lint_test.sh        # ruff + pytest
bash scripts/smoke_test.sh       # chạy thử end-to-end trên 30 ảnh, W&B tắt
```

Nên commit `uv.lock` và `requirements/lock.txt` để mọi máy cài cùng phiên bản thư viện.

## 2. Chạy thực nghiệm

| Việc | Lệnh |
|---|---|
| CV 5 fold, một cấu hình | `bash scripts/run_experiment.sh experiment=baseline` |
| Đổi một thành phần | `bash scripts/run_experiment.sh experiment=baseline classifier=random_forest` |
| Ablation grid | `bash scripts/run_grid.sh configs/grids/ablate_preprocess.yaml` |
| Chia grid cho 2 máy | máy A `--shard 0/2`, máy B `--shard 1/2` |
| Sweep W&B | `bash scripts/sweep_create.sh configs/sweeps/lgbm_bayes.yaml` rồi `bash scripts/sweep_agent.sh <id>` |
| Hình + bảng | `bash scripts/make_figures.sh experiment=baseline` |
| File nộp test | sửa `configs/experiment/final.yaml` rồi `bash scripts/make_submission.sh` |
| Kéo/đẩy state | `bash scripts/sync_state.sh pull experiment=baseline` |

Mọi lệnh đều **chạy tiếp được**: chạy lại đúng lệnh đó thì phần đã xong được bỏ qua.
Tùy chọn hữu ích: `run.n_jobs=8` (số tiến trình), `run.time_budget_min=120` (tự dừng êm sau 2 giờ), `logger=disabled` (tắt W&B).

## 3. Phần cứng

Pipeline cổ điển chạy trên CPU, **không cần GPU**. Laptop i5-1340P + 16 GB RAM chạy được toàn bộ.
Workstation chỉ giúp chạy grid nhanh hơn (nhiều nhân hơn). Mọi cache nằm trong `.cache/` cạnh repo (ổ D), không ghi vào ổ C.

## 4. Cấu trúc

```text
configs/      Hydra: mỗi thư mục là một nhóm lựa chọn (preprocess, features, classifier, geometry...)
src/hc18/     data/ preprocess/ features/ pixelclf/ geometry/ eval/ pipeline/ tracking/ viz/ utils/
scripts/      lối vào duy nhất (bash)
tests/        pytest (test cần dữ liệu tự bỏ qua nếu chưa tải)
notebooks/    hc18_dl_colab.ipynb (mô hình học sâu trên Colab), 01_eda.ipynb
data/ models/ reports/ .cache/   sinh ra, không commit
```

Trạng thái trung gian nằm ở `data/interim/state/<stage>-<key>/`. Khóa `<key>` là hash của cấu hình
stage đó cộng khóa stage trước, nên đổi tham số hình học không làm tính lại đặc trưng hay mô hình.
