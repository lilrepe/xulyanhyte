# Đo chu vi đầu thai nhi trên ảnh siêu âm 2D (HC18)

Bài tập lớn môn **ET4500E – Xử lý ảnh y tế**, học kỳ 2026.1.

## 1. Đề bài

Đề số 4 trong danh sách đề tài của môn, chép nguyên văn:

> **4. Determination of fetal head circumference**
>
> - **Keywords**: ultrasound, fetal head, measurement
> - **Ref**: <https://hc18.grand-challenge.org/>

## 2. Ràng buộc

- Không dùng học sâu: không CNN, không Transformer, không Mamba/state-space, không đặc trưng lấy từ mạng pretrained.
- Được dùng xử lý ảnh cổ điển, học máy cổ điển (Random Forest, Extra Trees, LightGBM…) và tối ưu hình học.
- Mỗi bước trong pipeline phải giải thích được.

## 3. Dữ liệu

- Bộ dữ liệu [HC18](https://hc18.grand-challenge.org/): 999 ảnh huấn luyện có nhãn và 335 ảnh kiểm tra bị ẩn nhãn. Ảnh có kích thước 800×540, kích thước pixel (mm/pixel) của từng ảnh nằm trong file CSV.
- `bash scripts/download_data.sh` tải về `data/raw/` (có kiểm tra md5). **Không commit dữ liệu.**
- Chi tiết, cách chia fold và các kiểm tra đã làm: [docs/DATA.md](docs/DATA.md).

## 4. Phương pháp

Pipeline gồm các bước: tiền xử lý → bản đồ đặc trưng hộp sọ → sinh ellipse ứng viên → quy hoạch động trong tọa độ cực → fit ellipse bền vững → chọn ứng viên → tính HC (mm) và điểm tin cậy.

Chi tiết: [docs/HC18_RESEARCH_PLAN.md](docs/HC18_RESEARCH_PLAN.md).

## 5. Cấu trúc thư mục

```text
configs/     cấu hình Hydra (preprocess, features, classifier, geometry, experiment, grids, sweeps, splits)
src/hc18/    data/ preprocess/ features/ pixelclf/ geometry/ eval/ pipeline/ tracking/ viz/ utils/
scripts/     lối vào duy nhất (bash): cài đặt, tải dữ liệu, chạy, grid, sweep, hình, nộp bài
tests/       pytest
notebooks/   cloud_runner.ipynb (Colab/Kaggle, có resume), 01_eda.ipynb
docs/        kế hoạch, cài đặt, dữ liệu, chạy trên cloud, nhật ký thực nghiệm
data/ models/ reports/ .cache/   sinh ra khi chạy, không commit
.agents/     hướng dẫn và kênh giao tiếp cho các AI agent
```

## 6. Cài đặt và chạy

```bash
pip install --user uv && bash scripts/setup_env.sh   # Python 3.12 + thư viện đã khóa
cp .env.example .env                                 # điền WANDB_API_KEY
bash scripts/download_data.sh
bash scripts/lint_test.sh && bash scripts/smoke_test.sh
bash scripts/run_experiment.sh experiment=baseline   # CV 5 fold, log lên W&B
bash scripts/make_figures.sh experiment=baseline     # reports/figures, reports/tables
```

- Toàn bộ lệnh: [docs/SETUP.md](docs/SETUP.md).
- Colab / Kaggle, chạy tiếp khi bị ngắt hoặc đổi tài khoản: [docs/CLOUD_RUNBOOK.md](docs/CLOUD_RUNBOOK.md).
- Pipeline chạy trên CPU, không cần GPU.

## 7. Đánh giá và kết quả

Chỉ số chính là sai số tuyệt đối của chu vi đầu (ADF, tính bằng mm), báo cáo riêng theo từng tam cá nguyệt.

| Phương pháp | ADF (mm) | Dice (%) | HD (mm) |
|---|---:|---:|---:|
| Baseline van den Heuvel et al. 2018 (System C) | 2,8 ± 3,3 | 97,0 ± 2,8 | 2,0 ± 1,6 |
| Nhóm (validation nội bộ) | _TODO_ | _TODO_ | _TODO_ |
| Nhóm (test chính thức, nộp trên grand-challenge) | _TODO_ | _TODO_ | _TODO_ |

## 8. Thành viên và phân công

_TODO_

## 9. Tài liệu tham khảo

- T. L. A. van den Heuvel et al., "Automated measurement of fetal head circumference using 2D ultrasound images," *PLoS ONE*, 13(8): e0200412, 2018.
- HC18 Grand Challenge: <https://hc18.grand-challenge.org/>
