# Đo chu vi đầu thai nhi trên ảnh siêu âm 2D (HC18)

Bài tập lớn môn **ET4500E – Xử lý ảnh y tế**, học kỳ 2026.1.

## 1. Đề bài

Đề số 4 trong danh sách đề tài của môn, chép nguyên văn:

> **4. Determination of fetal head circumference**
>
> - **Keywords**: ultrasound, fetal head, measurement
> - **Ref**: <https://hc18.grand-challenge.org/>

## 2. Ràng buộc

- Được dùng học sâu (giảng viên đã bỏ lệnh cấm, cập nhật 08/12/2026). Các tài liệu viết trước ngày này có thể vẫn ghi quy định cũ.
- Mô hình của nhóm là mô hình học sâu trong `src/hc18/dl`. Phần còn lại của `src/hc18` là mã pipeline cổ điển cũ, không còn dùng trong báo cáo.

## 3. Dữ liệu

- Bộ dữ liệu [HC18](https://hc18.grand-challenge.org/): 999 ảnh huấn luyện có nhãn và 335 ảnh kiểm tra bị ẩn nhãn. Phần lớn ảnh có cỡ 800×540 (24 ảnh huấn luyện và 8 ảnh test khác cỡ), kích thước pixel (mm/pixel) của từng ảnh nằm trong file CSV.
- `bash scripts/download_data.sh` tải về `data/raw/` (có kiểm tra md5). **Không commit dữ liệu.**
- Chi tiết, cách chia fold và các kiểm tra đã làm: [docs/DATA.md](docs/DATA.md).

## 4. Phương pháp

Mô hình của nhóm gồm các bước:

1. Đổi cỡ ảnh giữ tỉ lệ rồi đệm về 512×352.
2. U-Net với encoder ResNet-34 (ImageNet) phân vùng đầu thai nhi.
3. Phóng xác suất về cỡ gốc, lấy vùng lớn nhất và fit ellipse theo moment.
4. Chạy 4 kiểm tra hình học. Nếu có kiểm tra không đạt thì fit lại bằng RANSAC và gắn cờ "cần xem lại".
5. Tính HC theo công thức Ramanujan, nhân với kích thước pixel.

- Sơ đồ và kích thước từng bước: [docs/MO_HINH_DE_XUAT.html](docs/MO_HINH_DE_XUAT.html).
- Lý do chọn và EDA: [docs/BAO_CAO_EDA_MO_HINH.html](docs/BAO_CAO_EDA_MO_HINH.html).
- Mã: `src/hc18/dl/`. Cấu hình: `configs/dl/unet_r34.yaml`.
- **Đề xuất cải tiến** (loss theo mm, loss HC khả vi, render elip, hàm mức, FiLM theo pixel size, augmentation siêu âm, độ bất định): [docs/DE_XUAT_CAI_TIEN.md](docs/DE_XUAT_CAI_TIEN.md). Mỗi đề xuất là một config `configs/dl/unet_r34_*.yaml`, mặc định tắt trong baseline; chưa có kết quả train.

Pipeline cổ điển (đặc trưng pixel → LightGBM → Hough → quy hoạch động → fit ellipse) vẫn nằm trong `src/hc18` và chạy được bằng `scripts/run_experiment.sh`. Chi tiết: [docs/HC18_RESEARCH_PLAN.md](docs/HC18_RESEARCH_PLAN.md), [docs/PIPELINE.html](docs/PIPELINE.html).

## 5. Cấu trúc thư mục

```text
configs/dl/     cấu hình mô hình học sâu
configs/splits/ folds_v1.csv: 5 fold chung cho mọi mô hình (ảnh cùng mã số ở cùng fold)
configs/        còn lại: cấu hình Hydra của pipeline cổ điển
src/hc18/dl/    mô hình học sâu: data, model, augment, train, measure, report
src/hc18/       data/ eval/ geometry/ dùng chung; preprocess/ features/ pixelclf/ pipeline/ ... của pipeline cổ điển
scripts/        lối vào (bash): dl.sh, dl_smoke.sh, build_colab_notebook.sh, và các script của pipeline cổ điển
notebooks/      hc18_dl_colab.ipynb (Colab GPU, có chạy tiếp), 01_eda.ipynb
tests/          pytest
docs/           tài liệu; docs/papers/: tài liệu tham khảo, SOTA, một trang cho mỗi mô hình
data/ models/ reports/ .cache/   sinh ra khi chạy, không commit
.agents/        hướng dẫn và kênh giao tiếp cho các AI agent
```

## 6. Cài đặt và chạy

**Trên Colab (không cần máy có GPU):** tải `notebooks/hc18_dl_colab.ipynb` lên Colab, chọn *T4 GPU*, rồi **Run all**. Notebook nhúng sẵn mã của repo, dữ liệu và checkpoint nằm trên Google Drive. Bị ngắt thì Run all lại, việc dở dang chạy tiếp. Hướng dẫn: [docs/CLOUD_RUNBOOK.md](docs/CLOUD_RUNBOOK.md).

**Trên máy có GPU NVIDIA (nhờ người khác chạy):**

```bash
# Python 3.10+; cài torch + torchvision bản CUDA theo https://pytorch.org/get-started/locally/
pip install -r requirements/dl.txt
bash scripts/download_data.sh        # HC18 từ Zenodo vào data/raw, có kiểm tra md5
bash scripts/dl_smoke.sh             # chạy thử 2 phút, kể cả trên CPU
bash scripts/dl.sh all               # train 5 fold + báo cáo + file nộp test
bash scripts/dl.sh all --config unet_r34_psw   # một thí nghiệm cải tiến (docs/DE_XUAT_CAI_TIEN.md)
bash scripts/dl_ablation.sh          # cả ablation study (8 run) + bảng so sánh + reports/ablation_results.zip
```

Hướng dẫn từng bước cho người chạy hộ trên máy trạm: [docs/HUONG_DAN_MAY_TRAM.md](docs/HUONG_DAN_MAY_TRAM.md).

Trên Colab, chọn thí nghiệm bằng biến `CONFIG_NAME` ở ô 1 của notebook.

Kết quả nằm ở `reports/tables/unet_r34_summary.json`, `reports/figures/unet_r34/` và `reports/submissions/unet_r34_test.csv`. Checkpoint nằm ở `models/dl/unet_r34/`. Chạy lại cùng lệnh thì phần đã xong được bỏ qua. Chỉ gửi lại thư mục `models/dl/unet_r34/` (khoảng 0,5 GB) và `reports/`.

Pipeline cổ điển dùng môi trường uv riêng: [docs/SETUP.md](docs/SETUP.md).

## 7. Đánh giá và kết quả

Chỉ số chính là sai số tuyệt đối của chu vi đầu (ADF, tính bằng mm), báo cáo riêng theo từng tam cá nguyệt. Kết quả "out-of-fold" là trung bình trên 999 ảnh train, mỗi ảnh được chấm bằng mô hình chưa thấy fold của nó.

| Phương pháp | Đánh giá | ADF (mm) | Dice (%) | HD (mm) |
|---|---|---:|---:|---:|
| Baseline van den Heuvel et al. 2018 (System C) | test chính thức | 2,8 ± 3,3 | 97,0 ± 2,8 | 2,0 ± 1,6 |
| Hạng 4 bảng xếp hạng HC18 (ensemble EfficientNet-B4/B5) | test chính thức | **1,69 ± 1,60** | **98,14** | **1,14** |
| U-Net ResNet-34 của nhóm (Colab T4, 14/12/2026) | 5 fold, 999 ảnh | 1,87 ± 1,83 | 97,9 | 1,18 |
| U-Net ResNet-34 của nhóm | test chính thức | _chưa nộp_ | | |

Chữ đậm là tốt nhất trong cột. U-Net theo tam cá nguyệt: 1,48 / 1,65 / 3,35 mm; trung vị 1,41 mm; 2 ảnh (0,2 %) sai quá 10 mm. Đánh giá đầy đủ, so sánh và hình: [docs/KET_QUA_DL.html](docs/KET_QUA_DL.html).

## 8. Thành viên và phân công

_TODO_

## 9. Tài liệu tham khảo

Danh sách đầy đủ và mô tả từng mô hình: [docs/papers/papers.md](docs/papers/papers.md).

- T. L. A. van den Heuvel et al., "Automated measurement of fetal head circumference using 2D ultrasound images," *PLoS ONE*, 13(8): e0200412, 2018.
- HC18 Grand Challenge: <https://hc18.grand-challenge.org/>
