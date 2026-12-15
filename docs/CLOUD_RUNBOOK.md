# Chạy mô hình học sâu trên Google Colab

Notebook: [notebooks/hc18_dl_colab.ipynb](../notebooks/hc18_dl_colab.ipynb). Nó chạy mô hình U-Net ResNet-34 của nhóm (`src/hc18/dl`) trên GPU miễn phí của Colab.

Repo là private nên notebook không clone repo mà **nhúng sẵn mã** (khoảng 30 KB). Sau mỗi lần sửa `src/hc18/dl`, `configs/dl` hoặc `configs/splits`, chạy lại `bash scripts/build_colab_notebook.sh` rồi commit notebook mới. Ô 4 của notebook in mã băm SHA-256 của mã nhúng, để biết đang chạy bản nào.

## Chạy lần đầu

1. Vào <https://colab.research.google.com> → *File → Upload notebook* → chọn `notebooks/hc18_dl_colab.ipynb`.
2. *Runtime → Change runtime type → **T4 GPU***.
3. (Không bắt buộc) Tạo thư mục **My Drive → HC18 → data** rồi đặt 4 file HC18 vào đó. Nếu thiếu, notebook tự tải từ Zenodo (khoảng 180 MB) và kiểm tra md5:
   `training_set.zip`, `training_set_pixel_size_and_HC.csv`, `test_set.zip`, `test_set_pixel_size.csv`.
   Thư mục `data` mà notebook cổ điển đã dùng có thể dùng lại nguyên vẹn.
4. *Runtime → **Run all***, rồi cho phép notebook truy cập Google Drive.

Với `TASK = "all"`, notebook làm lần lượt:
- Train 5 fold, mỗi fold khoảng 15–30 phút trên T4.
- Chấm từng fold trên phần ảnh mà mô hình chưa thấy.
- Gom thành báo cáo.
- Dự đoán 335 ảnh test.

## Bị ngắt giữa chừng

Colab miễn phí có thể ngắt sau vài giờ, hoặc khi để không quá lâu.

- Checkpoint được ghi vào **My Drive → HC18 → dl_runs → `<RUN_NAME>`** sau mỗi epoch. Mỗi checkpoint ghi ra file tạm rồi mới đổi tên, nên không bao giờ bị ghi dở.
- Muốn chạy tiếp: mở lại notebook, giữ nguyên `RUN_NAME` và các tham số, chọn GPU, rồi **Run all**. Fold đã xong được bỏ qua, fold dở dang chạy tiếp từ epoch đã lưu.
- Dùng tài khoản Gmail khác: tài khoản đó cũng phải thấy cùng thư mục `HC18` (chia sẻ thư mục, rồi *Add shortcut to Drive* vào My Drive). Nếu không thì sửa `DRIVE_PROJECT` cho đúng đường dẫn.
- Muốn tự dừng trước khi bị cắt: đặt `TIME_BUDGET_MIN`, ví dụ 200. Hết giờ, notebook dừng sau epoch đang chạy và báo chạy lại.

## Chia việc cho nhiều phiên

Đặt `FOLDS = "0,1"` ở phiên này và `FOLDS = "2,3,4"` ở phiên khác. Hai phiên phải dùng cùng thư mục Drive và cùng `RUN_NAME`. Khi mọi fold đã xong, chạy `TASK = "report"`, rồi `TASK = "test"`.

Không cho hai phiên chạy **cùng một fold** cùng lúc: hai bên sẽ ghi đè checkpoint của nhau.

## Kết quả

**My Drive → HC18 → dl_reports**:

| File | Nội dung |
|---|---|
| `tables/<RUN_NAME>_summary.json` | ADF, trung vị, P95, Dice, HD, tỉ lệ lỗi, theo từng tam cá nguyệt |
| `tables/<RUN_NAME>_per_image.csv` | Kết quả từng ảnh: fold, ellipse, cách đo (moments / ransac / fallback), cờ cần xem lại |
| `figures/<RUN_NAME>/*.png` | Ước lượng so với tham chiếu, Bland–Altman, sai số theo tam cá nguyệt, đường loss, các ca sai nhiều nhất |
| `submissions/<RUN_NAME>_test.csv` | File nộp lên <https://hc18.grand-challenge.org> (335 dòng) |

## Đổi cấu hình

**Thí nghiệm cải tiến:** đặt `CONFIG_NAME` ở ô 1, ví dụ `"unet_r34_psw"`. Danh sách và lý do: [DE_XUAT_CAI_TIEN.md](DE_XUAT_CAI_TIEN.md). Mỗi thí nghiệm ghi vào `dl_runs/<CONFIG_NAME>/` riêng, không ghi đè baseline.

Thêm vào `OVERRIDES`, ví dụ `["train.epochs=40"]` hoặc `["input.width=384", "input.height=256"]`. Danh sách khóa nằm trong `configs/dl/unet_r34.yaml`.

**Đổi cả `RUN_NAME`** khi đổi cấu hình. Nếu không, các fold đã train theo cấu hình cũ sẽ bị coi là xong.

## Chạy trên máy có GPU thay vì Colab

Xem README, mục 6. Lệnh tương đương với notebook là `bash scripts/dl.sh all`.
