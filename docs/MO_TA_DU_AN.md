# Mô tả dự án: đo chu vi đầu thai nhi (HC) trên HC18

ET4500E – Xử lý ảnh y tế, học kỳ 2026.1 · Đề tài 4 · cập nhật 14/12/2026

File này chỉ mô tả những gì nhóm **đã chạy**. Kế hoạch và đề xuất cải thiện nằm ở các tài liệu khác.

## 1. Tóm tắt

- **Bài toán:** từ một ảnh siêu âm 2D và kích thước pixel (mm), tìm ellipse của đầu thai nhi rồi tính chu vi HC theo mm.
- **Dữ liệu:** HC18 (bệnh viện Radboud, Hà Lan), 999 ảnh huấn luyện có nhãn, 335 ảnh test ẩn nhãn. Ảnh 800×540, kích thước pixel 0,049–0,393 mm.
- **Đã chạy:**
  1. EDA trên toàn bộ 999 ảnh train và 335 ảnh test.
  2. Pipeline cổ điển (không học sâu), 5 fold: ADF **16,7 mm**.
  3. U-Net ResNet-34 (mô hình chính), 5 fold trên Colab GPU T4 ngày 14/12/2026: ADF **1,87 ± 1,83 mm**, khoảng tin cậy 95 % 1,75–1,99 mm.
  4. Dự đoán 335 ảnh test (trung bình 5 mô hình fold) ra file nộp. File chưa nộp lên grand-challenge.

ADF là sai số tuyệt đối trung bình của HC (mm), chỉ số chính của cuộc thi. Mốc so sánh: baseline của cuộc thi 2,8 mm, nhóm đầu bảng xếp hạng 1,69–1,72 mm (cả hai đo trên tập test, còn số của nhóm đo 5 fold trên tập train).

## 2. Lọc nhiễu: đã làm gì

| Lần chạy | Tiền xử lý thực tế | Có lọc nhiễu không |
|---|---|---|
| Pipeline cổ điển (16,7 mm) | CLAHE, clip 2,0, lưới 8×8 (cấu hình mặc định `configs/config.yaml`) | Không. CLAHE chỉ tăng tương phản cục bộ |
| U-Net ResNet-34 (1,87 mm) | Đổi cỡ giữ tỉ lệ, đệm, chuẩn hóa theo ImageNet | Không |

- Code có sẵn hai bộ lọc nhiễu: **median 5×5 + CLAHE** và **bilateral (d = 7, σ màu 40, σ không gian 5) + CLAHE** (`src/hc18/preprocess/__init__.py`, `configs/preprocess/`). Nhóm **chưa chạy** lưới so sánh các bộ lọc này (`configs/grids/ablate_preprocess.yaml`), nên chưa có số nào cho thấy lọc nhiễu giúp hay hại.
- Với U-Net, nhóm không lọc nhiễu mà cho mạng thấy thêm biến thiên khi huấn luyện (tăng cường dữ liệu): độ sáng ±15 %, tương phản 0,8–1,2, gamma 0,7–1,4, nhiễu Gauss độ lệch chuẩn 0,02. Lý do của lựa chọn này:
  - Lớp tích chập đầu tiên của mạng tự học bộ lọc từ 999 ảnh có nhãn.
  - HC phụ thuộc vào vị trí mép ngoài xương. Median 5×5 ở pixel 0,124 mm trải trên khoảng 0,6 mm, có thể kéo lệch mép; theo EDA, viền lệch đều 1 pixel làm HC sai 0,5–1,4 mm tùy tam cá nguyệt.
- Lọc trung bình (average) không có trong code: nó làm mờ đúng mép xương cần đo.

Nhiễu chính của ảnh siêu âm là **nhiễu đốm (speckle)**, dạng nhân, phủ khắp ảnh, khác nhiễu muối tiêu. Median giảm được speckle tốt hơn lọc trung bình nhưng vẫn làm tròn mép khi cửa sổ lớn.

## 3. Workflow đã chạy

```
Tải dữ liệu HC18 từ Zenodo
  → EDA: đo 999 ảnh train + 335 ảnh test, kiểm tra nhãn, cỡ ảnh, ảnh trùng, ước lượng tam cá nguyệt
     (bash scripts/make_eda.sh, ~2 phút trên laptop CPU)
  → Chia 5 fold theo mã số ảnh: ảnh cùng mã (010_HC, 010_2HC) luôn cùng fold (configs/splits/folds_v1.csv)
  → Pipeline cổ điển, 5 fold → ADF 16,7 mm
  → U-Net: mỗi fold huấn luyện 1 mô hình trên 4 fold còn lại (Colab T4, ~20 phút/fold, ~1 giờ 45 phút cả 5 fold)
  → Dự đoán fold bị bỏ ra → khớp ellipse → HC
  → Đánh giá: ADF, sai lệch có dấu, Dice, Hausdorff, theo tam cá nguyệt, khoảng tin cậy bootstrap theo mã số
  → Dự đoán 335 ảnh test bằng trung bình 5 mô hình → dl_reports/submissions/unet_r34_test.csv
```

Lệnh: `bash scripts/dl.sh all` trên máy có GPU, hoặc `notebooks/hc18_dl_colab.ipynb` trên Colab.

## 4. Phương pháp

### 4.1 Pipeline cổ điển (16,7 mm)

CLAHE → đặc trưng mức xám, gradient, Hessian → LightGBM phân loại từng pixel là xương hay không → biến đổi Hough tìm tâm → quy hoạch động trong tọa độ cực tìm đường viền → RANSAC và khớp ellipse trực tiếp. Sai số còn cao hơn nhiều so với baseline 2,8 mm, nên nhóm chuyển sang học sâu.

### 4.2 U-Net ResNet-34 + phần đo hình học (1,87 mm)

1. **Chuẩn bị ảnh:** đổi cỡ giữ tỉ lệ 540×800 → 346×512, đệm 6 hàng thành 352×512, lặp 1 kênh thành 3 kênh, chuẩn hóa ImageNet.
2. **Phân vùng:** U-Net xuất xác suất mỗi pixel thuộc đầu thai (1×352×512), trung bình với ảnh lật ngang.
3. **Khớp ellipse theo moment:** bỏ phần đệm, phóng về cỡ gốc, ngưỡng 0,5, giữ vùng lớn nhất, tính ma trận hiệp phương sai của tọa độ. Với λ₁ ≥ λ₂ là hai trị riêng: a = 2√λ₁, b = 2√λ₂.
4. **Bốn kiểm tra hình học:** b/a ≥ 0,6; HC trong 40–380 mm; Dice giữa vùng và ellipse ≥ 0,98; vùng không chạm mép ảnh. Không đạt thì khớp lại bằng RANSAC trên điểm viền (bỏ điểm lệch trên 2 pixel). Trong lần chạy, 5/999 ảnh phải khớp lại.
5. **Tính HC:** HC = π[3(a + b) − √((3a + b)(a + 3b))] × kích thước pixel (Ramanujan).

**Huấn luyện:** loss BCE + Dice; AdamW, tốc độ học 3·10⁻⁴, weight decay 10⁻⁴, khởi động 1 epoch rồi giảm theo cosine; 60 epoch, batch 8, mixed precision. Tăng cường: lật ngang, xoay ±20°, tỉ lệ 0,85–1,15, dịch ±8 %, cùng các phép ở mục 2. Lấy trọng số epoch cuối, không chọn epoch theo fold đang chấm.

### 4.3 Kết quả 5 fold

| Chỉ số (999 ảnh) | Giá trị |
|---|---|
| ADF | 1,87 ± 1,83 mm (trung vị 1,41, P95 5,40) |
| Sai lệch có dấu | +0,09 ± 2,61 mm |
| Dice / Hausdorff | 97,9 % / 1,18 mm |
| ADF theo tam cá nguyệt 1 / 2 / 3 | 1,48 / 1,65 / 3,35 mm |
| ADF theo fold 0–4 | 1,91 / 1,83 / 2,01 / 1,71 / 1,89 mm |
| Ảnh sai quá 10 mm | 2 (ca tệ nhất 022_2HC, +22,4 mm) |

## 5. Kiến trúc U-Net ResNet-34

Tổng 24.436.369 tham số. Kích thước ghi theo kênh × cao × rộng; mũi tên dữ liệu đi từ trên xuống dưới bảng.

| Khối | Phép xử lý | Đầu ra | Tham số |
|---|---|---|---:|
| Đầu vào | Sau bước chuẩn bị | 3×352×512 | – |
| Encoder 1 | Conv 7×7 bước 2 → BN → ReLU | 64×176×256 | 9.536 |
| Encoder 2 | MaxPool → 3 khối dư | 64×88×128 | 221.952 |
| Encoder 3 | 4 khối dư | 128×44×64 | 1.116.416 |
| Encoder 4 | 6 khối dư | 256×22×32 | 6.822.400 |
| Encoder 5 | 3 khối dư | 512×11×16 | 13.114.368 |
| Decoder 1 | Phóng ×2, ghép Encoder 4 (768 kênh), 2 conv | 256×22×32 | 2.360.320 |
| Decoder 2 | Phóng ×2, ghép Encoder 3 (384 kênh), 2 conv | 128×44×64 | 590.336 |
| Decoder 3 | Phóng ×2, ghép Encoder 2 (192 kênh), 2 conv | 64×88×128 | 147.712 |
| Decoder 4 | Phóng ×2, ghép Encoder 1 (128 kênh), 2 conv | 32×176×256 | 46.208 |
| Decoder 5 | Phóng ×2, 2 conv, không nối tắt | 16×352×512 | 6.976 |
| Đầu ra | Conv 3×3 → Sigmoid | 1×352×512 | 145 |
| Phần đo | Moment, 4 kiểm tra, RANSAC, Ramanujan | HC (mm) | 0 |

Khối con:

- **Khối dư (encoder):** Conv 3×3 → BN → ReLU → Conv 3×3 → BN → cộng đường tắt → ReLU. Khi đổi kích thước, đường tắt là Conv 1×1 bước 2 → BN.
- **Khối decoder:** phóng ×2 (pixel gần nhất) → ghép kênh với nối tắt từ encoder → (Conv 3×3 → BN → ReLU) × 2.

Sơ đồ chi tiết có chiều dữ liệu: `docs/MO_HINH_DE_XUAT.html`.

## 6. Baseline van den Heuvel 2018 (2,8 mm) dùng phương pháp gì

Phương pháp **không dùng học sâu** của chính nhóm tạo ra HC18 ([PLOS ONE 2018](https://doi.org/10.1371/journal.pone.0200412)):

1. Tính 12 loại đặc trưng Haar quanh mỗi pixel, cửa sổ tính theo mm.
2. Random Forest 10 cây đoán từng pixel có phải xương sọ không.
3. Biến đổi Hough tìm tâm đầu.
4. Đổi sang tọa độ cực; quy hoạch động lần 1 tìm đường giữa xương, lần 2 trên đạo hàm ảnh tìm mép ngoài.
5. Khớp ellipse.
6. Chạy 3 pipeline riêng cho 3 tam cá nguyệt, chọn ellipse có xác suất cao nhất (System C).

Sai số cao hơn U-Net (2,8 ± 3,3 so với 1,87 ± 1,83 mm) vì Random Forest trên đặc trưng Haar chỉ nhìn cục bộ, không học được hình dạng cả đầu; chỗ xương mất (hai bên đầu, tam cá nguyệt 1) dễ bám sai. Theo tam cá nguyệt: 3,1 / 2,4 / 4,8 mm, so với 1,48 / 1,65 / 3,35 mm của nhóm. Số 2,8 mm đo trên tập test, số của nhóm đo 5 fold trên tập train.
