# Mô tả dự án: đo chu vi đầu thai nhi (HC) trên HC18

ET4500E – Xử lý ảnh y tế, học kỳ 2026.1 · Đề tài 4 · cập nhật 14/12/2026

File này chỉ mô tả những gì nhóm **đã chạy** với mô hình học sâu.

## 1. Tóm tắt

- **Bài toán:** từ một ảnh siêu âm 2D và kích thước pixel (mm), tìm ellipse của đầu thai nhi rồi tính chu vi HC theo mm.
- **Dữ liệu:** HC18 (bệnh viện Radboud, Hà Lan), 999 ảnh huấn luyện có nhãn, 335 ảnh test ẩn nhãn. Ảnh 800×540, kích thước pixel 0,049–0,393 mm.
- **Mô hình:** U-Net encoder ResNet-34 (ImageNet) phân vùng đầu, sau đó khớp ellipse theo moment, kiểm tra hình học và RANSAC khi nghi hỏng.
- **Đã chạy:**
  1. EDA trên toàn bộ 999 ảnh train và 335 ảnh test.
  2. Huấn luyện và đánh giá 5 fold trên Colab GPU T4 ngày 14/12/2026: ADF **1,87 ± 1,83 mm**, khoảng tin cậy 95 % 1,75–1,99 mm.
  3. Dự đoán 335 ảnh test (trung bình 5 mô hình fold) ra file nộp. File chưa nộp lên grand-challenge.

ADF là sai số tuyệt đối trung bình của HC (mm), chỉ số chính của cuộc thi. Mốc so sánh: baseline của cuộc thi 2,8 mm, nhóm đầu bảng xếp hạng 1,69–1,72 mm (cả hai đo trên tập test, còn số của nhóm đo 5 fold trên tập train).

## 2. Tiền xử lý và lọc nhiễu

### 2.1 Pipeline của nhóm: không có bộ lọc nhiễu riêng

Ảnh đi vào mạng gần như là ảnh gốc. Các bước tiền xử lý đã chạy (`src/hc18/dl/data.py`):

| Bước | Phép xử lý | Đầu ra | Có làm mượt không |
|---|---|---|---|
| 1 | Đọc ảnh xám, đưa về [0, 1] | 1×540×800 | Không |
| 2 | Đổi cỡ giữ tỉ lệ, nội suy song tuyến tính có khử răng cưa (antialias) | 1×346×512 | Có, nhẹ: khử răng cưa là một bộ lọc thông thấp khi thu nhỏ ~1,56 lần |
| 3 | Đệm 6 hàng cho chia hết cho 32 | 1×352×512 | Không |
| 4 | Lặp thành 3 kênh, chuẩn hóa theo trung bình và độ lệch chuẩn ImageNet | 3×352×512 | Không |

Không có median, lọc trung bình, Gauss, bilateral hay CLAHE trước khi đưa ảnh vào mạng, cả khi huấn luyện lẫn khi dự đoán.

Thay vì lọc, nhóm cho mạng thấy thêm biến thiên khi huấn luyện (tăng cường dữ liệu, chỉ áp dụng lúc train, `src/hc18/dl/augment.py`): lật ngang, xoay ±20°, tỉ lệ 0,85–1,15, dịch ±8 %, độ sáng ±15 %, tương phản 0,8–1,2, gamma 0,7–1,4, nhiễu Gauss độ lệch chuẩn 0,02.

Lý do không lọc:

- Lớp tích chập đầu tiên của mạng tự học bộ lọc từ 999 ảnh có nhãn, nên một bộ lọc cố định chọn tay là thừa.
- HC phụ thuộc vào vị trí mép ngoài xương. Ví dụ median 5×5 ở pixel 0,124 mm trải trên khoảng 0,6 mm, có thể kéo lệch mép; theo EDA, viền lệch đều 1 pixel làm HC sai 0,5–1,4 mm tùy tam cá nguyệt.
- Nhóm **chưa chạy thử** U-Net có lọc nhiễu, nên chưa có số đo cho thấy lọc giúp hay hại.

Nhiễu chính của ảnh siêu âm là **nhiễu đốm (speckle)**: các hạt sáng tối do sóng phản xạ giao thoa, dạng nhân, phủ khắp ảnh, khác với nhiễu muối tiêu.

### 2.2 Các mô hình khác có lọc nhiễu không

Không mô hình nào dưới đây có bộ lọc nhiễu cố định trước khi dự đoán. Khi có làm mờ, CLAHE hay nhiễu đốm, đó là tăng cường dữ liệu ngẫu nhiên lúc huấn luyện, giống cách của nhóm.

| Mô hình | ADF (mm) | Tiền xử lý khi dự đoán | Làm mờ / nhiễu khi huấn luyện (tăng cường ngẫu nhiên) | Nguồn đã kiểm tra |
|---|---|---|---|---|
| U-Net ResNet-34 của nhóm | 1,87 (5 fold) | Đổi cỡ, chuẩn hóa ImageNet | Nhiễu Gauss | Mã nguồn |
| nnU-Net (hạng 10) | 1,72 (test) | Chuẩn hóa Z-score từng ảnh | Nhiễu Gauss, làm mờ Gauss | Tài liệu nnU-Net |
| DAG V-Net (hạng 21) | 1,77 (test) | Đổi cỡ 512×768, chia 255 | Không; chỉ xoay, dịch, lật. Sau phân vùng có phép mở hình thái trên mask | Mã nguồn |
| Jonas1312 | 1,91 (test) | Đổi cỡ 216×320 | Không; lật, tỉ lệ, dịch | Mã nguồn |
| DINOv2 fetalseg | 1,76 (5 fold) | Đổi cỡ, chuẩn hóa ImageNet | Nhiễu đốm nhân, bóng âm, làm mờ | Ghi chú `docs/papers` |
| Shubham2582/HC18 | không có điểm test | Đổi cỡ | Làm mờ Gauss 1–3, CLAHE, nhiễu đốm (40 %), bóng âm (30 %), nhiễu Gauss | Mã nguồn |
| TarunSadarla2606 | không có điểm test | Đổi cỡ, chuẩn hóa | Làm mờ Gauss 3–5 (20 %) | Mã nguồn |
| van den Heuvel 2018 (baseline) | 2,8 (test) | Không nêu bộ lọc riêng; đặc trưng Haar tự lấy trung bình trên cửa sổ theo mm | Lật ngang | Bài báo |
| Ensemble hạng 4, 5 | 1,69–1,71 (test) | Không công bố | Không công bố | – |

README của Shubham2582 ghi "CLAHE + bilateral filtering" cho ảnh chất lượng kém, nhưng trong mã nguồn không có bilateral, còn CLAHE chỉ nằm trong tăng cường ngẫu nhiên lúc huấn luyện.

Khác biệt thật về tiền xử lý giữa nhóm và các mô hình tốt hơn là **tăng cường đặc thù siêu âm** (nhiễu đốm, bóng âm), không phải bộ lọc nhiễu.

## 3. Workflow đã chạy

```
Tải dữ liệu HC18 từ Zenodo
  → EDA: đo 999 ảnh train + 335 ảnh test, kiểm tra nhãn, cỡ ảnh, ảnh trùng, ước lượng tam cá nguyệt
     (bash scripts/make_eda.sh, ~2 phút trên laptop CPU)
  → Chia 5 fold theo mã số ảnh: ảnh cùng mã (010_HC, 010_2HC) luôn cùng fold (configs/splits/folds_v1.csv)
  → Tô kín ellipse nhãn thành mask, đổi cỡ và đệm giống ảnh, lưu cache
  → Mỗi fold: huấn luyện U-Net trên 4 fold còn lại (Colab T4, ~20 phút/fold, ~1 giờ 45 phút cả 5 fold)
  → Dự đoán fold bị bỏ ra (out-of-fold) → khớp ellipse → HC
  → Đánh giá: ADF, sai lệch có dấu, Dice, Hausdorff, theo tam cá nguyệt, khoảng tin cậy bootstrap theo mã số
  → Dự đoán 335 ảnh test bằng trung bình 5 mô hình → dl_reports/submissions/unet_r34_test.csv
```

Lệnh: `bash scripts/dl.sh all` trên máy có GPU, hoặc `notebooks/hc18_dl_colab.ipynb` trên Colab.

## 4. Phương pháp

1. **Tiền xử lý:** như mục 2.1.
2. **Phân vùng:** U-Net xuất xác suất mỗi pixel thuộc đầu thai (1×352×512), trung bình với ảnh lật ngang.
3. **Khớp ellipse theo moment:** bỏ phần đệm, phóng về cỡ gốc, ngưỡng 0,5, giữ vùng lớn nhất, tính ma trận hiệp phương sai của tọa độ. Với λ₁ ≥ λ₂ là hai trị riêng: a = 2√λ₁, b = 2√λ₂.
4. **Bốn kiểm tra hình học:** b/a ≥ 0,6; HC trong 40–380 mm; Dice giữa vùng và ellipse ≥ 0,98; vùng không chạm mép ảnh. Không đạt thì khớp lại bằng RANSAC trên điểm viền (bỏ điểm lệch trên 2 pixel). Trong lần chạy, 5/999 ảnh phải khớp lại.
5. **Tính HC:** HC = π[3(a + b) − √((3a + b)(a + 3b))] × kích thước pixel (Ramanujan).

**Huấn luyện:** loss BCE + Dice; AdamW, tốc độ học 3·10⁻⁴, weight decay 10⁻⁴, khởi động 1 epoch rồi giảm theo cosine; 60 epoch, batch 8, mixed precision. Lấy trọng số epoch cuối, không chọn epoch theo fold đang chấm.

### Kết quả 5 fold

| Chỉ số (999 ảnh) | Giá trị |
|---|---|
| ADF | 1,87 ± 1,83 mm (trung vị 1,41, P95 5,40) |
| Sai lệch có dấu | +0,09 ± 2,61 mm |
| Dice / Hausdorff | 97,9 % / 1,18 mm |
| ADF theo tam cá nguyệt 1 / 2 / 3 | 1,48 / 1,65 / 3,35 mm |
| ADF theo fold 0–4 | 1,91 / 1,83 / 2,01 / 1,71 / 1,89 mm |
| Ảnh sai quá 10 mm | 2 (ca tệ nhất 022_2HC, +22,4 mm) |

## 5. Kiến trúc U-Net ResNet-34

Tổng 24.436.369 tham số. Kích thước ghi theo kênh × cao × rộng; dữ liệu đi từ trên xuống dưới bảng.

| Khối | Phép xử lý | Đầu ra | Tham số |
|---|---|---|---:|
| Đầu vào | Sau tiền xử lý | 3×352×512 | – |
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

Phương pháp **không dùng học sâu** của chính nhóm tạo ra HC18 ([PLOS ONE 2018](https://doi.org/10.1371/journal.pone.0200412)), là mốc của cuộc thi:

1. Tính 12 loại đặc trưng Haar quanh mỗi pixel, cửa sổ tính theo mm.
2. Random Forest 10 cây đoán từng pixel có phải xương sọ không.
3. Biến đổi Hough tìm tâm đầu.
4. Đổi sang tọa độ cực; quy hoạch động lần 1 tìm đường giữa xương, lần 2 trên đạo hàm ảnh tìm mép ngoài.
5. Khớp ellipse.
6. Chạy 3 pipeline riêng cho 3 tam cá nguyệt, chọn ellipse có xác suất cao nhất (System C).

Sai số cao hơn U-Net (2,8 ± 3,3 so với 1,87 ± 1,83 mm) vì Random Forest trên đặc trưng Haar chỉ nhìn cục bộ, không học được hình dạng cả đầu; chỗ xương mất (hai bên đầu, tam cá nguyệt 1) dễ bám sai. Theo tam cá nguyệt: 3,1 / 2,4 / 4,8 mm, so với 1,48 / 1,65 / 3,35 mm của nhóm. Số 2,8 mm đo trên tập test, số của nhóm đo 5 fold trên tập train.
