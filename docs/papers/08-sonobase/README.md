# SonoBase

Foundation model phân vùng siêu âm, phát triển từ **SAM2**. Người dùng đưa một điểm hoặc một khung gợi ý, mô hình trả về mask của vật thể.

| | |
|---|---|
| Bài báo | [arXiv:2609.19230](https://arxiv.org/abs/2609.19230) (bản thảo 2026) |
| Mã nguồn | [AlfredQin/sonobase](https://github.com/AlfredQin/sonobase) (MIT); trọng số CC BY-NC 4.0 |
| Sai số HC | 1,81 mm (khung gợi ý), 2,49 mm (điểm gợi ý) trên 201 ảnh tách từ tập huấn luyện |
| Vai trò trong đề tài | Chỉ trích số. **Đã học trên HC18** nên không chấm được trên 5 fold của nhóm |

## 1. Dữ liệu và cách khám phá dữ liệu

- Huấn luyện trên nhiều bộ dữ liệu siêu âm công khai, trong đó HC18 thuộc nhóm đánh giá và **phần huấn luyện của HC18 được dùng để học**.
- Trước khi chia, tác giả tìm ảnh và video trùng nhau giữa các bộ dữ liệu, chỉ giữ một bản.
- Chia 70/10/20 theo mức gom nhóm cao nhất mà dữ liệu cho phép.
- Với HC18, họ đo sàn sai số của bước khớp ellipse là 1,37 mm. Họ tính chu vi bằng công thức π√((A² + B²)/2) thay vì Ramanujan.

## 2. Dữ liệu qua từng bước

Một ảnh được đưa vào ba nhánh ở ba độ phân giải.

| Bước | Nhánh 1: Hiera-B+ | Nhánh 2: ConvNeXt-S | Nhánh 3: ConvNeXt-T |
|---|---|---|---|
| Ảnh vào | 3×256×256 | 3×512×512 | 3×1024×1024 |
| Giai đoạn 1 | 112×64×64 | 96×128×128 | 96×256×256 |
| Giai đoạn 2 | 224×32×32 | 192×64×64 | 192×128×128 |
| Giai đoạn 3 | 448×16×16 | 384×32×32 | 384×64×64 |
| Giai đoạn 4 | 896×8×8 | 768×16×16 | 768×32×32 |

| Bước tiếp theo | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| Gộp ba nhánh | Chiếu về cùng số kênh, phóng về cỡ nhánh 3, cộng có trọng số | 112×256×256, 224×128×128, 448×64×64, 896×32×32 |
| Cổ FPN | Đưa về 256 kênh, bỏ mức nhỏ nhất | 256×256×256, 256×128×128, 256×64×64 |
| Mã hóa gợi ý | Điểm hoặc khung thành token | vài token 256 chiều |
| Giải mã mask | Attention hai chiều giữa token và ảnh | mask thô 256×256 |
| Phóng to | Về cỡ ảnh gốc | 1×540×800 |
| Đo HC | Vùng liên thông lớn nhất, khớp ellipse | 1 số (mm) |

## 3. Kiến trúc

```mermaid
flowchart TD
    I["Ảnh siêu âm"] --> I1["256×256"] & I2["512×512"] & I3["1024×1024"]
    I1 --> B1["Hiera-B+<br/>ngữ cảnh toàn cục"]
    I2 --> B2["ConvNeXt-S<br/>chi tiết vừa"]
    I3 --> B3["ConvNeXt-T<br/>chi tiết mịn"]
    B1 & B2 & B3 --> CBA{{"Chú ý chéo giữa ba nhánh<br/>lặp lại qua từng giai đoạn"}} --> M["Gộp đặc trưng 4 mức"] --> N["Cổ FPN<br/>256 kênh"]
    P["Điểm hoặc khung gợi ý"] --> PE["Mã hóa gợi ý<br/>token 256 chiều"]
    N & PE --> D["Giải mã mask<br/>256×256"] --> U["Phóng về cỡ gốc"] --> E["Khớp ellipse"] --> O["HC (mm)"]
```

Ý tưởng chính: mạng nặng xử lý ảnh nhỏ để hiểu bố cục, mạng nhẹ xử lý ảnh lớn để giữ chi tiết viền. Với video, SonoBase dùng thêm bộ nhớ của SAM2; với ảnh tĩnh như HC18, phần này tắt.

## 4. Huấn luyện

| Mục | Giá trị |
|---|---|
| Hàm mất mát | 20 × focal + Dice + sai số dự đoán IoU + cross-entropy cho việc có vật thể |
| Khởi tạo | Hiera và phần còn lại từ SAM2; ConvNeXt từ trọng số DINO |
| Tối ưu | AdamW, 3e-5 cho encoder và 5e-5 cho phần còn lại |
| Lịch | 20 epoch, 8 GPU H200, batch 8 mỗi GPU |
| Gợi ý khi học | Mask chuẩn (50 %), điểm (25 %), khung (25 %) |

## 5. Kết quả và lưu ý

| Mô hình trên 201 ảnh HC18 | Gợi ý | MAE (mm) |
|---|---|---:|
| SonoBase | Khung từ nhãn | 1,81 |
| DeepLabV3+ (ResNet-50) | Không | 2,30 |
| SonoBase | Điểm từ nhãn | 2,49 |
| nnU-Net ResEnc-M | Không | 2,83 |
| MedSAM2 | Khung từ nhãn | 3,14 |

- **So sánh này không ngang điều kiện:** gợi ý của SonoBase lấy từ nhãn của bác sĩ, còn hai mạng chuyên biệt phải tự tìm đầu thai.
- Mô hình cần GPU rất lớn để huấn luyện lại, vượt khả năng của nhóm.

**Độ chắc chắn:** số kênh và cỡ ảnh đọc từ file cấu hình. Kích thước không gian của từng giai đoạn suy ra từ hệ số giảm cỡ chuẩn 4, 8, 16, 32 của Hiera và ConvNeXt.
