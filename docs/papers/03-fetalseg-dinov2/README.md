# FetalSeg: DINOv2 tinh chỉnh

Dự án mã nguồn mở so sánh U-Net, SegFormer và DINOv2 trên HC18. Mô hình tốt nhất là DINOv2-small tinh chỉnh toàn bộ, kèm một decoder tích chập nhẹ.

| | |
|---|---|
| Mã nguồn | [mohammed-mrabet/fetalseg](https://github.com/mohammed-mrabet/fetalseg) (MIT, không kèm trọng số) |
| Số tham số | 22,4 triệu, trong đó decoder 0,8 triệu |
| Sai số HC | **1,76 ± 1,64 mm**, 5 fold trên 999 ảnh huấn luyện. Chưa có điểm test chính thức |
| Vai trò trong đề tài | Đối thủ dùng foundation model |

## 1. Dữ liệu và cách khám phá dữ liệu

- **Chống rò rỉ:** ảnh cùng mã số (`010_HC`, `010_2HC`) luôn ở cùng fold, có test tự động kiểm tra.
- **Nhãn:** khớp ellipse qua đường viền rồi tô kín, vì cách tô lỗ trống thất bại khi đường viền bị cắt ở mép ảnh.
- **Sau huấn luyện,** tác giả phân tích sai số theo ba nhóm cỡ đầu, xem các ca tệ nhất, vẽ Bland–Altman và tính khoảng tin cậy bằng bootstrap theo lần khám.
- Họ giả định đầu hay vượt khung hình, viết thuật toán xử lý, rồi thấy nó không cải thiện trên HC18. Điều này khớp với EDA của nhóm: chỉ 4 ảnh có đầu vượt khung.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh gốc | 1×540×800 |
| 1 | Đổi cỡ giữ tỉ lệ, đệm nếu cần | 1×350×518 |
| 2 | Lặp thành 3 kênh, chuẩn hóa theo ImageNet | 3×350×518 |
| 3 | Cắt thành ô 14×14 | 925 token (lưới 25×37), mỗi token 384 chiều, cộng 1 token CLS |
| 4 | 12 lớp Transformer, lấy đầu ra lớp 3, 6, 9, 12 | 4 bản đồ 384×25×37 |
| 5 | Ghép kênh | 1536×25×37 |
| 6 | Conv 1×1 | 256×25×37 |
| 7 | Phóng ×2 và conv, lần 1 | 128×50×74 |
| 8 | Phóng ×2 và conv, lần 2 | 64×100×148 |
| 9 | Phóng ×2 và conv, lần 3 | 32×200×296 |
| 10 | Phóng về cỡ đầu vào, ghép với ảnh gốc 3 kênh | 35×350×518 |
| 11 | Conv 3×3, conv 1×1, sigmoid | 1×350×518 |
| 12 | Trung bình với ảnh lật ngang, đưa về cỡ gốc | 1×540×800 |
| 13 | Ngưỡng 0,5, lấy vùng lớn nhất, khớp ellipse | 5 số, rồi HC (mm) |

## 3. Kiến trúc

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TD
    X["Ảnh vào<br/>3×350×518"] --> P["Cắt ô 14×14<br/>925 token × 384"]
    subgraph B["DINOv2-small, 12 lớp"]
        P --> L3["Lớp 1–3"] --> L6["Lớp 4–6"] --> L9["Lớp 7–9"] --> L12["Lớp 10–12"]
    end
    L3 & L6 & L9 & L12 --> C["Ghép 4 mức<br/>1536×25×37"] --> J["Conv 1×1<br/>256×25×37"]
    J --> U1["Phóng ×2<br/>128×50×74"] --> U2["Phóng ×2<br/>64×100×148"] --> U3["Phóng ×2<br/>32×200×296"] --> R["Ghép với ảnh vào<br/>35×350×518"]
    X -. ảnh gốc .-> R
    R --> H["Mask xác suất<br/>1×350×518"] --> E["Đưa về cỡ gốc<br/>và khớp ellipse"] --> O["HC (mm)"]
```

## 4. Huấn luyện

| Mục | Giá trị |
|---|---|
| Hàm mất mát | 0,5 × BCE + 0,5 × Dice |
| Tối ưu | AdamW, tốc độ học 2e-4 cho decoder và 2e-5 cho encoder |
| Lịch | Tối đa 50 epoch, batch 8, dừng sớm sau 12 epoch không cải thiện |
| Tăng cường | Lật, xoay ±25°, tỉ lệ 0,8–1,15, gamma, tương phản, **nhiễu đốm nhân**, **bóng âm**, làm mờ |
| Phần cứng | GPU T4; đạt epoch tốt nhất sau khoảng 26 phút mỗi fold |

## 5. Kết quả và lưu ý

| Mô hình (fold 0, 200 ảnh) | ADF (mm), khoảng tin cậy 95 % |
|---|---|
| DINOv2-small tinh chỉnh | 1,83 (1,60–2,07) |
| SegFormer-B2 | 1,85 (1,60–2,12) |
| U-Net tự viết (7,6 triệu tham số) | 1,93 (1,64–2,24) |
| DINOv2-small đóng băng | 2,17 (1,84–2,56) |

- Nhóm tính lại từ file dự đoán công khai: 1,76 ± 1,64 mm; theo tam cá nguyệt là 1,33 / 1,58 / 3,08 mm.
- Epoch tốt nhất được chọn trên chính fold dùng để chấm, nên kết quả có thể hơi lạc quan.
- Ba mô hình đầu có khoảng tin cậy chồng lên nhau.
- Độ tin cậy do mạng xuất ra không tương quan với sai số, nên không dùng để cảnh báo ca hỏng được.

**Độ chắc chắn:** kiến trúc đọc từ mã nguồn. Nhóm dựng lại decoder và đếm được 0,79 triệu tham số, khớp với 0,8 triệu tác giả công bố.
