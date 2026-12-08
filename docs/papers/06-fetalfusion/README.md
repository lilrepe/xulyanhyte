# FETALFusion

Mạng lai **CNN và Mamba** (mô hình không gian trạng thái), huấn luyện chung trên siêu âm bụng (HC18) và siêu âm tầng sinh môn (PSFHS). Bài này có giá trị với nhóm vì so sánh nhiều mạng trong cùng điều kiện.

| | |
|---|---|
| Bài báo | [arXiv:2610.17951](https://arxiv.org/abs/2610.17951) (bản thảo 2026, chưa bình duyệt) |
| Mã nguồn | [Ammar-ss/FETALFusion](https://github.com/Ammar-ss/FETALFusion) (Apache-2.0) |
| Số tham số | 16,8 triệu |
| Sai số HC | 2,61 mm trên 200 ảnh tách từ tập huấn luyện HC18 |
| Vai trò trong đề tài | Nguồn tham khảo để chọn kiến trúc |

## 1. Dữ liệu và cách khám phá dữ liệu

- Ghi nhận ảnh "phần lớn" là 800×540, đúng với EDA của nhóm.
- Tô kín đường viền nhãn; năm ảnh cần làm dày nét để khép kín. Tác giả kiểm tra mask test cho HC lệch tham chiếu không quá 2,5 mm.
- Đo sàn sai số: khớp ellipse trên chính mask chuẩn đã sai trung bình 1,15 mm.
- Phân tích theo cỡ đầu: 10 ảnh có HC dưới 74 mm có sai số biên lớn gấp khoảng 4 lần phần còn lại.
- Chia 70/10/20 cho từng bộ dữ liệu. Mã nguồn chia **ngẫu nhiên theo từng ảnh**, không theo mã số, nên kết quả trên HC18 có thể lạc quan.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh gốc | 1×540×800 |
| 1 | Đổi cỡ, không giữ tỉ lệ | 1×256×256 |
| 2 | Nhánh độ phân giải đầy đủ: 2 lớp conv | 32×256×256 |
| 3 | Khối đầu vào: conv bước 2 | 64×128×128 |
| 4 | Encoder 1: CNN + Mamba quét 4 hướng (16.384 token) | 64×128×128 |
| 5 | Encoder 2: CNN + Mamba quét 4 hướng (4.096 token) | 128×64×64 |
| 6 | Encoder 3: CNN + Mamba quét 1 hướng (1.024 token) | 256×32×32 |
| 7 | Encoder 4: CNN + Mamba quét 1 hướng (256 token) | 320×16×16 |
| 8 | Đáy mạng CDFR: chọn kênh theo loại siêu âm | 320×8×8 |
| 9 | Decoder 4, đầu ra phụ và 4 điểm mốc | 256×16×16 |
| 10 | Decoder 3, đầu ra phụ | 128×32×32 |
| 11 | Decoder 2 | 64×64×64 |
| 12 | Decoder 1 | 64×128×128 |
| 13 | Phóng to, ghép với nhánh ở bước 2 (96 kênh), tinh chỉnh | 64×256×256 |
| 14 | Đầu ra phân vùng | 1×256×256 |
| 15 | Đưa về cỡ gốc, ngưỡng 0,5, khớp ellipse | 1×540×800, rồi HC (mm) |

## 3. Kiến trúc

```mermaid
flowchart TD
    X["Ảnh vào<br/>1×256×256"] --> F["Nhánh độ phân giải đầy đủ<br/>32×256×256"]
    X --> S["Khối đầu vào<br/>64×128×128"] --> E1["Encoder 1 · Mamba 4 hướng<br/>64×128×128"] --> E2["Encoder 2 · Mamba 4 hướng<br/>128×64×64"] --> E3["Encoder 3 · Mamba 1 hướng<br/>256×32×32"] --> E4["Encoder 4 · Mamba 1 hướng<br/>320×16×16"] --> B["Đáy mạng CDFR<br/>320×8×8"]
    B --> D4["Decoder 4<br/>256×16×16"] --> D3["Decoder 3<br/>128×32×32"] --> D2["Decoder 2<br/>64×64×64"] --> D1["Decoder 1<br/>64×128×128"] --> R["Ghép và tinh chỉnh<br/>64×256×256"] --> O["Mask<br/>1×256×256"]
    E4 -. DPAF .-> D4
    E3 -. DPAF .-> D3
    E2 -. DPAF .-> D2
    E1 -. DPAF .-> D1
    F --> R
    D4 -.-> L["4 điểm mốc và mask phụ<br/>chỉ dùng khi huấn luyện"]
    D3 -.-> L
```

- **Khối encoder:** một nhánh CNN bắt chi tiết cục bộ, một nhánh Mamba nhìn toàn ảnh, cộng hai kết quả.
- **DPAF:** ghép đặc trưng encoder và decoder, sau đó nhân với trọng số theo kênh và theo vị trí.
- **CDFR:** mỗi loại siêu âm có một bộ trọng số kênh. Khi suy luận, mạng lấy trung bình nên không cần biết loại ảnh.

## 4. Huấn luyện

| Mục | Giá trị |
|---|---|
| Hàm mất mát | 0,5 × focal + 0,5 × Dice, cộng hai mask phụ (hệ số 0,4 và 0,2) và điểm mốc (0,05) |
| Tối ưu | AdamW, tốc độ học 1e-4, 5 epoch khởi động rồi giảm theo cosine |
| Lịch | Tối đa 50 epoch, dừng sớm sau 12 epoch, batch 16, GPU T4 |
| Tăng cường | Lật, xoay ±20°, biến dạng đàn hồi, độ sáng, tương phản, làm mờ, độ nét |

## 5. Kết quả và lưu ý

| Mô hình | Sai số HC trên 200 ảnh HC18 (mm) |
|---|---:|
| U-Net ResNet-34, ImageNet | **2,35** |
| FETALFusion | 2,61 |
| U-Mamba | 2,90 |

- **U-Net có trọng số ImageNet tốt hơn mô hình đề xuất của chính tác giả,** với độ trễ khoảng một phần sáu. Tác giả cũng kết luận rằng với lượng dữ liệu này, encoder tốt quan trọng hơn nhánh Mamba.
- Bỏ nhánh Mamba không làm giảm Dice và rút thời gian huấn luyện từ 172 xuống 58 phút.

**Độ chắc chắn:** đọc từ mã nguồn và bản thảo bài báo.
