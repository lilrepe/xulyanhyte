# UltraSam

**SAM ViT-B** được tinh chỉnh toàn bộ trên 43 bộ dữ liệu siêu âm công khai. Mô hình nhận điểm hoặc khung gợi ý.

| | |
|---|---|
| Bài báo | [arXiv:2411.16222](https://arxiv.org/abs/2411.16222) |
| Mã nguồn và trọng số | [CAMMA-public/UltraSam](https://github.com/CAMMA-public/UltraSam) (CC BY-NC-SA 4.0) |
| Số tham số | Encoder ảnh 89,7 triệu |
| Sai số HC | Không công bố |
| Vai trò trong đề tài | Loại. **Đã học trên cả 999 ảnh có nhãn của HC18** (trừ phần nhỏ dành cho validation) |

## 1. Dữ liệu và cách khám phá dữ liệu

- Bộ US-43d gồm 282.321 cặp ảnh và mask từ 43 nguồn. Bảng 1 của bài liệt kê HC18 với 999 ảnh, 999 mask.
- Mỗi bộ huấn luyện giữ lại 5 % để validation, phần còn lại dùng để học.
- Nhãn được gộp thành một lớp "vật thể" duy nhất; file huấn luyện có tên cho thấy các vật thể quá nhỏ đã bị lọc.
- Tập test là ba bộ khác (vú, buồng trứng, đường tiêu hóa), không có HC18.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh HC18 gốc | 1×540×800 |
| 1 | Đổi cỡ giữ tỉ lệ, lặp 3 kênh | 3×691×1024 |
| 2 | Chuẩn hóa, đệm thành hình vuông | 3×1024×1024 |
| 3 | Cắt ô 16×16 | 4.096 token (lưới 64×64), 768 chiều |
| 4 | 12 lớp Transformer (8 lớp cửa sổ 14×14, 4 lớp toàn cục) | 768×64×64 |
| 5 | Cổ tích chập | 256×64×64 |
| 6 | Mã hóa gợi ý | vài token 256 chiều |
| 7 | Giải mã mask, 2 lớp attention hai chiều | mask thô 256×256 |
| 8 | Phóng to, bỏ phần đệm, về cỡ gốc | 1×540×800 |

## 3. Kiến trúc

```mermaid
flowchart TD
    I["Ảnh gốc<br/>1×540×800"] --> R["Đổi cỡ và đệm<br/>3×1024×1024"] --> P["Cắt ô 16×16<br/>4.096 token × 768"] --> V["ViT-B, 12 lớp<br/>768×64×64"] --> N["Cổ tích chập<br/>256×64×64"]
    G["Điểm hoặc khung gợi ý"] --> PE["Mã hóa gợi ý<br/>token 256 chiều"]
    N & PE --> D["Giải mã mask<br/>2 lớp attention hai chiều"] --> M["Mask thô<br/>256×256"] --> O["Mask cỡ gốc<br/>1×540×800"]
    M -. "dùng lại làm gợi ý để tinh chỉnh" .-> PE
```

## 4. Huấn luyện

| Mục | Giá trị trong cấu hình |
|---|---|
| Khởi tạo | Trọng số SAM ViT-B |
| Tối ưu | AdamW, tốc độ học 1e-4 |
| Lịch | 30.000 bước, batch 8, giảm tốc độ học ở bước 20.000 và 28.888 |
| Gợi ý | Điểm hoặc khung, xác suất mỗi loại 50 % |
| Tăng cường | Lật ngẫu nhiên |

## 5. Lưu ý

- Chấm UltraSam trên 5 fold của HC18 sẽ cho điểm cao giả tạo vì mô hình đã thấy các ảnh đó.
- Về lý thuyết vẫn dùng được trên 335 ảnh test chính thức. Khi đó cần tự sinh gợi ý, không lấy từ nhãn.
- Encoder có thể dùng làm điểm khởi đầu cho mạng khác, nhưng vấn đề rò rỉ trên 5 fold vẫn còn.

**Độ chắc chắn:** cấu hình đọc từ mã nguồn. Bài không nêu riêng số ảnh HC18 dùng để học; "95 %" là quy tắc chung của bài.
