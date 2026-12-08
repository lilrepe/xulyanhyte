# FetalCLIP

Foundation model **ảnh và văn bản** dành riêng cho siêu âm thai, học theo kiểu CLIP. Để phân vùng, encoder ảnh được đóng băng và chỉ huấn luyện một decoder nhẹ kiểu UNETR.

| | |
|---|---|
| Bài báo | [arXiv:2502.14807](https://arxiv.org/abs/2502.14807) |
| Mã nguồn | [BioMedIA-MBZUAI/FetalCLIP](https://github.com/BioMedIA-MBZUAI/FetalCLIP); trọng số trên [Hugging Face](https://huggingface.co/numansaeed/fetalclip-model) (CC BY-NC 4.0) |
| Số tham số | Decoder 1,59 triệu; encoder ViT-L đóng băng |
| Kết quả trên HC18 | Dice 97,92 %. Không báo sai số HC (mm) |
| Vai trò trong đề tài | Dự phòng |

## 1. Dữ liệu và cách khám phá dữ liệu

- **Học trước** trên 210.035 ảnh: 207.943 ảnh từ một bệnh viện ở Abu Dhabi và 2.092 cặp ảnh–chú thích từ sách. Theo mô tả này, **HC18 không nằm trong dữ liệu học trước**.
- Tác giả phân tích tuổi thai của dữ liệu: trung bình 148 ± 16 ngày, một nửa số ảnh ở tuần 20–21. Họ cho rằng vì vậy mô hình ước lượng tuổi thai kém hơn ở đầu và cuối thai kỳ.
- **HC18 được dùng hai lần để đánh giá:** ước lượng tuổi thai không cần huấn luyện, và phân vùng đầu.
- Với phân vùng, 999 ảnh có nhãn được chia theo mã số. Nhóm kiểm tra file chia công khai và thấy **18 mã số xuất hiện ở cả danh sách test lẫn danh sách huấn luyện hoặc validation**. Bảng trong bài cũng ghi 826 + 198 ảnh, nhiều hơn 999. Kết quả Dice vì vậy có thể hơi lạc quan.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh gốc | 1×540×800 |
| 1 | Đệm thành hình vuông, đổi cỡ, 3 kênh | 3×224×224 |
| 2 | Cắt ô 14×14 | 256 token (lưới 16×16), 1024 chiều |
| 3 | ViT-L 24 lớp, lấy đầu ra lớp 6, 8, 12, 24 | 4 bản đồ 1024×16×16 |
| 4 | Nội suy để khớp decoder | 4 bản đồ 1024×14×14 |
| 5 | Phóng lớp 24; phóng lớp 12; ghép | 256×28×28 mỗi bản đồ, ghép thành 512×28×28 |
| 6 | Khối decoder 1 | 128×56×56 |
| 7 | Ghép với lớp 8 (phóng ×4), khối decoder 2 | 64×112×112 |
| 8 | Ghép với lớp 6 (phóng ×8), khối decoder 3 | 32×224×224 |
| 9 | Ghép với ảnh vào (qua 2 khối conv), lớp cuối | 1×224×224 |

## 3. Kiến trúc

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TD
    I["Ảnh vào<br/>3×224×224"] --> P["Cắt ô 14×14<br/>256 token × 1024"]
    subgraph V["Encoder ViT-L, đóng băng"]
        P --> L6["Lớp 1–6"] --> L8["Lớp 7–8"] --> L12["Lớp 9–12"] --> L24["Lớp 13–24"]
    end
    L24 -- "phóng ×2" --> C1["Ghép<br/>512×28×28"]
    L12 -- "phóng ×2" --> C1
    C1 --> D1["Decoder 1<br/>128×56×56"] --> C2["Ghép<br/>256×56×56"]
    L8 -- "phóng ×4" --> C2
    C2 --> D2["Decoder 2<br/>64×112×112"] --> C3["Ghép<br/>128×112×112"]
    L6 -- "phóng ×8" --> C3
    C3 --> D3["Decoder 3<br/>32×224×224"] --> C4["Ghép<br/>64×224×224"]
    I -- "2 khối conv" --> C4
    C4 --> O["Mask<br/>1×224×224"]
```

Decoder dùng tích chập tách theo chiều sâu nên rất nhẹ. Đặc trưng của encoder được tính trước một lần và lưu lại, vì encoder không thay đổi khi huấn luyện.

## 4. Huấn luyện decoder

| Mục | Giá trị |
|---|---|
| Hàm mất mát | Dice |
| Tối ưu | AdamW, tốc độ học 3e-4, weight decay 0,01 |
| Lịch | 100 epoch, batch 8, chọn epoch theo loss validation |
| Lặp lại | 5 fold × 5 lần chạy |
| Tăng cường | 5 phiên bản tạo sẵn cho mỗi ảnh |

## 5. Kết quả và lưu ý

| Encoder (decoder giống nhau) | Dice trên HC18 (%) |
|---|---:|
| CLIP (ảnh tự nhiên) | 97,70 |
| BiomedCLIP | 97,73 |
| UniMed-CLIP | 97,84 |
| FetalCLIP | **97,92** |

- Chênh lệch giữa encoder chuyên siêu âm thai và CLIP thông thường chỉ 0,22 điểm Dice. Trên HC18, lợi ích của học trước chuyên biệt là nhỏ.
- Đầu vào 224×224 khá thô. Sai số HC tính bằng mm chưa ai công bố, nhóm phải tự đo nếu dùng.
- Dice ở đây được tính trên mask 224×224, không phải cỡ gốc.

**Độ chắc chắn:** đọc từ mã nguồn, file cấu hình và bài báo. Nhóm chưa chạy mô hình.
