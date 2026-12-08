# SAMUS và AutoSAMUS

SAMUS điều chỉnh **SAM** cho siêu âm bằng cách thêm một nhánh CNN và các khối adapter nhỏ, giữ nguyên phần lớn trọng số gốc. **AutoSAMUS** tự sinh gợi ý nên chạy hoàn toàn tự động.

| | |
|---|---|
| Bài báo | [arXiv:2309.06824](https://arxiv.org/abs/2309.06824) |
| Mã nguồn và trọng số | [xianlin7/SAMUS](https://github.com/xianlin7/SAMUS) (MIT) |
| Sai số HC | Không công bố |
| Vai trò trong đề tài | Dự phòng. Chưa học trên HC18 nên không bị rò rỉ |

## 1. Dữ liệu và cách khám phá dữ liệu

- Bộ US30K gồm khoảng 30.000 ảnh và 69.000 mask từ bảy nguồn: TN3K, DDTI, TG3K (tuyến giáp), BUSI, UDIAT (vú), CAMUS, HMC-QU (tim). **Không có ảnh thai nhi.**
- Một số bộ (DDTI, UDIAT, HMC-QU) không dùng để huấn luyện mà để đo khả năng tổng quát hóa.
- Tác giả ghi rõ không dùng tiền xử lý đặc biệt, và không trình bày phân tích phân bố dữ liệu.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh HC18 gốc | 1×540×800 |
| 1 | Đổi cỡ, lặp 3 kênh | 3×256×256 |
| 2 | Nhánh ViT: cắt ô 8×8 | 1.024 token (lưới 32×32), 768 chiều |
| 3 | Nhánh CNN: 3 lần giảm cỡ | 768×32×32 |
| 4 | 12 lớp Transformer. Ở lớp 3, 6, 9, 12 hai nhánh trao đổi qua chú ý chéo | 768×32×32 cho mỗi nhánh |
| 5 | Cộng hai nhánh (nhánh CNN nhân 0,5), cổ tích chập | 256×32×32 |
| 6 | Gợi ý: điểm do người dùng (SAMUS) hoặc tự sinh (AutoSAMUS) | token 256 chiều |
| 7 | Giải mã mask của SAM (đóng băng) | mask thô 128×128 |
| 8 | Phóng to về cỡ gốc | 1×540×800 |

## 3. Kiến trúc

```mermaid
flowchart TD
    I["Ảnh vào<br/>3×256×256"] --> T["Nhánh ViT<br/>1.024 token × 768"]
    I --> C["Nhánh CNN<br/>768×32×32"]
    T --> B["12 lớp Transformer<br/>có adapter"]
    C -- "chú ý chéo ở lớp 3, 6, 9, 12" --> B
    B --> S["Cộng hai nhánh<br/>768×32×32"]
    C --> S --> N["Cổ tích chập<br/>256×32×32"]
    U["SAMUS: điểm do người dùng"] --> Q["Token gợi ý<br/>256 chiều"]
    N -- "AutoSAMUS: tự sinh gợi ý" --> Q
    N & Q --> D["Giải mã mask<br/>đóng băng từ SAM"] --> M["Mask thô<br/>128×128"] --> O["Mask cỡ gốc"]
```

- **Nhánh CNN** bù cho điểm yếu của ViT ở chi tiết cục bộ, ví dụ viền mờ trong siêu âm.
- **Adapter** là các lớp nhỏ chèn vào ViT. Chỉ adapter, nhánh CNN và một số tham số vị trí được huấn luyện.
- Đầu vào 256×256 thay vì 1024×1024 như SAM giúp chạy được trên một GPU 24 GB.

## 4. Huấn luyện

| Mục | Giá trị mặc định trong mã nguồn |
|---|---|
| Khởi tạo | SAM ViT-B; encoder gốc, mã hóa gợi ý và giải mã mask đều đóng băng |
| Tối ưu | Adam, tốc độ học 5e-4 (0,0005) |
| Batch | 8 |
| Tăng cường | Xoay và đổi tỉ lệ, xác suất mỗi loại 50 % |

## 5. Lưu ý khi dùng cho HC18

- Nên dùng **AutoSAMUS**. Nếu dùng SAMUS với điểm lấy từ nhãn, so sánh với mô hình tự động sẽ không công bằng.
- Cần tinh chỉnh trên HC18 vì mô hình chưa từng thấy ảnh thai nhi.
- Mask thô chỉ 128×128. Cách khớp ellipse qua pixel biên sẽ sai nhiều ở cỡ này (trung bình 2,1 mm trên mask hoàn hảo, theo EDA của nhóm), nên cần phóng xác suất về cỡ gốc trước khi khớp.

**Độ chắc chắn:** đọc từ mã nguồn và bài báo. Nhóm chưa chạy mô hình.
