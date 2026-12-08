# van den Heuvel 2018: baseline gốc của HC18

Phương pháp **không dùng học sâu** của chính nhóm tạo ra bộ dữ liệu. Nó tìm xương sọ bằng Random Forest, sau đó dò đường viền bằng quy hoạch động và khớp ellipse.

| | |
|---|---|
| Bài báo | [PLoS ONE 13(8): e0200412](https://doi.org/10.1371/journal.pone.0200412) |
| Mã nguồn | Không công bố |
| Sai số HC trên test chính thức | **2,8 ± 3,3 mm** (System C) |
| Vai trò trong đề tài | Baseline cần vượt; là khung của pipeline cổ điển trong `src/hc18` |

## 1. Dữ liệu và cách khám phá dữ liệu

- 1.334 ảnh của 551 thai phụ, chia ngẫu nhiên 75/25 thành 999 ảnh huấn luyện và 335 ảnh test. Ảnh của cùng một lần khám luôn nằm cùng một tập.
- Tác giả vẽ phân bố HC theo tuổi thai và so với đường cong tăng trưởng chuẩn. Hai tập được cân bằng theo tuổi thai.
- Quan sát quan trọng nhất: **ở tam cá nguyệt 1, xương sọ chưa hiện thành vệt sáng**. Vì vậy họ thử ba hệ thống: A (một pipeline chung), B (hai pipeline), C (mỗi tam cá nguyệt một pipeline).
- Siêu tham số được chọn bằng kiểm định chéo 3 fold trong tập huấn luyện.

**Đối chiếu với EDA của nhóm:** bài báo ghi mọi ảnh 800×540 và pixel 0,052–0,326 mm. Nhóm đo được 32 ảnh khác cỡ và pixel 0,049–0,393 mm.

## 2. Dữ liệu qua từng bước

Kích thước ghi theo thứ tự kênh × cao × rộng. System C chạy ba pipeline song song trên cùng một ảnh.

| Bước | Phép xử lý | Kích thước đầu ra |
|---|---|---|
| 0 | Ảnh xám và kích thước pixel (mm) | 1×540×800 |
| 1 | 12 loại đặc trưng Haar, cửa sổ tính theo mm | (12 × số thang)×540×800: 36, 12 và 24 kênh cho pipeline 1, 2, 3 |
| 2 | Random Forest 10 cây, phân loại từng pixel | 1×540×800 (xác suất là xương sọ) |
| 3 | Biến đổi Hough tìm tâm đầu | 2 số (x, y) |
| 4 | Đổi sang tọa độ cực quanh tâm, 270 góc | 270 × số mẫu bán kính (bước 0,2 / 0,3 / 0,5 mm) |
| 5 | Quy hoạch động lần 1 trên bản đồ xác suất | 270 bán kính (đường giữa xương) |
| 6 | Quy hoạch động lần 2 trên đạo hàm ảnh, trong ±2 mm | 270 bán kính (mép ngoài xương) |
| 7 | Giữ các điểm có xác suất cao nhất, khớp ellipse | 5 số (tâm, hai bán trục, góc) |
| 8 | Chọn pipeline có trung vị xác suất cao nhất trên đường viền | 1 ellipse, rồi HC (mm) |

Số kênh ở bước 1 do nhóm tính từ 12 loại đặc trưng nhân với số thang trong Bảng 3 của bài báo.

## 3. Kiến trúc

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TD
    I["Ảnh siêu âm<br/>1×540×800"] --> P1 & P2 & P3
    subgraph P1["Pipeline tam cá nguyệt 1"]
        A1["Haar: 2,5 · 0,5 · 11 mm<br/>36 kênh"] --> R1["Random Forest<br/>10 cây"] --> H1["Hough<br/>bán kính 5–18 mm"] --> D1["Quy hoạch động × 2<br/>270 góc"] --> E1["Ellipse 1"]
    end
    subgraph P2["Pipeline tam cá nguyệt 2"]
        A2["Haar: 7 mm<br/>12 kênh"] --> R2["Random Forest<br/>10 cây"] --> H2["Hough<br/>bán kính 12–50 mm"] --> D2["Quy hoạch động × 2<br/>270 góc"] --> E2["Ellipse 2"]
    end
    subgraph P3["Pipeline tam cá nguyệt 3"]
        A3["Haar: 9 · 12 mm<br/>24 kênh"] --> R3["Random Forest<br/>10 cây"] --> H3["Hough<br/>bán kính 34–61 mm"] --> D3["Quy hoạch động × 2<br/>270 góc"] --> E3["Ellipse 3"]
    end
    E1 & E2 & E3 --> S["Chọn ellipse có trung vị<br/>xác suất cao nhất"] --> O["HC (mm)"]
```

## 4. Huấn luyện

- Mẫu dương là pixel trên đường viền của chuyên gia. Mẫu âm lấy ngẫu nhiên với cùng số lượng, cách đường viền tối thiểu 0,1–0,2 mm.
- Tăng cường dữ liệu bằng lật ngang.
- Đặc trưng Haar tính theo mm để không phụ thuộc mức phóng to của từng ảnh.

## 5. Kết quả và lưu ý

| Tam cá nguyệt | ADF (mm) | Dice (%) | Người đo thứ hai, ADF (mm) |
|---|---:|---:|---:|
| 1 | 3,1 ± 5,2 | 94,4 | 1,8 |
| 2 | 2,4 ± 2,4 | 97,6 | 3,7 |
| 3 | 4,8 ± 3,4 | 97,2 | 5,4 |

- Tác giả nhận thấy Random Forest chỉ tìm được **đường giữa** xương, trong khi quy trình đo yêu cầu **mép ngoài**. Đó là lý do có quy hoạch động lần 2. EDA của nhóm đo được khoảng lệch này: vệt sáng nằm trong nhãn 0,7–1,1 mm.
- Pipeline trong `src/hc18` dùng cùng ý tưởng nhưng chưa có đặc trưng Haar, quy hoạch động lần 2 và cơ chế ba pipeline.

**Độ chắc chắn:** mọi thông số lấy từ toàn văn bài báo (mục Materials and methods, Bảng 1–3).
