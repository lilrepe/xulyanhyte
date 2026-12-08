# Efficient-UNet-scSE

U-Net với encoder **EfficientNet**, khối chú ý **scSE** và hàm mất mát **IoU**, do nhóm Kỹ thuật Y sinh, SEEE, HUST đề xuất. Bài toán là phân vùng khớp mu và đầu thai trên siêu âm tầng sinh môn, khác với HC18.

| | |
|---|---|
| Bài báo | Luu D. L. và cs., *Pubic symphysis-fetal head segmentation in Ultrasound Images with Deep Neural Networks* (bản PDF giảng viên cung cấp) |
| Mã nguồn | Không công bố. Có thể dựng lại bằng segmentation_models.pytorch |
| Kết quả | Dice 0,96 (khớp mu và đầu), 0,97 (chỉ đầu) trên JNU-IFM. Không đo HC |
| Vai trò trong đề tài | Ứng viên để chạy lại trên HC18 làm một mốc so sánh |

## 1. Dữ liệu và cách khám phá dữ liệu

- JNU-IFM bản rút gọn: 6.224 khung hình từ 78 video của 51 bệnh nhân, cỡ 1295×1026 pixel (rộng × cao).
- Nhãn có ba giá trị: nền (0), khớp mu (7), đầu thai (8), được đổi thành 0, 1, 2.
- File kèm theo ghi mỗi khung hình có khớp mu, có đầu, có cả hai hay không có gì.
- Chia 90/10 thành 5.601 ảnh huấn luyện và 623 ảnh test, rồi tách tiếp 561 ảnh validation. Bài không nêu việc chia theo bệnh nhân hay video.
- Bài không có phần phân tích phân bố dữ liệu.

## 2. Dữ liệu qua từng bước

Bài không nêu phiên bản EfficientNet. Số kênh encoder dưới đây là **ví dụ với EfficientNet-B0**, số kênh decoder là mặc định của thư viện. Kích thước không gian thì không phụ thuộc phiên bản.

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Khung hình gốc | 1×1026×1295 |
| 1 | Cắt giữa | 1×1024×1024 |
| 2 | Đổi cỡ bằng nội suy lân cận gần nhất | 1×128×128 |
| 3 | Encoder khối 1 | 32×64×64 |
| 4 | Encoder khối 2 | 24×32×32 |
| 5 | Encoder khối 3 | 40×16×16 |
| 6 | Encoder khối 4 | 112×8×8 |
| 7 | Encoder khối 5 | 320×4×4 |
| 8 | Decoder khối 1, có scSE | 256×8×8 |
| 9 | Decoder khối 2, có scSE | 128×16×16 |
| 10 | Decoder khối 3, có scSE | 64×32×32 |
| 11 | Decoder khối 4, có scSE | 32×64×64 |
| 12 | Phóng về cỡ đầu vào, phân loại pixel | 3×128×128 (nền, khớp mu, đầu) |

## 3. Kiến trúc

```mermaid
flowchart TD
    I["Khung hình<br/>1×1026×1295"] --> C["Cắt giữa, đổi cỡ<br/>1×128×128"]
    C --> E1["Encoder 1<br/>32×64×64"] --> E2["Encoder 2<br/>24×32×32"] --> E3["Encoder 3<br/>40×16×16"] --> E4["Encoder 4<br/>112×8×8"] --> E5["Encoder 5<br/>320×4×4"]
    E5 --> A1{{"scSE"}} --> D1["Decoder 1<br/>256×8×8"] --> A2{{"scSE"}} --> D2["Decoder 2<br/>128×16×16"] --> A3{{"scSE"}} --> D3["Decoder 3<br/>64×32×32"] --> A4{{"scSE"}} --> D4["Decoder 4<br/>32×64×64"] --> O["Mask 3 lớp<br/>3×128×128"]
    E4 -. nối tắt .-> A1
    E3 -. nối tắt .-> A2
    E2 -. nối tắt .-> A3
    E1 -. nối tắt .-> A4
```

Bên trong khối scSE:

```mermaid
flowchart LR
    U["Đặc trưng U<br/>C×H×W"] --> S["Conv 1×1 và sigmoid<br/>1×H×W"]
    U --> P["Pooling toàn cục<br/>C×1×1"] --> K["Conv 1×1 và sigmoid<br/>C×1×1"]
    S & K --> M["Lấy giá trị lớn nhất<br/>từng phần tử"] --> X(("×"))
    U --> X --> R["Đầu ra<br/>C×H×W"]
```

Nhánh trên cho biết *vị trí nào* quan trọng, nhánh dưới cho biết *kênh nào* quan trọng. Bài mô tả phép gộp là lấy giá trị lớn nhất; bản cài trong segmentation_models.pytorch lại cộng hai nhánh.

## 4. Huấn luyện

| Mục | Giá trị |
|---|---|
| Hàm mất mát | So sánh 6 loại; IoU tốt nhất (IoU 0,91 so với 0,85–0,88) |
| Backbone | ResNet, EfficientNet, VGG; IoU lần lượt 0,91 / 0,92 / 0,92 |
| Attention | Có scSE: IoU 0,93; không có: 0,92 |
| Tối ưu | SGD, tốc độ học 0,05, batch 16, 100 epoch |
| Tăng cường | Lật ngang, xoay ±20°, xóa ngẫu nhiên một vùng |

## 5. Khi chuyển sang HC18

| Mục | Cần điều chỉnh | Lý do |
|---|---|---|
| Cắt giữa thành hình vuông | Bỏ, thay bằng đổi cỡ giữ tỉ lệ | Cắt 540×540 làm mất một phần đầu ở 412 trong 999 ảnh HC18 |
| Đầu vào 128×128 | Tăng lên 512×352 hoặc thử cả hai | HC cần vị trí viền chính xác |
| Số lớp | 1 (đầu thai) thay vì 3 | HC18 không có nhãn khớp mu |
| Độ đo | Thêm sai số HC (mm) | Dice cao vẫn có thể đi kèm sai số vài mm |
| Chia dữ liệu | Theo mã số ảnh | Tránh ảnh cùng lần khám nằm ở hai tập |

Cấu hình tương ứng trong thư viện: `smp.Unet("efficientnet-b4", decoder_attention_type="scse", classes=1)` với `smp.losses.JaccardLoss`. EfficientNet-B4 cũng là encoder của hai bài nộp hạng 4 và 5 trên HC18.

**Độ chắc chắn:** quy trình và siêu tham số lấy từ bài báo; số kênh là ví dụ như đã ghi ở mục 2.
