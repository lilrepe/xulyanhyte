# U-Net với encoder ResNet-34: nền của mô hình đề xuất

Mạng phân vùng chuẩn: encoder ResNet-34 học trước trên ImageNet, decoder U-Net nối tắt ở bốn mức. Nhóm đề xuất dùng mạng này để tìm vùng đầu, sau đó đo HC bằng bước hình học riêng.

| | |
|---|---|
| Mã nguồn | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT) |
| Bài gốc | [U-Net](https://arxiv.org/abs/1505.04597), [ResNet](https://arxiv.org/abs/1512.03385) |
| Số tham số | 24,4 triệu |
| Sai số HC đã công bố | 2,35 mm trên 200 ảnh tách từ tập huấn luyện, đầu vào 256×256 ([FETALFusion](../06-fetalfusion/README.md)) |
| Vai trò trong đề tài | Nền của mô hình đề xuất. Đã cài trong `src/hc18/dl` (cùng kiến trúc, viết trên torchvision). **Chưa có kết quả 5 fold trên GPU** |

## 1. Dữ liệu và cách khám phá dữ liệu

Đây là một thư viện, không phải một nghiên cứu trên HC18, nên không có EDA riêng. Các lựa chọn dưới đây dựa trên [EDA của nhóm](../../BAO_CAO_EDA_MO_HINH.html):

| Quan sát | Lựa chọn |
|---|---|
| Nhãn bám mép ngoài, vệt sáng của xương nằm trong nhãn 0,7–1,1 mm | Phân vùng cả vùng đầu thay vì dò cạnh sáng |
| 32 ảnh không phải 800×540 | Đổi cỡ giữ tỉ lệ rồi đệm |
| 70 % ảnh thuộc tam cá nguyệt 2 | Lấy mẫu cân bằng theo cỡ đầu |
| Xương hay mất ở hai bên | Tăng cường bằng bóng âm giả lập |

## 2. Dữ liệu qua từng bước

Kích thước ghi theo thứ tự kênh × cao × rộng. Nhóm đã dựng lại mạng bằng PyTorch để đo các kích thước này; tổng số tham số đo được là 24,44 triệu, khớp với số đã công bố.

| Bước | Phép xử lý | Đề xuất (512×352) | FETALFusion dùng (256×256) |
|---|---|---|---|
| 0 | Ảnh gốc | 1×540×800 | 1×540×800 |
| 1 | Đổi cỡ | 1×346×512, đệm thành 1×352×512 | 1×256×256, không giữ tỉ lệ |
| 2 | Chuẩn hóa | 3×352×512 (lặp kênh) | 1×256×256 |
| 3 | Encoder 1: conv 7×7, bước 2 | 64×176×256 | 64×128×128 |
| 4 | Encoder 2: pooling, 3 khối dư | 64×88×128 | 64×64×64 |
| 5 | Encoder 3: 4 khối dư | 128×44×64 | 128×32×32 |
| 6 | Encoder 4: 6 khối dư | 256×22×32 | 256×16×16 |
| 7 | Encoder 5: 3 khối dư | 512×11×16 | 512×8×8 |
| 8 | Decoder 1: phóng ×2, nối với encoder 4 (768 kênh) | 256×22×32 | 256×16×16 |
| 9 | Decoder 2: nối với encoder 3 (384 kênh) | 128×44×64 | 128×32×32 |
| 10 | Decoder 3: nối với encoder 2 (192 kênh) | 64×88×128 | 64×64×64 |
| 11 | Decoder 4: nối với encoder 1 (128 kênh) | 32×176×256 | 32×128×128 |
| 12 | Decoder 5: không có nối tắt | 16×352×512 | 16×256×256 |
| 13 | Đầu ra: conv 3×3, sigmoid | 1×352×512 | 1×256×256 |
| 14 | Bỏ phần đệm, phóng về cỡ gốc | 1×540×800 | 1×540×800 |
| 15 | Khớp ellipse, tính HC | 5 số, rồi 1 số (mm) | 5 số, rồi 1 số (mm) |

## 3. Kiến trúc

```mermaid
flowchart TD
    X["Ảnh vào<br/>3×352×512"] --> E1["Encoder 1<br/>64×176×256"] --> E2["Encoder 2<br/>64×88×128"] --> E3["Encoder 3<br/>128×44×64"] --> E4["Encoder 4<br/>256×22×32"] --> E5["Encoder 5<br/>512×11×16"]
    E5 --> D1["Decoder 1<br/>256×22×32"] --> D2["Decoder 2<br/>128×44×64"] --> D3["Decoder 3<br/>64×88×128"] --> D4["Decoder 4<br/>32×176×256"] --> D5["Decoder 5<br/>16×352×512"]
    E4 -. nối tắt .-> D1
    E3 -. nối tắt .-> D2
    E2 -. nối tắt .-> D3
    E1 -. nối tắt .-> D4
    D5 --> H["Conv 3×3 và sigmoid<br/>1×352×512"] --> U["Phóng về cỡ gốc<br/>1×540×800"] --> G["Khớp ellipse dưới pixel<br/>và kiểm tra hình học"] --> O["HC (mm) và cờ tin cậy"]
```

## 4. Huấn luyện (kế hoạch)

- Hàm mất mát: BCE + Dice.
- Chia 5 fold theo mã số ảnh; chọn epoch trên một phần tách ra từ 4 fold huấn luyện.
- Tăng cường: lật, xoay, tỉ lệ, độ sáng, nhiễu đốm, bóng âm.

## 5. Lưu ý

- Bằng chứng cho ResNet-34 còn yếu: số 2,35 mm đến từ một lần chạy, và mã nguồn của bài đó chia dữ liệu theo từng ảnh.
- Hai bài nộp hạng 4 và 5 trên [bảng xếp hạng](../papers.md) dùng EfficientNet-B4/B5. Đổi encoder trong thư viện này chỉ cần đổi một tham số. Với EfficientNet-B4 và cùng đầu vào, năm mức encoder là 48×176×256, 32×88×128, 56×44×64, 160×22×32 và 448×11×16.
- Cỡ 512×352 cũng là giả thuyết cần kiểm tra.

**Độ chắc chắn:** kích thước cột 512×352 do nhóm đo; cột 256×256 suy ra từ cùng kiến trúc với đầu vào mà FETALFusion công bố.
