# DAG V-Net

V-Net 2D có **cổng chú ý** (attention gate) ở các đường nối tắt và **giám sát sâu** (deep supervision) ở bốn mức decoder. Mô hình được thiết kế riêng cho HC18.

| | |
|---|---|
| Bài báo | [Zeng Y. và cs., J Digit Imaging 2021](https://doi.org/10.1007/s10278-020-00410-5) |
| Mã nguồn | [xiaojinmao-code/DAG-V-Net](https://github.com/xiaojinmao-code/DAG-V-Net) (TensorFlow 1, không ghi giấy phép, không kèm trọng số) |
| Sai số HC trên test chính thức | **1,77 ± 1,69 mm**, xác nhận trên bảng xếp hạng |
| Vai trò trong đề tài | Chỉ trích số. Không chép mã vì không có giấy phép |

## 1. Dữ liệu và cách khám phá dữ liệu

- Mã nguồn không có phần EDA.
- Nhãn được đổi từ đường viền sang mask bằng cách gán nhãn thành phần liên thông. Đoạn mã yêu cầu nền có đúng hai vùng (trong và ngoài đầu). Theo suy luận của nhóm, nó sẽ dừng ở ảnh có đường viền không khép kín; EDA của nhóm đếm được 4 ảnh có đầu vượt khung.
- Mỗi ảnh được nhân lên khoảng 30 phiên bản trước khi huấn luyện.

## 2. Dữ liệu qua từng bước

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh gốc | 1×540×800 |
| 1 | Đổi cỡ, chia 255 | 1×512×768 |
| 2 | Tầng 1 | 16×512×768 |
| 3 | Tầng 2 (conv bước 2) | 32×256×384 |
| 4 | Tầng 3 | 64×128×192 |
| 5 | Tầng 4 | 128×64×96 |
| 6 | Tầng 5 | 256×32×48 |
| 7 | Đáy mạng, tầng 6 | 512×16×24 |
| 8 | Decoder 1, đầu ra phụ 1 | 256×32×48 → mask 1×512×768 |
| 9 | Decoder 2, đầu ra phụ 2 | 128×64×96 → mask 1×512×768 |
| 10 | Decoder 3, đầu ra phụ 3 | 64×128×192 → mask 1×512×768 |
| 11 | Decoder 4, đầu ra phụ 4 | 32×256×384 → mask 1×512×768 |
| 12 | Decoder 5, đầu ra chính | 16×512×768 → mask 1×512×768 |
| 13 | Đổi về cỡ gốc | 1×540×800 |
| 14 | Mở hình thái học, Canny, tìm đường viền, khớp ellipse | 5 số, rồi HC (mm) |

## 3. Kiến trúc

```mermaid
flowchart TD
    X["Ảnh vào<br/>1×512×768"] --> E1["Tầng 1<br/>16×512×768"] --> E2["Tầng 2<br/>32×256×384"] --> E3["Tầng 3<br/>64×128×192"] --> E4["Tầng 4<br/>128×64×96"] --> E5["Tầng 5<br/>256×32×48"] --> E6["Đáy mạng<br/>512×16×24"]
    E6 --> D1["Decoder 1<br/>256×32×48"] --> D2["Decoder 2<br/>128×64×96"] --> D3["Decoder 3<br/>64×128×192"] --> D4["Decoder 4<br/>32×256×384"] --> D5["Decoder 5<br/>16×512×768"]
    E5 --> A1{{"Cổng chú ý 1"}} --> D1
    E4 --> A2{{"Cổng chú ý 2"}} --> D2
    E3 --> A3{{"Cổng chú ý 3"}} --> D3
    E2 --> A4{{"Cổng chú ý 4"}} --> D4
    E1 --> A5{{"Cổng chú ý 5"}} --> D5
    D1 & D2 & D3 & D4 -. "phóng về 512×768" .-> S["4 mask phụ<br/>chỉ dùng khi huấn luyện"]
    D5 --> M["Mask chính<br/>1×512×768"] --> G["Hậu xử lý và khớp ellipse"] --> O["HC (mm)"]
```

**Cổng chú ý** nhận đặc trưng của encoder và tín hiệu từ tầng sâu hơn, tạo ra một bản đồ trọng số từ 0 đến 1 rồi nhân vào đặc trưng encoder. Nhờ đó, vùng nền ít ảnh hưởng đến decoder hơn. Mỗi tầng còn có kết nối dư kiểu ResNet.

## 4. Huấn luyện

| Mục | Giá trị trong mã nguồn |
|---|---|
| Hàm mất mát | Dice của mask chính + trung bình Dice của 4 mask phụ |
| Tối ưu | Adam, tốc độ học 5e-4, tham số dropout 0,5 |
| Lịch | 25 epoch, batch 2 |
| Chuẩn hóa | GroupNorm |
| Tăng cường | Xoay 20°, dịch 1 %, lật ngang |

## 5. Kết quả và lưu ý

- Test chính thức: ADF 1,77 mm, Dice 97,93 %, Hausdorff khoảng 1,3 mm.
- File hậu xử lý mẫu tính chu vi bằng công thức πb + 2(a − b), với a và b là hai trục đầy đủ. Ở tỉ lệ trục 0,8, công thức này cao hơn Ramanujan khoảng 2,7 %. Điểm challenge không bị ảnh hưởng vì bài nộp gồm tham số ellipse.
- Phần đáng học là cổng chú ý và giám sát sâu. Tuy vậy, Attention U-Net (2019) đạt 1,72 mm với ý tưởng tương tự.

**Độ chắc chắn:** kiến trúc và siêu tham số đọc từ mã nguồn. Nhóm chưa đọc toàn văn bài báo nên chi tiết trong bài có thể khác.
