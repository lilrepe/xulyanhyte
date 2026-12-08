# nnU-Net v2 (cấu hình 2D)

Khung phân vùng y tế **tự cấu hình**: nó đo đặc điểm của bộ dữ liệu rồi tự chọn cỡ ảnh, số tầng mạng và batch size. Đây là đối thủ chính vì có kết quả tốt trên tập test chính thức.

| | |
|---|---|
| Mã nguồn | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) (Apache-2.0) |
| Bài báo | [Isensee và cs., Nature Methods 2021](https://doi.org/10.1038/s41592-020-01008-z) |
| Sai số HC trên test chính thức | **1,72 ± 1,68 mm** (hạng 10). Ba bài nộp 0,74–0,81 mm cũng ghi là nnU-Net nhưng chưa giải thích được, xem [papers.md](../papers.md) mục 3.5 |
| Vai trò trong đề tài | Đối thủ chính. **Nhóm chưa chạy** |

## 1. Dữ liệu và cách khám phá dữ liệu

nnU-Net tự động hóa bước EDA, gọi là *dataset fingerprint*. Với mỗi bộ dữ liệu, nó đo:

- cỡ ảnh trung vị (HC18: 540×800);
- khoảng cách giữa các pixel. Ảnh PNG không chứa thông tin này nên nnU-Net coi là 1×1. Kích thước mm của từng ảnh chỉ được dùng ở bước tính HC;
- thống kê mức xám để chọn cách chuẩn hóa.

Nó **không** biết các đặc điểm riêng của HC18, như ảnh cùng lần khám hay nhãn ở mép ngoài. Khi dùng cho HC18 cần cung cấp file `splits_final.json` theo mã số, vì mặc định nó chia ngẫu nhiên theo từng ảnh.

## 2. Dữ liệu qua từng bước

Nhóm tính cấu hình dưới đây bằng cách viết lại quy tắc của bộ lập kế hoạch mặc định (mục tiêu 8 GB bộ nhớ GPU). Cấu hình của các bài nộp trên bảng xếp hạng không được công bố chi tiết và có thể khác.

| Bước | Phép xử lý | Kích thước (kênh × cao × rộng) |
|---|---|---|
| 0 | Ảnh gốc | 1×540×800 |
| 1 | Chuẩn hóa Z-score theo từng ảnh | 1×540×800 |
| 2 | Đệm thành patch, batch 6 | 1×640×896 |
| 3 | Encoder tầng 1 | 32×640×896 |
| 4 | Encoder tầng 2 | 64×320×448 |
| 5 | Encoder tầng 3 | 128×160×224 |
| 6 | Encoder tầng 4 | 256×80×112 |
| 7 | Encoder tầng 5 | 512×40×56 |
| 8 | Encoder tầng 6 | 512×20×28 |
| 9 | Encoder tầng 7 | 512×10×14 |
| 10 | Đáy mạng, tầng 8 | 512×5×7 |
| 11 | Decoder 7 tầng, đối xứng với encoder | từ 512×10×14 lên 32×640×896 |
| 12 | Đầu ra 2 lớp (nền, đầu thai) | 2×640×896 |
| 13 | Bỏ phần đệm, chọn lớp | 1×540×800 |
| 14 | Khớp ellipse (ngoài nnU-Net) | 5 số, rồi HC (mm) |

## 3. Kiến trúc

```mermaid
flowchart TD
    F["Đo đặc điểm dữ liệu<br/>cỡ ảnh, mức xám"] --> PL["Lập kế hoạch<br/>patch 640×896, 8 tầng, batch 6"] --> X["Ảnh vào<br/>1×640×896"]
    X --> E1["32×640×896"] --> E2["64×320×448"] --> E3["128×160×224"] --> E4["256×80×112"] --> E5["512×40×56"] --> E6["512×20×28"] --> E7["512×10×14"] --> E8["Đáy mạng<br/>512×5×7"]
    E8 --> D7["512×10×14"] --> D6["512×20×28"] --> D5["512×40×56"] --> D4["256×80×112"] --> D3["128×160×224"] --> D2["64×320×448"] --> D1["32×640×896"] --> O["Mask 2 lớp<br/>2×640×896"]
    E7 -.-> D7
    E6 -.-> D6
    E5 -.-> D5
    E4 -.-> D4
    E3 -.-> D3
    E2 -.-> D2
    E1 -.-> D1
    O --> G["Khớp ellipse"] --> HC["HC (mm)"]
```

Mỗi tầng gồm hai lần (conv 3×3 → InstanceNorm → LeakyReLU). Encoder giảm cỡ bằng conv bước 2, decoder phóng to bằng conv chuyển vị. Đường nét đứt là nối tắt. Mạng có khoảng 46 triệu tham số theo tính toán của nhóm.

## 4. Huấn luyện (mặc định)

| Mục | Giá trị |
|---|---|
| Hàm mất mát | Dice + cross-entropy, giám sát sâu ở nhiều độ phân giải |
| Tối ưu | SGD với động lượng Nesterov 0,99, tốc độ học 0,01 giảm dần theo hàm đa thức |
| Lịch | 1.000 epoch, mỗi epoch 250 bước |
| Tăng cường | Xoay, tỉ lệ, nhiễu, làm mờ, độ sáng, tương phản, gamma, lật |
| Suy luận | Trung bình các phiên bản lật; có thể gộp 5 fold |

1.000 epoch rất lâu trên GPU miễn phí. Nếu rút ngắn, cần ghi rõ trong báo cáo.

## 5. Kết quả và lưu ý

- Bài [SonoBase](../08-sonobase/README.md) huấn luyện biến thể ResEnc-M trên HC18 và báo 2,83 mm trên 201 ảnh tách từ tập huấn luyện. Riêng một ảnh sai 108 mm; bỏ ảnh đó còn 2,31 mm. Đây là lý do nhóm đề xuất thêm bước kiểm tra hình học.
- Mạng chỉ xuất mask. Cách khớp ellipse sau đó ảnh hưởng đến sai số HC.

**Độ chắc chắn:** quy tắc lập kế hoạch đọc từ mã nguồn; kích thước do nhóm tính, chưa chạy nnU-Net thật.
