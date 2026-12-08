# Dữ liệu HC18

- Nguồn: Zenodo record [1327317](https://zenodo.org/records/1327317) (bài báo van den Heuvel et al., PLoS ONE 2018).
- `bash scripts/download_data.sh` tải 4 file, kiểm tra md5, giải nén vào `data/raw/`:

```text
data/raw/
├── training_set/                       999 ảnh *_HC.png + 999 nhãn *_HC_Annotation.png
├── test_set/                           335 ảnh, không có nhãn
├── training_set_pixel_size_and_HC.csv  filename, pixel size (mm), head circumference (mm)
└── test_set_pixel_size.csv             filename, pixel size (mm)
```

## Những gì đã kiểm tra

- Nhãn là **đường viền ellipse** (ảnh nhị phân). Fit ellipse trực tiếp qua các pixel viền rồi tính chu vi Ramanujan
  × pixel size cho kết quả khớp cột HC trong CSV: lệch trung bình 0,006 mm, lớn nhất 0,05 mm (cả 999 ảnh).
  Test `tests/test_data.py` kiểm tra lại điều này.
- **Không phải mọi ảnh đều 800×540:** 24 ảnh huấn luyện và 8 ảnh test có cỡ khác (từ 738×541 đến 799×563).
- 999 ảnh thuộc **806 mã số** (tiền tố của tên file, ví dụ `010_HC.png` và `010_2HC.png`). Các ảnh cùng mã luôn nằm
  cùng một fold. Bài báo ghi 551 thai phụ, nên một người có thể có nhiều mã; dữ liệu không cho phép gom theo người.
- `392_HC.png` và `392_2HC.png` giống hệt nhau (cùng mã nên không rò rỉ). Không thấy ảnh gần trùng giữa các mã khác nhau trong tập huấn luyện. Trong tập test, `263_HC.png` và `280_HC.png` gần như giống hệt.
- Pixel size: 0,049–0,393 mm (huấn luyện), 0,053–0,371 mm (test).
- Nhãn bám **mép ngoài** xương sọ: vệt sáng nhất nằm bên trong nhãn 0,7–1,1 mm.

Sinh lại các số này: `bash scripts/make_eda.sh` (ghi `reports/tables/eda.json`).

## Chia fold

`configs/splits/folds_v1.csv` (commit vào git): 5 fold, nhóm theo ca, phân tầng theo tam cá nguyệt.
Tam cá nguyệt ước lượng từ HC tham chiếu qua công thức Hadlock (1982), chỉ dùng để chia fold và báo cáo, **không** đưa vào mô hình.
Đổi file này làm mất hiệu lực mọi mô hình đã cache: chỉ tạo lại khi thật sự cần.

## Tập test

Nhãn bị ẩn. Kết quả chính thức chỉ có khi nộp `reports/submissions/*.csv` lên
[hc18.grand-challenge.org](https://hc18.grand-challenge.org/). Định dạng cột và đơn vị đã đối chiếu với trang challenge ngày 09/12/2026:
`submission_row` cho ảnh ví dụ `388_HC.png` khớp số trên trang (lệch dưới 0,01 mm).
Không dùng điểm test để chọn cấu hình.
