# Dữ liệu HC18

- Nguồn: Zenodo record [1327317](https://zenodo.org/records/1327317) (bài báo van den Heuvel et al., PLoS ONE 2018).
- `bash scripts/download_data.sh` tải 4 file, kiểm tra md5, giải nén vào `data/raw/`:

```text
data/raw/
├── training_set/                       999 ảnh *_HC.png + 999 nhãn *_HC_Annotation.png (800×540)
├── test_set/                           335 ảnh, không có nhãn
├── training_set_pixel_size_and_HC.csv  filename, pixel size (mm), head circumference (mm)
└── test_set_pixel_size.csv             filename, pixel size (mm)
```

## Những gì đã kiểm tra

- Nhãn là **đường viền ellipse** (ảnh nhị phân). Fit ellipse trực tiếp qua các pixel viền rồi tính chu vi Ramanujan
  × pixel size cho kết quả khớp cột HC trong CSV: lệch trung bình 0,006 mm, lớn nhất 0,02 mm (120 ảnh ngẫu nhiên).
  Test `tests/test_data.py` kiểm tra lại điều này.
- 999 ảnh thuộc **806 ca** (tiền tố số của tên file, ví dụ `010_HC.png` và `010_2HC.png`). Các ảnh cùng ca luôn nằm
  cùng một fold.
- Pixel size từ khoảng 0,05 đến 0,33 mm: độ phóng to rất khác nhau giữa các tam cá nguyệt.

## Chia fold

`configs/splits/folds_v1.csv` (commit vào git): 5 fold, nhóm theo ca, phân tầng theo tam cá nguyệt.
Tam cá nguyệt ước lượng từ HC tham chiếu qua công thức Hadlock (1982), chỉ dùng để chia fold và báo cáo, **không** đưa vào mô hình.
Đổi file này làm mất hiệu lực mọi mô hình đã cache: chỉ tạo lại khi thật sự cần.

## Tập test

Nhãn bị ẩn. Kết quả chính thức chỉ có khi nộp `reports/submissions/*.csv` lên
[hc18.grand-challenge.org](https://hc18.grand-challenge.org/). Kiểm tra lại định dạng cột trên trang challenge trước khi nộp.
Không dùng điểm test để chọn cấu hình.
