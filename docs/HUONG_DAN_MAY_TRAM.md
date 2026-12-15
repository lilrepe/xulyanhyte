# Hướng dẫn chạy ablation study trên máy trạm có GPU

Tài liệu này dành cho người chạy hộ trên máy có GPU NVIDIA. Không cần hiểu mô hình: chỉ cần làm đúng các bước dưới
đây, đợi máy chạy xong, rồi gửi lại **một file zip**.

**Việc máy sẽ làm:** train 8 phiên bản của mô hình đo chu vi đầu thai nhi. Mỗi phiên bản train 5 lần (5 fold).
Phiên bản đầu (`unet_r34`) là mốc so sánh; 7 phiên bản còn lại mỗi cái thêm một thay đổi. Lý do và chi tiết:
[DE_XUAT_CAI_TIEN.md](DE_XUAT_CAI_TIEN.md).

## 1. Yêu cầu

| Thứ cần có | Ghi chú |
|---|---|
| GPU NVIDIA, từ 8 GB bộ nhớ | Kiểm tra bằng `nvidia-smi` |
| Driver NVIDIA đủ mới cho bản CUDA của PyTorch | Xem trang cài PyTorch |
| Python 3.10, 3.11 hoặc 3.12 | |
| Git; trên Windows cần **Git Bash** | Mọi lệnh dưới đây chạy trong bash (Linux) hoặc Git Bash (Windows), **không** chạy trong PowerShell hay CMD |
| Khoảng 10 GB ổ trống | Dữ liệu khoảng 1 GB, checkpoint khoảng 4 GB, còn lại là cache |
| Internet lúc bắt đầu | Tải dữ liệu HC18 từ Zenodo và trọng số ImageNet (85 MB), chỉ một lần |

## 2. Cài đặt (làm một lần)

Mỗi khối lệnh dưới đây chạy trong thư mục chứa repo.

**2.1. Lấy mã nguồn**

```bash
git clone https://github.com/lilrepe/xulyanhyte
```

```bash
cd xulyanhyte
```

**2.2. Tạo môi trường Python riêng**

Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

Windows (Git Bash):

```bash
python -m venv .venv && source .venv/Scripts/activate
```

Các script tự tìm và dùng `.venv`, nên lần sau không cần kích hoạt lại.

**2.3. Cài PyTorch bản CUDA**

Vào <https://pytorch.org/get-started/locally/>, chọn *Pip* và bản CUDA hợp với driver, rồi chạy đúng lệnh trang đó đưa.
Ví dụ với CUDA 12.4:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

**2.4. Cài các thư viện còn lại**

```bash
pip install -r requirements/dl.txt
```

**2.5. Kiểm tra GPU**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Phải in ra `True` và tên GPU. Nếu in `False`: bản torch vừa cài là bản CPU, hoặc driver quá cũ. Cài lại theo 2.3.

**2.6. Tải dữ liệu HC18** (khoảng 1 GB, có kiểm tra md5)

```bash
bash scripts/download_data.sh
```

Nếu máy không vào được Zenodo: lấy 4 file `training_set.zip`, `training_set_pixel_size_and_HC.csv`, `test_set.zip`,
`test_set_pixel_size.csv` từ người nhờ chạy. Đặt chúng vào `data/raw/`, rồi giải nén hai file zip ngay tại đó, sao cho
có hai thư mục `data/raw/training_set/` và `data/raw/test_set/`.

**2.7. Chạy thử nhanh** (khoảng 2 phút, kiểm tra mọi thứ đã cài đúng)

```bash
bash scripts/dl_smoke.sh
```

Phải kết thúc bằng dòng `OK: DL smoke test finished`. Các con số in ra lúc này vô nghĩa.

## 3. Chạy toàn bộ

```bash
bash scripts/dl_ablation.sh
```

Lệnh này làm tuần tự:
1. Kiểm tra GPU.
2. Tải dữ liệu nếu chưa có.
3. Tạo cache ảnh.
4. Train và đánh giá 8 phiên bản.
5. Tạo bảng so sánh, rồi đóng gói kết quả vào `reports/ablation_results.zip`.

**Thời gian:** trên GPU Colab T4, một fold mất khoảng 20 phút, nên một phiên bản (5 fold) mất 1,5–2 giờ và cả 8 phiên
bản mất khoảng **14–16 giờ**. GPU mạnh hơn T4 sẽ nhanh hơn, nhưng chưa đo trên máy nào khác.

**Để máy chạy qua đêm:**
- **Linux:** chạy trong `tmux` để tắt cửa sổ terminal không làm dừng việc. Lệnh đầu mở phiên, lệnh sau chạy trong phiên đó:

  ```bash
  tmux new -s hc18
  ```

  ```bash
  bash scripts/dl_ablation.sh
  ```

  Bấm `Ctrl+B` rồi `D` để thoát mà vẫn để máy chạy. Xem lại bằng `tmux attach -t hc18`.
- **Windows:** để cửa sổ Git Bash mở, và tắt chế độ ngủ (*Settings → System → Power → Sleep: Never*).

**Nếu bị ngắt** (mất điện, tắt máy, lỗi): chạy lại **đúng lệnh cũ**. Phần đã xong được bỏ qua, fold đang dở chạy tiếp
từ epoch cuối đã lưu.

**Theo dõi tiến độ:** log của từng phiên bản nằm ở `reports/logs/<tên>.log`. Mỗi epoch in một dòng dạng
`fold 2 epoch  37/60  loss ...`.

## 4. Gửi lại kết quả

Khi màn hình in `Xong. Gửi lại file reports/ablation_results.zip`, gửi **file zip đó** cho người nhờ chạy. File chứa
bảng, hình, file nộp và log, khoảng vài MB, **không** chứa checkpoint.

Giữ lại thư mục `models/dl/` (khoảng 4 GB checkpoint) cho tới khi người nhờ chạy báo không cần nữa: có thể cần nó
để dự đoán lại tập test.

## 5. Các tình huống thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `torch không thấy GPU CUDA` | Làm lại 2.3 rồi 2.5 |
| `CUDA out of memory` | Chạy lại với batch nhỏ hơn cho **mọi** phiên bản (xem ghi chú dưới bảng), và báo lại cho người nhờ chạy |
| Một phiên bản báo `!! ... dừng với mã ...` | Script vẫn chạy tiếp các phiên bản khác. Gửi file `reports/logs/<tên>.log` của phiên bản đó cho người nhờ chạy. Sau khi sửa, chạy lại đúng lệnh cũ. |
| Windows: `python3` mở Microsoft Store | Dùng `.venv` như ở bước 2.2; script tự chọn `.venv` |
| Muốn chạy một vài phiên bản | `bash scripts/dl_ablation.sh unet_r34 unet_r34_psw` |
| Máy có 2 GPU | Xem mục 6 |

Lệnh khi thiếu bộ nhớ GPU:

```bash
DL_OVERRIDES="train.batch_size=4" bash scripts/dl_ablation.sh
```

**Không sửa file trong `configs/` hay `src/`.** Muốn so sánh công bằng thì mọi phiên bản phải chạy cùng một cấu hình.
Vì vậy nếu đã dùng `DL_OVERRIDES` thì phải dùng nó cho **tất cả**, kể cả `unet_r34`: xoá `models/dl/` và `reports/` rồi chạy
lại từ đầu với cùng `DL_OVERRIDES`.

## 6. Máy có 2 GPU (không bắt buộc)

Chia các phiên bản cho hai GPU. Chạy mỗi lệnh trong một cửa sổ (hoặc phiên `tmux`) riêng. Đợi lệnh đầu in xong hai
dòng `cache train` và `cache test` rồi mới chạy lệnh thứ hai, để hai lệnh không cùng tạo cache một lúc.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/dl_ablation.sh unet_r34 unet_r34_psw unet_r34_hcloss unet_r34_ellipse
```

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/dl_ablation.sh unet_r34_levelset unet_r34_film unet_r34_usaug unet_r34_full
```

Khi cả hai xong, tạo bảng so sánh chung và file zip của cả 8 phiên bản:

```bash
bash -c 'source scripts/_env.sh && "$PY" -m hc18.dl.ablation --zip reports/ablation_results.zip'
```

## 7. Cho người nhờ chạy: đọc kết quả

Trong file zip:
- `tables/ablation.md`: bảng so sánh. Cột **Δ ADF** là trung bình của hiệu ADF(phiên bản) − ADF(baseline) trên **cùng
  từng ảnh**, kèm khoảng tin cậy 95 % (bootstrap theo mã khám). Khoảng tin cậy chứa 0 nghĩa là **không đo được khác
  biệt**.
- `tables/<tên>_summary.json`, `tables/<tên>_per_image.csv`: kết quả chi tiết của từng phiên bản.
- `figures/<tên>/`: các hình, trong đó `uncertainty.png` là độ bất định.
- `submissions/<tên>_test.csv`: file nộp lên grand-challenge.

Baseline `unet_r34` được train lại trên máy trạm. Nên so các phiên bản với **baseline của máy trạm**, không so với
con số 1,87 mm của Colab, vì khác GPU thì kết quả có thể lệch vài phần trăm mm.
