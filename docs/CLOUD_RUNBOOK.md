# Chạy trên Colab và Kaggle

Dùng chung một notebook: [notebooks/cloud_runner.ipynb](../notebooks/cloud_runner.ipynb).
Pipeline không dùng deep learning nên **không cần GPU**: chọn phiên CPU là đủ (GPU free không giúp gì thêm).

## Cơ chế chạy tiếp (resume)

- Mỗi đơn vị công việc (mẫu pixel của một ảnh, mô hình của một fold, bản đồ xác suất của một ảnh...) là một file.
  File đã có thì bỏ qua.
- Các file này được đẩy lên **W&B Artifacts** mỗi 10 phút, sau mỗi fold và khi kết thúc.
  Khi bắt đầu, run kéo artifact về trước rồi mới làm tiếp.
- Run tự dừng êm khi gần hết giờ (`TIME_BUDGET_MIN`: Kaggle 690, Colab 600 phút), đẩy state lên rồi thoát.
- W&B run id được tính từ cấu hình, nên chạy lại cùng cấu hình sẽ **nối tiếp đúng run cũ** trên dashboard.

→ Bị ngắt, hết quota, hay đổi tài khoản Gmail/Kaggle: mở notebook ở nơi mới, đặt cùng `WANDB_API_KEY`, **Run all**.
Không cần chia sẻ Google Drive giữa các tài khoản.

## Chuẩn bị một lần

1. Trên laptop: `bash scripts/setup_env.sh`, rồi commit và push `uv.lock`, `requirements/lock.txt`,
   `configs/splits/folds_v1.csv`. Notebook cài thư viện từ `requirements/lock.txt` của repo trên GitHub.
2. Lấy API key tại <https://wandb.ai/authorize>.
3. Repo private: tạo GitHub fine-grained token chỉ có quyền đọc repo này, lưu thành secret `GH_TOKEN`.

## Google Colab

1. Mở `notebooks/cloud_runner.ipynb` (File → Open notebook → GitHub).
2. Thanh bên trái → biểu tượng chìa khóa (**Secrets**) → thêm `WANDB_API_KEY` (và `WANDB_ENTITY`, `GH_TOKEN` nếu cần),
   bật *Notebook access*.
3. Runtime → Change runtime type → **CPU**. Runtime → **Run all**.
4. Colab free có khoảng 2 vCPU, 12 GB RAM, ngắt khi để không lâu. Bị ngắt: Run all lại (cùng tài khoản hoặc tài khoản khác).

## Kaggle

1. Tạo tài khoản, **xác minh số điện thoại** (Settings → Phone verification). Không xác minh thì không bật được Internet,
   mà notebook cần Internet để clone repo, cài thư viện và nói chuyện với W&B.
2. Create → New Notebook → File → Import Notebook → dán link GitHub của `cloud_runner.ipynb`.
3. Thanh bên phải: *Session options* → Accelerator **None** (CPU), **Internet on**.
4. Add-ons → **Secrets** → thêm `WANDB_API_KEY` (…), bật cho notebook này.
5. Chạy tương tác: **Run all**. Chạy nền không cần mở trình duyệt: **Save Version → Save & Run All (Commit)**.
   Phiên tối đa 12 giờ; CPU khoảng 4 nhân, RAM lớn hơn Colab, phù hợp chạy grid.
6. `/kaggle/working` chỉ được giữ lại trong bản *Save Version*. Notebook để dữ liệu và cache ở `/tmp` vì state đã nằm trên W&B.

## Chạy song song nhiều tài khoản

Đặt `TASK = "grid"` và chia shard: tài khoản 1 `SHARD = "0/3"`, tài khoản 2 `"1/3"`, tài khoản 3 `"2/3"`.
Mỗi điểm grid là một run riêng. Điểm đã xong (trên bất kỳ máy nào) được bỏ qua.
Không cho hai máy chạy **cùng một** cấu hình cùng lúc.

## Lấy kết quả về laptop

```bash
bash scripts/sync_state.sh pull experiment=baseline   # hoặc make_figures.sh tự kéo nếu thiếu
bash scripts/make_figures.sh experiment=baseline
```
