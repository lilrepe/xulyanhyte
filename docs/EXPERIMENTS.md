# Nhật ký thực nghiệm

Quy ước: mỗi thực nghiệm là một file `configs/experiment/<tên>.yaml` hoặc một grid `configs/grids/*.yaml`.
Ghi kết quả CV (validation nội bộ, 5 fold, nhóm theo ca) vào bảng dưới. Số liệu lấy từ `reports/tables/<tên>_summary.csv`
hoặc dashboard W&B, không chép tay từ terminal.

| Ngày | Thực nghiệm | Thay đổi so với trước | ADF (mm) | T1 / T2 / T3 ADF | Dice | Ghi chú |
|---|---|---|---:|---|---:|---|
| | baseline | CLAHE → đặc trưng cơ bản → LightGBM → Hough → DP cực → RANSAC | | | | |

Mốc so sánh: van den Heuvel et al. 2018 (System C) trên test: ADF 2,8 ± 3,3 mm.
Kết quả CV và kết quả test không so trực tiếp được với nhau.

## Hàng đợi ý tưởng (xem docs/HC18_RESEARCH_PLAN.md)

- [ ] Giảm nhiễu speckle: SRAD, NLM
- [ ] Đặc trưng: phase symmetry, Gabor, Haar-like
- [ ] DP khép kín thật sự, hai lớp (mép trong/ngoài)
- [ ] Fit hình học / IRLS
- [ ] Chấm điểm ứng viên có prior chỉ số đầu; bộ chọn học từ dữ liệu
- [ ] CatBoost / XGBoost
