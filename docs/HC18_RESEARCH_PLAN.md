# Kế hoạch đo chu vi đầu thai nhi không dùng học sâu

> **Cập nhật 08/12/2026:** giảng viên đã cho phép dùng học sâu. Tài liệu này chỉ còn mô tả nhánh cổ điển; đề xuất mới ở [BAO_CAO_EDA_MO_HINH.html](BAO_CAO_EDA_MO_HINH.html).

## 1. Bài toán và mục tiêu

Xây dựng hệ thống tự động đo chu vi đầu thai nhi (Head Circumference — HC) trên ảnh siêu âm 2D ở mặt cắt chuẩn.

- **Đầu vào:** ảnh siêu âm và kích thước vật lý của pixel (mm/pixel).
- **Đầu ra:** chu vi đầu tính bằng mm, ellipse dự đoán và điểm tin cậy.
- **Ràng buộc:** không dùng học sâu, CNN, Transformer hoặc đặc trưng trích xuất từ mạng pretrained. Được dùng xử lý ảnh, học máy cổ điển và tối ưu hình học.
- **Mục tiêu:** vượt baseline được chọn trên cùng giao thức đánh giá; hướng tới cạnh tranh với SOTA.

Cần chốt model SOTA đích, phiên bản, tập dữ liệu và metric trước khi khẳng định vượt SOTA. Vượt baseline cổ điển HC18 không đồng nghĩa vượt mọi phương pháp học sâu hiện tại.

## 2. Dữ liệu và baseline tham chiếu

[HC18](https://hc18.grand-challenge.org/) cung cấp 1.334 ảnh, gồm 999 ảnh huấn luyện và 335 ảnh kiểm tra. Ảnh có kích thước 800 × 540 pixel. Tập huấn luyện có đường viền chuyên gia và chu vi tham chiếu; kích thước pixel được cung cấp cho từng ảnh.

Baseline của van den Heuvel và cộng sự:

`Haar-like features → Random Forest → Hough transform → Dynamic Programming → ellipse fitting`

Kết quả System C công bố trên 335 ảnh kiểm tra:

| Chỉ số | Giá trị |
|---|---:|
| Sai số tuyệt đối chu vi, ADF | 2,8 ± 3,3 mm |
| Hausdorff Distance | 2,0 ± 1,6 mm |
| Dice | 97,0 ± 2,8% |

Nguồn: [bài báo gốc, PLOS ONE 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0200412). Đây là mốc baseline công bố, chưa phải xác nhận SOTA hiện tại. Kết quả trên validation nội bộ chỉ dùng chọn phương pháp; không so trực tiếp với kết quả test công bố để tuyên bố chiến thắng.

## 3. Model và thuật toán có sẵn

Các lựa chọn dưới đây có implementation thư viện hoặc mô tả phương pháp để tái lập. Chưa xác nhận có trọng số pretrained HC18 hay mã nguồn đầy đủ của baseline gốc.

| Lựa chọn | Vai trò | Ưu tiên |
|---|---|---|
| Random Forest + Haar-like features | Tái lập bộ phân loại pixel của baseline | Bắt buộc |
| Extra Trees | Phân loại pixel đường viền bằng đặc trưng đa tỉ lệ | Cao |
| LightGBM | Dự đoán xác suất biên và chấm điểm ellipse ứng viên | Rất cao |
| CatBoost | Đối chứng với LightGBM trên cùng đặc trưng | Sau |
| RANSAC + ellipse fitting | Loại ảnh hưởng của điểm biên ngoại lai | Rất cao |
| Dynamic Programming trong tọa độ cực | Tìm đường biên liên tục qua vùng nhiễu hoặc mất tín hiệu | Rất cao |

Implementation tham khảo:

- [ExtraTreesClassifier — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html).
- [LGBMClassifier — LightGBM](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html).
- [CatBoost](https://catboost.ai/docs/en/).
- [RANSAC và EllipseModel — scikit-image](https://scikit-image.org/docs/stable/api/skimage.measure.html).

Dynamic Programming và Hough là thành phần thuật toán cần tích hợp hoặc tự triển khai phù hợp bài toán, không phải model pretrained. Ưu tiên LightGBM và Extra Trees cho bản đồ biên, kết hợp tối ưu hình học cho phép đo cuối.

## 4. Ý tưởng cải tiến

Các ý tưởng sau là giả thuyết nghiên cứu, chưa có kết quả thực nghiệm trong repository.

### 4.1. Đặc trưng đa tỉ lệ và lấy mẫu khó

Kết hợp Haar-like, gradient, độ sáng và phương sai cục bộ, Gabor và độ tương phản hai phía biên. So sánh từng nhóm đặc trưng bằng ablation. Lấy nhiều hard negatives từ cấu trúc sáng bên trong đầu và mô bên ngoài dễ nhầm với sọ. Giới hạn số pixel mỗi ảnh để tránh ảnh lớn chi phối huấn luyện.

### 4.2. Nhiều giả thuyết hình học

Sinh nhiều ứng viên tâm, hướng và kích thước. Tối ưu từng ứng viên rồi chọn kết quả tốt nhất, giảm phụ thuộc vào một lần định vị tâm. Dùng prior hình dạng mềm học từ training; tránh ngưỡng cứng loại bỏ trường hợp hiếm.

### 4.3. Tối ưu biên trong tọa độ cực

Kết hợp xác suất biên, gradient theo bán kính và độ liên tục thành hàm năng lượng. Dùng Dynamic Programming có điều kiện khép kín; cho phép đi qua đoạn thiếu tín hiệu với mức phạt phù hợp. Sau đó khớp ellipse bằng RANSAC và tinh chỉnh với robust loss.

### 4.4. Học chọn ellipse

Huấn luyện bộ chấm điểm bằng độ phủ biên theo góc, mức hỗ trợ gradient, tương phản trong/ngoài, sai số khớp và độ ổn định qua các biến thể tiền xử lý. Nhãn chất lượng ứng viên lấy từ annotation training. Nếu dùng đầu ra của model tầng trước để huấn luyện bộ chọn, tạo dự đoán out-of-fold để giảm thiên lệch.

### 4.5. Hiệu chỉnh sai lệch đường viền

Kiểm tra hệ thống bám mép trong, giữa hay ngoài dải sọ sáng. Thử hiệu chỉnh vị trí biên hoặc chu vi dựa trên training và kiểm chứng trên validation độc lập. Không hiệu chỉnh bằng nhãn test.

## 5. Pipeline đề xuất

```text
Ảnh và mm/pixel
    → Chuẩn hóa ảnh, xử lý vùng hợp lệ và nhiễu
    → Đặc trưng thủ công đa tỉ lệ
    → LightGBM / Extra Trees: bản đồ xác suất biên
    → Sinh nhiều giả thuyết tâm và ellipse
    → Dynamic Programming trong tọa độ cực
    → RANSAC + robust ellipse fitting
    → Chấm điểm, chọn ứng viên
    → Chu vi theo mm + ellipse + điểm tin cậy
```

Theo dõi phép biến đổi tọa độ khi resize hoặc crop. Tính chu vi từ hai bán trục bằng công thức số chính xác hoặc xấp xỉ đã kiểm chứng; chỉ quy đổi sang mm sau khi khôi phục đúng hệ tọa độ.

## 6. Kế hoạch thực nghiệm

| Giai đoạn | Công việc | Đầu ra |
|---|---|---|
| 1. Chốt benchmark | Xác định baseline/SOTA đích, metric và điều kiện so sánh | Giao thức đánh giá |
| 2. Kiểm tra dữ liệu | Kiểm tra ảnh, annotation, pixel size và ảnh gần trùng | Báo cáo dữ liệu và danh sách folds |
| 3. Dựng baseline | Baseline hình học đơn giản; tái lập RF + Haar + Hough + DP | Kết quả tham chiếu tái lập |
| 4. So classifier | RF, Extra Trees, LightGBM trên cùng đặc trưng và folds | So sánh chất lượng, thời gian, bộ nhớ |
| 5. Cải tiến hình học | Đa giả thuyết, DP khép kín, robust fitting | Ablation từng thành phần |
| 6. Chọn ứng viên | Bộ chấm điểm, hiệu chỉnh và đánh giá độ tin cậy | Pipeline hoàn chỉnh |
| 7. Đánh giá cuối | Khóa cấu hình trước khi chạy test | Báo cáo so sánh và ca thất bại |

### Chia dữ liệu và tránh rò rỉ

- Giữ các ảnh cùng lần khám trong cùng fold. Xác minh metadata trước khi suy diễn ID bệnh nhân từ tên file.
- Nếu có ID bệnh nhân đáng tin cậy, chia theo bệnh nhân; nếu không, ghi rõ giới hạn của cách nhóm.
- Tất cả bước học đặc trưng, prior, tuning và hiệu chỉnh chỉ dùng phần training của từng fold.
- Dùng cùng folds và ngân sách tuning tương đương khi so model. Không dùng leaderboard test để tuning lặp lại.

### Chỉ số đánh giá

- **Chính:** MAE/ADF chu vi theo mm.
- **Bổ sung:** sai số có dấu, median và phân vị 95% sai số tuyệt đối, Dice, Hausdorff, thời gian suy luận và tỷ lệ thất bại.
- Thống nhất cách rasterize ellipse thành vùng để tính Dice và cách tính Hausdorff với benchmark.
- Báo cáo khoảng tin cậy cho chênh lệch sai số theo cặp; bootstrap theo nhóm nếu có nhiều ảnh cùng bệnh nhân/lần khám.
- Phân tích ca lỗi theo kích thước đầu, độ tương phản và mức mất biên; không chỉ báo cáo trung bình.

## 7. Tiêu chí thành công và thứ tự ưu tiên

Đạt mục tiêu khi MAE thấp hơn baseline đích trên cùng tập đánh giá và cùng quy trình, có bằng chứng về độ ổn định của cải thiện. Theo dõi đồng thời sai số lớn và tỷ lệ thất bại. Chỉ tuyên bố vượt SOTA sau khi xác minh đối thủ và điều kiện so sánh tương đương.

Thứ tự triển khai ưu tiên:

1. Dữ liệu và benchmark đáng tin cậy.
2. Baseline tái lập và phép đo hình học đúng.
3. Đặc trưng đa tỉ lệ + LightGBM/Extra Trees.
4. Nhiều ứng viên + DP + robust ellipse fitting.
5. Bộ chọn ứng viên, hiệu chỉnh và ablation.

Trọng tâm là giảm các ca sai lớn do định vị nhầm hoặc mất biên. Không giả định đổi classifier đơn thuần sẽ đủ vượt baseline.
