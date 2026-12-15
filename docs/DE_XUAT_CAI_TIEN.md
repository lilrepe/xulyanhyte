# Đề xuất cải tiến mô hình U-Net ResNet-34 (HC18)

Tài liệu này mô tả các đề xuất cải tiến cho mô hình của nhóm, lý do chọn từng đề xuất, cách cài trong code
và cách chạy thí nghiệm. Mọi đề xuất là **công tắc trong config, mặc định tắt**: `configs/dl/unet_r34.yaml`
vẫn là baseline đã cho ADF 1,87 mm, chạy lại cho đúng kết quả cũ.

> **Trạng thái (14/12/2026):** đã cài đặt và kiểm tra bằng unit test, chạy thử end-to-end trên dữ liệu giả.
> **Chưa train trên dữ liệu thật**: chưa có con số nào cho thấy đề xuất nào giúp ích. Mục 8 là kế hoạch chạy.

## 1. Tóm tắt

| Mã | Đề xuất | Lấy ý tưởng từ | Nhắm vào điểm yếu | Config |
|---|---|---|---|---|
| E1 | Loss có trọng số theo mm/pixel | Loss theo đơn vị vật lý (CT/MRI có spacing) | ADF tính bằng mm, T3 sai nhiều nhất | `unet_r34_psw` |
| E2 | Loss HC khả vi từ moment mềm | Tối ưu trực tiếp chỉ số đo lâm sàng | Huấn luyện tối ưu Dice, nhưng chấm điểm bằng HC | `unet_r34_hcloss` |
| E3 | Render elip rồi so với nhãn | Render-and-compare (ước lượng tư thế, đăng ký ảnh 2D/3D) | Vùng dự đoán không ra dạng elip, bị "rò" | `unet_r34_ellipse` |
| E4 | Kênh phụ hồi quy hàm mức có dấu | Phân đoạn có ý thức hình dạng bằng SDF (cơ quan bụng, tim) | Biên mờ, mất từng đoạn | `unet_r34_levelset` |
| E5 | CoordConv + FiLM theo pixel size | Điều kiện hoá theo tham số thu ảnh (MRI nhiều máy) | Zoom khác nhau 8 lần giữa các ảnh | `unet_r34_film` |
| E6 | Augmentation siêu âm: bóng âm, speckle | Mô phỏng nhiễu đặc thù thiết bị | Ca TCN1, ca có bóng lưng | `unet_r34_usaug` |
| E7 | Tất cả cùng lúc | – | – | `unet_r34_full` |
| U | Độ bất định (diễn giải mô hình, mục 6) | Ensemble / TTA trong ảnh y tế | Ca sai nặng không bị gắn cờ (`022_2HC`) | `predict.uncertainty` |

**Về diễn giải mô hình (XAI): không bắt buộc** cho độ chính xác. Đề xuất duy nhất được cài là đo độ bất định:
nó **không làm thay đổi kết quả đo**, nhưng có thể dùng để gắn cờ ca cần người đo lại. Xem mục 6.

## 2. Hiện trạng và điểm yếu

Kết quả 5 fold out-of-fold trên 999 ảnh (Colab T4, 14/12/2026, `README.md` mục 7):

- **ADF 1,87 ± 1,83 mm**, trung vị 1,41 mm, Dice 97,9 %, HD 1,18 mm. Hạng 4 bảng xếp hạng chính thức: 1,69 ± 1,60 mm.
- **Theo tam cá nguyệt: T1 1,48 / T2 1,65 / T3 3,35 mm.** T3 có sai số gấp đôi các nhóm khác.
- 2 ảnh sai trên 10 mm. Ca tệ nhất `022_2HC` sai +22,4 mm nhưng **không bị gắn cờ**, vì region Dice của nó là 0,984,
  vượt ngưỡng kiểm tra 0,98.

Những gì pipeline **đã làm đúng**, nên không đề xuất lại: mask đặc vẽ từ elip fit trên nhãn (không flood-fill),
letterbox giữ tỉ lệ, phóng xác suất về cỡ gốc rồi fit elip bằng moment (sai số 0,01 mm), chia fold theo mã khám,
TTA lật ngang, 4 kiểm tra hình học và RANSAC khi kiểm tra không đạt.

Từ đó, cải tiến cần nhắm vào: (1) **sai số tuyệt đối ở đầu lớn**, (2) **các ca sai nặng hiếm gặp**,
(3) **phát hiện được ca sai** khi không giảm được nó.

## 3. Nguyên tắc chọn đề xuất

Các đặc điểm riêng của HC18 quyết định việc chọn:

1. **Đối tượng luôn là một elip**, hình sao lồi (star-convex) quanh tâm. Không cần mô hình học hình dạng tự do.
2. **Chỉ số tính bằng mm.** Biên lệch δ pixel làm HC lệch khoảng 2π·δ·(mm/pixel). Cùng 1 pixel sai, ảnh 0,39 mm/px
   bị phạt gấp 8 lần ảnh 0,05 mm/px. Nhiều khả năng ảnh T3 có mm/pixel lớn, vì người siêu âm phải thu nhỏ để thấy cả đầu
   (giả thuyết, cần kiểm tra trên CSV).
3. **Kích thước đầu trên ảnh thay đổi nhiều và đầu nằm theo mọi hướng**, vì người siêu âm chỉnh zoom và xoay đầu dò.
4. **Biên hộp sọ có thể mất từng đoạn** (bóng âm, hộp sọ mềm ở T1). Mô hình phải nội suy được phần mất theo hình dạng.
5. **Ít dữ liệu**, chỉ 999 ảnh do một người vẽ nhãn.

Vì Dice đã khoảng 98 %, việc đổi backbone (Attention, Transformer, Mamba) khó tạo khác biệt lớn. Các đề xuất ở đây
đưa **tri thức về bài toán** (elip, mm, siêu âm) vào mô hình, và đều lấy từ các bài toán ảnh y tế khác.

## 4. Kiến trúc

### 4.1. Mô hình khi bật mọi tuỳ chọn (E7)

Khối nét đứt là tuỳ chọn. Khi tắt hết, mạng đúng như baseline (24 436 369 tham số, có test kiểm tra).

```mermaid
flowchart LR
    IMG["Ảnh siêu âm h×w<br/>+ pixel size (mm)"] --> LB["Letterbox<br/>512×352"]
    LB --> NORM["Xám → 3 kênh<br/>chuẩn hoá ImageNet"]
    NORM -.-> CC["E5 CoordConv<br/>+ kênh x, y"]
    CC -.-> ENC
    NORM --> ENC["Encoder ResNet-34<br/>(ImageNet)"]
    ENC --> BOT["Bottleneck<br/>512 kênh, 1/32"]
    PS["mm / pixel mạng<br/>= pixel size × h/nh ÷ zoom"] -.-> FILM["E5 FiLM<br/>γ, β = MLP(log mm/px)"]
    FILM -.-> BOT
    BOT --> DEC["Decoder U-Net<br/>256-128-64-32-16"]
    ENC -- skip --> DEC
    DEC --> H0["Kênh 0: logit đầu"]
    DEC -.-> H1["E4 Kênh 1: hàm mức<br/>tanh(d / 10 px)"]
    H0 --> MEAS["Phóng về cỡ gốc → vùng lớn nhất<br/>→ elip theo moment → 4 kiểm tra<br/>→ RANSAC nếu cần → HC (mm)"]
```

Khởi tạo để tuỳ chọn không phá trọng số ImageNet:
- **CoordConv:** 2 bộ lọc mới của lớp đầu bằng 0. Lúc đầu mạng cho ra đúng như không có CoordConv.
- **FiLM:** lớp cuối của MLP bằng 0, nên γ = 0, β = 0 (biến đổi đồng nhất).

### 4.2. Các thành phần loss khi huấn luyện

```mermaid
flowchart TB
    X["Batch ảnh + mask<br/>(đã augmentation)"] --> NET["U-Net"]
    Z["zoom của augmentation"] --> MM["mm/pixel từng ảnh"]
    NET --> P["p = sigmoid(logit)"]
    P --> BASE["BCE + (1 − Dice mềm)<br/>từng ảnh"]
    MM -.->|"E1: trọng số mm/px"| BASE
    P -.-> MOM["Moment mềm của p<br/>tâm, ma trận hiệp phương sai"]
    MOM -.-> HCP["HC = Ramanujan(2√λ1, 2√λ2) × mm/px"]
    Y["Mask nhãn"] -.-> HCY["HC của nhãn (cùng cách tính)"]
    HCP -.->|"E2: smooth-L1 (mm) ÷ 10"| L["Loss tổng"]
    HCY -.-> L
    MOM -.-> REN["E3: render elip mềm<br/>σ((1 − s)·√(ab) / τ)"]
    REN -.->|"1 − Dice(render, nhãn)"| L
    NET -.-> LS["E4: tanh(kênh 1)"]
    Y -.-> LT["Hàm mức có dấu của nhãn"]
    LS -.->|"L1"| L
    LT -.-> L
    BASE --> L
```

E2 và E3 chỉ bật từ epoch `loss.shape_start_epoch` (mặc định 5). Lúc mới train, xác suất gần 0,5 ở khắp nơi,
nên moment của nó vô nghĩa và tạo gradient rất lớn.

### 4.3. Suy luận và độ bất định

```mermaid
flowchart LR
    IMG["Ảnh"] --> M1["Mô hình fold k"]
    IMG --> FL["Lật ngang"] --> M1
    IMG -.-> SH["Dịch 8, 16 px<br/>(chỉ để đo bất định)"] -.-> M1
    M1 --> AVG["Trung bình xác suất<br/>(gốc + lật)"]
    AVG --> MEAS["Đo: elip theo moment, kiểm tra, HC"]
    M1 -.-> MEM["HC của từng thành viên"]
    MEM -.-> STD["hc_std_mm = độ lệch chuẩn"]
    STD -.-> FLAG["Gắn cờ / risk–coverage"]
```

Thành viên dịch ảnh **không** được cộng vào xác suất trung bình, nên kết quả đo giữ nguyên (có test kiểm tra).
Out-of-fold có 4 thành viên (gốc, lật, dịch 8, dịch 16). Trên tập test có 20 thành viên (5 fold × 4).

## 5. Chi tiết từng đề xuất

### E1 – Loss có trọng số theo mm/pixel (`loss.ps_weight`)

- **Lấy từ:** CT/MRI, nơi mô hình và chỉ số đánh giá tính theo spacing vật lý thay vì pixel.
- **Vì sao hợp:** baseline coi mọi pixel như nhau, trong khi ADF tính bằng mm. Ảnh T3 có mm/pixel lớn, nên cùng một
  sai lệch biên thì T3 mất nhiều mm hơn. Đây có thể là một phần lý do T3 sai 3,35 mm, nhưng chưa được chứng minh.
- **Cách làm:** loss của ảnh i nhân với `w_i = mm_i / mean(mm của tập train)`, với `mm_i` là mm trên mỗi pixel
  của đầu vào mạng sau augmentation: `pixel_size × h / nh ÷ zoom`. Lấy trung bình có trọng số.
- **Rủi ro:** ảnh T1 (mm/pixel nhỏ) bị giảm trọng số, nên ADF của T1 có thể tăng. Phải xem kết quả từng tam cá nguyệt.
- **Code:** `src/hc18/dl/losses.py::total_loss`, `train.py` truyền `mm`.

### E2 – Loss HC khả vi từ moment mềm (`loss.hc_weight`)

- **Lấy từ:** các bài toán đo lâm sàng tối ưu trực tiếp con số đo (thể tích, đường kính) thay vì chỉ tối ưu mask.
- **Vì sao hợp:** bước đo của nhóm fit elip bằng **moment vùng**: `a = 2√λ1`, `b = 2√λ2`, với λ là trị riêng
  của ma trận hiệp phương sai toạ độ pixel. Tính các moment này trên **xác suất** thay cho mask nhị phân thì phép đo
  khả vi. Loss khi đó so trực tiếp HC dự đoán với HC nhãn bằng mm, **dùng đúng công thức của bước đo**.
- **Cách làm:** `HC = π[3(a+b) − √((3a+b)(a+3b))] × mm/px`. Loss = smooth-L1(HC_dự đoán − HC_nhãn, β = 1 mm) ÷ 10,
  nhân `hc_weight = 0,1`.
- **Rủi ro:** xác suất nhỏ nhưng nằm xa tâm làm moment phình to (vì nhân với bình phương khoảng cách). Loss này phạt
  luôn điều đó, cũng là điều nên làm. Nhưng lúc mới train thì nó quá mạnh, nên chỉ bật từ epoch 5.
- **Kiểm tra:** với mask elip đặc, HC từ moment mềm khớp Ramanujan trong 0,5 % (`test_soft_moments_...`).

### E3 – Render elip rồi so với nhãn (`loss.ellipse_weight`)

- **Lấy từ:** "render-and-compare" trong ước lượng tư thế 6D và đăng ký ảnh 2D/3D: dự đoán tham số, vẽ lại bằng
  hàm khả vi, so với ảnh thật.
- **Vì sao hợp:** E2 chỉ ép **chu vi** đúng. Một vùng méo hoặc lệch tâm vẫn có thể có chu vi đúng. E3 vẽ elip moment
  của dự đoán thành mask mềm, rồi so với nhãn bằng Dice. Như vậy tâm, trục và góc đều phải đúng, và vùng dự đoán bị ép
  về dạng elip. Chỗ biên bị bóng âm che được "lấp" theo hình elip thay vì để hở.
- **Cách làm:** với mỗi pixel, `s = √(dᵀ Σ⁻¹ d) / 2` (bằng 1 trên elip). Mask mềm `σ((1 − s)·√(ab)/τ)` với τ = 1 px.
  Loss = 1 − Dice(mask render, nhãn).
- **Kiểm tra đã làm:** biên mềm làm Dice tối đa nhỏ hơn 1 một hằng số (khoảng 0,01 với đầu cỡ thật). Nhưng loss
  **thấp nhất đúng tại kích thước thật** (thử hệ số phóng 0,97–1,03 với cả đầu nhỏ và đầu to), nên nó **không làm
  HC bị lệch có hệ thống** (`test_rendered_moment_ellipse_matches_the_mask_and_is_unbiased`).

### E4 – Kênh phụ hồi quy hàm mức có dấu (`model.aux_levelset`, `loss.levelset_weight`)

- **Lấy từ:** phân đoạn cơ quan có ý thức hình dạng, bằng cách hồi quy signed distance function (SDF) bên cạnh mask.
- **Vì sao hợp:** mask nhị phân chỉ cho biết pixel ở trong hay ngoài. Hàm mức thì cho mọi pixel biết nó cách biên bao
  xa, nên mạng phải học hình dạng tổng thể chứ không chỉ học biên cục bộ.
- **Cách làm:** nhãn của kênh phụ = `tanh((1 − s)·√(ab) / 10 px)`, tính từ moment của mask nhãn (nhãn luôn là elip,
  kể cả sau augmentation affine). Đây là **xấp xỉ** khoảng cách thật, nhưng có đường mức 0 đúng trên biên.
  Loss L1 giữa `tanh(kênh 1)` và nhãn. Bước đo vẫn chỉ dùng kênh 0; kênh 1 chỉ là tín hiệu học phụ trợ.
- **Hướng mở rộng (chưa làm):** lấy biên dưới pixel từ đường mức 0 của kênh 1 để fit elip.

### E5 – CoordConv + FiLM theo pixel size (`model.coordconv`, `model.film_ps`)

- **Lấy từ:** CoordConv (định vị mốc giải phẫu). FiLM (điều kiện hoá mạng theo tham số thu ảnh, như MRI nhiều máy).
- **Vì sao hợp:** pixel size cho biết mức zoom người siêu âm đã chọn, tức là liên quan tới kích thước thật của đầu
  và tuổi thai. Mạng gốc không nhận được thông tin này. Ảnh T1 thường bị zoom to nên trông mờ và hạt hơn; biết mức zoom
  có thể giúp mạng điều chỉnh. CoordConv cho mạng toạ độ tuyệt đối, có ích vì bài toán về bản chất là hình học
  (tâm, trục).
- **Cách làm:** FiLM ở bottleneck: `y·(1 + γ) + β`, với `[γ, β] = MLP(log(mm/px ÷ 0,2))`, khởi tạo đồng nhất.
- **Rủi ro:** có thể không giúp gì (mạng đã tự suy ra mức zoom từ kích thước hạt speckle). Cần ablation.

### E6 – Augmentation siêu âm (`augment.shadow_p`, `augment.speckle_std`, `augment.rotate_deg`)

- **Lấy từ:** mô phỏng nhiễu đặc thù của thiết bị trong các bài toán siêu âm khác.
- **Vì sao hợp:** ca khó của HC18 là T1 (hộp sọ mềm, mờ) và các ca có bóng âm phía sau xương. Augmentation hiện tại
  chỉ có nhiễu cộng, độ sáng và gamma.
- **Cách làm:**
  - Bóng âm: một hình nêm tối xuất phát từ đầu dò (phía trên giữa ảnh), lệch tối đa ±35°, rộng 4–14°, bắt đầu từ
    20–70 % chiều sâu, giữ lại 15–50 % cường độ.
  - Speckle: nhiễu nhân `x·(1 + N(0, σ))`.
  - Xoay tới ±30°.
- **Đảm bảo tái lập:** khi hai tuỳ chọn mới bằng 0, augmentation không rút thêm số ngẫu nhiên nào, nên chuỗi batch
  của baseline giữ nguyên (`test_new_augment_options_off_keep_the_old_random_stream`).

## 6. Diễn giải mô hình (XAI)

**Có cần không?** Không, nếu mục tiêu chỉ là ADF. Kết quả đầu ra (một elip vẽ lên ảnh) vốn đã dễ kiểm tra bằng mắt.
Bản đồ Grad-CAM của mô hình phân đoạn thường chỉ tô sáng chính cái đầu, không thêm thông tin.

**Phần đã cài: độ bất định (`predict.uncertainty`).** Đây là phần XAI có giá trị lâm sàng: mô hình có chắc không,
ca nào cần người đo lại. Báo cáo tự tính:

| Chỉ số | Ý nghĩa |
|---|---|
| `unc_spearman` | Tương quan hạng giữa `hc_std_mm` và sai số. fetalseg thấy độ tin cậy softmax **không** tương quan với sai số (−0,01), nên đây là câu hỏi mở. |
| `unc_auroc_gt5mm` | Độ bất định phân biệt ảnh sai trên 5 mm tốt đến đâu (0,5 = đoán bừa). |
| `adf_at_coverage_90/80` | ADF trên 90 % / 80 % ảnh chắc nhất. Phần còn lại chuyển cho người đo. |
| Hình `uncertainty.png` | Độ bất định theo sai số, và đường risk–coverage. |

**Ảnh hưởng tới kết quả:** không có. Thành viên dịch ảnh không được cộng vào trung bình
(`test_uncertainty_members_do_not_change_the_prediction`).

**Đánh đổi:**
- Thời gian suy luận tăng gấp đôi khi đánh giá (4 lượt chạy mạng thay vì 2 cho mỗi ảnh).
- Out-of-fold chỉ có 4 thành viên cùng một mô hình, nên độ bất định đo được yếu hơn trên tập test (20 thành viên).
- Gắn cờ ca bất định làm ADF trên phần còn lại đẹp hơn, nhưng mô hình không còn đo hết 100 % ảnh.
  Báo cáo phải đưa **cả đường risk–coverage**, không chỉ chọn một điểm có lợi.

**Những cách XAI không nên dùng:**
- Sửa kiến trúc cho Grad-CAM đẹp (bỏ skip connection): làm mất biên sắc nét.
- Prototype hoặc concept bottleneck: thêm nút thắt thông tin trong khi bài này cần độ chính xác dưới pixel.
- Loss bất định aleatoric: cho phép mô hình "kêu không chắc" ở ảnh khó thay vì học đúng ảnh đó.

**Có thể bổ sung sau (không đổi kết quả):** bản đồ độ nhạy theo mm. Che từng mảng ảnh (hoặc giả lập bóng âm bằng chính
hàm `acoustic_shadow`) rồi đo HC thay đổi bao nhiêu mm. Làm trên khoảng 10–20 ca chọn lọc, vì mỗi ảnh tốn hàng trăm
lượt chạy mạng.

## 7. Các đề xuất chưa cài và lý do

| Đề xuất | Lấy từ | Lý do chưa cài |
|---|---|---|
| Tinh chỉnh biên trong toạ độ cực (2 giai đoạn: tâm → ảnh cực chuẩn hoá theo bán kính → bán kính biên r(θ)) | Đĩa thị/cốc thị (glaucoma), IVUS, StarDist (nhân tế bào) | Cần mạng thứ hai và pipeline mới. Nên làm sau khi biết E1–E4 giúp được bao nhiêu. Pipeline cổ điển của nhóm đã có quy hoạch động trong toạ độ cực (`geometry/polar_dp.py`), có thể tái dùng. |
| Bán giám sát trên 335 ảnh test không nhãn (Mean Teacher, pseudo-label) | Phân đoạn tâm nhĩ trái | Phải ghi rõ trong báo cáo là có dùng ảnh test kiểu transductive, và cần xác nhận luật challenge trước. |
| Kiểm tra nhất quán giữa các ảnh cùng mã khám | Theo dõi bệnh nhân theo thời gian | Không đổi mô hình, chỉ gắn cờ. Có thể làm ngay trên `*_per_image.csv` của report. |
| Đổi encoder (EfficientNet-B4/B5) và tăng kích thước đầu vào cho T3 | Hạng 4–5 bảng xếp hạng | Đã có trong kế hoạch của nhóm (thí nghiệm H). Không trùng với các đề xuất ở đây. |
| Attention gate, Transformer, Mamba làm backbone | – | Đầu nằm gọn trong ảnh 512 px, CNN đã nhìn được toàn bộ đầu. Nên dùng cho phần so sánh kiến trúc, không phải đòn bẩy chính. `mamba_ssm` cũng khó cài trên Windows. |

## 8. Kế hoạch chạy thí nghiệm

### 8.1. Lệnh

**Colab:** mở `notebooks/hc18_dl_colab.ipynb`, ở ô 1 đặt `CONFIG_NAME = "unet_r34_psw"` (hoặc tên khác trong bảng
mục 1), rồi **Run all**. Kết quả của mỗi thí nghiệm nằm ở `dl_runs/<CONFIG_NAME>/` và `dl_reports/`, không ghi đè baseline.

**Máy có GPU (local), chạy cả ablation study bằng một lệnh:**

```bash
bash scripts/dl_ablation.sh
```

Lệnh này chạy lần lượt 8 run (baseline trước, đều bật độ bất định), rồi tạo `reports/tables/ablation.md`
(Δ ADF so với baseline trên cùng từng ảnh, CI95 bootstrap theo mã khám, p Wilcoxon) và `reports/ablation_results.zip`.
Hướng dẫn cho người chạy hộ: [HUONG_DAN_MAY_TRAM.md](HUONG_DAN_MAY_TRAM.md).

Chạy riêng một thí nghiệm:

```bash
bash scripts/dl.sh all --config unet_r34_psw
```

Thay `unet_r34_psw` bằng tên thí nghiệm khác. Có thể chạy từng phần, ví dụ `bash scripts/dl.sh train --config unet_r34_full --folds 0,1`.

**Lấy độ bất định cho run baseline đã có:** xoá `fold*/oof.csv` của run `unet_r34`, rồi chạy
`bash scripts/dl.sh train predict.uncertainty=true` (hoặc trên Colab: `TASK = "train"`,
`OVERRIDES = ["predict.uncertainty=true"]`). Các fold đã train được bỏ qua, chỉ chạy lại phần đánh giá, rồi chạy `report`.

### 8.2. Thứ tự và thời gian

Mỗi config 5 fold mất khoảng 1,5–2 giờ trên T4 (20 phút một fold). Thứ tự đề xuất:

```mermaid
flowchart LR
    B["Baseline<br/>unet_r34<br/>1,87 mm"] --> E1["E1 psw"]
    E1 --> E2["E2 hcloss"]
    E2 --> E3["E3 ellipse"]
    B --> E4["E4 levelset"]
    B --> E5["E5 film"]
    B --> E6["E6 usaug"]
    E3 --> SEL{"Giữ các thay đổi<br/>có cải thiện"}
    E4 --> SEL
    E5 --> SEL
    E6 --> SEL
    SEL --> F["Mô hình cuối<br/>(sửa unet_r34_full)"]
    F --> T["Nộp tập test"]
```

- E1 → E2 → E3 là một chuỗi cộng dồn, vì E2 và E3 đều đo bằng mm nên cần E1 đi trước.
- E4, E5, E6 mỗi cái chỉ thêm một thay đổi so với baseline.
- Nếu thiếu thời gian, ưu tiên **E1, E2, E6**: đây là các thay đổi nhắm thẳng vào T3 và vào ca khó.

### 8.3. So sánh công bằng

- Cùng `configs/splits/folds_v1.csv` và cùng seed, nên mỗi ảnh được dự đoán bởi mô hình cùng fold ở mọi thí nghiệm.
- Không chọn checkpoint theo fold kiểm định (code đã dùng trọng số epoch cuối).
- **So sánh theo cặp ảnh:** `python -m hc18.dl.ablation` (được `dl_ablation.sh` gọi ở cuối) ghép
  `<run>_per_image.csv` với baseline theo `filename`, tính hiệu `adf_mm` trên cùng từng ảnh, CI95 bootstrap theo
  `group` (mã khám) và p Wilcoxon. Khác biệt khoảng 0,05 mm có thể chỉ là nhiễu do seed.
- **Baseline phải train trên cùng máy:** khác GPU thì kết quả có thể lệch một chút, nên `dl_ablation.sh` train lại
  cả `unet_r34`.
- Báo cáo đủ các chỉ số: ADF (trung bình, trung vị, P95), DF, Dice, HD, % ảnh sai trên 10 mm, ADF theo T1/T2/T3,
  và các chỉ số bất định (mục 6).

Bảng để điền sau khi chạy:

| Thí nghiệm | ADF (mm) | T1 / T2 / T3 | Ảnh sai > 10 mm | Spearman bất định | ADF @ 90 % |
|---|---:|---|---:|---:|---:|
| Baseline `unet_r34` | 1,87 ± 1,83 | 1,48 / 1,65 / 3,35 | 2 | – | – |
| E1 `unet_r34_psw` | | | | | |
| E2 `unet_r34_hcloss` | | | | | |
| E3 `unet_r34_ellipse` | | | | | |
| E4 `unet_r34_levelset` | | | | | |
| E5 `unet_r34_film` | | | | | |
| E6 `unet_r34_usaug` | | | | | |
| E7 `unet_r34_full` | | | | | |

## 9. Các kiểm tra đã làm

- **37 unit test pass, 2 bị bỏ qua** (môi trường kiểm tra không có dữ liệu HC18 và scikit-learn), gồm 14 test mới
  trong `tests/test_dl.py`. `ruff check` sạch.
- **Chạy thử nguyên `scripts/dl_ablation.sh`** trên bộ HC18 giả (40 ảnh train có tên thật, nhãn chỉ có viền, 1 ảnh
  khác cỡ, 6 ảnh test; CPU, ảnh 192×128, 1 epoch): đủ 8 run, bảng ablation, file zip. Chạy lại thì bỏ qua đủ 40 fold
  đã train.
- **Lỗi có sẵn đã sửa** trong `measure.py`: RANSAC có thể trả về elip vô lý (1,2 triệu × 1,5 px, HC hàng chục mét) mà
  không bị kiểm tra. Giờ elip RANSAC chỉ được nhận nếu HC nằm trong `hc_range_mm` và tâm nằm trong ảnh; nếu không thì
  giữ elip moment và gắn cờ cần xem lại. Các ca RANSAC hợp lệ không bị ảnh hưởng. Các test chứng minh khi tắt hết tuỳ chọn thì
  hành vi giống hệt bản cũ:
  - loss mặc định bằng đúng BCE + Dice cũ;
  - augmentation giữ nguyên chuỗi số ngẫu nhiên;
  - FiLM và CoordConv lúc khởi tạo không đổi đầu ra;
  - độ bất định không đổi xác suất;
  - mạng mặc định vẫn có 24 436 369 tham số.
- **Chạy thử end-to-end cả 8 config** trên 12 ảnh giả 96×144, 2 epoch, CPU: train → đánh giá out-of-fold → độ bất định
  → báo cáo và hình đều chạy hết. Con số ADF của lần chạy này vô nghĩa.
- **Notebook Colab sinh lại** bằng `bash scripts/build_colab_notebook.sh`: mọi ô đúng cú pháp, mã nhúng có
  `losses.py` và 8 config, mọi config nạp được từ bản mã nhúng.
- **Chưa làm:** train trên dữ liệu thật (theo quy định, không train trên laptop của nhóm), và chạy `dl_smoke.sh`
  với dữ liệu HC18 thật.

## 10. Vị trí trong code

| Thành phần | File |
|---|---|
| Loss mới, moment mềm, render elip, hàm mức | `src/hc18/dl/losses.py` |
| CoordConv, FiLM, kênh phụ | `src/hc18/dl/model.py` |
| Bóng âm, speckle, trả về zoom | `src/hc18/dl/augment.py` |
| mm/pixel đầu vào mạng | `src/hc18/dl/data.py::Cached.mm_per_network_px` |
| Vòng train, độ bất định khi suy luận | `src/hc18/dl/train.py` |
| Chỉ số và hình độ bất định | `src/hc18/dl/report.py` |
| `extends:` trong config, kiểm tra khoá lạ | `src/hc18/dl/config.py` |
| `--config <tên>` | `src/hc18/dl/__main__.py` |
| Config thí nghiệm | `configs/dl/unet_r34_*.yaml` |
| Chạy cả ablation, bảng so sánh | `scripts/dl_ablation.sh`, `src/hc18/dl/ablation.py` |
| Notebook Colab (sinh tự động) | `scripts/build_colab_notebook.py` → `notebooks/hc18_dl_colab.ipynb` |
| Test | `tests/test_dl.py` |
