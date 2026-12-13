# Tài liệu tham khảo: đo chu vi đầu thai nhi (HC)

Tổng hợp ngày 01/12/2026, cập nhật ngày 09/12/2026. Gồm các phần:

1. [Agent Claude tìm](#1-agent-claude-tìm)
2. [Codex tìm](#2-codex-tìm) (`gpt-6.2-sol`, effort medium, chạy độc lập)
3. [Audit](#3-audit): đối chiếu, sửa lỗi, danh sách chốt. **Khi trích dẫn, chỉ dùng số liệu theo phần 3.**
4. [Đối thủ cho sweep](#4-đối-thủ-cho-sweep-không-giới-hạn-được-dùng-dl): model không giới hạn (được dùng DL) sẽ chạy thật để so với model của nhóm
5. [Trang chi tiết từng mô hình](#5-trang-chi-tiết-từng-mô-hình): EDA, kích thước dữ liệu từng bước, sơ đồ kiến trúc

**HC18 là gì?** Bộ dữ liệu công khai của [HC18 Grand Challenge](https://hc18.grand-challenge.org/) (Radboud, 2018): 999 ảnh siêu âm 2D đầu thai nhi có nhãn (đường viền ellipse và HC tính bằng mm) và 335 ảnh test bị ẩn nhãn, phải nộp lên trang cuộc thi để biết điểm. Vì mọi bài dùng chung bộ này, kết quả trên 335 ảnh test chính thức so sánh trực tiếp được với nhau.

Ký hiệu: **ADF** = sai số tuyệt đối HC (mm); **DF** = sai số có dấu (mm); **DSC** = Dice (%); **HD** = Hausdorff (mm).

## 1. Agent Claude tìm

Hai agent: một tìm phương pháp cổ điển, một tìm số liệu trên HC18. Phần này ghi lại kết quả **thô**.

### 1.1 Phương pháp cổ điển (không deep learning)

| ID | Bài | DOI | Pipeline | Dữ liệu | Số liệu agent báo | Cài lại |
|---|---|---|---|---|---|---|
| C1 | van den Heuvel 2018, PLoS ONE | [10.1371/journal.pone.0200412](https://doi.org/10.1371/journal.pone.0200412) | Haar → Random Forest → Hough → DP tọa độ cực → fit ellipse | HC18 999/335 | ADF 2,8±3,3; DF 0,6±4,3; HD 2,0±1,6; DSC 97,0±2,8 | Vừa |
| C2 | Li J. 2018, IEEE JBHI | [10.1109/JBHI.2017.2703890](https://doi.org/10.1109/JBHI.2017.2703890) | RF định vị (prior tuổi thai, độ sâu quét) → phase symmetry → ElliFit | Riêng, 145 ảnh test | Sai số trung bình 1,7 mm | Vừa (HC18 không có prior đó) |
| C3 | Foi 2014, Comput Med Imaging Graph | [10.1016/j.compmedimag.2014.09.006](https://doi.org/10.1016/j.compmedimag.2014.09.006) | Mẫu vành ellipse Difference-of-Gaussians, tối ưu Nelder–Mead đa tỉ lệ ([code MATLAB](https://webpages.tuni.fi/foi/dogell/), phi thương mại) | ISBI-2012, 90 ảnh | DF −2,01±3,29; HD 2,16±1,44; DSC 97,80±1,04 | Dễ–vừa |
| C4 | Rueda 2014, IEEE TMI (bài challenge) | [10.1109/TMI.2013.2276943](https://doi.org/10.1109/TMI.2013.2276943) | Đánh giá 5 phương pháp đầu thai nhi | ISBI-2012 | (nguồn của C3, C5–C8) | — |
| C5 | Ciurte 2014 | [10.1371/journal.pone.0100972](https://doi.org/10.1371/journal.pone.0100972) | Đồ thị patch + continuous min-cut (bán tự động) | ISBI-2012 | DF 11,93±5,32; HD 4,6±1,64; DSC 94,45±1,57 | Vừa |
| C6 | Stebbing & McManigle 2012, Challenge US (ISBI) | không có DOI | Feature asymmetry → boundary fragment model → RF | ISBI-2012 | DF −3,46±4,06; HD 2,59±1,14; DSC 97,23±0,77 | Khó |
| C7 | Sun 2012, Challenge US (ISBI); nền tảng: [Sun & Pallottino 2003](https://doi.org/10.1016/S0031-3203(02)00085-7) | như cột trái | Tọa độ cực → circular shortest path → fit ellipse bền vững | ISBI-2012 | DF 3,83±5,66; HD 3,02±1,55; DSC 96,97±1,07 | Dễ |
| C8 | Ponomarev 2012, Challenge US (ISBI) | không có DOI | Đa ngưỡng → lọc hình dạng → chấm điểm ellipse | ISBI-2012 | DF 16,39±24,88; HD 6,87±9,82; DSC 92,53±10,22 | Dễ |
| C9 | Carneiro 2008, IEEE TMI | [10.1109/TMI.2008.928917](https://doi.org/10.1109/TMI.2008.928917) | Haar + probabilistic boosting tree | Riêng | HC 4,80±4,73 và 5,07±5,42 (2 tập) | Khó |
| C10 | Lu 2005, Ultrasound Med Biol | [10.1016/j.ultrasmedbio.2005.04.002](https://doi.org/10.1016/j.ultrasmedbio.2005.04.002) | Iterative randomized Hough transform | Riêng, 217 ảnh | HC −0,52 %; phát hiện 214/217 | Dễ |
| C11 | Jardim & Figueiredo 2005, Ultrasound Med Biol | [10.1016/j.ultrasmedbio.2004.11.003](https://doi.org/10.1016/j.ultrasmedbio.2004.11.003) | Active contour hợp lý cực đại, mô hình Rayleigh | Tổng hợp + thật | Định tính | Vừa |
| C12 | Zhang L. 2016, Phys Med Biol | [10.1088/0031-9155/61/3/1095](https://doi.org/10.1088/0031-9155/61/3/1095) | Texton + SVM/RF → fit ellipse | Riêng, nhỏ | MSD 1,46; ASD 0,53 | Vừa |
| C13 | Ni 2013, ISBI | [10.1109/ISBI.2013.6556589](https://doi.org/10.1109/ISBI.2013.6556589) | Haar + AdaBoost → biên local phase → ellipse | Riêng, 175 test | DF 2,86 mm (1,6 %) | Vừa |
| C14 | Satwika 2014, ICACSIS | [10.1109/ICACSIS.2014.7065898](https://doi.org/10.1109/ICACSIS.2014.7065898) | Randomized Hough + PSO | Riêng, 72 ảnh | ADF 14,6 | Dễ |
| C15 | Rajinikanth 2019, Procedia CS | [10.1016/j.procs.2019.05.028](https://doi.org/10.1016/j.procs.2019.05.028) | Otsu đa ngưỡng (Jaya) + Chan–Vese | Tập con HC18 | Độ tương đồng > 88,5 % | Dễ |

### 1.2 Số liệu công bố trên HC18 (chủ yếu deep learning)

| Bài | DOI | ADF | DF | DSC | HD | Giao thức agent ghi |
|---|---|---|---|---|---|---|
| Hekal 2025, BSPC (SAP-UNet) | [10.1016/j.bspc.2024.107434](https://doi.org/10.1016/j.bspc.2024.107434) | 1,11±1,3 | −0,08±1,2 | 98,02±0,8 | 1,20±0,68 | Chưa rõ cách chia |
| Dubey 2024, J Imaging Inform Med | [10.1007/s10278-023-00908-8](https://doi.org/10.1007/s10278-023-00908-8) | 1,67 | – | 98,86 | – | Chưa rõ |
| Yang C. 2022, Comput Biol Med (FDB-Net) | [10.1016/j.compbiomed.2022.105801](https://doi.org/10.1016/j.compbiomed.2022.105801) | 1,75±1,60 | 0,08±2,37 | 97,98±1,30 | 1,20±0,68 | Chưa nêu trong abstract |
| Zeng Y. 2021, J Digit Imaging (DAG V-Net) | [10.1007/s10278-020-00410-5](https://doi.org/10.1007/s10278-020-00410-5) | 1,77±1,70 | 0,09±2,45 | 97,93±1,25 | 1,27±0,80 | Chính thức |
| Li P. 2020, Med Biol Eng Comput | [10.1007/s11517-020-02242-5](https://doi.org/10.1007/s11517-020-02242-5) | 1,81 | – | 97,90 | 1,22 | Số trích lại từ bài khác |
| Alzubaidi 2022, Diagnostics | [10.3390/diagnostics12092229](https://doi.org/10.3390/diagnostics12092229) | 1,87 | – | 97,16 | 1,67 | Chính thức |
| Skeika 2020, IEEE Access | [10.1109/ACCESS.2020.3032376](https://doi.org/10.1109/ACCESS.2020.3032376) | 1,89 | – | 97,91 | – | Số trích lại |
| Fiorentino 2021, CMPB | [10.1016/j.cmpb.2020.105771](https://doi.org/10.1016/j.cmpb.2020.105771) | 1,90±1,76 | – | 97,75±1,32 | 1,32 | Chính thức |
| Moccia 2021, IJCARS | [10.1007/s11548-021-02430-0](https://doi.org/10.1007/s11548-021-02430-0) | 1,95±1,92 | −0,31±2,73 | 97,90±1,11 | 1,45±0,24 | Chính thức |
| Zeng W. 2022, Med Phys | [10.1002/mp.15700](https://doi.org/10.1002/mp.15700) | 1,97±1,89 | – | 97,61±1,72 | – | Test HC18 |
| Yang C. 2022, Front Med (RDHCformer) | [10.3389/fmed.2022.848904](https://doi.org/10.3389/fmed.2022.848904) | 1,97±1,89 | 0,11±2,71 | – | – | Mơ hồ |
| Sobhaninia 2019, EMBC | [10.1109/EMBC.2019.8856981](https://doi.org/10.1109/EMBC.2019.8856981) | 2,12±1,87 | 1,13±2,69 | 96,84±2,89 | 1,72±1,39 | Mâu thuẫn trong bài |
| Al-Bander 2020, MIUA | [10.1007/978-3-030-39343-4_12](https://doi.org/10.1007/978-3-030-39343-4_12) | 2,33±2,21 | 1,49±2,85 | 97,73±1,32 | 1,39±0,82 | Số trích lại |
| Rong 2019, Biomed Opt Express | [10.1364/BOE.10.003800](https://doi.org/10.1364/BOE.10.003800) | 2,45±2,55 | −1,05±3,38 | 95,49±4,11 | 2,44±1,96 | Chính thức |
| van den Heuvel 2018 (không DL) | [10.1371/journal.pone.0200412](https://doi.org/10.1371/journal.pone.0200412) | 2,8±3,3 | 0,6±4,3 | 97,0±2,8 | 2,0±1,6 | Chính thức |

Agent đánh dấu **không so sánh được**: Zhang J. 2022 ([J Imaging](https://doi.org/10.3390/jimaging8020023), chia riêng 600/199/200, MAE 1,08±1,25), L-FUSION ([arXiv 2503.05245](https://arxiv.org/abs/2503.05245)), ERSR ([10.1109/JBHI.2025.3602655](https://doi.org/10.1109/JBHI.2025.3602655)), FetSAM ([10.1109/OJEMB.2024.3382487](https://doi.org/10.1109/OJEMB.2024.3382487)), Attention-ResUNet ([arXiv 2604.18148](https://arxiv.org/abs/2604.18148)), SonoBase ([arXiv 2609.19230](https://arxiv.org/abs/2609.19230)), Gao 2026 ([arXiv 2610.40710](https://arxiv.org/abs/2610.40710)).

## 2. Codex tìm

Kết quả **thô** của Codex.

### 2.1 Phương pháp cổ điển

| ID | Bài | Nguồn Codex mở | Phương pháp | Giao thức | Số liệu Codex báo |
|---|---|---|---|---|---|
| X1 | van den Heuvel 2018 | [PMC6107118](https://pmc.ncbi.nlm.nih.gov/articles/PMC6107118/) | Haar RF → Hough → DP → ellipse | HC18 chính thức | System C theo tam cá nguyệt: ADF 3,1 / 2,4 / 4,8 |
| X2 | Zumarsyah 2024, IEEE TENCON | [10.1109/TENCON61640.2024.10903012](https://doi.org/10.1109/TENCON61640.2024.10903012) | Làm mờ → biên → randomized Hough → Ramanujan | HC18, tinh chỉnh **và** đánh giá trên cùng 999 ảnh | ADF 7,24±12,28; Dice 0,93; HD 3,88±4,17 |
| X3 | Yang X. 2020, BIO Integration | [10.15212/bioi-2020-0016](https://doi.org/10.15212/bioi-2020-0016) | Structured random forest + auto-context | Riêng, 236 test | DSC 95,5±2,9 |
| X4 | Rajinikanth 2019 | [10.1016/j.procs.2019.05.028](https://doi.org/10.1016/j.procs.2019.05.028) | Jaya + Otsu + Chan–Vese | Tập con HC18 75/25, số trung bình là trên ảnh train | Dice 0,9317 |
| X5 | Li J. 2018 | [PubMed 28504954](https://pubmed.ncbi.nlm.nih.gov/28504954/) | RF + phase symmetry + ElliFit | 145 ảnh | 1,7 mm |
| X6 | Foi 2014 | [preprint](https://webpages.tuni.fi/foi/dogell/ultrasound_dogell_cmig_preprint.pdf) | DoG trên đường ellipse | ISBI-2012 | DSC 97,73±0,89; MSD 2,26±1,47 |
| X7 | Ciurte 2014 | [PMC4091944](https://pmc.ncbi.nlm.nih.gov/articles/PMC4091944/) | Patch + min-cut | 22 ảnh | Chỉ bảng 6 ví dụ HC |
| X8 | Namburete & Noble 2013, ISBI | [10.1109/ISBI.2013.6556576](https://doi.org/10.1109/ISBI.2013.6556576) | Superpixel SLIC + RF | INTERGROWTH-21st | Precision 99,01 %; recall 98,11 % |
| X9 | Lu 2005 | [PubMed 15972198](https://pubmed.ncbi.nlm.nih.gov/15972198/) | IRHT | 217 ảnh | HC −0,52 %; giới hạn đồng thuận 95 %: −5,50 đến 4,45 % |

### 2.2 Số liệu trên HC18

| Bài | ADF | DF | DSC | HD | Giao thức Codex ghi |
|---|---|---|---|---|---|
| Fiorentino 2021 | 1,90±1,77 (abstract: ±1,76) | 0,21±2,58 | 97,76±1,32 | 1,32±0,73 | Chính thức |
| Moccia 2021 | 1,95±1,92 | −0,31±2,73 | 97,90±1,11 | 1,45±0,24 | Chính thức |
| Zeng W. 2022 | 1,97±1,89 | – | 97,61±1,72 | – | Test 335 |
| Zeng Y. 2021 ([code](https://github.com/xiaojinmao-code/DAG-V-Net)) | 1,77±1,69 | 0,09±2,45 | 97,93 | 1,29±0,79 | Bài ghi n = 355, chưa rõ |
| Chen 2025, ICANN, Swin-DAG-VNet ([10.1007/978-3-032-04546-1_9](https://doi.org/10.1007/978-3-032-04546-1_9)) | 1,78±1,71 | 0,11±2,47 | 97,92±1,25 | 1,27±0,80 | Chia 75/25, chưa rõ |
| Hekal 2025 | 1,11±1,3 | −0,08±1,2 | 98,02±0,8 | 1,20±0,68 | Chưa rõ |
| Sobhaninia 2019 | 2,12±1,87 | 1,13±2,69 | 96,84±2,89 | 1,72±1,39 | Mâu thuẫn |
| Zhang J. 2022 | 1,08±1,25 | – | 98,80±0,9 | – | Chia riêng 600/199/200 |

## 3. Audit

### 3.1 Cách kiểm tra

- **DOI:** các DOI ở bảng 1.1, 1.2 (trừ các bài trong đoạn "không so sánh được") và bốn DOI tra thêm cho Codex được đối chiếu tên bài, tác giả, nơi đăng qua Crossref. Tất cả khớp.
- **Số liệu:** mình mở lại bảng toàn văn của bài HC18 (PMC6107118), bảng HC của Ciurte (PMC4091944), preprint của Foi, và abstract qua Europe PMC / OpenAlex.
- Bảng xếp hạng grand-challenge: đọc ngày 09/12/2026, xem mục 3.5.

Mức tin cậy: ✅ mình đã đối chiếu với nguồn gốc · 🔶 hai bên tìm độc lập và khớp nhau · ⚪ chỉ một bên, mình chưa kiểm tra · ⚠️ có dấu hiệu đáng ngờ hoặc không so sánh được.

### 3.2 Chỗ hai bên lệch nhau và kết luận

| Vấn đề | Kết luận |
|---|---|
| Foi: DSC 97,80 (Claude) và 97,73 (Codex) | **Cả hai đúng.** Preprint ghi 97,80±1,04, HD 2,16 là bản nộp challenge; 97,73±0,89, MSD 2,26 là bản tăng tốc. So với challenge thì dùng 97,80. |
| Ciurte: DF 11,93 (Claude) và "22 ảnh" (Codex) | Số 11,93 / 4,6 / 94,45 là **kết quả challenge ISBI-2012** (đã khớp bảng so sánh trong bài HC18), **không phải** từ bài PLoS ONE của Ciurte. Bài PLoS ONE dùng 22 ảnh thai. Khi trích số challenge, trích Rueda 2014. |
| DAG V-Net: HD 1,27±0,80 và 1,29±0,79 | Abstract: ADF 1,77±1,69, DF 0,09±2,45, DSC 97,93, **HD 1,29±0,79**. Dùng số abstract. 1,27±0,80 có thể từ bảng trong bài, chưa kiểm tra. |
| Claude: "không có bài không-DL 2019–2026 báo cáo đầy đủ trên HC18" | **Sai một phần.** Codex tìm được Zumarsyah 2024 (X2), abstract khớp: ADF 7,24, Dice 0,93, HD 3,88. Nhưng tinh chỉnh và đánh giá trên cùng ảnh train, không phải tập test. |
| FDB-Net và Hekal cùng HD **1,20±0,68** | ⚠️ Trùng cả trung bình lẫn độ lệch chuẩn. Số của FDB-Net khớp abstract; số HD của Hekal chưa kiểm tra được (không có abstract). Không trích HD của Hekal trước khi đọc bài. |
| Hekal ADF 1,11 | ⚠️ Thấp hơn hẳn các bài khác, cách chia dữ liệu chưa rõ. **Không coi là SOTA.** |
| Bài HC18, tam cá nguyệt 3 | Hai bảng trong chính bài báo ghi khác nhau: HD 3,3 / DSC 97,2 (bảng so hệ thống) và 3,1 / 97,3 (bảng train–test). ADF 4,8 giống nhau. |
| Số ảnh test "355" trong vài bài | Đúng là **335**. |

### 3.3 Mốc so sánh chốt

**Phương pháp không DL trên HC18:**

| Phương pháp | Đánh giá trên | ADF | DF | DSC | HD | Tin cậy |
|---|---|---|---|---|---|---|
| van den Heuvel 2018, System C | test 335 | **2,8±3,3** | 0,6±4,3 | 97,0±2,8 | 2,0±1,6 | ✅ |
| – tam cá nguyệt 1 | test | 3,1±5,2 | −0,3±6,1 | 94,4±5,5 | 1,7±2,3 | ✅ |
| – tam cá nguyệt 2 | test | 2,4±2,4 | 0,8±3,3 | 97,6±1,4 | 1,8±1,3 | ✅ |
| – tam cá nguyệt 3 | test | 4,8±3,4 | 0,6±5,9 | 97,2±1,2 | 3,3±1,6 | ✅ |
| Bác sĩ/người đo thứ hai (T1 / T2 / T3) | test | 1,8 / 3,7 / 5,4 | – | – | – | ✅ |
| Zumarsyah 2024 | train 999 (tinh chỉnh trên cùng ảnh) | 7,24 | – | 93 | 3,88 | ✅ abstract |

**Deep learning, số đã công bố** (các model có code sẽ được chạy lại thật trong `compare/`, xem phần 4):

| Phương pháp | ADF | Tin cậy | Ghi chú |
|---|---|---|---|
| FDB-Net 2022 | 1,75±1,60 | ✅ bảng xếp hạng | Test chính thức, hạng 15 |
| DAG V-Net 2021 | 1,77±1,69 | ✅ bảng xếp hạng | Test chính thức, hạng 21–27 (nhiều lần nộp) |
| Alzubaidi 2022 | 1,87 | ✅ abstract | Agent Claude ghi: nộp challenge |
| Fiorentino 2021 | 1,90±1,76 | ✅ abstract | Chính thức 🔶 |
| Moccia 2021 | 1,95±1,92 | ✅ abstract | Chính thức 🔶 |
| Zeng W. 2022 | 1,97±1,89 | ✅ abstract | Test HC18 |
| Dubey 2024 | 1,67 | ✅ abstract | ⚠️ Chưa rõ cách chia; không có trên bảng xếp hạng |
| Hekal 2025 | 1,11±1,3 | 🔶 | ⚠️ Xem 3.2; không có trên bảng xếp hạng |

Câu viết an toàn cho báo cáo: *"Các phương pháp deep learning đánh giá trên tập test chính thức báo cáo ADF khoảng 1,75–1,97 mm; baseline cổ điển của HC18 là 2,8 mm. Trên bảng xếp hạng (09/12/2026), ngoài ba bài nộp 0,74–0,81 mm của cùng một tài khoản, kết quả tốt nhất là 1,69 mm."*

**ISBI-2012 (dữ liệu khác, chỉ để mô tả liên quan):** số của Foi, Ciurte, Stebbing, Sun, Ponomarev ở bảng 1.1 đã khớp bảng so sánh trong bài HC18 ✅. Không so trực tiếp với kết quả trên HC18.

**Bài khác đã khớp abstract:** Li J. 2018 (1,7 mm, 145 ảnh riêng), Lu 2005 (HC −0,52 %), Zhang L. 2016 (MSD 1,46).

**Chưa kiểm tra số liệu** (⚪ hoặc 🔶): Carneiro, Jardim, Ni, Yang X., Namburete, Chen, Li P., Skeika, Al-Bander, Rong, RDHCformer, Sobhaninia, Zhang J., Rajinikanth (Dice), và nhóm arXiv.

### 3.4 Baseline cổ điển nên cài vào `src/` để sweep

Đây là các đối thủ **cùng điều kiện** (không DL). Đối thủ không giới hạn nằm ở phần 4.

**Chưa baseline nào dưới đây được cài đầy đủ.** Chúng chạy cùng 5 fold (`configs/splits/folds_v1.csv`) với model của nhóm.

| Ưu tiên | Baseline | Đại diện cho | Đã có trong repo | Còn thiếu | Config đề xuất |
|---|---|---|---|---|---|
| 1 | van den Heuvel 2018 | Bản đồ pixel học được + DP | Random Forest, Hough, DP, fit ellipse | Đặc trưng Haar tính theo mm, DP hai lượt, chọn giữa 3 pipeline theo kích thước đầu | `experiment=bl_vdh2018` |
| 2 | Sun (circular shortest path) | Đường đi ngắn nhất, không huấn luyện | DP tọa độ cực | CSP đúng nghĩa, offset mép ngoài | `experiment=bl_csp` |
| 3 | Lu 2005 (IRHT) | Hough | – | IRHT | `experiment=bl_irht` |
| 4 | Foi 2014 (DoGEll) | Tối ưu mẫu hình | – | Viết lại bằng Python (code gốc MATLAB, phi thương mại: không chép code) | `experiment=bl_dogell` |
| 5 | Otsu + Chan–Vese (kiểu Rajinikanth) | Sàn thuần xử lý ảnh | – | Pipeline ngưỡng + level set | `experiment=bl_chanvese` |

Quy tắc so sánh:

- Cùng fold, cùng metric; mỗi baseline được tinh chỉnh với ngân sách tương đương, chỉ trên phần train của fold.
- Ghi rõ là **bản cài lại**; kết quả CV nội bộ không thay cho số đã công bố trên test.
- Baseline không cần huấn luyện cần một nhánh riêng trong `pipeline/runner.py` (hiện runner luôn huấn luyện bộ phân loại pixel).
- Khi cài xong, gom vào `configs/grids/compare_baselines.yaml` và chạy bằng `bash scripts/run_grid.sh`.

### 3.5 Bảng xếp hạng chính thức

Nguồn: [HC18 leaderboard](https://hc18.grand-challenge.org/evaluation/challenge/leaderboard/), đọc ngày 09/12/2026, 2.277 bài nộp. Số là trung bình ± độ lệch chuẩn trên 335 ảnh test.

| Hạng | Tài khoản, ngày nộp | ADF (mm) | DF (mm) | Dice (%) | HD (mm) | Phương pháp (theo ghi chú của người nộp) |
|---:|---|---|---|---|---|---|
| 1, 1, 3 ⚠️ | karanchand2525, 06/2023 | 0,74±0,73 (×2); 0,81±1,26 | 0,14; 0,21 | 99,43; 99,41 | 0,39; 0,41 | nnU-Net, 1 fold và 5 fold |
| 4 | shubham25, 06/2026 | **1,69±1,60** | 0,28±2,31 | 98,14±0,99 | 1,14±0,62 | Ensemble 25 mô hình, EfficientNet-B4/B5 |
| 5 | sora., 10/2026 | 1,71±1,63 | 0,21±2,35 | 98,20±0,97 | 1,12±0,64 | Ensemble 10 U-Net/EfficientNet-B4, TTA |
| 7 | THU_XBSJ, 08/2019 | 1,72±1,55 | −0,05±2,31 | 98,10±0,93 | 1,17±0,64 | Attention U-Net |
| 10 | pranta, 11/2026 | 1,72±1,68 | 0,07±2,41 | 98,12±1,08 | 1,14±0,68 | nnU-Net |
| 15 | YCR, 11/2021 | 1,75±1,60 | 0,08±2,37 | 97,98±1,30 | 1,20±0,68 | FDB-Net |
| 17 | DGUT_luli, 02/2025 | 1,76±1,74 | 0,13±2,47 | 98,06±1,06 | 1,18±0,71 | YOLOv11 + MedSAM |
| 21 | dearxiaojinmao, 02/2020 | 1,77±1,70 | 0,09±2,45 | 97,93±1,25 | 1,27±0,80 | DAG V-Net |

- **Ba bài đầu bảng là ngoại lệ chưa giải thích được.** Cùng phương pháp nnU-Net, tài khoản khác đạt 1,72–1,78. Chưa tìm thấy bài báo đi kèm. Không dùng làm mốc chính, nhưng phải nhắc tới khi nói về thứ hạng.
- **Từ hạng 4 đến hạng 60 chỉ cách nhau 0,11 mm** (1,69–1,80).
- Khoảng 457 bài nộp dưới 2,0 mm và 1.255 bài dưới 2,8 mm; trung vị 2,55 mm.
- ELLIPSE-YOLO tự nhận 1,56 mm, hạng 4: không có trên bảng tại ngày đọc.
- Sai lệch có dấu của nhóm đầu gần 0, nên sai số còn lại chủ yếu là ngẫu nhiên (độ lệch chuẩn khoảng 2,3–2,5 mm).

## 4. Đối thủ cho sweep (không giới hạn, được dùng DL)

> **Cập nhật 09/12/2026:** giảng viên đã cho phép dùng DL cho cả model của nhóm. Danh sách rút gọn ở mục 4.0 thay cho thứ tự ưu tiên ở 4.1. Chưa model nào được tải về hay chạy.

### 4.0 Danh sách rút gọn và kiểm tra rò rỉ

| Model | Vai trò | Đã học trên HC18? | Sai số HC và cách đánh giá |
|---|---|---|---|
| U-Net ResNet-34 ImageNet ([smp](https://github.com/qubvel-org/segmentation_models.pytorch), MIT) | Nền của model đề xuất | Không | 2,35 mm, 200 ảnh tách từ train, 256×256 ([FETALFusion](https://arxiv.org/abs/2610.17951), bản thảo). Mã nguồn chia ngẫu nhiên theo từng ảnh, không theo mã số ⚠️ |
| DINOv2-small tinh chỉnh ([fetalseg](https://github.com/mohammed-mrabet/fetalseg), MIT, không kèm trọng số) | Đối thủ dùng foundation model | Không | 1,76±1,64 mm, 5 fold, 999 ảnh; T1/T2/T3 1,33/1,58/3,08. Tính lại từ file dự đoán của tác giả ✅. Dự án cá nhân; chọn epoch trên chính fold chấm ⚠️ |
| nnU-Net v2 ResEnc-M 2D | Đối thủ chính | Không | 1,72 mm trên test chính thức (hạng 10, mục 3.5). Theo bài SonoBase: 2,83 mm, 201 ảnh tách từ train; 2,31 nếu bỏ một ca sai 108 mm ([SonoBase](https://arxiv.org/abs/2609.19230), bản thảo, công thức chu vi khác) |
| SonoBase (trọng số CC BY-NC 4.0) | Chỉ trích số | **Có** | 1,81 mm (box) / 2,49 mm (điểm), prompt lấy từ nhãn |
| UltraSam (CC BY-NC-SA 4.0) | Loại | **Có, 999 ảnh** ([bài báo](https://arxiv.org/abs/2411.16222), bảng 1) | Không có |
| SAMUS; bản tự động là AutoSAMUS | Dự phòng | Không (US30K gồm TN3K, DDTI, TG3K, BUSI, UDIAT, CAMUS, HMC-QU) | Không có |
| FetalCLIP (CC BY-NC 4.0) | Dự phòng | Không (học trước trên dữ liệu bệnh viện riêng và sách, theo bài báo) | Chỉ có Dice 97,92 %. File chia dữ liệu có 18 mã số nằm ở cả test và train/val ⚠️ |
| DAG V-Net (không license, TensorFlow 1) | Chỉ trích số | Không có trọng số | Xem 3.3 |

Quyết định của nhóm (01/12/2026):

- **Model của nhóm:** không deep learning, nằm trong `src/hc18`. *(Cập nhật 14/12/2026: giảng viên đã cho dùng học sâu, và pipeline cổ điển cho ADF 16,7 mm trên 5 fold. Model chính của nhóm nay là U-Net ResNet-34 trong `src/hc18/dl`. Các đối thủ dưới đây vẫn giữ nguyên vai trò.)*
- **Đối thủ:** không giới hạn, chọn các model mạnh nhất có code chạy được.
- **Giáo viên đồng ý:** *"Nên có so sánh model của em (không dùng DL) với các model SOTA (không có limit)"*.
- **Chỗ đặt code:** đối thủ chạy trong thư mục riêng **`compare/`**, có môi trường riêng (torch, GPU). Test `test_deep_learning_imports_only_in_hc18_dl` chỉ cho phép import thư viện học sâu trong `src/hc18/dl`.

### 4.1 Danh sách đối thủ

Chỉ chọn model **có code công khai**. Các repo đã được kiểm tra tồn tại qua GitHub API ngày 01/12/2026. Paper không có code (Hekal, FDB-Net, Fiorentino...) chỉ so bằng số đã công bố (mục 3.3).

| Nhóm | Model | Code | Vì sao chọn | Số công bố trên HC18 |
|---|---|---|---|---|
| A, bắt buộc | **nnU-Net v2**, cấu hình 2D (thử thêm preset ResEnc) | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet), Apache-2.0 | Chuẩn mạnh nhất cho phân vùng y tế, tự cấu hình. Nhiều bài "SOTA" khó thắng nó khi chạy đúng cách | Chưa có bài HC18 đã kiểm tra |
| A | **U-Net + fit ellipse** (encoder ResNet34 pretrained ImageNet) | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), MIT | Baseline DL cơ bản, nhẹ, dễ giải thích | Nhiều biến thể khoảng 1,9–2,3 mm |
| A | **DAG V-Net** | [xiaojinmao-code/DAG-V-Net](https://github.com/xiaojinmao-code/DAG-V-Net) (có `main.py`, `model/`; **chưa có license**) | Bài chuyên cho HC18, có code; chạy lại để đối chiếu với số công bố | ADF 1,77±1,69 ✅ |
| B, foundation | **SAMUS** (SAM cho siêu âm) | [xianlin7/SAMUS](https://github.com/xianlin7/SAMUS), MIT | SAM tinh chỉnh riêng cho siêu âm | Chưa có |
| B | **MedSAM** (tinh chỉnh) | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM), Apache-2.0 | Foundation model y tế phổ biến nhất | Chưa có |
| B | **FetalCLIP**: encoder + đầu phân vùng (probing) | [BioMedIA-MBZUAI/FetalCLIP](https://github.com/BioMedIA-MBZUAI/FetalCLIP) (có `zero_shot_hc18/`; license chưa rõ) | Foundation model chuyên siêu âm thai | Bài chỉ báo DSC ở chế độ probing, chưa có HC |
| C, tùy chọn | USFM | [openmedlab/USFM](https://github.com/openmedlab/USFM) (license chưa rõ) | Foundation model siêu âm tổng quát | Chưa có |

Lưu ý:

- **SAM/MedSAM/SAMUS cần prompt** (box hoặc điểm). Để so công bằng với hệ thống tự động, prompt phải **tự sinh**, ví dụ box toàn ảnh hoặc box từ một detector. Không dùng box lấy từ nhãn.
- **License:** DAG V-Net, FetalCLIP, USFM chưa ghi license rõ. Chỉ chạy để so sánh, không chép code vào repo; ghi nguồn trong báo cáo.
- **Ellipse và HC:** mọi model DL xuất mask → fit ellipse **bằng cùng hàm** `hc18.geometry.ellipse_fit.fit_direct` → HC bằng Ramanujan. Như vậy phần khác nhau chỉ là bước phân vùng.

### 4.2 Giao thức so sánh

1. **5 fold nội bộ** (`configs/splits/folds_v1.csv`), chung cho mọi model.
   - Model DL train trên 4 fold, dự đoán fold còn lại.
   - Tinh chỉnh chỉ trên phần train của từng fold.
   - Đây là bảng so sánh chính, có phân tích theo tam cá nguyệt.
2. **Tập test chính thức** (335 ảnh, nộp grand-challenge): chỉ nộp **model chốt** của nhóm và **1–2 đối thủ mạnh nhất** (ví dụ nnU-Net). Mục đích là đặt cạnh số đã công bố ở mục 3.3.
3. **Cùng một bộ metric:** đánh giá bằng `hc18.eval` (ADF, DF, median, P95, Dice, HD, tỉ lệ thất bại, thời gian chạy). Đối thủ ghi dự đoán theo cùng định dạng JSON ellipse như `src/hc18`.
4. **Báo cáo kèm:** số tham số, phần cứng (CPU hay GPU) và thời gian chạy mỗi ảnh. Đây là chỗ model cổ điển có lợi thế: chạy trên CPU và giải thích được.

### 4.3 Việc cần làm (chưa làm)

- [ ] `compare/` gồm `requirements.txt` riêng (torch, nnunetv2, segmentation-models-pytorch), script chuyển HC18 sang định dạng nnU-Net theo đúng `folds_v1.csv`, adapter xuất JSON ellipse.
- [ ] Chạy trên GPU: Colab/Kaggle (T4/P100) hoặc workstation. Laptop không có GPU NVIDIA nên không train được model DL.
- [ ] nnU-Net 2D × 5 fold. Mặc định 1000 epoch rất lâu; cân nhắc trainer 250 epoch và ghi rõ trong báo cáo.
- [ ] Một figure/bảng chung `compare_all` trong `viz/figures.py`, đọc kết quả của cả `src/hc18` và `compare/`.

## 5. Trang chi tiết từng mô hình

Mỗi thư mục có `README.md` (sơ đồ Mermaid, xem trực tiếp trên GitHub) và `index.html` (cùng nội dung, mở offline bằng trình duyệt). Chỉ sửa file Markdown, sau đó chạy `bash scripts/make_papers.sh` để sinh lại HTML.

| # | Mô hình | Loại | Đầu vào của mạng (kênh × cao × rộng) | Kết quả HC18 |
|---:|---|---|---|---|
| 1 | [van den Heuvel 2018](01-van-den-heuvel-2018/README.md) | Cổ điển | 1×540×800 | 2,8 mm (test) |
| 2 | [U-Net ResNet-34](02-unet-resnet34/README.md), nền của đề xuất | CNN | 3×352×512 | 2,35 mm (tách từ train, 256×256) |
| 3 | [FetalSeg, DINOv2](03-fetalseg-dinov2/README.md) | Transformer | 3×350×518 | 1,76 mm (5 fold) |
| 4 | [nnU-Net v2](04-nnunet-v2/README.md) | CNN tự cấu hình | 1×640×896 | 1,72 mm (test) |
| 5 | [DAG V-Net](05-dag-vnet/README.md) | CNN, attention | 1×512×768 | 1,77 mm (test) |
| 6 | [FETALFusion](06-fetalfusion/README.md) | CNN + Mamba | 1×256×256 | 2,61 mm (tách từ train) |
| 7 | [Efficient-UNet-scSE](07-efficient-unet-scse/README.md) | CNN, attention | 1×128×128 | Chưa có (dữ liệu khác) |
| 8 | [SonoBase](08-sonobase/README.md) | Foundation, từ SAM2 | 3×1024×1024 và hai bản nhỏ hơn | 1,81 mm (gợi ý từ nhãn) |
| 9 | [UltraSam](09-ultrasam/README.md) | Foundation, từ SAM | 3×1024×1024 | Không có |
| 10 | [SAMUS / AutoSAMUS](10-samus/README.md) | Foundation, từ SAM | 3×256×256 | Không có |
| 11 | [FetalCLIP](11-fetalclip/README.md) | Foundation, ảnh và văn bản | 3×224×224 | Chỉ có Dice 97,92 % |

Các số ở cột cuối dùng cách đánh giá khác nhau nên không xếp hạng trực tiếp được. FDB-Net và các bài nộp hạng 4, 5 chưa có trang riêng vì nhóm chưa có toàn văn hoặc mã nguồn để mô tả chính xác kiến trúc.
