# Khảo sát giải pháp giảm tải người duyệt nhãn

> **Mục đích:** Tìm hiểu các bài báo và sản phẩm có cùng mục tiêu với M29: **giảm số ảnh/box con người phải kiểm tra mà vẫn giữ được chất lượng nhãn**, để lấy ý tưởng áp dụng cho nhóm.  
> **Cập nhật:** 02/12/2026 · **Số nguồn:** 8 (đợt 1: [1]–[3]; đợt 2: [4]–[8]) · Phần [Khảo sát repository](#khảo-sát-repository-của-8-nguồn) ghi skeleton, module và workflow code của từng nguồn.

---

## Khung thu hoạch

Mỗi nguồn được ghi theo cùng 8 đầu mục để dễ so sánh:

1. **Đối tượng áp dụng:** loại dữ liệu, bài toán.
2. **Vấn đề & ý tưởng chính.**
3. **Pipeline / Kiến trúc:** các bước từ dữ liệu thô đến nhãn cuối cùng.
4. **Thuật toán phía sau:** tín hiệu/điểm số quyết định cái gì cần người xem.
5. **Cách con người tham gia.**
6. **So sánh & đo lường:** baseline nào, metric nào.
7. **Kết quả.**
8. **Hạn chế & ý tưởng mang về cho M29.**

---

## Tổng quan

Đợt 1 chọn 3 nguồn phủ 3 tầng của M29: **chính sách lọc ảnh** (Policy, ngưỡng τ), **chấm điểm & benchmark** (Risk Scoring) và **giao diện cho reviewer** (Web lọc). Đợt 2 đi sâu vào tầng chấm điểm: hai phương pháp chấm lỗi theo box ([4], [5]), một quy trình người xác nhận lỗi bằng câu hỏi nhỏ ([6]), một so sánh đối đầu các phương pháp ([7]) và tín hiệu lật ngang ảnh ([8]).

| # | Nguồn | Loại | Kiểm tra nhãn của ai? | Dữ liệu | Tín hiệu chính | Liên quan trong M29 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| [1] | AWS SageMaker Ground Truth | Sản phẩm thương mại | **Model** | Tổng quát | Confidence + ngưỡng hiệu chuẩn | Policy (τ, Auto-Approve) |
| [2] | Schubert et al. — WACV 2024 | Bài báo hội nghị | Người (GT) | **BDD100K**, KITTI, COCO, VOC | Loss của detector | Benchmark 4 loại lỗi |
| [3] | Kassem Sbeyti, Holstein et al. — 2026 | Preprint + code | **Model** | KITTI | Bất định vị trí box | Web lọc, thuật toán 7 |
| [4] | ObjectLab — Cleanlab, 2023 | Bài workshop + thư viện mã nguồn mở | Người (GT) | COCO, SYNTHIA | 3 điểm con: thiếu / lệch / sai lớp | Reason Tags, gộp box → ảnh |
| [5] | MetaDetect — 2020 | Bài báo + code | **Model** (không cần nhãn lúc dùng) | KITTI, VOC, COCO | Ứng viên trước NMS + meta model | Thuật toán 4 (LIUS) |
| [6] | REC✓D — 2025 | Preprint + code | Người (GT) | KITTI (người đi bộ) | Phát hiện lỗi + microtask cho crowd | Giao diện review, metric theo thời gian |
| [7] | Benchmarks are Incomplete — NeurIPS 2026 | Bài báo hội nghị + code | Người (GT) | KITTI, Cityscapes, COCO, VOC | So sánh 5 cách xếp hạng | Baseline B1, lưu ý về GT |
| [8] | Elezi et al. — CVPR 2022 | Bài báo hội nghị + code | Chọn ảnh để người gán mới | VOC, COCO | Entropy × bất nhất khi lật ngang | Thuật toán 5 (TTA) |

> **Đọc cột "Kiểm tra nhãn của ai?":** nhiều bài tìm lỗi trong nhãn do **người** gán (GT) và dùng model làm trọng tài, tức là ngược chiều với M29. Với các bài này, thứ mang về được là cách đánh giá và các tín hiệu, không phải nguyên phương pháp.

---

## [1] Amazon SageMaker Ground Truth — Automated Data Labeling

> **Loại:** Tính năng của dịch vụ gán nhãn thương mại (AWS), code không công khai.  
> **Nguồn:** [Tài liệu chính thức](https://docs.aws.amazon.com/sagemaker/latest/dg/sms-automated-labeling.html) · [Blog AWS: ví dụ chi phí](https://aws.amazon.com/blogs/machine-learning/annotate-data-for-less-with-amazon-sagemaker-ground-truth-and-automated-data-labeling)  
> **Lưu ý:** Theo tài liệu AWS, Ground Truth **không còn nhận khách hàng mới** (khách cũ vẫn dùng được). Nguồn này chỉ dùng để tham khảo thiết kế.

### 1. Đối tượng áp dụng
- Dịch vụ gán nhãn đa năng, không riêng xe tự hành.
- Hỗ trợ tự gán nhãn cho: phân loại ảnh, semantic segmentation, **object detection (bounding box)**, phân loại văn bản.

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** để người gán toàn bộ dataset thì đắt và chậm.
- **Ý tưởng:** dùng nhãn do người gán để huấn luyện model. Mẫu nào model **đủ tự tin** thì model tự gán; mẫu **kém tự tin** gửi cho người. Lặp lại đến khi gán xong.

### 3. Pipeline / Kiến trúc

```text
Dataset chưa có nhãn
   │
   ▼
Lấy mẫu ngẫu nhiên ──► Người gán ──► Chia Train / Validation
   │                               (Validation = 20% nếu < 5.000 mẫu; 10% nếu > 5.000 mẫu)
   ▼
Train model ──► Chạy trên Validation ──► Tìm ngưỡng confidence τ đạt chuẩn chất lượng
   │
   ▼
Chạy model trên phần chưa gán
   ├── confidence ≥ τ   → Tự gán (không cần người)
   └── confidence thấp  → Gửi người gán (mặc định tối đa 1.000 mẫu mỗi vòng)
   │
   ▼
Gộp nhãn mới ──► Train lại ──► Lặp đến khi hết dữ liệu hoặc hết ngân sách thuê người
```

### 4. Thuật toán phía sau
- **Confidence score** cho từng mẫu (AWS không công bố công thức).
- **Chọn τ trên tập validation do người gán:** τ được đặt sao cho chất lượng dự kiến của phần tự gán đạt chuẩn cố định:
  - Bounding box: **mean IoU ≥ 0,6** so với nhãn người.
  - Phân loại: độ chính xác ≥ 95%. Segmentation: mean IoU ≥ 0,7.
  - Các chuẩn này do AWS cố định, người dùng **không chỉnh được**.
- **Active learning:** ưu tiên gửi người các mẫu kém tự tin, rồi dùng nhãn mới để train lại.
- Trong ví dụ bounding box của blog: mỗi box có score 0–1, **score ảnh = trung bình score các box** (\*).

### 5. Cách con người tham gia
- Người **gán nhãn từ đầu** (vẽ box) cho mẫu ngẫu nhiên ban đầu và các mẫu model kém tự tin.
- Nhãn của người có 2 vai trò: dữ liệu huấn luyện, và **thước đo để chọn τ**.
- AWS khuyến nghị kiểm thử model tự gán trên một tập con chọn ngẫu nhiên trước khi dùng thật.

### 6. So sánh & đo lường
- **So với:** người gán toàn bộ.
- **Đo bằng:** chi phí ($), tỷ lệ mẫu được tự gán, chất lượng (mean IoU so với nhãn người).

### 7. Kết quả
- Ví dụ trong blog (bounding box, 608 + 392 = 1.000 ảnh) (\*):
  - 608 ảnh người gán: $158,08.
  - 392 ảnh tự gán (khoảng 39%): $31,36.
  - Tổng $189,44, **tiết kiệm khoảng 27%**.
- Bài công bố ra mắt dịch vụ quảng cáo giảm chi phí "**up to 70%**" (không rõ điều kiện đạt được).

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- Chỉ dựa vào confidence, về bản chất là **B1 có hiệu chuẩn ngưỡng**. Không có tín hiệu riêng cho lỗi model tự tin sai hay vật thể bị bỏ sót (FN).
- Score ảnh lấy **trung bình** các box: một box sai nằm giữa nhiều box đúng sẽ bị "pha loãng".
- Chuẩn bounding box chỉ là **mean IoU 0,6**, lỏng hơn chuẩn của M29 (IoU < 0,7 đã tính là lỗi lệch box). Nhiều box M29 coi là lỗi vẫn được AWS cho qua.
- Cần tối thiểu 1.250 mẫu (khuyến nghị 5.000).

**Ý tưởng mang về:**
- **Chọn τ theo ràng buộc:** AWS chọn τ trên tập có nhãn chuẩn để đạt chất lượng mục tiêu. M29 có thể làm tương tự với ràng buộc **"Error Recall ≥ 90%"**, rồi đo Workload Reduction tại τ đó. Đây chính là logic nên có trong Policy Simulator.
- **Gộp điểm ảnh bằng `max` thay vì trung bình** để không bị pha loãng. Nên thử cả hai trong ablation.
- Cách làm này dùng được làm **baseline "chuẩn công nghiệp"** cho B1: confidence + τ hiệu chuẩn trên validation.
- Quy tắc chia validation 10–20% có thể tham khảo khi chia BDD100K `val` để fit Temperature Scaling / calibration.

---

## [2] Identifying Label Errors in Object Detection Datasets by Loss Inspection

> **Tác giả:** Marius Schubert, Tobias Riedlinger, Karsten Kahl, Daniel Kröll, Sebastian Schoenen, Siniša Šegvić, Matthias Rottmann (ĐH Wuppertal, ControlExpert GmbH, ĐH Zagreb)  
> **Hội nghị:** WACV 2024  
> **Link:** [arXiv 2303.06999](https://arxiv.org/abs/2303.06999) · [Bản WACV](https://openaccess.thecvf.com/content/WACV2024/html/Schubert_Identifying_Label_Errors_in_Object_Detection_Datasets_by_Loss_Inspection_WACV_2024_paper.html)  
> **Code:** Bài ghi "công khai trên GitHub" nhưng không kèm link. Tìm lại ngày 02/12/2026 (arXiv, Papers with Code, GitHub của tác giả `schubertm`) vẫn không thấy.  
> ⚠️ **Khác chiều với M29:** Bài này tìm lỗi trong **nhãn do người gán** (Ground Truth), dùng model làm "trọng tài". M29 tìm lỗi trong **nhãn do model tạo**. Phương pháp không áp nguyên được, nhưng **cách thiết kế benchmark** rất đáng học.

### 1. Đối tượng áp dụng
- Dataset object detection: **BDD100K**, KITTI, MS-COCO, Pascal VOC, EMNIST-Det, và một dataset nội bộ ảnh bộ phận ô tô (CE).

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** lỗi nhãn dễ lọt qua khâu review, làm benchmark sai lệch. Soát lại toàn bộ là bất khả thi (VOC có khoảng 265.000 box đề xuất cần xem).
- **Ý tưởng:** train detector, rồi tính **loss giữa dự đoán và nhãn có sẵn** cho từng vật thể. Chỗ nào loss cao bất thường thì nhiều khả năng nhãn sai. Xếp hạng theo loss, người chỉ xem phần đầu danh sách.

### 3. Pipeline / Kiến trúc

```text
Dataset có nhãn (có thể lẫn lỗi)
   │
   ▼
Train detector 2 tầng (backbone Swin-T hoặc ResNeSt101)
   │
   ▼
Mỗi ảnh: tính loss tầng 1 (RPN) + loss tầng 2 (ROI) cho từng box đề xuất
   │     (nhãn gốc cũng được thêm vào làm box đề xuất)
   ▼
NMS theo loss (thay vì theo score) ──► Danh sách đề xuất xếp theo loss giảm dần
   │
   ▼
Người kiểm tra top-200 đề xuất của mỗi dataset
```

### 4. Thuật toán phía sau
- **Điểm nghi lỗi = `L_RPN + L_ROI`**; mỗi loss gồm phần phân lớp (cross-entropy) và phần hồi quy box (smooth-L1).
- **Benchmark mô phỏng 4 loại lỗi** (mỗi loại 5% số nhãn, tổng 20%):

| Lỗi mô phỏng | Cách tạo | Tương ứng lỗi trong M29 |
| :--- | :--- | :--- |
| **Drop** | Xóa box | FN (bỏ sót vật thể) |
| **Spawn** | Chép box từ ảnh khác sang | FP (box thừa) |
| **Flip** | Đổi sang lớp khác | Nhầm lớp |
| **Shift** | Dịch/co giãn box để IoU với box gốc nằm trong [0,4; 0,7] | Lệch box (IoU < 0,7) |

- Với BDD100K, tác giả chỉ dùng ảnh **ban ngày, trời quang**: 12.454 ảnh train; tập `val` chia đôi thành 882 ảnh test và 882 ảnh val.

### 5. Cách con người tham gia
- Người xem **top-200 đề xuất** có loss cao nhất của mỗi dataset và đánh dấu có lỗi hay không.
- Trường hợp không chắc chắn được tính là "không lỗi" (đánh giá thận trọng).

### 6. So sánh & đo lường
- **Baseline:**
  - *Naive:* người xem toàn bộ nhãn một lượt (cận dưới của công sức review).
  - *Detection score* (≈ **B1** của M29).
  - *Entropy* phân phối lớp (≈ **B2** của M29).
  - *Probability Differential (PD).*
- **Metric:** AUROC, max F1 (một đề xuất khớp lỗi khi IoU ≥ 0,3). Với lỗi thật: **precision trong top-200**.

### 7. Kết quả
- **Lỗi mô phỏng trên BDD100K** (Swin-T, model train trên nhãn gốc):

| Phương pháp | AUROC | max F1 |
| :--- | :---: | :---: |
| **Loss (đề xuất)** | **96,30** | **56,59** |
| Detection score (≈ B1) | 76,82 | 31,14 |
| Entropy (≈ B2) | 71,73 | 22,21 |
| PD | 60,59 | 52,66 |

- **Lỗi thật trong top-200 đề xuất:**
  - Precision: BDD 15,5% (34 lỗi, trong đó 26 lỗi nhầm lớp), KITTI 47,5%, COCO 24,5%, VOC 11,5%, dataset nội bộ CE 97%.
  - Khi chỉ lọc tìm box bị bỏ sót (drop): COCO 61,0%, VOC 71,5%.
- Theo tác giả, loss là phương pháp duy nhất trong bài phát hiện hiệu quả **cả 4 loại lỗi**. PD về thiết kế không bắt được drop.

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- **Cần nhãn để tính loss**, nên không áp trực tiếp cho M29: lúc review, nhãn của model không có gì để so.
- Cần các thành phần bên trong detector **2 tầng** (RPN), trong khi YOLO26 là detector 1 tầng.
- Benchmark BDD chỉ có ảnh ban ngày, trời quang, nên không có số liệu cho lát cắt đêm/mưa.
- Không báo cáo tiết kiệm được bao nhiêu thời gian người duyệt.

**Ý tưởng mang về:**
- **Thiết kế benchmark M29 theo cách này:** mô phỏng có kiểm soát 4 loại lỗi trên BDD100K để biết chính xác lỗi nằm ở đâu, từ đó đo Error Recall của từng tín hiệu. 4 loại lỗi của bài khớp gần như 1-1 với 4 loại của M29.
- **Bằng chứng ủng hộ giả thuyết của M29:** trên BDD100K, score (≈ B1) và entropy (≈ B2) chỉ đạt AUROC 72–77, trong khi phương pháp tốt đạt 96. Lọc thô bằng confidence thật sự bỏ sót nhiều lỗi. (Lưu ý: [7] cho kết quả ngược lại trên lỗi thật, xem phần Bài học chung.)
- **Metric bổ sung:** báo cáo thêm AUROC, max F1 và precision@top-k bên cạnh Error Recall / Workload Reduction.
- ⚠️ **Ground Truth của BDD100K cũng có lỗi** (chủ yếu nhầm lớp). Khi M29 so dự đoán với GT, một phần "lỗi của model" thực ra là lỗi của GT. Nên kiểm tra tay một mẫu nhỏ khi báo cáo kết quả.
- *Gợi ý (chưa có trong bài):* coi kết quả TTA lật ngang là "nhãn giả", rồi tính loss giữa dự đoán gốc và dự đoán TTA để có thêm một tín hiệu bất đồng cho thuật toán 5.

---

## [3] From Model Uncertainty to Human Attention: Localization-Aware Visual Cues for Scalable Annotation Review

> **Tác giả:** Moussa Kassem Sbeyti, Joshua Holstein (đồng tác giả chính), Philipp Spitzer, Nadja Klein, Gerhard Satzger (Karlsruhe Institute of Technology)  
> **Thời gian:** arXiv 05/2026, **bản thảo đang phản biện** (chưa qua peer review)  
> **Link:** [arXiv 2605.12303](https://arxiv.org/abs/2605.12303) · [Trang dự án MUHA](https://mos-ks.github.io/MUHA)  
> **Code/dữ liệu:** [github.com/mos-ks/MUHA](https://github.com/mos-ks/MUHA): tool gán nhãn Streamlit, dự đoán kèm độ bất định, GT đã gán lại, code phân tích R (code license MIT). Detector có độ bất định lấy từ repo [`continental/uncertainty-detection-autolabeling`](https://github.com/continental/uncertainty-detection-autolabeling). Xem phần Khảo sát repository.

### 1. Đối tượng áp dụng
- Ảnh lái xe **KITTI** (7 lớp). Người duyệt **sửa box do model tạo sẵn**, tức là đúng chiều với M29.

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** reviewer có confidence của lớp, nhưng **không có tín hiệu nào cho biết box có đặt chính xác không**. Box lệch nhẹ không dễ thấy như nhầm lớp nên hay bị bỏ qua. Các nghiên cứu trước chủ yếu quyết định *ảnh nào* cần review, chưa chỉ ra *box nào trong ảnh* cần chú ý.
- **Ý tưởng:** tô màu viền từng box theo độ bất định vị trí, **xanh (chắc chắn) → đỏ (bất định)**, để hướng sự chú ý của reviewer vào box đáng ngờ.

### 3. Pipeline / Kiến trúc

```text
Ảnh KITTI
   │
   ▼
EfficientDet-D0 xác suất (pretrained COCO, fine-tune trên KITTI)
   → box + confidence + logits lớp + độ bất định từng tọa độ (trên, trái, dưới, phải)
   │
   ▼
Hiệu chuẩn (isotonic regression theo lớp, theo tọa độ) ──► Chuẩn hóa theo kích thước box
   │
   ▼
Trung bình 4 tọa độ → 1 điểm bất định / box ──► Tô màu viền box
   │
   ▼
Trung bình các box → điểm độ khó của ảnh ──► Chia 3 nhóm Dễ / Vừa / Khó (phân vị 33 và 67)
   │
   ▼
Tool gán nhãn (Streamlit): reviewer chỉnh vị trí, kích thước box
```

### 4. Thuật toán phía sau
- Detector xuất **độ bất định aleatoric cho từng tọa độ** box (bài không mô tả cách huấn luyện phần này, chỉ dẫn repo gốc).
- **Isotonic regression** để hiệu chuẩn, làm riêng cho từng lớp và từng tọa độ.
- **Chuẩn hóa theo kích thước box** để so sánh được box to và box nhỏ.
- **Gộp:** trung bình 4 tọa độ ra điểm của box; trung bình các box ra điểm của ảnh.

### 5. Cách con người tham gia
- 120 người (crowdsourcing qua Prolific), chia ngẫu nhiên 2 nhóm: không thấy độ bất định và có tô màu.
- Mỗi người sửa box trên 15 ảnh (5 dễ, 5 vừa, 5 khó). Lớp đã cố định, chỉ chỉnh vị trí và kích thước. Tổng cộng 1.800 lượt.
- Được dặn chú ý box đỏ nhưng **vẫn phải kiểm tra tất cả box**.

### 6. So sánh & đo lường
- **So với:** giao diện có box nhưng không hiển thị độ bất định.
- **Đo bằng:** chất lượng (mIoU so với GT do tác giả gán lại), thời gian sửa mỗi ảnh, box nào được sửa, tải nhận thức (cognitive load), mức hài lòng.

### 7. Kết quả

| Chỉ số | Không tô màu | Có tô màu | Đánh giá |
| :--- | :---: | :---: | :--- |
| Chất lượng (mIoU) | 88,28% | 88,98% | +0,7 điểm, có ý nghĩa thống kê (p = 0,015) |
| Thời gian / ảnh | 26,69 s | 24,76 s | −7,2%, ý nghĩa thống kê yếu |

- Về thời gian: có ý nghĩa ở t-test một phía (p = 0,045) nhưng không còn ý nghĩa ở mô hình hỗn hợp (p = 0,086).
- Hiệu quả **tập trung ở ảnh vừa và khó**: chất lượng p = 0,004, thời gian p = 0,022. **Ảnh dễ không cải thiện.**
- Nhóm có tô màu **ít sửa box xanh hơn**, tức là sự chú ý thật sự dịch sang box bất định.
- Tải nhận thức và mức hài lòng không khác biệt đáng kể.
- Đáng chú ý: so với GT gán lại, **nhãn gốc của KITTI chỉ đạt 84,7% mIoU, thấp hơn cả dự đoán của detector (86,9%)**.

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- Chỉ 1 dataset (KITTI), người làm là crowdworker, mỗi phiên khoảng 20 phút nên chưa biết tác động lâu dài.
- Rủi ro **automation bias**: reviewer có thể bỏ qua box xanh dù box đó sai. Bài chỉ thảo luận, chưa đo.
- Hiệu quả phụ thuộc chất lượng hiệu chuẩn độ bất định.
- Mức cải thiện khá nhỏ (+0,7 điểm mIoU, −7% thời gian).

**Ý tưởng mang về:**
- **Chức năng 2 của Web lọc (tô đỏ box nghi sai) có cơ sở thực nghiệm**, nhưng lợi ích nhỏ. Highlight giúp review chuẩn và nhanh hơn một chút; phần **giảm tải lớn (≥ 60%) vẫn phải đến từ tầng lọc ảnh** (Auto-Approve).
- **Tô màu từng cạnh box** là hướng "future work" của bài. Thuật toán 7 ($U_{\text{loc}}$) của M29 đã định làm việc này, nên có thể là một điểm mới.
- **Hiệu chuẩn + chuẩn hóa theo kích thước box** trước khi đặt ngưỡng: tham khảo cho thuật toán 3 (Box Calibration) và 7.
- **Lợi ích tập trung ở ảnh khó**, ủng hộ việc ưu tiên lát cắt đêm/mưa/lớp hiếm (`R_slice`).
- Tác giả khuyến nghị **giữ nghĩa vụ kiểm tra cả box "an toàn"**, ví dụ định kỳ đưa box xanh ra cho người xem. Điều này khớp với cơ chế `QA_AUDIT` 5% của M29.
- **GT gốc cũng sai** (giống bài [2]), củng cố lưu ý kiểm tra tay một mẫu GT khi benchmark.

---

## [4] ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data

> **Tác giả:** Ulyana Tkachenko, Aditya Thyagarajan, Jonas Mueller (Cleanlab)  
> **Năm:** 2023 (arXiv 09/2023; ICML 2023, DMLR Workshop)  
> **Link:** [arXiv 2309.00832](https://arxiv.org/abs/2309.00832) · [Hướng dẫn trong cleanlab](https://docs.cleanlab.ai/stable/tutorials/object_detection.html)  
> **Code:** Thư viện mã nguồn mở [`cleanlab`](https://github.com/cleanlab/cleanlab) (module `cleanlab.object_detection`) · [Bộ benchmark](https://github.com/cleanlab/object-detection-benchmarks) (link trong bài, ngày 02/12/2026 báo "Repository not found")  
> ⚠️ **Khác chiều với M29:** kiểm tra **nhãn có sẵn** bằng dự đoán của model. Nhưng **cách chấm điểm theo loại lỗi rồi gộp theo ảnh** gần như trùng với thiết kế của M29.

### 1. Đối tượng áp dụng
- Object detection, dataset bất kỳ, detector nào cũng dùng được.
- Thử nghiệm trên:
  - **COCO-bench:** 2.171 ảnh COCO, 5 lớp (person, chair, cup, car, traffic light). Lỗi thật xác định bằng 2 lần gán lại độc lập; 251 ảnh có lỗi.
  - **SYNTHIA-AL:** 5.000 ảnh tổng hợp (đồ họa), 5 lớp kiểu đường phố (Pedestrian, TrafficLight, Car, TrafficSign, Bicycle). Lỗi được tiêm ngẫu nhiên; 22% ảnh có ít nhất 1 lỗi.
  - **COCO-full:** 118.000 ảnh, 80 lớp, đánh giá bằng xem tay.

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** dataset lớn có nhiều ảnh gán sai, không đủ người soát hết.
- **Ý tưởng:** chấm **điểm chất lượng nhãn cho từng ảnh** (0–1, càng thấp càng nghi sai) dựa trên độ khớp giữa nhãn có sẵn và dự đoán của detector. Người xem ảnh điểm thấp nhất trước.

### 3. Pipeline / Kiến trúc

```text
Ảnh + nhãn có sẵn
   │
   ▼
Train detector (5-fold cross-validation → dự đoán "ngoài mẫu" cho mọi ảnh)
   │
   ▼
Giữ box dự đoán có confidence > 0,5
   │
   ▼
Tính 3 điểm con cho từng box:
   ├── Overlooked: box bị bỏ sót (dự đoán tự tin nhưng không có nhãn nào)
   ├── Badloc:     box nhãn đặt lệch so với dự đoán cùng lớp
   └── Swap:       box nhãn bị dự đoán lớp khác đè lên với độ tự tin cao
   │
   ▼
Gộp box → ảnh bằng softmin (riêng từng loại) ──► Trung bình nhân 3 điểm ──► Điểm ảnh
   │
   ▼
Xếp ảnh theo điểm tăng dần ──► Người xem ảnh điểm thấp nhất trước
```

### 4. Thuật toán phía sau
- **Độ giống 2 box:** `sim = α·k + (1 − α)·IoU`, với `k = exp(−khoảng cách giữa các góc box / σ)`, α = σ = 0,1. Nhờ thành phần `k`, hai box không chồng nhau (IoU = 0) vẫn phân biệt được là gần hay xa.
- **Badloc:** với mỗi box nhãn, lấy độ giống lớn nhất với các box dự đoán cùng lớp.
- **Swap:** có box dự đoán **lớp khác** rất tự tin (confidence > 0,95) trùng vị trí box nhãn → điểm thấp.
- **Overlooked:** có box dự đoán rất tự tin (> 0,95) mà không box nhãn cùng lớp nào chồng lên → điểm thấp; dự đoán càng tự tin, điểm càng thấp.
- **Gộp box → ảnh bằng softmin:** `q̄ = ⟨q, softmax(1 − q)⟩`, tức là box tệ nhất chiếm trọng số lớn nhưng các box khác vẫn được tính.
- **Điểm ảnh** = trung bình nhân 3 điểm con. Thư viện cho chỉnh trọng số từng loại lỗi (`aggregation_weights`).

### 5. Cách con người tham gia
- Xem ảnh điểm thấp nhất trước; sửa hoặc loại ảnh lỗi, rồi train lại model.
- Trong bài, tác giả xem tay 100 ảnh điểm thấp nhất của mỗi phương pháp trên COCO-full.

### 6. So sánh & đo lường
- **Baseline:** mAP tính riêng từng ảnh (per-image mAP), Tile-estimates, CLOD.
- **Metric:** Average Precision (khả năng đẩy ảnh lỗi lên đầu danh sách), Precision@100, Precision@T (T = số ảnh lỗi thật).

### 7. Kết quả
- **COCO-full, Precision@100** (tỷ lệ ảnh thật sự có lỗi trong 100 ảnh bị xếp tệ nhất):

| Detector | ObjectLab | Per-image mAP |
| :--- | :---: | :---: |
| Detectron-X101 | **0,71** | 0,22 |
| Faster R-CNN R-50 | **0,57** | 0,17 |

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- **Cần nhãn có sẵn** để so, nên không chấm được dự đoán "trần" khi chưa có nhãn.
- Cần dự đoán ngoài mẫu (cross-validation), tức là phải train detector nhiều lần.
- Lỗi trên SYNTHIA-AL là lỗi tiêm nhân tạo; đánh giá tay trên COCO-full chỉ 100 ảnh mỗi phương pháp.

**Ý tưởng mang về:**
- **3 điểm con ↔ Reason Tags:** `OVERLOOKED` (≈ FN), `BADLOC` (≈ lệch box), `SWAP` (≈ nhầm lớp). Cấu trúc "điểm theo loại lỗi cho từng box → gộp theo ảnh → xếp hàng đợi" trùng với M29.
- **Softmin để gộp box → ảnh:** nằm giữa `max` và trung bình, tránh bị "pha loãng" như ở [1]. Nên đưa vào ablation cùng `max` và trung bình.
- **Độ giống box (IoU + khoảng cách góc):** dùng được khi so box gốc với box TTA (thuật toán 5), kể cả khi IoU = 0.
- *Gợi ý (chưa kiểm chứng trong bài):* coi dự đoán của detector chính là "nhãn", dùng dự đoán của một model khác làm "predictions" (server có sẵn 7 model YOLO26 nhiều kích cỡ) để ObjectLab chấm mức bất đồng giữa hai model.
- Chạy ObjectLab trên BDD100K `val` (GT + dự đoán YOLO26) để **dò lỗi trong GT** trước khi benchmark.

---

## [5] MetaDetect: Uncertainty Quantification and Prediction Quality Estimates for Object Detection

> **Tác giả:** Marius Schubert, Karsten Kahl, Matthias Rottmann (ĐH Wuppertal)  
> **Năm:** arXiv 10/2020 (các bài sau trích dẫn là IJCNN 2021)  
> **Link:** [arXiv 2010.01695](https://arxiv.org/abs/2010.01695)  
> **Code:** [github.com/schubertm/MetaDetect](https://github.com/schubertm/MetaDetect) (tài khoản của tác giả chính, README dẫn đúng arXiv 2010.01695; cập nhật cuối 04/2021).  
> ✅ **Cùng chiều với M29:** chấm điểm **dự đoán của model khi không có nhãn**. GT chỉ cần lúc huấn luyện mô hình phụ.

### 1. Đối tượng áp dụng
- Object detection trên KITTI, Pascal VOC, COCO.
- Detector: YOLOv3 và Faster R-CNN.

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** score của detector thường **tự tin quá mức**, có khi rất cao dù box sai. Calibration chỉ đúng "trung bình thống kê", không đủ để biết từng box đúng hay sai.
- **Ý tưởng:** quanh mỗi box cuối cùng có một nhóm box ứng viên bị NMS loại. Từ nhóm này tính một bộ đặc trưng thủ công, rồi train một **mô hình phụ (meta model)** để:
  - **Meta classification:** đoán box đúng hay sai (đúng = IoU ≥ 0,5 với GT).
  - **Meta regression:** đoán IoU của box với GT.

### 3. Pipeline / Kiến trúc

```text
Ảnh ──► Detector ──► Box ứng viên (sau ngưỡng score)
   │
   ▼
NMS ──► Box cuối cùng + nhóm ứng viên bị nó loại
   │
   ▼
Tính 46 + C đặc trưng cho mỗi box cuối (C = số lớp)
   │
   ▼
Meta model (gradient boosting) ──► Xác suất box đúng + IoU dự đoán
   │   (train trên tập có GT; lúc dùng không cần GT, không cần chạy model thêm lần nào)
   ▼
Điểm chất lượng cho từng box
```

### 4. Thuật toán phía sau
- **Đặc trưng của mỗi box:** số ứng viên bị nó loại; tọa độ, score, xác suất các lớp; kích thước, chu vi; IoU với ứng viên mạnh thứ hai; min/max/trung bình/độ lệch chuẩn của tọa độ, score, kích thước và IoU trong nhóm ứng viên.
  - Trực giác: box đúng thường có **nhiều ứng viên chồng khít** quanh nó; box sai có ít ứng viên hoặc các ứng viên lệch nhau nhiều.
- **Meta model:** thử hồi quy tuyến tính, gradient boosting và mạng nơ-ron nông; **gradient boosting** được chọn cho các kết quả chính.
- Biến thể thêm MC dropout (chạy nhiều lần, thêm 20 đặc trưng) **không cải thiện ổn định**.

### 5. Cách con người tham gia
- Không có người trong vòng lặp. Con người chỉ tham gia gián tiếp qua GT dùng để train meta model.

### 6. So sánh & đo lường
- **Baseline:** meta model chỉ dùng score của detector.
- **Metric:** accuracy, AUROC (đúng/sai); R² (dự đoán IoU).

### 7. Kết quả
- Theo tóm tắt của bài: accuracy tới **98,92%**, AUROC tới **99,93%**, R² tới **91,78%** (giá trị cao nhất qua các cấu hình).
- KITTI + YOLOv3, R² khi dự đoán IoU:

| Ngưỡng score | Chỉ dùng score | MetaDetect |
| :---: | :---: | :---: |
| 0,5 | 0,3966 | **0,4485** |
| 0,3 | 0,5679 | **0,6206** |
| 0,1 | 0,7138 | **0,7766** |

- R² tăng 1,52–9,83 điểm so với chỉ dùng score (trung bình 4,86 điểm).

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- Cần một tập có GT để train meta model.
- Cần truy cập các box ứng viên **trước NMS**.
- Không có dữ liệu BDD100K; Faster R-CNN trong bài chỉ train 2 lớp (person, car).

**Ý tưởng mang về:**
- **Khung rất gần với thuật toán 4 (LIUS: pre-NMS + Logistic)** của M29: đặc trưng từ ứng viên trước NMS + mô hình học máy nhỏ đoán box sai. Nên đọc bài này làm nền cho LIUS.
- **Lấy ứng viên trước NMS từ YOLO26:** theo tài liệu Ultralytics, YOLO26 có 2 head: one-to-one (không cần NMS) và one-to-many (nhiều ứng viên cho mỗi vật thể, lọc bằng NMS). LIUS/MetaDetect cần output của head one-to-many trước NMS. Các bản tài liệu ghi khác nhau về head mặc định, nên cần kiểm tra trực tiếp trên `ultralytics 8.4.224` đang cài trên server.
- Train meta model trên BDD100K `val` (có GT); output "xác suất box sai" dùng thẳng làm điểm rủi ro của box.
- Bài chọn gradient boosting thay vì hồi quy tuyến tính, nên so logistic với gradient boosting trong ablation của LIUS.
- MC dropout không đáng chi phí → ưu tiên tín hiệu chỉ cần chạy model một lần.

---

## [6] REC✓D — From Label Error Detection to Correction: A Modular Framework and Benchmark for Object Detection Datasets

> **Tác giả:** Sarina Penquitt, Jonathan Klees (đồng tác giả chính), Rinor Cakaj, Daniel Kondermann, Matthias Rottmann, Lars Schmarje (ĐH Osnabrück, Quality Match GmbH)  
> **Thời gian:** arXiv 08/2025, bản sửa 01/2026; chưa ghi hội nghị  
> **Link:** [arXiv 2508.06556](https://arxiv.org/abs/2508.06556)  
> **Code:** [github.com/JonathanKlees/rechecked](https://github.com/JonathanKlees/rechecked)  
> ⚠️ **Khác chiều với M29:** sửa lỗi trong GT. Nhưng phần **người xác nhận bằng câu hỏi nhỏ (microtask)** áp dụng được cho giao diện review của M29.

### 1. Đối tượng áp dụng
- Ảnh lái xe **KITTI**, chỉ lớp **pedestrian** (bài tự nhận là proof of concept).
- Tập đánh giá: 1.497 ảnh (896 người đi bộ được gán trong GT gốc).
- Detector: YOLOX (1 tầng) và Cascade R-CNN (2 tầng).

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** đã có phương pháp *phát hiện* lỗi nhãn, nhưng *sửa* lỗi một cách hệ thống ở quy mô lớn vẫn là bài toán mở.
- **Ý tưởng:** dùng phương pháp phát hiện lỗi để đề xuất box nghi sai, gửi **microtask** rất đơn giản cho nhiều người, rồi gộp câu trả lời thành **soft label** (xác suất) để quyết định có sửa hay không.

### 3. Pipeline / Kiến trúc

```text
GT gốc (có thể thiếu/thừa box)  +  Dự đoán của detector (YOLOX / Cascade R-CNN)
   │
   ▼
Phương pháp phát hiện lỗi (MetaDetect / loss / ObjectLab) ──► Xác suất mỗi đề xuất là lỗi
   │
   ▼
Xếp hạng đề xuất ──► Microtask: "Vật thể được tô sáng có phải người không?"
   │
   ▼
Nhiều người trả lời ──► Soft label (xác suất)
   │
   ▼
Xác nhận lỗi ──► Sửa nhãn
```

### 4. Thuật toán phía sau
- **Thiết kế dạng module**, cắm được nhiều phương pháp phát hiện lỗi:
  - MetaDetect ([5]): gradient boosting, ngưỡng IoU 0,5. AUROC phân biệt box đúng/sai: 0,9107 (Cascade R-CNN), 0,9892 (YOLOX).
  - Loss-based ([2]): chỉ dùng được với Cascade R-CNN vì cần detector 2 tầng.
  - ObjectLab ([4]): bỏ ngưỡng 0,95 để mọi box đều có điểm.
- **Microtask:** mỗi câu hỏi chỉ một ý; giao diện hiện vùng ảnh cắt, tô sáng vật thể, kèm một chút ngữ cảnh. Câu hỏi phức tạp được tách thành nhiều microtask.
- **Gộp câu trả lời:** soft label từ nhiều người. Khi xây GT kiểm chứng, ca bất đồng cao được xin thêm 11 câu trả lời.

### 5. Cách con người tham gia
- Người làm crowd **trả lời câu hỏi có/không** về box nghi sai, không vẽ box từ đầu.
- Thời gian đo được (giây/box): vẽ box trực tiếp 44,11; đặt keypoint rồi vẽ box 92,67; xác nhận "có phải người đi bộ?" 37,87.

### 6. So sánh & đo lường
- So sánh detector gốc và các phương pháp phát hiện lỗi theo đường cong **số lỗi tìm được theo tổng thời gian người làm**.
- Một lỗi được tính khi dự đoán không khớp GT gốc (IoU < 0,5) nhưng khớp GT đã kiểm chứng (IoU ≥ 0,1). Chia 2 loại: **bỏ sót hẳn** (IoU = 0) và **lệch** (0 < IoU < 0,5).

### 7. Kết quả
- Phát hiện ít nhất **18%** nhãn người đi bộ bị thiếu hoặc không chính xác trong GT của KITTI.
- Ngay cả phương pháp tốt nhất vẫn **bỏ sót tới 66%** lỗi nhãn.
- Kiểm tra lại các đề xuất **nhanh hơn việc người vẽ box từ đầu**; sửa được hàng trăm lỗi với ít công sức.
- Nhận xét quan trọng: **tìm box bị thiếu đòi hỏi xem toàn bộ ảnh**, còn lỗi lệch và sai lớp chỉ cần xác nhận box có sẵn.
- Cảnh báo: dữ liệu gán kém chất lượng có thể **đưa vào nhiều lỗi hơn số lỗi sửa được**.

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- Chỉ 1 lớp, 1 dataset.
- Vẫn bỏ sót tới 66% lỗi.
- Cần GT gốc để so.

**Ý tưởng mang về:**
- **Chế độ duyệt nhanh bằng microtask** cho Web lọc: với box chỉ nghi sai lớp hoặc nghi thừa, hỏi một câu có/không trên vùng ảnh cắt thay vì mở cả ảnh trên CVAT.
- **Định tuyến theo loại lỗi:** ảnh nghi FN cần mở toàn ảnh (CVAT); box nghi FP/nhầm lớp/lệch chỉ cần xác nhận. Reason Tags khác nhau đi sang giao diện khác nhau.
- **Metric "số lỗi tìm được theo thời gian người duyệt"** khớp với Workload Reduction, nên dùng trong Pilot A/B.
- **Soft label** từ nhiều reviewer cho ca mơ hồ trong Pilot.
- Thêm bằng chứng GT của dữ liệu lái xe (KITTI) bỏ sót người đi bộ.

---

## [7] Object Detection Benchmarks are Incomplete: The Role of Label Errors and Annotation Uncertainty

> **Tác giả:** Sarina Penquitt, Jonathan Klees, Antonia van Betteray, Parssa Jashnieh, Peter Stehr, Matthias Rottmann, Lars Schmarje (ĐH Osnabrück, ĐH Wuppertal, Wayve)  
> **Thời gian:** arXiv 18/09/2026; **NeurIPS 2026, Evaluations & Datasets Track** (theo trích dẫn trong README của repo và trang poster NeurIPS)  
> **Link:** [arXiv 2609.21822](https://arxiv.org/abs/2609.21822) · [Trang NeurIPS](https://neurips.cc/virtual/2026/poster/139282)  
> **Code/dữ liệu:** [github.com/JonathanKlees/Uncertainty-aware-Object-Detection](https://github.com/JonathanKlees/Uncertainty-aware-Object-Detection) **đã mở** (cập nhật cuối 19/10/2026); nhãn đã kiểm chứng của 4 dataset trên [Hugging Face](https://huggingface.co/datasets/JKlees/Uncertainty_Aware_Object_Detection).  
> ⚠️ **Khác chiều với M29:** tìm lỗi trong GT. Nhưng bài **so sánh đối đầu 5 cách xếp hạng** để giảm số mẫu phải review tay.

### 1. Đối tượng áp dụng
- Ảnh đường phố và đời thường, được gán lại toàn bộ hoặc một phần:

| Dataset | Phần được gán lại | Số lớp |
| :--- | :--- | :---: |
| KITTI | 7.481 ảnh train | 7 |
| Cityscapes | 500 ảnh val (tập train được bổ sung vật thể thiếu) | 8 |
| COCO | 5.000 ảnh val | 80 |
| Pascal VOC | 5.717 ảnh train / 5.823 ảnh val | 20 |

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** benchmark detection hiện nay vừa **thiếu** (nhiều vật thể không được gán), vừa **quá tự tin** (mỗi box chỉ có một nhãn cứng).
- **Ý tưởng:** gán lại 4 dataset bằng crowdsourcing nhiều tầng để có **GT đã kiểm chứng** với **soft label** (phân phối xác suất lớp từ ≥ 11 người). Sau đó dùng GT này để đo lỗi của GT gốc, đánh giá lại các detector và so sánh các phương pháp phát hiện lỗi nhãn.
- Bài định nghĩa phát hiện lỗi nhãn là **bài toán ưu tiên**: phát hiện nhiều lỗi nhất trong khi **giảm tối đa số mẫu phải review tay**.

### 3. Pipeline / Kiến trúc

```text
Ảnh gốc
   │
   ▼
Tầng 1: Đánh dấu keypoint cho từng vật thể (lặp 3 lượt)
   │
   ▼
Tầng 2: Vẽ box quanh mỗi keypoint (2 người)
   │
   ▼
Tầng 3: ≥ 11 người trả lời lớp ──► Soft label
   │
   ▼
Tầng 4: Hậu xử lý (thêm 11 câu trả lời cho ca mơ hồ; chuyên gia loại box trùng)
   │
   ▼
GT đã kiểm chứng ──► Đo lỗi GT gốc · Đánh giá lại detector · So sánh phương pháp phát hiện lỗi
```

### 4. Thuật toán phía sau (5 cách xếp hạng được so sánh)
- **Naive:** xem mọi dự đoán không khớp GT gốc, không xếp hạng.
- **Score:** xếp các dự đoán không khớp GT theo confidence của detector (Grounding DINO).
- **Loss inspection** (bài [2], dùng Cascade R-CNN).
- **ObjectLab** (bài [4]).
- **MetaDetect** (bài [5]).
- Một đề xuất được tính là trúng lỗi khi IoU ≥ 0,1. Đây là thiết lập ưu tiên recall: chỉ cần chỉ đúng chỗ để người xem.

### 5. Cách con người tham gia
- Crowd: ≥ 11 người cho mỗi vật thể để tạo soft label.
- 3 chuyên gia kiểm tra mẫu ngẫu nhiên: 600 ảnh mỗi dataset VOC, COCO, KITTI; toàn bộ 500 ảnh val của Cityscapes.

### 6. So sánh & đo lường
- **Phát hiện lỗi nhãn:** AP, Precision, Recall, F1 tại ngưỡng cho F1 cao nhất.
- **Chất lượng GT:** tỷ lệ vật thể bị bỏ sót (kèm khoảng tin cậy 95%), tỷ lệ sai lớp.
- **Detector:** AP trên GT gốc so với GT đã kiểm chứng.

### 7. Kết quả
- **Phát hiện lỗi nhãn (F1, %):**

| Phương pháp | KITTI | Cityscapes | COCO | VOC |
| :--- | :---: | :---: | :---: | :---: |
| Naive | 3,50 | 2,96 | 4,12 | 0,78 |
| **Score (≈ B1)** | **59,29** | **34,21** | **43,53** | **44,06** |
| Loss inspection | 22,91 | 25,96 | 19,17 | 9,56 |
| ObjectLab | 36,89 | 29,68 | 30,84 | 25,72 |
| MetaDetect | 24,30 | 28,07 | 31,08 | 36,10 |

  - **Baseline đơn giản nhất (score) thắng ở cả 4 dataset.**
  - Naive có recall gần 100% nhưng precision chỉ 0,4–2%, tức là phải xem rất nhiều.
- **GT gốc thiếu rất nhiều vật thể:** sau khi gán lại, số vật thể tăng +60% (KITTI), +40% (COCO), +8,6% (VOC), +5,1% (Cityscapes). Theo mẫu chuyên gia kiểm tra, GT gốc của KITTI bỏ sót khoảng 41,5% vật thể (GT mới còn 11,6%).
- **Đánh giá lại detector:** trên COCO, VOC, Cityscapes, thứ hạng các detector gần như giữ nguyên, chủ yếu thay đổi giá trị AP tuyệt đối. Riêng KITTI, model fine-tune trên KITTI giảm mạnh (YOLOv8-L: 74,7 → 26,7 AP) trong khi model open-vocabulary tăng (Grounding DINO: 29,2 → 39,4), nên thứ hạng bị đảo ngược.

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- GT mới vẫn còn lỗi (độ tin cậy của người gán, thiên kiến xác nhận).
- Soft label chỉ cho lớp, chưa mô hình hóa bất định vị trí box.
- Không có BDD100K; cần GT gốc để so.

**Ý tưởng mang về:**
- ⚠️ **Kết quả trái chiều với [2]:** ở [2] (lỗi mô phỏng trên BDD100K), loss thắng score rất xa; ở đây (lỗi thật), score thắng tất cả. Kết quả phụ thuộc mạnh vào **cách tạo lỗi và cách khớp lỗi**. M29 nên đánh giá trên **cả lỗi mô phỏng lẫn lỗi thật**, và giữ **B1 là baseline nghiêm túc**, không mặc định phương pháp phức tạp sẽ thắng.
- **Lỗi phổ biến nhất trong GT là thiếu box.** Khi M29 benchmark trên BDD100K, nhiều "FP tự tin cao" của model có thể là vật thể GT bỏ sót, nên cần kiểm tra tay nhóm này trước khi tính là lỗi của model.
- **Khớp lỗi bằng IoU thấp (0,1)** phù hợp mục tiêu "chỉ đúng chỗ cho người xem". Có thể tham khảo khi định nghĩa một lỗi được coi là "đã bắt được" trong Error Recall.
- **Bài toán của bài trùng với bài toán của M29:** "nhiều lỗi nhất, ít mẫu review nhất" chính là cặp Error Recall / Workload Reduction.

---

## [8] Not All Labels Are Equal: Rationalizing the Labeling Costs for Training Object Detection

> **Tác giả:** Ismail Elezi (TUM, thực hiện khi thực tập ở NVIDIA), Zhiding Yu (NVIDIA), Anima Anandkumar (NVIDIA, Caltech), Laura Leal-Taixé (TUM), Jose M. Alvarez (NVIDIA)  
> **Hội nghị:** CVPR 2022  
> **Link:** [arXiv 2106.11921](https://arxiv.org/abs/2106.11921)  
> **Code:** [github.com/NVlabs/AL-SSL](https://github.com/NVlabs/AL-SSL) (PyTorch; giấy phép NVIDIA Source Code License-NC, **chỉ dùng phi thương mại**)  
> ⚠️ **Khác bài toán:** giảm công **gán nhãn để train model** (active learning), không phải review nhãn nháp. Nhưng tín hiệu chọn ảnh rất gần với M29.

### 1. Đối tượng áp dụng
- Object detection trên PASCAL VOC07+12 (16.551 ảnh train, 4.952 ảnh test) và MS-COCO (83.000 ảnh train, 5.000 ảnh test).
- Detector SSD300 (backbone VGG). Không có dữ liệu lái xe.

### 2. Vấn đề & ý tưởng chính
- **Vấn đề:** active learning dựa trên độ tự tin của model **thiên về các lớp model đã làm tốt**. Khi model sai ở một lớp, độ tự tin của lớp đó không còn đáng tin.
- **Ý tưởng:**
  - Chọn ảnh cần người gán bằng **độ bất định (entropy) × độ bất nhất khi lật ngang ảnh**.
  - Với ảnh không được chọn, **tự gán nhãn** (pseudo-label) cho vật thể model rất tự tin.

### 3. Pipeline / Kiến trúc

```text
Khởi đầu: gán ngẫu nhiên 2.000 ảnh (VOC) / 5.000 ảnh (COCO)
   │
   ▼
Mỗi vòng (5 vòng, mỗi vòng thêm 1.000 ảnh):
   ├── Chấm điểm mọi ảnh chưa gán: A = Entropy × Bất nhất khi lật ngang
   ├── Ảnh điểm cao nhất ──► Người gán toàn bộ box
   ├── Ảnh còn lại: vật thể có confidence ≥ 0,99 ──► Tự gán (pseudo-label)
   └── Train lại model (mỗi mini-batch có một nửa là ảnh người gán)
```

### 4. Thuật toán phía sau
- **Ghép box:** mỗi box trên ảnh gốc được ghép với box trên ảnh lật ngang có IoU lớn nhất.
- **Bất nhất của box:** KL đối xứng giữa phân phối lớp của box gốc và box ghép: `½[KL(c, ĉ) + KL(ĉ, c)]`.
- **Bất định của box:** entropy phân phối lớp.
- **Gộp box → ảnh bằng `max`** cho cả hai tín hiệu ("một vật thể khó là đủ để ảnh cần gán"). Điểm ảnh `A = H × I`.
  - ⚠️ Code chính thức kết hợp hai tín hiệu theo cách khác (lọc 2 bước), xem phần Khảo sát repository.
- **Pseudo-label:** gán nhãn one-hot cho lớp có xác suất ≥ τ = 0,99. Hạ τ xuống 0,9 cho kết quả kém hơn; τ = 0,5 làm hỏng quá trình train.

### 5. Cách con người tham gia
- Người gán **toàn bộ box** của các ảnh được chọn, kể cả box model đã tự tin.
- Chi phí tính theo số ảnh.

### 6. So sánh & đo lường
- **Baseline:** Random, Entropy, Core-Set, Learning Loss, CDAL, MI-AOD, PM, Ensemble, MC-dropout.
- **Metric:** mAP@0,5 theo từng vòng active learning.

### 7. Kết quả
- **VOC:** vòng 1 đạt 70,95 mAP (Random 64,23; MI-AOD 65,60; MC-dropout 66,90). Vòng 5 đạt 75,60 (Random 69,27; Ensemble 74,29).
- **COCO:** vòng 5 đạt 32,80 (Random 31,47; PM 32,27).
- Tác giả kết luận: đạt cùng kết quả với baseline giám sát đầy đủ mà **giảm tới 82% chi phí gán nhãn**; cải thiện mAP tương đối tới 7,7% (VOC) và 7% (COCO) so với các phương pháp trước đó.
- **Ablation (VOC, vòng 1):**

| Tín hiệu | mAP |
| :--- | :---: |
| Chỉ entropy | 67,24 |
| Chỉ bất nhất khi lật ngang | 67,39 |
| Entropy × bất nhất | 68,40 |
| + Pseudo-label | **70,95** |

- Ở τ = 0,99, khoảng 96% nhãn tự gán là đúng.

### 8. Hạn chế & ý tưởng mang về cho M29

**Hạn chế:**
- Mục tiêu là train model tốt hơn, không phải đảm bảo chất lượng từng nhãn.
- Chỉ dùng tập lớp cố định, chưa thử open-world; không có dữ liệu lái xe.
- Bài không trình bày chi tiết cách tính con số 82%.
- Code chỉ dùng phi thương mại.

**Ý tưởng mang về:**
- **Bằng chứng cho thuật toán 5 (TTA lật ngang):** độ bất nhất khi lật ngang là tín hiệu tốt ngang entropy, và **kết hợp hai tín hiệu tốt hơn từng tín hiệu riêng**. Cách ghép box + KL đối xứng dùng được ngay cho M29.
- **Gộp ảnh bằng `max`:** cùng kết luận với ý mang về ở [1].
- **`A = H × I`** là cách kết hợp tín hiệu đơn giản, dùng được làm baseline cho Risk Score đa tín hiệu.
- **Ngưỡng tự duyệt phải rất cao:** ở τ = 0,99 vẫn còn khoảng 4% nhãn sai, hạ xuống 0,9 đã kém đi. Tham khảo khi đặt ngưỡng Auto-Approve.

---

## Bảng tổng kết 8 nguồn

### Bảng 1. Dữ liệu và phạm vi

| # | Nguồn | Kiểm tra nhãn của ai | Bộ dữ liệu | Quy mô / phạm vi thực nghiệm | Detector | Dữ liệu lái xe |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| [1] | AWS Ground Truth (sản phẩm) | **Model** tự gán | Tổng quát; ví dụ trong blog: 1.000 ảnh | Tối thiểu 1.250 mẫu (khuyến nghị 5.000); hỗ trợ bbox, phân loại, segmentation, văn bản | Không công bố | Không |
| [2] | Loss Inspection (WACV 2024) | GT do người | **BDD100K**, KITTI, COCO, VOC, EMNIST-Det, CE (nội bộ) | BDD100K chỉ ảnh ban ngày, trời quang (12.454 train, 882 test); người xem top-200 / dataset | 2 tầng: Swin-T, ResNeSt101 | BDD100K, KITTI |
| [3] | MUHA (preprint 2026) | **Model** | KITTI (7 lớp) | 120 người × 15 ảnh = 1.800 lượt sửa | EfficientDet-D0 xác suất | KITTI |
| [4] | ObjectLab (ICML 2023, workshop) | GT do người | COCO, SYNTHIA-AL | COCO-bench 2.171 ảnh / 5 lớp; SYNTHIA 5.000 ảnh / 5 lớp; COCO-full 118.000 ảnh / 80 lớp | Bất kỳ (bài dùng Detectron-X101, Faster R-CNN R-50) | SYNTHIA (đường phố, ảnh tổng hợp) |
| [5] | MetaDetect (2020) | **Model**, không cần nhãn lúc dùng | KITTI, VOC, COCO | Meta model train trên tập có GT | YOLOv3, Faster R-CNN | KITTI |
| [6] | REC✓D (preprint 2025) | GT do người | KITTI, **chỉ lớp pedestrian** | 1.497 ảnh (896 người đi bộ trong GT gốc) | YOLOX, Cascade R-CNN | KITTI |
| [7] | Benchmarks are Incomplete (NeurIPS 2026) | GT do người | KITTI, Cityscapes, COCO, VOC | KITTI 7.481 ảnh; Cityscapes 500; COCO 5.000; VOC 5.717 + 5.823 | Grounding DINO, Cascade R-CNN (+ 6 detector khi đánh giá lại) | KITTI, Cityscapes |
| [8] | Elezi et al. (CVPR 2022) | Chọn ảnh để người gán mới | VOC07+12, COCO | VOC 16.551 ảnh train; COCO 83.000 ảnh train; 5 vòng × 1.000 ảnh | SSD300 (VGG) | Không |

### Bảng 2. Loại lỗi nhắm vào

> Lỗi tính trên **bộ nhãn đang được kiểm tra**: GT do người với [2], [4], [6], [7]; dự đoán của model với [1], [3], [5].  
> ✅ có tín hiệu hoặc đo riêng · ⚠️ chỉ gián tiếp · ❌ không có · — không áp dụng

| # | FN (thiếu box) | FP (box thừa) | Lệch box | Nhầm lớp | Đơn vị chấm điểm | Lỗi dùng để đánh giá |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| [1] | ❌ | ⚠️ | ⚠️ | ⚠️ | Ảnh (trung bình các box) | Không đo lỗi; đo chi phí. Chỉ có 1 confidence chung, không tách loại lỗi |
| [2] | ✅ Drop | ✅ Spawn | ✅ Shift (IoU 0,4–0,7) | ✅ Flip | Box | Mô phỏng (20% nhãn) + thật (top-200) |
| [3] | ❌ | ❌ | ✅ (duy nhất, lớp cố định) | ❌ | Box (tô màu) + ảnh (độ khó) | Thật: bản sửa của người so với GT tác giả gán lại |
| [4] | ✅ Overlooked | ⚠️ không có điểm riêng | ✅ Badloc | ✅ Swap | Box → ảnh (softmin) | Thật (COCO-bench) + tiêm nhân tạo (SYNTHIA) |
| [5] | ❌ | ✅ box sai (IoU < 0,5) | ✅ dự đoán IoU | ⚠️ không tách riêng | Box | Đúng/sai của dự đoán so với GT |
| [6] | ✅ bỏ sót hẳn (IoU = 0) | ❌ | ✅ lệch (0 < IoU < 0,5) | — (1 lớp) | Box | Thật (GT kiểm chứng bằng crowd) |
| [7] | ✅ Missing | ✅ Original-only | ✅ Misaligned | ✅ Classification | Box (khớp khi IoU ≥ 0,1) | Thật (GT gán lại, ≥ 11 người / vật thể) |
| [8] | — | — | — | — | Box → ảnh (`max`) | Không phát hiện lỗi; đo mAP sau khi train |

### Bảng 3. Vai trò của người, metric và kết quả

| # | Người làm gì | Metric chính | Kết quả nổi bật | Code |
| :---: | :--- | :--- | :--- | :--- |
| [1] | Gán từ đầu các mẫu model kém tự tin | Chi phí, % tự gán, mean IoU | 39% ảnh tự gán, tiết kiệm khoảng 27% | Không có |
| [2] | Xem top-200 đề xuất | AUROC, max F1, precision@200 | BDD100K mô phỏng: AUROC 96,30 (score chỉ 76,82) | Không tìm thấy |
| [3] | Sửa vị trí, kích thước box | mIoU, thời gian / ảnh | mIoU +0,7 điểm; thời gian −7,2% | `mos-ks/MUHA` (MIT) |
| [4] | Xem ảnh điểm thấp nhất trước | AP, Precision@100, Precision@T | COCO-full P@100: 0,71 (per-image mAP: 0,22) | `cleanlab` (Apache-2.0) |
| [5] | Không có (GT chỉ để train meta model) | Accuracy, AUROC, R² | AUROC tới 99,93%; R² hơn chỉ dùng score trung bình 4,86 điểm | `schubertm/MetaDetect` (không có license) |
| [6] | Trả lời microtask có/không | Số lỗi tìm được theo thời gian người làm | ≥ 18% nhãn pedestrian KITTI thiếu/sai; phương pháp tốt nhất vẫn sót tới 66% | `rechecked` (MIT) |
| [7] | Crowd ≥ 11 người / vật thể; 3 chuyên gia kiểm mẫu | AP, Precision, Recall, F1 | Score (≈ B1) thắng ở cả 4 dataset (F1 KITTI 59,29); GT gốc KITTI sót khoảng 41,5% vật thể | `Uncertainty-aware-Object-Detection` (nhãn CC BY-SA 4.0) |
| [8] | Gán toàn bộ box của ảnh được chọn | mAP@0,5 theo từng vòng | Giảm tới 82% chi phí gán; ở τ = 0,99 khoảng 96% nhãn tự gán đúng | `NVlabs/AL-SSL` (phi thương mại) |

### Nhận xét nhanh

- **Chỉ [2] dùng BDD100K**, và chỉ phần ảnh ban ngày, trời quang. Phần lớn nguồn đánh giá trên KITTI ([3], [5], [6], [7]), gần BDD100K nhất về bối cảnh lái xe.
- **Chỉ [1], [3], [5] đúng chiều M29** (kiểm tra nhãn do model tạo), và **cả ba đều không có tín hiệu cho FN**. Đây là khoảng trống lớn nhất M29 phải tự giải quyết.
- **Chỉ [2] và [7] phủ đủ 4 loại lỗi**, nhưng kết luận ngược nhau về baseline score: thua xa trên lỗi mô phỏng ([2]), thắng trên lỗi thật ([7]).
- **Chưa nguồn nào đo trên lát cắt đêm/mưa** của dữ liệu lái xe.

---

## Bài học chung cho M29

1. **Hai tầng giảm tải cho hiệu quả khác nhau.** Tầng lọc ảnh ([1]: khoảng 39% ảnh được tự gán, tiết kiệm khoảng 27% chi phí) tạo phần lớn mức giảm tải. Tầng hỗ trợ trong ảnh ([3]: tô màu box, −7% thời gian; [6]: microtask thay vì vẽ box) chủ yếu giúp review nhanh và chuẩn hơn. M29 có cả hai tầng, nên báo cáo tách riêng.
2. **Baseline confidence: kết quả trái chiều.** Trên lỗi mô phỏng ở BDD100K, score và entropy thua xa ([2]: AUROC 72–77 so với 96). Trên lỗi thật ở 4 dataset, score lại thắng mọi phương pháp phức tạp ([7]). M29 cần đánh giá trên cả lỗi mô phỏng lẫn lỗi thật, và giữ B1 là baseline nghiêm túc.
3. **Gộp box → ảnh có 3 lựa chọn:** trung bình ([1], [3]) dễ bị pha loãng; `max` ([8]); softmin ([4]) nằm giữa. Nên thử cả 3 trong ablation.
4. **GT không hoàn hảo, nhất là thiếu box** ([2], [3], [6], [7]). Theo [7], GT gốc của KITTI bỏ sót khoảng 41,5% vật thể. Khi benchmark M29 trên BDD100K, cần kiểm tra tay nhóm "FP tự tin cao" trước khi tính là lỗi của model.
5. **FN là loại lỗi khó nhất:** muốn tìm phải xem toàn ảnh ([6]). Nên định tuyến riêng: ảnh nghi FN mở toàn ảnh trên CVAT; box nghi FP/nhầm lớp/lệch chỉ cần xác nhận nhanh.
6. **Các thuật toán của M29 đã có bài tham chiếu:**

| Thuật toán / thành phần M29 | Bài tham chiếu |
| :--- | :--- |
| 4. LIUS (pre-NMS + Logistic) | [5] MetaDetect |
| 5. TTA lật ngang | [8] Elezi et al. |
| 7. Bất định 4 cạnh ($U_{\text{loc}}$) | [3] (mới tô theo box; tô theo cạnh còn là future work) |
| Reason Tags theo loại lỗi | [4] ObjectLab (overlooked / badloc / swap) |
| Benchmark 4 loại lỗi | [2] Schubert et al. |
| Chọn τ theo ràng buộc | [1] AWS Ground Truth |

7. **Luôn audit phần được cho qua:** [1] khuyến nghị kiểm thử trên tập con ngẫu nhiên; [3] khuyến nghị định kỳ đưa box "an toàn" ra kiểm tra; [8] cho thấy ngay ở confidence 0,99 vẫn còn khoảng 4% nhãn sai. Cả ba ủng hộ `QA_AUDIT` 5%.

---

## Khảo sát repository của 8 nguồn

> **Mục đích:** đáp ứng đầu việc "Tìm kiếm hệ thống/repository có đề tài tương tự" trong [nhật ký ngày 01/12](../nhat-ky-tuan/WEEKLY_REPORT_2026-11-30.md). Với mỗi nguồn, ghi lại **người/nhóm thực hiện, skeleton thư mục, module chính, workflow**, và những gì M29 dùng được khi dựng repo `core/`, `backend/`, `apps/`, `benchmark/`.  
> **Cách làm:** clone trực tiếp từng repo ngày 02/12/2026, đọc cây thư mục, README, file license và phần khai báo hàm. Cây thư mục bên dưới đã rút gọn, bỏ `__pycache__` và file phụ.

### Tổng hợp

| # | Repo | Nhóm thực hiện | Loại repo | License | Cập nhật cuối | Dùng cho M29 |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| [1] | Không có (dịch vụ đóng) | AWS | Chỉ có notebook ví dụ gọi API | — | — | Chỉ tham khảo workflow |
| [2] | Không tìm thấy | Schubert et al. (ĐH Wuppertal) | — | — | — | — |
| [3] | [`mos-ks/MUHA`](https://github.com/mos-ks/MUHA) | Kassem Sbeyti, Holstein et al. (KIT) | Tool review (Streamlit) + dữ liệu + phân tích R | MIT (code); CC BY-NC-SA 3.0 (dữ liệu) | 08/2026 | `apps/` |
| [3b] | [`continental/uncertainty-detection-autolabeling`](https://github.com/continental/uncertainty-detection-autolabeling) | Kassem Sbeyti et al. (co-pace GmbH, thuộc Continental AG) | Pipeline detector + hiệu chuẩn + tự gán nhãn | BSD-3-Clause | 09/2025 | `core/`, `backend/` |
| [4] | [`cleanlab/cleanlab`](https://github.com/cleanlab/cleanlab) | Cleanlab | Thư viện Python (`pip install cleanlab`) | Apache-2.0 | 01/2026 | `core/`, `benchmark/` |
| [5] | [`schubertm/MetaDetect`](https://github.com/schubertm/MetaDetect) | Marius Schubert (ĐH Wuppertal) | Script nghiên cứu | **Không có file license** | 04/2021 | `core/` (LIUS) |
| [6] | [`JonathanKlees/rechecked`](https://github.com/JonathanKlees/rechecked) | Klees, Penquitt et al. (ĐH Osnabrück, Quality Match) | Script tái lập kết quả + dữ liệu | MIT | 12/2025 | `benchmark/` |
| [7] | [`JonathanKlees/Uncertainty-aware-Object-Detection`](https://github.com/JonathanKlees/Uncertainty-aware-Object-Detection) | Penquitt, Klees et al. (ĐH Osnabrück, ĐH Wuppertal, Wayve) | Pipeline benchmark nhiều bước | Nhãn: CC BY-SA 4.0; code: không có file license | 10/2026 | `benchmark/` |
| [8] | [`NVlabs/AL-SSL`](https://github.com/NVlabs/AL-SSL) | Elezi et al. (NVIDIA, TUM) | Code train/eval của bài | NVIDIA Source Code License-NC (phi thương mại) | 03/2023 | Chỉ đọc công thức |

> **Repo không có file license** ([5], phần code của [7]): theo mặc định, tác giả giữ toàn quyền, nên chỉ đọc để hiểu rồi tự viết lại, không chép code vào repo M29.

### [1] AWS SageMaker Ground Truth: không có mã nguồn

- Ground Truth là dịch vụ đóng. Thứ công khai duy nhất là notebook ví dụ `object_detection_tutorial.ipynb` trong bộ [SageMaker Examples](https://sagemaker-examples.readthedocs.io/en/latest/ground_truth_labeling_jobs/ground_truth_object_detection_tutorial/object_detection_tutorial.html). Notebook chỉ gọi API để tạo job gán nhãn (1.000 ảnh chim), không chứa thuật toán chọn τ.
- Workflow hệ thống: xem sơ đồ ở mục [1].3.

### [2] Loss Inspection: không tìm thấy code

- Đã tìm: mục "Code, Data and Media" trên arXiv, Papers with Code, tài khoản GitHub của tác giả chính (`schubertm`, chỉ có repo MetaDetect).
- **Thay thế gần nhất:** theo README của repo [6], file `data/predictions/all_predictions.pkl` chứa sẵn dự đoán của detector kèm điểm của các phương pháp phát hiện lỗi trên KITTI (bài [6] có dùng phương pháp loss với Cascade R-CNN).

### [3] MUHA: `mos-ks/MUHA`

**Skeleton:**

```text
MUHA/
├── label.py                        # Tool review Streamlit (~1.000 dòng)
├── group_images_by_uncertainty.py  # Chia ảnh thành 3 nhóm Dễ / Vừa / Khó
├── build_site_data.py              # Sinh dữ liệu cho trang dự án
├── build_relabeled_labels.py
├── config.yaml                     # Cấu hình đăng nhập của app
├── data/
│   ├── ground_truth/{images,labels}/   # 97 ảnh KITTI + nhãn gốc
│   ├── relabeled_ground_truth/labels/  # GT tác giả gán lại (955 box)
│   ├── detector_predictions.txt        # Dự đoán EfficientDet kèm độ bất định
│   └── {low,mid,high}_uncertainty.txt  # Danh sách ảnh theo nhóm
├── analysis/                       # Phân tích thống kê bằng R
│   ├── Analysis.R
│   ├── 00_data/                    # Dữ liệu từng lượt sửa, từng box
│   └── 01_figures/
└── docs/                           # Trang dự án tĩnh (GitHub Pages): index.html, viewer.js
```

**Module chính:**
- `label.py`: class `BoundingBoxLabeler` gồm sidebar cấu hình (thư mục ảnh, file dự đoán), chọn loại độ bất định, thanh trượt ngưỡng, vẽ/sửa box, thống kê số box. Hàm `uncertainty_to_color()` đổi độ bất định thành màu viền box.
- Chọn giao diện bằng tham số URL `treatment`: `sigma_0` (không tô màu, nhóm đối chứng), `sigma_1` (tô màu theo độ bất định, nhóm thử nghiệm), `sigma_2` (thêm làm mờ box chắc chắn, bản đang phát triển). Thêm `labeler=relabel` để vào chế độ tác giả gán lại GT.
- ⚠️ Trong `label.py`, mỗi người tham gia được chọn ngẫu nhiên **5 ảnh nhóm Vừa + 10 ảnh nhóm Khó** (`random.sample`), khác mô tả 5 Dễ / 5 Vừa / 5 Khó ở mục [3].5. Cần đối chiếu lại bài.
- `analysis/Analysis.R`: toàn bộ kiểm định thống kê trong bài (`lme4`, `lmerTest`, `coin`).

**Workflow:**

```text
detector_predictions.txt (tính sẵn bằng repo [3b])
   │
   ▼
group_images_by_uncertainty.py ──► 3 nhóm ảnh Dễ / Vừa / Khó
   │
   ▼
streamlit run label.py  (?treatment=sigma_0 hoặc sigma_1) ──► Người sửa box
   │
   ▼
analysis/00_data ──► Analysis.R ──► Kết quả thống kê + hình
```

**M29 dùng được (`apps/`):**
- Tách **tool review** (`label.py`), **phân tích** (`analysis/`) và **dữ liệu** (`data/`) thành 3 phần riêng.
- Chọn giao diện A/B bằng tham số URL: cách đơn giản để chạy Pilot A/B trên Web lọc.
- `uncertainty_to_color()` là chỗ tham khảo cho chức năng tô đỏ box nghi sai.
- Repo không chứa detector: dự đoán được tính trước rồi nạp vào tool. M29 cũng nên tách inference khỏi Web lọc như vậy.

### [3b] Repo detector của [3]: `continental/uncertainty-detection-autolabeling`

> Repo của nhóm tác giả [3], cài đặt 4 bài trước đó của họ (hậu xử lý độ bất định vị trí, chọn ngưỡng theo chi phí, học bán giám sát, active learning). Dùng EfficientDet (TensorFlow/Keras).

**Skeleton:**

```text
uncertainty-detection-autolabeling/
├── configs/
│   ├── train/       # Cấu hình train theo biến thể (orig, lossatt, mcdropout) và dataset (*_BDD)
│   ├── eval/        # eval_b.yaml (BDD100K), eval_k.yaml (KITTI), ...
│   └── inference/   # inference_b.yaml, inference_k.yaml, inference_c.yaml
├── datasets/
│   ├── BDD100K/     # bdd_tf_creator.py (chuyển sang TFRecord), bdd.pbtxt (danh sách lớp)
│   ├── KITTI/
│   └── CODA/
├── src/
│   ├── inspector.py                 # Điểm vào chung, chọn mode: export / inference / calibration / validation / auto-labeling
│   ├── calibrate_classification.py  # Hiệu chuẩn lớp: temperature scaling / isotonic
│   ├── calibrate_regression.py      # Hiệu chuẩn độ bất định vị trí (theo lớp, theo tọa độ)
│   ├── uncertainty_analysis.py      # Tự chọn ngưỡng theo chi phí (cost-sensitive thresholding)
│   ├── active_learning_loop.py
│   ├── SSL_stac.py, SSL_csd.py      # Học bán giám sát
│   ├── ssl_utils/                   # glc.py (làm sạch GT bằng dự đoán), pls.py (điểm liên quan box bị bỏ sót), ...
│   ├── backbone/, aug/, object_detection_efficientdet/, visualize/
│   └── train_flags.py, train_runner.py, eval.py, ...
└── Dockerfile
```

**Workflow (theo README):**

```text
Train (train_flags.py) ──► Export (inspector.py, mode 0)
   │
   ▼
Validation (mode 3) ──► validate_results.txt (dự đoán ghép với GT)
   │
   ▼
Calibration (mode 2) ──► Mô hình hiệu chuẩn
   │
   ▼
uncertainty_analysis.py ──► Ngưỡng tối ưu theo ngân sách lỗi
   │
   ▼
Auto-labeling (mode 5) ──► results/inference/auto_labeling/
   ├── labeled/   ảnh qua ngưỡng: tự gán nhãn
   └── examine/   ảnh có box bị lọc: cần người xem
```

**M29 dùng được:**
- **Workflow gần M29 nhất trong các nguồn:** đầu ra chia sẵn `labeled/` (≈ Auto-Approve) và `examine/` (≈ hàng đợi review).
- **Đã hỗ trợ BDD100K:** `datasets/BDD100K/`, `configs/train/*_BDD*`, `eval_b.yaml`.
- Danh sách phương pháp hiệu chuẩn có tên rõ ràng (`ts_all`, `ts_percls`, `iso_percls`, `iso_perclscoo`, ...), dùng làm danh sách thử cho thuật toán 3 và 7.
- Mẫu "một điểm vào, nhiều mode" (`inspector.py --mode`) và config tách theo giai đoạn (`train/`, `eval/`, `inference/`) áp dụng được cho `core/`.
- Hạn chế: TensorFlow + EfficientDet, không chạy thẳng với YOLO26. Chỉ lấy thiết kế và công thức.

### [4] ObjectLab: `cleanlab/cleanlab`

**Skeleton (phần liên quan):**

```text
cleanlab/
├── cleanlab/
│   ├── object_detection/
│   │   ├── rank.py      # Chấm điểm chất lượng nhãn từng ảnh
│   │   ├── filter.py    # Quyết định ảnh nào có lỗi
│   │   └── summary.py   # Thống kê, vẽ box
│   ├── internal/object_detection_utils.py
│   └── classification, segmentation, datalab, ...   # Các bài toán khác
├── docs/source/tutorials/object_detection.ipynb
└── tests/test_object_detection.py
```

**Module chính:**
- `rank.get_label_quality_scores(labels, predictions, aggregation_weights=...)` → điểm 0–1 cho mỗi ảnh. `aggregation_weights` có 3 khóa `overlooked`, `swap`, `badloc`.
- `rank.issues_from_scores(scores, threshold=0.1)` → chỉ số các ảnh dưới ngưỡng.
- `filter.find_label_issues(labels, predictions)` → mảng True/False cho mỗi ảnh, hoặc danh sách ảnh xếp theo mức nghi lỗi.
- `summary.visualize(...)` vẽ nhãn và dự đoán chồng lên ảnh; `summary.calculate_per_class_metrics`, `object_counts_per_image`, `bounding_box_size_distribution` cho thống kê.

**Định dạng đầu vào:**
- `labels[i] = {'bboxes': (L, 4) [x1, y1, x2, y2], 'labels': (L,), 'image_name': str}`
- `predictions[i][k]` = mảng `(M, 5)` `[x1, y1, x2, y2, pred_prob]` cho lớp `k` (giống đầu ra MMDetection).

**Workflow:**

```text
labels + predictions (nên là dự đoán ngoài mẫu)
   │
   ▼
rank.get_label_quality_scores ──► Điểm từng ảnh
   │
   ▼
filter.find_label_issues / rank.issues_from_scores ──► Danh sách ảnh nghi lỗi
   │
   ▼
summary.visualize ──► Người xem
```

**M29 dùng được:**
- Chia 3 tầng **chấm điểm** (`rank`) → **quyết định theo ngưỡng** (`filter`) → **báo cáo, hiển thị** (`summary`). Khớp với Risk Scoring → Policy → Web lọc của M29, nên chia `core/` theo cùng kiểu.
- Cài bằng `pip` là chạy được ngay trên BDD100K `val` (GT + dự đoán YOLO26 đổi sang định dạng trên) để dò lỗi GT trước khi benchmark.

### [5] MetaDetect: `schubertm/MetaDetect`

**Skeleton:**

```text
MetaDetect/
├── configs/
│   ├── data_config.py     # Đường dẫn dự đoán/GT, số lớp, tên lớp
│   ├── models_config.py
│   └── uq_config.py
├── src/
│   ├── uq.py                               # Điểm vào chính
│   ├── api/                                # loading_data.py, pre_process.py
│   ├── bbox_tools/                         # iou_metrics.py, nms_algorithms.py, ...
│   ├── meta_detect_metrics/md_metrics.py   # Tính đặc trưng MetaDetect cho mỗi box
│   ├── models/                             # logistic_regression.py, linear_regression.py, gradient_boosting.py
│   └── uncertainty_quantification/         # train_and_evaluate.py, true_iou.py, parameter_search.py, performance_evaluation.py
├── plot_predictions.py
└── requirements.txt                        # TensorFlow 1.14, xgboost, scikit-learn
```

**Workflow:**

```text
Detector ──► Dự đoán TRƯỚC NMS, 1 file CSV / ảnh:
             [file_path, xmin, ymin, xmax, ymax, s, category_idx, prob_sum, prob_0 … prob_C, dataset_box_id]
GT       ──► 1 file CSV / ảnh: [file_path, xmin, ymin, xmax, ymax, category_idx]
   │
   ▼
Sửa configs/data_config.py ──► python src/uq.py
   │   (theo tên module: NMS → tính đặc trưng → IoU thật với GT → train meta model → đánh giá)
   ▼
plot_predictions.py
```

**M29 dùng được (`core/`, thuật toán 4 LIUS):**
- **Định dạng CSV trước NMS** dùng được làm schema đầu ra inference của YOLO26 (head one-to-many) cho LIUS.
- `models/` có sẵn cả logistic và gradient boosting, đúng ablation đã đề xuất ở mục [5].8.
- Mỗi nhóm đặc trưng nằm ở một file riêng (`md_metrics.py`), tách khỏi phần train mô hình: nên làm tương tự.
- Code cũ (TensorFlow 1.14, 2021), không có file license: chỉ đọc để viết lại.

### [6] REC✓D: `JonathanKlees/rechecked`

**Skeleton:**

```text
rechecked/
├── data/
│   ├── validated_gt.csv              # GT người đi bộ đã kiểm chứng
│   ├── train_val_split.json
│   └── predictions/
│       ├── all_predictions.pkl       # Dự đoán detector + điểm của các phương pháp phát hiện lỗi
│       └── Cascade R-CNN.csv
├── process_kitti.py         # Nhãn KITTI → CSV (chỉ pedestrian, tập val)
├── compare_annotations.py   # So GT gốc với GT kiểm chứng → đếm lỗi
├── compile_table.py         # Chạy compare_annotations với các cấu hình trong bài → bảng
├── plot_label_errors.py     # Cắt ảnh quanh lỗi → label_error_imgs/
├── benchmark_evaluation.py  # Chấm một phương pháp phát hiện lỗi
└── cost_analysis.py         # Đánh giá chính: số lỗi tìm được theo chi phí người làm → plots/
```

**Workflow:**

```text
Nhãn KITTI ──► process_kitti.py ──► compare_annotations.py / compile_table.py ──► Số lỗi trong GT

Điểm của một phương pháp (CSV: filename, xmin, ymin, xmax, ymax, score)
   ──► benchmark_evaluation.py ──► Kết quả benchmark

all_predictions.pkl ──► cost_analysis.py ──► Đường cong số lỗi tìm được theo chi phí
```

- Repo **không** có giao diện microtask (thuộc nền tảng của Quality Match) và không có code train detector.
- Benchmark cũng được mở dưới dạng cuộc thi trên [Codabench](https://www.codabench.org/competitions/10054/).

**M29 dùng được (`benchmark/`):**
- Mọi phương pháp nộp **cùng một định dạng** `[filename, xmin, ymin, xmax, ymax, score]`, chấm bằng một script chung. M29 nên chốt schema tương tự cho đầu ra của 7 thuật toán (thêm `sample_id`).
- `cost_analysis.py` là mẫu cho biểu đồ Error Recall theo Workload Reduction.

### [7] Benchmarks are Incomplete: `JonathanKlees/Uncertainty-aware-Object-Detection`

**Skeleton (theo README, mỗi thư mục có README riêng):**

```text
Uncertainty-aware-Object-Detection/
├── configs/                        # Tham số hậu xử lý đã tune, 1 file JSON / dataset
├── dataset_tools/                  # Notebook chuyển định dạng (YOLO → COCO, soft → hard)
├── our_datasets/                   # Soft label (JSON), split train/val
├── postprocess/                    # Module lõi: CleverLabel, methods_factory, run_tuning_all, run_apply, run_calibration
├── labelerrors/                    # Script đánh số theo thứ tự chạy: 1_* → 2_* → 3_*
├── labelerrordetection/            # Đánh giá dự đoán Cascade R-CNN, Grounding DINO so với GT/VGT
├── labelerrordetectionbenchmark/   # Đường cong precision-recall các phương pháp phát hiện lỗi
├── regression_benchmark/           # inference/, training/, calibration/, evaluation/ cho 6 detector
│                                   # (Faster R-CNN, RT-DETR, Grounding DINO, OWL-ViT, ...)
└── softlabel_vs_humanperception/   # Tool cho 3 chuyên gia review (tool_reviewer_1..3.py)
```

**Workflow (7 bước theo README):**

```text
1. Hậu xử lý soft label               postprocess.run_tuning_all → postprocess.run_apply
2. Soft → hard label, tạo GT kiểm chứng (VGT)          labelerrors/1_*
3. So GT gốc với VGT → GT của lỗi nhãn (LEGT)          labelerrors/2_*
4. Đếm và phân tích lỗi                                labelerrors/3_*
5. Benchmark phát hiện lỗi                             labelerrordetection*/
6. Train/đánh giá detector trên nhãn gốc và nhãn đã sửa  regression_benchmark/
7. Hiệu chuẩn, so với cảm nhận của người               postprocess.run_calibration, softlabel_vs_humanperception/
```

- **4 loại lỗi trong LEGT:** Missing (thiếu box) · Misaligned (IoU dưới ngưỡng) · Classification (sai lớp) · Original-only (box thừa). Khớp 4 loại lỗi của M29: FN, lệch box, nhầm lớp, FP.
- README của `labelerrordetectionbenchmark/` chỉ liệt kê 4 phương pháp (Naive, Score, Loss Inspection, ObjectLab), chưa thấy MetaDetect dù bài so sánh 5.

**M29 dùng được (`benchmark/`):**
- **Đặt tên script theo thứ tự chạy** (`1_*`, `2_*`, `3_*`): nhìn tên là biết chạy trước, chạy sau.
- **Mỗi thư mục một README**, config tách riêng `configs/<dataset>.json`.
- **"Đáp án" lỗi lưu theo từng ảnh dạng JSON, có loại lỗi** (như LEGT): dùng làm định dạng đáp án khi benchmark M29 trên lỗi mô phỏng.
- Dữ liệu không có BDD100K.

### [8] Not All Labels Are Equal: `NVlabs/AL-SSL`

**Skeleton:**

```text
AL-SSL/
├── train.py                 # Vòng lặp active learning + train
├── eval.py, test.py
├── active_learning.py       # Chọn ảnh: entropy, bất nhất khi lật ngang, combined_score()
├── pseudo_labels.py         # Tự gán nhãn cho box có confidence ≥ ngưỡng (mặc định 0,99)
├── csd.py                   # Consistency khi lật ngang (theo phương pháp CSD)
├── ssd.py                   # Detector SSD
├── loaders.py, subset_sequential_sampler.py
├── data/                    # coco.py, voc0712.py, config.py, script tải dữ liệu
├── layers/                  # functions/ (detection, prior_box), modules/ (multibox_loss)
└── utils/augmentations.py
```

**Workflow:** `python train.py` (5 vòng, mỗi vòng chọn 1.000 ảnh, `--criterion_select combined`) → `python eval.py`. Yêu cầu Python 3.6, PyTorch 1.1, dựa trên repo `ssd.pytorch`.

⚠️ **Code khác cách ghi `A = H × I` ở mục [8].4.** Trong `combined_score()`, hai tín hiệu không được nhân với nhau mà **lọc 2 bước**:
1. Giữ 3.000 ảnh có entropy cao nhất (`--filter_entropy_num`, mặc định 3000), đặt điểm bất nhất của các ảnh còn lại về 0.
2. Xếp theo độ bất nhất khi lật ngang, lấy 1.000 ảnh đầu (`--acquisition_budget`).

Nên đối chiếu lại bài báo trước khi trích dẫn công thức nhân.

**M29 dùng được:**
- `class_consistency_loss_al()` (KL đối xứng giữa xác suất lớp của ảnh gốc và ảnh lật) làm tham chiếu cho thuật toán 5.
- Cách lọc 2 bước (entropy trước, bất nhất sau) là một biến thể kết hợp tín hiệu, nên đưa vào ablation cùng `H × I`.
- Không nên lấy làm mẫu skeleton: cấu trúc phẳng, commit cả `__pycache__`, code cũ, license phi thương mại.

### Gợi ý skeleton cho repo M29

| Thư mục M29 | Học từ | Gợi ý |
| :--- | :--- | :--- |
| `core/` | [4] cleanlab, [5] MetaDetect, [3b] | Tách `scoring/` (mỗi tín hiệu một file, như `md_metrics.py`) → `policy/` (ngưỡng τ, Auto-Approve, như `filter.py`) → `calibration/` (như `calibrate_*.py`). Một điểm vào có nhiều mode (như `inspector.py --mode`). |
| `backend/` | [3b] | Kết quả chia 2 nhóm "tự duyệt" / "cần xem" như `labeled/` + `examine/`; API trả kèm Reason Tags. |
| `apps/` | [3] MUHA | Tool review tách khỏi phân tích và dữ liệu; chọn giao diện A/B qua tham số URL; hàm đổi điểm rủi ro → màu box. |
| `benchmark/` | [6] rechecked, [7] | Một schema điểm chung `[sample_id, xmin, ymin, xmax, ymax, score]` cho mọi thuật toán; script đánh số theo thứ tự chạy; đáp án lỗi lưu JSON theo ảnh, có loại lỗi; README riêng mỗi thư mục. |
| `configs/` (nên thêm) | [3b], [7] | Config theo dataset và giai đoạn (`train/`, `eval/`, `inference/`). Không ghi cứng đường dẫn trong script: [6] và [7] đều bắt người dùng sửa đường dẫn trong code. |

---

## Ứng viên đọc tiếp (đợt 3)

Hướng mới: **người chỉ xác nhận box thay vì vẽ**, và công cụ mã nguồn mở để dò lỗi.

| Nguồn | Vì sao đáng đọc | Link |
| :--- | :--- | :--- |
| **We Don't Need No Bounding-Boxes** (Papadopoulos et al., CVPR 2016) | Người chỉ trả lời đúng/sai cho box do model đề xuất, không vẽ box. Trên VOC 2007, thời gian gán giảm 6–9 lần mà detector gần bằng khi giám sát đầy đủ. | [CVF](https://openaccess.thecvf.com/content_cvpr_2016/html/Papadopoulos_We_Dont_Need_CVPR_2016_paper.html) |
| **Learning Intelligent Dialogs for Bounding Box Annotation** (Konyushkova et al., CVPR 2018) | Agent tự chọn cho mỗi vật thể nên **hỏi người xác nhận box** hay **để người vẽ tay**, sao cho tổng thời gian ít nhất. | [arXiv 1712.08087](https://arxiv.org/abs/1712.08087) |
| **FiftyOne Brain — `compute_mistakenness`** (Voxel51, mã nguồn mở) | So GT với dự đoán, gắn cờ `possible_missing` (vật thể có thể bị thiếu nhãn) và `possible_spurious` (nhãn có thể thừa); có giao diện duyệt ảnh. | [Hướng dẫn](https://docs.voxel51.com/tutorials/detection_mistakes.html) |

---

## Ghi chú độ tin cậy

- [2]–[8]: số liệu đọc trực tiếp từ bản HTML trên arXiv/ar5iv; với [4] đọc thêm tài liệu cleanlab, với [8] đọc thêm README của repo code. Những số liệu chỉ đọc được qua bản tóm tắt tự động (phần cuối một số bài) đã được **bỏ ra**, không đưa vào file.
- (\*) Số liệu chi phí và cách tính score ảnh trong blog của [1] lấy qua kết quả công cụ tìm kiếm, vì không tải được thân bài blog. Các con số khớp nhau về mặt số học, nhưng nên mở link để xác nhận trước khi trích dẫn. Phần còn lại của [1] đọc trực tiếp từ tài liệu AWS.
- [3], [6] là preprint chưa qua phản biện; [7] đã được nhận ở NeurIPS 2026 nhưng số liệu trong file lấy từ bản arXiv. Số liệu có thể thay đổi ở bản chính thức.
- Phần Khảo sát repository: cây thư mục, README, license và khai báo hàm đọc trực tiếp từ bản clone ngày 02/12/2026. Các bước bên trong `src/uq.py` của [5] suy ra từ tên module, chưa đọc hết code.
- Thông tin về 2 head của YOLO26 (mục [5]) lấy từ [tài liệu Ultralytics](https://docs.ultralytics.com/guides/end2end-detection); các bản tài liệu ghi khác nhau về head mặc định, cần kiểm tra trên bản đang cài.
