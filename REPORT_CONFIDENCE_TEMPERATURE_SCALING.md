# Báo cáo nghiên cứu cá nhân: Raw Confidence và Temperature Scaling

**Ngày:** 02/12/2026
**Phạm vi:** Thực nghiệm cá nhân phục vụ thảo luận nhóm M29; đây **chưa phải lựa chọn thuật toán chính thức**.
**Mục tiêu:** kiểm tra confidence thô và các biến thể hiệu chuẩn hậu xử lý có giúp xếp thứ tự ảnh cần review tốt hơn không.

> Báo cáo được tổng hợp từ source trong `m29-algorithm/src/m29_algorithm/`, cấu hình `m29-algorithm/configs/experiment.yaml`, kết quả benchmark đã lưu và [REPORT_VI.md](m29-algorithm/outputs/full-benchmark-2026-12-02/comparison/REPORT_VI.md). Không chạy lại inference hay benchmark khi viết báo cáo.

## 1. Mục đích nghiên cứu

YOLO26s có thể tạo box sai lớp, box lệch, box thừa hoặc bỏ sót vật thể. Confidence thấp thường giúp tìm một số box đáng ngờ, nhưng confidence không phải lúc nào cũng phản ánh đúng xác suất box đó đúng. Một box sai nhưng điểm cao có thể lọt qua bộ lọc; ảnh có một vật thể bị bỏ sót cũng không có confidence của vật thể đó để cảnh báo trực tiếp.

Nghiên cứu hai bước:

1. **Raw Confidence:** xem confidence thô có đủ để ưu tiên ảnh rủi ro hay không.
2. **Temperature Scaling (TS):** xem việc hiệu chuẩn confidence bằng dữ liệu có Ground Truth (GT) có làm xác suất dễ diễn giải hơn và hàng đợi review hiệu quả hơn không.

Kết quả đo riêng hai mục tiêu: **confidence có gần với tỉ lệ đúng thực tế hơn không** và **hàng đợi có bắt được nhiều lỗi với ít ảnh hơn không**. Hai mục tiêu này không đồng nghĩa.

## 2. Nguyên lý thuật toán

### Các khái niệm nền tảng

| Khái niệm | Giải thích / công thức | Ví dụ |
|---|---|---|
| **Logit** | Đổi xác suất p thành số thực: z = ln(p / (1 − p)). | p=0.8 thì z=ln(4)≈1.386. |
| **Sigmoid** | Đổi logit về xác suất nhị phân: σ(z) = 1 / (1 + e^(−z)). | σ(1.386)≈0.8. |
| **Softmax** | Đổi nhiều logit thành phân phối các lớp: pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). | Logit [2,1,0] cho xấp xỉ [0.665, 0.245, 0.090]. |
| **Confidence** | Điểm YOLO gắn với một detection. Điểm này được dùng như mức tin cậy; muốn hiểu là xác suất đúng thì cần kiểm tra calibration. | Một box có confidence 0.8 chưa đảm bảo rằng 8/10 box tương tự sẽ đúng. |

Trong phân loại nhiều lớp, Temperature Scaling thường áp dụng Softmax cho logit đã chia T. **Source của thực nghiệm này không có logit phân lớp gốc sau NMS**: Ultralytics chỉ trả confidence của box. Vì vậy code lấy z = ln(c / (1 − c)) từ confidence và dùng công thức nhị phân:

    c_cal = sigmoid(logit(c_raw) / T)

Đây là **logit suy ra từ confidence**, không phải logit gốc của YOLO. Calibration được đánh giá trên nhãn nhị phân “box đúng/sai” theo quy tắc matching ở IoU 0.70.

### Raw Confidence

- Giữ nguyên confidence do YOLO trả về.
- Risk của box: R_box = 1 − c_raw.
- Risk của ảnh: R_image = 1 − min(c_raw) trên các pre-label box của ảnh. Một box confidence thấp có thể kéo cả ảnh vào review.
- Ảnh không có pre-label box luôn vào review với lý do NO_DETECTION.

### Temperature Scaling

T được fit bằng cách **tối thiểu hóa Binary NLL** trên các box Calibration:

    pᵢ(T) = sigmoid(logit(cᵢ) / T)
    T* = argmin trên T>0 của  −(1/n) Σᵢ [yᵢ ln(pᵢ(T)) + (1−yᵢ) ln(1−pᵢ(T))]

Trong đó yᵢ=1 nếu detection ghép đúng lớp và IoU ≥0.70; ngược lại yᵢ=0. Code tìm beta = 1/T bằng tìm kiếm nhị phân; không huấn luyện lại YOLO.

Ví dụ với **T toàn cục thực tế = 0.7219**:

- confidence 0.80 → logit 1.386 → chia T thành khoảng 1.920 → confidence hiệu chuẩn khoảng **0.872**;
- confidence 0.20 → khoảng **0.128**.

Vì T < 1, điểm được đẩy xa 0.5: điểm cao tăng, điểm thấp giảm. Nếu T > 1 thì các điểm được kéo gần 0.5.

### Tìm T và ngưỡng review

- **T:** tìm trên 400 ảnh Calibration và GT của chúng.
- **Ngưỡng risk:** với Raw, Global, Class-wise và Condition-wise, dùng GT của 100 ảnh Validation để chọn ngưỡng có Error Recall ≥90% với ít ảnh review nhất. Nếu không có ngưỡng đạt mục tiêu thì giữ phương án khả thi tốt nhất và báo rõ.
- **Top-K:** chọn sẵn 40% ảnh có risk cao nhất; không tìm ngưỡng confidence.
- **Test:** chỉ tạo queue sau khi T và policy đã cố định; GT test chỉ dùng để chấm kết quả.

Ngưỡng pre-label **0.25** trong config là ngưỡng đưa box vào tập nhãn nháp. Nó khác với ngưỡng risk ảnh được chọn trên Validation.

| Phương pháp threshold | Ngưỡng risk ảnh đã chọn | Diễn giải gần đúng trên confidence nhỏ nhất |
|---|---:|---|
| EXP01 Raw | 0.5936 | review nếu min raw confidence ≤0.4064 |
| EXP03 Global TS | 0.6282 | review nếu min global-calibrated confidence ≤0.3718 |
| EXP04 Class-wise TS | 0.6321 | review nếu min class-wise confidence ≤0.3679 |
| EXP05 Condition-wise TS | 0.6462 | review nếu min condition-wise confidence ≤0.3538 |

Ngưỡng confidence tương đương chỉ diễn giải cho box nhỏ nhất trong ảnh; ảnh không có prediction vẫn luôn review.

### Điểm mạnh và điểm yếu

| Phương pháp | Điểm mạnh | Điểm yếu |
|---|---|---|
| Raw Confidence | Rất đơn giản, nhanh, dễ giải thích; baseline cần thiết. | Confidence có thể lệch xác suất đúng; một box sai tự tin cao và lỗi FN khó phát hiện chỉ từ score. |
| Temperature Scaling | Hậu xử lý nhẹ; NLL/ECE có thể cải thiện mà không sửa detector. | Cần GT hiệu chuẩn đại diện; global T không đổi thứ tự score; calibration tốt không đảm bảo phát hiện tốt ảnh lỗi. |
| Class-wise / Condition-wise TS | Cho phép score hiệu chuẩn khác nhau giữa lớp hoặc điều kiện ảnh. | Cần nhiều ví dụ đúng và sai cho từng nhóm; nhóm ít dữ liệu phải fallback về global và nhóm đủ mẫu vẫn có thể xếp hạng ảnh chưa tốt hơn. |

## 3. Dữ liệu thực nghiệm

| Tập | Số ảnh | Vai trò | GT được dùng thế nào? |
|---|---:|---|---|
| **Train** | 0 ảnh trong nghiên cứu này | Train thường dùng cập nhật trọng số detector. | Không có bước train YOLO trong thực nghiệm. YOLO26s là model pretrained COCO, được giữ cố định. |
| **Calibration** | 400 | Fit T toàn cục / theo lớp / theo điều kiện. | Matching với GT tạo nhãn box đúng/sai; dùng trong NLL fit. |
| **Validation** | 100 | Chọn ngưỡng risk cho các phương pháp threshold; xem đường trade-off. | GT được dùng để chọn policy trước khi test. Top-K 40% có ngân sách cố định. |
| **Test** | 600 | Tập CVAT cases độc lập để đánh giá và xuất review queue. | GT **không** được dùng fit T hoặc chọn ngưỡng; chỉ chấm metrics sau khi queue đã tạo. |
| **Smoke Test** | 20 | Kiểm tra pipeline đọc manifest, inference, matching và xuất artifact. Chia 8 Calibration / 4 Validation / 8 Test trong lượt smoke. | GT dùng để xác nhận pipeline chạy xuyên suốt; không gộp các ảnh/metrics smoke vào kết quả chính. |

Calibration và Validation là ảnh BDD100K val lấy riêng ngoài 600 CVAT cases; chúng không được tải lên CVAT trong benchmark. Tất cả split được gom theo prefix video nguồn, không chia cùng video qua nhiều split. Audit ghi nhận 267 source groups ở Calibration, 59 ở Validation, 567 ở Test và không có leakage. **Không huấn luyện lại YOLO26**; nghiên cứu chỉ hiệu chuẩn score và xếp hàng review. Trên 1.100 ảnh, inference lưu 323.504 candidates từ confidence 0.001; 10.726 box đạt ngưỡng pre-label 0.25, trong đó test có 5.890 box.

## 4. Các phương pháp đã triển khai

Cả năm phương pháp dùng cùng một lần inference YOLO26s và cùng bộ pre-label có confidence ≥0.25.

| Phương pháp | Input → phép biến đổi → policy | Đầu ra |
|---|---|---|
| **EXP01: Raw Confidence** | Confidence thô → R_image = 1 − min(c) → ngưỡng được chọn trên Validation. | Review queue theo risk thô; đây là baseline. |
| **EXP02: Temperature Scaling + Top-K** | Confidence → Global TS → risk ảnh → lấy Top-K theo ngân sách review 40%. | 240 ảnh test vào review; không áp ngưỡng confidence. |
| **EXP03: Global TS + Thresholding** | Một T chung cho mọi box → risk ảnh → ngưỡng Validation. | Queue theo confidence đã hiệu chuẩn toàn cục. |
| **EXP04: Class-wise TS** | T riêng theo lớp nếu đủ support; thiếu support thì dùng global T → ngưỡng Validation. | Queue có thể đổi thứ tự giữa các lớp. |
| **EXP05: Condition-wise TS** | T theo bucket thời tiết/thời điểm nếu đủ support; thiếu support thì fallback global → ngưỡng Validation. | Queue có thể đổi thứ tự giữa các điều kiện ảnh. |

Condition bucket được gom thành night, rain, fog_snow, dawn_dusk_overcast, day_clear và other.

Sơ đồ luồng; nhánh Validation chọn policy threshold, còn GT Test chỉ chấm kết quả sau khi queue đã cố định:

```mermaid
flowchart TD
    I["1,100 ảnh: 400 Calibration / 100 Validation / 600 Test"] --> Y["YOLO26s cố định, inference một lần"]
    Y --> P["Pre-label boxes có confidence ≥ 0.25"]
    CGT["Calibration GT: box đúng/sai tại IoU 0.70"] --> TG["Fit T toàn cục"]
    CGT --> TC["Fit T theo lớp"]
    CGT --> TN["Fit T theo condition"]

    P --> R1["EXP01: risk từ confidence thô"]
    R1 --> V1["Validation chọn ngưỡng"]
    V1 --> Q1["Queue EXP01"]

    P --> TG
    TG --> R2["EXP02: risk global TS, Top-K 40%"]
    R2 --> Q2["Queue EXP02"]
    TG --> R3["EXP03: risk global TS"]
    R3 --> V3["Validation chọn ngưỡng"]
    V3 --> Q3["Queue EXP03"]

    TC --> R4["EXP04: risk class-wise TS"]
    R4 --> V4["Validation chọn ngưỡng"]
    V4 --> Q4["Queue EXP04"]

    TN --> R5["EXP05: risk condition-wise TS"]
    R5 --> V5["Validation chọn ngưỡng"]
    V5 --> Q5["Queue EXP05"]

    Q1 --> M["Đo metrics sau khi khóa queue"]
    Q2 --> M
    Q3 --> M
    Q4 --> M
    Q5 --> M
    TGT["Test GT"] -. "chỉ dùng để chấm" .-> M
```

Triển khai nằm trong [benchmark.py](m29-algorithm/src/m29_algorithm/benchmark.py), [calibration.py](m29-algorithm/src/m29_algorithm/calibration.py), [matching.py](m29-algorithm/src/m29_algorithm/matching.py), [metrics.py](m29-algorithm/src/m29_algorithm/metrics.py), [policy.py](m29-algorithm/src/m29_algorithm/policy.py) và [cấu hình](m29-algorithm/configs/experiment.yaml).

## 5. Thông số và tiêu chí đánh giá

### Thông số cấu hình chính

| Thông số | Giá trị thực tế | Cách đọc |
|---|---:|---|
| Model / kích thước ảnh | YOLO26s pretrained COCO / imgsz 1280 | Model giữ cố định; không fine-tune trên BDD100K. |
| Candidate floor | 0.001 | Lưu candidate để phân tích; không phải ngưỡng pre-label. |
| Pre-label confidence | 0.25 | Box dưới 0.25 không đi vào tập pre-label chính thức dùng để review. |
| NMS IoU | 0.70 | Cấu hình lọc box trùng của detector; khác với IoU dùng matching GT. |
| Matching IoU chính | 0.70 | Cùng lớp và IoU ≥0.70 mới là detection đúng. |
| Ngưỡng localization | IoU ≥0.10 và <0.70 | Box cùng lớp nhưng định vị chưa đủ đúng được gắn Localization Error. |
| Target Error Recall | 0.90 | Ngưỡng chọn policy threshold trên Validation. |
| Ngân sách Top-K chính | 40% | EXP02 review 240/600 ảnh. Mục tiêu workload của đề tài là ≥50% MVP, ≥60% mục tiêu đầy đủ. |
| QA audit | 5% ảnh Auto-Approve | Lấy mẫu ngẫu nhiên với seed 29; báo cáo riêng metrics sau audit. |
| Calibration group | Class: ≥20 positive và ≥20 negative; condition: ≥50 mỗi loại | Nếu thiếu một phía, nhóm fallback về global T. |

### Ý nghĩa metric

| Metric / thuật ngữ | Công thức / quy tắc | Cách đọc |
|---|---|---|
| **Temperature T** | c_cal = sigmoid(logit(c) / T). | T<1 làm score xa 0.5 hơn; T>1 kéo score về 0.5. |
| **Confidence threshold** | Policy threshold so sánh với risk ảnh R_image = 1 − min(c); pre-label threshold 0.25 là bước khác. | Score ≥ ngưỡng thì đưa ảnh vào review; ảnh trống luôn review. |
| **IoU** | Diện tích giao / diện tích hợp của hai box. | Ngưỡng cao yêu cầu box khớp vị trí chặt hơn; báo cáo độ nhạy thêm ở 0.50 và 0.75. |
| **Risk score** | Box: R_box = 1 − c; ảnh: R_image = 1 − min(c). | Cao hơn nghĩa là ảnh có ít nhất một pre-label box confidence thấp hơn. |
| **Top-K** | Xếp ảnh theo risk giảm dần, lấy số ảnh theo ngân sách. | 40% trên 600 ảnh tương đương 240 ảnh; tie-break theo sample ID. |
| **ECE** | ECE = Σ_b (n_b/n) × abs(accuracy_b − confidence_b), ở đây chia 10 bin chính. | Sai khác calibration trung bình có trọng số; thấp hơn thường tốt hơn nhưng phụ thuộc số bin. |
| **NLL** | Cross-entropy trên nhãn đúng/sai của box. | Phạt nặng dự đoán xác suất sai nhưng quá tự tin; thấp hơn tốt hơn. |
| **Brier Score** | Brier = (1/n) Σ_i(p_i − y_i)². | Sai số bình phương của xác suất; thấp hơn tốt hơn. |
| **Error Recall** | Error events nằm trong ảnh review / tổng error events. | Bao nhiêu lỗi của detector được giữ lại để người xem xét. |
| **Image Error Recall** | Ảnh có lỗi được review / tổng ảnh có lỗi. | Đếm ảnh lỗi, không cân theo số lỗi trong mỗi ảnh. |
| **Workload Reduction** | 1 − review_count / test_image_count. | Tỉ lệ ảnh không nằm trong queue ưu tiên; không phải giảm thời gian thao tác đã đo. |
| **Review Precision** | Ảnh có ≥1 error event trong queue / số ảnh queue. | Bao nhiêu ảnh review có ít nhất một lỗi theo protocol. |
| **Error Leakage Rate** | Error events ngoài queue / tổng error events = 1 − Error Recall. | Phần lỗi bị để ngoài queue ưu tiên. |

**Quy tắc loại lỗi:** một prediction chỉ nhận tối đa một lỗi chính. Prediction không ghép được cùng lớp tại IoU ≥0.70 nhưng cùng lớp có IoU ≥0.10 được tính Localization; box phủ GT lớp khác đủ mức matching được tính Wrong Class; prediction còn lại là FP. GT chưa được ghép là FN. FN không có confidence box nên không thể fit T trực tiếp.

## 6. Kết quả thực nghiệm

### Calibration và T đã fit

Global TS được fit trên **3.913 pre-label boxes Calibration**: 2.118 positive / 1.795 negative. NLL trên Calibration giảm từ **0.54467 xuống 0.53567**. T=**0.7219**; ví dụ c=0.80 được đổi thành khoảng 0.872.

Các nhóm fitted có T khác nhau đáng kể: class-wise car=0.593, truck=3.658, person=1.094, bus=0.920, traffic light=0.656; bike, motor, traffic sign và train fallback về global vì thiếu positive/negative support. Condition-wise: night=0.629, day_clear=0.759, rain=0.783, dawn_dusk_overcast=0.721, other=0.778; fog_snow fallback về global.

Trên **5.890 box test**, 10-bin calibration metrics:

| Score | NLL ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|
| Raw | 0.53233 | 0.17747 | 0.06774 |
| Global TS | 0.51928 | 0.17362 | 0.03252 |
| Class-wise TS | **0.50743** | **0.17080** | 0.03487 |
| Condition-wise TS | 0.51932 | 0.17355 | **0.03174** |

NLL/Brier thấp hơn và reliability diagram gần đường chéo hơn cho thấy confidence box được hiệu chuẩn tốt hơn theo nhãn matching. Đây là **calibration theo box**, không phải xác suất ảnh không có lỗi.

![Reliability diagram trên test: Raw và các biến thể TS](m29-algorithm/figures/confidence_temperature/01_reliability_diagram.png)

![So sánh ECE, NLL và Brier trên test](m29-algorithm/figures/confidence_temperature/09_calibration_metrics.png)

### Năm policy trên 600 ảnh test

Kết quả dưới đây là trước khi cộng ảnh QA audit. Tổng có **8.940 error events** theo protocol IoU 0.70.

| Phương pháp | Policy / ngưỡng risk | Review / Auto-Approve | Lỗi bắt / tổng | Error Recall | Image Error Recall | Workload Reduction | Lỗi lọt |
|---|---|---:|---:|---:|---:|---:|---:|
| EXP01 Raw | Threshold 0.5936 | 538 / 62 | 8.392 / 8.940 | 93.87% | 89.67% | 10.33% | 548 |
| EXP02 Global TS | Top-K 40% | 240 / 360 | 4.110 / 8.940 | 45.97% | 40.00% | 60.00% | 4.830 |
| EXP03 Global TS | Threshold 0.6282 | 538 / 62 | 8.392 / 8.940 | 93.87% | 89.67% | 10.33% | 548 |
| EXP04 Class-wise TS | Threshold 0.6321 | 523 / 77 | 8.235 / 8.940 | 92.11% | 87.17% | **12.83%** | 705 |
| EXP05 Condition-wise TS | Threshold 0.6462 | 531 / 69 | 8.322 / 8.940 | 93.09% | 88.50% | 11.50% | 618 |

Tất cả policy threshold đều đạt target Error Recall ≥90% trên Validation. Trên Test, Review Precision là 100% cho cả năm policy; đồng thời Auto-Approve Error Rate cũng là 100%. Nghĩa là theo cách matching và mapping hiện tại **cả 600 ảnh test đều có ít nhất một error event**; không có nghĩa mọi box trong các ảnh đó đều sai. Đây là kết quả đáng chú ý cần kiểm tra thêm với người gán nhãn và ontology.

5% audit lấy thêm lần lượt **3 / 18 / 3 / 4 / 3 ảnh** cho EXP01–05. Sau khi thêm audit, queue tương ứng thành **541 / 258 / 541 / 527 / 534 ảnh** và Error Recall thành **94.19% / 48.76% / 94.19% / 92.52% / 93.38%**. Mẫu audit nhỏ, không nên xem đây là bảo đảm chất lượng.

### So sánh cùng ngân sách review

Để so ranking cùng điều kiện, lấy 40% ảnh (240 ảnh) theo risk của từng phương pháp, bất kể policy threshold đã chọn ở bảng trên:

| Ranking | Error Recall tại 40% review |
|---|---:|
| Raw Confidence | 45.97% |
| Global TS / EXP02 Top-K | 45.97% |
| Class-wise TS | 44.92% |
| Condition-wise TS | 45.58% |
| Random sampling, trung bình 10 seed | 39.27% ± 0.98 điểm % |

Raw/Global TS nhỉnh hơn random, nhưng ở ngân sách này đều bỏ lọt hơn một nửa error events. Class-wise và condition-wise chưa cải thiện ranking Top-K so với Raw trong lần chạy này.

![Error Recall theo workload ở ngân sách review bằng nhau](m29-algorithm/figures/confidence_temperature/05_recall_workload.png)

Tại policy threshold chính, 8.940 lỗi gồm **6.265 FN, 1.557 Localization, 885 FP, 233 Wrong Class**. Raw/Global bắt 5.791 FN, 1.520 Localization, 859 FP, 222 Wrong Class; Top-K 40% bắt 2.747 FN, 793 Localization, 465 FP, 105 Wrong Class.

![Error Recall theo loại lỗi tại các policy đã chọn](m29-algorithm/figures/confidence_temperature/10_error_type_recall.png)

Độ nhạy IoU 0.50 / 0.70 / 0.75 được tính lại trên **cùng queue đã chọn ở 0.70**, không fit lại T hay chọn lại threshold. Error Recall của Raw lần lượt là 93.41% / 93.87% / 93.93%; Global TS cho cùng kết quả. Điều này cho thấy kết luận chính không đổi theo ba ngưỡng matching này.

### KPI M29

- **Error Recall ≥90%:** đạt ở EXP01, EXP03, EXP04, EXP05 (92.11–93.87%); EXP02 chỉ 45.97%.
- **Workload Reduction ≥50% MVP / ≥60% mục tiêu:** chỉ EXP02 đạt 60%, nhưng Error Recall không đạt.
- Không có policy nào đồng thời đạt hai KPI trên. Chẩn đoán frontier trên Test cho mức giảm workload tối đa khoảng **15.67%** với Raw/Global/Class-wise và **16.67%** với Condition-wise khi yêu cầu Error Recall ≥90%. Đây là phân tích hậu nghiệm để hiểu trade-off, **không dùng chọn policy** vì có dùng nhãn Test.
- Chưa đo thời gian thao tác CVAT; Workload Reduction chỉ là tỉ lệ số ảnh, không được diễn giải thành số phút tiết kiệm.

## 7. Nhận xét và đề xuất

### Vì sao Raw và Global TS giống nhau?

Với T>0, phép sigmoid(logit(c) / T) là đơn điệu tăng. Box confidence thấp/cao giữ nguyên thứ tự; risk ảnh dựa trên min confidence cũng giữ thứ tự. Vì vậy Global TS **không thể thay đổi Top-K** so với Raw. Benchmark kiểm tra và xác nhận thứ tự/queue Top-K tương đương; hai policy threshold cũng tạo cùng queue 538 ảnh trong lần chạy này. T làm score dễ diễn giải hơn, nhưng không tự tạo thông tin xếp hạng mới.

### Vì sao chưa đạt đồng thời hai KPI?

Risk hiện tại lấy confidence nhỏ nhất của các box có mặt. Tuy nhiên hơn 70% lỗi events là FN; một FN không có score. Ảnh có FN chỉ được ưu tiên nếu các prediction còn lại hoặc điều kiện ảnh cũng tạo risk cao. Khi chỉ review 240 ảnh, model không xếp được đủ ảnh chứa nhiều FN lên đầu. Tốt hơn về ECE không giải quyết phần thông tin bị thiếu đó.

### Hạn chế

1. Chỉ 400 ảnh Calibration; một số class/condition ít positive hoặc negative nên phải fallback global. Truck có T=3.66, cần thêm dữ liệu kiểm tra độ ổn định.
2. YOLO26s dùng ontology COCO trong khi GT là BDD100K: stop sign chỉ ánh xạ một phần sang traffic sign; rider không có class riêng. Lane/area annotations ngoài phạm vi box.
3. Matching phụ thuộc IoU 0.70 và pre-label threshold 0.25. Kết quả áp dụng cho protocol này; chưa chứng minh trên tập ảnh khác hoặc model khác.
4. Confidence sau NMS không phải logit gốc; TS hiện là binary calibration cho box đúng/sai.
5. Metric calibration là theo box; triage là theo ảnh và tính cả FN. Hai level này chưa khớp hoàn toàn.

### Hướng nghiên cứu tiếp — chưa triển khai / chưa phải phương án nhóm

- **Tiếp tục benchmark Global/Condition-wise TS** như bước hiệu chuẩn rẻ, nhưng ghép với các tín hiệu phát hiện FN, TTA/LIUS, bất thường hình học hoặc ưu tiên class/condition hiếm mà thành viên khác đang nghiên cứu.
- Xây score ở **mức ảnh** có thể dùng số lượng/loại box, độ bất đồng TTA, box sát biên/nhỏ, context và chỉ báo vật thể có thể bị bỏ sót; sau đó hiệu chuẩn/hiệu chỉnh threshold trên Validation và đánh giá trên test mới.
- Thử calibration có xét localization/box geometry thay vì chỉ score; tham khảo Küppers et al. và Pathiraja et al.
- Bổ sung ảnh có GT cho nhóm hiếm, đo inter-annotator/GT quality, và xác nhận các ảnh Auto-Approve bằng audit lớn hơn trước khi xem xét áp dụng.
- Giữ nguyên Raw làm baseline; chưa đủ bằng chứng để tuyên bố một biến thể là phương án chính thức của M29.

## 8. Tài liệu tham khảo

1. **Guo, Pleiss, Sun & Weinberger (2017), “On Calibration of Modern Neural Networks,” ICML.** Đánh giá calibration của mạng hiện đại và đề xuất Temperature Scaling một tham số như bước hậu xử lý đơn giản, thường giảm lỗi calibration trên bài toán phân loại. [PMLR](https://proceedings.mlr.press/v70/guo17a.html)
2. **Küppers, Kronenberger, Shantia & Haselhoff (2020), “Multivariate Confidence Calibration for Object Detection,” CVPR Workshops.** Nghiên cứu calibration detection và chỉ ra confidence có thể phụ thuộc vị trí/kích thước box; đề xuất đưa thông tin box vào calibration thay vì chỉ dùng confidence. [CVF Open Access PDF](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w20/Kuppers_Multivariate_Confidence_Calibration_for_Object_Detection_CVPRW_2020_paper.pdf)
3. **Pathiraja, Gunawardhana & Khan (2023), “Multiclass Confidence and Localization Calibration for Object Detection,” CVPR.** Đề xuất cách hiệu chuẩn lúc train để cùng xử lý confidence lớp và localization; là hướng tham khảo cho nghiên cứu sâu hơn, khác thực nghiệm hiện tại vì M29 đang giữ detector cố định. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/html/Pathiraja_Multiclass_Confidence_and_Localization_Calibration_for_Object_Detection_CVPR_2023_paper.html)
4. **Kuzucu, Oksuz, Sadeghi & Dokania (2024), “On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines,” ECCV.** Phân tích các điểm dễ gây kết luận sai trong đánh giá calibration detection, gồm threshold/metric và localization; nhấn mạnh cần đánh giá calibration cùng accuracy/error phù hợp với cách detector được dùng. [Springer ECCV chapter](https://link.springer.com/chapter/10.1007/978-3-031-72664-4_11)

---

### Artifact và source liên quan

- Kết quả chính: [benchmark_summary.csv](m29-algorithm/outputs/full-benchmark-2026-12-02/comparison/benchmark_summary.csv), [iou_sensitivity.csv](m29-algorithm/outputs/full-benchmark-2026-12-02/comparison/iou_sensitivity.csv).
- Unit tests cho Calibration, matching, policy và metrics: `m29-algorithm/tests/`.
- Báo cáo này là tài liệu nghiên cứu cá nhân để nhóm phản biện/thảo luận; không thay cho quyết định chung của M29.
