# Box Calibration — $c_{\text{cal}}(c, x, y, w, h)$ `(P2)`

> **Nhóm thuật toán:** 1. Độ tự tin & Hiệu chuẩn (*Confidence & Calibration*)  
> **Đề tài:** M29 — Confidence-Based Human Review (*AI-assisted Annotation*)  
> **Tài liệu tham chiếu nội bộ:** [WEEKLY_REPORT_2026-11-30.md](../nhat-ky-tuan/WEEKLY_REPORT_2026-11-30.md)

---

## 1. Nguồn gốc & Bối cảnh ra đời

- **Nguồn gốc & Mức độ chắc chắn:**
  - Trong báo cáo tuần của nhóm, kỹ thuật này được ghi là **`Box Calibration c_cal(c, x, y, w, h) (P2)`** nhưng chưa ghi trực tiếp tên tác giả và năm công bố trong file nhật ký (nằm trong *Tài liệu gốc M29* ở Google Docs).
  - Về mặt học thuật, khái niệm hiệu chuẩn đa biến phụ thuộc đồng thời vào điểm tin cậy $c$ và tọa độ/kích thước bounding box $(x, y, w, h)$ tương ứng trực tiếp với công trình nền tảng **"Multivariate Confidence Calibration for Object Detection"** của **Fabian Küppers, Jan Kronenberger, Amirhossein Shantia và Anselm Haselhoff** (**Ruhr West University of Applied Sciences**), công bố năm **2020** tại **CVPR Workshop on Safe Artificial Intelligence for Automated Driving (SAIAD)** (`arXiv:2004.13546`).
  - *(Lưu ý: Để xác nhận 100% mã tham chiếu `(P2)` trong tài liệu nội bộ M29 có trỏ đúng bài báo Küppers et al. (2020) hay một biến thể/bài báo mới hơn, **cần đối chiếu lại bài báo gốc** trong Tài liệu gốc M29).*
- **Điểm yếu cốt lõi của phương pháp cũ mà thuật toán giải quyết:**
  - Các phương pháp hiệu chuẩn 1 chiều như **Platt Scaling** hay **Temperature Scaling** vốn được thiết kế cho bài toán **phân loại ảnh** (*image classification*), nên chỉ nhìn vào mỗi điểm tin cậy $c$ (và/hoặc nhãn lớp).
  - Chúng bỏ qua đặc thù của Object Detection: detector bị **lệch hiệu chuẩn có điều kiện (*conditional miscalibration*)** phụ thuộc vào **vị trí không gian $(x, y)$** và **kích thước $(w, h)$** của vật thể trong khung hình (ví dụ: cùng một mức `confidence`, box nhỏ ở xa hoặc box nằm sát mép ảnh thường có xác suất sai cao hơn nhiều so với box to ở trung tâm).

---

## 2. Cách hoạt động tổng quan

- **Nguyên lý cốt lõi:** Thay vì chỉ hỏi *"Điểm tự tin $c = 0.8$ thì xác suất đúng trung bình là bao nhiêu?"*, Box Calibration hỏi: *"Với điểm tự tin $c = 0.8$, nằm ở vị trí $(x, y)$ và có kích thước $(w, h)$ như thế này, xác suất box này thực sự đúng là bao nhiêu?"*. Thuật toán học một hàm hiệu chuẩn đa biến $c_{\text{cal}} = g(c, \tilde{x}, \tilde{y}, \tilde{w}, \tilde{h})$ kết hợp cả điểm tin cậy thô lẫn thông tin hình học của box.
- **Đầu vào:**
  - Bộ 5 thông số của từng detection: $(c_{\text{raw}}, x, y, w, h)$ kèm kích thước ảnh gốc $(W, H)$ để chuẩn hóa tọa độ về $[0, 1]$, và nhãn lớp.
  - Ở bước *Fit* (huấn luyện bộ hiệu chuẩn): cần thêm Ground Truth để đối chiếu từng box dự đoán và gán nhãn đúng/sai $y_{\text{match}} \in \{0, 1\}$ theo ngưỡng $\text{IoU}$ (ví dụ $\text{IoU} \ge 0.5$ hoặc $0.7$).
- **Đầu ra:** Điểm tin cậy đã hiệu chuẩn có nhận thức vị trí và kích thước $c_{\text{cal}}(c, x, y, w, h) \in (0, 1)$.
- **Các bước xử lý:**
  1. **Chuẩn hóa đặc trưng hộp (Box features):** Đưa $(x, y, w, h)$ về tỷ lệ chuẩn hóa theo kích thước ảnh $(W, H)$ (tọa độ tâm $\tilde{x}_c, \tilde{y}_c \in [0, 1]$ và độ rộng/cao $\tilde{w}, \tilde{h} \in [0, 1]$).
  2. **Biến đổi đầu vào tin cậy:** Đưa $c_{\text{raw}}$ qua hàm biến đổi phù hợp với mô hình hiệu chuẩn (như logit $\ln\frac{c}{1-c}$ trong *Multivariate Logistic Calibration*, hoặc cặp $\ln(c), \ln(1-c)$ trong *Multivariate Beta Calibration*).
  3. **Học hàm ánh xạ đa biến (Fit trên tập validation):** Kết hợp điểm tin cậy và các thành phần hình học (thường giả định độc lập có điều kiện hoặc giữ ràng buộc đơn điệu theo chiều $c$ để tránh $c_{\text{raw}}$ cao hơn lại ra điểm thấp hơn tại cùng vị trí):
     $$z_{\text{cal}} = w_0 + w_c \cdot \phi(c_{\text{raw}}) + w_x \tilde{x}_c + w_y \tilde{y}_c + w_w \tilde{w} + w_h \tilde{h}$$
     $$c_{\text{cal}} = \sigma(z_{\text{cal}}) = \frac{1}{1 + e^{-z_{\text{cal}}}}$$
     Các trọng số $w$ được tối ưu bằng Maximum Likelihood (*Binary Cross-Entropy / NLL*) dựa trên nhãn khớp Ground Truth $y_{\text{match}}$.
  4. **Suy luận (Triage):** Với dữ liệu mới, mỗi box chạy qua hàm $c_{\text{cal}}$ đã fit để xuất điểm tin cậy hiệu chuẩn làm cơ sở phân luồng.

---

## 3. Cách áp dụng vào bài toán của tôi

- **Vai trò trong pipeline `BDD100K -> YOLO -> Triage -> CVAT`:**
  - Là thuật toán hiệu chuẩn nâng cao trong **Triage Engine** (định hướng cho bản đầy đủ sau bước MVP *Temperature Scaling*).
  - Hoàn toàn tương thích với file `prelabel.json` (COCO format) do `yolo11n` hoặc `yolo26` xuất ra vì định dạng COCO **đã chứa sẵn đầy đủ 5 trường đầu vào** (`"score"` và `"bbox": [x, y, w, h]`, cùng `"width"`, `"height"` trong `"images"`), không cần can thiệp vào kiến trúc model hay trích xuất `pre-NMS`.
- **Input / Output cụ thể:**
  - **Input:** Đọc từng annotation trong `prelabel.json`: `"category_id"`, `"score"` ($c_{\text{raw}}$), `"bbox": [x, y, w, h]`, kết hợp kích thước ảnh gốc BDD100K (`1280 × 720`) để chuẩn hóa. *(Lưu ý: nên xuất `prelabel.json` từ YOLO với ngưỡng `conf` đủ thấp như `0.05–0.10` để không mất mẫu ở vùng điểm thấp).*
  - **Output:** Bổ sung `"score_cal"` ($c_{\text{cal}}$) cho từng box; các box có $c_{\text{cal}} < \tau$ được gắn cờ rủi ro (`Reason Tags`) và gom theo ảnh (`1 ảnh = 1 ticket`) để đẩy vào **CVAT** cho reviewer kiểm tra, sửa nhãn hoặc vẽ lại khung.
- **Tác dụng thực tế trên ảnh giao thông BDD100K (khắc phục YOLO *overconfident*):**
  - **Phạt các box nhỏ ở xa:** Trên ảnh giao thông đô thị, `traffic_light` ở xa, `person` trên vỉa hè hoặc `car` ở cuối đường ($\tilde{w}, \tilde{h}$ rất nhỏ) thường khiến `yolo11n` / `yolo26` nhận nhầm hoặc lệch box (`IoU < 0.7`) nhưng vẫn cho `score = 0.75–0.85`. Box Calibration học được trọng số phạt kích thước nhỏ, kéo $c_{\text{cal}}$ xuống vùng cần review.
  - **Phạt các box sát mép ảnh:** Xe cộ (`car`, `bus/truck`) đi vào/ra khung hình bị cắt một nửa ở biên trái/phải ($\tilde{x}_c \approx 0$ hoặc $1$) rất dễ bị sai biên hoặc trùng khung; mô hình hiệu chuẩn theo vị trí sẽ hạ độ tự tin ở vùng biên mạnh hơn vùng trung tâm.
  - **Đổi được thứ tự ưu tiên ngay trong cùng một lớp:** Khác với Temperature Scaling toàn cục (vốn giữ nguyên thứ tự xếp hạng trong cùng 1 lớp), hai chiếc `car` đều có $c_{\text{raw}} = 0.82$ nhưng chiếc to giữa đường có thể giữ $c_{\text{cal}} \approx 0.85$ (*Auto-Approve*), còn chiếc nhỏ sát mép đường bị hạ xuống $c_{\text{cal}} \approx 0.55$ (*Review*). Nếu fit nhãn mục tiêu với tiêu chí $\text{IoU} \ge 0.7$, $c_{\text{cal}}$ còn gián tiếp hỗ trợ phát hiện các box dễ bị lệch cạnh.

---

## 4. Ưu & Nhược điểm (khi chạy local trên 600 ảnh)

### Ưu điểm
- **Tương thích trực tiếp với `prelabel.json` (COCO format):** Chỉ dùng đúng `score` và `bbox` sẵn có, không cần chạy lại inference YOLO hay lưu tensor trung gian.
- **Tốc độ xử lý cực nhanh trên máy cá nhân:** Với 600 ảnh BDD100K (ước lượng vài nghìn đến hơn chục nghìn box), việc chuẩn hóa đặc trưng số học và fit/suy luận Logistic hoặc Beta Calibration đa biến bằng `scikit-learn` / `scipy` trên CPU chỉ mất **vài giây**, tiêu tốn rất ít RAM.
- **Quy mô 600 ảnh cải thiện rõ độ ổn định so với tập quá nhỏ (180 ảnh):** Khi chia tập calibration/test hoặc chạy *K-Fold Cross-Validation* trên 600 ảnh, các lớp phổ biến trong đô thị (`car`, `person`, `traffic_light`) có đủ số lượng box trải rộng nhiều kích thước và vị trí để mô hình học được xu hướng giảm độ tin cậy ở box nhỏ và sát mép ảnh.
- **Giải quyết đúng điểm mù của Raw Confidence & Temperature Scaling:** Bắt được các ca YOLO *overconfident* mang tính hình học (vật thể nhỏ, xa, bị cắt ở rìa ảnh).

### Nhược điểm
- **Vẫn có nguy cơ thiếu mẫu với lớp hiếm khi tách tập từ 600 ảnh:** Để đánh giá khách quan, không thể vừa fit vừa test trên cùng 600 ảnh. Khi tách phần fit và phần test (ví dụ 180/420 hoặc 300/300), các lớp xuất hiện thưa hơn như `bus`, `truck` có thể vẫn ít mẫu; nếu fit bộ trọng số riêng cho từng lớp với nhiều tham số, mô hình dễ bị *overfit* cục bộ theo phân bố của 600 ảnh đó (nên ưu tiên chuẩn hóa $L_2$, dùng chung trọng số hình học giữa các lớp hoặc dùng K-Fold Cross-Validation; ở bản hoàn chỉnh, nhóm định hướng dùng 2.000–5.000 ảnh `val` để calibration).
- **Nhạy cảm với ngưỡng `IoU` khi gán nhãn Ground Truth lúc fit:** Nếu chọn $\text{IoU} \ge 0.5$ để gán nhãn TP/FP khi fit, mô hình không phân biệt được box lệch nhẹ (`0.5 <= IoU < 0.7`); nếu siết lên $\text{IoU} \ge 0.7$, lượng mẫu dương (TP) ở nhóm vật thể nhỏ (`traffic_light`, `person` ở xa) giảm mạnh, dễ gây mất cân bằng khi học tham số.
- **Không xử lý được lỗi bỏ sót vật thể (*False Negative*):** Box Calibration chỉ tính lại điểm tin cậy cho những box đã có trong `prelabel.json`, nên những ảnh bị YOLO bỏ sót hoàn toàn vật thể vẫn cần kết hợp thêm các tín hiệu khác ngoài Nhóm 1.
