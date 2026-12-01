# Báo cáo Tuần 1 — Ngày 30/11/2026

> **Trạng thái:** Tuần 1 — Khởi động & Phân công nghiên cứu thuật toán  
> **Đề tài:** M29 — Confidence-Based Human Review (*AI-assisted Annotation*)  
> **Bộ dữ liệu:** BDD100K  
> **Nhân sự:** 5 thành viên (Tiến, Trân, Trinh, Đăng, Sang) — *Tên nhóm: Giữ nguyên*  
> **Cuộc họp tiếp theo:** Chiều 01/12/2026 (Họp offline chốt tổ hợp thuật toán)

**Tài liệu liên quan:**
- [Tài liệu gốc M29](https://docs.google.com/document/d/1IzTvWyOxrrfrfXnJjPp-A6ataO9BAd_81LaG1TbdUR0/edit?tab=t.0)
- [Kế hoạch thống nhất (Triage Service + CVAT)](https://docs.google.com/document/d/12dzCvSr3A_qOETmZ01JmJybiFmwQgxfnRfEEmSQMedM/edit)
- [Bảng so sánh 8 thuật toán & phân công](https://docs.google.com/document/d/12kY2KOsy7rz9afd3tHno_75wW8Pj7Sn0ZLHmt2b9eBM/edit)

---

## Tóm tắt tuần (TL;DR)

Nhóm đã hoàn thành buổi họp khởi động tối **30/11/2026**, thống nhất giữ nguyên tên nhóm, làm rõ bản chất đề tài (**lọc lỗi ở mức vật thể/box rồi gom theo ảnh đưa vào Web lọc & CVAT**), phân công 5 thành viên nghiên cứu 8 thuật toán và chốt lịch họp offline **chiều 01/12/2026** để quyết định tổ hợp thuật toán chính thức cùng kế hoạch triển khai Web lọc ảnh MVP.

---

## 1. Đề tài & Xác định mục tiêu

Đề tài **M29 — Confidence-Based Human Review** giải quyết bài toán tối ưu khâu kiểm duyệt nhãn do AI tạo trước (*AI Pre-labeling*) trên bộ dữ liệu lái xe tự hành **BDD100K**.

- **Vấn đề cần giải quyết:**
  - Nếu bắt người duyệt kiểm tra **100% ảnh** (*Full Review*) sẽ tốn nhiều nhân lực và dễ gây mệt mỏi thị giác (*Review Fatigue*).
  - Nếu chỉ lọc đơn giản theo **điểm confidence thô thấp** (*Naïve Confidence*) sẽ bỏ sót nhóm lỗi nguy hiểm: AI **tự tin sai** (*overconfident*), **lệch cạnh box** (`IoU < 0,7`), hoặc **bỏ sót hẳn vật thể** (*False Negative*).
- **Mục tiêu cốt lõi:** Chấm điểm rủi ro cho từng dự đoán (box), tự động cho qua các ảnh sạch (*Auto-Approve*) và chỉ đưa ảnh có tín hiệu bất thường vào **Review Queue** kèm lý do cảnh báo (*Reason Tags*).
- **Đầu ra dự kiến:**
  1. Bộ **Review Policy** đa tín hiệu (chấm điểm & phân loại).
  2. **Web lọc ảnh MVP** + tích hợp công cụ gán nhãn **CVAT**.
  3. **Báo cáo Offline Benchmark & Pilot A/B** trên tập dữ liệu BDD100K có Ground Truth.
- **Chỉ tiêu kỳ vọng (KPI):**
  - **Error Recall $\ge 90\%$** (giữ lại ít nhất 90% lỗi thật của model trong hàng đợi review).
  - **Workload Reduction $\ge 60\%$** (giảm ít nhất 60% số ảnh cần người xem lại; mốc tối thiểu cho Rapid MVP là $\ge 50\%$).
  - Đánh giá theo đủ 4 loại lỗi (`FP`, `FN`, nhầm lớp, lệch box `IoU < 0,7`) và các lát cắt ngày/đêm, thời tiết, lớp hiếm.

---

## 2. Đề xuất hướng triển khai

Để vừa có sản phẩm trực quan chạy sớm vừa giữ được chiều sâu thuật toán, nhóm đề xuất kiến trúc tách riêng **Triage Service** (chạy thuật toán lọc & xếp hạng) với **CVAT** (nơi reviewer chỉnh sửa nhãn thật), triển khai theo 3 giai đoạn tăng dần:

1. **Giai đoạn 1 — Chuẩn hóa dữ liệu & Inference cố định:**
   - Chọn 1 detector cố định có sẵn, chạy inference 1 lần trên tập con phân tầng **BDD100K `val`** (đủ ngày/đêm, thời tiết, lớp hiếm).
   - Lưu đầy đủ predictions kèm tọa độ, confidence, metadata và `sample_id` (xem xét lưu thêm `pre-NMS candidates` ngay từ đầu để mở đường cho thuật toán nâng cao).
2. **Giai đoạn 2 — Xây Web lọc ảnh MVP:**
   - Chạy bộ thuật toán lọc để tính `Risk Score` và gắn `Reason Tags` cho từng ảnh/box.
   - Đưa kết quả lên **Web lọc ảnh bước đầu** để kiểm tra hàng đợi ưu tiên, xem trực quan các box bị gắn cờ và mô phỏng ngưỡng $\tau$.
3. **Giai đoạn 3 — Kết nối CVAT, Benchmark & Pilot QA:**
   - Đẩy các ảnh giữ lại sang **CVAT** qua REST API và `sample_id` để reviewer chỉnh/vẽ lại box thật.
   - Chạy Offline Benchmark so sánh `Full Review`, `Random Sampling`, `Naïve Confidence` và `M29` (kèm *Ablation Study*); trích ngẫu nhiên **5% mẫu auto-accept (`QA_AUDIT`)** trong Pilot để đo tỷ lệ lọt lỗi.

---

## 3. Các thuật toán đang nghiên cứu

Nhóm tổng hợp **8 kỹ thuật / tín hiệu rủi ro** từ tài liệu gốc M29 và đề xuất MVP thành 3 nhóm để đánh giá khả năng triển khai trước khi chốt phương án:

| Nhóm tín hiệu | Thuật toán cụ thể | Vai trò phát hiện lỗi | Định hướng áp dụng |
| :--- | :--- | :--- | :--- |
| **1. Độ tự tin & Hiệu chuẩn** | 1. Raw Confidence ($c_{\text{raw}} < \tau_{\text{low}}$)<br>2. Temperature Scaling ($T$)<br>3. Box Calibration $c_{\text{cal}}(c, x, y, w, h)$ | Lọc ngưỡng cơ bản (`B1`) và hiệu chuẩn xác suất theo lớp hoặc theo vị trí/kích thước box để bắt lỗi tự tin ảo. | Làm nền tảng lọc chính; `Temperature Scaling` phù hợp MVP, `c_cal` cho bản đầy đủ. |
| **2. Bất thường & Bất đồng** | 4. LIUS (`pre-NMS` + Logistic)<br>5. TTA Lật ngang (*Horizontal Flip*) | Đo sự phân vân nội bộ trước bước lọc NMS hoặc kiểm tra độ nhảy box/đổi lớp khi lật ảnh. | `TTA` dễ cài chạy sớm; `LIUS` chuẩn bài báo P3 nếu detector trích được `pre-NMS`. |
| **3. Hình học, Bỏ sót & Ngữ cảnh** | 6. Sanity Rules hình học<br>7. Bất định 4 cạnh ($U_{\text{loc}}$)<br>8. `POTENTIAL_FN` & `R_slice` | Dọn box rác (`< 8px`, trùng khác nhãn), tô màu cạnh bất định, săn vật thể bỏ sót (`FN`) và ưu tiên ảnh đêm/mưa/hiếm. | `Sanity Rules` dùng ngay; `U_loc`, `POTENTIAL_FN`, `R_slice` chốt theo độ sẵn sàng của model. |

---

## 4. Phân công nhiệm vụ (Chốt tối 30/11/2026)

Nhóm thống nhất giữ nguyên tên nhóm hiện tại và chia đều 8 thuật toán cho 5 thành viên tìm hiểu sâu để trình bày (tối đa 5 phút/người) vào buổi họp offline **chiều 01/12/2026**:

| Thành viên | Thuật toán phụ trách | Nội dung cần chuẩn bị cho buổi họp 01/12 |
| :--- | :--- | :--- |
| **Tiến** | **1 & 2:** Raw Confidence & Temperature Scaling | Đề xuất ngưỡng baseline (`B1`) và cách fit hệ số nhiệt độ $T$ trên ~500 ảnh. |
| **Trân** | **3:** Box Calibration $c_{\text{cal}}(c, x, y, w, h)$ (P2) | Đánh giá dữ liệu cần có từ detector và khả năng fit hiệu chuẩn theo vị trí/kích thước trên tập `val`. |
| **Trinh** | **4:** LIUS (`pre-NMS` + Logistic, P3) | Kiểm tra detector dự kiến có xuất được `pre-NMS` không và hướng xử lý lớp hiếm (như `train`). |
| **Đăng** | **5 & 6:** TTA Lật ngang & Sanity Rules hình học | Ước lượng thời gian chạy TTA, bộ luật hình học tối ưu (`< 8px`, `w/h`, `IoU > 0,85`) và khả năng TTA bắt lỗi `FN`. |
| **Sang** | **7 & 8:** Bất định 4 cạnh ($U_{\text{loc}}$), `POTENTIAL_FN` & `R_slice` | Đánh giá tính khả thi của $U_{\text{loc}}$ trên model pretrained và chốt thiết kế thực tế cho `POTENTIAL_FN` + `R_slice`. |

---

## 5. Đề xuất MVP: Web lọc ảnh bước đầu

Ở giai đoạn MVP, nhóm đề xuất xây dựng một **Web lọc ảnh (Priority Review Queue App)** đứng ngay sau pipeline thuật toán để kiểm chứng trực tiếp hiệu quả lọc trước khi tích hợp sâu vào CVAT:

- **Chức năng 1 — Hàng đợi ưu tiên & Bộ lọc đa chiều:** Hiển thị danh sách ảnh xếp theo `Risk Score` giảm dần; lọc theo trạng thái (`PRIORITY_REVIEW`, `AUTO_APPROVE`, `RANDOM_AUDIT`), theo `Reason Tags`, điều kiện `daytime/night`, thời tiết và lớp đối tượng.
- **Chức năng 2 — Xem ảnh & Highlight box nghi sai:** Hiển thị ảnh kèm bounding box của AI; làm mờ các box an toàn và **tô viền đỏ nổi bật** các box bị gắn cờ rủi ro kèm tooltip giải thích lý do (`c_raw`, `c_cal`, bất đồng TTA/LIUS).
- **Chức năng 3 — Policy Simulator:** Cho phép kéo thanh trượt ngưỡng $\tau$ (và bật/tắt từng thuật toán thành phần) để quan sát trực tiếp đường cong đánh đổi giữa **Error Recall** và **Workload Reduction**.
- **Chức năng 4 — Xuất dữ liệu & Kết nối CVAT:** Xuất danh sách ảnh giữ lại theo `sample_id` (JSON/CSV) hoặc đẩy/mở trực tiếp task sang **CVAT** qua REST API để reviewer sửa box và vẽ thêm vật thể thiếu.
- **Tech stack gọn nhẹ cho MVP:**
  - **Backend:** Python + FastAPI (có cơ chế lock tại `GET /api/queue/next` để tránh 2 người mở trùng ảnh).
  - **Database:** SQLite (3 bảng `images`, `predictions`, `review_logs`; dễ nâng lên PostgreSQL khi mở rộng).
  - **Frontend:** Streamlit (dựng nhanh trong 1–2 ngày) hoặc React + TypeScript.

---

## 6. Đề xuất bổ sung: Rủi ro kỹ thuật & Kế hoạch tuần tới

Để tránh các vướng mắc về hạ tầng và dữ liệu khi bắt đầu triển khai, nhóm lưu ý thêm 3 điểm kỹ thuật và lộ trình tuần tới:

1. **Tối ưu chi phí Server GCP & GPU T4:**
   - Web lọc MVP và CVAT chạy hoàn toàn bằng CPU + RAM; **không nên bật GPU T4 24/7**.
   - Đề xuất: chạy 1 VM CPU 24/7 (`4 vCPU, 16 GB RAM`) cho Web/DB/CVAT, còn GPU T4 chỉ dùng tạm qua Colab hoặc VM T4 rời trong vài giờ khi chạy inference detector ở Pha 1.
2. **Chuẩn hóa ánh xạ nhãn Detector $\rightarrow$ BDD100K & Độ phân giải:**
   - Nếu dùng detector pretrained COCO (như YOLOv8s), cần xử lý sớm sự khác biệt giữa COCO (`person` + `bicycle/motorcycle`) với BDD100K (tách riêng `pedestrian` và `rider`).
   - Giữ nguyên ảnh gốc `1280 × 720` khi hiển thị và chấm lỗi để không làm sai lệch chỉ số `IoU`.
3. **Quy mô dữ liệu khuyến nghị theo từng bước:**
   - Test luồng Web MVP: **300–500 ảnh** `val`.
   - Calibration & Offline Benchmark: **2.000–5.000 ảnh** BDD100K `val` phân tầng (hoặc toàn bộ **10.000 ảnh** `val`).
   - Pilot A/B trên CVAT: **500–1.000 ảnh** phân tầng.

### Kế hoạch hành động tuần tới (01/12 – 07/12/2026)

- [ ] **Chiều 01/12 (Họp offline):** 5 thành viên báo cáo thuật toán (5 phút/người), chốt tổ hợp thuật toán chính thức & phân vai triển khai `M1–M5`.
- [ ] **02/12 – 04/12:** Dựng GitHub repository (khung `core/`, `backend/`, `apps/`, `benchmark/`), chốt schema JSON + `sample_id` và tải tập mẫu 300–500 ảnh BDD100K `val`.
- [ ] **05/12 – 07/12:** Chạy inference detector cố định ra file predictions chuẩn; dựng API FastAPI và giao diện Web lọc ảnh MVP v1 chạy thử được trên tập mẫu.

## 7. Nhật ký công việc ngày 01/12/2026

- [ ] **Tìm kiếm hệ thống/repository có đề tài tương tự:** khảo sát các repo liên quan đến AI-assisted annotation, confidence-based review và object detection; ghi nhận skeleton/kiến trúc thư mục, người/nhóm đã thực hiện, các module chính và workflow xử lý.
- [ ] **Viết guideline xác định lớp:** thống nhất cách xác định class, quy tắc ánh xạ nhãn và các trường hợp cần xử lý khi đối chiếu detector với BDD100K.
- [ ] **Chốt phạm vi biểu diễn:** chỉ sử dụng **bounding box (only bbox)** trong phiên bản hiện tại; chưa mở rộng sang polygon, segmentation hoặc keypoint.
- [ ] **Nghiên cứu thuật toán tự thân:** tìm hiểu nguyên lý, đầu vào/đầu ra, ưu nhược điểm và khả năng áp dụng của các thuật toán/tín hiệu rủi ro cho bài toán lọc hàng đợi review.
