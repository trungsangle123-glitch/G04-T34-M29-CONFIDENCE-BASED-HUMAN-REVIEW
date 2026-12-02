# Lộ Trình Checkpoints & Các Bước Thực Hiện Dự Án M29

> **Đề tài:** M29 — Confidence-Based Human Review (AI-assisted Annotation trên BDD100K)
> **Thời lượng:** Sprint 3 tuần (chốt nộp demo ngày 17)
> **Nguyên tắc điều hành:** Mỗi Checkpoint phải có **sản phẩm chạy được + tiêu chí nghiệm thu (Exit Criteria)** rõ ràng trước khi qua bước tiếp theo.

---

## Tổng Quan 5 Checkpoints Cứng (Hard Gates)

```mermaid
flowchart LR
    CP1["CP1 (Ngày 1–3)\nData & Inference DB"] --> CP2["CP2 (Ngày 4–7)\nPolicy & Benchmark Proof"]
    CP2 --> CP3["CP3 (Ngày 8–11)\nFastAPI + Tab 1 & Tab 3"]
    CP3 --> CP4["CP4 (Ngày 12–14)\nTab 2 Queue & Freeze"]
    CP4 --> CP5["CP5 (Ngày 15–17)\nQA, Demo & Đóng gói"]
```

---

## Checkpoint 1 (Ngày 1–3): Data, Inference & SQLite DB Ready — **~60%**

**Mục tiêu:** Có sẵn dữ liệu BDD100K sạch, kết quả predict kèm tín hiệu Flip-TTA và database truy vấn nhanh.

### Các bước cần làm
- [x] **Bước 1.1:** Tải tập `BDD100K val` (10.000 ảnh + file JSON Ground Truth `det_val.json`). *(Đã có trên máy thực nghiệm & server CVAT)*
- [x] **Bước 1.2:** Viết script lấy mẫu phân tầng (**1.100–3.000 ảnh**) đảm bảo phủ đủ các lát cắt ODD (`daytime/night/dawn`, `clear/rainy/foggy/snowy`, `city street/highway/residential`). *(Đã chia `400 Calib / 100 Val / 600 Test` không leakage theo video group ở nhánh `tien_120`)*
- [ ] **Bước 1.3:** Tạo ảnh thumbnail (480p WebP/JPEG) phục vụ tải nhanh danh sách Queue. *(0% — Chưa triển khai)*
- [ ] **Bước 1.4:** Chạy batch inference bằng **YOLOv8m / YOLO26s** cho **2 lượt**: ảnh gốc + ảnh lật ngang (*Flip-TTA*), lưu cả shadow boxes (`conf ≥ 0.05`). *(~50% — Đã chạy `YOLO26s` trên ảnh gốc lưu candidates `conf ≥ 0.001`; **chưa chạy Flip-TTA**)*
- [x] **Bước 1.5:** Đối chiếu Prediction với Ground Truth (ngưỡng `IoU = 0.5 / 0.7`) để gán cờ `has_gt_error` và phân loại lỗi (`FP`, `FN`, `Misclassification`, `Poor Localization`). *(Đã cài đặt & chạy ở `IoU = 0.70` trong `m29_algorithm`; chờ chốt `IoU = 0.5` vs `0.7`)*
- [ ] **Bước 1.6:** Nạp toàn bộ dữ liệu vào SQLite (`frames`, `predictions`) và đánh index theo ODD & confidence. *(0% — Chưa triển khai)*

### Tiêu chí nghiệm thu (Exit Criteria)
- Database SQLite truy vấn lọc theo ODD + confidence dưới **50ms**. *(Chưa đạt — chưa có SQLite)*
- Có bảng thống kê phân bố lỗi ban đầu theo ODD (chứng minh được tỷ lệ lỗi ban đêm / trời mưa cao hơn ban ngày). *(Đã có dữ liệu phân tích ở nhánh `tien_120`)*

---

## Checkpoint 2 (Ngày 4–7): Policy Engine & Benchmark Proof (Baseline → Pilot) — **~40%**

**Mục tiêu:** Chứng minh được thuật toán thực sự giúp **giảm workload** mà vẫn giữ **Error Recall cao** trước khi làm UI.

### Các bước cần làm
- [x] **Bước 2.1:** Tách 20% tập mẫu làm `calib_set` để chạy **Temperature Scaling** hiệu chỉnh raw confidence. *(Đã fit & benchmark trên 400 ảnh Calibration ở nhánh `tien_120`)*
- [ ] **Bước 2.2:** Cài đặt 4 bộ tính điểm bất thường cho từng frame: *(~35%)*
  1. *Confidence Band Uncertainty* (vùng xám theo từng class) — **Đã có (`m29_algorithm` & `triage.py`)**
  2. *Multi-class Overlap* (2 box khác class đè nhau `IoU > 0.65`) — **Đã có prototype (`triage.py`)**
  3. *Scene Density Anomaly* (`num_preds == 0` ở `city street`) — **Chưa (mới gắn cờ `NO_DETECTIONS_FN_NOT_ASSESSED`)**
  4. *Flip-TTA Disagreement & Box Jitter* (bắt False Negative & lệch khung) — **Chưa triển khai**
- [ ] **Bước 2.3:** Xây dựng **ODD-Aware & Safety-Aware Review Policy** (chia 6 lớp *Safety-Critical* vs 4 lớp *Standard*; nhân trọng số ODD cho `night`, `rainy`, `foggy`, `snowy`). *(~40% — Mới có Condition-wise TS & ODD tie-breaker, chưa có trọng số Safety-Critical)*
- [ ] **Bước 2.4:** Chạy **Benchmark Script** so sánh 4 cấu hình trên tập Test: *(~60% — Đã chạy `Random Sampling` và `Pilot v1 / TS` trên 600 ảnh Test; chưa có `Pilot v2 Full Policy`)*
  - *Baseline 0:* Full Review (100% workload, 100% recall)
  - *Baseline 1:* Random Sampling (cùng mức workload với Pilot)
  - *Pilot v1:* Raw Confidence Only
  - *Pilot v2:* Full Policy (Calibrated + Anomaly + ODD-Aware)
- [ ] **Bước 2.5:** Chốt 3 bộ ngưỡng Preset để đưa lên UI: `Cost-Saver`, `Balanced`, `High-Safety`. *(0% — Chưa chốt)*

### Tiêu chí nghiệm thu (Exit Criteria)
- Xuất được biểu đồ đường cong **Error Recall vs. Workload Reduction**. *(Đã xuất cho `Raw / TS / Random`)*
- Ở preset `Balanced`, Pilot v2 vượt rõ rệt Random Sampling & Pilot v1 (mục tiêu: **Workload Reduction ≥ 60%**, **Error Recall ≥ 85%**). *(Chưa đạt — hiện TS mới đạt ~10–13% workload reduction tại Recall ≥ 90% do >70% lỗi là FN)*

---

## Checkpoint 3 (Ngày 8–11): Backend API & Giao Diện Policy + Benchmark

**Mục tiêu:** Dựng xong xương sống Backend và 2 màn hình phân tích/cấu hình.

### Các bước cần làm
- [ ] **Bước 3.1 (Backend FastAPI):** Xây dựng và test Swagger cho 4 nhóm API:
  - `POST /api/policy/preview`: Nhận ngưỡng & ODD filter → trả về tỷ lệ Auto-Accept / Queue / Escalation.
  - `POST /api/queue/publish`: Chốt policy và sinh danh sách `pending` sắp xếp theo `RiskScore DESC`.
  - `GET /api/queue/items` & `PATCH /api/queue/items/{frame_id}`: Lấy ảnh tiếp theo và lưu kết quả sửa của Reviewer.
  - `GET /api/benchmark/compare`: Trả dữ liệu Baseline vs Pilot tổng thể và bóc tách theo từng ODD.
- [ ] **Bước 3.2 (Frontend Tab 1 — Policy & ODD Config):** Thanh trượt chỉnh ngưỡng, chọn 3 Preset, lọc ODD, hiển thị preview tỷ lệ ảnh vào Queue theo thời gian thực.
- [ ] **Bước 3.3 (Frontend Tab 3 — Benchmark Dashboard):** Thẻ KPI (*Error Recall*, *Workload Reduction*, *Safety-Critical Recall*), biểu đồ đường cong trade-off và bảng hiệu quả theo từng ODD.

### Tiêu chí nghiệm thu (Exit Criteria)
- Kéo thanh trượt ở Tab 1 → số liệu Preview và Benchmark Tab 3 cập nhật chính xác từ API thật (< 300ms).

---

## Checkpoint 4 (Ngày 12–14): Review Queue Canvas & Feature Freeze

**Mục tiêu:** Hoàn thiện Tab 2 cho Reviewer thao tác mượt mà và đóng băng tính năng.

### Các bước cần làm
- [ ] **Bước 4.1 (Frontend Tab 2 — Review Queue):**
  - Danh sách bên trái hiển thị các frame xếp theo `RiskScore` giảm dần + badge mức độ ưu tiên.
  - Canvas trung tâm (React + Konva/HTML5 Canvas) vẽ ảnh + bounding box mã màu theo confidence (Xanh / Vàng / Đỏ).
  - Panel bên phải hiển thị **Flag Reason** (vd: `Suspected FN (Flip-TTA)`, `Class Ambiguity: car/truck`, `ODD: night + rainy`).
- [ ] **Bước 4.2 (Thao tác Reviewer):** Hoàn thiện các nút `Approve`, `Delete Box`, `Change Class`, `Draw/Add Box` (tối giản nếu thiếu giờ thì ưu tiên `Approve / Reject / Change Class / Delete Box`), bấm `Submit & Next` tự động lưu DB và nhảy sang ảnh kế.
- [ ] **Bước 4.3 (Feature Freeze):** Cuối ngày 14 dừng thêm tính năng mới, chỉ sửa bug và tối ưu trải nghiệm.

### Tiêu chí nghiệm thu (Exit Criteria)
- Luồng **Tab 1 (Chỉnh Policy) → Publish → Tab 2 (Review & Lưu DB) → Tab 3 (Xem Benchmark)** chạy thông suốt 100% end-to-end.

---

## Checkpoint 5 (Ngày 15–17): QA Testing, Chuẩn Bị Demo & Đóng Gói Nộp

**Mục tiêu:** Hệ thống chạy ổn định tuyệt đối khi trình diễn, không lỗi vặt.

### Các bước cần làm
- [ ] **Bước 5.1 (QA Test):**
  - Test đồng bộ số liệu giữa Tab 1, Tab 2, Tab 3.
  - Test edge-case: ảnh `0 boxes` ở `city street`, ảnh không có lỗi, reload trang vẫn giữ nguyên trạng thái đã review trong DB.
  - Test tốc độ load ảnh & prefetch ảnh kế tiếp.
- [ ] **Bước 5.2 (Chọn Golden Demo Cases):** Chọn sẵn ID/vị trí của 3–5 ảnh BDD100K điển hình để demo trực tiếp:
  1. Ca **Auto-Accept chuẩn** (`daytime + clear`, xe cộ rõ ràng).
  2. Ca **False Negative** (`night + rainy`, người đi bộ mờ bị Flip-TTA bắt trúng).
  3. Ca **Class Ambiguity** (`car/truck` chồng box).
- [ ] **Bước 5.3 (Đóng gói & Backup):**
  - Tạo script khởi chạy 1 lệnh (`docker-compose up` hoặc `start.bat` / `run.sh`).
  - Viết `README.md` rõ ràng các bước cài đặt & chạy.
  - Quay sẵn **1 video demo 3–5 phút** dự phòng sự cố mạng/máy khi chấm bài.
- [ ] **Bước 5.4 (Rehearsal):** Tập thuyết trình & bấm chạy demo đúng 5 phút (1 phút bài toán & ODD → 1.5 phút Tab 1 & Benchmark → 2 phút thao tác trực tiếp Tab 2 → 0.5 phút kết luận số liệu).

---

## Gợi Ý Phân Công Song Song (Team 3–4 Người)

| Vai trò | Tuần 1 (CP1–CP2) | Tuần 2 (CP3–CP4) | Tuần 3 (CP5) |
| :--- | :--- | :--- | :--- |
| **Member 1 (AI / Data)** | Tải BDD100K, chạy YOLOv8 + Flip-TTA, gán GT Error | Cài đặt Calibration, 4 tín hiệu bất thường, tinh chỉnh Policy | Chọn Golden Demo Cases, chốt bảng số liệu báo cáo |
| **Member 2 (Backend)** | Thiết kế SQLite schema, script nạp dữ liệu | Build FastAPI (4 nhóm API Policy/Queue/Benchmark) | Tối ưu query < 300ms, đóng gói Docker/run script |
| **Member 3 (Frontend)** | Dựng khung React + Tailwind (hoặc Streamlit), mock layout 3 Tab | Build Tab 1, Tab 3 và Canvas Tab 2 nối API thật | Polish UX, prefetch ảnh, sửa lỗi hiển thị |
| **Member 4 (QA / PM — nếu có)** | Kiểm tra chất lượng mẫu ODD, viết định nghĩa Benchmark | Test API & UI theo checklist, đo độ trễ | Quay video backup, chuẩn bị slide & điều phối demo |
