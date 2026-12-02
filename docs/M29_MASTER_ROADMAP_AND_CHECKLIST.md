# Master Roadmap & Checklist Dự Án M29

> **Đề tài:** M29 — Confidence-Based Human Review (*AI-assisted Annotation trên BDD100K*)  
> **Đầu ra gợi ý bắt buộc:** `Review Policy` + `Queue` + `Benchmark`  
> **Chỉ số đo (Baseline → Pilot):** `Error Recall` ($\ge 90\%$) & `Review Workload Reduction` ($\ge 50\%$ MVP / $\ge 60\%$ mục tiêu)  
> **Thời lượng:** Sprint 3 tuần (chốt nộp demo ngày 17)  
> **Tiến độ tổng thể (02/12/2026):** **~40%**

---

## Tổng Quan Tiến Độ 5 Checkpoints & Gate 0

| Giai đoạn | Tên giai đoạn | Thời gian | Tiến độ | Trạng thái chính |
| :--- | :--- | :---: | :---: | :--- |
| **Gate 0** | Nghiên cứu, Xác định bài toán & Chốt MVP | Ngày 0 | **~85%** | Xong Framing & Khảo sát; chờ chốt UI/Scope/Metric tại Daily 03/12 |
| **CP 1** | Data, Inference & SQLite DB Ready | Ngày 1–3 | **~60%** | Có 1.100 ảnh + YOLO26s + matching GT; thiếu Flip-TTA, thumbnail 480p, SQLite |
| **CP 2** | Policy Engine & Benchmark Proof | Ngày 4–7 | **~45%** | Xong TS + prototype Sanity Rules/Overlap; thiếu Flip-TTA, Density FN, Safety weights |
| **CP 3** | Backend FastAPI + Tab 1 & Tab 3 | Ngày 8–11 | **0%** | Chưa triển khai (đang chốt kiến trúc Web 3 Tab vs Web Triage + CVAT) |
| **CP 4** | Tab 2 Review Queue & Feature Freeze | Ngày 12–14 | **0%** | Chưa triển khai |
| **CP 5** | Ablation, QA Test & Đóng gói Demo | Ngày 15–17 | **~15%** | Đã có benchmark Baseline/TS & unit tests; chưa có Full Policy, QA & đóng gói |

```mermaid
flowchart LR
    G0["Gate 0 (~85%)\nResearch & MVP Spec"] --> CP1["CP1 (Ngày 1–3, ~60%)\nData & Inference DB"]
    CP1 --> CP2["CP2 (Ngày 4–7, ~45%)\nPolicy & Benchmark Proof"]
    CP2 --> CP3["CP3 (Ngày 8–11, 0%)\nFastAPI + Tab 1 & Tab 3"]
    CP3 --> CP4["CP4 (Ngày 12–14, 0%)\nTab 2 Queue & Freeze"]
    CP4 --> CP5["CP5 (Ngày 15–17, ~15%)\nQA, Demo & Đóng gói"]
```

---

## Gate 0: Nghiên Cứu, Xác Định Bài Toán & Chốt MVP — **~85%**

### 0.1. Xác định bài toán (Problem Framing) — **100%**
- [x] Làm rõ pain-point: Auto-labeling giảm công gán nhãn từ đầu nhưng nếu reviewer phải xem lại 100% vẫn tắc nghẽn; ngược lại nếu duyệt mù quáng sẽ lọt lỗi an toàn. *(Đã chốt trong `WEEKLY_REPORT_2026-11-30.md` & `m29_research_and_mvp_blueprint.md`)*
- [x] Chốt mục tiêu M29: Chỉ đẩy vào hàng đợi người xem những prediction có **confidence thấp** hoặc **bất thường**, đo hiệu quả bằng **Error Recall** và **Review Workload Reduction** (Baseline → Pilot).
- [x] Phân tích đặc thù tập **BDD100K**: 10 lớp đối tượng (chia 6 lớp *Safety-Critical* vs 4 lớp *Standard*) và 3 chiều **ODD** (`weather`, `timeofday`, `scene`). *(Có trong `bdd100k_concept_map.md` & `GUIDELINE_LABELING_PROPOSAL.md`)*

### 0.2. Khảo sát các bên đã làm, So sánh & Bài học rút ra — **100%**
- [x] Khảo sát 5 mô hình thực tế: **Tesla Data Engine**, **Waymo + Scale AI**, **Labelbox (TBAL)**, **Encord (Active + Annotate)**, **Open-Source (Voxel51 FiftyOne + CVAT / Label Studio)**. *(Đã khảo sát trong `m29_research_and_mvp_blueprint.md`, `KHAO_SAT_HE_THONG_ANNOTATION_AI.md`, `Trinh/docs/KhaoSat.md`)*
- [x] Bảng so sánh kiến trúc & Tech Stack theo 5 tầng (Storage, Inference, Policy/Queue, Review Canvas, Benchmark Dashboard).
- [x] Đánh giá **Điểm mạnh – Điểm yếu** của từng hướng tiếp cận.
- [x] **Bài học rút ra cho M29:**
  - *Tránh bẫy Model Overconfidence:* Phải calibrate confidence, không dùng raw score thô.
  - *Bắt điểm mù False Negative:* Lọc theo confidence đơn thuần sẽ bỏ sót vật thể không được detect → phải có tín hiệu *Flip-TTA / Shadow Box / Density Anomaly*.
  - *Tránh ghép công cụ rời rạc khi demo:* Cân nhắc giữa Web App 3 Tab khép kín và Web Triage + CVAT.

### 0.3. Xác định phạm vi MVP — **~70%**
- [ ] Chốt **User Journey** cho 2 vai trò: *ML Engineer / QA Lead* (chỉnh Policy + xem Benchmark) và *Reviewer* (xử lý Queue). *(~70% — Đã viết bản dự thảo trong `MVP_SCOPE_AND_INFRA_SPEC.md`, chờ chốt tại Daily/Mentor 03/12)*
- [ ] Chốt **Tech Stack MVP**: Python (`ultralytics` + `scikit-learn`) + **FastAPI** + **SQLite** + **React/Konva** (hoặc **Streamlit**) ± **CVAT**. *(~70% — Chờ chốt phương án UI)*
- [ ] Chốt **Scope Guardrails** (*Must-Have* vs *Drop/Defer*): chỉ làm 2D Bounding Box trên tập con `BDD100K val`, không làm polygon/RBAC/retrain live. *(~75% — Chờ chốt fine-tune detector & 3 quy tắc guideline)*

---

## Checkpoint 1 (Ngày 1–3): Data, Inference & SQLite DB Ready — **~60%**

**Mục tiêu:** Có sẵn dữ liệu BDD100K sạch, kết quả predict kèm tín hiệu Flip-TTA và database truy vấn nhanh.

### Các bước & Đầu ra cần hoàn thành
- [x] **Bước 1.1:** Tải tập `BDD100K val` (10.000 ảnh + file JSON Ground Truth `det_val.json`). *(Đã có trên máy thực nghiệm & server CVAT)*
- [ ] **Bước 1.2 — Tập dữ liệu mẫu BDD100K chuẩn hóa:** Lấy mẫu phân tầng (1.100–3.000 ảnh) đủ lát cắt **ODD** + tạo ảnh **thumbnail 480p** (WebP/JPEG). *(~70% — Đã chia `400 Calib / 100 Val / 600 Test` không leakage theo video group ở nhánh `tien_120`; chưa tạo thumbnail 480p)*
- [ ] **Bước 1.3 — File Ground Truth & ODD Metadata:** Parse đầy đủ 10 lớp đối tượng + thuộc tính `occluded` / `truncated`. *(~80% — Đã parse ở nhánh `tien_120`; đang hoàn thiện `GUIDELINE_LABELING_PROPOSAL.md`)*
- [ ] **Bước 1.4 — Kết quả Inference + Flip-TTA:** Chạy detector cố định (`YOLOv8m` / `YOLO26s`) cho **2 lượt** (ảnh gốc + ảnh lật ngang *Flip-TTA*), lưu cả shadow boxes (`conf ≥ 0.05`). *(~50% — Đã chạy `YOLO26s` trên ảnh gốc lưu candidates `conf ≥ 0.001`; **chưa chạy Flip-TTA**)*
- [x] **Bước 1.5 — Nhãn lỗi thực tế (`has_gt_error`):** Đối chiếu Prediction với GT (`IoU = 0.5 / 0.7`) để phân loại rõ 4 nhóm lỗi: `FP`, `FN`, `Misclassification`, `Poor Localization`. *(Đã cài đặt & chạy ở `IoU = 0.70` trong `m29_algorithm`; chờ chốt `IoU = 0.5` vs `0.7`)*
- [ ] **Bước 1.6 — Database SQLite đã đánh index:** Nạp toàn bộ dữ liệu vào SQLite (`frames`, `predictions`, `review_logs`) và đánh index theo ODD & confidence. *(0% — Chưa triển khai)*

### Tiêu chí nghiệm thu (Exit Criteria)
- Database SQLite truy vấn lọc theo ODD + confidence dưới **50ms**. *(Chưa đạt)*
- Có bảng thống kê phân bố lỗi ban đầu theo ODD (chứng minh tỷ lệ lỗi ban đêm / trời mưa cao hơn ban ngày). *(Đã có dữ liệu ở nhánh `tien_120`)*

---

## Checkpoint 2 (Ngày 4–7): Policy Engine & Benchmark Proof — **~45%**

**Mục tiêu:** Chứng minh được thuật toán thực sự giúp **giảm workload** mà vẫn giữ **Error Recall cao** trước khi làm UI.

### Các bước & Đầu ra cần hoàn thành
- [x] **Bước 2.1 — Confidence Calibration:** Áp dụng Temperature Scaling trên tập `calib` (~20–36%) để `conf_cal` phản ánh đúng xác suất thực tế. *(Đã cài đặt & benchmark Global/Class-wise/Condition-wise TS ở nhánh `tien_120`; đã có lý thuyết Box Calibration ở nhánh `box-calibration`)*
- [ ] **Bước 2.2 — Bộ tính điểm bất thường (Multi-Signal Error Mining):** *(~35%)*
  - [x] *Confidence Band Uncertainty* (vùng xám theo từng class — đã có `LOW_CONFIDENCE` ở `m29_algorithm` & `triage.py`)
  - [x] *Multi-Class Overlap* (2 box khác class đè nhau `IoU > 0.65` — đã có prototype ở `triage.py`)
  - [ ] *Scene Density Anomaly* (`0 boxes` ở `city street` — ~20%, mới gắn cờ `NO_DETECTIONS_FN_NOT_ASSESSED`, chưa suy luận FN)
  - [ ] *Flip-TTA Disagreement & Box Jitter* (bắt False Negative & lệch khung — 0%, chưa triển khai)
- [ ] **Bước 2.3 — ODD-Aware & Safety-Aware Review Policy:** Công thức `RiskScore` có trọng số riêng cho 6 lớp *Safety-Critical* và điều kiện khắc nghiệt (`night`, `rainy`, `foggy`, `snowy`), định tuyến thành **3 luồng rõ ràng**: `Auto-Accept` | `Standard Review Queue` | `High-Priority Escalation`. *(~35% — Mới có Condition-wise TS & ODD tie-breaker, chia 2 luồng + QA Audit)*
- [ ] **Bước 2.4 — Chạy Benchmark Script so sánh 4 cấu hình:** `Full Review` vs `Random Sampling` vs `Raw Confidence Only` vs `Full Policy (Pilot v2)` trên tập Test. *(~60% — Đã chạy `Random Sampling` & `Raw/TS`; chưa có `Full Policy`)*
- [ ] **Bước 2.5 — Chốt 3 bộ ngưỡng Preset:** `Cost-Saver`, `Balanced`, `High-Safety` để đưa lên UI. *(0%)*

### Tiêu chí nghiệm thu (Exit Criteria)
- Xuất được biểu đồ đường cong **Error Recall vs. Workload Reduction**. *(Đã xuất cho `Raw / TS / Random`)*
- Ở preset `Balanced`, Pilot v2 vượt rõ rệt Random Sampling & Pilot v1 (mục tiêu: **Workload Reduction ≥ 50–60%**, **Error Recall ≥ 85–90%**). *(Chưa đạt — TS hiện đạt ~10–13% workload reduction tại Recall ≥ 90% do >70% lỗi là FN)*

---

## Checkpoint 3 (Ngày 8–11): Backend FastAPI + Tab 1 & Tab 3 — **0%**

**Mục tiêu:** Dựng xong xương sống Backend (Priority Queue Manager) và 2 màn hình cấu hình Policy + Dashboard Benchmark.

### Các bước & Đầu ra cần hoàn thành
- [ ] **Bước 3.1 — Backend FastAPI & Priority Queue Manager:** Xếp hạng hàng đợi theo `RiskScore DESC`, lưu Audit Log và mở 4 nhóm API (test Swagger):
  - `POST /api/policy/preview`: Nhận ngưỡng & ODD filter → trả về tỷ lệ Auto-Accept / Queue / Escalation.
  - `POST /api/queue/publish`: Chốt policy và sinh danh sách `pending` sắp xếp theo `RiskScore DESC`.
  - `GET /api/queue/items` & `PATCH /api/queue/items/{frame_id}`: Lấy ảnh tiếp theo (có lock) và lưu kết quả sửa của Reviewer.
  - `GET /api/benchmark/compare`: Trả dữ liệu Baseline vs Pilot tổng thể và bóc tách theo từng ODD.
- [ ] **Bước 3.2 — Frontend Tab 1 (Review Policy & ODD Config):**
  - [ ] Bộ lọc ODD (`timeofday`, `weather`, `scene`).
  - [ ] Thanh trượt ngưỡng confidence & bật/tắt rule bất thường.
  - [ ] 3 nút Preset nhanh: `Cost-Saver`, `Balanced`, `High-Safety`.
  - [ ] Bảng Preview tức thì (% Auto-Accept vs % Queue) + nút **Publish to Queue**.
- [ ] **Bước 3.3 — Frontend Tab 3 (Benchmark Dashboard):**
  - [ ] KPI Cards nổi bật: **Error Recall (%)**, **Review Workload Reduction (%)**, **Safety-Critical Error Recall (%)**.
  - [ ] Bảng đối chiếu: `Full Review` vs `Random Sampling` vs `Raw Conf Only` vs `Full Policy (Pilot)`.
  - [ ] Biểu đồ đường cong đánh đổi (*Error Recall vs. Workload Reduction*).
  - [ ] Bảng/biểu đồ bóc tách hiệu quả theo từng **ODD** (`daytime` vs `night`, `clear` vs `rainy`).

### Tiêu chí nghiệm thu (Exit Criteria)
- Kéo thanh trượt ở Tab 1 → số liệu Preview và Benchmark Tab 3 cập nhật chính xác từ API thật (< 300ms).

---

## Checkpoint 4 (Ngày 12–14): Tab 2 Review Queue & Feature Freeze — **0%**

**Mục tiêu:** Hoàn thiện Tab 2 (hoặc tích hợp CVAT) cho Reviewer thao tác mượt mà và đóng băng tính năng.

### Các bước & Đầu ra cần hoàn thành
- [ ] **Bước 4.1 — Giao diện Tab 2 (Human Review Queue):**
  - [ ] Danh sách frame bên trái xếp theo `RiskScore` giảm dần (kèm thumbnail 480p + badge mức độ ưu tiên).
  - [ ] Canvas trung tâm (React + Konva / HTML5 Canvas) hiển thị ảnh gốc + bounding boxes mã màu theo độ tin cậy (Xanh / Vàng / Đỏ).
  - [ ] Panel bên phải hiển thị **Flag Reason** (vd: `Suspected FN (Flip-TTA)`, `Class Ambiguity: car/truck`, `ODD: night + rainy`).
- [ ] **Bước 4.2 — Thao tác Reviewer:** Nút thao tác nhanh `Approve`, `Change Class`, `Delete Box`, `Add/Flag Missed Object`, `Submit & Next` tự động lưu DB và nhảy sang ảnh kế tiếp.
- [ ] **Bước 4.3 — Feature Freeze:** Cuối ngày 14 dừng thêm tính năng mới, chỉ sửa bug và tối ưu trải nghiệm.

### Tiêu chí nghiệm thu (Exit Criteria)
- Luồng **Tab 1 (Chỉnh Policy) → Publish → Tab 2 (Review & Lưu DB) → Tab 3 (Xem Benchmark)** chạy thông suốt 100% end-to-end.

---

## Checkpoint 5 (Ngày 15–17): Ablation Study, QA & Đóng Gói Demo — **~15%**

**Mục tiêu:** Chứng minh số liệu vượt trội qua Ablation Study, hệ thống chạy ổn định tuyệt đối khi trình diễn.

### Các bước & Đầu ra cần hoàn thành
- [ ] **Bước 5.1 — Số liệu Ablation Study đầy đủ:** Chứng minh ở cùng mức giảm tải (giảm 50–70% workload), `Pilot v2 (Full Policy)` đạt Error Recall vượt trội so với `Random Sampling` và `Raw Confidence Only`. *(~35% — Đã có benchmark cho `Random`, `Raw Conf` & `TS`; chưa có `Full Policy`)*
- [ ] **Bước 5.2 — Kiểm chứng nhóm Safety-Critical:** Chứng minh không rớt lỗi nghiêm trọng ở `pedestrian`, `rider`, `traffic light`. *(0%)*
- [ ] **Bước 5.3 — QA Test Pass:** Test đồng bộ Tab 1–2–3, xử lý ổn định ca `0 boxes` ở `city street`, reload trang giữ nguyên trạng thái review trong DB, prefetch ảnh kế, tốc độ phản hồi API < 300ms. *(~20% — Đã có unit tests cho `m29_algorithm` & `triage.py`; chưa có QA integration test)*
- [ ] **Bước 5.4 — Bộ Golden Demo Cases (3–5 ảnh BDD100K chọn sẵn):**
  1. Ca **Auto-Accept chuẩn** (`daytime + clear`, xe cộ rõ ràng).
  2. Ca **False Negative** (`night + rainy`, người đi bộ mờ bị Flip-TTA/Density bắt trúng).
  3. Ca **Class Ambiguity** (`car/truck` chồng box).
- [ ] **Bước 5.5 — Đóng gói & Rehearsal:**
  - [ ] Đóng gói chạy 1 lệnh (`docker-compose up` hoặc `run.sh` / `start.bat`) + `README.md`.
  - [ ] Quay sẵn **1 video demo backup (3–5 phút)** + **Slide tóm tắt**.
  - [ ] Rehearsal thuyết trình & bấm demo đúng 5 phút (1p bài toán & ODD → 1.5p Tab 1 & Benchmark → 2p thao tác Tab 2 → 0.5p kết luận số liệu).

---

## Phụ Lục: Phân Công Song Song Theo Vai Trò (Team 5 Người)

| Thành viên | Vai trò chính | Tuần 1 (Gate 0 – CP2) | Tuần 2 (CP3 – CP4) | Tuần 3 (CP5) |
| :--- | :--- | :--- | :--- | :--- |
| **Tiến** | AI / Calibration & Data | Chuẩn hóa 1.100 ảnh BDD100K, chạy `YOLO26s`, benchmark TS, soạn Guideline | Chốt Calibration + ghép Policy Engine & Ablation Study | Chốt bảng số liệu báo cáo & kiểm chứng Safety-Critical |
| **Sang** | System Architect / Backend | Khảo sát hệ thống, dựng prototype `triage.py`, thiết kế DB SQLite & API | Build FastAPI (4 nhóm API) + Priority Queue Manager | Tối ưu query `< 300ms`, đóng gói Docker/run script |
| **Đăng** | PM / Infra & TTA/Rules | Chốt MVP Scope & Guardrails, điều phối Repo `main`, tổng hợp Flip-TTA & Sanity Rules | Tích hợp Flip-TTA / Sanity Rules, hỗ trợ kết nối Backend/CVAT | Quay video backup, điều phối Rehearsal & Slide |
| **Trân** | AI / Box Calibration & Metrics | Nghiên cứu Box Calibration $c_{\text{cal}}(c, x, y, w, h)$, chuẩn hóa Benchmark Metrics | Hỗ trợ cài đặt Box Calibration / Tab 3 Benchmark Dashboard | Kiểm tra số liệu KPI & biểu đồ ODD |
| **Trinh** | AI / Error Protocol & QA | Khảo sát 8 bài báo, đánh giá `LIUS`, chốt Protocol `has_gt_error` | Test API & UI theo checklist, xây dựng Tab 1 / Tab 2 | QA Test edge-case (`0 boxes`, reload DB) & chọn Golden Demo Cases |
