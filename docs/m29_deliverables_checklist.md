# Master Checklist Toàn Diện Các Phần Cần Có — Dự Án M29

> **Đề tài:** M29 — Confidence-Based Human Review (AI-assisted Annotation trên BDD100K)
> **Đầu ra gợi ý bắt buộc:** `Review Policy` + `Queue` + `Benchmark`
> **Chỉ số đo (Baseline → Pilot):** `Error Recall` & `Review Workload Reduction`
> **Tiến độ tổng thể (02/12/2026):** **~40%** *(Phần 0: ~85% | Phần 1: ~60% | Phần 2: ~45% | Phần 3: 0% | Phần 4: ~15%)*

---

## Phần 0: Nghiên Cứu, Xác Định Bài Toán & Chốt MVP (Research & Scoping) — **~85%**

### 0.1. Xác định bài toán (Problem Framing) — **100%**
- [x] Làm rõ pain-point: Auto-labeling giảm công gán nhãn từ đầu nhưng nếu reviewer phải xem lại 100% vẫn tắc nghẽn; ngược lại nếu duyệt mù quáng sẽ lọt lỗi an toàn. *(Đã chốt trong `WEEKLY_REPORT_2026-11-30.md` & `m29_research_and_mvp_blueprint.md`)*
- [x] Chốt mục tiêu M29: Chỉ đẩy vào hàng đợi người xem những prediction có **confidence thấp** hoặc **bất thường**, đo hiệu quả bằng **Error Recall** và **Review Workload Reduction** (Baseline → Pilot). *(KPI: `Error Recall ≥ 90%`, `Workload Reduction ≥ 50–60%`)*
- [x] Phân tích đặc thù tập **BDD100K**: 10 lớp đối tượng (chia 6 lớp *Safety-Critical* vs 4 lớp *Standard*) và 3 chiều **ODD** (`weather`, `timeofday`, `scene`). *(Có trong `bdd100k_concept_map.md` & `GUIDELINE_LABELING_PROPOSAL.md`)*

### 0.2. Khảo sát các bên đã làm, So sánh & Bài học rút ra — **100%**
- [x] Khảo sát 5 mô hình thực tế: **Tesla Data Engine**, **Waymo + Scale AI**, **Labelbox (TBAL)**, **Encord (Active + Annotate)**, **Open-Source (Voxel51 FiftyOne + CVAT / Label Studio)**. *(Đã khảo sát trong `m29_research_and_mvp_blueprint.md`, `KHAO_SAT_HE_THONG_ANNOTATION_AI.md`, `Trinh/docs/KhaoSat.md`)*
- [x] Bảng so sánh kiến trúc & Tech Stack theo 5 tầng (Storage, Inference, Policy/Queue, Review Canvas, Benchmark Dashboard).
- [x] Đánh giá **Điểm mạnh – Điểm yếu** của từng hướng tiếp cận.
- [x] **Bài học rút ra cho M29:**
  - *Tránh bẫy Model Overconfidence:* Phải calibrate confidence, không dùng raw score thô.
  - *Bắt điểm mù False Negative:* Lọc theo confidence đơn thuần sẽ bỏ sót vật thể không được detect → phải có tín hiệu *Flip-TTA / Shadow Box / Density Anomaly*.
  - *Tránh ghép công cụ rời rạc khi demo:* Tự build 1 Web App thống nhất 3 tab giúp kiểm soát luồng demo mượt và trực quan hơn ghép FiftyOne + CVAT *(đang cân nhắc giữa Web 3 Tab vs Web Triage + CVAT tại Daily 03/12)*.

### 0.3. Xác định phạm vi MVP (3 Tuần — Nộp Ngày 17) — **~70%**
- [ ] Chốt **User Journey** cho 2 vai trò: *ML Engineer / QA Lead* (chỉnh Policy + xem Benchmark) và *Reviewer* (xử lý Queue). *(~70% — Đã viết bản dự thảo trong `MVP_SCOPE_AND_INFRA_SPEC.md`, chờ chốt tại Daily/Mentor 03/12)*
- [ ] Chốt **Tech Stack MVP**: Python (`ultralytics` + `scikit-learn`) + **FastAPI** + **SQLite** + **React/Konva** (hoặc **Streamlit**). *(~70% — Đã đề xuất trong `MVP_SCOPE_AND_INFRA_SPEC.md`, chờ chốt phương án UI)*
- [ ] Chốt **Scope Guardrails** (*Must-Have* vs *Drop/Defer*): chỉ làm 2D Bounding Box trên tập con 2K–3K ảnh `BDD100K val`, không làm polygon/RBAC/retrain live. *(~75% — Đã chốt 2D BBox, chờ chốt fine-tune detector & 3 quy tắc guideline)*

---

## Phần 1: Dữ Liệu & Pipeline AI (Data & Inference Core) — **~60%**
- [ ] **Tập dữ liệu mẫu BDD100K chuẩn hóa:** 2.000–3.000 ảnh từ `BDD100K val` lấy mẫu phân tầng đủ các lát cắt **ODD** + ảnh thumbnail 480p. *(~70% — Đã chia 1.100 ảnh `400 Calib / 100 Val / 600 Test` không leakage theo video group ở nhánh `tien_120`; chưa tạo thumbnail 480p)*
- [ ] **File Ground Truth & ODD Metadata:** Parse đầy đủ 10 lớp đối tượng + thuộc tính `occluded` / `truncated`. *(~80% — Đã parse 10 lớp + ODD ở nhánh `tien_120`; đang hoàn thiện `GUIDELINE_LABELING_PROPOSAL.md`)*
- [ ] **Kết quả Inference + Flip-TTA:** Predictions từ detector (`YOLOv8m` / `YOLO26s`) chạy trên ảnh gốc và ảnh lật ngang, lưu cả shadow boxes (`conf ≥ 0.05`). *(~50% — Đã chạy `YOLO26s` ảnh gốc lưu candidates `conf ≥ 0.001` ở nhánh `tien_120`; **chưa chạy Flip-TTA**)*
- [ ] **Nhãn lỗi thực tế (`has_gt_error`):** Đã đối chiếu với GT (`IoU = 0.5`) và phân loại rõ 4 nhóm lỗi: `FP`, `FN`, `Misclassification`, `Poor Localization`. *(~85% — Đã đối chiếu GT ở `IoU = 0.70` và phân đủ 4 nhóm lỗi ở nhánh `tien_120`; chờ chốt `IoU = 0.5` vs `0.7`)*
- [ ] **Database SQLite đã đánh index:** 2 bảng `frames` và `predictions` truy vấn < 50ms. *(0% — Chưa triển khai)*

---

## Phần 2: Thuật Toán Policy & Queue Engine (Backend Core) — **~45%**
- [x] **Confidence Calibration:** Áp dụng Temperature Scaling trên tập `calib` (20%) để `conf_cal` phản ánh đúng xác suất thực tế. *(Đã cài đặt & benchmark Global/Class-wise/Condition-wise TS ở nhánh `tien_120`; đã có lý thuyết Box Calibration ở nhánh `box-calibration`)*
- [ ] **Bộ tính điểm bất thường (Multi-Signal Error Mining):** *(~35%)*
  - [x] Confidence Band (vùng xám theo từng class) *(Đã có `LOW_CONFIDENCE` trong `m29_algorithm` & `source-tool/triage.py`)*
  - [x] Multi-Class Overlap (`IoU > 0.65` giữa 2 class khác nhau) *(Đã có prototype cross-class overlap trong `source-tool/triage.py`)*
  - [ ] Scene Density Anomaly (`0 boxes` ở `city street`) *(~20% — Mới gắn cờ `NO_DETECTIONS_FN_NOT_ASSESSED`, chưa suy luận FN)*
  - [ ] Flip-TTA Disagreement & Box Jitter (bắt False Negative & lệch khung) *(0% — Chưa triển khai)*
- [ ] **ODD-Aware & Safety-Aware Review Policy:** Công thức `RiskScore` có trọng số riêng cho 6 lớp an toàn cao và điều kiện khắc nghiệt (`night`, `rainy`, `foggy`, `snowy`). *(~40% — Đã có Condition-wise TS & ODD tie-breaker; chưa có trọng số 6 lớp Safety-Critical)*
- [ ] **3 Luồng định tuyến rõ ràng:** `Auto-Accept` | `Standard Review Queue` | `High-Priority Escalation`. *(~30% — Mới chia 2 luồng `AUTO_APPROVE` / `PRIORITY_REVIEW` + `QA_AUDIT`, chưa có `Escalation`)*
- [ ] **Priority Queue Manager & FastAPI:** Xếp hạng hàng đợi theo `RiskScore DESC`, mở 4 nhóm API (`/policy/preview`, `/queue/publish`, `/queue/items`, `/benchmark/compare`) + lưu Audit Log. *(~20% — Đã xuất queue JSON/CSV ở nhánh Sang & Tiến; chưa có FastAPI & Audit Log DB)*

---

## Phần 3: Giao Diện Hệ Thống Demo (Web App 3 Tab) — **0%**
- [ ] **Tab 1 — Review Policy & ODD Config:** *(0%)*
  - [ ] Bộ lọc ODD (`timeofday`, `weather`, `scene`).
  - [ ] Thanh trượt ngưỡng confidence & bật/tắt rule bất thường.
  - [ ] 3 nút Preset nhanh: `Cost-Saver`, `Balanced`, `High-Safety`.
  - [ ] Bảng Preview tức thì (% Auto-Accept vs % Queue) + nút **Publish to Queue**.
- [ ] **Tab 2 — Human Review Queue:** *(0%)*
  - [ ] Danh sách frame xếp theo `RiskScore` giảm dần (kèm thumbnail + badge ưu tiên).
  - [ ] Canvas hiển thị ảnh gốc + bounding boxes mã màu theo độ tin cậy (Xanh / Vàng / Đỏ).
  - [ ] Thẻ hiển thị **Flag Reason** (tại sao ảnh/box bị đẩy vào Queue).
  - [ ] Nút thao tác nhanh cho Reviewer: `Approve`, `Change Class`, `Delete Box`, `Add/Flag Missed Object`, `Submit & Next`.
- [ ] **Tab 3 — Benchmark Dashboard (Baseline → Pilot):** *(0%)*
  - [ ] KPI Cards nổi bật: **Error Recall (%)**, **Review Workload Reduction (%)**, **Safety-Critical Error Recall (%)**.
  - [ ] Bảng đối chiếu: `Full Review` vs `Random Sampling` vs `Raw Conf Only` vs `Full Policy (Pilot)`.
  - [ ] Biểu đồ đường cong đánh đổi (*Error Recall vs. Workload Reduction*).
  - [ ] Bảng/biểu đồ bóc tách hiệu quả theo từng **ODD** (`daytime` vs `night`, `clear` vs `rainy`).

---

## Phần 4: Benchmark, Kiểm Thử & Đóng Gói Demo (Benchmark & Submission) — **~15%**
- [ ] **Số liệu Ablation Study đầy đủ:** Chứng minh ở cùng mức giảm tải (vd: giảm 60–70% workload), `Pilot v2 (Full Policy)` đạt Error Recall vượt trội so với `Random Sampling` và `Raw Confidence Only`. *(~35% — Đã có benchmark cho `Random Sampling`, `Raw Conf` & `Temperature Scaling`; chưa có `Full Policy`)*
- [ ] **Kiểm chứng nhóm Safety-Critical:** Chứng minh không rớt lỗi nghiêm trọng ở `pedestrian`, `rider`, `traffic light`. *(0%)*
- [ ] **QA Test Pass:** Xử lý ổn định ca `0 boxes`, reload trang giữ nguyên trạng thái review trong DB, tốc độ phản hồi API < 300ms. *(~20% — Đã có unit test cho `m29_algorithm` & `triage.py`; chưa có QA integration test)*
- [ ] **Đóng gói chạy 1 lệnh:** `docker-compose up` hoặc `run.sh` / `start.bat` + `README.md`. *(0%)*
- [ ] **Bộ Golden Demo Cases (3–5 ảnh BDD100K chọn sẵn)** + **Video Demo Backup (3–5 phút)** + **Slide tóm tắt**. *(0%)*
