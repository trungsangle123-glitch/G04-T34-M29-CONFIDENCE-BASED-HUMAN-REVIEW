# Báo cáo Ngày — 02/12/2026

> **Dự án:** M29 — Confidence-Based Human Review (*AI-assisted Annotation trên BDD100K*)  
> **Nhóm:** G04-T34 (`Tiến, Trân, Trinh, Đăng, Sang`)  
> **Tham chiếu:** `m29_deliverables_checklist.md` & Repo `G04-T34-M29-CONFIDENCE-BASED-HUMAN-REVIEW`

---

## 1. Tóm tắt tiến độ theo Master Checklist

| Hạng mục (Checklist M29) | Mức độ hoàn thành | Tình trạng chi tiết |
| :--- | :---: | :--- |
| **Phần 0: Nghiên cứu & Chốt MVP** | ~85% | Đã chốt bài toán, KPI (`Error Recall ≥ 90%`, `Workload Reduction ≥ 50–60%`), phạm vi 2D BBox, khảo sát xong các hệ thống & bài báo liên quan, có bản nháp Guideline gán nhãn 10 lớp BDD100K. |
| **Phần 1: Dữ liệu & Pipeline AI** | ~60% | Đã chia 1.100 ảnh BDD100K `val` (400 Calib / 100 Val / 600 Test không leakage), chạy inference `YOLO26s` (`imgsz=1280`) và viết code matching GT (`IoU=0.70`). **Chưa có:** Flip-TTA, thumbnail 480p, SQLite DB. |
| **Phần 2: Policy & Queue Engine** | ~45% | Đã có benchmark Temperature Scaling (`m29_algorithm`) và prototype Sanity Rules + ODD tie-breaker (`source-tool`). **Chưa có:** Box Calibration code, tín hiệu bắt FN (`Flip-TTA` / `Density Anomaly`), Safety-Critical weights, FastAPI. |
| **Phần 3: Giao diện Demo (Web 3 Tab / CVAT)** | 0% | Đã có server CVAT cho 600 ảnh test, nhưng **chưa có** Backend FastAPI, Web 3 Tab và code tích hợp CVAT API. |
| **Phần 4: Benchmark, QA & Đóng gói** | 0% | Chưa có Ablation Study cho `Full Policy`, QA test, script chạy 1 lệnh, Golden Demo Cases và video backup. |

---

## 2. Tổng hợp đóng góp theo thành viên (trên các nhánh Repo)

> [!WARNING]
> Code và tài liệu hiện đang nằm rải rác trên **7 nhánh riêng lẻ**, chưa được merge vào `main`.

* **Tiến** (`tien_120/confidence-temperature-scaling/`):
  * Xây dựng trọn bộ package Python `m29_algorithm` (`dataset`, `inference`, `matching`, `calibration`, `policy`, `metrics`, `benchmark`, `plots`, `tests`).
  * Chạy thực nghiệm trên **1.100 ảnh BDD100K** (5 chính sách: Raw, Top-K 40%, Global TS, Class-wise TS, Condition-wise TS), xuất biểu đồ và viết báo cáo `REPORT_CONFIDENCE_TEMPERATURE_SCALING.md`.
  * Soạn bản nháp quy chuẩn gán nhãn `GUIDELINE_LABELING_PROPOSAL.md`.
* **Sang** (`sanglt-test-algorithm/`):
  * Khảo sát 8 hệ thống/repo thực tế (`KHAO_SAT_HE_THONG_ANNOTATION_AI.md`: MUHA, CVAT, AnyLabeling, Label Studio, FiftyOne, TALISMAN, Cleanlab ObjectLab, `netcal`) và đề xuất skeleton kiến trúc.
  * Code prototype `source-tool/` (`triage.py`, `run_triage.py`, `test_triage.py`) cài đặt `LOW_CONFIDENCE`, Sanity Rules hình học (`INVALID_OR_OUT_OF_FRAME_BOX`, `TINY_BOX`, cross-class overlap) và ODD tie-breaker xuất JSON/CSV.
* **Trinh** (`Trinh/`):
  * Hoàn thành khảo sát sâu 8 nguồn học thuật & sản phẩm (`docs/KhaoSat.md`), phân tích chi tiết cấu trúc code và bài học cho `LIUS` (MetaDetect), `TTA` (Elezi et al.), `ObjectLab`, `MUHA`, `AWS SageMaker GT`.
* **Trân** (`box-calibration/`):
  * Hoàn thành nghiên cứu lý thuyết **Box Calibration** $c_{\text{cal}}(c, x, y, w, h)$ (`box_calibration.md`, tham chiếu Küppers et al. CVPRW 2020), phân tích cách tích hợp vào `prelabel.json` của YOLO trên 600 ảnh.
* **Đăng** (`phdang95-patch-1`, `phdang95-patch-2`, `update-nhat-ky-tuan`, `main`):
  * Tổng hợp và cập nhật `WEEKLY_REPORT_2026-11-30.md`, `m29_research_and_mvp_blueprint.md` và `HUONG_DAN_SERVER_CVAT.md`.

---

## 3. Phát hiện kỹ thuật quan trọng trong ngày

Từ kết quả benchmark 600 ảnh Test của nhánh `tien_120`:
1. **Confidence & Temperature Scaling đơn thuần không đạt đồng thời 2 KPI:** Global TS (`T = 0.7219`) giảm ECE từ `0.0677` xuống `0.0325`, nhưng vì là phép biến đổi đơn điệu nên **không thay đổi thứ tự xếp hạng ảnh** so với Raw Confidence. Tại mức Error Recall ≥ 90%, Workload Reduction chỉ đạt **10.33%–12.83%** (thấp hơn nhiều so với mục tiêu ≥ 50–60%).
2. **Điểm mù lớn nhất là False Negative (FN):** Trong **8.940 error events**, có tới **6.265 lỗi là FN (>70%)**. Vì vật thể bị bỏ sót không có bounding box nên không có confidence để đánh giá.
3. **100% ảnh Test (600/600 ảnh) đều có ít nhất 1 lỗi:** Nguyên nhân do dùng `YOLO26s` pretrained COCO (lệch ontology với BDD100K ở `person`/`rider`, `stop sign`/`traffic sign`) kết hợp ngưỡng matching chặt `IoU = 0.70`, dẫn đến `Auto-Approve Error Rate = 100%`.

---

## 4. Kế hoạch công việc tiếp theo

1. **Hợp nhất Git & Kiến trúc:** Merge các nhánh về `main`, gộp `m29_algorithm` (Tiến) và `source-tool` (Sang) thành một pipeline thống nhất; bổ sung **SQLite DB** (`frames`, `predictions`, `review_logs`).
2. **Nâng cấp thuật toán bắt FN & Lệch box:**
   * Cài đặt **Flip-TTA** (ảnh lật ngang + shadow boxes `conf ≥ 0.05`) và/hoặc **Scene Density Anomaly / ObjectLab**.
   * Cài đặt **Box Calibration** (nhánh Trân) + **ODD & Safety-Critical weights** để chạy Ablation Study cho `Full Policy (Pilot v2)`.
3. **Chốt hướng & Dựng Product (Tuần 2):** Xây **FastAPI** + **Web 3 Tab** (hoặc Web Policy/Benchmark kết nối REST API sang **CVAT**).
4. **QA & Đóng gói:** Chuẩn bị Golden Demo Cases, script chạy 1 lệnh, video demo backup và slide.

---

## 5. Kế hoạch hỏi Mentor

### Tối nay — Buổi Mentor chung (nhiều nhóm cùng chủ đề)
*Trọng tâm: Chốt chuẩn chung, tiêu chí chấm và hướng xử lý bài toán cốt lõi.*
1. **Detector & Ontology BDD100K:** Dùng model pretrained COCO bị lệch class (`person`/`rider`, `traffic sign`) gây tỷ lệ FN > 70%. Mentor có khuyến khích **fine-tune nhẹ detector trên BDD100K** để có baseline sạch hơn không, hay giữ nguyên pretrained + map class?
2. **Chuẩn chấm lỗi & Metric:** Nên dùng `IoU ≥ 0.5` hay `IoU ≥ 0.7` để tách `TP` vs `Localization Error`? `Error Recall` nên báo cáo chính ở mức **error event (box)** hay mức **frame (ảnh)**?
3. **Kiến trúc Demo:** Giữa **Triage Web + CVAT** và **Web App 3 Tab tự build khép kín**, hướng nào được đánh giá cao và phù hợp hơn cho buổi demo 5 phút?
4. **Chiến lược bắt False Negative cho MVP:** Trong 2–3 tuần, nên ưu tiên **Flip-TTA**, **Scene Density / ObjectLab**, hay **chạy thêm detector phụ**?

### Ngày mai — Buổi Mentor riêng (ít nhóm hơn)
*Trọng tâm: Review số liệu thật và chốt thiết kế kỹ thuật cho nhóm.*
1. **Review Benchmark 1.100 ảnh:** Trình bày phát hiện Global TS giữ nguyên ranking và Workload Reduction mới đạt ~10–13% do >70% lỗi là FN; xin mentor đánh giá lộ trình ghép **Box Calibration + Sanity Rules + Flip-TTA + ODD weights**.
2. **Xử lý ca 600/600 ảnh đều có lỗi:** Xin mentor chốt phương án xử lý `Auto-Approve Error Rate = 100%` (fine-tune nhẹ detector hay hạ ngưỡng IoU baseline về 0.5).
3. **Chốt thiết kế hợp nhất Tuần 2:** Xin mentor review phương án gộp code 2 nhánh (`m29_algorithm` + `source-tool`) vào **FastAPI + SQLite** và cách kết nối **CVAT / Web 3 Tab** để kịp tiến độ Checkpoint 3–4.
4. **Chốt Guideline gán nhãn:** Xin mentor duyệt nhanh 5 điểm mở ở Mục 6 của `GUIDELINE_LABELING_PROPOSAL.md` (visible vs amodal box, mapping `van/pickup/minibus`, min-size rule) trước khi review trên CVAT.
