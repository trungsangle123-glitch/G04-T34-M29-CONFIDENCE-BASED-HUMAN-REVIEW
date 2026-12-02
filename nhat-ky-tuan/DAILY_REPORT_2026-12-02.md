# Báo cáo Ngày — 02/12/2026

> **Dự án:** M29 — Confidence-Based Human Review (*AI-assisted Annotation trên BDD100K*)  
> **Nhóm:** G04-T34 (`Tiến, Trân, Trinh, Đăng, Sang`)  
> **Tham chiếu:** `docs/M29_MASTER_ROADMAP_AND_CHECKLIST.md` & Repo `G04-T34-M29-CONFIDENCE-BASED-HUMAN-REVIEW`  
> **Tiến độ tổng thể:** **~40%**

---

## 1. Tóm tắt tiến độ theo Master Roadmap & Checklist

| Giai đoạn / Hạng mục | Mức độ hoàn thành | Tình trạng chi tiết |
| :--- | :---: | :--- |
| **Gate 0 (Phần 0): Nghiên cứu & Chốt MVP** | ~85% | Đã chốt bài toán, KPI (`Error Recall ≥ 90%`, `Workload Reduction ≥ 50–60%`), phạm vi 2D BBox, khảo sát xong các hệ thống & bài báo liên quan, có bản nháp Guideline gán nhãn 10 lớp BDD100K. **Còn thiếu:** Khóa User Journey, Tech Stack MVP, Scope Guardrails và bảng chuẩn hóa Metric. |
| **CP 1 (Phần 1): Dữ liệu & Pipeline AI** | ~60% | Đã chia 1.100 ảnh BDD100K `val` (400 Calib / 100 Val / 600 Test không leakage), chạy inference `YOLO26s` (`imgsz=1280`) và viết code matching GT (`IoU=0.70`). **Còn thiếu:** Chốt Protocol chấm lỗi, Flip-TTA, thumbnail 480p, SQLite DB và merge repo. |
| **CP 2 (Phần 2): Policy & Queue Engine** | ~45% | Đã có benchmark Temperature Scaling (`m29_algorithm`) và prototype Sanity Rules + ODD tie-breaker (`source-tool`). **Đang ở bước:** Tổng hợp vấn đề & chốt khung tổ hợp 8 thuật toán trước khi triển khai module. |
| **CP 3–4 (Phần 3): Giao diện Demo (Web 3 Tab / CVAT)** | 0% | Đã có server CVAT cho 600 ảnh test, nhưng chưa chốt kiến trúc UI cuối cùng và chưa code FastAPI / Web 3 Tab. |
| **CP 5 (Phần 4): Benchmark, QA & Đóng gói** | ~15% | Đã có benchmark cho Baseline/Temperature Scaling và unit tests (`m29_algorithm`, `triage.py`). **Còn thiếu:** Ablation Study `Full Policy`, kiểm chứng Safety-Critical, QA integration test, script chạy 1 lệnh, Golden Demo Cases và video backup. |

---

## 2. Tổng hợp đóng góp đã thực hiện (trên các nhánh Repo)

> [!WARNING]
> Code và tài liệu hiện đang nằm rải rác trên **7 nhánh riêng lẻ**, chưa được merge vào `main`.

* **Tiến** (`tien_120/confidence-temperature-scaling/`): Xây dựng trọn bộ package Python `m29_algorithm`, chạy benchmark **1.100 ảnh BDD100K** (5 chính sách Raw, Top-K 40%, Global/Class-wise/Condition-wise TS), xuất biểu đồ, viết `REPORT_CONFIDENCE_TEMPERATURE_SCALING.md` và bản nháp `GUIDELINE_LABELING_PROPOSAL.md`.
* **Sang** (`sanglt-test-algorithm/`): Khảo sát 8 hệ thống/repo thực tế (`KHAO_SAT_HE_THONG_ANNOTATION_AI.md`), đề xuất skeleton kiến trúc và code prototype `source-tool/` (`triage.py`, `run_triage.py`, `test_triage.py`).
* **Trinh** (`Trinh/`): Hoàn thành khảo sát sâu 8 nguồn học thuật & sản phẩm (`docs/KhaoSat.md`), phân tích chi tiết cấu trúc code và bài học cho `LIUS`, `TTA`, `ObjectLab`, `MUHA`, `AWS SageMaker GT`.
* **Trân** (`box-calibration/`): Hoàn thành nghiên cứu lý thuyết **Box Calibration** $c_{\text{cal}}(c, x, y, w, h)$ (`box_calibration.md`, tham chiếu Küppers et al. CVPRW 2020), phân tích cách tích hợp vào `prelabel.json` của YOLO trên 600 ảnh.
* **Đăng** (`phdang95-patch-1`, `phdang95-patch-2`, `update-nhat-ky-tuan`, `main`): Tổng hợp `WEEKLY_REPORT_2026-11-30.md`, đưa `m29_research_and_mvp_blueprint.md` và `HUONG_DAN_SERVER_CVAT.md` vào repo.

---

## 3. Phát hiện kỹ thuật quan trọng trong ngày

Từ kết quả benchmark 600 ảnh Test của nhánh `tien_120`:
1. **Confidence & Temperature Scaling đơn thuần không đạt đồng thời 2 KPI:** Global TS (`T = 0.7219`) giảm ECE từ `0.0677` xuống `0.0325`, nhưng vì biến đổi đơn điệu nên **không đổi thứ tự xếp hạng ảnh** so với Raw Confidence. Tại mức Error Recall ≥ 90%, Workload Reduction chỉ đạt **10.33%–12.83%** (thấp hơn nhiều so với mục tiêu ≥ 50–60%).
2. **Điểm mù lớn nhất là False Negative (FN):** Trong **8.940 error events**, có tới **6.265 lỗi là FN (>70%)**. Vì vật thể bị bỏ sót không có bounding box nên không có confidence để đánh giá.
3. **100% ảnh Test (600/600 ảnh) đều có ít nhất 1 lỗi:** Nguyên nhân do dùng `YOLO26s` pretrained COCO (lệch ontology với BDD100K ở `person`/`rider`, `stop sign`/`traffic sign`) kết hợp ngưỡng matching chặt `IoU = 0.70`, dẫn đến `Auto-Approve Error Rate = 100%`.

---

## 4. Phân công nhiệm vụ hôm nay (02/12) — Hoàn thiện Phần 0 & 1 trước khi sang Phần 2

> **Nguyên tắc:** Tập trung hoàn tất các phần chuẩn bị nền tảng (**Phần 0 & Phần 1** của Checklist) và **tổng hợp vấn đề / chốt khung** cho 8 thuật toán (mỗi người giữ đúng phần thuật toán được giao, không trùng lặp, chưa đi sâu code module).

| Thành viên | Việc chuẩn bị nền tảng (Checklist Phần 0 & 1) | Phần thuật toán phụ trách (Mức khung & vấn đề) | Đầu ra cho Daily mai (03/12) |
| :--- | :--- | :--- | :--- |
| **Tiến** | **Data & Ontology (Phần 1):**<br>• Chốt quy mô & split tập mẫu BDD100K (không leakage), mapping 10 lớp + `occluded/truncated`, thống kê lỗi ban đầu theo ODD.<br>• Chốt các điểm mở trong `GUIDELINE_LABELING_PROPOSAL.md`. | **Thuật toán 1 & 2** (*Raw Conf & TS*):<br>• Đóng gói kết luận từ benchmark đã chạy (vì sao TS không đổi ranking, vì sao >70% lỗi là FN). | Spec tập dữ liệu chuẩn + bảng thống kê ODD + danh sách câu hỏi Guideline. |
| **Sang** | **Kiến trúc, User Journey & DB (Phần 0.3 & 1):**<br>• Chốt **User Journey** cho 2 vai trò (*ML Engineer/QA Lead* & *Reviewer*).<br>• Chốt **Tech Stack MVP** và phác thảo **SQLite Schema** (`frames`, `predictions`, `review_logs`) + **API Contract** (4 nhóm API). | **Thuật toán 7 & 8** (*$U_{\text{loc}}$, `POTENTIAL_FN`, `R_slice`*):<br>• Chốt mức độ khả thi trên model pretrained & thiết kế khái niệm đưa vào khung. | Sơ đồ User Journey + Tech Stack + bản nháp Schema SQLite & API. |
| **Đăng** | **Scope, Repo & Hạ tầng (Phần 0.3 & 1):**<br>• Chốt bảng **Scope Guardrails** (*Must-Have* vs *Drop/Defer*).<br>• Chốt cấu trúc thư mục chuẩn trên `main` để chuẩn bị merge các nhánh.<br>• Rà soát hạ tầng chạy: **Server CVAT, tạo thumbnail 480p, kế hoạch dùng GPU T4**. | **Thuật toán 5 & 6** (*Flip-TTA & Sanity Rules*):<br>• Tổng hợp vấn đề độ trễ TTA, cách bắt FN/lệch box và bộ Sanity Rules tối giản. | Bảng Scope Guardrails + cấu trúc repo `main` + phương án hạ tầng/CVAT. |
| **Trân** | **Problem Framing & Benchmark Spec (Phần 0.1, 0.2):**<br>• Hoàn thiện **Bảng so sánh 5 mô hình** (Tesla, Waymo, Labelbox, Encord, Open-Source) theo 5 tầng kiến trúc.<br>• Chốt **định nghĩa công thức Metric** dùng chung (`Error Recall`, `Workload Reduction`, `Safety-Critical Recall`). | **Thuật toán 3** (*Box Calibration*):<br>• Tổng hợp input/output cần từ khung chung và rủi ro thiếu mẫu lớp hiếm (`bus`, `truck`). | Bảng so sánh 5 mô hình + tài liệu chuẩn hóa công thức Metric cho cả nhóm. |
| **Trinh** | **Inference & Error Protocol (Phần 1):**<br>• Chốt **Detector cố định** (`YOLO26s` / `YOLOv8m`) và kiểm tra khả năng xuất `pre-NMS`, shadow boxes (`conf ≥ 0.05`).<br>• Chốt **Protocol gán `has_gt_error`** (ngưỡng `IoU = 0.5` vs `0.7`, quy tắc phân 4 loại lỗi `FP/FN/Misclass/Poor Loc`). | **Thuật toán 4** (*LIUS*):<br>• Kết luận tính khả thi của `LIUS` trên detector đã chọn & hướng xử lý lớp hiếm (`train`). | Bản chốt **Detector + Protocol chấm lỗi** + kết luận khả thi của `LIUS`. |

---

## 5. Chuẩn bị cho buổi Daily sáng mai (03/12 — 15 phút)

Mục tiêu: **Nghiệm thu xong Phần 0 & Phần 1 trên giấy** trước khi mở khóa triển khai Phần 2:

- [ ] **Check Phần 0 (5 phút):** Đã thống nhất **User Journey**, **Tech Stack MVP**, **Scope Guardrails**, và **Công thức Metric** chưa?
- [ ] **Check Phần 1 (5 phút):** Đã chốt **Dataset split**, **Detector cố định**, **Ngưỡng IoU chấm lỗi**, **SQLite Schema**, và **Cấu trúc Repo `main`** chưa?
- [ ] **Chốt Khung Thuật Toán Phần 2 (3 phút):** Ghép 8 phần nghiên cứu thành 1 bảng: tín hiệu nào **đưa vào MVP**, tín hiệu nào **để pha sau**.
- [ ] **Chốt danh sách câu hỏi Mentor tối mai (2 phút):** Phân công người trình bày từng phần.

---

## 6. Kế hoạch hỏi Mentor

### A. Tối nay (02/12) — Buổi Mentor chung (nhiều nhóm cùng chủ đề)
*Trọng tâm: Chốt chuẩn chung, tiêu chí chấm và hướng xử lý bài toán cốt lõi.*
1. **Detector & Ontology BDD100K:** Dùng model pretrained COCO bị lệch class (`person`/`rider`, `traffic sign`) gây tỷ lệ FN > 70%. Mentor có khuyến khích **fine-tune nhẹ detector trên BDD100K** để có baseline sạch hơn không, hay giữ nguyên pretrained + map class?
2. **Chuẩn chấm lỗi & Metric:** Nên dùng `IoU ≥ 0.5` hay `IoU ≥ 0.7` để tách `TP` vs `Localization Error`? `Error Recall` nên báo cáo chính ở mức **error event (box)** hay mức **frame (ảnh)**?
3. **Kiến trúc Demo:** Giữa **Triage Web + CVAT** và **Web App 3 Tab tự build khép kín**, hướng nào được đánh giá cao và phù hợp hơn cho buổi demo 5 phút?
4. **Chiến lược bắt False Negative cho MVP:** Trong 2–3 tuần, nên ưu tiên **Flip-TTA**, **Scene Density / ObjectLab**, hay **chạy thêm detector phụ**?

### B. Tối mai (03/12) — Buổi Mentor riêng (ít nhóm hơn)
*Trọng tâm: Chốt các quyết định còn mở của Phần 0–1 và phê duyệt khung Phần 2.*
1. **Chốt Kiến trúc & Phạm vi MVP (Phần 0):** Nhóm đã chốt scope 2D BBox trên BDD100K và có sẵn server CVAT chứa 600 ảnh test. Xin mentor chốt hướng triển khai Tuần 2: **FastAPI + Web Policy/Benchmark đẩy sang CVAT** hay **Web App 3 Tab khép kín**.
2. **Chốt Dữ liệu, Detector & Protocol chấm lỗi (Phần 1):** Với kết quả 600/600 ảnh test dính lỗi ở `YOLO26s` + `IoU = 0.70`, xin mentor chốt phương án xử lý (`fine-tune nhẹ trên BDD100K` hay `hạ ngưỡng IoU = 0.50` / `map class`) để tập Auto-Approve có ý nghĩa thực tế.
3. **Chốt Guideline gán nhãn (Phần 1):** Xin mentor duyệt nhanh 3 điểm mở trong `GUIDELINE_LABELING_PROPOSAL.md`: (1) Box theo **phần nhìn thấy** hay **amodal**, (2) Mapping **van/pickup/minibus/xe điện**, (3) Ngưỡng **min-size** vật thể quá nhỏ ở xa.
4. **Chốt Khung tổ hợp Thuật toán (Chuẩn bị sang Phần 2):** Xin mentor đánh giá khung MVP dự kiến (**Calibration TS/Box + Sanity Rules + Flip-TTA/Density + ODD `R_slice`**; để **LIUS / $U_{\text{loc}}$ từng cạnh** sang pha sau nếu detector không hỗ trợ) đã đủ điều kiện bước sang triển khai Phần 2 chưa.
