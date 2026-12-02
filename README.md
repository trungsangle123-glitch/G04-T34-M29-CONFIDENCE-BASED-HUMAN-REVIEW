# G04-T34 — M29: Confidence-Based Human Review

> **Chủ đề:** AI-assisted Annotation (Object Detection)
> **Bộ dữ liệu kiểm chứng:** BDD100K
> **Nhóm thực hiện:** G04-T34 (5 thành viên: Tiến, Trân, Trinh, Đăng, Sang)

---

## 1. Giới thiệu đề tài

Trong quy trình gán nhãn dữ liệu xe tự hành (**BDD100K**), đội ngũ thường chạy một mô hình AI (*Object Detector*) để tạo nhãn nháp trước (**AI Pre-labeling**), sau đó để con người (**Reviewer**) kiểm tra và sửa lại. Tuy nhiên, việc kiểm tra **100% ảnh** tốn rất nhiều nhân lực và gây mệt mỏi thị giác, còn nếu chỉ lọc thô theo điểm *confidence* thấp thì sẽ bỏ sót các lỗi **model tự tin sai** (*overconfident*), **lệch cạnh khung** hoặc **bỏ sót hẳn vật thể** (*False Negative*).

**M29 — Confidence-Based Human Review** xây dựng một hệ thống lọc và xếp hạng ưu tiên (**Triage Service**) đứng giữa AI Detector và công cụ sửa nhãn **CVAT**:
- **Chấm điểm rủi ro ở mức vật thể (box)** qua nhiều lớp tín hiệu bổ trợ nhau, rồi **gom theo từng ảnh** (`1 ảnh = 1 ticket`) vào hàng đợi ưu tiên (**Review Queue**).
- **Ảnh an toàn:** Tự động cho qua (*Auto-Approve*) để giảm tải nhân lực.
- **Ảnh có tín hiệu rủi ro:** Đẩy vào **Web lọc ảnh / CVAT** kèm lý do cảnh báo (**Reason Tags**) để reviewer tập trung sửa đúng chỗ nghi sai.

---

## 2. Mục tiêu & Chỉ số đánh giá (KPI)

- **Error Recall $\ge 90\%$:** Bắt và giữ lại ít nhất 90% số lỗi thật của AI trong Review Queue.
- **Workload Reduction $\ge 60\%$** *(MVP tối thiểu $\ge 50\%$)*: Giảm ít nhất 60% số ảnh con người phải mở ra kiểm tra so với duyệt toàn bộ.
- **Đối sánh chuẩn hóa:** So sánh với *Full Review*, *Random Sampling*, *Naïve Confidence* (`B1`) và *Entropy/Margin* (`B2`), đánh giá tách riêng 4 loại lỗi (`FP`, `FN`, nhầm lớp, lệch box `IoU < 0,7`) trên các lát cắt điều kiện (`daytime/night`, thời tiết và các lớp hiếm).
- **Kiểm soát rủi ro lọt lỗi (`QA_AUDIT`):** Trích ngẫu nhiên **5%** tập *Auto-Approve* để kiểm tra thủ công trong giai đoạn Pilot.

---

## 3. Hướng triển khai & Kiến trúc hệ thống

```text
BDD100K Images (val)
        │
        ▼
Detector cố định (1 lần inference) ──► Lưu predictions (+ pre-NMS nếu dùng) & sample_id
        │
        ▼
M29 Risk Scoring & Policy ──► Auto-Approve (kèm 5% Random Audit)
        │
        ▼ (Ảnh có cờ rủi ro / Điểm R cao)
Web lọc ảnh MVP (FastAPI + SQLite + UI) ──► Đẩy mẫu sang CVAT qua API / sample_id
        │
        ▼
Reviewer sửa nhãn trên CVAT ──► Xuất kết quả đối chiếu Ground Truth & Benchmark
```

---

## 4. Các thuật toán đang đánh giá

| Nhóm | Thuật toán / Tín hiệu | Vai trò chính |
| :--- | :--- | :--- |
| **Độ tự tin & Hiệu chuẩn** | 1. Raw Confidence ($c_{\text{raw}} < \tau_{\text{low}}$)<br>2. Temperature Scaling ($T$)<br>3. Box Calibration $c_{\text{cal}}(c, x, y, w, h)$ | Lọc ngưỡng cơ bản (`B1`) và hiệu chuẩn xác suất theo lớp hoặc theo vị trí/kích thước box. |
| **Bất thường & Bất đồng** | 4. LIUS (`pre-NMS` + Logistic)<br>5. TTA Lật ngang (*Horizontal Flip*) | Đo sự phân vân nội bộ trước NMS hoặc kiểm tra độ ổn định box/nhãn khi lật ảnh. |
| **Hình học, Bỏ sót & Ngữ cảnh** | 6. Sanity Rules hình học<br>7. Bất định 4 cạnh ($U_{\text{loc}}$)<br>8. `POTENTIAL_FN` & `R_slice` | Dọn box rác (`< 8px`, trùng khác nhãn), tô màu cạnh lệch, săn vật thể bị sót (`FN`) và ưu tiên lát cắt hiếm. |

---

## 5. Thành viên, Hướng dẫn & Nhật ký tuần

Nhóm gồm **5 thành viên**: **Tiến (`120`), Trân (`077`), Trinh (`164`), Sang (`125`), Đăng (`129`)**.

- **Tài liệu hướng dẫn Server, 100K ảnh & CVAT:** [docs/HUONG_DAN_SERVER_CVAT.md](./docs/HUONG_DAN_SERVER_CVAT.md)
- **Nhật ký tiến độ hàng tuần (`nhat-ky-tuan/`):**
  - [Tuần 1 — Ngày 30/11/2026: Khởi động, xác định mục tiêu, đề xuất MVP Web lọc & phân công tìm hiểu thuật toán](./nhat-ky-tuan/WEEKLY_REPORT_2026-11-30.md)

## 6. Mã nguồn Confidence-Based Human Review

- [Hướng dẫn chạy pipeline, cấu hình và giới hạn schema](./m29-algorithm/README.md)
- [Mô tả thuật toán và quy tắc matching](./m29-algorithm/algorithm.md)
- [Báo cáo nghiên cứu cá nhân: Raw Confidence và Temperature Scaling (bản thảo thảo luận)](./REPORT_CONFIDENCE_TEMPERATURE_SCALING.md)
- [Đề xuất guideline gán nhãn 10 class và tình huống khó (bản nháp)](./GUIDELINE_LABELING_PROPOSAL.md)
- Unit tests (from repository root): `PYTHONPATH=m29-algorithm/src python -m unittest discover -s m29-algorithm/tests -v`
