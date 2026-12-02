# MVP Scope, Kiến Trúc Khung & Hạ Tầng — Dự Án M29

> **Trạng thái:** Bản khung dự thảo (chờ chốt chính thức sau Daily & Mentor 03/12/2026)  
> **Đề tài:** M29 — Confidence-Based Human Review (*AI-assisted Annotation trên BDD100K*)  
> **Mục tiêu tài liệu:** Khóa phạm vi MVP, User Journey, Tech Stack, cấu trúc Repo và kế hoạch hạ tầng trước khi bước sang triển khai Phần 2 (Policy & Queue Engine).

---

## 1. Phạm vi MVP (Scope Guardrails: Must-Have vs. Drop/Defer)

| Hạng mục | **Must-Have (Làm trong MVP 3 tuần)** | **Drop / Defer (Để sau / Ngoài phạm vi)** |
| :--- | :--- | :--- |
| **Bài toán & Nhãn** | Chỉ xử lý **2D Bounding Box** cho **10 lớp BDD100K** (`person/pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motor`, `bike`, `traffic light`, `traffic sign`). | Polygon, Semantic Segmentation (lane/drivable area), Keypoints, Tracking ID. |
| **Dữ liệu & Detector** | Tập con phân tầng từ **BDD100K `val`** (hiện đang benchmark trên **1.100 ảnh**: `400 Calib / 100 Val / 600 Test` không leakage) + 1 detector cố định (`YOLO26s` hoặc `YOLOv8m`). | Huấn luyện/fine-tune model live trên UI; chạy toàn bộ 100K ảnh BDD100K. |
| **Thuật toán Triage (Khung dự kiến)** | • Hiệu chuẩn confidence (`Temperature Scaling` / `Box Calibration`)<br>• `Sanity Rules` hình học<br>• Tín hiệu bắt **False Negative** (`Flip-TTA` hoặc `Scene Density / ObjectLab`)<br>• Trọng số **ODD & Safety-Critical** (`R_slice`) | Các mô hình đòi hỏi can thiệp sâu vào kiến trúc detector/training nếu model pretrained không hỗ trợ (`LIUS pre-NMS`, $U_{\text{loc}}$ hồi quy 4 cạnh độc lập). |
| **Giao diện & Luồng Review** | Chọn **1 trong 2 phương án** *(chốt với Mentor 03/12)*:<br>• **PA1:** Web App 3 Tab khép kín (`Policy Config` → `Review Queue` → `Benchmark`)<br>• **PA2:** Web Policy/Benchmark + đẩy task sang **CVAT** để sửa nhãn. | Phân quyền RBAC phức tạp, quản lý nhiều project song song, Active Learning retrain loop tự động. |
| **Chỉ số nghiệm thu (KPI)** | • **Error Recall:** $\ge 90\%$ (tối thiểu $\ge 85\%$ ở `Balanced`)<br>• **Workload Reduction:** $\ge 50\%$ (MVP) / $\ge 60\%$ (mục tiêu)<br>• **Tốc độ API / DB:** Query SQLite $< 50\text{ms}$, API $< 300\text{ms}$. | Đo thời gian thao tác từng giây trên toàn bộ tập 10K ảnh. |

---

## 2. User Journey (2 Vai trò chính)

### Vai trò 1: ML Engineer / QA Lead
1. **Cấu hình Policy (Tab 1):** Chọn điều kiện ODD (`timeofday`, `weather`, `scene`), chọn Preset (`Cost-Saver`, `Balanced`, `High-Safety`) hoặc kéo thanh trượt ngưỡng $\tau$, bật/tắt các tín hiệu bất thường.
2. **Xem trước tác động (Preview):** Hệ thống tính tức thì tỷ lệ `% Auto-Accept` vs `% Standard Review` vs `% Escalation`.
3. **Phát hành hàng đợi (Publish):** Bấm `Publish to Queue` để ghi danh sách frame xếp theo `RiskScore DESC` vào DB (hoặc xuất sang CVAT).
4. **Theo dõi Benchmark (Tab 3):** So sánh trực tiếp `Full Review` vs `Random Sampling` vs `Raw Conf Only` vs `Full Policy (Pilot)` tổng thể và theo từng lát cắt ODD.

### Vai trò 2: Human Reviewer
1. **Nhận việc (Tab 2 / CVAT):** Mở danh sách ảnh ưu tiên (ảnh rủi ro cao nhất nằm trên cùng, có badge ưu tiên và thumbnail 480p).
2. **Kiểm tra lý do gắn cờ:** Xem bounding box được tô màu theo độ tự tin kèm **Flag Reason** (ví dụ: `LOW_CONFIDENCE`, `SUSPECTED_FN`, `CROSS_CLASS_OVERLAP`, `ODD: night+rainy`).
3. **Thao tác xử lý:** Thực hiện `Approve` / `Change Class` / `Delete Box` / `Add Missed Object` → bấm `Submit & Next` để lưu DB và chuyển sang ảnh tiếp theo (có lock tránh 2 người mở trùng 1 ảnh).

---

## 3. Tech Stack & Khung Dữ Liệu MVP

| Tầng hệ thống | Công nghệ đề xuất | Vai trò trong MVP |
| :--- | :--- | :--- |
| **AI / Core Scoring** | Python 3.10+, `ultralytics`, `scikit-learn`, `scipy`, `numpy` | Chạy inference cố định, matching GT, Calibration & tính `RiskScore` + `Reason Tags`. |
| **Database** | **SQLite** (3 bảng: `frames`, `predictions`, `review_logs`) | Lưu metadata ODD, tọa độ box, `RiskScore`, trạng thái review & audit log (index theo ODD & `RiskScore` $< 50\text{ms}$). |
| **Backend API** | **FastAPI** | Cung cấp 4 nhóm API: `/api/policy/preview`, `/api/queue/publish`, `/api/queue/items`, `/api/benchmark/compare`. |
| **Frontend / Review Tool** | **Streamlit** (hoặc **React + Konva**) ± **CVAT REST API** | Hiển thị 3 Tab Policy/Queue/Benchmark (và kết nối CVAT nếu chốt PA2). |
| **Đóng gói** | `docker-compose.yml` hoặc `run.sh` / `start.bat` | Khởi chạy 1 lệnh phục vụ demo 5 phút. |

---

## 4. Cấu Trúc Thư Mục Chuẩn Trên `main` (Dự kiến sau Merge)

```text
G04-T34-M29-CONFIDENCE-BASED-HUMAN-REVIEW/
├── docs/                       # Blueprint, Checklist, Roadmap, Guideline, Khảo sát, MVP Spec
├── nhat-ky-tuan/               # Báo cáo tuần & báo cáo ngày
├── core/                       # Hợp nhất m29_algorithm (Tiến) + triage/rules (Sang/Đăng/Trân)
│   ├── configs/                # Ngưỡng, preset, mapping ontology 10 lớp
│   ├── data_io/                # Đọc BDD100K, tạo thumbnail 480p, nạp SQLite
│   ├── calibration/            # Temperature Scaling, Box Calibration
│   ├── signals/                # Sanity Rules, Flip-TTA, POTENTIAL_FN, R_slice
│   └── benchmark/              # Matching GT, metrics, ablation study, plots
├── backend/                    # FastAPI + SQLite models & routes
├── frontend/                   # Web App 3 Tab (hoặc connector CVAT)
└── tests/                      # Unit tests & QA smoke tests
```

---

## 5. Kế Hoạch Hạ Tầng & Chi Phí

* **Server Web / DB / CVAT:** Chạy trên VM CPU + RAM (`4 vCPU, 16 GB RAM`) để phục vụ 24/7 với chi phí thấp; **không bật GPU T4 24/7**.
* **GPU Inference (T4 / Colab):** Chỉ bật tạm thời vài giờ khi chạy batch inference cố định (gốc + Flip-TTA) cho tập mẫu BDD100K, sau đó xuất kết quả JSON/SQLite về cho Backend dùng lại hoàn toàn trên CPU.
* **Tối ưu hiển thị:** Giữ ảnh gốc `1280 × 720` khi tính `IoU` và hiển thị trên Canvas chính; tạo thêm bản **thumbnail 480p** để load danh sách Queue dưới `< 300ms`.

---

## 6. Các Điểm Cần Chốt Ngay (Daily & Mentor 03/12)

- [ ] **Chốt phương án UI:** PA1 (*Web App 3 Tab khép kín*) hay PA2 (*Web Triage + CVAT*)?
- [ ] **Chốt Detector & Ngưỡng IoU Baseline:** Giữ `YOLO26s` pretrained COCO (và hạ ngưỡng matching về `IoU = 0.50` / map class) hay fine-tune nhẹ trên BDD100K?
- [ ] **Chốt 3 quy tắc Guideline:** Visible vs Amodal box, mapping `van/pickup/minibus/xe điện`, và ngưỡng `min-size` (pixel).
- [ ] **Chốt khung tổ hợp thuật toán cho Phần 2:** Những tín hiệu nào vào `Must-Have` của MVP?
