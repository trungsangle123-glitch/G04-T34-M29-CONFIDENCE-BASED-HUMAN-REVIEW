# Báo Cáo Nghiên Cứu & Thiết Kế MVP: M29 — Confidence-Based Human Review

> **Chủ đề gốc:** AI-assisted Annotation | **Dữ liệu:** BDD100K | **Mức độ:** Nâng cao
> **Đầu ra bắt buộc:** `Review Policy` + `Prioritized Review Queue` + `Benchmark (Baseline → Pilot)`
> **Chỉ số đo lường cốt lõi:** `Error Recall` & `Review Workload Reduction`

---

## 1. Tổng Quan Bài Toán & Vai Trò Của ODD Trên BDD100K

Trong quy trình phát triển AI cho xe tự hành (ADAS/AV), chi phí gán nhãn và kiểm duyệt (QA) dữ liệu thường chiếm tỷ trọng lớn nhất. Khi áp dụng *Auto-labeling* (dùng mô hình AI gán nhãn trước), nếu bắt reviewer kiểm tra lại 100% khung hình thì không giải quyết được bài toán chi phí; ngược lại, nếu tin tưởng hoàn toàn vào mô hình sẽ dẫn đến rác nhãn (label noise) và bỏ sót lỗi an toàn nghiêm trọng.

**Bài toán M29** giải quyết điểm nghẽn này bằng cơ chế **Confidence-Based Human Review**: chỉ đẩy vào hàng đợi kiểm duyệt của con người những dự đoán (hoặc khung hình) có **độ tin cậy thấp** hoặc **có dấu hiệu bất thường**, đồng thời tự động duyệt (*auto-accept*) phần dữ liệu mô hình đã xử lý chắc chắn.

### Đặc thù dữ liệu BDD100K & ODD (Operational Design Domain)
BDD100K (UC Berkeley) là bộ dữ liệu camera hành trình tiêu chuẩn gồm 10 lớp đối tượng giao thông (`pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`) đi kèm 3 chiều thuộc tính **ODD** ở cấp độ từng khung hình:
- **`weather`:** `clear`, `partly cloudy`, `overcast`, `rainy`, `snowy`, `foggy`
- **`timeofday`:** `daytime`, `night`, `dawn/dusk`
- **`scene`:** `city street`, `highway`, `residential`, `parking lot`, `tunnel`, `gas stations`

Trong thực tế, độ tin cậy của mô hình phụ thuộc rất mạnh vào ODD: cùng một mức `confidence = 0.65`, dự đoán ở `daytime + clear + highway` có xác suất đúng cao hơn nhiều so với `night + rainy + city street`. Do đó, một hệ thống Review Policy hiệu quả bắt buộc phải **nhận biết ODD (ODD-aware)** và **nhận biết rủi ro theo lớp (Safety-class aware)**.

---

## 2. Phân Tích Các Case Study Đã Triển Khai Thành Công

Dưới đây là 5 mô hình hệ thống tiêu biểu đã triển khai thành công cơ chế lọc theo độ tin cậy và vòng lặp Human-in-the-Loop (HITL) trong công nghiệp.

### 2.1. Tesla Autopilot Data Engine (Auto-labeling + Failure Mining)
- **Kiến trúc hệ thống:** Vận hành theo mô hình *Data Flywheel* khép kín gồm 5 tầng: (1) Thu thập dữ liệu từ fleet xe thực tế (*Shadow Mode / Triggers*), (2) Auto-labeling bằng mô hình lớn offline (multi-camera + temporal reconstruction), (3) Bộ lọc độ bất định & mâu thuẫn (disagreement giữa các góc camera/frame liên tiếp), (4) Hàng đợi kiểm duyệt chuyên biệt cho đội annotator nội bộ xử lý edge-case, (5) Retrain và đẩy lại xuống xe.
- **Tech Stack đặc trưng:** PyTorch / C++ nội bộ, distributed object storage quy mô Petabyte, công cụ 2D/3D/4D vector-space annotation tự xây, hàng đợi phân luồng ưu tiên theo scenario.
- **Ưu điểm:** Khả năng khai thác long-tail cực mạnh; tối ưu chi phí gán nhãn ở quy mô hàng triệu clip; vòng lặp khép kín giúp model tự cải thiện liên tục.
- **Nhược điểm:** Chi phí đầu tư hạ tầng và mô hình offline auto-labeler rất lớn; phụ thuộc vào dữ liệu chuỗi thời gian (multi-frame/multi-cam) mà bài toán ảnh tĩnh đơn lẻ không có sẵn.

### 2.2. Waymo + Scale AI (Scale Nucleus & Enterprise HITL)
- **Kiến trúc hệ thống:** Tách bạch 2 lớp: **Data Curation & Failure Analysis** (Scale Nucleus) để tìm lỗi dự đoán, slice dữ liệu theo ODD/metadata, tính điểm bất định; và **Managed Review Queue** để định tuyến các mẫu khó sang đội QA phân cấp (Junior → Senior Reviewer).
- **Tech Stack đặc trưng:** Cloud-native microservices, Vector/Embedding Index để tìm mẫu tương đồng với lỗi cũ, REST/SDK tích hợp trực tiếp vào pipeline ML, cơ chế *Consensus Scoring* (nhiều reviewer chấm chéo) & *Gold Standard Audit*.
- **Ưu điểm:** Kiểm soát chất lượng ground-truth cực chặt cho các lớp an toàn trọng yếu; có quy trình kiểm toán (*audit trail*) rõ ràng.
- **Nhược điểm:** Chi phí bản quyền và vận hành đắt đỏ; hệ thống đóng (proprietary SaaS), khó tùy biến sâu thuật toán policy nội bộ.

### 2.3. Labelbox — Threshold-Based Auto-Labeling (TBAL) với Foundation Models
- **Kiến trúc hệ thống:** Kết hợp Foundation Models (nhúng vector + zero-shot/few-shot) với bộ luật phân tầng 3 ngưỡng tin cậy:
  1. **High Confidence:** Auto-accept trực tiếp (chiếm ~86% tập dữ liệu ~18.700 ảnh, đạt độ chính xác 99.9%).
  2. **Medium Confidence:** Pre-label sẵn và đẩy vào *Human-in-the-Loop Review Queue* (~13.5% dữ liệu).
  3. **Low Confidence / Outlier:** Đẩy sang gán nhãn thủ công từ đầu (<0.5% dữ liệu).
- **Tech Stack đặc trưng:** Cloud SaaS (Web Canvas trên React, GraphQL/REST API, Python SDK, Vector Search/Projector View).
- **Ưu điểm:** Tỷ lệ giảm tải (Workload Reduction) rất ấn tượng; tư duy phân 3 vùng ngưỡng (*Auto-accept / Review / Manual*) cực kỳ thực dụng và dễ giải thích với quản lý.
- **Nhược điểm:** Nghiên cứu lý thuyết về TBAL chỉ ra rằng nếu phân phối confidence chưa được hiệu chỉnh (*uncalibrated*), ngưỡng cố định dễ gây rò rỉ lỗi khi gặp dữ liệu lệch phân phối (domain shift), và cần tập validation đủ lớn để chốt ngưỡng an toàn.

### 2.4. Encord (Encord Annotate + Encord Active)
- **Kiến trúc hệ thống:** Hợp nhất 2 module: **Encord Active** (tính các chỉ số chất lượng ảnh, độ khó, độ tin cậy, phát hiện outlier và label error) nối một chạm (*one-click*) sang **Encord Annotate** (giao diện gán nhãn/review hỗ trợ tracking, interpolation và QA workflow).
- **Tech Stack đặc trưng:** Python SDK + Cloud Web App, tích hợp sẵn SAM 2 / foundation models cho pre-labeling, hỗ trợ ảnh/video/DICOM/LiDAR.
- **Ưu điểm:** Thu hẹp khoảng cách giữa phân tích lỗi (Data Curation) và thao tác sửa lỗi (Review UI) trên cùng một nền tảng.
- **Nhược điểm:** Bản thương mại chạy cloud-only (hạn chế với dữ liệu nhạy cảm cần on-premise), giao diện nặng và nhiều lớp cấu hình phức tạp cho đội ngũ nhỏ.

### 2.5. Hệ sinh thái Open-Source kết hợp: Voxel51 FiftyOne + CVAT / Label Studio
- **Kiến trúc hệ thống:** Ghép nối theo hướng *Composable Architecture*:
  - **Tầng Curation & Scoring (Voxel51 FiftyOne / Cleanlab):** Quản lý dataset như đối tượng truy vấn được, tính *mistakenness / hardness / confidence*, lọc theo ODD/embedding rồi đẩy tập con cần kiểm duyệt sang công cụ gán nhãn.
  - **Tầng Annotation & Review Queue (CVAT hoặc Label Studio):** Quản lý task, phân công reviewer, vẽ/sửa bounding box và xuất nhãn sạch.
- **Tech Stack thực tế của các công cụ này:**
  - **CVAT:** Backend `Django (Python)` + `PostgreSQL` + `Redis` (hàng đợi/cache) + `OpenCV/Nuclio` (serverless auto-annotation), Frontend `React + TypeScript` (SVG/Canvas).
  - **Label Studio:** Backend `Django (Python)` + `PostgreSQL/SQLite` + `Nginx` + `ML Backend SDK`, Frontend `React + MobX-State-Tree`, cấu hình giao diện review bằng XML.
  - **FiftyOne:** `Python SDK` + `MongoDB` (lưu metadata & predictions) + `GraphQL/WebSockets` + Frontend `React`.
- **Ưu điểm:** Miễn phí, chủ động hoàn toàn hạ tầng (self-hosted/on-prem), dễ mở rộng và kiểm soát thuật toán.
- **Nhược điểm:** Khi ghép 2 công cụ riêng lẻ (vd: FiftyOne + CVAT), người dùng phải chuyển qua lại giữa 2 giao diện, đồng bộ trạng thái phức tạp và khó tùy chỉnh luồng demo mượt mà cho bài toán policy động.

---

### 2.6. Bảng Tổng Hợp So Sánh Tech Stack Theo Tầng

| Tầng Hệ Thống | Production Enterprise (Tesla / Waymo / Labelbox / Encord) | Open-Source Tiêu Chuẩn (CVAT / Label Studio / FiftyOne) | Bài Học Rút Ra Cho MVP Nhóm M29 |
| :--- | :--- | :--- | :--- |
| **Data & Metadata Store** | S3/GCS + Data Lakehouse + Vector DB (LanceDB, Milvus, pgvector) | PostgreSQL (CVAT/LS) hoặc MongoDB (FiftyOne) + Local/S3 Storage | Dùng **SQLite/PostgreSQL** + lưu ảnh BDD100K trên local disk/static server là đủ cho 5K–10K ảnh. |
| **Inference & Scoring** | Cluster GPU chạy Offline Teacher Model + Ensemble / VLM | Nuclio / ML Backend rời + PyTorch/Ultralytics | Chạy **offline batch inference** trước (YOLOv8/RT-DETR) lưu ra JSON/Parquet để web app phản hồi tức thì (<200ms). |
| **Policy & Queue Engine** | Microservices + Redis Priority Queue / PostgreSQL Advisory Locks | Lọc bằng Python SDK rồi push job thủ công sang tool gán nhãn | Tích hợp **Policy Engine + Priority Queue** ngay trong Backend FastAPI để kéo thanh trượt thấy kết quả ngay. |
| **Review UI (Canvas)** | Custom WebGL / HTML5 Canvas có phím tắt tối ưu tốc độ | React + SVG/Canvas (CVAT) hoặc React + MobX (Label Studio) | Xây **1 Web UI thống nhất** (React + Konva/HTML5 Canvas) hiển thị rõ lý do bị flag và cho sửa box trực tiếp. |
| **Benchmark & Analytics** | BI Dashboard tích hợp theo dõi Drift, Error Slice theo ODD | Xuất script Python/Jupyter riêng để vẽ biểu đồ | Tích hợp thẳng **Tab Benchmark Dashboard** (Plotly/Recharts) so sánh Baseline → Pilot ngay trên giao diện. |

---

## 3. Đề Xuất Thiết Kế MVP Cho Nhóm (Đề Tài M29)

Từ phân tích trên, thay vì cài ghép cồng kềnh giữa FiftyOne và CVAT (dễ gãy khi demo và thiếu phần Policy động), nhóm nên xây dựng một **Hệ thống Web App thống nhất (Unified Confidence-Based Review Platform)** xoay quanh 3 trụ cột đúng yêu cầu đề bài: **Review Policy + Prioritized Queue + Benchmark**.

### 3.1. User Journey (Hành Trình Người Dùng)

1. **Luồng 1 — ML Engineer / QA Lead (Thiết lập Policy & Đánh giá Benchmark):**
   - Chọn tập dữ liệu BDD100K (đã chạy inference sẵn) và chọn lát cắt ODD muốn khảo sát.
   - Điều chỉnh **Review Policy**: ngưỡng confidence theo class, bật/tắt rule bất thường, cấu hình trọng số ODD.
   - Xem kết quả mô phỏng tức thì trên **Benchmark Dashboard**: đối chiếu *Error Recall* và *Review Workload Reduction* giữa **Baseline** (Review 100% / Random Sampling cùng ngân sách) và **Pilot Policy**.
   - Nhấn **"Publish to Queue"** để sinh hàng đợi kiểm duyệt ưu tiên cho Reviewer.
2. **Luồng 2 — Reviewer / Annotator (Kiểm duyệt trên Queue):**
   - Mở **Review Queue**: nhận frame có **Risk Score cao nhất** trước.
   - Quan sát ảnh với bounding box AI được mã hóa màu theo độ tin cậy (Xanh: chắc chắn, Vàng: vùng xám, Đỏ: bất thường) kèm thẻ **Flag Reason** (vd: `Low Conf: 0.34 [pedestrian]`, `Class Overlap: car/truck`, `Hard ODD: night + rainy`).
   - Thực hiện thao tác nhanh: `Approve`, `Sửa/Xóa Box`, `Vẽ thêm Box bị sót`, `Submit & Next` → hệ thống ghi nhận Audit Log và cập nhật tiến độ.

---

### 3.2. Thiết Kế Thuật Toán (Algorithmic Core)

Để tránh bẫy **Model Overconfidence** và điểm mù **False Negative** đã phân tích ở các case study, thuật toán MVP gồm 4 bước tuần tự:

#### Bước 1: Confidence Calibration (Hiệu chỉnh độ tin cậy)
- Raw confidence của YOLO/Faster R-CNN thường bị lệch (quá tự tin ở các lớp phổ biến như `car`, kém ổn định ở lớp nhỏ như `traffic light`).
- **Trong MVP:** Áp dụng **Temperature Scaling** (hoặc Isotonic/Platt calibration trên một tập `calib` nhỏ tách từ BDD100K) để điểm $p_{\text{cal}}$ phản ánh đúng xác suất dự đoán đúng thực tế.

#### Bước 2: Multi-Signal Anomaly & Uncertainty Scoring (Chấm điểm bất thường)
Không chỉ dựa vào mỗi `min(confidence)`, mỗi frame $i$ được chấm điểm rủi ro từ 4 tín hiệu bổ trợ:
1. **Confidence Band Uncertainty ($S_{\text{conf}}$):** Phát hiện các box rơi vào vùng xám $[\tau_{\text{low}}, \tau_{\text{high}}]$ (đủ cao để model dự đoán nhưng chưa đủ chắc để auto-accept).
2. **Class Ambiguity / Overlap Anomaly ($S_{\text{overlap}}$):** Hai box khác class đè lên nhau với $\text{IoU} > 0.65$ (vd: model phân vân giữa `car` và `truck`, hoặc `pedestrian` và `rider`).
3. **Scene Density & Scale Anomaly ($S_{\text{density}}$):** Khung hình có quá nhiều box nhỏ (< 20×20 px) chồng chéo, hoặc khung hình thuộc `city street` nhưng số lượng object phát hiện bất thường bằng 0 (dấu hiệu nghi ngờ **False Negative / Miss Detection**).
4. **Cross-Model Disagreement ($S_{\text{disagree}}$ — tùy chọn nâng cao):** So sánh nhanh giữa detector chính (vd: `YOLOv8m`) và một model thứ hai khác kiến trúc (vd: `RT-DETR` hoặc `YOLOv8l`). Nếu một model thấy `pedestrian` còn model kia không thấy → cờ đỏ bắt **False Negative** cực hiệu quả.

#### Bước 3: ODD-Aware & Safety-Aware Review Policy
- Phân nhóm lớp đối tượng theo mức độ rủi ro an toàn (ADAS):
  - **Safety-Critical Classes ($w_c = 1.5$):** `pedestrian`, `rider`, `bicycle`, `motorcycle`, `traffic light`, `traffic sign`.
  - **Standard Classes ($w_c = 1.0$):** `car`, `truck`, `bus`, `train`.
- Trọng số theo **ODD ($w_{\text{ODD}}$)** của BDD100K:
  - Điều kiện chuẩn (`daytime` + `clear`/`partly cloudy`): $w_{\text{ODD}} = 1.0$.
  - Điều kiện trung bình (`dawn/dusk`, `overcast`): $w_{\text{ODD}} = 1.2$.
  - Điều kiện khắc nghiệt (`night`, `rainy`, `snowy`, `foggy`): $w_{\text{ODD}} = 1.5$ (tự động siết chặt ngưỡng auto-accept).
- **Quyết định định tuyến (Routing Rule):**
  - Tính tổng điểm rủi ro cấp frame:
    $$\text{RiskScore}(i) = w_{\text{ODD}}(i) \times \left(\alpha S_{\text{conf}} + \beta S_{\text{overlap}} + \gamma S_{\text{density}} + \delta S_{\text{disagree}}\right)$$
  - Phân 3 nhánh theo chính sách:
    - $\text{RiskScore}(i) < T_{\text{auto}}$ và không có box Safety-Critical nào dưới ngưỡng → **Auto-Accept**.
    - $T_{\text{auto}} \le \text{RiskScore}(i) < T_{\text{escalate}}$ → **Standard Review Queue**.
    - $\text{RiskScore}(i) \ge T_{\text{escalate}}$ hoặc có cờ *Missed Safety Object* → **High-Priority Escalation Queue**.

#### Bước 4: Prioritized Queue Ranking
- Hàng đợi được sắp xếp giảm dần theo `RiskScore(i)` để nếu ngân sách review chỉ cho phép duyệt 20% hay 30% tổng lượng ảnh, reviewer luôn xử lý những khung hình có xác suất chứa lỗi cao nhất trước.

---

### 3.3. Kiến Trúc Hệ Thống MVP

```mermaid
flowchart LR
    subgraph Offline["1. Offline Data & Inference Pipeline (Python)"]
        D["BDD100K Val Set\n(Images + GT + ODD Metadata)"] --> M["Pretrained Detector\n(YOLOv8 / RT-DETR)"]
        M --> C["Calibration & Signal Extractor\n(Conf, Overlap, Density, Disagreement)"]
        C --> DB[("SQLite / PostgreSQL\nPredictions & ODD Index")]
    end

    subgraph Backend["2. Backend API (FastAPI)"]
        DB --> PE["Review Policy Engine\n(Class & ODD-Aware Rules)"]
        PE --> QM["Priority Queue Manager\n(Risk-Sorted Tasks + Audit Log)"]
        PE --> BE["Benchmark Evaluator\n(Baseline vs Pilot Metrics)"]
    end

    subgraph Frontend["3. Web App UI (React + TypeScript)"]
        PE <--> T1["Tab 1: Policy & ODD Config\n(Sliders + Live Preview)"]
        QM <--> T2["Tab 2: Human Review Queue\n(Canvas Editor + Flag Reasons)"]
        BE <--> T3["Tab 3: Benchmark Dashboard\n(Error Recall vs Workload Curves)"]
    end
```

---

### 3.4. Lựa Chọn Tech Stack Cho MVP

#### Phương án khuyến nghị (Chuẩn Demo & Dễ mở rộng)

| Thành phần | Công nghệ lựa chọn | Lý do chọn |
| :--- | :--- | :--- |
| **AI / Inference & Calibration** | Python 3.11+, `ultralytics` (YOLOv8 / RT-DETR), `scikit-learn`, `numpy`, `pandas` | Chạy nhanh trên 1 GPU (hoặc Colab/Kaggle), dễ xuất JSON predictions và tính IoU/mAP/Calibration. |
| **Backend API** | **FastAPI** + Pydantic + SQLAlchemy | Nhẹ, code nhanh, tự sinh Swagger API docs, tích hợp trực tiếp với thuật toán Python. |
| **Database & Storage** | **SQLite** (nâng lên PostgreSQL nếu cần multi-user) + Local Static Files | Không tốn công cài đặt hạ tầng phức tạp, truy vấn lọc 5.000–10.000 ảnh dưới 50ms. |
| **Frontend UI** | **React + Vite + TailwindCSS** | Giao diện hiện đại, mượt, dễ bố cục 3 tab rõ ràng. |
| **Annotation Canvas** | **react-konva** (hoặc HTML5 Canvas thuần) | Hỗ trợ zoom/pan, tô màu bounding box theo confidence, kéo sửa/vẽ thêm box mượt mà cho Tab Review Queue. |
| **Biểu đồ Benchmark** | **Recharts** hoặc **Plotly.js** | Vẽ trực quan đường cong *Error Recall vs. Workload Reduction* và biểu đồ cột phân rã theo ODD. |

> [!TIP]
> **Phương án dự phòng (nếu nhóm không có người làm Frontend hoặc thời gian build < 1 tuần):** Dùng **Streamlit** + `streamlit-drawable-canvas` + `Plotly`. Vẫn giữ nguyên 100% logic Backend/Thuật toán Python, rút ngắn thời gian dựng UI xuống còn 2–3 ngày, tuy nhiên trải nghiệm kéo sửa bounding box sẽ kém mượt hơn React + Konva.

---

### 3.5. Kế Hoạch Triển Khai & Thời Gian Build (Sprint 3 Tuần — Chốt Nộp Demo Ngày 17)

Với quỹ thời gian **3 tuần**, nguyên tắc sống còn là **đóng băng phạm vi (freeze scope) từ sớm**, chạy song song **AI/Backend** và **Frontend/UI** ngay từ đầu Tuần 2, và giữ nguyên tắc *"có số liệu Benchmark thật ở cuối Tuần 1, có App chạy end-to-end ở cuối Tuần 2"*.

| Giai đoạn | Hạng mục công việc chính | Sản phẩm bàn giao (Deliverable) |
| :--- | :--- | :--- |
| **Tuần 1: Data, Inference & Core Benchmark**<br>*(Ngày 1–7)* | - **Ngày 1–2:** Tải tập `BDD100K val`, lấy mẫu phân tầng **2.000–3.000 ảnh** phủ đủ các lát cắt ODD (`daytime/night`, `clear/rainy/foggy/snowy`, `city/highway`). Parse GT + ODD metadata vào **SQLite**.<br>- **Ngày 3–4:** Chạy batch inference bằng `YOLOv8m` (và `RT-DETR-l` hoặc `YOLOv8x` nếu kịp để làm tín hiệu Disagreement). Gắn nhãn lỗi thực tế (*FP, FN, Misclassification, Poor Localization*).<br>- **Ngày 5–7:** Cài đặt Calibration (Temperature Scaling) + 3 tín hiệu bất thường cốt lõi + ODD-Aware Policy. Chạy script **Benchmark Baseline → Pilot** để chốt bảng số liệu đầu tiên. | - DB SQLite chứa predictions, GT, ODD, và tín hiệu bất thường.<br>- Bảng & biểu đồ Benchmark (Baseline vs Pilot) xác nhận đạt mục tiêu *Error Recall* & *Workload Reduction*. |
| **Tuần 2: Backend API & Giao Diện 3 Tab**<br>*(Ngày 8–14)* | - **Song song — Backend (FastAPI):** Mở 4 nhóm API: `/policy/preview`, `/queue/publish`, `/queue/items` (kèm `PATCH` lưu kết quả review), `/benchmark/compare`.<br>- **Song song — Frontend (React + Vite hoặc Streamlit):**<br>  - **Tab 1 (Policy & ODD Config):** Thanh trượt ngưỡng theo class/ODD, bật/tắt rule, nút chọn 3 Preset (*Cost-Saver / Balanced / High-Safety*), preview tỷ lệ Auto-Accept tức thì.<br>  - **Tab 2 (Review Queue):** Danh sách ưu tiên theo `RiskScore`, khung ảnh hiển thị box mã màu + **Flag Reason**, thao tác nhanh `Approve / Reject / Fix Label / Add Missed Box`.<br>  - **Tab 3 (Benchmark Dashboard):** KPI cards (*Error Recall*, *Workload Reduction*, *Safety-Critical Recall*), đường cong đánh đổi và bảng theo ODD. | - Hệ thống Web App chạy end-to-end đầy đủ 3 tab trên dữ liệu BDD100K thật.<br>- Đóng băng tính năng (Feature Freeze) vào cuối Ngày 14. |
| **Tuần 3: Testing, Polish & Đóng Gói Nộp**<br>*(Ngày 15–21 / Trước ngày 17)* | - **Ngày 15–16:** Chạy QA Test (chỉnh ngưỡng → Queue & Benchmark khớp 100%; test edge-case `0 boxes`; tối ưu tốc độ tải ảnh & API < 300ms).<br>- **Ngày 17–18:** Chọn sẵn 3–5 case ảnh BDD100K "đắt giá" để demo (vd: người đi bộ ban đêm trời mưa bị mờ, xe tải/ô tô chồng box, frame ban ngày trời quang được auto-accept chuẩn).<br>- **Ngày 19–21:** Đóng gói chạy 1 lệnh (`docker-compose up` hoặc script `run.sh`), viết README hướng dẫn chạy, quay video backup phòng sự cố mạng/máy, chạy thử kịch bản demo 5 phút. | - Gói sản phẩm hoàn chỉnh sẵn sàng nộp đúng hạn ngày 17.<br>- Slide/Báo cáo Benchmark (Baseline → Pilot) + Video demo dự phòng. |

> [!IMPORTANT]
> **Nguyên tắc cắt giảm phạm vi (Scope Guardrails) để không trễ hạn ngày 17:**
> - **Bắt buộc làm (Must-Have):** 3 Tab (`Policy` + `Queue` + `Benchmark`), ODD-aware rules, Flag Reason rõ ràng, số liệu so sánh Baseline (Full/Random/Raw Conf) → Pilot.
> - **Cắt bỏ nếu thiếu giờ (Drop/Defer):** Không tự build tính năng vẽ polygon/segmentation (chỉ làm 2D Bounding Box); không làm đăng nhập/phân quyền phức tạp (RBAC); không chạy retrain model live trong lúc demo; nếu Canvas sửa box tốn > 2 ngày thì chỉ cần giữ `Approve / Reject / Đổi Class / Xóa Box sai` + `Flag Missed Object`.

---

### 3.6. Chiến Lược Testing & Benchmark (Baseline → Pilot)

#### 1. Định nghĩa "Lỗi thực tế" (Ground-Truth Error) trên BDD100K
Trên tập dữ liệu có sẵn Ground Truth, một khung hình (hoặc dự đoán) được đánh dấu là **có lỗi cần con người sửa** nếu xảy ra ít nhất 1 trong 4 trường hợp sau (với ngưỡng khớp chuẩn $\text{IoU} = 0.5$):
- **False Positive (FP):** Model dự đoán box nhưng không khớp với bất kỳ vật thể thật nào.
- **False Negative (FN):** Vật thể thật có trong Ground Truth nhưng model bỏ sót (đặc biệt nghiêm trọng với `pedestrian`, `rider`, `traffic light`).
- **Misclassification:** Box khớp vị trí ($\text{IoU} \ge 0.5$) nhưng sai nhãn lớp (vd: `truck` đoán thành `car`).
- **Poor Localization:** Đúng lớp nhưng lệch khung ($0.2 \le \text{IoU} < 0.5$).

#### 2. Công thức 2 chỉ số đo lường cốt lõi
Gọi $N$ là tổng số khung hình, $Q$ là tập khung hình bị Policy đẩy vào Review Queue, và $E$ là tập khung hình thực sự chứa lỗi:

- **Error Recall (Tỷ lệ bắt trúng lỗi):**
  $$\text{Error Recall} = \frac{|Q \cap E|}{|E|} \times 100\%$$
- **Review Workload Reduction (Tỷ lệ giảm tải kiểm duyệt):**
  $$\text{Workload Reduction} = \left(1 - \frac{|Q|}{N}\right) \times 100\%$$

*(Khuyến nghị bổ sung thêm chỉ số phụ: **Safety-Critical Error Recall** — tỷ lệ bắt trúng lỗi riêng trên nhóm `pedestrian / rider / traffic light / traffic sign` để tăng sức thuyết phục với hội đồng).*

#### 3. Ma trận so sánh Test & Ablation Study (Baseline → Pilot)

| Kịch bản thử nghiệm | Mô tả | Mục đích kiểm chứng |
| :--- | :--- | :--- |
| **Baseline 0 (Full Review)** | Reviewer xem 100% ảnh. | Mốc tham chiếu: Error Recall = 100%, Workload Reduction = 0%. |
| **Baseline 1 (Random Sampling)** | Chọn ngẫu nhiên $k\%$ ảnh để review (vd: 30%). | Chứng minh hệ thống không ăn may: ở cùng mức giảm tải 70%, Random chỉ đạt ~30% Error Recall. |
| **Pilot v1 (Raw Confidence Only)** | Chỉ lọc theo ngưỡng `min_conf < tau` cố định. | Kiểm chứng hiệu quả cơ bản và chỉ ra hạn chế ở vùng ODD khó / False Negative. |
| **Pilot v2 (Full Policy: Calibrated + Anomaly + ODD)** | Kết hợp Calibration + Overlap/Density/Disagreement + ODD-aware Policy. | Chứng minh vượt trội rõ rệt so với Baseline 1 và Pilot v1 (mục tiêu kỳ vọng: **giảm 60–75% workload** trong khi giữ **Error Recall ≥ 85–90%**). |

#### 4. Checklist Kiểm Thử Hệ Thống (QA Test Cases)
- **Functional Test:** Chỉnh thanh trượt ngưỡng ở Tab 1 → số lượng ảnh ở Tab 2 và chỉ số ở Tab 3 cập nhật khớp 100%; sửa/xóa/thêm box ở Tab 2 được lưu bền vững vào DB sau khi reload trang.
- **Edge-Case Test:** Ảnh không có bất kỳ prediction nào (`0 boxes`) nhưng thuộc ODD `city street` → phải bị gắn cờ *Density Anomaly* thay vì auto-accept.
- **Performance Test:** Thời gian tính lại Policy & Benchmark trên 5.000 ảnh < 500ms; chuyển sang ảnh tiếp theo trong Review Queue < 200ms.
- **Demo Script Test:** Chạy thử trọn vẹn luồng 5 phút: (1) Cho xem Baseline tốn công thế nào → (2) Bật Policy ODD-aware thấy Workload giảm mạnh mà Error Recall giữ cao → (3) Mở Queue xử lý trực tiếp 2 ca điển hình (1 ca `night + rainy` mờ người đi bộ, 1 ca nhầm `car/truck`) → (4) Chốt bằng biểu đồ Benchmark.
