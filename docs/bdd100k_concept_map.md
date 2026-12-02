# Concept Map: Bộ Dữ Liệu BDD100K (Gắn Với Bài Toán M29)

> **Nguồn chuẩn:** Berkeley DeepDrive — *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning* (Yu et al., CVPR 2020)
> **Ứng dụng:** Tài liệu tham chiếu cấu trúc dữ liệu cho đề tài **M29 — Confidence-Based Human Review**

---

## 1. Sơ Đồ Tư Duy Tổng Thể (Concept Map)

```mermaid
flowchart LR
    ROOT["BDD100K Dataset\n(100K Videos • 40s • 720p @ 30fps\n~50K Trips • US Cities)"]

    ROOT --> G1["1. Quy Mô & Chia Tập\n(Data Splits)"]
    ROOT --> G2["2. Thuộc Tính ODD\n(Image-Level Metadata)"]
    ROOT --> G3["3. 10 Nhiệm Vụ\n(Multitask Benchmarks)"]
    ROOT --> G4["4. Object Detection (100K)\n— Trọng Tâm Đề Tài M29"]
    ROOT --> G5["5. Đặc Thù & Thách Thức\n(Long-Tail & Domain Shift)"]

    G1 --> S1["100K Images (1 frame @ giây thứ 10)\nTrain: 70K | Val: 10K | Test: 20K"]
    G1 --> S2["10K Images (Segmentation)\nTrain: 7K | Val: 1K | Test: 2K"]
    G1 --> S3["Sensor Traces\nGPS + IMU (1 camera trước)"]

    G2 --> O1["weather (6)\nclear, partly cloudy, overcast,\nrainy, snowy, foggy"]
    G2 --> O2["timeofday (3)\ndaytime, night, dawn/dusk"]
    G2 --> O3["scene (6)\ncity street, highway, residential,\nparking lot, tunnel, gas stations"]

    G3 --> T1["2D Vision Cơ Bản\nImage Tagging • Object Detection (2D)\nLane Marking • Drivable Area"]
    G3 --> T2["Segmentation (10K)\nSemantic • Instance • Panoptic\n(40 classes)"]
    G3 --> T3["Video & Mở Rộng\nMOT • MOTS • Domain Adaptation\nImitation Learning"]

    G4 --> D1["Safety-Critical Classes (6)\npedestrian • rider • bicycle\nmotorcycle • traffic light • traffic sign"]
    G4 --> D2["Standard Vehicle Classes (4)\ncar • truck • bus • train"]
    G4 --> D3["Box Attributes\noccluded (che khuất ~50%)\ntruncated (cắt mép ~7%)\ntrafficLightColor (red/green/yellow/none)"]

    G5 --> C1["Mất cân bằng lớp (Long-Tail)\ncar áp đảo; train, rider, bike hiếm"]
    G5 --> C2["Biến thiên kích thước lớn\nAP_small vs AP_large chênh 4-5x"]
    G5 --> C3["Giới hạn dữ liệu\n1 camera trước • Chủ yếu đường Mỹ\nKhông có LiDAR / tín hiệu lái"]
```

---

## 2. Cấu Trúc Chi Tiết Một Mẫu Dữ Liệu BDD100K (JSON Schema Cho M29)

Mỗi ảnh trong tập **BDD100K Object Detection (`det_val.json` / `det_train.json`)** chứa cấu trúc cốt lõi sau:

```json
{
  "name": "b1c66a42-6f7d68ca.jpg",
  "attributes": {
    "weather": "rainy",
    "scene": "city street",
    "timeofday": "night"
  },
  "labels": [
    {
      "id": 1,
      "category": "pedestrian",
      "attributes": {
        "occluded": true,
        "truncated": false,
        "trafficLightColor": "none"
      },
      "box2d": { "x1": 412.5, "y1": 310.2, "x2": 455.0, "y2": 420.8 }
    }
  ]
}
```

---

## 3. Liên Kết Trực Tiếp Từ BDD100K Sang Hệ Thống M29

| Thành phần BDD100K | Vai trò trong hệ thống M29 (Confidence-Based Human Review) |
| :--- | :--- |
| **`10K Val Split`** (chọn 2K–3K ảnh phân tầng) | Tập dữ liệu chạy **Offline Inference + Benchmark (Baseline → Pilot)** vì có sẵn Ground Truth đầy đủ. |
| **`attributes` (`weather`, `timeofday`, `scene`)** | Đầu vào cho **ODD-Aware Review Policy** (siết ngưỡng cho `night`, `rainy`, `foggy`, `snowy`; nới lỏng cho `daytime + clear`). |
| **`category` (10 lớp)** | Chia 2 nhóm trọng số rủi ro: **Safety-Critical** (`pedestrian`, `rider`, `bicycle`, `motorcycle`, `traffic light`, `traffic sign`) vs **Standard** (`car`, `truck`, `bus`, `train`). |
| **`occluded` & `truncated` + `box2d` size** | Dùng để phân tích sâu trong **Benchmark Dashboard**: chứng minh các lỗi mà model hay bị *Overconfident* hoặc *Miss Detection* tập trung ở vật thể bị che khuất (`occluded = true`) và vật thể nhỏ ở xa. |
| **`traffic light` + `trafficLightColor`** | Lớp cực nhỏ (~10–25 px), dễ bị model dự đoán confidence thấp hoặc bỏ sót vào ban đêm — nguồn case mẫu rất thuyết phục khi demo **Review Queue**. |
