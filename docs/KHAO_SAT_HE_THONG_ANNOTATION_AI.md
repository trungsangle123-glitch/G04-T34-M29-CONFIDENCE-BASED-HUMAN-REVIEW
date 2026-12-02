# Khảo sát hệ thống hỗ trợ gán nhãn AI và kiểm duyệt theo rủi ro

> **Đề tài:** G04-T34 — M29: Confidence-Based Human Review  
> **Phạm vi:** Gán nhãn có hỗ trợ AI, kiểm duyệt dựa trên độ tin cậy, phát hiện lỗi vật thể và ưu tiên lát cắt hiếm  
> **Ngày khảo sát:** 02/12/2026

## 1. Tóm tắt

Các hệ thống hiện có thường giải quyết riêng từng phần của quy trình:

- **Giao diện gán nhãn và sửa nhãn:** CVAT, AnyLabeling, Label Studio.
- **Chọn dữ liệu cần kiểm tra:** FiftyOne Active Learning Plugin và TALISMAN.
- **Tô màu theo bất định định vị trong lúc kiểm duyệt:** MUHA là ví dụ gần nhất, nhưng là công cụ nghiên cứu chứ không phải nền tảng tổng quát.

Chưa tìm thấy một repository công khai duy nhất tích hợp sẵn cả hàng đợi theo rủi ro, săn vật thể bỏ sót, ưu tiên lát cắt hiếm và tô bất định riêng từng cạnh. Vì vậy, hướng phù hợp với M29 là tiếp tục dùng **CVAT làm nơi reviewer sửa nhãn**, còn bộ chấm điểm và hàng đợi M29 là mô-đun riêng.

## 2. Các repository tiêu biểu

| Hệ thống | Nhóm / người thực hiện | Cấu trúc và mô-đun chính | Luồng xử lý | Liên quan đến M29 |
|---|---|---|---|---|
| [**MUHA**](https://github.com/mos-ks/MUHA) | Nhóm nghiên cứu tại Karlsruhe Institute of Technology (KIT): Moussa Kassem Sbeyti, Joshua Holstein, Philipp Spitzer, Nadja Klein, Gerhard Satzger. | `label.py` — giao diện Streamlit; `data/` — ảnh, nhãn gốc, nhãn đã sửa và dự đoán; `analysis/` — mã phân tích; `docs/` — trang minh họa. | Nạp ảnh và dự đoán có độ bất định → reviewer sửa box → lưu nhãn và thời gian → đánh giá chất lượng so với nhãn chuẩn. | Gần nhất với review theo bất định. Nghiên cứu tô màu **cả box** theo bất định gộp từ bốn tọa độ; chưa chứng minh hiệu quả của việc tô riêng từng cạnh. Bài báo được ghi là đang phản biện trong repository. |
| [**CVAT**](https://github.com/cvat-ai/cvat) | Nhóm kỹ thuật CVAT và cộng đồng mã nguồn mở. | `cvat-ui/` — giao diện; `cvat/` — ứng dụng máy chủ; `cvat-core/`, `cvat-sdk/` — logic và tích hợp; `serverless/`, `ai-models/` — mô hình và dịch vụ gán nhãn tự động; `tests/` — kiểm thử. | Tạo dự án/tác vụ → nạp ảnh hoặc dự đoán → chạy mô hình tự động → reviewer chỉnh sửa → kiểm tra chất lượng → xuất nhãn. | Phù hợp làm giao diện chỉnh sửa, phân công và QA. Có tích hợp mô hình; **xếp hàng theo `POTENTIAL_FN`, `R_slice` hoặc bất định từng cạnh cần tự xây thêm**. |
| [**AnyLabeling**](https://github.com/vietanhdev/anylabeling) | Viet-Anh Nguyen và cộng đồng đóng góp. | `anylabeling/` — ứng dụng; `docs/` — tài liệu; `scripts/` — công cụ; `tests/` — kiểm thử. Ứng dụng máy tính dùng PyQt, hỗ trợ mô hình YOLO và Segment Anything. | Mở ảnh → chạy mô hình cục bộ → reviewer chỉnh box/vùng → lưu nhãn. | Ví dụ gọn về ứng dụng gán nhãn chạy cục bộ và tích hợp nhiều mô hình. Trọng tâm là đề xuất nhãn và thao tác chỉnh sửa, không phải hàng đợi kiểm duyệt theo lỗi. |
| [**Label Studio ML Backend**](https://github.com/HumanSignal/label-studio-ml-backend) | HumanSignal và cộng đồng đóng góp. | `label_studio_ml/` — thư viện nền; `label_studio_ml/examples/` — ví dụ YOLO, MMDetection và các mô hình khác; `tests/` — kiểm thử. Backend mẫu thường có `model.py`, tệp chạy dịch vụ và cấu hình phụ thuộc. | Label Studio gửi tác vụ đến dịch vụ mô hình → mô hình trả kết quả theo định dạng chung → reviewer xác nhận/chỉnh sửa → có thể dùng `fit` hoặc sự kiện để cập nhật mô hình. | Tham khảo tốt để tách giao diện khỏi dịch vụ dự đoán và để trả kết quả từ mô hình. Luật xếp hàng theo rủi ro cần viết riêng. |
| [**FiftyOne Active Learning Plugin**](https://github.com/jacobmarks/active-learning-plugin) | Jacob Marks; tích hợp với nền tảng FiftyOne của Voxel51. | Plugin nhỏ gồm `active_learning.py`, `fiftyone.yml` và tài liệu. FiftyOne chính có các phần `fiftyone/`, `app/`, `plugins/`, `docs/`, `tests/`. | Tạo dự đoán/đặc trưng → tạo bộ chọn chủ động → lấy lô ảnh cần gán nhãn → reviewer sửa → cập nhật bộ chọn. | Tham khảo cách kết nối điểm ưu tiên với quy trình chọn ảnh. Plugin mẫu không chuyên cho FN hoặc bất định từng cạnh; có thể dùng FiftyOne để khám phá và lọc tập dữ liệu. |
| [**TALISMAN**](https://github.com/surajkothawade/talisman) | Suraj Kothawade, Saikat Ghosh, Yu Xiang, Rishabh Iyer (UT Dallas) và Sumit Shekhar (Adobe Research). | `talisman/strategies/` — chiến lược chọn ảnh; `mmdet/` — tích hợp MMDetection; `configs/` — cấu hình; `bdd_helper/`, `tools/`, `tests/` — hỗ trợ dữ liệu, công cụ và kiểm thử. | Chọn một số ví dụ hiếm làm tập truy vấn → tính độ tương tự đặc trưng vùng vật thể với ảnh chưa gán nhãn → chọn tập ảnh liên quan và đa dạng → gán nhãn, huấn luyện lại. | Nguồn tham khảo cho lát cắt hiếm như người đi bộ ban đêm hoặc trong mưa. Đây là quy trình học chủ động nghiên cứu, phức tạp hơn mức cần thiết cho MVP 600 ảnh. |
| [**Cleanlab Object Detection / ObjectLab**](https://github.com/cleanlab/cleanlab) | Nhóm Cleanlab: Ulyana Tkachenko, Aditya Thyagarajan và Jonas Mueller. | `cleanlab/object_detection/rank.py` — chấm điểm chất lượng ảnh; `filter.py` — tìm ảnh có vấn đề; `summary.py` — trực quan hóa; có hướng dẫn object detection trong `docs/`. | Nhận nhãn và dự đoán detector ngoài mẫu → chấm điểm các lỗi có thể có gồm overlooked, badly located, swapped → xếp ảnh cần review → trực quan hóa nhãn và dự đoán. | **Đối chiếu trực tiếp nhất cho `POTENTIAL_FN` và lỗi lệch box.** ObjectLab có nhánh phát hiện vật thể bị bỏ sót, nhưng không phải giao diện review hay thuật toán riêng cho lát cắt hiếm. Dùng dự đoán ngoài mẫu để giảm ảnh hưởng của việc model đã học thuộc ảnh. |
| [**netcal / calibration-framework**](https://github.com/EFS-OpenSource/calibration-framework) | Fabian Küppers, Jan Kronenberger, Amirhossein Shantia và Anselm Haselhoff; EFS Open Source. | `netcal/binning/`, `netcal/scaling/` — hiệu chuẩn; `netcal/metrics/` — ECE/D-ECE; `netcal/presentation/` — biểu đồ; `examples/` — ví dụ. | Nhận confidence, nhãn đúng/sai và thông tin box như vị trí/kích thước → fit phương pháp hiệu chuẩn → đo D-ECE và trực quan hóa mức lệch. | Hữu ích để hiệu chuẩn confidence có xét vị trí/kích thước box. **Không phải model ước lượng localization uncertainty riêng từng cạnh**; có thể dùng bổ trợ cho `U_loc` hoặc confidence score. |

## 3. Skeleton kiến trúc tham khảo

Các hệ thống trên gợi ý có thể chia ứng dụng kiểm duyệt thành các phần sau:

```text
Nguồn ảnh + nhãn nháp + thông tin lớp/thời tiết/thời điểm
                         │
                         ▼
               Bộ đọc và chuẩn hóa dữ liệu
                         │
                         ▼
           Bộ tính điểm rủi ro và lý do cảnh báo
       ┌─────────────────┼──────────────────┐
       │                 │                  │
   Bất định box      Ứng viên FN       Lát cắt hiếm
       └─────────────────┼──────────────────┘
                         ▼
                  Hàng đợi kiểm duyệt
                         │
                         ▼
              CVAT / giao diện reviewer
                         │
                         ▼
        Lưu sửa đổi, thời gian và kết quả kiểm tra
                         │
                         ▼
         Đối chiếu GT / đánh giá / cập nhật mô hình
```

Skeleton thư mục khả thi cho mô-đun M29:

```text
source-tool/
├── configs/          # Ngưỡng, trọng số và đường dẫn dữ liệu
├── data_io/          # Đọc ảnh, nhãn, dự đoán và metadata
├── inference/        # Chạy detector và lưu kết quả
├── scoring/          # U_loc, POTENTIAL_FN, R_slice, luật hình học
├── queue/            # Gom điểm theo ảnh, xếp hạng, giới hạn ngân sách
├── integrations/     # Trao đổi dữ liệu/API với CVAT
├── audit/            # Ghi log review, lấy mẫu QA, so sánh với GT
└── tests/             # Kiểm thử điểm số, xếp hàng và dữ liệu đầu ra
```

## 4. Luồng xử lý nên áp dụng cho M29

1. Chạy detector cố định trên ảnh và lưu dự đoán, điểm tin cậy, mã ảnh; lưu thêm ứng viên trước NMS nếu dùng để tìm FN.
2. Tính tín hiệu rủi ro ở mức box; sau đó gom thành điểm và lý do ưu tiên ở mức ảnh.
3. Chia ảnh thành nhóm tự động cho qua và nhóm cần reviewer; lấy mẫu kiểm tra ngẫu nhiên trong nhóm cho qua để ước lượng lỗi bị lọt.
4. Chuyển ảnh cần review sang CVAT kèm `sample_id`, nhãn nháp và lý do cảnh báo.
5. Reviewer sửa nhãn; lưu kết quả và thời gian để đánh giá hiệu quả từng tín hiệu.
6. Đối chiếu với GT hoặc tập đã được người xác minh; so với chọn ngẫu nhiên và các đường cơ sở confidence.

## 5. Nhận xét và khuyến nghị

- **Giao diện:** giữ CVAT làm nơi sửa nhãn vì nhóm đã có quy trình và 600 ảnh mẫu trên đó.
- **Bộ chấm điểm:** phát triển trong Python như dịch vụ độc lập; trước hết triển khai các tín hiệu dễ đo và có lý do giải thích được.
- **`POTENTIAL_FN`:** dùng như cờ để reviewer kiểm tra, không tự động thêm box. Cần đo tỷ lệ cờ dẫn đến FN thật trên tập đã xác minh.
- **`R_slice`:** bắt đầu bằng lớp và thuộc tính ảnh có sẵn; giới hạn tỷ lệ ảnh hiếm trong hàng đợi để không làm queue mất cân bằng.
- **`U_loc`:** có thể tham khảo cách trình bày của MUHA. Cần phân biệt bất định cấp box với bất định riêng từng cạnh; phần tô từng cạnh cần được đánh giá riêng.
- **MVP:** chưa cần triển khai toàn bộ TALISMAN. Trước tiên so sánh hàng đợi M29 với chọn ngẫu nhiên trên cùng ngân sách review.

### Đối chiếu với tài liệu tham khảo thuật toán 7 và 8

- **Thuật toán 7 — `U_loc`:** bài MUHA (Sbeyti và cộng sự, 2026) dùng bất định hồi quy theo bốn tọa độ, hiệu chuẩn và chuẩn hóa theo kích thước box. Tuy nhiên, giao diện trong nghiên cứu gộp bốn giá trị thành **một màu cho cả box**; tô màu riêng từng cạnh được nêu như hướng phát triển, chưa phải kết quả đã kiểm chứng. Bài Küppers và cộng sự (2020) cùng `netcal` hiệu chuẩn confidence theo vị trí/kích thước box, nhưng không dự đoán bất định từng cạnh.
- **`POTENTIAL_FN`:** ObjectLab là baseline phù hợp để đối chiếu vì chấm điểm riêng lỗi `overlooked` (vật thể bị thiếu), `badly located` (box lệch) và `swapped` (sai lớp). Cần dùng dự đoán ngoài mẫu; một dự đoán confidence cao chưa đủ để kết luận chắc chắn có FN.
- **PAL:** PAL (CVPR 2026) kết hợp số lượng box pre-NMS và confidence để ước lượng bất định TP/FP; thêm điểm ảnh, đa dạng và class budgeting để chọn batch. Đây là phương pháp active learning để chọn ảnh cần gán nhãn, **không phải bộ phát hiện FN chuyên dụng**. Trang bài báo CVPR được kiểm tra không dẫn tới repository mã nguồn.
- **`R_slice`:** TALISMAN dùng query set gồm vài ví dụ đại diện rare slice rồi chọn ảnh có vùng đối tượng tương tự và đa dạng. Với BDD100K, nhãn metadata về weather, scene và time-of-day có thể dùng để tạo `R_slice` đơn giản trước khi cân nhắc triển khai TALISMAN đầy đủ.

## 6. Nguồn tham khảo

### Repository

- [CVAT](https://github.com/cvat-ai/cvat)
- [AnyLabeling](https://github.com/vietanhdev/anylabeling)
- [Label Studio ML Backend](https://github.com/HumanSignal/label-studio-ml-backend)
- [FiftyOne](https://github.com/voxel51/fiftyone)
- [FiftyOne Active Learning Plugin](https://github.com/jacobmarks/active-learning-plugin)
- [TALISMAN](https://github.com/surajkothawade/talisman)
- [MUHA](https://github.com/mos-ks/MUHA)
- [Cleanlab](https://github.com/cleanlab/cleanlab) — triển khai ObjectLab cho object detection.
- [netcal / calibration-framework](https://github.com/EFS-OpenSource/calibration-framework) — hiệu chuẩn confidence và uncertainty.

### Bài nghiên cứu

- Sbeyti và cộng sự, [*From Model Uncertainty to Human Attention: Localization-Aware Visual Cues for Scalable Annotation Review*](https://arxiv.org/abs/2605.12303), 2026.
- Küppers và cộng sự, [*Multivariate Confidence Calibration for Object Detection*](https://arxiv.org/abs/2004.13546), CVPR Workshops 2020.
- Sharma và cộng sự, [*Portable Active Learning for Object Detection*](https://arxiv.org/abs/2605.10349), CVPR 2026.
- Tkachenko, Thyagarajan và Mueller, [*ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data*](https://arxiv.org/abs/2309.00832), ICML Data-Centric ML Workshop 2023.
- Kothawade và cộng sự, [*TALISMAN: Targeted Active Learning for Object Detection with Rare Classes and Slices using Submodular Mutual Information*](https://arxiv.org/abs/2112.00166), ECCV 2022.
- Yu và cộng sự, [*BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*](https://arxiv.org/abs/1805.04687), CVPR 2020.
