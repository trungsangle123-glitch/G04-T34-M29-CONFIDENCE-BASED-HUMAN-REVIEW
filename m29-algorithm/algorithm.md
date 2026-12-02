# Thuật toán Confidence-Based Human Review

Tài liệu triển khai và benchmark nằm ở README.md, source trong src/m29_algorithm/, cấu hình trong configs/experiment.yaml, còn kết quả thực nghiệm được tạo trong thư mục outputs/ trên VM.

## Pipeline

1. YOLO26s pretrained COCO chạy một lần với imgsz=1280, NMS IoU 0.70, candidate floor 0.001 và max_det=3000.
2. Lưu tất cả candidate để phân tích; chỉ confidence từ 0.25 trở lên tạo pre-label chính thức. Các phương pháp review dùng cùng tập pre-label.
3. Chia 400 ảnh calibration, 100 validation và 600 CVAT cases test. Giữ source-video prefix ở duy nhất một partition.
4. Ghép prediction với GT một-một theo class và IoU ≥ 0.70. Mỗi prediction sai nhận tối đa một loại lỗi chính: FP, wrong class hoặc localization; GT chưa ghép thành FN.
5. Fit global, class-wise và condition-wise binary Temperature Scaling bằng NLL trên calibration. Chọn threshold trên validation, chấm test một lần.
6. Xuất priority queue, auto-approve, audit ngẫu nhiên 5%, calibration metrics, slice metrics và biểu đồ.

Phân tích độ nhạy bổ sung giữ nguyên queue/policy đã chọn ở IoU 0.70, rồi tính lại metric test tại IoU 0.50 và 0.75; không chọn lại threshold từ test.

## Công thức

Với confidence c, logit suy ra từ score là z = log(c/(1-c)). Temperature Scaling áp dụng c_cal = sigmoid(z/T), trong đó T được fit tối ưu NLL trên calibration. Với T dương, phép biến đổi đồng biến với c, nên Global TS không thể đổi thứ tự Raw Confidence. Benchmark kiểm tra cùng thứ tự Top-K bằng tie-break theo image ID.

Risk ở mức box là 1 - confidence; risk ảnh là risk lớn nhất trong các pre-label box. Ảnh không có pre-label luôn được giữ lại với tag NO_DETECTION. FN vẫn được tính khi đánh giá nhưng không có confidence để đưa trực tiếp vào quá trình fit T.

## Ánh xạ class

| COCO YOLO26s | BDD100K | Ghi chú |
|---|---|---|
| person | person | BDD có nhãn riêng rider; model không phân biệt rider |
| bicycle | bike | Tên lớp BDD thực tế là bike |
| motorcycle | motor | Tên lớp BDD thực tế là motor |
| car, truck, bus, train, traffic light | cùng tên | Ánh xạ trực tiếp |
| stop sign | traffic sign | Ánh xạ một phần; BDD traffic sign rộng hơn stop sign |

BDD rider được giữ trong GT để tính wrong-class/FN. Lane/area annotations nằm ngoài phạm vi object bbox và được đếm riêng. Các T class-wise không đủ cả prediction đúng lẫn sai sẽ fallback về global T.

## Tài nguyên và giới hạn

VM cung cấp 10.000 ảnh/JSON validation, 600 ảnh CVAT đã có GT và model /home/pc/models/yolo26/yolo26s.pt. VM không có CUDA khả dụng, inference chạy CPU. YOLO API chỉ trả confidence sau NMS; derived_logit là logit tính từ confidence, không phải model logit gốc.

Không có nhãn thời gian thao tác CVAT nên báo cáo không suy ra Review Time Reduction. Không dùng GT test để fit T hay chọn threshold. Khi không có threshold validation đạt Error Recall ≥90%, báo cáo giữ nguyên đánh đổi thay vì tối ưu trên test.
