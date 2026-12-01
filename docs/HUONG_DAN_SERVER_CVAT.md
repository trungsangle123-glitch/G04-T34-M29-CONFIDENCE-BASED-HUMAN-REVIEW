# G04-T34 — Hướng dẫn Server, Tài nguyên 100K & CVAT

> **Server GCP:** `34.132.146.179` (`instance-20261201-035308`, zone `us-central1-b`)  
> **Web CVAT:** http://34.132.146.179:8080  
> **Cập nhật:** 01/12/2026

**Tóm tắt nhanh:** Toàn bộ **100.000 ảnh BDD100K**, nhãn JSON và **7 model YOLO26** đã nằm sẵn trên server. Trên CVAT đã tạo sẵn Project cùng **6 Task mẫu (600 ảnh)** phân theo từng trường hợp để 5 thành viên đăng nhập thao tác ngay không cần cài đặt gì.

---

## 1. Tài khoản CVAT & Cách vào làm việc ngay

Cả 5 thành viên mở trình duyệt truy cập địa chỉ **http://34.132.146.179:8080** và đăng nhập theo username riêng dưới đây *(mật khẩu được gửi riêng trong nhóm chat / Google Docs nội bộ để đảm bảo bảo mật)*:
- **Tiến (`tien_120`)** là **Chủ Project**: thấy toàn bộ 6 Task và có quyền phân/đổi việc theo mã ID.
- **4 thành viên còn lại** sau khi đăng nhập bấm vào tab **Tasks** hoặc **Jobs** trên thanh menu trên cùng để mở ngay phần việc được giao.

| Thành viên | Username (Mã ID) | Mật khẩu | Task đang được giao sẵn |
| :--- | :--- | :--- | :--- |
| **Tiến (Chủ Project)** | `tien_120` | *Xem tin nhắn nhóm / Docs nội bộ* | Task 1 (Ban ngày trời quang) & Task 6 (Lớp hiếm) |
| **Trân** | `tran_077` | *Xem tin nhắn nhóm / Docs nội bộ* | Task 2 (Ban đêm - Night) |
| **Trinh** | `trinh_164` | *Xem tin nhắn nhóm / Docs nội bộ* | Task 3 (Trời mưa - Ngày & Đêm) |
| **Sang** | `sang_125` | *Xem tin nhắn nhóm / Docs nội bộ* | Task 4 (Sương mù & Tuyết) |
| **Đăng** | `dang_129` | *Xem tin nhắn nhóm / Docs nội bộ* | Task 5 (Chạng vạng / Mây mù) |

- **Phím tắt thao tác trong Job CVAT:** `F` / `D` chuyển ảnh tiến–lùi; `N` vẽ khung/mask mới; kéo góc/cạnh để chỉnh lại box lệch; `Delete` xóa box thừa; `Ctrl + S` lưu thường xuyên.
- **Cách Tiến (`tien_120`) phân hoặc đổi Task theo mã ID:** Mở Project `G04-T34 | M29 BDD100K Cases` → mở Task hoặc từng Job bên trong → bấm ô **Assignee** → gõ trực tiếp mã ID (`077`, `164`, `125`, `129`, `120`) để giao việc.

---

## 2. Vì sao CVAT chỉ đưa 600 ảnh mẫu mà không up cả 100.000 ảnh?

Toàn bộ 100.000 ảnh BDD100K đã có đủ trên ổ cứng server, nhưng trên giao diện CVAT nhóm chỉ tạo 6 Task × 100 ảnh = **600 ảnh** (mỗi Task tách 2 Job × 50 ảnh) vì **3 lý do bắt buộc**:

1. **Tránh nặng server và chạm ngưỡng đầy ổ cứng CVAT:** Khi tạo Task, CVAT không chỉ trỏ link mà còn nén và nhân bản ảnh thành file chunks & cache riêng trong Docker (`cvat_data`). Đẩy cả 100.000 ảnh vào CVAT trên server CPU 4 nhân sẽ chạy rất lâu, phình thêm hàng chục GB (dễ chạm mức **90% ổ đĩa** khiến CVAT tự chặn thao tác) và làm trình duyệt bị lag.
2. **Đúng quy trình đề tài M29 (*Lọc trước — Đưa lên CVAT sau*):** Mục tiêu của M29 là không bắt con người xem cả 100.000 ảnh. Kho ảnh 100K dùng để code Python + YOLO26 + thuật toán lọc chạy qua trước, rồi chỉ đẩy các ca nghi sai hoặc tập Pilot (`500–1.000` ảnh) vào CVAT cho người sửa.
3. **Tập 100K đã có sẵn nhãn JSON để chấm bằng code:** `70.000` ảnh `train` và `10.000` ảnh `val` đã có sẵn nhãn chuẩn JSON trên server cho bước chạy Offline Benchmark (`M4`); 600 ảnh mẫu hiện có trên CVAT đã phủ đủ các tình huống khó (sáng, tối, mưa, sương mù, tuyết, lớp hiếm) để cả nhóm làm quen mượt ngay.

---

## 3. Cách liên kết Server lấy tài nguyên 100K ảnh & Model YOLO26 (Khi cần code)

Khi các thành viên kỹ thuật cần truy cập kho 100.000 ảnh, nhãn JSON, hoặc 7 model YOLO26 để chạy inference và xây Web lọc MVP, dùng đúng các đường dẫn sẵn có trên server `34.132.146.179`:

| Tài nguyên trên Server | Đường dẫn chính xác | Chi tiết sẵn có |
| :--- | :--- | :--- |
| **Ảnh Full 100K** | `/home/pc/data/bdd100k/images/100k/{train,val,test}` | 70.000 train / 10.000 val / 20.000 test (`.jpg`) |
| **Nhãn JSON gốc (GT)** | `/home/pc/data/bdd100k/labels/100k/{train,val,test}` | 70.000 train / 10.000 val JSON + metadata thời tiết |
| **Segmentation Maps** | `/home/pc/data/bdd100k/seg_maps/` | 16.000 ảnh mask PNG & `color_labels/` |
| **6 thư mục mẫu CVAT** | `/home/pc/data/bdd100k/cvat_cases/` | 600 ảnh chia sẵn theo 6 trường hợp |
| **7 Model YOLO26** | `/home/pc/models/yolo26/` | 5 bản mask (`yolo26n/s/m/l/x-seg.pt`) + `yolo26n/s.pt` |
| **Môi trường Python** | `/home/pc/venv/bin/python` | Cài sẵn `ultralytics 8.4.224`, PyTorch, OpenCV |

### Các bước kết nối cho thành viên code
1. **Cấp quyền SSH:** Thành viên chạy `ssh-keygen -t ed25519` trên máy cá nhân, gửi dòng public key trong `~/.ssh/id_ed25519.pub` cho Tiến dán vào **GCP Console → VM `instance-20261201-035308` → Edit → SSH Keys → Save** *(tránh dán tay trực tiếp vào file trên VM vì GCP tự đồng bộ lại theo metadata)*.
2. **Code trực tiếp qua VS Code (Khuyên dùng):** Cài extension **Remote - SSH** trong VS Code → kết nối `pc@34.132.146.179` → mở thư mục `/home/pc/` để chạy model YOLO26 trên bộ 100K ảnh trực tiếp trên server.
3. **Lấy thêm ảnh từ kho 100K vào CVAT hoặc tải về máy:**
   - **Trên CVAT:** Tạo Task mới → tab **Connected file share** → chọn thư mục con cần dùng trong `bdd100k/images/100k/` (không nên chọn hết 10.000–70.000 ảnh vào 1 Task).
   - **Tải về máy cá nhân (chỉ nên tải tập con/JSON):** Dùng VS Code chuột phải → *Download...*, hoặc chạy:
     ```bash
     scp -r pc@34.132.146.179:/home/pc/data/bdd100k/sample_2k/val ./
     ```

> **Lưu ý bảo mật:** Không đẩy mật khẩu tài khoản CVAT hoặc SSH private key lên GitHub repository công khai. Mỗi thành viên nên đổi mật khẩu sau lần đăng nhập đầu tiên.
