# Đề xuất guideline gán nhãn object detection BDD100K

**Trạng thái:** Bản nháp cá nhân để nhóm góp ý; chưa phải quy chuẩn chính thức.
**Phạm vi:** Box 2D cho 10 lớp road-object detection. Không bao gồm segmentation lane/drivable-area hoặc tracking ID.

> Tên lớp trong tài liệu này theo schema của JSON BDD100K đang dùng trong dự án. Tài liệu BDD100K có nơi ghi tên chuẩn là pedestrian / motorcycle / bicycle; dữ liệu hiện tại dùng person / motor / bike. Trước khi import/export CVAT cần giữ mapping thống nhất.

## 1. Quy tắc chung đề xuất

1. Gán một box cho mỗi đối tượng thuộc 10 lớp và nhìn thấy đủ bằng chứng để xác định lớp. Không gộp nhiều người/xe thành một box.
2. Dùng box chữ nhật sát đối tượng theo một quy tắc thống nhất. Bản nháp đề xuất box bao phần nhìn thấy, không ước lượng phần bị che khuất. Khi vật thể chạm mép ảnh, box dừng tại mép ảnh và đánh dấu truncated nếu schema hỗ trợ.
3. Box bị vật thể khác che một phần vẫn được gán nếu còn nhận dạng được; đánh dấu occluded nếu schema hỗ trợ.
4. Không tạo lớp thứ 11 cho đối tượng ngoài phạm vi. Ví dụ: lane, road area, pole, billboard, traffic cone không nằm trong 10 lớp detection này.
5. Khi không đủ bằng chứng để phân biệt lớp, không đoán. Dùng tag/attribute needs_review hoặc ghi comment theo quy trình CVAT của nhóm; không thay đổi tên lớp.
6. Các quy tắc bounding box, attribute và mapping cần giống nhau trên Calibration, Validation và Test để không tạo sai lệch trong matching và calibration.

## 2. Danh sách 10 lớp

| # | Category trong dữ liệu hiện tại | Tên thường dùng / alias | Hướng dẫn phân biệt |
|---:|---|---|---|
| 1 | person | pedestrian | Người đi bộ, đứng hoặc di chuyển bằng chân. Không dùng person cho người đang cưỡi xe đạp/xe máy. |
| 2 | rider | rider | Người đang cưỡi hoặc điều khiển xe đạp/xe máy. Chỉ box người; box xe được gán riêng lớp bike hoặc motor nếu nhìn thấy. |
| 3 | car | car | Xe chở người như sedan, hatchback, SUV. Với van/pickup khó phân loại, áp dụng quy tắc nhóm thống nhất ở mục 4. |
| 4 | truck | truck | Xe tải chở hàng. Không gán bus vào truck dù hình dáng/size gần giống. |
| 5 | bus | bus | Xe buýt chở khách, gồm school bus nếu nhận dạng được. |
| 6 | train | train | Đầu máy/toa tàu nhìn thấy trong ảnh; không gán đường ray thành train. Lớp hiếm, cần QA kỹ. |
| 7 | motor | motorcycle | Xe hai bánh có động cơ, gồm motorcycle/moped/scooter nếu schema của nhóm xác nhận cùng lớp. Rider đi kèm là instance riêng. |
| 8 | bike | bicycle | Xe đạp không động cơ nhìn thấy rõ. Rider đi kèm là instance riêng. |
| 9 | traffic light | traffic light | Cụm đèn giao thông; box thiết bị/đầu đèn, không box riêng bóng đèn và không bao gồm cột dài nếu không thuộc vật thể. Màu đèn là attribute nếu schema có. |
| 10 | traffic sign | traffic sign | Bảng/biển báo giao thông. Không nhầm với traffic light, billboard, biển quảng cáo hoặc phần chữ/vạch sơn trên mặt đường. |

### Các cặp lớp dễ nhầm

- **person ↔ rider:** đang đi bộ hoặc dắt xe thì person; đang ngồi/cưỡi và điều khiển xe thì rider. Nếu tư thế không rõ, đánh dấu needs_review.
- **rider ↔ bike/motor:** rider là người, bike/motor là phương tiện; khi cả hai đủ nhìn thấy, gán hai box riêng.
- **bike ↔ motor:** xe đạp bàn đạp là bike; phương tiện hai bánh có động cơ là motor. Xe điện/scooter không chắc taxonomy thì đưa QA.
- **car ↔ truck ↔ bus:** dựa vào dạng phương tiện/chức năng, không dựa riêng vào kích thước hoặc màu. Nhóm cần chốt trước ví dụ van, pickup, minibus.
- **traffic light ↔ traffic sign:** thiết bị phát tín hiệu đèn là traffic light; bảng cố định có ký hiệu/chữ là traffic sign. Không dùng trạng thái màu để đổi class.
- **train ↔ truck/bus:** chỉ gán train khi nhận biết được phương tiện đường sắt; container/xe kéo trên đường vẫn theo loại xe thực tế.

## 3. Quy tắc box và thuộc tính

| Tình huống | Cách làm đề xuất |
|---|---|
| Hai vật thể chồng lấn | Gán từng vật thể riêng; box có thể giao nhau. Không kéo một box bao cả cụm. |
| Vật thể bị che khuất | Gán nếu đủ bằng chứng nhận dạng; box theo quy tắc hiển thị đã được nhóm duyệt; ghi occluded nếu có attribute. |
| Vật thể bị cắt bởi biên ảnh | Gán nếu còn nhận dạng được; dừng box ở biên ảnh; ghi truncated nếu có attribute. |
| Vật thể xa/nhỏ | Không bỏ chỉ vì nhỏ nếu lớp còn nhận dạng được và vượt quy tắc kích thước tối thiểu đã thống nhất. Nếu không phân biệt được, đánh needs_review. |
| Nhiều người/xe sát nhau | Tạo instance riêng cho từng người/xe còn tách được. Không tạo group box. |
| Traffic light | Gán box cho cụm đèn nhìn thấy; ghi red/green/yellow/none chỉ khi attribute tồn tại và trạng thái quan sát được. |
| Đối tượng ngoài 10 lớp | Không gán vào lớp gần giống chỉ để “đủ nhãn”; dùng ignore/review workflow nếu task cần lưu trường hợp đó. |

## 4. Các trường hợp khó cần đưa vào QA

| Trường hợp | Rủi ro | Hướng xử lý đề xuất |
|---|---|---|
| Đêm, mưa, sương, chói đèn, motion blur | Class và box khó nhìn, dễ bỏ sót vật thể nhỏ | Phóng ảnh để kiểm tra; giữ nhãn nếu đủ bằng chứng; nếu không chắc thì gắn needs_review. Ưu tiên QA đèn giao thông và người/xe nhỏ. |
| Person dắt xe hoặc đứng cạnh xe | Dễ nhầm rider | Nếu đi bộ/dắt xe thì person; nếu đang cưỡi/điều khiển thì rider. Duyệt mẫu biên với nhóm. |
| Rider bị che, chỉ thấy một phần người/xe | Dễ gán person hoặc bỏ box | Tách quyết định người và phương tiện; dùng occluded khi phù hợp; không suy đoán phần khuất. |
| Van, pickup, minibus hoặc xe dịch vụ | Ranh giới car/truck/bus không rõ | Nhóm cần tạo bảng ví dụ chuẩn cho từng loại; đến khi chốt thì gắn needs_review thay vì tự quyết khác nhau giữa annotator. |
| Train/tram/xe công trình | Lớp hiếm hoặc không rõ taxonomy | Chỉ gán train khi đủ bằng chứng là phương tiện đường sắt thuộc taxonomy; trường hợp khác đưa lead xác nhận. |
| Traffic sign nhìn mặt sau, bị che, hoặc quá xa | Không đọc được loại biển, dễ nhầm billboard | Chỉ gán traffic sign khi hình dạng/vị trí cho thấy đây là biển giao thông; không cần đọc được chữ. Mặt sau không rõ thì QA. |
| Traffic light bị lóa hoặc chỉ thấy một bóng | Dễ suy đoán màu/trạng thái | Gán class nếu nhận ra thiết bị; không đoán màu. Dùng none/unknown theo schema nếu có. |
| Biển/đèn trong ảnh phản chiếu, poster, màn hình, quảng cáo | Có thể bị annotate như vật thể thật | Đề xuất chỉ gán vật thể vật lý trong cảnh; không gán ảnh phản chiếu/hình in, trừ khi nhóm xác nhận khác. |
| Đám đông hoặc nhiều xe gần nhau | Thiếu/nhân đôi instance | Annotate từng đối tượng nhận dạng riêng; kiểm tra box trùng và vật thể bị bỏ sót. |
| Vật thể chỉ có một phần rất nhỏ trong ảnh | GT phụ thuộc ngưỡng kích thước | Nhóm cần chốt quy tắc min-size/ignore trước khi gán hàng loạt; không tự đặt threshold giữa các annotator. |

## 5. Checklist reviewer

- Đúng một trong 10 class; person/rider và bike/motor đã phân biệt nhất quán.
- Mỗi instance có box riêng; không thiếu vật thể nhỏ/hiếm chỉ vì khó.
- Box theo cùng quy tắc hiển thị, không kéo sang vật thể kế bên.
- occluded / truncated / traffic-light color được điền đúng khi schema hỗ trợ.
- Không gán lane, drivable area, pole, billboard hoặc ảnh phản chiếu vào 10 class.
- Case chưa chắc có tag/comment needs_review để lead quyết định; không tự tạo category mới.
- Kiểm tra một lượt các lớp hiếm train, rider, bike, motor và các condition night/rain/fog.

## 6. Các quyết định nhóm cần chốt trước khi áp dụng

1. Box theo phần nhìn thấy hay theo toàn bộ phạm vi amodal; bản nháp này đề xuất phần nhìn thấy.
2. Mapping chính thức cho van, pickup, minibus, scooter điện và tram.
3. Khi nào dùng needs_review/ignore và ai có quyền chốt case.
4. Min-size rule, quy tắc vật thể quá xa và xử lý traffic sign nhìn mặt sau.
5. Attribute nào sẽ lưu trong CVAT và cách export sang JSON/benchmark.

Các điểm này cần được thống nhất bằng ví dụ có ảnh trước khi coi guideline là chuẩn. Khi đã chốt, nên áp dụng cùng một phiên bản cho toàn bộ người gán nhãn và các tập calibration/validation/test.

## Tham khảo

- [BDD100K label format: 10 lớp detection, thuộc tính occluded/truncated và trafficLightColor](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)
- [Yu et al., BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.pdf)
