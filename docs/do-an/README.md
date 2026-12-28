# Sakai Studio • Báo cáo đồ án tốt nghiệp

**Tên đề tài đề xuất**  
Xây dựng ứng dụng hỗ trợ Việt hóa video với quy trình hiệu đính phụ đề và chuyển dữ liệu sang lồng tiếng

**Hướng chuyên môn** Công nghệ phần mềm, hệ thống đa phương tiện  ·  **Trạng thái** Bản thảo kỹ thuật có thực nghiệm ban đầu

## Tóm tắt

Người Việt hóa video thường phải chuyển qua lại giữa công cụ nhận diện, bảng dịch, phần mềm phát video và công cụ tổng hợp giọng. Điểm dễ sai là liên kết nhầm video, ghi đè phụ đề đã sửa hoặc xuất thiếu câu sau khi lọc. Đề tài xây dựng một quy trình trên desktop, trong đó người biên tập giữ quyền duyệt từng câu và chuyển toàn bộ bản dịch sang bước tiếp theo. Hệ thống dùng Python, PySide6 và QFluentWidgets, tích hợp các bộ xử lý hình ảnh, âm thanh và ngôn ngữ có sẵn.

Thử nghiệm ban đầu tập trung vào thao tác hiệu đính. Trên bảng tổng hợp 5.000 câu, thay đổi cách cập nhật bộ lọc làm trung vị thời gian xử lý đồng bộ một lần sửa giảm từ 3,0554 xuống 0,0092 ms. Đây là phép đo mức sự kiện. Đánh giá chất lượng nhận diện, độ tự nhiên của giọng và thời gian làm việc của người dùng cần thí nghiệm riêng.

## Hồ sơ kỹ thuật

1. [Đặc tả phần mềm](01-dac-ta.md) gồm phạm vi, 12 yêu cầu chức năng, 5 tiêu chí phi chức năng, quy tắc dữ liệu và sơ đồ lớp.
2. [Mười ca sử dụng](02-use-cases.md) gồm tác nhân, luồng chính, ngoại lệ và kết quả.
3. [Thiết kế và thực nghiệm](03-thiet-ke-va-thuc-nghiem.md) gồm kiến trúc, sơ đồ trình tự, thuật toán, phương pháp đo và [số liệu CSV](ket-qua.csv).
4. [Kiểm thử và bảo vệ](04-kiem-thu-va-bao-ve.md) gồm truy vết, dữ liệu mẫu, bằng chứng, giới hạn và kịch bản demo.

## 1. Bài toán và câu hỏi nghiên cứu

Một tệp phụ đề có thể gồm hàng nghìn câu. Khi chỉ xem các câu chưa dịch, người dùng cần biết một câu vừa sửa đã được lưu trong phiên hay đã bị loại khỏi dữ liệu. Khi chuyển sang lồng tiếng, họ cần cả những câu đang ẩn cùng đúng tệp nguồn.

Đồ án khảo sát hai câu hỏi. Có thể tách trạng thái hiển thị khỏi dữ liệu xuất để không mất câu khi lọc hay không? Có thể giảm số hàng cần kiểm tra khi người dùng chỉ sửa một câu mà vẫn giữ đúng các bộ đếm hay không? Câu hỏi bổ sung dành cho thử nghiệm người dùng là người biên tập có hoàn thành công việc nhanh và ít nhầm hơn khi được chuyển nguồn ngay trong ứng dụng hay không.

## 2. Lựa chọn thiết kế

| Phương án | Lợi ích | Đánh đổi |
|---|---|---|
| Trao đổi tệp thủ công giữa các công cụ | Từng công cụ độc lập, dễ thay thế | Người dùng phải kiểm tra tên tệp, phiên bản và video đi kèm |
| Tự động toàn bộ | Ít thao tác khi nguồn đồng nhất | Sai sót ở bước nhận diện có thể lan sang dịch và lồng tiếng |
| Tự động có điểm duyệt | Cho sửa câu, bảo toàn liên kết nguồn và chọn lúc chuyển bước | Phải quản lý trạng thái bận, hủy, bộ lọc và dữ liệu chưa lưu |

Sakai Studio chọn phương án thứ ba cho luồng chính. Giao diện dựng có vùng xem, bảng thuộc tính và timeline. Các tác vụ ít dùng nằm trong menu. Khi hiệu đính, bảng và tìm kiếm được ưu tiên vì người dùng cần đọc hai ngôn ngữ cùng lúc. Ảnh minh họa lấy từ bản chạy thử với dữ liệu tổng hợp.

![Màn hình dựng với vùng xử lý từ khung 37 đến 130](anh/sakai-workbench-editor.png)

*Hình 1. Vùng hình quyết định nơi xử lý, khoảng A–B giới hạn thời gian xử lý.*

![Bảng phụ đề và thanh lọc](anh/source-translation.png)

*Hình 2. Tệp thử hai câu trong trang dịch trước khi hiệu đính.*

![Trạng thái không có kết quả ở 960×600](anh/source-filter-small.png)

*Hình 3. Khi truy vấn không khớp, người dùng có thể bỏ bộ lọc ngay tại vùng kết quả.*

![Dữ liệu phụ đề sau khi bàn giao](anh/source-subtitles-small.png)

*Hình 4. Hai câu trong bước Phụ đề của màn hình Lồng tiếng.*

## 3. Đóng góp cần chứng minh

| Phần | Cách trình bày trong đồ án | Bằng chứng cần giữ |
|---|---|---|
| Ứng dụng và thư viện có trước | Mô tả phiên bản nền, tác giả và phạm vi tái sử dụng | Lịch sử Git, tệp giấy phép và phiên bản thư viện, mô hình |
| Tích hợp luồng biên tập | Giải thích liên kết nguồn, bộ lọc, trạng thái bận và bàn giao | Sơ đồ trình tự, mã thay đổi và ca thử âm tính |
| Cập nhật cục bộ | Phân tích quy tắc cập nhật và điều kiện phải tính lại | Mã trước và sau, script, số đo, kiểm thử tính đúng |
| Công cụ AI hỗ trợ phát triển | Ghi rõ phần do công cụ hỗ trợ viết, cách kiểm tra và phần sinh viên trực tiếp thực hiện | Nhật ký phát triển, bản sửa và khả năng giải thích trực tiếp |

Mốc Git baaad0d đã có nhiều chức năng xử lý. Cần đối chiếu với lịch sử thực tế để xác định phần do sinh viên thực hiện. Không nhận toàn bộ ứng dụng nền hay các mô hình tích hợp là kết quả tự phát triển. Ba skill cài trong dự án hỗ trợ quy trình phát triển, không phải mô hình AI chạy trong sản phẩm.

## 4. Kết luận

Đề tài phù hợp hướng kỹ nghệ phần mềm nếu lấy khả năng hiệu đính, bảo toàn dữ liệu và kiểm chứng hiệu năng làm trọng tâm. Phần giao diện và phép đo hiện có đủ để trình diễn nguyên mẫu. Trước khi nộp cần bổ sung mẫu trình bày của trường, thông tin sinh viên và giảng viên, khảo sát tài liệu có trích dẫn theo quy định, phân định đóng góp, thử nghiệm trên tập nguồn có quyền sử dụng và tổng hợp kết quả người dùng. Nếu đăng ký theo hướng nghiên cứu AI cần thêm đối chứng chất lượng mô hình trên dữ liệu gán nhãn.

## Tài liệu kỹ thuật nội bộ

- [README ứng dụng](../../README.md) và [rà soát kiến trúc](../ra-soat-sakai-studio.md).
- [Điều hướng](../../src/desktop/main.py), [timeline](../../src/desktop/ui/component/timeline.py) và [trang dịch](../../src/desktop/ui/translation_interface.py).
- [Lồng tiếng](../../src/desktop/ui/omnivoice_interface.py), [xử lý tự động](../../src/desktop/ui/auto_pipeline_interface.py) và [cấu hình thư viện](../../requirements.txt).
- [Kiểm thử chuyển tệp](../../test/test_translation_file_switch.py) và [kiểm thử bàn giao](../../test/test_media_handoff.py).
