# Kiểm thử, truy vết và kịch bản bảo vệ

## 1. Kết quả và phạm vi

Đã chạy ứng dụng Qt ở chế độ offscreen, duyệt tám trang ở 960×600 và màn hình rộng. Các luồng có dữ liệu được thử ở 960×600 và 1600×900. Video thử do script tạo dài 9 giây, 20 khung/giây, 640×360, định dạng MJPG trong AVI. Tệp SRT có hai câu tiếng Việt. Dữ liệu phân tích liên kết, vùng chữ và nội dung nhận diện được cấp sẵn. Kết quả này không xác nhận chất lượng đầu ra của mô hình hay tốc độ dịch vụ mạng.

| Yêu cầu | Dữ liệu và hành động | Bằng chứng | Phạm vi kết luận |
|---|---|---|---|
| FR01 | Chọn khung 37–130, phóng timeline, bật chế độ tập trung | Ảnh 1 và kịch bản Qt | Đúng khoảng range(36, 130). Kiểm thử đổi clip nằm trong test_removal_workspace.py |
| FR02 | Thử SRT trùng tên, mất video và đổi tác vụ | test_media_handoff.py | Kiểm tra đường dẫn, lỗi và bàn giao với phụ thuộc mô phỏng |
| FR03 | Mở tệp lỗi, tệp mới và UTF-16 | test_translation_file_switch.py | Giữ phiên cũ khi lỗi, khôi phục trạng thái khi hợp lệ |
| FR04–06 | Tìm “chào”, lùi và tiến, tìm “xxx”, bỏ lọc và sửa câu trống cuối | Ảnh 2–3, kịch bản Qt và hai test mới | Đi đúng hàng, hiện cách phục hồi và cập nhật bộ đếm |
| FR07 | Lỗi, dừng, tiếp tục, thử thay nguồn khi bận | test_translation_file_switch.py | Đánh giá trạng thái UI và dữ liệu, chưa đo bộ dịch trực tuyến |
| FR08 | Lưu đơn ngữ và song ngữ khi có câu ẩn | test_filtered_save_includes_hidden_edits_and_untranslated_rows | Có câu ẩn đã sửa và câu chưa dịch trong đầu ra mẫu |
| FR09 | Chuyển hai câu sang Nhân vật và Phụ đề | Ảnh 4, test_source_video_travels_to_dubbing_and_detaches_on_manual_load | Số câu và liên kết video, chưa sinh giọng |
| FR10 | Gửi lại cùng video vào Tự động | Kịch bản Qt | Hàng đợi vẫn chỉ có một tệp. Chưa xuất video hàng loạt |
| FR11 | Cấp kết quả phân tích giả lập cho liên kết thử | Kịch bản Qt và test_media_handoff.py | Kiểm tra nút tải và tệp cục bộ, chưa kiểm tra nền tảng bên ngoài |
| FR12 | Tìm “ngon ngu”, mở MMO rồi quay lại | Kịch bản Qt | Trở về đúng bước Phụ đề trong Lồng tiếng |

**Kiểm thử hồi quy.** Nhóm 37 ca gồm 15 ca chuyển và sửa phụ đề, 8 ca kéo thả và giao diện, 14 ca bàn giao. Lần gộp ban đầu gặp lỗi truy cập bộ nhớ khi thu gom rác trên Windows. Khi tách nhóm, lỗi xuất hiện sau ca tạo cửa sổ chính và đổi ngôn ngữ. Sau khi mô phỏng truy vấn trạng thái cửa sổ riêng cho Windows offscreen, cho Qt xử lý sự kiện và kiểm tra nhãn sau đổi ngôn ngữ, hai lượt chạy gộp liên tiếp đạt 37/37 (18,71 giây và 18,64 giây, mỗi lượt có 3 cảnh báo). Chưa xác định hoàn toàn nguyên nhân ở mã native. Không dùng kết quả này để kết luận toàn bộ CI hoặc bản đóng gói đã ổn định.

Từ thư mục dự án trong PowerShell có thể chạy lại nhóm kiểm thử sau.

~~~powershell
$env:SAKAI_TESTING = "1"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "$env:WINDIR\Fonts"
.\venv\Scripts\python.exe -m pytest -q test/test_translation_file_switch.py test/test_ui_drag_drop_and_features.py test/test_media_handoff.py
~~~

## 2. Demo bảo vệ trong 7 phút

| Thời gian | Thao tác | Điều cần chứng minh |
|---|---|---|
| 0–1 phút | Trình bày một trường hợp mất câu do hiểu nhầm bộ lọc | Bài toán có thể kiểm chứng được |
| 1–2 phút | Mở video mẫu, chọn A–B, hoàn tác rồi chuyển sang Trích xuất | Phân biệt vùng không gian, khoảng thời gian và video nguồn |
| 2–4 phút | Mở [SRT mẫu](mau.srt), dịch tay câu đầu thành “Hello”, bật Chỉ hiện câu trống, nhập “xxx”, bỏ lọc | Dữ liệu vẫn tồn tại khi bảng không có hàng |
| 4–5 phút | Bật lại bộ lọc câu trống, lưu SRT sang tên khác và mở bằng trình soạn thảo | Hai mốc thời gian còn nguyên. Câu đầu là “Hello”, câu sau là “Tạm biệt” |
| 5–6 phút | Bàn giao sang Lồng tiếng rồi mở bước Phụ đề | Có đủ hai câu dù chỉ hiện một khi chuyển |
| 6–7 phút | Trình bày CSV và giới hạn phép đo | Giải thích vì sao chỉ một hàng cần tính lại và khi nào vẫn phải quét toàn bộ |

## 3. Câu hỏi phản biện

**Nếu chỉ tích hợp các mô hình sẵn có thì đóng góp là gì?**  
Trình bày thiết kế trạng thái, cách bảo toàn quan hệ nguồn, xử lý lỗi giữa công cụ và thuật toán cập nhật cục bộ. Chỉ nhận phần có lịch sử phát triển chứng minh được.

**Vì sao không đánh giá bằng tốc độ chạy AI?**  
Thí nghiệm này chỉ thay đổi thao tác biên tập. Muốn so bộ nhận diện hoặc tổng hợp giọng phải cố định mô hình, phần cứng, tập nguồn và đáp án tham chiếu.

**Nếu người dùng sửa một câu khiến nó biến mất thì sao?**  
Kiểm tra lại điều kiện lọc, chỉ ra bộ đếm và nút Bỏ bộ lọc, rồi mở tệp xuất để chứng minh dữ liệu còn nguyên.

**Rủi ro lớn nhất trước khi triển khai là gì?**  
Cần kiểm chứng lỗi lưu, dữ liệu chưa lưu, khả năng hủy khi xử lý dài, nguồn lỗi và bảo mật nội dung gửi dịch vụ ngoài. Chỉ dùng video và giọng được phép sử dụng trong demo. Không đưa khóa dịch vụ vào hồ sơ.

## 4. Điều kiện để chuyển thành bản nộp

- Đối chiếu biểu mẫu và tiêu chí của khoa, bổ sung tổng quan nghiên cứu, tài liệu tham khảo và công khai mức hỗ trợ của công cụ AI theo quy định.
- Khóa phiên bản thử nghiệm, ghi rõ cấu hình, nguồn dữ liệu và phạm vi do sinh viên thực hiện. Lưu kết quả từng lượt, gồm cả ca thất bại.
- Chạy tập thử toàn vẹn và đo người dùng theo kế hoạch. Thử ít nhất một video thật từ trích xuất đến xuất sản phẩm, nghe lại âm thanh và so mốc thời gian.
- Kiểm tra trên Windows có màn hình thực, các mức DPI và tệp dài. Không suy diễn từ ảnh Qt offscreen sang mọi cấu hình.
