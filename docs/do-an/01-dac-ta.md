# Đặc tả yêu cầu phần mềm • Sakai Studio

Bản 0.1 • Phạm vi đề xuất cho đồ án kỹ sư phần mềm • Mốc so sánh baaad0d và cây làm việc hiện tại

## 1. Ranh giới hệ thống

Người biên tập làm việc trên máy Windows có chuột và bàn phím. Đầu vào tối thiểu là một tệp phụ đề SRT cục bộ. Đầu vào mở rộng là video có phụ đề gắn cứng, âm thanh hoặc liên kết được phép sử dụng. Đầu ra đánh giá chính là tệp SRT UTF-8 và phiên lồng tiếng nhận đúng nội dung. Dịch vụ dịch, mô hình nhận diện và bộ mã hóa là phụ thuộc. Có thể tái hiện luồng chỉnh tay khi không có mạng.

Tám màn hình gồm Xóa chữ, Tải video, Trích xuất, Dịch phụ đề, Lồng tiếng, Tự động, Cài đặt nâng cao và Cấu hình MMO. Hai trang cuối cung cấp cấu hình chung và cấu hình xử lý hàng loạt. Bản bảo vệ tập trung vào ba trang Trích xuất, Dịch phụ đề và Lồng tiếng, kèm một tình huống chọn đoạn ở Xóa chữ.

## 2. Yêu cầu chức năng và điều kiện nghiệm thu

| Mã | Ưu tiên | Hành vi có thể kiểm tra | Ca sử dụng |
|---|---|---|---|
| FR01 | Chính | Khi thêm hai clip, chọn A–B ở clip thứ nhất không áp mốc đó cho clip thứ hai. Quay lại clip đầu phải còn mốc. | UC01 |
| FR02 | Chính | Trích xuất gắn tệp đầu ra với đúng video. Nếu SRT cùng tên đã tồn tại, giữ nguyên tệp cũ. | UC02 |
| FR03 | Chính | Nạp SRT hợp lệ đặt lại bộ lọc và tiến độ. Tệp không có câu hợp lệ phải giữ nguyên phiên đang sửa. | UC03 |
| FR04 | Chính | Tìm chuỗi không phân biệt hoa thường trong cả hai cột. Kết hợp với điều kiện câu trống bằng phép giao. | UC04 |
| FR05 | Chính | Ctrl+F chọn nội dung tìm kiếm. Enter hoặc F3 chọn câu kế tiếp, Shift+F3 quay lại, bỏ qua câu ẩn và vòng qua biên. | UC04 |
| FR06 | Chính | Sửa một câu cập nhật bản dịch, số kết quả và số câu trống. Hết kết quả phải có cách bỏ bộ lọc. | UC04 |
| FR07 | Chính | Khi dịch đang chạy, chặn đổi nguồn và xuất. Khi dừng hoặc lỗi, giữ kết quả đã có và bật lại chế độ giữ bản dịch. | UC05 |
| FR08 | Chính | Lưu đơn ngữ hoặc song ngữ gồm cả câu ẩn, giữ thứ tự và thời gian. Nếu chưa dịch thì dùng câu nguồn. | UC06 |
| FR09 | Chính | Bàn giao toàn bộ câu, đường dẫn phụ đề và video đi kèm sang lồng tiếng. Mở SRT độc lập phải bỏ liên kết video trước. | UC07 |
| FR10 | Mở rộng | Khi thêm video đang mở vào hàng đợi Tự động, giữ các mục trước và tránh lặp cùng đường dẫn. | UC08 |
| FR11 | Mở rộng | Sau phân tích liên kết thành công mới cho tải. Đổi liên kết phải bỏ trạng thái sẵn sàng trước đó. | UC09 |
| FR12 | Mở rộng | Tìm cài đặt tiếng Việt không dấu. Quay lại từ hai trang cấu hình phải về công cụ vừa dùng. | UC10 |

## 3. Ràng buộc và chỉ tiêu đề xuất

| Mã | Tiêu chí | Phương pháp |
|---|---|---|
| N01 | 0 câu bị mất khi lọc và xuất trong bộ thử | Đọc lại SRT và so từng chỉ số, thời gian, nội dung mong đợi |
| N02 | p95 xử lý sự kiện sửa một ô dưới 1 ms tại 5.000 câu trên máy tham chiếu | Chạy script đo hiệu năng. Đo riêng thời gian vẽ trước khi kết luận độ trễ cảm nhận |
| N03 | Lệnh chính và lối thoát khỏi bộ lọc dùng được ở 960×600 và 1600×900 | Quan sát ảnh và thực hiện bằng chuột, bàn phím |
| N04 | Không gửi dữ liệu đến dịch vụ khi chỉ mở và sửa SRT cục bộ | Đề xuất thử trong môi trường chặn mạng và ghi nhận lời gọi bên ngoài |
| N05 | Thông báo lỗi lưu, không báo thành công nếu ghi hoặc commit thất bại | Mô phỏng thư mục không ghi được và đọc lại bản gốc |

Các chỉ tiêu là tiêu chí nghiệm thu đề xuất. Xem bảng bằng chứng để xác định phần đã đo.

## 4. Quy tắc dữ liệu

- Khung hình hiển thị bắt đầu từ 1. Chọn từ 37 đến 130 tương ứng range(36, 130), gồm 94 khung. Đoạn chồng lấn được gộp khi kéo bằng Shift.
- Câu trống là câu chưa có bản dịch hoặc chỉ có khoảng trắng. Số câu trống tính trên toàn tệp. Số câu hiện chỉ tính các hàng thỏa bộ lọc.
- Kết quả lọc là một cách xem. Thứ tự hàng gốc và danh sách truyền cho bộ xuất giữ nguyên. Tìm kiếm phụ đề vẫn phân biệt dấu tiếng Việt.
- Phiên đang sửa nằm trong bộ nhớ. Phải lưu trước khi mở tệp hợp lệ khác. Khôi phục hàng đợi video không bảo đảm phục hồi bản dịch chưa lưu.
- Hệ thống sử dụng tệp và đối tượng trong bộ nhớ. Sơ đồ dưới đây mô tả quan hệ logic, không giả định có cơ sở dữ liệu SQL.

~~~mermaid
classDiagram
class Task {
  path
  name
  progress
  status
  options
  output_path
}
class SubtitleBlock {
  index
  start_time
  end_time
  text
  translated_text
  speaker
}
class TranslationInterface {
  current_srt_path
  current_video_path
  subtitle_blocks
}
class OmniVoiceInterface {
  current_video_path
  subtitle_blocks
  speaker_profiles
}
TranslationInterface "1" o-- "0..*" SubtitleBlock
OmniVoiceInterface "1" o-- "0..*" SubtitleBlock
Task ..> TranslationInterface : SRT và video
TranslationInterface ..> OmniVoiceInterface : sao chép khi bàn giao
~~~

## 5. Ngoài phạm vi nghiệm thu chính

Huấn luyện mô hình mới, biên tập nhiều lớp video tổng quát, phát hành thương mại và cam kết chất lượng dịch cho mọi ngôn ngữ nằm ngoài phạm vi. Các thao tác dùng dịch vụ mạng hoặc giọng cá nhân cần bộ dữ liệu được phép dùng, chính sách xử lý rõ ràng và đánh giá riêng.
