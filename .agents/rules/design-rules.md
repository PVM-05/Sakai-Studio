---
trigger: always_on
---

# Quy tắc Thiết kế Giao diện và Ngôn ngữ

Tài liệu này quy định các tiêu chuẩn bắt buộc về thiết kế giao diện, trải nghiệm người dùng và quy chuẩn trình bày văn bản trong toàn bộ hệ thống phần mềm.

## 1. Quy tắc Ngôn ngữ và Trình bày Văn bản
- Sử dụng hoàn toàn tiếng Việt chuẩn mực trong giao diện, thông báo và tài liệu.
- Tuyệt đối không dùng từ tiếng Anh đặt trong ngoặc đơn bên cạnh từ tiếng Việt.
- Tuyệt đối không sử dụng biểu tượng cảm xúc hoặc biểu tượng hình ảnh trang trí trong tiêu đề, thẻ cài đặt và văn bản hướng dẫn.
- Câu từ phải ngắn gọn, rõ nghĩa, chuẩn xác ngữ pháp tiếng Việt.

## 2. Quy tắc Kiến trúc và Phân chia Chức năng
- Mỗi thẻ giao diện chỉ đảm nhận một nhóm nhiệm vụ chuyên biệt, tuyệt đối không chèn trùng lặp tính năng giữa các thẻ:
  - Thẻ Tự Động: Xử lý lần lượt nhiều video trên máy qua các bước nhận diện chữ, dịch, xóa chữ, ghép và lồng tiếng.
  - Nhóm Công cụ ở thanh bên: Mở thẳng từng công cụ Tải video, Trích xuất phụ đề, Dịch phụ đề và Xóa phụ đề bằng một lần bấm.
  - Công cụ Xóa phụ đề: Quét vùng chữ, phục hồi nền và chèn bản dịch theo chuyển động trong cùng một công cụ.
  - Công cụ Trích xuất phụ đề: Chỉ thực hiện nhiệm vụ nhận diện chữ hình ảnh và chuyển giọng nói thành tệp phụ đề.
  - Công cụ Dịch phụ đề: Chỉ thực hiện nhiệm vụ chuyển ngữ và biên dịch tệp phụ đề.
  - Công cụ Tải video: Chỉ thực hiện nhiệm vụ tải video và âm thanh từ nguồn trực tuyến.
  - Thẻ Lồng Tiếng: Nhận diện người nói, phân vai, tạo giọng và xuất âm thanh hoặc video đã lồng tiếng.
  - Thẻ Cấu Hình MMO: Quản lý kiểu phụ đề, mẫu giọng và cấu hình sản xuất hàng loạt.
  - Thẻ Cài đặt nâng cao: Quản lý các tham số kỹ thuật, GPU và cấu hình chuyên sâu.

## 3. Quy tắc Giao diện và Trải nghiệm Người dùng
- Sử dụng thiết kế đồng nhất theo phong cách hiện đại, phối màu hài hòa, phông chữ Segoe UI sắc nét.
- Tất cả các thẻ cài đặt phải hỗ trợ tự động xuống dòng và tự động điều chỉnh chiều cao theo độ dài văn bản để không bị che khuất chữ.
- Cửa sổ ứng dụng luôn duy trì kích thước tối thiểu an toàn và tự động mở rộng toàn màn hình khi khởi động.
- Khi một tính năng tự động được bật, các công cụ điều chỉnh thủ công liên quan phải tự động vô hiệu hóa để tránh xung đột.
- Các nút thao tác liên kết giữa các thẻ phải tự động mở khóa khi dữ liệu đầu ra sẵn sàng.
- Luôn sử dụng icon của fluent hoặc icon khác, không bao giờ sử dụng emoji
- Mỗi màn hình có đầu trang gồm tên việc, một dòng hướng dẫn và các nút chọn nguồn ở bên phải. Video hoặc bảng nằm ở giữa. Thanh tác vụ nằm dưới cùng, nút chính luôn ở góc dưới bên phải.
- Mỗi màn hình chỉ có một nút chính màu nhấn cho bước tiếp theo. Màu vàng phụ đề chỉ dùng trên khung video.
- Chữ trên nút, tiêu đề và nhãn chỉ viết hoa chữ đầu câu và tên riêng.
- Màn hình mở ra chỉ hiện việc chính. Tùy chọn ít dùng nằm trong mục Tinh chỉnh thu gọn, thao tác ít dùng nằm trong nút Thêm hoặc Công cụ khác.
- Xong một việc, nút chính đổi thành bước kế tiếp. Tệp vừa xuất luôn có nút Mở kết quả và nút Làm tiếp để mở ở công cụ khác.
- Thao tác làm mất việc đang chạy, bản dịch chưa lưu hoặc phần phân vai phải hỏi lại trước.
- Ẩn nút, bảng và thẻ chưa dùng được thay vì để mờ hoặc trống. Giữ nút chính luôn hiện để người dùng biết bước tiếp theo.
