# Quy định Bắt buộc cho Agent

## 1. Tuân thủ Quy tắc Thiết kế
- Agent phải luôn đọc và tuân thủ các quy tắc trong tệp `.agents/rules/design-rules.md` trước khi viết mã nguồn hoặc thiết kế giao diện.
- Tất cả các văn bản hiển thị trên giao diện, thông báo và tài liệu hướng dẫn phải sử dụng tiếng Việt chuẩn mực.
- Tuyệt đối không sử dụng từ tiếng Anh trong ngoặc đơn bên cạnh từ tiếng Việt.
- Tuyệt đối không sử dụng biểu tượng cảm xúc hoặc hình trang trí trong tiêu đề, văn bản và thẻ giao diện.

## 2. Dùng kỹ năng theo công việc

- Chỉ đọc kỹ năng liên quan đến phần đang sửa. Không tải toàn bộ danh mục hoặc lập nhiều kế hoạch cho cùng một việc.
- Dùng `code-index` để tìm hàm trong tệp lớn. Ưu tiên truy vấn theo tệp và chỉ đọc đoạn liên quan.
- Với giao diện, dùng `thiet-ke-giao-dien` và `pyside6-fluent-testing`. Nạp torch trước PySide6, đặt SAKAI_TESTING=1 và đóng cửa sổ sau kiểm thử.
- Với mô hình video, dùng `video-ai-engineering` và lưu ý giới hạn bộ nhớ đồ họa 6 GB. Với phân vai giọng nói, dùng `omnivoice-diarization-casting`.
- Tái hiện lỗi, thêm kiểm thử hồi quy và chạy kiểm tra liên quan trước khi báo kết quả. Chỉ trích phần nhật ký cần chẩn đoán.
- Giữ thay đổi có sẵn của người dùng. Chỉ dùng quy trình nhánh, đánh giá mã hoặc phân việc khi nhiệm vụ cần và được phép.
- Trả lời ngắn gọn, nêu thay đổi, kết quả kiểm tra và giới hạn còn lại.

Nhóm Caveman và Cavecrew đã tạm ngưng để tránh trùng hướng dẫn. Đổi `SKILL.md.disabled` về `SKILL.md` trong thư mục tương ứng nếu cần dùng lại.
