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
- Sau khi sửa giao diện, dùng `chup-man-hinh` để tự xem ảnh ở nền sáng, nền tối và cửa sổ nhỏ. Khi thiết kế lại cả màn hình hoặc làm màn hình mới, đọc thêm `frontend-design`, bản gốc tiếng Anh của Anthropic, không sửa tệp này. Quy tắc trong `design-rules.md` luôn được ưu tiên hơn.
- Với xóa phụ đề theo vùng và mô hình video, dùng `video-ai-engineering` và lưu ý giới hạn bộ nhớ đồ họa 6 GB. Với bám chữ và Việt hóa, dùng `viet-hoa-chu-dong`. Với phân vai giọng nói, dùng `omnivoice-diarization-casting`.
- Tái hiện lỗi, thêm kiểm thử hồi quy và chạy kiểm tra liên quan trước khi báo kết quả. Chỉ trích phần nhật ký cần chẩn đoán.
- Giữ thay đổi có sẵn của người dùng.
- Trả lời ngắn gọn, nêu thay đổi, kết quả kiểm tra và giới hạn còn lại.

## 3. Đặt tên nhánh

- Nhánh mới luôn bắt đầu bằng `feat/`, theo sau là tên ngắn không dấu, nối bằng gạch ngang. Ví dụ: `feat/xoa-phu-de`.
- Không dùng tên nhánh do công cụ tự sinh. Chỉ dùng tiền tố khác khi người dùng yêu cầu.

## 4. Dùng bộ Superpowers

Bộ Superpowers 7.1.0 nằm trong `.agents/skills`, giữ nguyên bản gốc tiếng Anh. Không sửa các tệp này để dễ nâng cấp. Quy định trong tệp này và yêu cầu của người dùng luôn được ưu tiên hơn các kỹ năng đó.

- Câu hỏi, sửa lỗi nhỏ và thay đổi giao diện nhỏ: làm ngay, không cần `brainstorming`, tài liệu thiết kế hay kế hoạch.
- Tính năng lớn hoặc chạm nhiều phân hệ: dùng `brainstorming`, rồi `writing-plans`, rồi `executing-plans`. Kế hoạch viết bằng tiếng Việt và lưu trong `docs/superpowers/plans`.
- Lỗi chưa rõ nguyên nhân: dùng `systematic-debugging`. Viết mã có hành vi kiểm thử được: dùng `test-driven-development`. Trước khi báo xong: dùng `verification-before-completion`.
- Chỉ dùng `subagent-driven-development`, `dispatching-parallel-agents` hoặc `using-git-worktrees` khi người dùng yêu cầu.
- Không tự gộp nhánh, tạo yêu cầu gộp, xóa mã có sẵn hoặc gửi báo cáo ra ngoài chỉ vì một kỹ năng yêu cầu.
- Lệnh mẫu trong bộ này dùng npm. Trong dự án, thay bằng lệnh pytest ở kỹ năng `pyside6-fluent-testing`.

## 5. Khi ngữ cảnh sắp đầy

- Khi cửa sổ ngữ cảnh đã dùng khoảng 80%, báo ngay cho người dùng ở đầu câu trả lời, trước khi làm tiếp việc lớn.
- Nêu hai cách để chọn: nén ngữ cảnh nếu còn làm dở cùng một việc, trong Claude Code là lệnh `/compact`, hoặc mở đoạn chat mới nếu chuyển sang việc khác.
- Kèm bản tóm tắt ngắn để dán sang đoạn chat mới: việc đang làm, đã xong, còn lại, nhánh và tệp đang sửa.
- Lưu thay đổi đang dở trước khi chuyển. Nếu không xem được mức dùng, báo khi cuộc trò chuyện đã dài hoặc vừa bị tóm tắt.
