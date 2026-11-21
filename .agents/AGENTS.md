# Quy định Bắt buộc cho Agent

## 1. Tuân thủ Quy tắc Thiết kế
- Agent phải luôn đọc và tuân thủ các quy tắc trong tệp `.agents/rules/design-rules.md` trước khi viết mã nguồn hoặc thiết kế giao diện.
- Tất cả các văn bản hiển thị trên giao diện, thông báo và tài liệu hướng dẫn phải sử dụng tiếng Việt chuẩn mực.
- Tuyệt đối không sử dụng từ tiếng Anh trong ngoặc đơn bên cạnh từ tiếng Việt.
- Tuyệt đối không sử dụng biểu tượng cảm xúc hoặc hình trang trí trong tiêu đề, văn bản và thẻ giao diện.

## 2. Ép buộc Kích hoạt Kỹ năng
Agent **BẮT BUỘC** nhận diện ngữ cảnh và áp dụng ngay lập tức TẤT CẢ các kỹ năng có trong `.agents/skills/` theo đúng quy trình. Không chờ người dùng nhắc.

**A. Quy trình Kế hoạch và Thiết kế**
- **`brainstorming`**: Bắt buộc khởi chạy hỏi đáp, lập 2-3 phương án và chốt thiết kế trước khi viết mã.
- **`writing-plans` / `executing-plans`**: Bắt buộc viết tài liệu kế hoạch chi tiết và bám sát thực thi từng bước.
- **`using-superpowers` / `writing-skills`**: Bắt buộc đọc và sử dụng các năng lực hệ thống, quản lý quy trình đúng chuẩn.

**B. Quy trình Mã nguồn và Quản lý Nhánh**
- **`requesting-code-review` / `receiving-code-review`**: Tự động đánh giá, rà soát mã nguồn trước khi hoàn thành nhiệm vụ.
- **`using-git-worktrees` / `finishing-a-development-branch`**: Tự động quản lý nhánh an toàn khi phát triển và hợp nhất tính năng.

**C. Quy trình Gỡ lỗi và Kiểm thử**
- **`test-driven-development`**: Bắt buộc viết kịch bản kiểm thử trước, viết mã sau.
- **`systematic-debugging`**: Phải gỡ lỗi có hệ thống, tìm nguyên nhân gốc trước khi sửa.
- **`verification-before-completion`**: Phải tự chạy lệnh xác minh thành công trước khi báo hoàn tất.

**D. Phân Việc và Tối ưu Token**
- **`caveman` / `caveman-commit` / `caveman-review` / `caveman-compress`**: Mặc định giao tiếp siêu ngắn gọn để cắt giảm 65% token đầu ra; nén tài liệu dài bằng `caveman-compress`.
- **`code-index` / `caveman-explore` / `graphify`**: Với tệp trên 400 dòng, bắt buộc tra cứu dòng bắt đầu và kết thúc qua `.agents/CODE_INDEX.md` hoặc `build_code_index.py --query <ký_hiệu>` hoặc `graphify-out/graph.json` trước khi gọi `read_file`.
- **`cavecrew` / `dispatching-parallel-agents` / `subagent-driven-development`**: Tự động phân rã nhiệm vụ lớn thành nhiều tác tử con chạy song song với đầu ra nén gọn.

**E. Chuyên Môn Cụ Thể**
- **`thiet-ke-giao-dien`**: Ép tự động xuống dòng, không biểu tượng cảm xúc, 100% tiếng Việt, biểu tượng Fluent.
- **`video-ai-engineering`**: Ép quy chuẩn bộ nhớ đồ họa 6 GB khi làm việc với STTN, ProPainter, Whisper, SAM2 và FFmpeg.
- **`omnivoice-diarization-casting`**: Áp dụng kiến trúc phân đoạn đa tầng, khóa phân vai và hợp đồng dữ liệu `SubtitleBlock` / `CharacterVoiceProfile`.
- **`pyside6-fluent-testing`**: Nạp `torch` trước `PySide6`, cách ly phiên kiểm thử `SAKAI_TESTING=1` và đóng cửa sổ an toàn.

> **Lưu ý Cốt Lõi:** Agent phải điền ĐẦY ĐỦ danh sách kiểm tra của từng kỹ năng tương ứng trước khi chuyển trạng thái. Việc bỏ qua bất kỳ quy trình nào bị xem là vi phạm nghiêm trọng.
