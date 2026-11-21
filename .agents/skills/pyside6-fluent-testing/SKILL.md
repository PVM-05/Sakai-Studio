---
name: pyside6-fluent-testing
description: Use when writing, running, or debugging PySide6 and QFluentWidgets UI tests or desktop interface components on Windows
---

# Quy chuẩn Kiểm thử Giao diện PySide6 và QFluentWidgets

## 1. Bốn Quy tắc Chống Treo và Chống Sập Tiến trình `0xC0000005`
1. **Nạp `torch` trước `PySide6`:** Trong mọi tệp kiểm thử hoặc mô-đun dùng cả hai thư viện, bắt buộc đặt `import torch` trước `from PySide6 ...`. Nếu nạp `PySide6` trước, móc `shibokensupport` sẽ gọi `inspect.getsource()` lên hơn 2.000 tệp của `torch`, gây trễ 35-45 giây.
2. **Cách ly phiên kiểm thử:** Luôn đặt `os.environ["SAKAI_TESTING"] = "1"` trước khi khởi tạo giao diện để không ghi đè tệp phiên làm việc thật của người dùng.
3. **Thu hồi bộ đếm thời gian và đóng cửa sổ:** Khi khởi tạo `MainWindow`, `HomeInterface`, `OmniVoiceInterface` hoặc `AutoPipelineInterface` trong kiểm thử, bắt buộc bọc trong `try...finally`, dừng các `QTimer` đang chạy (như `check_update_timer.stop()`) và gọi `widget.close()` để tránh lỗi truy cập bộ nhớ C++ khi kết thúc tiến trình pytest.
4. **Bố cục không cha:** Khi kiểm thử một `QLayout` (như `SettingInterface(parent=None)`), hãy gắn nó vào một `host = QWidget()` tạm thời và gọi `host.close()` khi kết thúc để tránh rò rỉ đối tượng con không cha.

## 2. Kiểm tra Ngôn ngữ Nóng và Quy tắc Giao diện
- Mọi phương thức `retranslateUi()` phải kiểm tra sự tồn tại của khóa trong `tr` và thuộc tính thẻ (`hasattr(self, ...)`) trước khi truy cập.
- Toàn bộ chuỗi hiển thị trên giao diện phải là tiếng Việt chuẩn mực, không có từ tiếng Anh trong ngoặc đơn và không có biểu tượng cảm xúc.
