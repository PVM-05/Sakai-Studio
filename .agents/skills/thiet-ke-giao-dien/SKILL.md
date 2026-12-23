---
name: thiet-ke-giao-dien
description: Dùng khi thêm, sửa hoặc sắp xếp giao diện PySide6 của Sakai Studio, gồm thẻ, nút, bảng, hộp thoại và chữ hiển thị.
---

# Thiết kế giao diện

Quy tắc về chữ, biểu tượng và phạm vi từng thẻ nằm trong `.agents/rules/design-rules.md`. Đọc tệp đó trước, kỹ năng này chỉ bổ sung cách làm.

## 1. Tìm đúng chỗ

| Phần | Tệp trong `src/desktop` |
| --- | --- |
| Cửa sổ và thanh điều hướng | `main.py` |
| Tự Động | `ui/auto_pipeline_interface.py` |
| Công Cụ, thanh chuyển công cụ | `ui/tools_interface.py` |
| Tải video | `ui/ytdlp_interface.py` |
| Trích xuất phụ đề | `ui/extractor_interface.py` |
| Dịch phụ đề | `ui/translation_interface.py` |
| Xóa phụ đề, màn hình chung cho ba việc, hàng đợi và nút Chạy | `ui/removal_workspace.py` |
| Xóa theo vùng | `ui/home_interface.py` |
| Bảng chữ, chỉnh mốc và Việt hóa | `ui/dynamic_text_interface.py` |
| Lồng Tiếng | `ui/omnivoice_interface.py` |
| Cấu Hình MMO | `ui/mmo_setting_interface.py` |
| Cài đặt nâng cao | `ui/advanced_setting_interface.py` |
| Thành phần dùng chung | `ui/component/` |

## 2. Cách làm

1. Tìm thành phần dùng chung trước khi tạo mới. Đặt tính năng vào thẻ đang phụ trách việc đó.
2. Ưu tiên thành phần của QFluentWidgets và biểu tượng `FluentIcon`.
3. Chạy việc nặng ở luồng nền. Chỉ cập nhật giao diện qua tín hiệu của Qt.
4. Xử lý đủ các trạng thái: trống, đang chạy, xong, xong một phần, lỗi và đã hủy.
5. Khóa thao tác gây xung đột khi đang chạy và mở lại khi kết thúc, kể cả lúc lỗi hoặc hủy.
6. Dừng luồng, bộ đếm thời gian và trình phát trong `closeEvent`.

## 3. Kiểm tra trước khi báo xong

- Xem ở chế độ sáng và tối, ở cửa sổ 940 × 580 và 1180 × 780.
- Chữ không bị cắt, nút chính vẫn bấm được ở cửa sổ nhỏ.
- Không có emoji và không có từ tiếng Anh trong ngoặc đơn.
- Đổi video hoặc tệp không để lại dữ liệu của lượt trước.
- Chạy kiểm thử theo kỹ năng `pyside6-fluent-testing`.
