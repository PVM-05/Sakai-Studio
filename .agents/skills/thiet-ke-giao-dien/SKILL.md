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
| Danh sách bốn công cụ ở thanh bên | `ui/tools_interface.py`, biến `TOOLS` |
| Tải video | `ui/ytdlp_interface.py` |
| Trích xuất phụ đề | `ui/extractor_interface.py` |
| Dịch phụ đề | `ui/translation_interface.py` |
| Xóa phụ đề, màn hình chung cho ba việc, hàng đợi và nút Chạy | `ui/removal_workspace.py` |
| Xóa theo vùng | `ui/home_interface.py` |
| Bảng chữ, chỉnh mốc và Việt hóa | `ui/dynamic_text_interface.py` |
| Lồng Tiếng | `ui/omnivoice_interface.py` |
| Cấu Hình MMO | `ui/mmo_setting_interface.py` |
| Cài đặt nâng cao | `ui/advanced_setting_interface.py` |
| Màu, đầu trang, thanh tác vụ, ô chọn có nhãn, thẻ tự giãn theo chữ | `ui/component/design.py` |
| Nút Làm tiếp, Mở kết quả, chấm báo đang chạy, hộp hỏi lại | `ui/component/workflow.py` |
| Thành phần dùng chung khác | `ui/component/` |

## 2. Cách làm

1. Tìm thành phần dùng chung trước khi tạo mới. Màn hình mới dùng `PageHeader`, `ActionBar` và `Field` trong `design.py`. Màu chữ trạng thái lấy từ `tone_color` hoặc `set_tone`, không ghi mã màu trực tiếp. Tùy chọn ít dùng đặt trong `Fold`, thao tác ít dùng đặt trong `MoreButton` hoặc `MoreToolButton`, nút chỉ dùng được khi có dữ liệu thì bọc bằng `show_when_enabled`, danh sách bọc bằng `show_with_rows`. Đặt tính năng vào thẻ đang phụ trách việc đó.
2. Ưu tiên thành phần của QFluentWidgets và biểu tượng `FluentIcon`.
3. Chạy việc nặng ở luồng nền. Chỉ cập nhật giao diện qua tín hiệu của Qt.
4. Xử lý đủ các trạng thái: trống, đang chạy, xong, xong một phần, lỗi và đã hủy.
5. Khóa thao tác gây xung đột khi đang chạy và mở lại khi kết thúc, kể cả lúc lỗi hoặc hủy.
6. Dừng luồng, bộ đếm thời gian và trình phát trong `closeEvent`.
7. Màn hình có việc chạy nền phải có hàm `is_busy()`. Cửa sổ chính dựa vào hàm này để hiện chấm ở thanh bên, báo khi xong, khóa phím tắt và hỏi trước khi đóng.

## 3. Kiểm tra trước khi báo xong

- Xem ở chế độ sáng và tối, ở cửa sổ 960 × 600 và 1180 × 780. Kỹ năng `chup-man-hinh` chụp giúp mọi màn hình.
- Thử cả khi đã mở video và có hàng đợi, không chỉ màn hình trống.
- Chữ không bị cắt, nút chính vẫn bấm được ở cửa sổ nhỏ.
- Không có emoji và không có từ tiếng Anh trong ngoặc đơn.
- Đổi video hoặc tệp không để lại dữ liệu của lượt trước.
- Chạy kiểm thử theo kỹ năng `pyside6-fluent-testing`.
