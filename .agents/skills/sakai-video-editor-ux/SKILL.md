---
name: sakai-video-editor-ux
description: Cải tiến và kiểm chứng trải nghiệm dựng video, timeline, phụ đề, lồng tiếng và bàn giao tệp trong Sakai Studio trên PySide6 và QFluentWidgets. Dùng khi thiết kế, sửa hoặc đánh giá các luồng này.
---

# Trải nghiệm dựng video Sakai Studio

## Xác định thao tác cần cải thiện

Theo một tác vụ từ khi mở nguồn đến khi lưu hoặc chuyển công cụ. Ghi lại số lần bấm, trạng thái dễ hiểu sai hoặc chỗ bị chậm. Đọc màn hình sở hữu dữ liệu trong src/desktop/ui và tuyến điều hướng trong src/desktop/main.py. Dùng component/design.py để giữ màu, khoảng cách và hai giao diện sáng tối nhất quán.

## Dựng và sửa

- Giữ khung xem đủ lớn, timeline dùng chung video_slider. Chỉ số trên thanh tua bắt đầu từ 1, dữ liệu video bắt đầu từ 0. Hai mốc hiển thị A và B tương ứng range(A-1, B). Kiểm tra đầu, cuối clip và khi đổi nguồn.
- Khi chỉnh phụ đề, giữ mốc thời gian, thứ tự và liên kết video. Bộ lọc chỉ đổi hàng hiển thị. Lưu và bàn giao cả câu ẩn. Phím tắt theo trang, không giành phím nhập văn bản. Khi không có kết quả, đưa ra cách phục hồi.
- Ưu tiên hành động chính theo trạng thái. Đưa tùy chọn ít dùng vào menu hoặc phần mở rộng. Phím tắt cần có gợi ý và đường thao tác bằng chuột. Tên nút nói rõ đối tượng bị tác động.
- Đổi công cụ phải giữ hàng đợi, không thay thế clip hiện có khi chỉ muốn thêm. Kiểm tra tạm dừng phát khi rời trang, khóa thao tác xung đột lúc đang chạy và phục hồi khi lỗi.

## Kiểm chứng

Dùng venv của dự án, SAKAI_TESTING=1, SAKAI_CONFIG_DIR tạm và QT_QPA_PLATFORM=offscreen cho kiểm thử Qt. Trên Windows đặt QT_QPA_FONTDIR tới Fonts của Windows, nạp torch trước PySide6. Chọn các test liên quan trong test/test_giao_dien_moi.py, test/test_removal_workspace.py, test/test_translation_file_switch.py và test/test_media_handoff.py.

Với thay đổi bố cục, xem cả 960×600 và 1600×900 với nội dung thực hoặc mẫu cục bộ. Kiểm tra trạng thái trống, có dữ liệu, lỗi và quay lại. Với thay đổi hiệu năng, đo cùng dữ liệu, số lần và cấu hình trước/sau. Phân biệt thời gian xử lý sự kiện, vẽ giao diện và suy luận mô hình. Báo rõ luồng nào chỉ dùng mô phỏng.
