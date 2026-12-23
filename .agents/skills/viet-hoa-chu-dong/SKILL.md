---
name: viet-hoa-chu-dong
description: Dùng khi sửa Bám chữ và Việt hóa, gồm quét chữ Trung theo chuyển động, nối cụm chữ, bản nháp, kiểu chữ, chèn bản dịch, giảm nháy nền và xuất MP4.
---

# Bám chữ và Việt hóa chữ động

Cách dùng dành cho người biên tập nằm ở `docs/chu-dong.md`. Khi đổi hành vi, cập nhật tài liệu đó.

## 1. Tìm đúng chỗ

| Việc | Vị trí |
| --- | --- |
| Dữ liệu cụm chữ `Track`, bám chuyển động `scan_motion`, vẽ khung `render` | `src/core/dynamic_text.py` |
| Quét tự động, rà chữ sót `review_segment`, Việt hóa `localize`, chỉ xóa `run` | `src/core/dynamic_text_auto.py` |
| Đọc video, dịch, nạp LaMa, xuất `export`, lưu và mở bản nháp | `src/core/dynamic_text_video.py` |
| Lấy nền thật ở khung khác, bù chuyển động máy quay | `src/core/tools/moving_background.py` |
| Giảm nháy nền | `src/core/tools/temporal_stability.py` |
| Màn hình chung, hàng đợi, nút Chạy | `src/desktop/ui/removal_workspace.py` |
| Bảng chữ và chỉnh mốc | `src/desktop/ui/dynamic_text_interface.py` |

## 2. Ý nghĩa dữ liệu

- `action` có bốn giá trị: `keep` giữ nguyên, `erase` chỉ xóa, `replace` xóa rồi chèn bản dịch, `protect` luôn lấy điểm ảnh từ video đầu vào.
- `samples` là vị trí đo được. `corrections` là độ lệch người dùng chỉnh. Lấy vị trí cuối cùng bằng `Track.quad`, không đọc thẳng `samples`.
- `shared` chỉ dùng khi chạy, để liên kết vùng bảo vệ với chế độ xóa theo vùng.
- Chế độ `compact` phục hồi nền bằng LaMa tiết kiệm. Chế độ `overlay` chèn chữ lên nền đã sạch.

## 3. Hành vi phải giữ

- Không thay quyết định người dùng đã đặt. Chữ mới từ bước rà sót và chữ chỉ có một ký tự dễ nhầm mặc định là `keep`.
- Không nối cụm chữ qua cảnh cắt, qua nội dung khác hoặc qua hơn hai khung trống.
- Vùng `protect` thắng cả bước xóa và bước chèn chữ.
- `localize` lưu nháp trước khi dịch. Còn dòng thiếu bản dịch hoặc còn chữ Hán thì dừng, không ghi video đích.
- `export` không ghi đè video gốc. Nó ghi vào thư mục tạm, kiểm tra đủ khung rồi mới thay tệp đích. Dừng giữa chừng phải giữ nguyên tệp đích.
- Bản nháp kiểm tra đúng video qua tên, dung lượng và thời điểm sửa. Không lưu khóa dịch vụ hoặc cấu hình dịch vào nháp.
- Kiểu chữ chỉ vẽ nét chữ và viền, không vẽ tấm nền.
- Bộ lọc giảm nháy chạy trước khi vẽ chữ và không dùng lại chữ Việt của khung trước.

## 4. Khi thêm một trường vào `Track`

Sửa cả `save_draft` và `load_draft`. Khi đọc, đặt giá trị mặc định để mở được nháp cũ và kiểm tra giá trị không hợp lệ. Thêm ca kiểm thử lưu rồi mở lại.

## 5. Kiểm tra

- Chạy `test/test_dynamic_text.py`, `test/test_moving_background.py`, `test/test_removal_workspace.py` và `test/test_background_stability.py` theo kỹ năng `pyside6-fluent-testing`.
- Với thay đổi về bám chữ hoặc giảm nháy, thử thêm video thật. Xem khung đầu, khung cuối, chỗ đổi hướng và chỗ chuyển cảnh.
- Kiểm tra nút Dừng ở cả bước quét và bước xuất.
