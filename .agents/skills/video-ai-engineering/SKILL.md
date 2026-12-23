---
name: video-ai-engineering
description: Dùng khi sửa xóa phụ đề theo vùng, phục hồi nền bằng LaMa, STTN hoặc ProPainter, bám đối tượng SAM 2, OCR, FFmpeg, CUDA và kiểm định chất lượng video.
---

# Xử lý video và phục hồi nền

Với chữ chạy theo chuyển động, dùng kỹ năng `viet-hoa-chu-dong`.

## 1. Chọn đúng bộ xử lý

Hai bộ xóa phụ đề là mã riêng. Sửa một bên không tự áp dụng cho bên kia.

| Nơi chạy | Lớp | Tệp |
| --- | --- | --- |
| Giao diện, gồm thẻ Tự Động và Xóa phụ đề | `GUISubtitleRemover` | `src/core/main.py` |
| Dòng lệnh | `ProSubtitleRemover` | `src/core/processor.py`, gọi từ `src/core/cli.py` |

Xác định lỗi xảy ra ở đâu trước khi sửa. Nếu lỗi có ở cả hai, sửa và kiểm thử từng bên.

Mô hình của giao diện nằm trong `src/ai_engines/inpaint/`. Bộ điều hợp của luồng dòng lệnh nằm trong `src/ai_engines/inpainters/`.

## 2. Các tệp chính

- `src/core/tools/subtitle_detect.py`: tìm vùng chữ.
- `src/core/tools/object_tracker.py`, `sam2_tracker.py`: bám đối tượng.
- `src/core/tools/inpaint_tools.py`: tạo mặt nạ và ghép nền.
- `src/ai_engines/inpaint/temporal_bg_restore.py`: lấy lại nền thật từ khung lân cận.
- `src/ai_engines/inpaint/clean_plate.py`: lấy nền thật từ khung sạch của giao diện.
- `src/core/quality.py`, `quality_gate.py`: đo và đánh giá đầu ra.
- `docs/kien_truc_inpaint_va_vram.md`: giải thích kiến trúc và bộ nhớ.

## 3. Các chế độ phục hồi nền

Danh sách nằm trong `InpaintMode` tại `src/core/tools/constant.py`.

- **LaMa:** từng khung, hợp với mặt nạ đổi hình liên tục. Có thể nhấp nháy.
- **STTN:** dùng các khung lân cận. `STTN_AUTO` theo vùng OCR, `STTN_DET` theo hộp tĩnh. Chia đoạn theo `clip_gap`.
- **ProPainter:** cho chuyển động phức tạp, tốn bộ nhớ nhất. Phải giữ bước giảm lô khi thiếu bộ nhớ.
- **SMART_AUTO:** chọn cách xử lý theo từng đoạn, xem `smart_auto_mode`.
- **OpenCV:** nhẹ nhất, hợp với nền đơn giản.

## 4. Quy tắc an toàn

- Card mục tiêu có 6 GB bộ nhớ. Chạy tuần tự các mô hình nặng. Sau mỗi giai đoạn, xóa tham chiếu rồi gọi `gc.collect()` và `torch.cuda.empty_cache()`.
- Khi tua hoặc lùi khung, mở video bằng `open_capture_no_hwaccel` trong `common_tools.py` để tránh sập bộ giải mã.
- Đăng ký tiến trình con với `ProcessManager` và kiểm tra cờ hủy trong vòng lặp.
- Ghi video vào tệp tạm, kiểm tra xong mới thay tệp đích.
- Giữ tương thích với mặt nạ hộp bốn tọa độ, đa giác và mặt nạ nén của SAM 2.
- Không thay đổi điểm ảnh ngoài mặt nạ hoặc trong vùng bảo vệ.

## 5. Kiểm thử liên quan

- Xóa phụ đề: `test/test_subtitle_and_logo_remover.py`, `test/test_subtitle_removal_regressions.py`
- Nền khi máy quay di chuyển: `test/test_temporal_subtitle_detail.py`
- Mặt nạ và vùng bảo vệ: `test/test_speed_tight_mask_and_protect_area.py`, `test/test_polygon_and_adaptive_inpaint.py`
- Bộ nhớ và tiến trình: `test/test_deep_bugfixes_and_vram_safety.py`, `test/test_memory_and_process_safety.py`

Kiểm thử dùng dữ liệu tổng hợp không thay được việc xem video thật. Nói rõ phần nào chưa kiểm tra trên video thật.
