---
name: video-ai-engineering
description: Kích hoạt khi làm việc với các mô hình AI như LaMa, STTN, ProPainter, SAM2, xử lý OCR, FFmpeg, CUDA và kiến trúc luồng xử lý video của Sakai Studio.
---

# Kỹ thuật Xử lý Video và Trí tuệ Nhân tạo

## 1. Kiến trúc Luồng Dữ liệu Video
- **Luồng chính:** Video đầu vào -> Trích xuất khung hình và âm thanh qua FFmpeg/OpenCV -> Nhận diện OCR và bám đuổi chuyển động -> Tạo mặt nạ -> Phục hồi nền -> Ghép âm thanh qua FFmpeg -> Video đầu ra.
- **Đường dẫn mã nguồn thực tế:**
  - `src/core/main.py` và `src/core/processor.py`: Quản lý luồng thực thi phục hồi nền (`video_inpaint`, `sttn_auto_mode`, `propainter_mode`) và kiểm định chất lượng đầu ra (`src/core/quality.py`).
  - `src/core/tools/object_tracker.py`: Bám đuổi chuyển động kết hợp CSRT, đối chiếu mẫu và SAM 2.
  - `src/core/tools/subtitle_detect.py`: Nhận diện vùng văn bản qua RapidOCR ONNX và PaddleOCR.
  - `src/ai_engines/inpaint/`: Chứa các bộ điều hợp mô hình phục hồi nền LaMa, STTN, ProPainter và OpenCV.

## 2. Đặc tính Mô hình và Giới hạn 6 GB Bộ nhớ Đồ họa
- **LaMa:** Xử lý theo từng khung hình, tốc độ nhanh, ưu tiên khi vùng mặt nạ thay đổi hình dạng liên tục.
- **STTN:** Xử lý không gian-thời gian trên chuỗi khung hình lân cận (`STTN_AUTO` theo vùng OCR, `STTN_DET` theo hộp tĩnh). Phải chia đoạn theo `clip_gap` để tránh tràn bộ nhớ.
- **ProPainter:** Dùng luồng quang học RAFT chất lượng cao nhất nhưng tiêu tốn nhiều bộ nhớ đồ họa; bắt buộc tự động giảm độ phân giải hoặc chia nửa lô xử lý khi phát hiện thiếu bộ nhớ trên card 6 GB.
- **SAM 2:** Nén mặt nạ nhị phân trên RAM bằng `np.packbits`, chạy `bfloat16` trên GPU NVIDIA.

## 3. Quy tắc An toàn Tài nguyên, OpenCV và PySide6
- **Thứ tự nạp thư viện:** Trong các tệp giao diện và kiểm thử có dùng cả `torch` và `PySide6`, luôn nạp `import torch` trước `from PySide6 ...` để tránh `shibokensupport` quét mã nguồn toàn bộ `torch` gây trễ 30-45 giây.
- **Giải phóng bộ nhớ đồ họa:** Tuân thủ chạy tuần tự từng mô hình nặng; sau mỗi giai đoạn phải xóa tham chiếu `del`, gọi `gc.collect()` và `torch.cuda.empty_cache()`.
- **OpenCV nhảy khung hình:** Bắt buộc tắt tăng tốc phần cứng (`cv2.VIDEO_ACCELERATION_NONE`) khi mở `cv2.VideoCapture` cho tác vụ nhảy hoặc lùi khung hình liên tục để tránh sập bộ giải mã phần cứng FFmpeg.
- **Âm thanh:** Tách và ghép âm thanh hoàn toàn bằng `FFmpeg` ở bước cuối cùng để bảo toàn đồng bộ hình-tiếng.

## 4. Danh sách Kiểm tra trước khi Hoàn tất
- [ ] Tuân thủ giới hạn 6 GB bộ nhớ đồ họa, có cơ chế thu hồi bộ nhớ và dự phòng khi thiếu tài nguyên.
- [ ] Luồng chạy nền có kiểm tra cờ hủy để dừng tức thì và giải phóng tiến trình con qua `ProcessManager`.
- [ ] Tương thích ngược với cả mặt nạ hộp 4 tọa độ, đa giác và mặt nạ nén nhị phân SAM 2.
- [ ] Văn bản hiển thị và thông báo lỗi trên giao diện sử dụng 100% tiếng Việt chuẩn mực.
