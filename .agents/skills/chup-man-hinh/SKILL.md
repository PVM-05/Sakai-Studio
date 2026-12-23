---
name: chup-man-hinh
description: Dùng sau khi sửa giao diện Sakai Studio, để chụp mọi màn hình ở nền sáng, nền tối và nhiều cỡ cửa sổ rồi tự xem lại.
---

# Chụp màn hình ứng dụng

Chạy từ thư mục gốc:

```powershell
.\venv\Scripts\python.exe .agents\skills\chup-man-hinh\scripts\chup.py anh_chup
.\venv\Scripts\python.exe .agents\skills\chup-man-hinh\scripts\chup.py anh_chup --theme dark --size 960x600 --only xoa,dich
.\venv\Scripts\python.exe .agents\skills\chup-man-hinh\scripts\chup.py anh_chup --video "D:\mau\clip.mp4"
```

- Lệnh mở ứng dụng ở chế độ ẩn, dùng thư mục cấu hình tạm nên không động vào cài đặt và hàng đợi thật.
- Tên màn hình cho `--only`: `tudong`, `tai`, `trich`, `dich`, `xoa`, `longtieng`, `mmo`, `caidat`.
- Có `--video` thì video được nạp vào Tự động, Trích xuất và Xóa phụ đề. Luôn chụp thêm trường hợp này vì nhiều lỗi chỉ hiện khi có dữ liệu.
- Lưu ảnh ngoài kho mã hoặc xóa sau khi xem, không đưa vào lịch sử Git.

Mở từng ảnh để xem: chữ bị cắt, chữ khó đọc trên nền, nút nằm ngoài khung, thẻ chồng nhau, thanh cuộn ngang. Chụp trước khi sửa để có ảnh đối chiếu.

Ảnh chụp ẩn có thể khác phông chữ so với màn hình thật. Trước khi phát hành, mở ứng dụng thật một lần.
