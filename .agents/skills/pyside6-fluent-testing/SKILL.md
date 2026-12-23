---
name: pyside6-fluent-testing
description: Dùng khi viết, chạy hoặc gỡ lỗi kiểm thử của Sakai Studio, nhất là kiểm thử PySide6 bị treo, chậm hoặc sập với mã 0xC0000005.
---

# Chạy và viết kiểm thử

## 1. Lệnh chạy

Chạy trong PowerShell từ thư mục gốc:

```powershell
$env:SAKAI_TESTING = "1"
$env:QT_QPA_PLATFORM = "offscreen"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"

# Một tệp
.\venv\Scripts\python.exe -m pytest test/test_dynamic_text.py -q

# Một ca
.\venv\Scripts\python.exe -m pytest test/test_dynamic_text.py::test_cancel_before_ocr -q

# Toàn bộ, khoảng 5 phút
.\venv\Scripts\python.exe -m pytest -q
```

- Khi đang sửa, chỉ chạy tệp liên quan. Khi có ca lỗi, chỉ chạy lại các ca đó.
- Chạy toàn bộ một lần trước khi bàn giao thay đổi lớn.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD` tắt cả `pytest-timeout` và `pytest-mock`. Bỏ biến này nếu cần `--timeout` hoặc `mocker`.
- CI chỉ chạy các tệp được liệt kê trong `.github/workflows/ci-tests.yml`. Tệp kiểm thử mới không tự chạy trên CI nếu chưa thêm vào đó.

## 2. Viết kiểm thử giao diện

1. Nạp `torch` trước `PySide6` khi dùng cả hai. Nạp ngược thứ tự có thể làm chậm 30 đến 45 giây.
2. Đặt `SAKAI_TESTING` trước khi tạo giao diện để không ghi đè phiên làm việc thật.
3. `test/conftest.py` đã chặn hộp thoại và dọn cửa sổ thuộc `src.desktop` sau từng ca. Không lặp lại phần này.
4. Tự dừng luồng nền và đóng các `QWidget` tạo riêng trong ca kiểm thử.
5. Gắn `QLayout` không có cha vào một `QWidget` tạm rồi đóng nó khi xong.
6. Thay mô hình, mạng và dịch vụ dịch bằng bản giả lập. Dùng `tmp_path` cho mọi tệp ghi ra.

## 3. Khi tiến trình sập hoặc treo

- Chạy riêng tệp nghi ngờ, sau đó chạy cùng tệp đứng trước nó. Nếu chỉ sập khi chạy chung, tìm đối tượng chưa được dọn.
- Kiểm tra lệnh hẹn giờ như `QTimer.singleShot` còn truy cập thành phần đã bị xóa.
- Dùng `-X faulthandler` để lấy vị trí sập trong mã Python.
- Một lần chạy đạt chưa chứng minh đã hết lỗi bộ nhớ. Ghi rõ số lần đã chạy.
