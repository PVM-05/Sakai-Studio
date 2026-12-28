# Sakai Studio

Sakai Studio là ứng dụng Windows để tạo, dịch và chỉnh sửa phụ đề, xóa chữ gắn trên video và lồng tiếng cho nhiều nhân vật. Ứng dụng chạy trên máy người dùng. Bạn có thể mở giao diện và chỉnh sửa tệp SRT mà không cần GPU, tài khoản, khóa API hay máy chủ riêng.

## 1. Chạy từ mã nguồn trên Windows

Các bước dưới đây dùng **Windows 10/11 64-bit, Python 3.12 64-bit và PowerShell**. Cần kết nối mạng để tải mã nguồn và thư viện. Nếu chỉ muốn kiểm tra ứng dụng, hãy làm đến hết mục 2.

### Chuẩn bị

Cài [Git cho Windows](https://git-scm.com/download/win) và [Python 3.12.9 cho Windows 64-bit](https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe). Khi cài Python, giữ tùy chọn Python Launcher để dùng lệnh `py`. Mở cửa sổ PowerShell mới và kiểm tra hai lệnh sau.

```powershell
git --version
py -3.12 --version
```

Lệnh đầu hiển thị phiên bản Git. Lệnh thứ hai cần trả về `Python 3.12.x`.

### Tải dự án

Mở PowerShell trong thư mục bạn muốn lưu dự án. Nếu đã có mã nguồn, chỉ cần mở PowerShell ở thư mục chứa `start.bat` và chuyển sang bước tạo môi trường.

```powershell
git clone --branch main --depth 1 https://github.com/PVM-05/Sakai-Studio.git
cd Sakai-Studio
```

### Tạo môi trường và cài thư viện cơ bản

Chạy từng lệnh theo thứ tự trong cùng cửa sổ. Dùng trực tiếp Python trong `venv` để tránh cài nhầm thư viện vào Python của hệ thống. Không cần chạy `Activate.ps1`.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install "PySide6==6.11.1" "PySide6-Fluent-Widgets==1.11.2" "opencv-python==4.12.0.88" numpy scipy soundfile requests tqdm Pillow
.\venv\Scripts\python.exe -m pip install filesplit imageio-ffmpeg kaldi-native-fbank huggingface_hub pydub yt-dlp psutil
.\venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip check
```

Giao diện nạp PyTorch khi khởi động nên cần cài cả gói `torch` để thử phụ đề. Bản CPU chạy được trên máy không có CUDA. Khi `pip check` báo `No broken requirements found.`, chạy ứng dụng.

```powershell
.\venv\Scripts\python.exe -m src.desktop.main
```

Lần đầu mở, ứng dụng có thể mất khoảng một phút để nạp thư viện. Đợi cửa sổ **Sakai Studio** hiện ra với nhóm **Công cụ** ở thanh bên. Giữ cửa sổ PowerShell mở trong khi sử dụng. Từ lần sau, nhấp đúp `start.bat` tại thư mục gốc để mở lại.

## 2. Kiểm tra bằng một tệp phụ đề

Bài thử này kiểm tra việc đọc tệp, sửa câu và lưu kết quả. Bạn không cần chuẩn bị video hoặc tải mô hình AI.

1. Mở thêm một cửa sổ PowerShell ở thư mục dự án. Chạy lệnh sau để tạo tệp mẫu `demo.srt`.

   ```powershell
   Set-Content -Path .\demo.srt -Encoding ascii -Value @("1", "00:00:01,000 --> 00:00:03,000", "Hello Sakai Studio!", "")
   ```

2. Trong Sakai Studio, chọn **Công cụ → Dịch phụ đề → Chọn tệp phụ đề** và mở `demo.srt`.
3. Kiểm tra bảng có một câu gốc `Hello Sakai Studio!`. Nhấp đúp vào ô **Bản dịch**, nhập `Xin chào Sakai Studio!` rồi nhấn Enter.
4. Bấm **Lưu bản dịch** và lưu thành `demo_translated.srt`. Mở tệp vừa lưu bằng Notepad.

**Kết quả mong đợi** là câu tiếng Việt nằm ở đúng mốc từ giây thứ 1 đến giây thứ 3. Tệp gốc vẫn giữ câu tiếng Anh.

```srt
1
00:00:01,000 --> 00:00:03,000
Xin chào Sakai Studio!
```

## 3. Cài thêm theo chức năng

Đóng ứng dụng trước khi cài thêm thư viện. Chạy lệnh tại thư mục chứa `start.bat`, sau đó mở lại ứng dụng. Một số chức năng tải mô hình trong lần sử dụng đầu tiên.

| Chức năng | Cách dùng và kết quả |
|---|---|
| Tải video | Nhập liên kết trong **Tải video**, chọn định dạng và thư mục lưu. |
| Trích xuất phụ đề | Chọn video và vùng chữ để nhận diện bằng OCR, hoặc nhận diện lời nói bằng Whisper. Kết quả là tệp SRT có mốc thời gian. |
| Dịch phụ đề | Mở SRT, VTT hoặc ASS. Chọn nguồn dịch, sửa từng câu và lưu bản dịch hoặc bản song ngữ. Với dịch vụ yêu cầu khóa API, nhập khóa trong phần cấu hình của dịch vụ. |
| Xóa chữ | Khoanh vùng phụ đề cũ để phục hồi nền. Có thể chèn chữ tiếng Việt theo chuyển động và lưu bản nháp để chỉnh lại. Xem [hướng dẫn xử lý chữ chuyển động](docs/chu-dong.md). |
| Lồng tiếng | Nạp video và phụ đề, phân vai, nghe thử giọng từng nhân vật rồi xuất âm thanh hoặc video. |
| Tự động | Thêm nhiều video vào hàng đợi, chọn các bước cần chạy và dừng để duyệt bản dịch trước khi ghép nếu cần. |

### Nhận diện chữ và giọng nói bằng CPU

Cài các thư viện sau nếu muốn thử RapidOCR và Whisper trên máy không có GPU NVIDIA.

```powershell
.\venv\Scripts\python.exe -m pip install "rapidocr>=3.9,<4" onnxruntime faster-whisper
```

### Môi trường AI cho máy có GPU NVIDIA

Để thử các chức năng nặng như phục hồi nền và lồng tiếng, có thể dùng bộ thư viện đóng gói trong [dong_goi/requirements.txt](dong_goi/requirements.txt). Bộ này dùng PyTorch CUDA 12.8, ONNX Runtime GPU và có cả công cụ dựng bộ cài. Dùng môi trường riêng để giữ nguyên bản chạy cơ bản. Kiểm tra `nvidia-smi` nhận đúng GPU trước khi cài.

```powershell
nvidia-smi
py -3.12 -m venv venv-ai
.\venv-ai\Scripts\python.exe -m pip install -r .\dong_goi\requirements.txt
.\venv-ai\Scripts\python.exe -m pip check
.\venv-ai\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
.\venv-ai\Scripts\python.exe -m src.desktop.main
```

Kết quả `True` cho biết PyTorch nhận GPU. Khi dùng môi trường này, mở ứng dụng bằng lệnh cuối trong khối trên. `start.bat` mặc định chọn `venv`.

## 4. Xử lý lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| PowerShell không nhận `git` hoặc `py` | Mở lại PowerShell sau khi cài. Dùng `py -0p` để kiểm tra máy đã có Python 3.12 chưa. |
| Không tìm thấy `venv\Scripts\python.exe` | Chạy `Get-Location` và `Test-Path .\start.bat`. Nếu kết quả là `False`, chuyển vào thư mục dự án. Nếu chưa tạo môi trường, chạy lại bước tạo `venv`. |
| `No module named src` | Chạy lệnh có `-m src.desktop.main` tại thư mục gốc. Tránh chạy trực tiếp tệp `src\desktop\main.py`. |
| Thiếu thư viện hoặc cửa sổ đóng ngay | Mở bằng PowerShell để đọc dòng lỗi cuối. Chạy lại lệnh cài thư viện của đúng môi trường rồi kiểm tra bằng `-m pip check`. |
| Giao diện mở được nhưng chức năng AI báo thiếu mô hình | Kiểm tra thư viện ở mục 3, kết nối mạng và dung lượng ổ đĩa. Thử lại với một đoạn video ngắn. |
| GPU hết bộ nhớ | Đóng các ứng dụng đang dùng GPU, giảm độ phân giải video thử hoặc chọn CPU nếu công cụ hỗ trợ. |

## 5. Dành cho người phát triển

| Đường dẫn | Nội dung |
|---|---|
| `src/desktop/main.py` | Khởi tạo cửa sổ chính và thanh điều hướng |
| `src/desktop/ui/` | Giao diện và thao tác của từng công cụ |
| `src/core/` | Cấu hình, xử lý video, phụ đề và xuất tệp |
| `src/ai_engines/` | Nhận diện chữ, dịch, xử lý giọng nói và lồng tiếng |
| `test/` | Kiểm thử tự động |
| `dong_goi/` | Cấu hình dựng bản cài Windows |

### Xử lý video bằng dòng lệnh

Sau khi cài môi trường AI, dùng `--help` để xem các chế độ hỗ trợ. Thay tên tệp ví dụ bằng đường dẫn video của bạn.

```powershell
.\venv-ai\Scripts\python.exe -m src.core.main --help
.\venv-ai\Scripts\python.exe -m src.core.main -i ".\video_goc.mp4" -o ".\ket_qua.mp4" --inpaint-mode lama
```

Dùng `-c ymin ymax xmin xmax` để giới hạn vùng phụ đề. Có thể lặp lại `-c` cho nhiều vùng.

### Tạo bản phát hành

Để dựng cục bộ, cài [bộ thư viện đóng gói](dong_goi/requirements.txt) trong môi trường mang tên `venv` ở một bản sao riêng của dự án rồi chạy `scripts\build.bat`. Khi phát hành qua GitHub, cập nhật `VERSION` trong `src/core/config.py`, gộp vào `main` và đẩy thẻ phiên bản tương ứng. Kiểm tra bản nháp trên [trang phát hành](https://github.com/PVM-05/Sakai-Studio/releases) trước khi công bố.

## Giấy phép

Mã nguồn dự án sử dụng [giấy phép MIT](LICENSE). Các mô hình bên thứ ba có điều khoản riêng. ProPainter và OmniVoice chỉ dùng cho mục đích phi thương mại. Chỉ xử lý và xuất bản nội dung bạn có quyền sử dụng.
