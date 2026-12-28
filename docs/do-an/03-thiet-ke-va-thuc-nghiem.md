# Thiết kế và thực nghiệm

## 1. Tổ chức hệ thống

~~~mermaid
flowchart TB
    A[Thanh công cụ và cửa sổ Qt] --> B[Trích xuất]
    A --> C[Dịch phụ đề]
    A --> D[Lồng tiếng]
    A --> E[Xóa chữ]
    A --> F[Tự động]
    B -->|SRT và đường dẫn video| C
    C -->|Các câu đã duyệt| D
    C -->|Ghi UTF-8| G[(Tệp SRT)]
    B --> H[Nhận diện chữ hoặc giọng nói]
    C --> I[Bộ dịch cục bộ hoặc từ xa]
    E --> J[Phục hồi vùng ảnh]
    F --> H & I & J
    D --> K[Tổng hợp giọng và ghép âm thanh]
~~~

Cửa sổ trong `src/desktop/main.py` chọn công cụ và chuyển nguồn. `src/desktop/ui/tools_interface.py` chứa các trang tải, trích xuất, dịch và xóa chữ. Mỗi trang giữ trạng thái riêng. Trong màn hình dịch, `subtitle_blocks` giữ dữ liệu nghiệp vụ. Bảng Qt là phần trình bày có thể ẩn hàng. Mô hình dịch thuộc `src/ai_engines/translator.py`. Bộ xuất nhận danh sách gốc nên việc lọc không được làm mất câu.

## 2. Trình tự hiệu đính và xuất

~~~mermaid
sequenceDiagram
    actor E as Biên tập viên
    participant U as TranslationInterface
    participant B as subtitle_blocks
    participant T as Bảng Qt
    participant F as QSaveFile
    E->>U: Nhập từ khóa
    U->>B: Đối chiếu câu gốc và bản dịch
    U->>T: Ẩn hoặc hiện hàng và cập nhật số lượng
    E->>T: Sửa bản dịch ở hàng i
    T->>U: cellChanged(i, 3)
    U->>B: Cập nhật câu i
    U->>T: Xét lại hàng i và hai bộ đếm
    E->>U: Lưu bản dịch
    U->>B: Lấy tất cả câu theo thứ tự gốc
    U->>F: Ghi UTF-8 và commit
    alt Ghi thành công
        U-->>E: Đã lưu
    else Lỗi ghi
        U-->>E: Báo lỗi và giữ phiên chỉnh sửa
    end
~~~

## 3. Vấn đề và giải pháp

Trước thay đổi, sự kiện sửa cột bản dịch gọi lại hàm lọc tất cả hàng. Với n câu, mỗi lần gõ xong một ô dẫn đến n lần kiểm tra chuỗi và tương tác với Qt. Thay đổi một ô không làm thay đổi từ khóa hay nội dung các câu còn lại. Có thể tận dụng tính chất đó để cập nhật cục bộ.

Gọi V là số câu hiện, M là số câu trống. Trước khi sửa, lưu hai cờ của hàng i. Sau khi cập nhật nội dung và xét lại điều kiện lọc, cập nhật theo hiệu của cờ mới và cũ, với đúng bằng 1 và sai bằng 0.

- V mới = V cũ + hiện mới − hiện cũ.
- M mới = M cũ + trống mới − trống cũ.

Ví dụ, bảng có 100 câu, 4 câu trống, bộ lọc chỉ hiện câu trống. Hoàn thành một câu làm V và M cùng giảm từ 4 xuống 3. Khi bỏ bộ lọc, V trở lại 100, M vẫn bằng 3. Nếu hàng đang sửa không đổi trạng thái, cả hai hiệu đều bằng 0.

Số hàng cần xét cho một lần sửa giảm từ n xuống 1. Chi phí so chuỗi vẫn phụ thuộc độ dài câu. Khi đổi từ khóa, đổi tệp hoặc nhận bản dịch hàng loạt, chương trình tính lại toàn bảng. Không suy rộng độ phức tạp này sang việc vẽ và sắp xếp hàng bên trong Qt.

## 4. Thí nghiệm đo thời gian

**Câu hỏi.** Khi tăng kích thước tệp lên 10 lần, thời gian đồng bộ một chỉnh sửa đơn lẻ thay đổi ra sao?

Máy tham chiếu dùng Intel Core i5-12500H, Windows AMD64, Python 3.12.9 và PySide6 6.11.1. Chương trình mở trang dịch Qt offscreen ở 960×600. Mỗi kích thước dùng các câu tổng hợp khác chỉ số, bản dịch ban đầu rỗng, không bật lọc. Sửa 110 hàng đầu, bỏ 10 mẫu làm nóng. Đo bằng perf_counter_ns từ trước đến sau setText tại cột bản dịch. p95 là mẫu thứ 95 trong 100 giá trị tăng dần.

| Số câu | Trung vị trước (ms) | Trung vị sau (ms) | p95 trước (ms) | p95 sau (ms) |
|---:|---:|---:|---:|---:|
| 500 | 0,2988 | 0,0092 | 0,3304 | 0,0125 |
| 2.000 | 1,2062 | 0,0089 | 1,3704 | 0,0118 |
| 5.000 | 3,0554 | 0,0092 | 4,6011 | 0,0502 |

Ở 5.000 câu, chênh lệch trung vị là 3,0462 ms mỗi lần sửa. Khi số hàng tăng 10 lần, trung vị cũ tăng khoảng 10,2 lần. Trung vị mới gần như không thay đổi ở độ chính xác báo cáo. Sau mỗi phép đo, số câu đã có bản dịch bằng 110. p95 mới tại 5.000 câu dưới ngưỡng kỹ thuật đề xuất 1 ms trong lần đo này.

**Giới hạn.** Đo một lượt cho mỗi phiên bản trên cùng máy. Đoạn đo kết thúc trước khi hàng đợi vẽ bất đồng bộ hoàn tất. Không đo nhập liệu thực, cuộn, lọc toàn bảng, suy luận AI, thời gian xuất hay mức hài lòng. Chưa đủ dữ liệu để kết luận người dùng nhận thấy khác biệt. Cần lặp ít nhất năm phiên, đổi thứ tự trước và sau và ghi độ phân tán.

**Tái hiện.** Trong PowerShell ở thư mục gốc chạy lệnh sau. Để đo đối chứng, dùng bản trước khi tối ưu trong thư mục riêng và chép cùng script sang đó. Hàm xử lý chỉnh sửa ở mốc baaad0d dùng lại cách quét toàn bảng. Cây làm việc khi đo trước đã chứa các thay đổi giao diện chưa commit nên mốc này chỉ là đối chứng gần nhất.

~~~powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = "1"
.\venv\Scripts\python.exe scripts/benchmark_subtitle_edit.py
~~~

[Script đo](../../scripts/benchmark_subtitle_edit.py) · [Kết quả gốc dạng CSV](ket-qua.csv) · [Mã màn hình dịch](../../src/desktop/ui/translation_interface.py)

## 5. Kế hoạch đánh giá mở rộng trước bảo vệ

| Câu hỏi | Tập thử đề xuất | Chỉ số và cách so sánh |
|---|---|---|
| Phụ đề có toàn vẹn không? | 30 SRT có dấu, nhiều dòng, mốc trùng, câu trống và tệp lỗi | So số câu, thứ tự, thời gian, nội dung khi ẩn 0%, 50%, 100% hàng. Ghi từng sai lệch |
| Người dùng có hiệu đính nhanh hơn không? | 6–10 người, hai bộ câu tương đương, đảo thứ tự hai bản | Đo từ lúc mở SRT đến lúc lưu đúng. Ghi thời gian, số thao tác, lỗi bỏ sót và nhận xét. Báo trung vị theo người |
| Khâu trích xuất chính xác đến đâu? | 12 clip tự quay hoặc được phép dùng, chia chữ tĩnh, chữ động và nền phức tạp | Tạo đáp án thủ công. Tính tổng số ký tự thay, xóa, chèn chia tổng ký tự chuẩn. Báo riêng sai lệch mốc đầu và cuối |
| Video đầu ra có dùng được không? | Clip ngang và dọc, có tiếng và không tiếng, nguồn ngắn và dài | Giải mã toàn bộ, đối chiếu thời lượng, luồng tiếng và xem vùng phục hồi qua các khung chuyển cảnh |

Đây là thiết kế thí nghiệm tiếp theo. Chưa có số liệu người tham gia, độ chính xác nhận diện hay chất lượng video từ các tập thử trên.
