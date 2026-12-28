# Ca sử dụng và kịch bản ngoại lệ

## Bản đồ tác nhân

Người biên tập khởi tạo tác vụ và quyết định bản dịch cuối. Dịch vụ ngoài chỉ tham gia khi chọn công cụ cần mạng. Bộ nhận diện và tổng hợp giọng có thể chạy nội bộ. Sơ đồ dùng Mermaid để biểu diễn quan hệ giữa tác nhân và chức năng.

~~~mermaid
flowchart LR
  E[Người biên tập]
  subgraph S[Sakai Studio]
  A([UC01 Chọn nguồn và đoạn])
  B([UC02 Trích SRT])
  C([UC03 Nạp phụ đề])
  D([UC04 Hiệu đính])
  F([UC05 Dịch theo lô])
  G([UC06 Lưu SRT])
  H([UC07 Bàn giao lồng tiếng])
  I([UC08 Xử lý tự động])
  J([UC09 Tải nguồn])
  K([UC10 Cấu hình])
  end
  E --- A & B & C & D & F & G & H & I & J & K
  J --- W[Nguồn video trực tuyến]
  F --- T[Dịch vụ dịch đã chọn]
~~~

## UC01 · Chọn nguồn và đoạn xử lý

**Tiền điều kiện** Có video đọc được. **Kích hoạt** Thêm tệp hoặc thả video vào Xóa chữ.

1. Chọn tệp trong hàng đợi, kiểm tra ảnh và tổng số khung.
2. Giữ Shift và kéo trên timeline, hoặc đặt lần lượt điểm đầu và cuối.
3. Đọc mốc hiện trên thanh trạng thái, thử hoàn tác rồi làm lại.

**Ngoại lệ** Kéo ngược sắp lại hai đầu. Chuyển clip đặt lại lịch sử thao tác. **Kết quả** Các khoảng thuộc về tác vụ đang chọn. Đoạn này giới hạn xử lý vùng ở Xóa chữ, không mặc nhiên cắt video cho Trích xuất.

## UC02 · Trích xuất và chuyển sang dịch

**Tiền điều kiện** Có clip, bộ nhận diện khả dụng và nơi lưu ghi được.

1. Trong Xóa chữ, mở Thêm và chọn trích phụ đề từ video này.
2. Chọn phương pháp, ngôn ngữ và vùng nếu cần. Chạy trích xuất.
3. Chọn tác vụ hoàn tất và mở Dịch SRT.

**Ngoại lệ** Nếu nguồn mất hoặc bộ nhận diện lỗi, hiển thị lỗi và cho thử lại. Nếu trùng tên, dùng tên mới. **Kết quả** Đúng cặp video và SRT được chuyển tới UC03.

## UC03 · Nạp phụ đề

**Tiền điều kiện** Không có lượt dịch đang chạy. **Kích hoạt** Ctrl+O tại Dịch phụ đề, kéo tệp hoặc nhận từ UC02.

1. Đọc tệp, giải mã văn bản và phân tích mốc thời gian.
2. Chỉ thay danh sách khi đã đọc được câu hợp lệ.
3. Đặt lại tìm kiếm, lọc câu trống, tiến độ và cập nhật nguồn.

**Ngoại lệ** Hủy chọn hoặc tệp lỗi giữ nguyên dữ liệu. **Kết quả** Bảng sẵn sàng. Tệp độc lập không giữ video của phiên trước.

## UC04 · Tìm và hiệu đính

**Tiền điều kiện** Có ít nhất một câu. Đang ở trạng thái cho phép sửa.

1. Nhấn Ctrl+F, nhập chuỗi, chọn thêm Chỉ hiện câu trống khi cần.
2. Dùng Enter hoặc F3 để di chuyển, Shift+F3 để lùi.
3. Nhấp đúp cột bản dịch, sửa và xác nhận. Kiểm tra hai bộ đếm.
4. Nếu không còn hàng, chọn Bỏ bộ lọc để trở lại toàn bộ tệp.

**Ngoại lệ** Không khớp từ khóa và đã dịch hết là hai thông báo khác nhau. **Kết quả** Dữ liệu thay đổi ở đúng một câu. Sửa câu cuối có thể làm nó biến mất khỏi danh sách đang lọc nhưng vẫn được xuất.

## UC05 · Dịch, dừng và tiếp tục

**Tiền điều kiện** Có câu và đã cấu hình bộ dịch.

1. Chọn cặp ngôn ngữ, bộ dịch và trạng thái Giữ bản dịch đã có.
2. Chạy dịch, theo dõi tiến độ. Nếu cần, tạm dừng rồi tiếp tục.
3. Khi kết thúc, rà câu còn trống bằng UC04.

**Ngoại lệ** Dừng hoặc lỗi dịch giữ nhóm đã hoàn thành. Không đổi nguồn khi đang chạy. **Kết quả** Có thể tiếp tục phần còn thiếu hoặc lưu bản hiện có.

## UC06 · Lưu sản phẩm phụ đề

**Tiền điều kiện** Có dữ liệu và không đang dịch.

1. Chọn Lưu bản dịch hoặc xuất song ngữ trong menu.
2. Chọn đích. Ứng dụng kết xuất tất cả câu, ghi UTF-8 và xác nhận ghi bằng QSaveFile.
3. Đọc lại tệp, so số câu và mốc thời gian.

**Ngoại lệ** Hủy hộp thoại không ghi. Lỗi ghi báo thất bại. **Kết quả** Tệp dùng được độc lập với bộ lọc hiện tại.

## UC07 · Chuyển sang lồng tiếng

**Tiền điều kiện** Có câu và quá trình dịch đã dừng.

1. Chọn chuyển sang lồng tiếng trong menu xuất.
2. Kiểm tra số câu và nguồn, bổ sung video nếu cần.
3. Mở Nhân vật và Phụ đề để kiểm tra phân vai trước khi tạo giọng.

**Ngoại lệ** Video không tồn tại thì bỏ liên kết. Không có câu thì không cho chuyển từ Dịch. **Kết quả** Bản sao danh sách nằm trong phiên lồng tiếng. Ca này kết thúc trước bước tạo âm thanh.

## UC08 · Thêm vào luồng tự động

**Tiền điều kiện** Clip còn tồn tại, công cụ đích không bận. **Luồng** Thêm vào hàng đợi Tự động, kiểm tra thứ tự, chọn duyệt phụ đề, chạy khi sẵn sàng. **Ngoại lệ** Trùng đường dẫn không thêm bản thứ hai. **Kết quả** Có hàng đợi hợp lệ. Khi nghiệm thu xuất thật cần kiểm tra riêng âm thanh, thời lượng và trạng thái từng tệp.

## UC09 · Lấy nguồn trực tuyến

**Tiền điều kiện** Có liên kết được phép tải. **Luồng** Dán liên kết, phân tích, chọn chất lượng và nơi lưu, tải và mở tệp hợp lệ. **Ngoại lệ** Khi link đổi phải phân tích lại. Tải lỗi không mở tệp cũ. **Kết quả** Đường dẫn cục bộ dùng được cho UC01.

## UC10 · Cấu hình và quay lại

**Tiền điều kiện** Đang ở một công cụ. **Luồng** Mở Cài đặt nâng cao, tìm “ngon ngu”, xóa bộ lọc, xem Cấu hình MMO và chọn Quay lại. **Ngoại lệ** Từ khóa không khớp hiện hướng dẫn xóa bộ lọc. **Kết quả** Công cụ trước đó cùng bước đang làm được khôi phục.
