# Xóa phụ đề trong Sakai Studio

## Dựng video và chỉnh chữ

Mở video trong **Dựng video**. Bấm **Văn bản** rồi **Thêm chữ tại đầu phát** để tạo một tiêu đề dài 3 giây hoặc đến cuối video nếu thời lượng còn lại ngắn hơn. Nhập nội dung, kéo khung trên hình để đặt vị trí. Tiêu đề mới không xóa chi tiết bên dưới và không dịch chuyển thoại. Bấm **Văn bản** lần nữa để về danh sách OCR.

Với phụ đề đã dịch, bấm trực tiếp câu màu vàng trên timeline. Chọn mẫu **Phim**, **Nổi bật**, **Nghiêng** hoặc **Mảnh**, rồi chỉnh phông, cỡ (50–180%), viền, màu và hiệu ứng. Cỡ 100% vừa khung gốc. Các phần đã cắt từ cùng một dòng có thể dùng nội dung riêng và dùng chung kiểu chữ. **Áp dụng cho mọi dòng Việt hóa** sao chép kiểu sang các dòng ở chế độ Việt hóa, gồm cả dòng đang ẩn bởi bộ lọc. Bấm **Xem kết quả** để kiểm tra nền đã xử lý. Dùng **Ctrl+S** để lưu kiểu chữ vào dự án. Tệp SRT chỉ chứa lời và thời gian.

Các công cụ tải video, trích xuất, dịch tệp, lồng tiếng và chạy tự động nằm trong **Công cụ**. Dùng **Về bàn dựng** hoặc **Ctrl+1** để trở lại dự án.

## Từ SRT và âm thanh đến vùng xóa

1. Vào **Công cụ → Trích xuất phụ đề**, chọn video và ngôn ngữ rồi bấm **Nhận diện SRT**. Hàng trên timeline hiển thị các câu phụ đề. Bấm vào câu để tua đến đầu câu.
2. Bấm **Nhận diện giọng nói** nếu cần đối chiếu lời thoại. Whisper lưu lời thoại vào tệp riêng có đuôi `.voice.srt`. Khi đã có SRT từ hình ảnh, hàng trên giữ nội dung OCR. Dạng sóng bên dưới video lấy từ âm thanh nguồn, bao gồm cả nhạc và tiếng nền. Rê chuột để đọc lời thoại, bấm hoặc kéo để tua theo thời gian.
3. Bấm **Duyệt xóa**. Nếu video chưa có danh sách vùng chữ, ứng dụng quét OCR để tìm vị trí trên hình. Dùng nút **SRT** hoặc **OCR** bên cạnh tiêu đề Timeline để chuyển giữa câu trích xuất và vùng chữ. Bấm vào câu đã khớp để chọn vùng trong danh sách và xem khung hình có chữ. Một câu có thể bị chia thành nhiều vùng, nên kiểm tra cả hàng OCR khi cần.
4. Bấm **Xem kết quả** để đối chiếu với ảnh gốc hoặc **Xem đoạn** để kiểm tra chuyển động. Nếu báo **Chưa khớp vùng chữ**, kiểm tra bằng mắt trước khi khoanh thêm. Lời thoại không tự tạo vùng xóa.

## Cắt và lưu dự án

Sau khi **Duyệt xóa**, dùng timeline trong **Xóa chữ** hoặc **Việt hóa** để dựng. Trong **Việt hóa**, hàng màu vàng nằm trên chữ gốc. Chọn câu vàng để sửa bản dịch ở bảng bên phải. Với câu đã cắt đôi, chọn từng phần trên timeline để sửa riêng.

- Kéo giữa đoạn để di chuyển. Kéo mép vào trong để rút ngắn. Phóng to nếu đoạn quá hẹp. Di chuyển phụ đề đổi mốc SRT và bản dịch. Vùng xóa vẫn bám chữ có sẵn trên hình. Đổi thao tác thành **Giữ** để bỏ xóa chữ gốc.
- Chọn hàng cần chỉnh, đặt đầu phát bằng cách bấm lên video hoặc thước thời gian, rồi bấm kéo cắt hoặc **Ctrl+B**. Bấm biểu tượng thùng rác để bỏ đoạn đã chọn. Mũi tên bên trái nút cắt hoàn tác các chỉnh sửa đoạn trong phiên.
- Để dời lời thoại riêng, chọn **Tách giọng** trong **Xóa chữ** hoặc **Việt hóa**. Lần đầu HDemucs tải khoảng 319 MB. Hàng **Thoại** màu xanh ngọc dùng mốc SRT, hoặc các dòng OCR cần xóa hay dịch nếu chưa có SRT. Hàng **Nền cố định** màu xanh dương giữ nhạc và âm thanh môi trường tại thời điểm gốc. Giọng hát, lời nói và hiệu ứng chồng nhau có thể còn lẫn giữa hai hàng.
- Bấm vào sóng thoại để tua và chọn dòng OCR liên kết. Kéo giữa câu để dời, kéo mép để rút ngắn, dùng **Ctrl+B** để chia. Mốc phụ đề và bản dịch đi cùng thoại. Vùng xóa chữ vẫn ở khung hình gốc. Đoạn kéo tới sẽ thay phần thoại trùng tại đích. Dùng mũi tên hoàn tác nếu kéo nhầm.
- Hai nút **Thoại** và **Nền** bật hoặc tắt từng hàng khi nghe và khi xuất. Nếu chỉ chỉnh âm thanh, bỏ chọn vùng xóa rồi bấm **Chạy**. Khi chưa tách giọng, nút nốt nhạc lấy âm thanh gốc và thao tác cắt sẽ ảnh hưởng cả nhạc nền.
- Dự án đã tách giọng dùng hai tệp WAV lưu trên máy trong `%LOCALAPPDATA%/SakaiStudio/stems`. Nếu mất bộ nhớ đệm, tách giọng lại từ video gốc rồi mở lại dự án.
- Bấm **Ctrl+S** lưu tệp `.sakai.json`. Bấm biểu tượng thư mục ở timeline hoặc **Ctrl+Shift+O** để mở dự án. Tệp lưu các đoạn, liên kết SRT với OCR, vùng chữ, bản dịch, dạng sóng, vị trí phát và mức thu phóng. Giữ video gốc và video nền (nếu có) ở đường dẫn ban đầu. Dự án không chứa dữ liệu video.
- Nút tài liệu trên timeline xuất các câu đang hiển thị ra SRT. Ở **Việt hóa**, câu chưa có bản dịch sẽ dùng chữ gốc. Khi xem theo OCR, chọn **Tất cả** để xuất cả các dòng đang bị lọc.

## Quét và duyệt trước khi xuất

1. Mở **Xóa chữ**, thêm video rồi chọn **Xóa chữ** ở bảng bên phải. Chọn **Theo vùng** khi cần giới hạn vị trí xóa cố định. Chọn **Việt hóa** khi cần chèn bản dịch.
2. Chọn **RapidOCR** hoặc **PaddleOCR** nếu máy đã cài cả PaddleOCR và PaddlePaddle. Bản đóng gói gọn dùng RapidOCR. Một số mô hình cần tải trong lần sử dụng đầu tiên.
3. Chọn ngôn ngữ của chữ trên video. Với tiếng Hàn, Nga, Thái, Ả Rập hoặc tiếng Việt, nên chọn trực tiếp ngôn ngữ để nạp mô hình tương ứng. Tiếng Thái dùng RapidOCR. **Đa ngôn ngữ** dùng mô hình chung và không giới hạn hệ chữ.
4. Để giữ biển hiệu, thử **Phụ đề phía dưới** và bật bảo vệ góc. Có thể khoanh vùng bảo vệ ở **Theo vùng** trước khi quét. Với phụ đề nằm ở giữa hoặc phía trên, chọn **Mọi chữ phù hợp** và duyệt kỹ từng cụm.
5. Bấm **Quét chữ**. Chọn mốc thời gian trên từng dòng để đến khung đầu. Dùng menu ở cuối dòng để đổi giữa **Giữ**, **Xóa**, **Việt hóa** và **Bảo vệ**. Giữ Ctrl để chọn thêm từng dòng hoặc Shift để chọn một dải rồi dùng các nút xử lý chung.
6. Bấm **Xem kết quả** để kiểm tra mép chữ. Bấm **Xem đoạn** để xem lặp khoảng 1,5 giây quanh vị trí đang chọn. Bấm lại để quay về khung ban đầu. Bấm **Chạy** để xuất. Lưu bản nháp trước khi quét lại nếu đã chỉnh tay.

**Giữ** bỏ qua cụm hiện tại. **Bảo vệ** còn ngăn vùng xóa chồng lên cụm đó. **Tắt OCR** ở chế độ theo vùng sẽ xóa toàn bộ vùng khoanh.

## Giữ nguyên biển hiệu

Trong **Xóa chữ → Phụ đề phía dưới**, ứng dụng tìm các câu thay nhau ở cùng một hàng. Chữ di chuyển theo cảnh, thay đổi kích thước rõ rệt, lệch tâm, tồn tại quá 8 giây hoặc thiếu dấu hiệu thay câu có thể được đặt **Giữ**. Rê chuột trên dòng **Cần xem** để biết lý do. Một video chỉ có một câu có thể cần chọn **Xóa** thủ công.

Nếu có biển hiệu ngay trong hàng phụ đề, bật **Duyệt từng dòng trước khi xóa** ở ngay dưới phần chọn phạm vi rồi bấm **Quét chữ**. Mỗi lần quét mới đều bắt đầu với các dòng được giữ. Chỉ chọn **Xóa** cho câu thoại và **Bảo vệ** cho biển hiệu. Khi bật tùy chọn này, **Chạy** chỉ xuất video đang mở. Kiểm tra lại các thao tác đã lưu nếu mở bản nháp cũ.

Trong **Theo vùng → Giảm nhận nhầm**, nút **Quét chữ** đối chiếu nhiều khung hình để gợi ý hàng có nội dung thay đổi. Đây là gợi ý vị trí. Một biển hiệu đi vào vùng đã chọn ở thời điểm khác vẫn có thể bị xóa. Nếu phụ đề che trực tiếp biển hiệu, bảo vệ phần giao nhau có thể để lại nét phụ đề.

## Duyệt kết quả bằng bàn phím

- **Tất cả** hiển thị mọi cụm. **Cần xem** chỉ hiển thị các cụm đang giữ vì chưa chắc là phụ đề. **Xử lý** hiển thị những dòng được đánh dấu xóa hoặc Việt hóa. Bấm nút bánh răng để mở lại phần cài đặt.
- Bấm vào danh sách rồi dùng **↑ / ↓** để di chuyển, **Enter** để đến đầu đoạn, **G** để giữ, **X** để xóa và **B** để bảo vệ. **Ctrl+A** chọn các dòng đang hiển thị. Thao tác hàng loạt bỏ qua các dòng đã bảo vệ. Muốn đổi một dòng được bảo vệ, chọn riêng dòng đó.
- Với chữ lặp lại, mở menu cuối dòng và chọn **Bảo vệ cả … lần xuất hiện**. Lệnh này áp dụng cho toàn video đang mở, kể cả những dòng bị ẩn bởi bộ lọc. Nội dung OCR phải giống nhau sau khi bỏ khác biệt viết hoa và khoảng trắng.
- Bấm **↶** để hoàn tác một lần quyết định trên một hoặc nhiều dòng. Lưu được tối đa 50 thao tác trong danh sách hiện tại. Lịch sử này được xóa khi đổi video hoặc nạp lại danh sách.

## Kiểm tra chuyển động và nền

Với danh sách dài đã phân loại và không còn dòng **Cần xem**, ứng dụng ưu tiên mở **Xử lý**. Timeline lọc theo tab đang chọn. Đổi sang **Tất cả** để tìm logo hoặc biển hiệu cần bảo vệ.

Kiểm tra đầu và cuối mỗi câu, nhất là khi máy quay lia hoặc có người đi ngang hàng chữ. **Giảm nhấp nháy nền** dùng hai khung lân cận để điều chỉnh phần nền phục hồi khi chúng đủ giống nhau. Tắt tùy chọn rồi xem lại cùng đoạn nếu có vệt kéo. Xem trước có thể dùng độ phân giải thấp hơn bản xuất. Hãy kiểm tra cả bản xuất ở kích thước gốc.

## Khi quét sai

| Hiện tượng | Thử điều chỉnh |
| --- | --- |
| Nhầm tên kênh, biển hiệu | Chọn **Giảm nhận nhầm** và giới hạn phạm vi. Mức này yêu cầu điểm nhận dạng từ 0,85 và ít nhất hai chữ cái. |
| Bỏ sót chữ đơn, chữ mờ | Thử **Cân bằng** hoặc **Ưu tiên chữ mờ**. Mức sau nhận từ 0,35 nên cần duyệt thêm. |
| Câu rất ngắn bị bỏ qua | Vào **Tinh chỉnh** và chọn quét từng khung. |
| Sai dấu hoặc nhầm hai ngôn ngữ cùng bảng chữ cái | Kiểm tra chữ gốc và sửa tay trước khi dịch. Bộ lọc hệ chữ không phân biệt chắc chắn các ngôn ngữ dùng chung bảng chữ cái. |
| Đổi ngôn ngữ hoặc bộ lọc sau khi quét | Quét lại để nhận dạng lại và tính lại điểm. Chọn theo bộ lọc chỉ chọn trong danh sách hiện có. |

## Kiểm thử tại máy

Từ thư mục gốc, chạy `.\venv\Scripts\python.exe scripts/manual/verify_removal.py`. Bài thử tự tạo video 24 khung có hai câu tiếng Anh, biển CAFE OPEN ngay trên phụ đề, logo góc và âm thanh. Nó thao tác với giao diện Qt ngoài màn hình, quét bằng RapidOCR, đổi thao tác trên dòng logo, xuất bằng OpenCV, giải mã bằng FFmpeg và kiểm tra từng khung. Nền đơn sắc giúp kiểm tra chữ còn sót. Cần xem thêm video thật để đánh giá nhấp nháy và khả năng khôi phục nền chuyển động.
