# Rà soát Sakai Studio ngày 16/12/2026

## Mục đích và cách vận hành

Sakai Studio giúp người biên tập chuyển video sang ngôn ngữ khác. Ứng dụng có thể lấy lời thoại từ chữ trên khung hình hoặc âm thanh, dịch và sửa từng câu, phục hồi nền bị phụ đề che, phân vai, tạo giọng và ghép kết quả. Người dùng chọn từng công cụ khi cần kiểm soát từng công đoạn hoặc dùng thẻ Tự động để xử lý tuần tự nhiều video.

| Thành phần | Trách nhiệm | Điểm cần chú ý |
| --- | --- | --- |
| `src/desktop/main.py`, `ui/tools_interface.py` | Cửa sổ chính, điều hướng và phối hợp các thẻ | Tải video là công cụ riêng. Thẻ Tự động nhận tệp cục bộ. |
| `ui/auto_pipeline_interface.py` | Lập hàng đợi, nhận diện chữ, dịch và xóa chữ song song, duyệt, ghép hình và âm thanh | Tùy chọn lồng tiếng và tình trạng phụ đề quyết định có chạy tổng hợp giọng hay không. |
| `src/core/main.py`, `processor.py`, `tools/` | Quản lý tiến trình, vùng chọn, theo dõi, phục hồi nền và kiểm tra đầu ra | Cần phân biệt hoàn thành, hoàn thành một phần, lỗi và hủy. |
| `src/ai_engines/` | Nhận diện chữ và giọng nói, dịch, phân vai, tạo giọng và tái tạo hình | Kiểm thử bằng dữ liệu giả lập chưa đo được chất lượng của từng mô hình. |
| `src/video_ops/` | Giải mã, mã hóa, ghép luồng, hiệu ứng và xuất dữ liệu dựng phim | Cần thử tệp thật với âm thanh, tỉ lệ khung và tốc độ khung khác nhau. |
| `src/core/cli.py` | Chạy tác vụ từ dòng lệnh, quản lý điểm khôi phục | Luồng này có thể hoạt động độc lập với cửa sổ Qt. |

## Các lỗi đã tái hiện

- Trình xem trước vẫn giữ hình, thời gian hoặc vùng chọn khi đổi sang nguồn trống. Khi tạm dừng, tua đến khung khác chỉ đổi đồng hồ trên thẻ Tự động.
- Tệp hỏng có thể được coi là sẵn sàng xử lý. Hàng đợi có thể thay đổi trong lúc tác vụ đang chạy.
- Tệp phụ đề không có câu hợp lệ có thể thay thế bản dịch đang sửa. Tệp hợp lệ mới có thể bị bộ lọc cũ che mất nội dung.
- Hàng đợi tải trống hoặc tải lỗi vẫn có thể báo thành công.

## Phần dùng chung và phần còn cần kiểm tra

Đã dùng chung mã nạp và tua video cho Tự động và Trích xuất. Chọn tệp, chọn thư mục, kéo thả và sửa hàng đợi cùng cập nhật một trạng thái. Hoàn tác và làm lại dùng chung cách lưu và khôi phục vùng chọn.

Phân tích cây cú pháp phát hiện hàm chuyển mốc thời gian giống nhau trong `speaker_diarization.py` và `visual_speaker_verifier.py`. Các biến thể STTN cũng có mã khởi tạo trọng số và tạo mặt nạ giống nhau. Nên kiểm tra cách nạp trọng số và các điểm nhập mô-đun trước khi gộp mã mô hình.

Mỗi lần tua khi tạm dừng vẫn mở lại bộ giải mã. Cần đo trên video dài trước khi cân nhắc giữ bộ giải mã trong bộ nhớ. Kiểm tra đầu hàng đợi chỉ xác nhận khung đầu tiên. Tệp hỏng ở giữa vẫn có thể gây lỗi khi xử lý.

## Kỹ năng trong kho mã

Đã kiểm kê 26 thư mục kỹ năng. Các kỹ năng giao diện, kiểm thử Qt, xử lý video và phân vai có hướng dẫn riêng cho dự án. Các kỹ năng thuộc nhóm caveman có phạm vi chồng lấn về cách viết và rà soát, nhưng `.agents/AGENTS.md` còn tham chiếu trực tiếp đến chúng. Giữ nguyên các kỹ năng để tránh làm hỏng cấu hình đang dùng. Chỉ mục dòng cũ có thể sai sau khi sửa các tệp dài. Nên truy vấn trực tiếp theo tên hàm bằng `.agents/skills/code-index/scripts/build_code_index.py --query`.

## Kiểm tra thủ công khi phát hành

1. Thử màn hình nhỏ, chế độ sáng và tối. Kiểm tra các nút chọn nguồn và bắt đầu xử lý có thể tiếp cận bằng cuộn.
2. Nạp hai video khác tỉ lệ. Tua khi tạm dừng, vẽ vùng chọn, chuyển nguồn và kiểm tra hoàn tác không phục hồi vùng của video trước.
3. Thử tải một liên kết hợp lệ và một liên kết lỗi. Đối chiếu số lượng thành công, thất bại và tệp trên đĩa.
4. Thử video có chữ và âm thanh, bật duyệt bản dịch rồi xuất với lồng tiếng bật và tắt. Kiểm tra đồng bộ hình, tiếng, thời gian phụ đề và khả năng hủy.

## Kết quả kiểm chứng

Cả 527 kiểm thử trong 38 tệp thuộc thư mục `test` đều đạt khi chạy lần lượt trong ba tiến trình riêng. Có 16 cảnh báo, trong đó có thư viện cũ và cách lấy tọa độ chuột của Qt. Đã kiểm tra cú pháp 295 tệp Python thuộc `src` và `test`.

- Nhóm 1 có 56 ca trong `test_packages_1_2_3_improvements.py`, `test_subtitle_and_logo_remover.py` và `test_review_fixes_and_adaptive_tracker.py`. Kiểm thử xác nhận trộn hai nền đồng màu không làm sai lệch độ sáng ở bốn mức làm mềm viền. Trước khi sửa, sai lệch một mức sáng có thể khiến bước phục hồi chạy thừa một lượt.
- Nhóm 2 có 49 ca trong các tệp từ `test_subtitle_ui_ux.py` trở đi theo tên, chạy theo thứ tự tên giảm dần.
- Nhóm 3 có 422 ca trong các tệp còn lại.

Dùng Python trong môi trường ảo của dự án, nhập Torch trước Qt, đặt `SAKAI_TESTING=1`, `QT_QPA_PLATFORM=offscreen`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` và giới hạn Torch, OpenCV, OpenMP, MKL, OpenBLAS ở hai luồng. Đã kiểm tra thêm bố cục Tự động bằng Qt trên Windows ở kích thước 1180 × 780.

Lần chạy chung trước đó phát sinh lỗi truy cập bộ nhớ trong lúc thu gom đối tượng tại `_release_detect_cache`. Chưa xác định nguyên nhân gốc. Kết quả trên chỉ xác nhận cách chạy tách nhóm. Chưa thử tải video qua mạng hay kiểm định chất lượng hình và tiếng của toàn bộ quy trình trên video thực tế.

## Đợt cải tiến tiếp theo

Kết quả mới nhất trên Windows là **533/533 kiểm thử đạt** trong một tiến trình, mã thoát 0, thời gian 287,66 giây và 10 cảnh báo. Lần này sử dụng cùng các biến môi trường và giới hạn luồng ở trên, chạy toàn bộ thư mục kiểm thử mặc định. Trước khi sửa, tiến trình từng sập khi tạo thành phần Qt. Sau khi dọn cửa sổ theo từng ca, nhật ký chỉ ra các lệnh hẹn giờ truy cập nút và thanh trượt đã bị xóa. Đã thay chúng bằng khởi tạo trực tiếp. Một lần chạy thành công chưa đủ để khẳng định mọi lỗi bộ nhớ đều đã hết.

- Thẻ Tải video có nút **Xếp lại** cho video lỗi hoặc đã hủy. Nút chỉ đưa các mục này về trạng thái chờ. Video đã tải thành công được giữ nguyên. Khi ổ đĩa thiếu dung lượng, mục chưa tải vẫn ở trạng thái chờ để có thể tiếp tục sau khi dọn ổ đĩa.
- Hủy giữa hai lượt tải rồi bắt đầu lại không còn kích hoạt lệnh chuyển mục cũ. Nhật ký được giữ xuyên suốt một lượt tải.
- Khi tạm dừng trên thẻ Tự động và Trích xuất, kéo thanh thời gian chỉ giải mã khung hình khi thả chuột. Thanh trượt dùng chung chỉ phát một tín hiệu kết thúc kéo.
- Chế độ giao diện tự động dùng tín hiệu đổi màu của Qt. Chọn sáng hoặc tối thủ công được tôn trọng khi hệ điều hành đổi màu. Bộ theo dõi được ngắt lúc đóng cửa sổ.
- Kiểm thử tải video dùng tín hiệu mô phỏng. Chưa thực hiện tải qua mạng hoặc kiểm tra thay đổi giao diện bằng cách đổi cài đặt Windows thật.

## Tải video, trích xuất và chuyển phụ đề sang thẻ Dịch

Kết quả đợt này là **547/547 kiểm thử đạt** trong một tiến trình, mã thoát 0, thời gian 206,70 giây và 10 cảnh báo. Đã bổ sung 14 kiểm thử trong `test/test_media_handoff.py`. Một kiểm thử dùng yt-dlp thực để tải video MP4 tự tạo qua máy chủ HTTP cục bộ và đối chiếu từng byte. Chưa kiểm tra dịch vụ trực tuyến bên ngoài. Các ca lỗi nhận diện dùng mô hình mô phỏng.

- Đọc đường dẫn sau khi tải và chuyển định dạng. Tệp rỗng, bị thiếu hoặc là thư mục không được báo thành công. Nếu tệp bị di chuyển sau khi tải, ứng dụng cảnh báo khi mở lại.
- Tách dữ liệu phiên Trích xuất khỏi Xóa phụ đề. Phiên cũ vẫn nằm nguyên ở vị trí cũ vì chưa có thông tin xác định thẻ đã tạo phiên. Có thể khôi phục danh sách trích xuất mới nếu còn video đang chờ trên máy.
- Vùng nhận diện, tệp phụ đề và nút chuyển sang thẻ Dịch đi theo từng video. Thẻ Trích xuất tự đánh số tệp trùng tên để bảo vệ bản đã sửa. Chính sách này chỉ áp dụng cho tệp SRT do thẻ Trích xuất tạo.
- Khi không đọc được nguồn hoặc mô hình gặp lỗi, hàng đợi tiếp tục với tác vụ kế tiếp. Khi người dùng hủy, tác vụ về trạng thái chờ.

## Dịch phụ đề và chuyển sang lồng tiếng

- Khi chuyển từ Trích xuất, thẻ Dịch giữ liên kết với video gốc cho đến khi mở một tệp phụ đề khác. Tên tệp được giữ ở đầu thẻ. Mở tệp SRT UTF-16 có dấu BOM giữ được dấu tiếng Việt.
- Mặc định ứng dụng giữ bản dịch đã có. Có thể bỏ chọn để dịch lại toàn bộ. Khi dừng hoặc gặp lỗi, các nhóm câu đã hoàn thành vẫn nằm trong bảng. Bản sửa chỉ được giữ trong phiên hiện tại. Hãy lưu trước khi đổi tệp.
- Bộ lọc câu trống kết hợp với ô tìm kiếm. Số câu trống tính trên cả tệp. Khi đang dịch, ứng dụng khóa thay đổi tệp, chỉnh sửa, xuất và chuyển sang lồng tiếng. Hai chế độ lưu dùng chung QSaveFile và xuất cả những hàng đang ẩn.
- GGUF, MarianMT và LLM báo lỗi khi không dịch được, thay vì tự gửi nội dung sang Google Dịch. Cấu hình Ollama thiếu địa chỉ dùng địa chỉ mặc định cục bộ. Khóa OPENAI_API_KEY trong môi trường chỉ tự điền cho địa chỉ API OpenAI mặc định.
- Kiểm tra trực quan thẻ Dịch trên Windows ở 940 × 580 với dữ liệu mẫu, cả lúc chờ và đang dịch. Kiểm thử lỗi nhà cung cấp dùng mô phỏng, chưa đánh giá chất lượng dịch của mô hình thật hoặc thử với khóa dịch vụ thật.

Kết quả cuối đợt này là **568/568 kiểm thử đạt** trong 302,52 giây, mã thoát 0, còn 10 cảnh báo. Đã bổ sung 21 trường hợp kiểm thử. Lượt chạy dùng Qt offscreen và bật chế độ ngoại tuyến của Hugging Face và Transformers.

## Chất lượng xóa phụ đề khi máy quay chuyển động

- Sửa ước lượng chuyển động để OpenCV không sửa trực tiếp ảnh xám dùng chung. Loại vùng chữ khỏi phép ước lượng, kiểm tra màu nền sau căn chỉnh và loại các điểm nội suy chạm chữ hoặc ra ngoài ảnh. Khi chữ đứng yên nhưng máy quay lia, có thể lấy lại một phần nền thật.
- Các khung không lộ thêm nền sẽ không chiếm chỗ của khung sạch. Chỉ khôi phục điểm có đủ mẫu đồng thuận về màu. Điểm chưa chắc chắn vẫn được gửi cho mô hình. Bước làm mượt dùng mặt nạ từng khung và giảm trọng số tại các biên chuyển động.
- Kiểm tra hình dạng chữ trước khi giãn vùng ghép Poisson. Chuyển sang ghép mềm khi có nhiều nét rời hoặc khi phép ghép làm lệch màu quá mức. Giữ lại nền thật sau bước sửa chữ sót và làm nét.
- Đã chạy Big-LaMa có sẵn trên RTX 4050, không thay trọng số. Cảnh tổng hợp từ hàm `panning_sample` trong `test/test_temporal_subtitle_detail.py` có 7 khung 320 × 160, máy quay lia 4 px mỗi khung. Nền đối chứng không chứa chữ. Đo sau lấy nền thật, Big-LaMa, ghép và làm mượt, trước mã hóa và không qua OCR.
- Với mặt nạ có sẵn, tỷ lệ điểm lấy lại từ nền thật tăng từ 0 lên 43,22%. Sai số tuyệt đối trung bình ba kênh màu trong vùng xóa giảm từ 39,39 xuống 8,26 trên thang 255. Độ lệch lớn nhất bên ngoài mặt nạ giảm từ 95 về 0 trên mẫu này.
- Với chữ trắng có viền đen và hộp tọa độ có sẵn, thử hai mức độ nở và độ mềm biên. Mức 8/8 px đạt sai số trong chữ 18,94 và ngoài chữ 1,60. Mức 2/3 px cho kết quả 20,24 và 1,08. Giữ nguyên mặc định 8/8 vì thu nhỏ mặt nạ bảo toàn nền tốt hơn nhưng làm sai số tại nét chữ tăng trong phép thử.
- Tệp so sánh cục bộ nằm tại `output/so-sanh-xoa-phu-de.html` và `output/so-sanh-mat-na.html`. Các số đo trên chỉ đại diện hai tình huống tổng hợp. Chưa đo video thực tế, chưa chạy suy luận STTN hoặc ProPainter với trọng số thực trong đợt này.

Kết quả cuối đợt xóa phụ đề là **580/580 kiểm thử đạt**, gồm 12 ca mới. Thời gian 269,11 giây, mã thoát 0, còn 10 cảnh báo.

## Rà soát chức năng xóa phụ đề ngày 22/12/2026

- Chế độ STTN mặc định dừng ngay khi tìm thấy phụ đề vì gọi một hàm không tồn tại và truyền sai tham số. Khi có phân đoạn A-B còn thiếu một khai báo nạp hàm. Kiểm thử cũ dùng đối tượng giả nên không phát hiện. Nay kiểm thử dùng bộ hàm thật.
- Sửa lỗi treo khi tệp có ít khung hơn thông tin ghi trong tệp, lỗi khi video không có phụ đề và khi xóa trên ảnh tĩnh. Chỉ tô cọ thì chỉ xóa phần đã tô, không quét chữ toàn khung.
- Thử lại giữ nguyên phân đoạn A-B. Kiểm tra đầu ra tính đúng khi đổi tốc độ phát và không coi chữ ngoài phân đoạn là chữ sót. Ghép phụ đề mới tự chuyển sang bộ mã hóa thường khi bộ mã hóa đồ họa lỗi. Khi ghép không thành công, tác vụ được báo là hoàn thành một phần.
- Đoạn dài được chia theo bộ nhớ còn trống. Lỗi ghi tệp, chẳng hạn khi hết dung lượng, làm tác vụ dừng ngay.
- Thêm bước lấy nền từ khung sạch ngay trước và ngay sau câu chữ trong `clean_plate.py`. Chỉ điền điểm có nền hai phía giống nhau và khớp với vùng xung quanh. Phần còn lại vẫn giao cho mô hình.

Sai số tuyệt đối trung bình tại nét chữ sau mã hóa, đo trên cảnh tổng hợp 640 × 360 gồm 75 khung có nền đối chứng và hộp tọa độ cho sẵn. Đo trước khi nới cửa sổ kiểm tra nền lần cuối.

| Cảnh | OpenCV trước | OpenCV sau | STTN trước | STTN sau |
| --- | --- | --- | --- | --- |
| Đứng yên | 42,86 | 9,11 | 30,28 | 11,66 |
| Có vật di chuyển | 44,01 | 27,06 | 38,39 | 29,97 |
| Máy quay lia | 44,15 | 44,15 | 29,35 | 29,35 |

Đường dẫn trong `Dockerfile` đã theo cấu trúc mã hiện tại nhưng chưa dựng thử ảnh Docker. Kết quả cuối đợt là **651/651 kiểm thử đạt**, gồm 16 ca mới.

## Giao diện Xóa phụ đề ngày 22/12/2026

- Khung hình tự vừa với chỗ trống ở mọi cỡ cửa sổ. Trước đó video bị cắt hai bên khi thu nhỏ và giữ nguyên cỡ nhỏ khi phóng to.
- Các công cụ quét chữ, cọ vẽ, vùng bảo vệ và bám đuổi nằm ngay dưới video, có tên đi kèm biểu tượng. Trước đó phải cuộn hết bảng cài đặt mới thấy.
- Có nút đặt điểm đầu, điểm cuối và bỏ giới hạn đoạn, kèm dòng cho biết phần video sẽ được xử lý. Đoạn đã chọn không còn bị lệch một khung so với số khung hiển thị.
- Vùng xóa mặc định cho lần cài mới cao hơn để bao được phụ đề hai dòng.
- Kiểm thử dùng thư mục cài đặt riêng qua biến `SAKAI_CONFIG_DIR`. Trước đó mỗi lần chạy kiểm thử đều ghi đè lên cài đặt và khóa dịch vụ thật.
