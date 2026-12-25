# Xóa phụ đề và Việt hóa chữ động

Mở **Công cụ → Xóa phụ đề**. Mọi việc nằm trên một màn hình, dùng chung video, thanh thời gian, hàng đợi và nút **Chạy**. Ô **Việc cần làm** có ba lựa chọn:

- **Xóa phụ đề theo vùng**. Khoanh vùng chứa phụ đề. Hợp với phụ đề nằm yên một chỗ và xử lý được cả ảnh.
- **Xóa chữ trên cả khung hình**. Tự tìm, bám theo chữ rồi phục hồi nền.
- **Xóa chữ và chèn tiếng Việt**. Làm như trên, dịch rồi chèn tiếng Việt vào đúng vị trí và chuyển động cũ.

Hai lựa chọn sau xử lý lần lượt mọi video đang chờ trong hàng đợi. Kết quả nằm cạnh video gốc hoặc trong thư mục lưu đã đặt, có đuôi `_xoa` hoặc `_vi`. Nếu tên đã có, ứng dụng thêm số ở cuối và không ghi đè. Vùng bảo vệ khoanh ở lựa chọn đầu được giữ suốt video ở cả hai lựa chọn sau. Mỗi video giữ danh sách chữ riêng khi bạn chuyển qua lại trong cùng phiên. Hãy lưu nháp trước khi đóng ứng dụng.

Khi video đã có bản xóa chữ, quét chữ trên bản gốc hoặc mở nháp rồi chọn **Dùng kết quả xóa** để chèn chữ lên bản đó. **Dùng nền đã xóa** cho phép chọn tệp khác. Bình luận chạy ngang của trình phát Bilibili thường nằm ngoài hình ảnh video. Hãy xem tệp gốc trước khi quyết định vùng cần xóa.

## Chữ cần xử lý

- **Chữ Trung và dòng dịch** là mặc định. Dòng nằm sát chữ Trung, chẳng hạn phần tiếng Anh của phụ đề song ngữ, được xóa cùng. Khi chèn tiếng Việt, dòng này chỉ bị xóa và không được dịch thêm lần nữa.
- **Chỉ phụ đề phía dưới** giữ nguyên biểu trưng, biển hiệu và chữ trên quần áo. Lựa chọn này thường nhanh hơn vì ít vùng phải phục hồi.
- **Mọi chữ** xử lý tất cả dòng đọc được, không phân biệt ngôn ngữ.

Phụ đề đứng yên được giữ đúng một vị trí dù nền phía sau chuyển động mạnh. Nếu cùng một câu biến mất tối đa 12 khung ở đúng chỗ đó, ứng dụng coi là lần đọc bị sót do cảnh lóe sáng và xử lý liền mạch.

## Dịch và chèn chữ Việt theo chuyển động

- **Video còn chữ Trung**. Lưu cấu hình ở **Dịch phụ đề**, mở video, chọn **Xóa chữ và chèn tiếng Việt** rồi bấm **Chạy**. Khi chưa có danh sách, ứng dụng quét chữ, chọn kiểu hiển thị theo hình dạng và vị trí, dịch, phục hồi nền bằng phương pháp đang chọn rồi chèn chữ Việt.
- **Đã có bản nháp**. Mở video gắn với nháp rồi bấm **Mở nháp**. Nút **Chạy** dùng các vùng Xóa và Việt hóa đã có, bỏ qua các vùng Giữ và chỉ dịch phần còn thiếu. Với vùng tự khoanh, hãy nhập nội dung tiếng Việt. Nếu đã đủ bản dịch thì không cần cấu hình dịch.
- **Đã có video sạch**. Mở video gốc cùng nháp, sau đó chọn **Dùng nền đã xóa** và chọn video sạch có cùng kích thước, số khung, tốc độ và cùng thứ tự cảnh. Chế độ **Chỉ chèn chữ** giữ nguyên nền. Lưu nháp từ bước này sẽ liên kết nháp với video sạch. Khi mở lại, hãy mở video sạch trước.
- **Chỉnh kiểu chữ**. Chọn một dòng, sửa tiếng Việt, chọn Chữ thường, Hiện dần, Mờ dần, Hiện rồi mờ, Giữ vật tối phía trước, Chữ thu nhỏ hoặc Xoay dọc. Mọi kiểu chỉ chèn chữ và viền trên nền cảnh, kể cả khi mở nháp cũ. Nhập `Giá sốc | 100.000 mác` để chia hai dòng. Dùng **Xem kết quả** để kiểm tra, sau đó bấm **Chạy**.

Nếu có dòng dịch lỗi hoặc còn chữ Hán trong kết quả dịch máy, ứng dụng giữ lại nháp và dừng trước khi ghi video đích. Mở nháp để sửa các dòng còn thiếu. Nội dung OCR được gửi đến dịch vụ đã chọn khi xác nhận dịch trực tuyến.

## Xóa chữ Trung trên toàn video

Mở video, chọn **Xóa chữ trên cả khung hình** rồi bấm **Chạy**. Không cần quét thủ công trước. Tắt **Bỏ qua góc trên trái** nếu video có chữ cần xóa ở đó. Tùy chọn này chỉ lọc vị trí OCR, không phải mặt nạ bảo vệ logo.

Ứng dụng quét mỗi 6 khung, đọc bổ sung mỗi 30 khung và theo dõi chuyển động hai chiều. Nền được phục hồi bằng phương pháp đang chọn. Máy có GPU NVIDIA mặc định dùng **Đẹp nhất · ProPainter**, máy khác dùng **LaMa tiết kiệm**. Mục **Cách quét** dùng cho nút **Quét chữ**. Nút **Chọn chữ Trung** bỏ qua ký tự đơn dễ nhầm với vật thể. Bạn vẫn có thể chọn thủ công. OCR có thể bỏ sót chữ nhỏ, chữ cách điệu hoặc nhận nhầm chi tiết nền.

Nếu đã chỉnh các mốc, mở bản nháp trước khi chạy. Vùng **Xóa** và **Việt hóa** được dùng để xóa theo mốc đã chỉnh. Nội dung dịch được lưu trong nháp nhưng không in lên video. Khi đã có danh sách, ứng dụng chỉ xóa đúng các dòng đó và không quét lại. Các dòng **Giữ** không bị đụng tới.

Sau mỗi đoạn quét tối đa 600 khung, ứng dụng cập nhật một bản nháp mới cạnh video đích. Bấm **Dừng** sẽ giữ lại phần đã quét và giữ nguyên tệp đích. Để rà soát, mở video gốc rồi bấm **Mở nháp**, chỉnh danh sách và bấm **Chạy**.

## Quét và chọn

1. Bấm **Quét chữ**. Chế độ mặc định **Bám hai chiều** đọc ảnh rộng tối đa 832 pixel mỗi 6 khung và khi phát hiện chuyển cảnh. Ứng dụng dò chuyển động cả tới và lui giữa các lần đọc để tìm lại phần đầu của chữ vừa xuất hiện. Chữ nhỏ hoặc xuất hiện ngắn hơn khoảng quét có thể bị bỏ sót. Khi đó hãy chọn **Quét từng khung**.
2. Sau khi quét, các dòng khớp với **Chữ cần xử lý** được đặt sẵn thành **Xóa** hoặc **Việt hóa** theo việc đang chọn. Bấm **Chọn chữ Trung** để chọn các dòng chứa chữ Hán. Nút này bỏ qua cụm nằm sát góc trên trái khi bắt đầu để hạn chế chọn nhầm logo. Kiểm tra lại bảng vì logo ở vị trí khác vẫn có thể được chọn. Bấm cột thời gian để tới đầu đoạn. Giữ Ctrl hoặc Shift để điều chỉnh vùng chọn.
3. Các dòng còn lại ở **Giữ**. **Xóa** chỉ phục hồi nền. **Việt hóa** phục hồi nền rồi chèn bản dịch. Dòng Việt hóa chưa có nội dung sẽ được dịch khi bấm **Chạy**. Để bỏ qua dòng đó, chọn **Giữ**.
4. Có thể sửa phần OCR. Tự nhập tiếng Việt sẽ chuyển dòng sang Việt hóa. Với dịch tự động, lưu cấu hình ở **Dịch phụ đề**, chọn dòng rồi bấm **Dịch các dòng đã chọn**. Hộp xác nhận cho biết dịch vụ sẽ dùng. Chỉ các dòng được chọn chưa có bản dịch và có chữ gốc được gửi dịch. Văn bản trùng nhau trong cùng lần dịch chỉ được dịch một lần. Kiểm tra lại số, tên riêng và ngữ cảnh.

## Chỉnh thời gian và hình dạng

- Kéo thanh thời gian, dùng **Khung trước** và **Khung sau** để đi từng khung. Kéo trong vùng chữ để di chuyển hoặc kéo góc để chỉnh phối cảnh. Thao tác tạo một mốc hiệu chỉnh. Ứng dụng nội suy độ lệch giữa các mốc trên quỹ đạo gốc. **Bỏ mốc** xóa điều chỉnh tại khung đang xem.
- **Khoanh thêm** tạo vùng thủ công ở khung hiện tại. Đi đến khung cuối và bấm **Đặt cuối**. Sau đó quay lại các vị trí chữ đổi hướng, kéo chỉnh từng mốc. Có thể dùng **Đặt đầu** hoặc **Đặt cuối** để cắt các đoạn bị nhận nhầm. Vùng thủ công mặc định chỉ có hiệu lực một khung.
- Nếu vùng chữ trên biển hiệu nghiêng hoặc bị che khuất, kiểm tra riêng lúc bắt đầu, đổi hướng và biến mất. Hãy tách đoạn thủ công khi chữ biến mất hẳn rồi hiện lại. Khung chữ ôm cả phần nền phía trong và có lề 2 pixel. Hai vùng giao nhau vẫn có thể ảnh hưởng nhau, lựa chọn Giữ không tạo vùng bảo vệ tuyệt đối.
- Bản dịch giữ nguyên số dòng khi vùng chữ co giãn. Dùng dấu ` | ` có khoảng trắng hai bên để ngắt dòng chủ động. Nếu chữ quá nhỏ, chọn phông Arial hẹp, rút gọn câu hoặc mở rộng khung.
- Khi chạy **Xóa chữ và chèn tiếng Việt** mà chưa quét trước, ứng dụng ước lượng màu từ nhiều mẫu rồi giữ một màu cho cả cụm. Chọn **Lấy màu** để lấy lại màu ở khung rõ nhất hoặc **Màu** để tự chọn. Nếu đang dùng nền sạch, hãy chọn video gốc khi được hỏi. Có thể chọn phông và bật tắt **Viền chữ**. Khi có đủ mẫu cho chữ thường, ứng dụng so sánh độ tương phản ở hai đầu đoạn để ước lượng hiệu ứng hiện và mờ. Nếu cảnh đổi sáng làm nhận sai, chọn **Chữ thường** để tắt hiệu ứng. Các góc khung điều khiển vị trí, độ nghiêng và tỉ lệ chữ. Phông gốc không được nhận dạng chính xác từ ảnh.

## Sửa cảnh chớp chữ hoặc mất vật thể

1. Tua tới chỗ bị chớp, bấm **Rà chữ sót**. Công cụ đọc từng khung trong khoảng một giây trước và sau vị trí này. Các vùng mới nằm đầu danh sách và được đặt **Giữ** để bạn duyệt. Lượt tự động cũng mặc định giữ các nhận diện chỉ có một ký tự vì chúng dễ trùng với họa tiết.
2. Nếu nền còn chữ Trung và đã có bản dịch, chọn **Xóa** cho vùng mới trên nền sạch. Tùy chọn **Xóa sót** dùng OpenCV để dặm nền trước khi chèn chữ. Nếu thiếu cả bản dịch, nhập tiếng Việt vào vùng mới. Nếu OCR bỏ qua chữ, chọn **Khoanh thêm** và đặt thời gian thủ công.
3. Khi một vật thể bị nhận nhầm, chuyển dòng tương ứng sang **Giữ**. Nếu vùng xóa khác chồng lên nó, khoanh riêng vật thể, đặt thời gian và chọn **Bảo vệ**. Vùng này luôn lấy điểm ảnh từ video đầu vào, kể cả khi chữ Việt che lên. Để khôi phục vật thể đã mất từ lượt xuất trước, cần dùng đầu vào còn vật thể đó.
4. Dùng **Xem kết quả** kiểm tra hai đầu và giữa đoạn, rồi **Lưu nháp** và bấm **Chạy**. Lượt quét tự động có thể nối tối đa hai khung trống khi nội dung và vị trí khớp, trừ khi có cảnh cắt hoặc một nội dung khác tại đó. Phụ đề đứng yên được nối tối đa 12 khung.

## Kiểm tra và xuất

**Nhanh · OpenCV** phù hợp với nền đơn giản. **Chi tiết · LaMa** cần trọng số Big-LaMa, có thể chậm hơn và dùng nhiều bộ nhớ. **LaMa tiết kiệm** gom các vùng chữ gần nhau và giới hạn kích thước ảnh đưa vào mô hình. Cách này giữ độ phân giải video nhưng có thể làm mềm chi tiết trong vùng xóa. Ba chế độ này vẽ bù theo từng khung, có thể nhấp nháy khi có người hoặc vật cử động sau chữ. **Đẹp nhất · ProPainter** đọc nhiều khung liền nhau nên nền ổn định và giữ chi tiết hơn. Chế độ này cần GPU NVIDIA. Trên RTX 4050 với video 1080p, mỗi khung có chữ mất khoảng một giây, nên video dài cần vài giờ. **Xem kết quả** dựng một khung bằng phương pháp đang chọn. Riêng **Đẹp nhất** xem thử bằng LaMa tiết kiệm, nên video xuất ra sẽ đẹp hơn ảnh xem thử. Bấm **Xem gốc** để chỉnh tiếp.

Bấm **Lưu nháp** trước khi đóng. Để tiếp tục, mở cùng video rồi **Mở nháp**. Tệp JSON lưu văn bản, tọa độ, thời gian và lựa chọn của từng dòng. Bản nháp kiểm tra tên, dung lượng và thời điểm sửa video. Không chia sẻ bản nháp nếu nội dung riêng tư.

Video kết quả dùng H.264. Khi FFprobe xác nhận các luồng âm thanh đều là AAC, ứng dụng sao chép trực tiếp âm thanh. Các trường hợp khác dùng bộ mã hóa AAC. Ứng dụng ưu tiên tốc độ khung hình dạng phân số của nguồn nếu khớp với tốc độ OpenCV đọc được. Với video có tốc độ khung hình thay đổi, hãy kiểm tra đồng bộ tiếng sau xuất. Ứng dụng ghi vào thư mục tạm rồi mới thay tệp đích. Có thể bấm **Dừng** trong lúc xử lý. Một lượt suy luận đang chạy có thể cần hoàn thành trước khi dừng.


## Lấy nền thật khi xuất

Trừ **Chỉ chèn chữ**, mọi chế độ đều tìm điểm ảnh nền ở những khung mà chữ đã rời khỏi chỗ đó, bù chuyển động máy quay rồi mới dùng. Ứng dụng nhìn trước tối đa 24 khung và giữ các mốc cũ trong khoảng 60 khung. Video 4K dùng ít khung hơn để tiết kiệm bộ nhớ. Chỗ có người hoặc vật cử động không đủ tin cậy nên được giao cho mô hình đang chọn.

Kết quả đẹp nhất khi vùng chữ ôm sát và phủ đủ viền, bóng chữ. Chữ đứng yên suốt cảnh không để lộ nền thật, nên phần đó luôn do mô hình vẽ lại.

## Giảm nháy khi xuất

Khi dùng **Chỉ chèn chữ**, bật **Ổn định nền** trước khi bấm **Chạy**. Sakai so sánh khung hiện tại với khung liền trước và liền sau trong phần giao của ba vùng chữ. Bộ lọc bỏ qua vùng bảo vệ, vùng đang xóa sót, đầu và cuối cụm chữ, cũng như các điểm có dấu hiệu chuyển động rõ. Bản dịch được vẽ sau bước này. Xem trước một khung không áp dụng bộ lọc. Tùy chọn này dùng cho lần xuất và không lưu trong bản nháp.

Nếu nền đã sạch hoặc có hiệu ứng nhấp nháy cố ý, để tùy chọn này tắt. Nếu còn nét chữ gốc, dùng **Rà chữ sót** và chỉnh vùng xóa trước khi ổn định nền.

Trước khi lấy nền từ khung khác, ứng dụng xét riêng từng đoạn chữ. Nếu nét chữ ở khung đó vẫn y nguyên thì chỗ đó được giao cho mô hình, vì bước nhận diện có thể đã bỏ sót. Khung cuối của mỗi cảnh luôn được đọc chữ. Chữ mờ dần được xóa cả trong những khung mà bước nhận diện chưa đọc ra, tối đa 6 khung mỗi đầu.

Với chữ do máy nhận diện, ứng dụng chỉ xóa nét chữ và viền chữ, không xóa cả khung. Nhờ vậy mép biển hiệu, khuôn mặt hoặc khung cửa nằm giữa các chữ được giữ nguyên. Chữ đen hoặc trắng trên biển màu rực còn được tách theo màu mực để giữ viền màu của biển. Khi chữ quá mờ, bị che hoặc nằm trên nét gạch cùng độ sáng, ứng dụng quay về xóa cả khung. Khung do bạn tự khoanh hoặc đã chỉnh tay luôn được xóa toàn bộ.

Đường viền khung, mép cờ và đốm nền chạy qua khung chữ được giữ lại. Chữ khác màu trong cùng một dòng vẫn được xóa. Chữ trong suốt đổi màu theo nền phía sau cũng được bổ sung khi bước tách nét bỏ trống cả chữ. Nếu tên kênh ở góc bị nhận diện dính vào dòng chữ bên cạnh, ứng dụng tách tên kênh ra khi mục Bỏ qua góc trên trái đang bật và tên đó đã được đọc riêng ở khung trước. Hình nhỏ nằm cùng dòng với chữ, chẳng hạn ngôi sao hoặc phong bì, vẫn có thể bị xóa. Khi đó, bật **Giữ chi tiết kỹ** hoặc dùng vùng bảo vệ. Chữ li ti trên trang báo mà bộ nhận diện đọc mỗi lần một khác được tự đặt Giữ, vì xóa sẽ làm nhòe cả trang. Muốn xóa, đổi dòng đó sang Xóa.

Chữ lớn trên vật xoay hoặc phóng nhanh, chẳng hạn tờ giấy kín chữ, vẫn có thể để lại vệt lem. Khi đó, đặt các dòng ấy thành **Giữ**, hoặc chọn **Chỉ phụ đề phía dưới**.

## Tự tìm tên kênh

Khi mục **Bỏ qua góc trên trái** đang bật và video dài từ 20 giây, ứng dụng xem trước 12 khung trải đều cả video. Tên kênh hiện ở cùng một chỗ gần mép trong nhiều khung được giữ lại, dù nằm ở góc nào. Chữ khác xuất hiện ở góc trên trái khi đó vẫn được xóa. Nếu không tìm thấy tên kênh, ứng dụng bỏ qua góc trên trái như trước. Tắt mục này nếu muốn xóa cả tên kênh.

## Giữ chi tiết kỹ

Mục này mặc định tắt. Khi bật, ứng dụng dùng thêm một mô hình tách nét chữ để thu hẹp vùng xóa quanh từng nét. Nhờ vậy ngôi sao, hình vẽ nhỏ và viền biển hiệu nằm sát chữ được giữ lại nhiều hơn. Chỗ nào mô hình không đọc rõ chữ thì giữ nguyên vùng xóa thường. Khung tự khoanh hoặc đã chỉnh tay vẫn được xóa toàn bộ.

Mỗi dòng chữ cần thêm khoảng nửa giây. Dòng đứng yên hoặc trôi đều dùng lại kết quả trong tối đa 12 khung. Nếu thiếu bộ nhớ đồ họa, dòng đó dùng cách tách thường và thanh tiến độ ghi số lượt. Hình cùng màu và cùng độ dày với nét chữ, chẳng hạn tia sét, vẫn có thể bị xóa. Huy hiệu nằm sát đầu dòng, chỉ lấn một phần vào khung chữ, được giữ lại.

Mục này cần GPU NVIDIA và tệp `src/ai_engines/models/hi-sam/tach-net.safetensors` nặng 203 MB. Tệp không nằm trong kho mã. Lệnh `python -m scripts.tao_mo_hinh_tach_net thu_muc` tạo tệp này từ hai tệp gốc, địa chỉ tải ghi ở đầu tệp lệnh. Mô hình rút gọn từ Hi-SAM, giấy phép Apache 2.0.

## Làm nét bằng AI

Mục này nằm trong phần Tinh chỉnh và mặc định tắt. Khi bật, mỗi khung được vẽ lại bằng mô hình Real-ESRGAN cho video hoạt hình sau khi đã xóa chữ. Đường viền sạch hơn và bớt vỡ khối, kích thước và màu của video giữ nguyên. Bản dịch được chèn sau bước này nên chữ mới không bị vẽ lại. Mô hình không lấy lại được chi tiết đã mất, và có thể làm mịn mất hạt hoặc vân nhỏ.

Khung có cạnh ngắn từ 1000 điểm ảnh được thu nhỏ một nửa trước khi vẽ lại, vì video nén nhiều không còn chi tiết ở mức điểm ảnh. Khi thiếu bộ nhớ đồ họa, khung được chia thành dải, sau cùng mới chuyển sang CPU.

Mục này cần GPU NVIDIA và tệp `src/ai_engines/models/real-esrgan/lam-net.safetensors` nặng 1,2 MB. Tệp không nằm trong kho mã. Lệnh `python -m scripts.tao_mo_hinh_lam_net tep_zip` tạo tệp này từ bản phát hành của tác giả, địa chỉ tải ghi ở đầu tệp lệnh.

## Tự tìm hàng phụ đề

Khi chọn **Chỉ phụ đề phía dưới** và video dài từ 20 giây, ứng dụng xem trước 24 khung trải đều cả video để tìm hàng phụ đề. Đó là hàng ở phần dưới, canh giữa, có chữ khác nhau ở ít nhất 4 khung. Khi tìm thấy, ứng dụng chỉ xử lý chữ nằm đúng hàng và đúng cỡ đó, kèm dòng bị xuống hàng ngay cạnh. Trang chữ, biển hiệu và tiêu đề ở phần dưới được giữ lại.

Nếu phụ đề của video không có vị trí cố định, ứng dụng xét chữ nằm ngang ở phần dưới như trước. Khi đó, dòng trôi theo cảnh quá một chiều cao chữ được tự đặt **Giữ** vì là chữ in trên vật. Bảng thông báo đứng yên ở phần dưới vẫn có thể bị coi là phụ đề. Phụ đề canh trái hoặc nằm phía trên không thuộc cách tự tìm này.

## Chấm điểm sau mỗi lần sửa

Lệnh `python -m scripts.cham_diem_xoa_chu` vẽ mười kiểu chữ khó lên nền đã biết rồi đo hai số: phần nét chữ còn sót và phần nền bị xóa nhầm. Thêm `--nen` cùng một thư mục ảnh không có chữ để chấm trên nền thật, và `--anh` để lưu ảnh xem vùng xóa. Hãy chạy trước và sau khi sửa bước tách nét. Tệp `test/test_cham_diem_xoa_chu.py` báo lỗi khi điểm tụt quá giới hạn. Bộ này chỉ chấm vùng xóa, không chấm chất lượng nền được vẽ lại.

## Bóng đổ và màu khi xuất

Khi phụ đề có bóng đổ mềm, vùng xóa tự nới theo hướng có bóng, tối đa khoảng một phần năm chiều cao chữ. Bóng được nhận ra nhờ đậm nhất sát chữ rồi nhạt dần dọc cả dòng. Viền tối đều của biển hiệu không bị nới theo.

Bước xuất làm tròn màu chính xác để cảnh tối không ngả xanh, và ghi lại nhãn màu BT.709 khi video gốc có nhãn này.

## Đọc chữ bằng GPU

Phần đọc chữ dùng PP-OCRv6 qua `src/ai_engines/text_reader.py` và luôn ưu tiên GPU. Phần trống được hỏi thẳng trình điều khiển card, vì trên Windows torch không thấy bộ nhớ mà chương trình khác đang giữ. Khi card còn dưới 1500 MB trống hoặc báo hết bộ nhớ, ứng dụng tạm đọc bằng CPU với bản nhỏ, rồi thử lại GPU sau 20 giây. Trước mỗi lượt vẽ nền, bộ đọc trả lại bộ nhớ đồ họa cho ProPainter. Vẽ nền và lồng tiếng chỉ được dùng phần còn trống. Nếu thiếu, vẽ nền giảm kích thước trước rồi mới chuyển sang CPU.

Xử lý tự động đọc mỗi khung ở hai cỡ, rộng 832 và 1152 pixel. Cỡ 832 bắt chữ to và nghiêng tốt hơn, cỡ 1152 bổ sung các biển nhỏ. Bước nén cuối dùng NVENC khi card hỗ trợ, nếu không thì dùng CPU.

Trên GPU, bản medium đọc nội dung chữ. Lượt quét chính tìm vùng chữ bằng bản nhỏ, vì bản medium bỏ sót biển nghiêng và chữ rất lớn trong các đoạn thử. Hai tệp `det_medium.onnx` và `rec_medium.onnx` đặt trong `src/ai_engines/models/pp-ocrv6`, lấy từ kho RapidAI/RapidOCR trên ModelScope, bản v3.9.1. Thiếu tệp thì ứng dụng dùng bản nhỏ đi kèm thư viện.
