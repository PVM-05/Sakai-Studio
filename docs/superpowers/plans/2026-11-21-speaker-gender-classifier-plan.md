# Kế hoạch Thực thi Giai đoạn 3: Bộ Phân loại Giới tính Người nói Lai Hai Tầng

> **Quy trình áp dụng:** Thực thi theo phương pháp Phát triển Hướng Kiểm thử (`test-driven-development`) trên nhánh tính năng cô lập `feat/speaker-gender-classifier-phase3`, kiểm tra bằng chứng trước khi hoàn tất (`verification-before-completion`).

**Mục tiêu:** Hiện thực hóa mô-đun `SpeakerGenderClassifier` kết hợp sàng lọc trẻ em qua âm học, mô hình âm học chống nhiễu thanh điệu tiếng Việt và bộ phân loại tuyến tính trên vector đặc trưng người nói CAM++ 192 chiều; tích hợp vào `SpeakerDiarizationCoordinator` và `TTSEngine`.

**Kiến trúc:**
- Tệp mới `src/ai_engines/speaker_gender_classifier.py`: Hiện thực hóa `SpeakerGenderClassifier` với hiệu chuẩn vector CAM++ 192 chiều thực tế từ `campplus.onnx` và hàm quyết định âm học Logistic đa biến.
- Cập nhật `src/ai_engines/speaker_diarization.py`: Bổ sung `prototypes["mean"]` (trung bình chuẩn hóa L2 của các vector CAM++ thuộc nhân vật) và cập nhật lại khi thị giác thay đổi nhãn.
- Cập nhật `src/ai_engines/tts_engine.py`: Mở rộng `AcousticClassifier.classify` nhận `embedding` và `prototypes`, truyền `prototypes` từ `TTSEngine.detect_speakers_from_video`.

---

### Nhiệm vụ 1: Xây dựng mô-đun `SpeakerGenderClassifier` và kiểm thử đơn vị toàn diện

**Tệp can thiệp:**
- Tạo mới: `src/ai_engines/speaker_gender_classifier.py`
- Tạo mới: `test/test_speaker_gender_classifier.py`

**Các bước thực hiện:**
1. **Bước 1 (Viết kiểm thử thất bại - RED):** Tạo `test/test_speaker_gender_classifier.py` kiểm tra 7 kịch bản:
   - Kịch bản 1: Phân loại giọng trẻ em ở Tầng 1 (`allow_child=None` và `allow_child=True`).
   - Kịch bản 2: Phân loại giọng nam tiếng Việt có câu hỏi/thanh sắc đẩy $F_0$ trung vị lên vùng giao thoa ($175\text{ Hz}$) nhưng phân vị đáy $P_{25}(F_0)$ trầm ($135\text{ Hz}$) và năng lượng ngực cao -> trả về `"male"`.
   - Kịch bản 3: Phân loại giọng nữ trầm ($F_0$ trung vị $162\text{ Hz}$) nhưng trọng tâm phổ cao ($1820\text{ Hz}$) và năng lượng ngực thấp -> trả về `"female"`.
   - Kịch bản 4: Phân loại thuần qua vector CAM++ 192 chiều khi `f0_list=[]` (với vector hướng tâm nam và vector hướng tâm nữ).
   - Kịch bản 5: Hợp nhất thích ứng giữa kênh vector CAM++ 192 chiều (từ `prototypes`) và kênh âm học, giúp lật lại quyết định đúng trong vùng giao thoa $165\text{--}185\text{ Hz}$.
   - Kịch bản 6: Bật cờ `review_needed=True` khi hai kênh âm học và vector CAM++ xung đột mạnh ($|P_{\text{emb}} - P_{\text{ac}}| > 0,45$) hoặc độ tin cậy $< 0,75$.
   - Kịch bản 7: An toàn trước dữ liệu biên (vector sai kích thước, chứa `NaN`/`Inf`, mảng rỗng).
2. **Bước 2 (Chạy kiểm thử xác nhận RED):** Chạy `pytest test/test_speaker_gender_classifier.py`.
3. **Bước 3 (Hiện thực hóa mã nguồn - GREEN):**
   - Hiệu chuẩn tâm mẫu giới tính chuẩn hóa L2 ($\mu_{\text{male}}, \mu_{\text{female}} \in \mathbb{R}^{192}$) và vector trọng số $w_{\text{emb}} \in \mathbb{R}^{192}$ từ mô hình `campplus.onnx` thật trên tập tín hiệu giọng nam và giọng nữ tổng hợp đa hài âm + formant.
   - Cài đặt đầy đủ `SpeakerGenderClassifier` trong `src/ai_engines/speaker_gender_classifier.py`.
4. **Bước 4 (Xác nhận GREEN):** Chạy lại `pytest test/test_speaker_gender_classifier.py` đạt 100%.

---

### Nhiệm vụ 2: Tích hợp `prototypes["mean"]` trong `SpeakerDiarizationCoordinator` và nối `SpeakerGenderClassifier` vào `TTSEngine`

**Tệp can thiệp:**
- Chỉnh sửa: `src/ai_engines/speaker_diarization.py`
- Chỉnh sửa: `src/ai_engines/tts_engine.py`
- Chỉnh sửa: `test/test_speaker_gender_classifier.py`

**Các bước thực hiện:**
1. **Bước 1 (Viết kiểm thử tích hợp thất bại - RED):** Bổ sung vào `test/test_speaker_gender_classifier.py`:
   - Kiểm thử `AcousticClassifier.classify` trong `src/ai_engines/tts_engine.py` nhận tham số `embedding` và `prototypes` và ủy quyền sang `SpeakerGenderClassifier.classify`.
   - Kiểm thử `SpeakerDiarizationCoordinator._sync_profiles_after_visual_verification` cập nhật lại `profile.prototypes["mean"]` khi có ánh xạ `block_embeddings` và nhãn người nói thay đổi.
2. **Bước 2 (Hiện thực hóa tích hợp - GREEN):**
   - Trong `src/ai_engines/speaker_diarization.py`:
     - Tính vector trung bình chuẩn hóa L2 `profile.prototypes["mean"]` từ các đoạn thoại tin cậy của từng nhân vật.
     - Cho phép `_sync_profiles_after_visual_verification(detected_profiles, blocks, block_embeddings=None)` tính lại `prototypes["mean"]` theo phân bố câu thoại mới sau kiểm chứng thị giác.
   - Trong `src/ai_engines/tts_engine.py`:
     - Cập nhật `AcousticClassifier.classify` nhận `embedding=None, prototypes=None` và gọi `SpeakerGenderClassifier.classify`.
     - Trong `TTSEngine.detect_speakers_from_video`, truyền `prototypes=prof_data.get("prototypes") or getattr(prof, "prototypes", None)` vào `AcousticClassifier.classify`.
3. **Bước 3 (Xác nhận GREEN):** Chạy `pytest test/test_speaker_gender_classifier.py` và các bài kiểm thử phân đoạn/lồng tiếng liên quan.

---

### Nhiệm vụ 3: Cập nhật chỉ mục AST, kiểm thử hồi quy toàn nhánh và hoàn tất nhánh

**Tệp can thiệp:**
- Cập nhật: `.agents/CODE_INDEX.md`

**Các bước thực hiện:**
1. Chạy `.\venv\Scripts\python.exe .agents/skills/code-index/scripts/build_code_index.py` để cập nhật chỉ mục dòng AST mới nhất.
2. Chạy `flake8` và bộ kiểm thử hồi quy Giai đoạn 1, 2, 3 (`pytest`).
3. Rà soát mã nguồn và hợp nhất vào nhánh `main`.
