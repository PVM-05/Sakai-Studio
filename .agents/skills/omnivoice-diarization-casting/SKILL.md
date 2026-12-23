---
name: omnivoice-diarization-casting
description: Dùng khi sửa phân đoạn người nói, phân vai, nhận diện giới tính hoặc phương ngữ, kiểm chứng người nói qua hình ảnh, phân bổ giọng và lồng tiếng OmniVoice.
---

# Phân đoạn người nói và phân vai lồng tiếng

## 1. Hai loại khóa phân vai

| Đối tượng | Trường khóa | Định nghĩa tại |
| --- | --- | --- |
| Từng câu, `SubtitleBlock` | `is_speaker_locked` | `src/ai_engines/translator.py` |
| Hồ sơ nhân vật, `CharacterVoiceProfile` | `user_locked` | `src/ai_engines/speaker_diarization.py` |

`SubtitleBlock` không có trường `user_locked`. Đọc nhầm tên bằng `getattr` với giá trị mặc định sẽ không báo lỗi, nhưng làm mất phân vai người dùng đã khóa.

Mọi bước tự động gán lại người nói hoặc giọng phải kiểm tra khóa trước khi ghi. Khi thêm một bước như vậy, viết kiểm thử có cả câu đã khóa và hồ sơ đã khóa.

## 2. Luồng xử lý

1. **CAM++ ONNX** trong `speaker_embedding_onnx.py` trích xuất vector người nói. `cosine_cluster_embeddings` trong `speaker_diarization.py` gom cụm và hồ sơ giữ các vector đại diện trong `prototypes`.
2. **Đối chiếu pyannote** bằng `ExternalDiarizationVerifier`, chỉ chạy khi bật `mmoTTSDeepDiarization`. Kết quả không qua cổng chất lượng thì giữ phân đoạn CAM++. Thư viện này có thể chưa được cài, nên luôn giữ đường dự phòng.
3. **Kiểm chứng qua hình ảnh** trong `visual_speaker_verifier.py`, chỉ chạy khi bật `mmoTTSVisualVerification`. `CartoonAvatarVerifier` dành cho hoạt hình, `RealPersonVisualVerifier` dành cho người thật. Sau bước này gọi `_sync_profiles_after_visual_verification` để thống kê hồ sơ khớp với các câu.
4. **Giới tính và độ tuổi:** `AcousticClassifier` trong `tts_engine.py` chuyển việc tính toán sang `SpeakerGenderClassifier` trong `speaker_gender_classifier.py`. Sửa thuật toán tại tệp thứ hai.
5. **Phương ngữ và giọng:** `VietnameseAccentClassifier` đoán phương ngữ từ lời thoại. `GlobalVoiceAllocator.allocate_distinct_voices` chọn giọng từ `VIETNAMESE_VOICE_CATALOG`, sau khi `build_distinct_voice_pool` loại các giọng trùng.

Chạy tuần tự và giải phóng từng mô hình trước khi nạp mô hình kế tiếp để nằm trong giới hạn 6 GB bộ nhớ đồ họa.

## 3. Trường dữ liệu hay dùng

- `SubtitleBlock`: `speaker`, `voice_ref_path`, `voice_instruct`, `confidence_level`, `is_speaker_locked`, `review_needed`, `coverage_ratio`, `visual_status`, `visual_reason`.
- `CharacterVoiceProfile`: `speaker_id`, `display_name`, `method`, `preset_name`, `voice_instruct`, `gender`, `age_group`, `vietnamese_accent`, `prototypes`, `user_locked`.

Mở lớp dữ liệu để xem danh sách đầy đủ trước khi thêm hoặc đổi trường.

## 4. Kiểm thử liên quan

- Phân đoạn và ghép cặp: `test/test_hungarian_diarization_matching.py`, `test/test_external_diarization_verifier.py`, `test/test_diarization_verifier_integration.py`
- Hình ảnh: `test/test_visual_speaker_verifier.py`, `test/test_visual_diarization_integration.py`
- Giới tính: `test/test_speaker_gender_classifier.py`
- Toàn luồng lồng tiếng: `test/test_omnivoice_pipeline.py`, `test/test_omnivoice_improvements.py`

`tts_engine.py` và `omnivoice_interface.py` rất dài. Dùng `code-index` để tìm hàm rồi chỉ đọc đoạn cần sửa.
