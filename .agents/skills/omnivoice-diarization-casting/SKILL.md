---
name: omnivoice-diarization-casting
description: Use when working on speaker diarization, voice casting, gender/accent/acoustic classification, visual speaker verification, or OmniVoice dubbing workflows across speaker_diarization.py, tts_engine.py, visual_speaker_verifier.py, and omnivoice_interface.py
---

# Kiến trúc Phân đoạn Người nói và Phân vai Lồng tiếng OmniVoice

## 1. Luồng Thực thi Tuần tự (Bảo toàn Trần 6 GB Bộ nhớ Đồ họa)
1. **Tiền xử lý & VAD:** `FFmpeg` tách WAV 16 kHz / 24 kHz -> `Silero VAD` cắt khoảng lặng.
2. **Nhận diện Âm thanh Tầng 1:** `CAM++ ONNX` (`src/ai_engines/speaker_embedding_onnx.py`) trích xuất vector 192 chiều chuẩn hóa L2 -> Gom cụm phân cấp AHC có mỏ neo (`cosine_cluster_embeddings`) -> Lưu đa mẫu nòng cốt `profile.prototypes` (`normal`, `low_energy`, `high_energy`). Giải phóng phiên ONNX ngay trong khối `finally`.
3. **Đối chiếu Âm thanh Tầng 2:** `ExternalDiarizationVerifier` (`pyannote.audio` 3.1) chạy có điều kiện khi bật `mmoTTSDeepDiarization`, ánh xạ Hungarian về hồ sơ CAM++, giải phóng bộ nhớ đồ họa ngay sau khi chạy.
4. **Kiểm chứng Thị giác Tầng 3:** `VisualSpeakerVerifier` (`src/ai_engines/visual_speaker_verifier.py`) quét thưa hai nhánh (`CartoonAvatarVerifier` gom cụm MAE + bỏ phiếu đa số biên 20%; `RealPersonVisualVerifier` đo độ rộng khóe miệng + năng lượng vùng miệng), cập nhật `visual_status`, `visual_reason` và đồng bộ lại thống kê hồ sơ qua `_sync_profiles_after_visual_verification`.
5. **Phân tích Âm học & Phân bổ Giọng:** `AcousticClassifier.classify` + `VietnameseAccentClassifier.classify` -> `GlobalVoiceAllocator.allocate_distinct_voices` ghép tối ưu Hungarian tách biệt tuyệt đối hai nhóm Nam / Nữ từ kho 14 giọng chuẩn.

## 2. Hợp đồng Dữ liệu Cốt lõi
- **`SubtitleBlock` (`src/ai_engines/translator.py`):** `speaker`, `voice_name`, `voice_ref_path`, `voice_instruct`, `user_locked`, `confidence_level`, `confidence_score`, `review_needed`, `coverage_ratio`, `visual_status`, `visual_reason`.
- **`CharacterVoiceProfile` (`src/ai_engines/speaker_diarization.py`):** `speaker_id`, `display_name`, `utterance_count`, `total_duration`, `source_audio_path`, `gender`, `gender_confidence`, `age_group`, `pitch_level`, `pitch_hz`, `vietnamese_accent`, `prototypes`, `high_confidence_ratio`, `user_locked`.

## 3. Bất biến Bắt buộc
- **Khóa phân vai:** Mọi bước tự động (CAM++, pyannote, thị giác, phân bổ giọng) tuyệt đối không ghi đè các khối câu hoặc hồ sơ có `user_locked=True`.
- **Tra cứu dòng trước khi đọc:** Luôn dùng `.agents/skills/code-index/scripts/build_code_index.py --query <ký_hiệu>` trước khi gọi `read_file` trên 4 tệp lớn của phân hệ này.
