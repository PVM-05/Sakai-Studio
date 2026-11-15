"""Kiểm thử đơn vị cho nhánh nhận diện người thật RealPersonVisualVerifier."""

import numpy as np
import pytest

from src.ai_engines.visual_speaker_verifier import (
    FaceDetectionSample,
    FaceDetectorBackend,
    RealPersonVisualVerifier,
    VisualVerificationStatus,
)


def _make_mouth_crop(open_height: int) -> np.ndarray:
    """Tạo vùng ảnh miệng giả lập 48x24 mức xám."""
    crop = np.full((24, 48), 160, dtype=np.uint8)
    y_center = 12
    half = max(1, open_height // 2)
    crop[y_center - half : y_center + half, 12:36] = 30
    return crop


def test_mouth_width_scale_invariant_when_zooming():
    """Khi khuôn mặt phóng đại đồng đều theo tỷ lệ, độ rộng chuẩn hóa giữ nguyên bất biến."""
    verifier = RealPersonVisualVerifier()
    seq = []
    for scale in (1.0, 1.2, 1.5, 1.8):
        # Khoảng cách 2 mắt = 40 * scale; khoảng cách 2 khóe miệng = 20 * scale -> tỷ lệ luôn 0.5
        landmarks = np.array(
            [
                [100.0, 100.0],
                [100.0 + 40.0 * scale, 100.0],
                [100.0 + 20.0 * scale, 120.0],
                [100.0 + 10.0 * scale, 140.0],
                [100.0 + 30.0 * scale, 140.0],
            ],
            dtype=np.float32,
        )
        crop = _make_mouth_crop(open_height=2)
        seq.append(
            FaceDetectionSample(
                bbox=(0, 0, int(100 * scale), int(100 * scale)),
                landmarks_5=landmarks,
                face_crop=np.zeros((64, 64), dtype=np.uint8),
                mouth_crop=crop,
                mouth_width_norm=verifier.compute_normalized_mouth_width(landmarks),
            )
        )

    width_std, motion_energy, score = verifier.compute_mouth_metrics(seq)
    assert width_std < 1e-5
    assert motion_energy < 1e-5
    assert score < 0.01


def test_detects_active_speaker_between_two_faces():
    """Phân biệt được người đang cử động miệng với người đứng im cạnh bên."""
    verifier = RealPersonVisualVerifier(activity_threshold=0.05)

    talking_seq = []
    silent_seq = []
    for idx in range(6):
        width_delta = 5.0 if idx % 2 == 0 else -5.0
        talk_lm = np.array(
            [
                [100.0, 100.0],
                [140.0, 100.0],
                [120.0, 120.0],
                [110.0 - width_delta, 140.0],
                [130.0 + width_delta, 140.0],
            ],
            dtype=np.float32,
        )
        silent_lm = np.array(
            [
                [300.0, 100.0],
                [340.0, 100.0],
                [320.0, 120.0],
                [310.0, 140.0],
                [330.0, 140.0],
            ],
            dtype=np.float32,
        )
        talking_seq.append(
            FaceDetectionSample(
                bbox=(80, 70, 80, 90),
                landmarks_5=talk_lm,
                face_crop=np.full((64, 64), 100, dtype=np.uint8),
                mouth_crop=_make_mouth_crop(12 if idx % 2 == 0 else 2),
                mouth_width_norm=verifier.compute_normalized_mouth_width(talk_lm),
            )
        )
        silent_seq.append(
            FaceDetectionSample(
                bbox=(280, 70, 80, 90),
                landmarks_5=silent_lm,
                face_crop=np.full((64, 64), 200, dtype=np.uint8),
                mouth_crop=_make_mouth_crop(2),
                mouth_width_norm=verifier.compute_normalized_mouth_width(silent_lm),
            )
        )

    _, _, talk_score = verifier.compute_mouth_metrics(talking_seq)
    _, _, silent_score = verifier.compute_mouth_metrics(silent_seq)

    assert talk_score > 0.08
    assert silent_score < 0.01

    selection = verifier.select_active_face_in_cue(
        [
            {"track_id": 0, "score": talk_score, "face_crop": talking_seq[0].face_crop},
            {"track_id": 1, "score": silent_score, "face_crop": silent_seq[0].face_crop},
        ]
    )
    assert selection["status"] == "single_active"
    assert selection["track_id"] == 0


def test_absent_and_simultaneous_talking_states():
    """Không ai nói trả về absent; hai người nói ngang nhau trả về ambiguous."""
    verifier = RealPersonVisualVerifier(activity_threshold=0.05)

    res_silent = verifier.select_active_face_in_cue(
        [{"track_id": 0, "score": 0.01, "face_crop": np.zeros((64, 64), dtype=np.uint8)}]
    )
    assert res_silent["status"] == "absent"

    res_both = verifier.select_active_face_in_cue(
        [
            {"track_id": 0, "score": 0.18, "face_crop": np.zeros((64, 64), dtype=np.uint8)},
            {"track_id": 1, "score": 0.17, "face_crop": np.zeros((64, 64), dtype=np.uint8)},
        ]
    )
    assert res_both["status"] == "ambiguous"


def test_face_detector_backend_fallback_and_extract_mouth():
    """Kiểm tra bộ nhận diện khuôn mặt dự phòng Cascade và cắt vùng miệng an toàn."""
    backend = FaceDetectorBackend()
    frame = np.full((200, 200), 128, dtype=np.uint8)
    # Cắt vùng miệng khi không có landmarks
    mouth_crop = RealPersonVisualVerifier.extract_mouth_roi(frame, (40, 40, 80, 80), landmarks_5=None)
    assert mouth_crop.shape == (24, 48)

    # Cắt vùng miệng khi có 5 landmarks
    landmarks = np.array(
        [[60.0, 60.0], [100.0, 60.0], [80.0, 75.0], [70.0, 95.0], [90.0, 95.0]],
        dtype=np.float32,
    )
    mouth_crop_lm = RealPersonVisualVerifier.extract_mouth_roi(frame, (40, 40, 80, 80), landmarks_5=landmarks)
    assert mouth_crop_lm.shape == (24, 48)
