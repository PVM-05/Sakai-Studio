"""Kiểm thử bộ điều phối VisualSpeakerVerifier và ma trận hợp nhất quyết định."""

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from src.ai_engines.visual_speaker_verifier import (
    VisualSpeakerVerifier,
    VisualVerificationResult,
    VisualVerificationStatus,
)


@dataclass
class MockBlock:
    index: int
    start_time: str = "00:00:00,000"
    end_time: str = "00:00:02,000"
    speaker: str = "Người nói 1"
    confidence_level: str = "high"
    review_needed: bool = False
    coverage_ratio: float = 1.0
    is_speaker_locked: bool = False
    visual_status: str = ""
    visual_reason: str = ""


def test_should_verify_cue_sparse_logic():
    """Kiểm chứng điều kiện kích hoạt thưa trên review_needed, coverage_ratio và verify_all."""
    blk_high = MockBlock(1, confidence_level="high", review_needed=False, coverage_ratio=0.9)
    blk_rev = MockBlock(2, confidence_level="review_needed", review_needed=True, coverage_ratio=0.8)
    blk_low_cov = MockBlock(3, confidence_level="high", review_needed=False, coverage_ratio=0.3)
    blk_unassigned = MockBlock(4, speaker="Chưa xác định", confidence_level="unassigned")

    assert VisualSpeakerVerifier.should_verify_cue(blk_high, verify_all=False) is False
    assert VisualSpeakerVerifier.should_verify_cue(blk_high, verify_all=True) is True
    assert VisualSpeakerVerifier.should_verify_cue(blk_rev, verify_all=False) is True
    assert VisualSpeakerVerifier.should_verify_cue(blk_low_cov, verify_all=False) is True
    assert VisualSpeakerVerifier.should_verify_cue(blk_unassigned, verify_all=False) is True


def test_decision_matrix_all_six_cases_and_lock_protection():
    """Xác minh đầy đủ ma trận quyết định giữa âm thanh và thị giác."""
    # 1. Âm thanh review_needed + Thị giác xác nhận -> Nâng lên high
    b1 = MockBlock(1, speaker="Sếp", confidence_level="review_needed", review_needed=True)
    r1 = VisualVerificationResult(1, VisualVerificationStatus.CONFIRMED, "Sếp", 0.9, 0, "Khớp chân dung cụm 0")
    VisualSpeakerVerifier.apply_decision_matrix(b1, r1)
    assert b1.speaker == "Sếp"
    assert b1.confidence_level == "high"
    assert b1.review_needed is False
    assert b1.visual_status == VisualVerificationStatus.CONFIRMED.value

    # 2. Âm thanh review_needed + Thị giác điều chỉnh -> Sửa nhãn
    b2 = MockBlock(2, speaker="Cheems", confidence_level="review_needed", review_needed=True)
    r2 = VisualVerificationResult(2, VisualVerificationStatus.CORRECTED, "Sếp", 0.92, 0, "Thị giác khớp cụm Sếp")
    VisualSpeakerVerifier.apply_decision_matrix(b2, r2)
    assert b2.speaker == "Sếp"
    assert b2.confidence_level == "high"
    assert b2.review_needed is False
    assert b2.visual_status == VisualVerificationStatus.CORRECTED.value

    # 3. Âm thanh tin cậy cao + Thị giác bất đồng -> Giữ âm thanh gốc
    b3 = MockBlock(3, speaker="Cheems", confidence_level="high", review_needed=False)
    r3 = VisualVerificationResult(3, VisualVerificationStatus.CORRECTED, "Sếp", 0.85, 0, "Bất đồng nhãn tin cậy cao")
    VisualSpeakerVerifier.apply_decision_matrix(b3, r3)
    assert b3.speaker == "Cheems"
    assert b3.confidence_level == "high"

    # 4. Không có bằng chứng thị giác -> Giữ nguyên
    b4 = MockBlock(4, speaker="Cheems", confidence_level="review_needed", review_needed=True)
    r4 = VisualVerificationResult(4, VisualVerificationStatus.VISUAL_ABSENT, "", 0.0, -1, "Không có chân dung")
    VisualSpeakerVerifier.apply_decision_matrix(b4, r4)
    assert b4.speaker == "Cheems"
    assert b4.confidence_level == "review_needed"
    assert b4.review_needed is True

    # 5. Không thể phân biệt -> Giữ nguyên (trường hợp Lão Ngũ và Bác tài)
    b5 = MockBlock(5, speaker="Lão Ngũ", confidence_level="review_needed", review_needed=True)
    r5 = VisualVerificationResult(5, VisualVerificationStatus.INDISTINGUISHABLE, "", 0.5, 1, "Trùng ngoại hình")
    VisualSpeakerVerifier.apply_decision_matrix(b5, r5)
    assert b5.speaker == "Lão Ngũ"
    assert b5.confidence_level == "review_needed"

    # 6. Câu thoại đã khóa bởi người dùng -> Bảo toàn tuyệt đối
    b6 = MockBlock(6, speaker="Sếp", confidence_level="high", is_speaker_locked=True)
    r6 = VisualVerificationResult(6, VisualVerificationStatus.CORRECTED, "Cheems", 0.95, 2, "Cố sửa câu đã khóa")
    VisualSpeakerVerifier.apply_decision_matrix(b6, r6)
    assert b6.speaker == "Sếp"


def test_verify_video_speakers_empty_or_invalid():
    """Kiểm tra xử lý an toàn khi tệp video không tồn tại hoặc danh sách phụ đề rỗng."""
    assert VisualSpeakerVerifier.verify_video_speakers("", []) == {}
    assert VisualSpeakerVerifier.verify_video_speakers("duong_dan_khong_ton_tai.mp4", [MockBlock(1)]) == {}


def test_verify_video_speakers_cartoon_mock_flow(tmp_path):
    """Kiểm tra luồng điều phối hoạt họa hoàn chỉnh với câu mỏ neo và câu mục tiêu."""
    dummy_video = str(tmp_path / "dummy.mp4")
    with open(dummy_video, "wb") as f:
        f.write(b"\x00\x00\x00\x20ftypisom")

    # Tạo 4 câu: 2 câu mỏ neo tin cậy cao của Sếp và Cheems; 1 câu review_needed của Sếp; 1 câu review_needed của Cheems
    b0 = MockBlock(1, "00:00:00,000", "00:00:02,000", speaker="Sếp", confidence_level="high")
    b1 = MockBlock(2, "00:00:02,000", "00:00:04,000", speaker="Cheems", confidence_level="high")
    b2 = MockBlock(3, "00:00:04,000", "00:00:06,000", speaker="Chưa xác định", confidence_level="review_needed", review_needed=True)
    b3 = MockBlock(4, "00:00:06,000", "00:00:08,000", speaker="Sếp", confidence_level="review_needed", review_needed=True)

    blocks = [b0, b1, b2, b3]

    patch_sep = np.full((64, 64), 30.0, dtype=np.float32)
    patch_cheems = np.full((64, 64), 210.0, dtype=np.float32)

    def fake_extract(vid, start_s, end_s, num_samples=3):
        if start_s < 2.0:
            return patch_sep
        elif start_s < 4.0:
            return patch_cheems
        elif start_s < 6.0:
            return patch_sep
        else:
            return patch_cheems

    with patch(
        "src.ai_engines.visual_speaker_verifier.CartoonAvatarVerifier.extract_cue_portrait_patch",
        side_effect=fake_extract,
    ):
        results = VisualSpeakerVerifier.verify_video_speakers(dummy_video, blocks, mode="cartoon")
        assert 2 in results
        assert 3 in results
        assert b2.speaker == "Sếp"
        assert b2.confidence_level == "high"
        assert b2.review_needed is False
        assert b3.speaker == "Cheems"
        assert b3.confidence_level == "high"

