# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
try:
    import torch  # Nạp trước qfluentwidgets/PySide6 theo kỹ năng pyside6-fluent-testing
except ImportError:
    torch = None
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ai_engines.speaker_gender_classifier import SpeakerGenderClassifier


def test_stage1_child_voice_detection():
    """Tầng 1: Phát hiện chính xác giọng trẻ em dựa trên tần số cơ bản cao và trọng tâm phổ."""
    res_girl = SpeakerGenderClassifier.classify(
        f0_list=[265.0, 272.0, 280.0, 268.0],
        centroid=2450.0,
        iqr_f0=24.0,
        band_energies=np.array([0.1, 0.15, 0.2, 0.25, 0.35, 0.45, 0.5, 0.4], dtype=np.float32),
        allow_child=None,
    )
    assert res_girl["age_group"] == "child"
    assert res_girl["gender"] == "female"
    assert res_girl["style_tag"] == "hoat_hinh"
    assert res_girl["review_needed"] is True

    res_boy = SpeakerGenderClassifier.classify(
        f0_list=[245.0, 250.0, 248.0, 252.0],
        centroid=2100.0,
        iqr_f0=20.0,
        band_energies=np.array([0.45, 0.45, 0.3, 0.25, 0.2, 0.2, 0.15, 0.1], dtype=np.float32),
        allow_child=True,
    )
    assert res_boy["age_group"] == "child"
    assert res_boy["gender"] == "male"


def test_stage2_tonal_vietnamese_male_high_median_f0():
    """Giọng nam tiếng Việt nói thanh sắc/hỏi có median F0 vọt lên 174 Hz nhưng P25 trầm (132 Hz) và cộng hưởng ngực cao."""
    # Trung vị của mảng 8 phần tử này là (172 + 176)/2 = 174.0 Hz (luật cũ >165Hz sẽ lúng túng),
    # nhưng P25 là ~133.5 Hz phản ánh tần số nghỉ thanh quản nam giới.
    male_tonal_f0 = [125.0, 130.0, 135.0, 172.0, 176.0, 182.0, 188.0, 192.0]
    male_bands = np.array([0.55, 0.50, 0.38, 0.30, 0.22, 0.18, 0.14, 0.10], dtype=np.float32)

    res = SpeakerGenderClassifier.classify(
        f0_list=male_tonal_f0,
        centroid=1380.0,
        iqr_f0=48.0,
        band_energies=male_bands,
        allow_child=False,
    )
    assert res["gender"] == "male"
    assert res["gender_confidence"] >= 0.75
    assert res["review_needed"] is False


def test_stage2_low_pitched_female_voice():
    """Giọng nữ trầm có median F0 hạ xuống 162 Hz nhưng trọng tâm phổ sáng (1820 Hz) và thiếu năng lượng ngực."""
    female_low_f0 = [156.0, 160.0, 162.0, 162.0, 165.0, 168.0]
    female_bands = np.array([0.15, 0.18, 0.22, 0.28, 0.42, 0.48, 0.46, 0.38], dtype=np.float32)

    res = SpeakerGenderClassifier.classify(
        f0_list=female_low_f0,
        centroid=1820.0,
        iqr_f0=14.0,
        band_energies=female_bands,
        allow_child=False,
    )
    assert res["gender"] == "female"
    assert res["gender_confidence"] >= 0.70


def test_embedding_only_classification_when_f0_missing():
    """Khi danh sách F0 rỗng nhưng có vector CAM++ 192 chiều hợp lệ, phân loại trực tiếp bằng vector CAM++."""
    male_proto = SpeakerGenderClassifier.get_male_centroid()
    female_proto = SpeakerGenderClassifier.get_female_centroid()

    res_m = SpeakerGenderClassifier.classify(
        f0_list=[],
        embedding=male_proto,
        allow_child=False,
    )
    assert res_m["gender"] == "male"
    assert res_m["gender_confidence"] >= 0.75

    res_f = SpeakerGenderClassifier.classify(
        f0_list=[],
        embedding=female_proto,
        allow_child=False,
    )
    assert res_f["gender"] == "female"
    assert res_f["gender_confidence"] >= 0.75


def test_hybrid_fusion_resolves_overlap_zone_with_prototypes():
    """Trong vùng giao thoa 172 Hz mơ hồ về âm học, vector CAM++ trong prototypes quyết định chính xác giới tính."""
    ambiguous_f0 = [170.0, 172.0, 172.0, 174.0]
    neutral_bands = np.array([0.35, 0.35, 0.35, 0.35, 0.35, 0.32, 0.30, 0.28], dtype=np.float32)

    res_with_female_emb = SpeakerGenderClassifier.classify(
        f0_list=ambiguous_f0,
        centroid=1620.0,
        iqr_f0=15.0,
        band_energies=neutral_bands,
        allow_child=False,
        prototypes={"normal": SpeakerGenderClassifier.get_female_centroid()},
    )
    assert res_with_female_emb["gender"] == "female"

    res_with_male_emb = SpeakerGenderClassifier.classify(
        f0_list=ambiguous_f0,
        centroid=1620.0,
        iqr_f0=15.0,
        band_energies=neutral_bands,
        allow_child=False,
        prototypes={"normal": SpeakerGenderClassifier.get_male_centroid()},
    )
    assert res_with_male_emb["gender"] == "male"


def test_channel_conflict_triggers_review_needed():
    """Khi âm học chỉ rõ giọng nam trầm (115 Hz) nhưng vector CAM++ lại cực giống tâm nữ, bật cờ review_needed."""
    deep_male_f0 = [110.0, 114.0, 116.0, 118.0]
    male_bands = np.array([0.60, 0.55, 0.40, 0.25, 0.15, 0.12, 0.10, 0.08], dtype=np.float32)

    res = SpeakerGenderClassifier.classify(
        f0_list=deep_male_f0,
        centroid=1150.0,
        iqr_f0=12.0,
        band_energies=male_bands,
        allow_child=False,
        embedding=SpeakerGenderClassifier.get_female_centroid(),
    )
    assert res["review_needed"] is True


def test_edge_cases_invalid_embeddings_fallback_gracefully():
    """Vector sai chiều (64 chiều), vector 0 hoặc chứa NaN tự động bỏ qua và dự phòng an toàn về âm học."""
    bad_embs = [
        np.zeros(192, dtype=np.float32),
        np.ones(64, dtype=np.float32),
        np.full(192, np.nan, dtype=np.float32),
    ]
    for bad in bad_embs:
        res = SpeakerGenderClassifier.classify(
            f0_list=[215.0, 220.0, 225.0],
            centroid=1950.0,
            band_energies=np.array([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.45, 0.4], dtype=np.float32),
            embedding=bad,
        )
        assert res["gender"] == "female"

    empty_res = SpeakerGenderClassifier.classify(f0_list=[], embedding=None)
    assert empty_res["gender"] == "male"
    assert empty_res["gender_confidence"] == 0.5


def test_acoustic_classifier_delegates_with_embedding_and_prototypes():
    """AcousticClassifier.classify trong tts_engine.py nhận tham số embedding/prototypes và ủy quyền sang SpeakerGenderClassifier."""
    from src.ai_engines.tts_engine import AcousticClassifier

    res = AcousticClassifier.classify(
        f0_list=[171.0, 172.0, 173.0],
        centroid=1620.0,
        iqr_f0=15.0,
        allow_child=False,
        prototypes={"mean": SpeakerGenderClassifier.get_female_centroid()},
    )
    assert res["gender"] == "female"
    assert res["gender_confidence"] >= 0.70


def test_diarization_sync_updates_mean_prototype_after_visual_reassignment():
    """Khi kiểm chứng thị giác đổi nhãn người nói, _sync_profiles_after_visual_verification cập nhật lại prototypes['mean']."""
    from src.ai_engines.speaker_diarization import CharacterVoiceProfile, SpeakerDiarizationCoordinator
    from src.ai_engines.translator import SubtitleBlock

    p1 = CharacterVoiceProfile(speaker_id="Người nói 1", display_name="Người nói 1")
    p2 = CharacterVoiceProfile(speaker_id="Người nói 2", display_name="Người nói 2")
    profiles = {"Người nói 1": p1, "Người nói 2": p2}

    b0 = SubtitleBlock(index=1, start_time="00:00:01,000", end_time="00:00:03,000", text="Câu 1", speaker="Người nói 2")
    b1 = SubtitleBlock(index=2, start_time="00:00:04,000", end_time="00:00:06,000", text="Câu 2", speaker="Người nói 2")
    blocks = [b0, b1]

    female_vec = SpeakerGenderClassifier.get_female_centroid()
    block_embs = {0: female_vec, 1: female_vec}

    SpeakerDiarizationCoordinator._sync_profiles_after_visual_verification(
        profiles, blocks, block_embeddings=block_embs
    )
    assert "mean" in p2.prototypes
    assert np.allclose(p2.prototypes["mean"], female_vec, atol=1e-4)

