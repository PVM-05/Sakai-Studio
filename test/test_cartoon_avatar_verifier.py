"""Kiểm thử đơn vị cho nhánh nhận diện chân dung hoạt họa CartoonAvatarVerifier."""

import cv2
import numpy as np

from src.ai_engines.visual_speaker_verifier import (
    CartoonAvatarVerifier,
    VisualVerificationResult,
    VisualVerificationStatus,
)


def _make_synthetic_cartoon_video(path: str, fps: int = 10, duration_s: int = 6):
    """Tạo video giả lập với 3 đoạn: đầu góc trái, giữa nền trống, cuối dịch góc giữa phải."""
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    total_frames = fps * duration_s
    for idx in range(total_frames):
        t = idx / float(fps)
        # Tạo nền chuyển động nhẹ mô phỏng video thực tế
        frame = np.full((h, w, 3), 25 + (idx % 5) * 4, dtype=np.uint8)
        cv2.line(frame, ((idx * 12) % w, 20), (((idx * 12) + 40) % w, 60), (60, 60, 60), 2)

        if t < 2.0:
            # Nhân vật A ở góc dưới trái
            cv2.rectangle(frame, (15, 130), (95, 225), (220, 190, 50), -1)
            cv2.circle(frame, (55, 165), 18, (40, 40, 200), -1)
        elif t >= 4.0:
            # Nhân vật B dịch sang vùng giữa phải phía dưới
            cv2.rectangle(frame, (195, 135), (275, 225), (40, 120, 230), -1)
            cv2.rectangle(frame, (215, 155), (255, 195), (240, 240, 240), -1)
        writer.write(frame)
    writer.release()


def _make_moving_background_only_video(path: str, fps: int = 10, duration_s: int = 2):
    """Tạo video giả lập chỉ có cảnh nền chuyển động mạnh ở nửa dưới mà không có chân dung tĩnh."""
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    total_frames = fps * duration_s
    for idx in range(total_frames):
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        # Các khối sáng di chuyển nhanh qua toàn bộ nửa dưới khung hình
        offset_x = (idx * 35) % w
        for k in range(4):
            x0 = (offset_x + k * 80) % w
            x1 = min(w - 1, x0 + 36)
            cv2.rectangle(frame, (x0, 125), (x1, 225), (220, 220, 220), -1)
            cv2.line(frame, (x0, 130), (x1, 220), (30, 30, 200), 3)
        writer.write(frame)
    writer.release()


def test_extract_portrait_patch_sparse_and_shifted(tmp_path):
    """Chân dung dịch chuyển vẫn bắt được và cảnh vắng mặt trả về None."""
    vid_path = str(tmp_path / "cheems_mock.mp4")
    _make_synthetic_cartoon_video(vid_path)

    verifier = CartoonAvatarVerifier()
    patch_a = verifier.extract_cue_portrait_patch(vid_path, 0.2, 1.8)
    patch_absent = verifier.extract_cue_portrait_patch(vid_path, 2.2, 3.8)
    patch_b = verifier.extract_cue_portrait_patch(vid_path, 4.2, 5.8)

    assert patch_a is not None
    assert patch_absent is None
    assert patch_b is not None
    assert patch_a.shape == (64, 64)
    assert patch_b.shape == (64, 64)
    diff_ab = float(np.mean(np.abs(patch_a.astype(np.float32) - patch_b.astype(np.float32))))
    assert diff_ab >= 20.0


def test_extract_portrait_patch_rejects_moving_background_without_portrait(tmp_path):
    """Cảnh nền chuyển động liên tục ở nửa dưới không có chân dung tĩnh phải trả về None."""
    vid_path = str(tmp_path / "moving_bg.mp4")
    _make_moving_background_only_video(vid_path)

    verifier = CartoonAvatarVerifier()
    patch = verifier.extract_cue_portrait_patch(vid_path, 0.1, 1.9)
    assert patch is None


def test_extract_same_shifted_portrait_on_moving_background_clusters_together(tmp_path):
    """Cùng một nhân vật dịch vị trí trên nền chuyển động vẫn được gom chung một cụm."""
    vid_path = str(tmp_path / "shifted_same.mp4")
    w, h, fps = 320, 240, 10
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(vid_path, fourcc, fps, (w, h))
    for idx in range(40):
        t = idx / float(fps)
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        # Nền chuyển động toàn màn hình kể cả nửa dưới
        offset_x = (idx * 35) % w
        for k in range(4):
            x0 = (offset_x + k * 80) % w
            x1 = min(w - 1, x0 + 30)
            cv2.rectangle(frame, (x0, 125), (x1, 225), (180, 180, 180), -1)

        # Vẽ cùng một chân dung tĩnh nhưng dịch từ bên trái sang bên phải ở nửa sau
        px = 20 if t < 2.0 else 210
        cv2.rectangle(frame, (px, 132), (px + 80, 222), (220, 190, 50), -1)
        cv2.circle(frame, (px + 40, 168), 18, (40, 40, 200), -1)
        writer.write(frame)
    writer.release()

    verifier = CartoonAvatarVerifier(cluster_threshold=15.0)
    patch_left = verifier.extract_cue_portrait_patch(vid_path, 0.2, 1.8)
    patch_right = verifier.extract_cue_portrait_patch(vid_path, 2.2, 3.8)
    assert patch_left is not None
    assert patch_right is not None

    cue_to_cluster, centroids = verifier.cluster_portrait_patches({0: patch_left, 1: patch_right})
    assert cue_to_cluster[0] == cue_to_cluster[1]
    assert len(centroids) == 1


def test_extract_portrait_patch_invalid_inputs(tmp_path):
    """Đường dẫn không tồn tại hoặc khoảng thời gian không hợp lệ trả về None an toàn."""
    verifier = CartoonAvatarVerifier()
    assert verifier.extract_cue_portrait_patch(str(tmp_path / "missing.mp4"), 0.0, 1.0) is None
    assert verifier.extract_cue_portrait_patch("", 0.0, 1.0) is None

    vid_path = str(tmp_path / "valid.mp4")
    _make_synthetic_cartoon_video(vid_path)
    assert verifier.extract_cue_portrait_patch(vid_path, 1.5, 1.5) is None
    assert verifier.extract_cue_portrait_patch(vid_path, 2.0, 1.0) is None
    assert verifier.extract_cue_portrait_patch(vid_path, 0.2, 1.8, num_samples=0) is None


def test_portrait_clustering_separates_distinct_and_merges_noisy():
    """Gom cụm phân tách các ảnh chênh lệch lớn và gộp ảnh nhiễu nội cụm nhỏ."""
    rng = np.random.default_rng(42)
    base_a = np.full((64, 64), 40.0, dtype=np.float32)
    base_a[16:48, 16:48] = 180.0
    base_b = np.full((64, 64), 200.0, dtype=np.float32)
    base_b[16:48, 16:48] = 60.0

    a1 = np.clip(base_a + rng.normal(0, 4.0, base_a.shape), 0, 255).astype(np.float32)
    a2 = np.clip(base_a + rng.normal(0, 4.0, base_a.shape), 0, 255).astype(np.float32)
    b1 = np.clip(base_b + rng.normal(0, 4.0, base_b.shape), 0, 255).astype(np.float32)

    verifier = CartoonAvatarVerifier(cluster_threshold=15.0)
    cue_to_cluster, centroids = verifier.cluster_portrait_patches({0: a1, 1: a2, 2: b1})

    assert cue_to_cluster[0] == cue_to_cluster[1]
    assert cue_to_cluster[2] != cue_to_cluster[0]
    assert len(centroids) == 2


def test_majority_voting_and_identical_avatar_ambiguity():
    """Cụm đạt đa số phiếu được gán nhãn; cụm chia phiếu ngang nhau bị đánh dấu không thể phân biệt."""
    verifier = CartoonAvatarVerifier()
    cue_to_cluster = {
        0: 0, 1: 0, 2: 0, 3: 0,  # Cụm 0: 3 câu Sếp tin cậy cao, 1 câu Cheems cần xem xét
        4: 1, 5: 1, 6: 1, 7: 1,  # Cụm 1: 2 câu Lão Ngũ, 2 câu Bác tài trùng ngoại hình
    }
    cues = [
        {"id": 0, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 1, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 2, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 3, "speaker": "Cheems", "confidence_level": "review_needed"},
        {"id": 4, "speaker": "Lão Ngũ", "confidence_level": "high"},
        {"id": 5, "speaker": "Lão Ngũ", "confidence_level": "high"},
        {"id": 6, "speaker": "Bác tài", "confidence_level": "high"},
        {"id": 7, "speaker": "Bác tài", "confidence_level": "high"},
    ]

    cluster_map, cluster_reasons = verifier.map_clusters_to_speakers(cue_to_cluster, cues)
    assert cluster_map[0] == "Sếp"
    assert cluster_map[1] is None
    assert "trùng" in cluster_reasons[1].lower() or "không thể phân biệt" in cluster_reasons[1].lower()


def test_clustering_and_voting_edge_cases_and_dataclasses():
    """Kiểm tra các trường hợp rỗng, nhãn chưa xác định và kiểu dữ liệu kết quả."""
    verifier = CartoonAvatarVerifier()
    empty_map, empty_centroids = verifier.cluster_portrait_patches({})
    assert empty_map == {}
    assert empty_centroids == {}

    map_empty_cues, reasons_empty = verifier.map_clusters_to_speakers({}, [])
    assert map_empty_cues == {}
    assert reasons_empty == {}

    # Cụm chỉ toàn câu chưa xác định hoặc thiếu biên chênh lệch phải trả về None
    cue_to_cluster = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}
    cues = [
        {"id": 0, "speaker": "Chưa xác định", "confidence_level": "unassigned"},
        {"id": 1, "speaker": "", "confidence_level": "unassigned"},
        {"id": 2, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 3, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 4, "speaker": "Sếp", "confidence_level": "high"},
        {"id": 5, "speaker": "Cheems", "confidence_level": "high"},
        {"id": 6, "speaker": "Cheems", "confidence_level": "high"},
    ]
    cluster_map, _ = verifier.map_clusters_to_speakers(cue_to_cluster, cues)
    assert cluster_map[0] is None
    # Cụm 1 đạt đúng biên 60% so với 40% (chênh lệch 20%)
    assert cluster_map[1] == "Sếp"

    res = VisualVerificationResult(
        cue_index=1,
        status=VisualVerificationStatus.VISUAL_ABSENT,
        visual_speaker="",
        confidence=0.0,
        cluster_id=-1,
        reason="Không phát hiện chân dung tĩnh trong câu thoại",
    )
    assert res.status == VisualVerificationStatus.VISUAL_ABSENT
    assert res.status.value == "visual_absent"
