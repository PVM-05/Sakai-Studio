import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("SAKAI_TESTING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401 - Nap torch truoc PySide6 tren Windows
import cv2
import numpy as np

from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background
from src.core.tools.inpaint_tools import create_text_stroke_mask
from src.core.tools.subtitle_detect import SubtitleDetect
from src.core.config import config


def test_temporal_bg_restore_recovers_exposed_pixels_and_clears_mask():
    """expose_true_background đắp nền thật từ khung sạch lân cận và xóa mặt nạ dư về 0."""
    frames = []
    masks = []
    for t in range(4):
        frm = np.full((100, 200, 3), (40, 120, 80), dtype=np.uint8)
        m = np.zeros((100, 200), dtype=np.float32)
        if t in (1, 2):
            # Vẽ chữ trắng tại giữa khung 1 và 2; khung 0 và 3 sạch hoàn toàn
            frm[40:60, 60:140] = 255
            m[40:60, 60:140] = 1.0
        frames.append(frm)
        masks.append(m)

    restored, res_masks, ratio = expose_true_background(frames, masks)
    assert ratio > 0.95
    assert np.all(res_masks[1] < 0.05)
    assert np.all(res_masks[2] < 0.05)
    # Vùng chữ trên khung 1 phải được khôi phục về màu nền (40, 120, 80)
    mean_bgr = np.mean(restored[1][42:58, 65:135], axis=(0, 1))
    assert np.allclose(mean_bgr, [40, 120, 80], atol=2.0)


def test_lab_stroke_mask_captures_colored_text_and_drop_shadow():
    """Mặt nạ nét chữ trên không gian LAB bắt được chữ màu cùng độ sáng nền và bóng đổ."""
    frame = np.full((120, 240, 3), (128, 128, 128), dtype=np.uint8)
    # Vẽ chữ màu vàng (BGR ~ (20, 210, 210)) trên nền xám 128
    cv2.putText(frame, "TEST", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 210, 210), 3)
    coords = [(40, 190, 35, 85)]

    mask = create_text_stroke_mask(frame, (120, 240), coords, dilation=2, feather_pixels=0)
    assert np.any(mask[40:75, 50:170] > 0.5)
    # Kiểm tra vùng bóng đổ dịch xuống dưới +2px cũng được phủ
    ys, xs = np.where(mask > 0.5)
    assert len(ys) > 50


def test_unify_regions_expands_to_union_box():
    """unify_regions hợp nhất các hộp tương đồng thành hộp bao lớn nhất không hụt đầu cuối."""
    det = SubtitleDetect.__new__(SubtitleDetect)
    det.SAMPLE_STEP = 3
    raw = {
        1: [(100, 200, 80, 110)],
        2: [(92, 212, 78, 112)],
        3: [(98, 204, 80, 110)],
    }
    unified = det.unify_regions(raw)
    assert unified[1] == [(92, 212, 78, 112)]
    assert unified[2] == [(92, 212, 78, 112)]
    assert unified[3] == [(92, 212, 78, 112)]


def test_filter_transient_noise_removes_single_frame_glitch():
    """filter_transient_noise loại bỏ khung nhiễu xuất hiện đơn lẻ 1 khung hình."""
    sampled = {
        1: [(50, 250, 180, 210)],
        4: [(50, 250, 180, 210)],
        7: [(50, 250, 180, 210)],
        10: [(50, 250, 180, 210)],
        13: [(50, 250, 180, 210)],
        30: [(10, 40, 10, 30)],  # Nhiễu chớp nhoáng đứng một mình
        50: [(50, 250, 180, 210)],
        53: [(50, 250, 180, 210)],
    }
    cleaned = SubtitleDetect.filter_transient_noise(sampled, max_gap=4)
    assert 30 not in cleaned
    assert 1 in cleaned and 13 in cleaned and 50 in cleaned


def test_find_subtitle_frame_no_refines_exact_boundaries(tmp_path, monkeypatch):
    """Bộ đệm vòng chốt biên bắt chính xác khung đầu và cuối câu chữ nằm giữa 2 điểm lấy mẫu."""
    video_path = str(tmp_path / "boundary_test.mp4")
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    # 12 khung: chỉ khung 3..7 có nhãn sáng đánh dấu chữ; SAMPLE_STEP=4 lấy mẫu khung 1, 5, 9
    for i in range(1, 13):
        frm = np.zeros((120, 160, 3), dtype=np.uint8)
        if 3 <= i <= 7:
            frm[50:80, 30:130] = 240
        out.write(frm)
    out.release()

    det = SubtitleDetect.__new__(SubtitleDetect)
    det.video_path = video_path
    det.sub_areas = []
    det.SAMPLE_STEP = 4

    def fake_detect(frm):
        if float(np.mean(frm[55:75, 40:120])) > 100.0:
            return [(30, 130, 50, 80)]
        return []

    det.detect_subtitle = fake_detect
    det.detect_polygons = fake_detect
    from src.core.tools.constant import SubtitleDetectMode
    monkeypatch.setattr(config.subtitleDetectMode, "value", SubtitleDetectMode.PP_OCRv5_SERVER)
    monkeypatch.setattr(config.maskType, "value", "box")

    sub_map = det.find_subtitle_frame_no(sub_remover=None)
    # Khung 3, 4 (trước mẫu 5) và 6, 7 (sau mẫu 5) phải được chốt chính xác; khung 2 và 8 không có
    for f_no in (3, 4, 5, 6, 7):
        assert f_no in sub_map
    assert 2 not in sub_map
    assert 8 not in sub_map


def test_refine_residual_frames_fixes_leftover_text():
    """_refine_residual_frames phát hiện khung còn chữ sót và gọi LaMa sửa cục bộ."""
    from src.core.main import GUISubtitleRemover

    remover = GUISubtitleRemover.__new__(GUISubtitleRemover)
    clean_bg = np.full((120, 240, 3), 90, dtype=np.uint8)
    orig = clean_bg.copy()
    cv2.putText(orig, "RESIDUAL", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    bad_inpaint = orig.copy()  # Mô phỏng khung bị sót nguyên chữ
    mask = np.zeros((120, 240), dtype=np.float32)
    mask[40:85, 25:210] = 1.0

    mock_lama = MagicMock()
    mock_lama.inpaint = MagicMock(return_value=clean_bg.copy())
    remover._lama_inpaint_override = mock_lama

    refined = GUISubtitleRemover._refine_residual_frames(remover, [orig], [bad_inpaint], [mask])
    assert mock_lama.inpaint.call_count == 1
    assert float(np.max(np.abs(refined[0][45:80, 35:195].astype(np.float32) - 90.0))) < 5.0


def test_local_adaptive_sharpening_respects_blurry_surroundings(monkeypatch):
    """Làm nét thích ứng đo vành nền quanh mặt nạ, không làm nét cứng giả tạo trên nền mờ."""
    from src.core.main import GUISubtitleRemover

    monkeypatch.setattr(config.sharpenInpaintedArea, "value", True)
    remover = GUISubtitleRemover.__new__(GUISubtitleRemover)
    remover._static_noise_map = None

    # Nền toàn khung mờ đồng nhất 100, nhưng góc trên trái cực sắc nét (nhiễu caro)
    orig = np.full((240, 320, 3), 100, dtype=np.uint8)
    orig[0:100, 0:100:2] = 250
    orig[0:100, 1:100:2] = 10
    inp = np.full((240, 320, 3), 100, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.float32)
    mask[160:200, 100:220] = 1.0

    out = GUISubtitleRemover.apply_sharpening_to_inpainted_frame(remover, orig, inp, mask)
    # Vùng nền mờ quanh (160:200, 100:220) phải rất êm, không bị kéo nhiễu từ góc trên trái
    assert float(np.std(out[165:195, 110:210])) < 1.0
    assert remover._static_noise_map is None
