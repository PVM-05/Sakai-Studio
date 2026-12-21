import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("SAKAI_TESTING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401 - Nap torch truoc PySide6 tren Windows
import cv2
import numpy as np

from src.core.tools.inpaint_tools import _finalize_float_mask, blend_inpaint
from src.core.tools.ocr import get_coordinates
from src.ai_engines.inpaint.sttn_auto_inpaint import plan_tiles, _stitch_2d_tiles, _to_tensors
from src.core.tools.adaptive_mask_tracker import AdaptiveMaskTracker, collect_mask_batches


def test_finalize_float_mask_keeps_thin_stroke_core_at_one():
    """Nét chữ mảnh qua _finalize_float_mask vẫn giữ lõi == 1.0, chỉ làm mềm ra ngoài biên."""
    raw = np.zeros((60, 120), dtype=np.uint8)
    raw[28:31, 20:100] = 255  # Nét mảnh cao 3px

    finalized = _finalize_float_mask(raw, feather_pixels=8)
    assert np.all(finalized[28:31, 20:100] == 1.0)
    assert float(finalized[25, 50]) > 0.0
    assert float(finalized[25, 50]) < 1.0

    # blend_inpaint bảo toàn soft >= mask_float
    orig = np.full((60, 120, 3), 255, dtype=np.uint8)
    inp = np.full((60, 120, 3), 40, dtype=np.uint8)
    blended = blend_inpaint(orig, inp, finalized, method="feather", feather_pixels=8)
    assert float(np.mean(blended[28:31, 25:95])) < 60.0


def test_ocr_get_coordinates_outer_bounding_box_for_tilted_text():
    """get_coordinates lấy hộp bao ngoài để không cắt lẹm mép chữ nghiêng."""
    tilted_quad = [[12, 100], [110, 92], [114, 122], [16, 130]]
    coords = get_coordinates([tilted_quad])
    assert coords == [(12, 114, 92, 130)]


def test_sttn_no_double_bgr_rgb_swap():
    """Kiểm chứng qua _to_tensors (Stack): đầu vào BGR đỏ thuần không bị đảo thành xanh."""
    # BGR đỏ thuần: (B=0, G=0, R=255)
    red_bgr = np.full((120, 640, 3), (0, 0, 255), dtype=np.uint8)
    tensor = _to_tensors([red_bgr])  # Shape: (T, C, H, W) trong dải [0, 1], thứ tự RGB
    assert float(tensor[0, 0].mean()) > 0.95  # Kênh R phải ~1.0
    assert float(tensor[0, 2].mean()) < 0.05  # Kênh B phải ~0.0


def test_sttn_plan_tiles_2d_and_stitch():
    """plan_tiles chia lưới ô 640x120 độ phân giải gốc, bỏ ô trống và ghép mượt 2D."""
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    # Vùng chữ lớn 1200x200 ở góc dưới
    mask[800:1000, 300:1500] = 255

    tiles = plan_tiles(mask, tile_w=640, tile_h=120, overlap_x=96, overlap_y=32)
    assert len(tiles) >= 4
    for y1, y2, x1, x2 in tiles:
        assert (y2 - y1) <= 120
        assert (x2 - x1) <= 640
        assert np.any(mask[y1:y2, x1:x2] > 0)

    # Kiểm tra ghép 2D giữ nguyên kích thước vùng bao tổng
    ay1 = min(t[0] for t in tiles)
    ay2 = max(t[1] for t in tiles)
    ax1 = min(t[2] for t in tiles)
    ax2 = max(t[3] for t in tiles)
    ah, aw = ay2 - ay1, ax2 - ax1
    fake_tiles = [
        [np.full((120, 640, 3), 150, dtype=np.uint8) for _ in range(2)]
        for _ in tiles
    ]
    stitched = _stitch_2d_tiles(fake_tiles, tiles, ay1, ax1, ah, aw)
    assert len(stitched) == 2
    assert stitched[0].shape == (ah, aw, 3)
    assert abs(float(np.mean(stitched[0])) - 150.0) < 0.5


def test_refine_until_clean_expands_neighbors_and_caps_passes():
    """refine_until_clean kiểm tra theo bước 3 khung, nới mặt nạ khung lỗi + lân cận, tối đa 2 lượt."""
    from src.core.main import GUISubtitleRemover

    remover = GUISubtitleRemover.__new__(GUISubtitleRemover)
    clean_bg = np.full((120, 240, 3), 90, dtype=np.uint8)
    orig_batch = []
    bad_batch = []
    masks = []
    for idx in range(5):
        orig = clean_bg.copy()
        cv2.putText(orig, "TEXT", (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        orig_batch.append(orig)
        # Khung 3 vẫn còn sót nguyên chữ, các khung khác sạch
        bad_batch.append(orig.copy() if idx == 3 else clean_bg.copy())
        m = np.zeros((120, 240), dtype=np.float32)
        m[40:85, 35:195] = 1.0
        masks.append(m)

    mock_lama = MagicMock()
    mock_lama.inpaint = MagicMock(side_effect=lambda frm, m: clean_bg.copy())
    remover._lama_inpaint_override = mock_lama

    refined = GUISubtitleRemover.refine_until_clean(
        remover, orig_batch, bad_batch, masks, detector=None, check_stride=3, max_passes=2
    )
    # Khung 3 và các khung lân cận (2, 4) được xử lý lại ở lượt 1, lượt 2 thấy sạch và dừng sớm
    assert mock_lama.inpaint.call_count == 3
    assert float(np.max(np.abs(refined[3][45:80, 45:185].astype(np.float32) - 90.0))) < 5.0


def test_adaptive_mask_tracker_on_moving_and_scaling_clip(tmp_path):
    """Kiểm thử AdaptiveMaskTracker trên clip MP4 18 khung có chữ di chuyển và co giãn chiều dài."""
    clip_path = str(tmp_path / "moving_sub.mp4")
    out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
    rng = np.random.default_rng(7)
    base_bg = np.full((180, 320, 3), (50, 70, 60), dtype=np.uint8)
    for x in range(0, 320, 20):
        cv2.line(base_bg, (x, 0), (x, 180), (65, 85, 75), 1)
    base_bg = np.clip(base_bg.astype(np.int16) + rng.integers(-2, 3, base_bg.shape), 0, 255).astype(np.uint8)

    for i in range(18):
        frm = base_bg.copy()
        text = "SHORT" if i < 9 else "MUCH LONGER SUB"
        x_pos = 30 + i * 3
        y_pos = 135 - (i // 3)
        cv2.putText(frm, text, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 40), 2)
        out.write(frm)
    out.release()

    def fake_ocr(frm):
        # Giả lập OCR tìm được hộp chữ sáng vàng trong khung
        hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
        mask_txt = (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 150)
        ys, xs = np.where(mask_txt)
        if len(xs) == 0:
            return []
        return [(int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1)]

    tracker = AdaptiveMaskTracker(ocr_detector=fake_ocr, reanchor_interval=6, dilation=3)
    batches = list(collect_mask_batches(tracker.run(clip_path, init_box=(25, 130, 110, 145)), batch_size=10))
    assert len(batches) == 2
    all_masks = {}
    for b in batches:
        all_masks.update(b)
    assert len(all_masks) == 18
    # Khung cuối (chữ dài hơn) phải có bề ngang mặt nạ lớn hơn khung đầu
    xs_first = np.where(all_masks[1] > 0)[1]
    xs_last = np.where(all_masks[18] > 0)[1]
    assert len(xs_first) > 0 and len(xs_last) > 0
    assert (int(xs_last.max()) - int(xs_last.min())) > (int(xs_first.max()) - int(xs_first.min()))


def test_processor_whisper_srt_fallback_runs_outside_import_error():
    """Khối Whisper dự phòng trong processor.py phải nằm ngoài nhánh except ImportError."""
    src_text = Path(__file__).resolve().parents[1].joinpath("src", "core", "processor.py").read_text(encoding="utf-8")
    idx_try = src_text.rindex("from src.ai_engines import whisper_fallback as _wf")
    line_start = src_text.rfind("\n", 0, idx_try) + 1
    snippet = src_text[line_start : line_start + 700]
    lines = snippet.splitlines()
    # Dòng extract_audio_to_temp nằm trong khối try bảo vệ (thụt 4 space so với try trong cùng cấp import)
    import_indent = len(lines[0]) - len(lines[0].lstrip())
    extract_line = next(ln for ln in lines if "extract_audio_to_temp" in ln)
    extract_indent = len(extract_line) - len(extract_line.lstrip())
    assert extract_indent == import_indent


def test_tts_engine_appends_slot_dur_and_omnivoice_no_dead_call():
    """tts_engine.py lưu slot_dur ở cả hai nhánh append và omnivoice_interface.py không còn mã chết."""
    tts_text = Path(__file__).resolve().parents[1].joinpath("src", "ai_engines", "tts_engine.py").read_text(encoding="utf-8")
    assert tts_text.count('"slot_dur": avail_before_next or slot_duration') >= 2

    omni_text = Path(__file__).resolve().parents[1].joinpath("src", "desktop", "ui", "omnivoice_interface.py").read_text(encoding="utf-8")
    assert "set_character_profiles" not in omni_text

def test_blend_preserves_identical_background():
    """Hòa trộn hai nền giống nhau không được tạo viền lệch một mức sáng."""
    from src.core.tools.inpaint_tools import blend_inpaint
    background = np.full((120, 240, 3), 90, dtype=np.uint8)
    mask = np.zeros((120, 240), dtype=np.float32)
    mask[40:85, 35:195] = 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    for feather in (4, 8, 14, 30):
        result = blend_inpaint(background, background.copy(), mask, feather_pixels=feather)
        np.testing.assert_array_equal(result, background)
