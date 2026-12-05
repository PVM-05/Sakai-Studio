import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("SAKAI_TESTING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401 - Nap torch truoc PySide6 tren Windows
import cv2
import numpy as np

from src.core.tools.video_io import FFmpegVideoWriter, build_color_metadata_ffmpeg_args
from src.core.tools.subtitle_cache import (
    build_subtitle_cache_key,
    save_cached_subtitle_map,
    load_cached_subtitle_map,
)
from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background
from src.core.tools.subtitle_detect import SubtitleDetect
from src.core.tools.constant import SubtitleDetectMode
from src.core.config import config


def test_ffmpeg_writer_uses_high_quality_presets_and_color_metadata():
    """FFmpegVideoWriter dùng cấu hình nén chất lượng cao và truyền đúng thông số màu gốc."""
    writer = FFmpegVideoWriter.__new__(FFmpegVideoWriter)
    writer.fps = 25.0
    writer.size = (1920, 1080)
    writer.color_metadata = {
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
        "color_range": "tv",
    }

    nvenc_args = writer._build_extra_args("h264_nvenc")
    assert "-preset" in nvenc_args and nvenc_args[nvenc_args.index("-preset") + 1] == "p5"
    assert "-spatial-aq" in nvenc_args
    assert "-temporal-aq" in nvenc_args
    assert "-colorspace" in nvenc_args and nvenc_args[nvenc_args.index("-colorspace") + 1] == "bt709"

    x264_args = writer._build_extra_args("libx264")
    assert "-preset" in x264_args and x264_args[x264_args.index("-preset") + 1] == "fast"
    assert "-crf" in x264_args and x264_args[x264_args.index("-crf") + 1] == "17"
    assert "-color_range" in x264_args and x264_args[x264_args.index("-color_range") + 1] == "tv"

    bad_args = build_color_metadata_ffmpeg_args({"color_space": "invalid_xyz", "color_range": "pc"})
    assert bad_args == ["-color_range", "pc"]


def test_temporal_bg_restore_aligns_panning_camera():
    """expose_true_background căn chỉnh chuyển động lia máy để đắp nền thật từ khung lân cận."""
    rng = np.random.default_rng(42)
    bg_canvas = np.zeros((160, 320, 3), dtype=np.uint8)
    # Tạo họa tiết nền đa dạng không tuần hoàn để phaseCorrelate ước lượng dịch chuyển chính xác
    for _ in range(35):
        cx = int(rng.integers(10, 310))
        cy = int(rng.integers(10, 150))
        rx = int(rng.integers(6, 22))
        ry = int(rng.integers(6, 22))
        col = tuple(int(c) for c in rng.integers(30, 210, size=3))
        cv2.rectangle(bg_canvas, (cx - rx, cy - ry), (cx + rx, cy + ry), col, -1)
    bg_canvas = cv2.GaussianBlur(bg_canvas, (3, 3), 0)

    frames = []
    masks = []
    # Dịch chuyển cửa sổ cắt ngang +4px mỗi khung hình (mô phỏng lia máy quay)
    for t in range(5):
        x_off = t * 4
        frm = bg_canvas[:, x_off : x_off + 240].copy()
        m = np.zeros((160, 240), dtype=np.float32)
        if t == 2:
            # Khung giữa bị chữ trắng che vùng (70:95, 90:150), các khung khác sạch hoàn toàn
            frm[70:95, 90:150] = 255
            m[70:95, 90:150] = 1.0
        frames.append(frm)
        masks.append(m)

    restored, res_masks, ratio = expose_true_background(frames, masks, enable_motion_align=True)
    assert ratio > 0.85
    assert np.count_nonzero(res_masks[2] > 0.05) < 50
    expected_patch = bg_canvas[72:93, 8 + 92 : 8 + 148]
    diff_mean = float(np.mean(np.abs(restored[2][72:93, 92:148].astype(np.float32) - expected_patch.astype(np.float32))))
    assert diff_mean < 10.0


def test_sttn_auto_residual_refinement_cleans_leftover_crop():
    """_refine_sttn_chunk_residual tự động sửa cục bộ vùng cắt còn sót nét chữ."""
    from src.ai_engines.inpaint.sttn_auto_inpaint import STTNAutoInpaint

    clean_crop = np.full((80, 200, 3), 85, dtype=np.uint8)
    orig_crop = clean_crop.copy()
    cv2.putText(orig_crop, "LEFTOVER", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    frames_hr = [orig_crop.copy()]
    m = np.zeros((80, 200, 1), dtype=np.float32)
    m[20:60, 15:185, 0] = 1.0
    frame_masks = [m]
    inpaint_area = [(0, 80, 0, 200)]
    orig_crops_by_k = {0: [orig_crop.copy()]}

    sub_rem = MagicMock()
    sub_rem._lama_inpaint_override = MagicMock()
    sub_rem._lama_inpaint_override.inpaint = MagicMock(return_value=clean_crop.copy())

    STTNAutoInpaint._refine_sttn_chunk_residual(
        orig_crops_by_k, frames_hr, frame_masks, inpaint_area, sub_rem, feather_px=4
    )
    assert sub_rem._lama_inpaint_override.inpaint.call_count == 1
    assert float(np.max(np.abs(frames_hr[0][25:55, 25:175].astype(np.float32) - 85.0))) < 5.0


def test_subtitle_cache_roundtrip_boxes_and_polygons(tmp_path):
    """Lưu và nạp lại bộ nhớ đệm bản đồ phụ đề nguyên vẹn cho cả hộp và đa giác."""
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake_video_bytes_12345")

    k1 = build_subtitle_cache_key(str(video_file), [(800, 950, 200, 1000)], "PP_OCRv5_SERVER", "stroke", "auto")
    k2 = build_subtitle_cache_key(str(video_file), [(800, 950, 200, 1000)], "RAPID_OCR", "stroke", "auto")
    assert k1 is not None and k2 is not None and k1 != k2

    poly = np.array([[10, 20], [100, 20], [100, 50], [10, 50]], dtype=np.int32)
    sub_map = {1: [(200, 1000, 800, 950)], 2: [poly]}

    cache_dir = str(tmp_path / "cache")
    saved = save_cached_subtitle_map(k1, sub_map, cache_dir=cache_dir, max_files=2)
    assert saved is not None and os.path.exists(saved)

    loaded = load_cached_subtitle_map(k1, cache_dir=cache_dir)
    assert loaded is not None
    assert loaded[1] == [(200, 1000, 800, 950)]
    assert isinstance(loaded[2][0], np.ndarray) and np.array_equal(loaded[2][0], poly)

    # Kiểm tra dọn tệp cũ vượt quá max_files=2
    save_cached_subtitle_map("extra_a", {1: [(1, 2, 3, 4)]}, cache_dir=cache_dir, max_files=2)
    save_cached_subtitle_map("extra_b", {1: [(1, 2, 3, 4)]}, cache_dir=cache_dir, max_files=2)
    assert len(list((tmp_path / "cache").glob("*.json"))) <= 2

    # Kiểm tra GUISubtitleRemover._get_subtitle_map dùng cache ở lần gọi thứ hai
    from src.core.main import GUISubtitleRemover
    remover = GUISubtitleRemover.__new__(GUISubtitleRemover)
    remover.cached_sub_list = None
    remover.last_sub_list = None
    remover.is_picture = False
    remover.video_path = str(video_file)
    remover.sub_areas = [(800, 950, 200, 1000)]
    remover.frame_count = 10
    remover.append_output = MagicMock()
    remover.report_detect_progress = MagicMock()

    mock_det = MagicMock()
    mock_det.find_subtitle_frame_no = MagicMock(return_value={1: [(200, 1000, 800, 950)]})
    first_res = GUISubtitleRemover._get_subtitle_map(remover, mock_det, use_disk_cache=True)
    assert first_res == {1: [(200, 1000, 800, 950)]}
    assert mock_det.find_subtitle_frame_no.call_count == 1

    remover.cached_sub_list = None
    second_res = GUISubtitleRemover._get_subtitle_map(remover, mock_det, use_disk_cache=True)
    assert second_res == {1: [(200, 1000, 800, 950)]}
    # Lần 2 phải nạp từ đĩa mà không gọi lại find_subtitle_frame_no
    assert mock_det.find_subtitle_frame_no.call_count == 1


def test_subtitle_detect_skips_duplicate_static_rois(tmp_path, monkeypatch):
    """find_subtitle_frame_no bỏ qua các vùng cắt trùng lặp liên tiếp để tăng tốc quét chữ."""
    video_path = str(tmp_path / "static_sub.mp4")
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
    static_frame = np.full((180, 320, 3), 40, dtype=np.uint8)
    cv2.putText(static_frame, "STATIC SUB", (60, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for _ in range(24):
        out.write(static_frame)
    out.release()

    det = SubtitleDetect.__new__(SubtitleDetect)
    det.video_path = video_path
    det.sub_areas = [(110, 170, 40, 280)]
    det.SAMPLE_STEP = 1

    calls = {"n": 0}

    def fake_detect(frm):
        calls["n"] += 1
        return [(50, 270, 120, 160)]

    det.detect_subtitle = fake_detect
    det.detect_polygons = fake_detect
    monkeypatch.setattr(config.subtitleDetectMode, "value", SubtitleDetectMode.PP_OCRv5_SERVER)
    monkeypatch.setattr(config.maskType, "value", "box")

    sub_map = det.find_subtitle_frame_no(sub_remover=None)
    assert len(sub_map) == 24
    # Nhờ bỏ qua vùng cắt trùng lặp, số lần gọi OCR thực tế phải giảm ít nhất một nửa
    assert calls["n"] <= 6
