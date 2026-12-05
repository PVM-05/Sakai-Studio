import configparser
import os
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("SAKAI_TESTING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401 - Nap torch truoc PySide6 tren Windows
import cv2
import numpy as np
import pytest

from src.core.tools.inpaint_tools import (
    get_inpaint_area_by_mask,
    detect_scene_cuts_in_frames,
    blend_inpaint,
    apply_temporal_smoothing,
)
from src.ai_engines.inpaint.smart_router import (
    SegmentProfile,
    analyze_segment,
    select_optimal_inpaint_mode,
)
from src.core.tools.constant import InpaintMode


def test_blend_inpaint_no_double_feather_and_local_color_match():
    """blend_inpaint không làm mềm kép ở vùng lõi và cân bằng màu cục bộ tốt trên nền hai nửa sáng tối."""
    h, w = 120, 240
    orig = np.zeros((h, w, 3), dtype=np.uint8)
    orig[:, : w // 2] = 40
    orig[:, w // 2 :] = 200
    # Vẽ chữ trắng giả lập ở vùng lõi
    orig[45:75, 80:160] = 255

    # Ảnh phục hồi đúng nền sạch ở hai nửa nhưng lệch sáng nhẹ +8
    inp = np.zeros((h, w, 3), dtype=np.uint8)
    inp[:, : w // 2] = 48
    inp[:, w // 2 :] = 208

    # Tạo mặt nạ đã được làm mềm trước
    mask = np.zeros((h, w), dtype=np.float32)
    mask[45:75, 80:160] = 1.0
    mask_feathered = cv2.GaussianBlur(mask, (9, 9), 0)
    mask_feathered[45:75, 80:160] = 1.0

    blended = blend_inpaint(orig, inp, mask_feathered, method="feather", feather_pixels=8)
    # Vùng lõi bên trái (vốn bị chữ trắng 255 che) phải sạch gần 40, không bị rò rỉ chữ trắng
    assert float(np.mean(blended[50:70, 90:110])) < 65.0
    # Vùng lõi bên phải phải sạch gần 200
    assert float(np.mean(blended[50:70, 130:150])) > 180.0


def test_get_inpaint_area_by_mask_respects_padding_and_multiple():
    """get_inpaint_area_by_mask hỗ trợ tham số padding tùy chỉnh và giữ bội số chuẩn."""
    mask = np.zeros((360, 640), dtype=np.uint8)
    mask[240:280, 220:420] = 255

    area_32 = get_inpaint_area_by_mask(640, 360, 120, mask, multiple=16, padding=32)
    area_96 = get_inpaint_area_by_mask(640, 360, 120, mask, multiple=16, padding=96)

    assert len(area_32) == 1 and len(area_96) == 1
    y1_32, y2_32, x1_32, x2_32 = area_32[0]
    y1_96, y2_96, x1_96, x2_96 = area_96[0]
    assert (x2_96 - x1_96) > (x2_32 - x1_32)
    assert (x2_96 - x1_96) % 16 == 0
    assert (y2_96 - y1_96) % 16 == 0


def test_detect_scene_cuts_in_frames_splits_dark_to_bright():
    """detect_scene_cuts_in_frames tách đúng đoạn chuyển cảnh đột ngột và giữ nguyên cảnh liên tục."""
    dark_scene = [np.full((90, 160, 3), 20, dtype=np.uint8) for _ in range(4)]
    for idx, f in enumerate(dark_scene):
        f[:, :, 0] = 40 + idx * 2
    bright_scene = [np.full((90, 160, 3), 220, dtype=np.uint8) for _ in range(4)]
    for f in bright_scene:
        f[:, :, 2] = 250

    cuts = detect_scene_cuts_in_frames(dark_scene + bright_scene)
    assert cuts == [(0, 4), (4, 8)]

    continuous = detect_scene_cuts_in_frames(dark_scene)
    assert continuous == [(0, 4)]


def test_apply_temporal_smoothing_ignores_inner_mask_changes():
    """apply_temporal_smoothing đo chuyển động trên vành nền sạch, không bị chữ thay đổi bên trong làm nhiễu."""
    orig_frames = []
    inp_frames = []
    for t in range(5):
        f = np.full((80, 120, 3), 100, dtype=np.uint8)
        # Vùng chữ bên trong mặt nạ thay đổi cực mạnh mỗi khung hình
        f[30:50, 40:80] = 255 if t % 2 == 0 else 0
        orig_frames.append(f)

        inp = np.full((80, 120, 3), 100, dtype=np.uint8)
        # Khung giữa bị lệch nhiễu nhẹ +20
        if t == 2:
            inp[30:50, 40:80] = 120
        inp_frames.append(inp)

    mask = np.zeros((80, 120), dtype=np.float32)
    mask[30:50, 40:80] = 1.0

    smoothed = apply_temporal_smoothing(orig_frames, inp_frames, mask, radius=2, motion_threshold=8.0)
    # Vì nền bên ngoài đứng yên, khung 2 phải được kéo về gần 100
    assert float(np.mean(smoothed[2][35:45, 50:70])) < 110.0


def test_sttn_auto_horizontal_tiling_and_stitching():
    """Phụ đề rộng >640px được chia lát chồng lấn 640px và ghép mượt giữ nguyên kích thước gốc."""
    from src.ai_engines.inpaint.sttn_auto_inpaint import _build_horizontal_tiles, _stitch_horizontal_tiles, STTNInpaint

    tiles = _build_horizontal_tiles(1200, tile_w=640, overlap=96)
    assert len(tiles) >= 2
    for x1, x2 in tiles:
        assert (x2 - x1) == 640

    fake_tiles_out = [
        [np.full((120, 640, 3), 128, dtype=np.uint8) for _ in range(3)]
        for _ in tiles
    ]
    stitched = _stitch_horizontal_tiles(fake_tiles_out, tiles, actual_h=100, actual_w=1200)
    assert len(stitched) == 3
    assert stitched[0].shape == (100, 1200, 3)
    assert int(np.mean(stitched[0])) == 128

    # Kiểm tra STTNInpaint.__call__ gọi inpaint theo từng lát khi width > 640
    sttn = STTNInpaint.__new__(STTNInpaint)
    sttn.neighbor_stride = 5
    sttn.ref_length = 10
    seen_shapes = []

    def fake_inpaint(frames):
        seen_shapes.append((len(frames), frames[0].shape))
        return [f.copy() for f in frames]

    sttn.inpaint = fake_inpaint
    frames = [np.full((240, 1280, 3), 90, dtype=np.uint8) for _ in range(3)]
    mask = np.zeros((240, 1280), dtype=np.float32)
    mask[180:210, 80:1180] = 1.0
    out = STTNInpaint.__call__(sttn, mask, input_frames=frames)
    assert len(out) == 3
    assert len(seen_shapes) >= 2
    assert all(shape == (120, 640, 3) for _, shape in seen_shapes)


def test_sttn_det_crops_horizontally_and_preserves_bgr_color():
    """STTNDetInpaint cắt đúng vùng ngang [xmin:xmax] và giữ đúng kênh màu BGR."""
    from src.ai_engines.inpaint.sttn_det_inpaint import STTNDetInpaint

    det = STTNDetInpaint.__new__(STTNDetInpaint)
    det.model_input_width = 432
    det.model_input_height = 240
    det.neighbor_stride = 5
    det.ref_length = 10

    captured_bgr = []

    def fake_inpaint(frames, masks):
        captured_bgr.append(frames[0].copy())
        return [f.copy() for f in frames]

    det.inpaint = fake_inpaint
    # Tạo ảnh màu xanh dương thuần (B=255, G=0, R=0) kích thước 360x640
    frames = [np.full((360, 640, 3), (255, 0, 0), dtype=np.uint8) for _ in range(2)]
    mask = np.zeros((360, 640), dtype=np.float32)
    mask[250:290, 260:380] = 1.0

    out = STTNDetInpaint.__call__(det, frames, mask)
    assert len(out) == 2
    # Đầu vào cho STTNDetInpaint.inpaint phải giữ nguyên BGR (kênh 0=255, kênh 2=0) để Stack đổi BGR->RGB đúng 1 lần
    assert float(np.mean(captured_bgr[0][:, :, 0])) > 240.0
    assert float(np.mean(captured_bgr[0][:, :, 2])) < 15.0
    # Đầu ra BGR giữ nguyên màu xanh dương thuần
    assert float(np.mean(out[0][260:280, 280:360, 0])) > 240.0


def test_lama_inpaint_handles_short_mask_list_and_oom_fallback():
    """LamaInpaint xử lý an toàn danh sách mask ngắn hơn khung hình và tự lùi về từng khung khi OOM."""
    from src.ai_engines.inpaint.lama_inpaint import LamaInpaint

    lama = LamaInpaint.__new__(LamaInpaint)
    lama.device = torch.device("cpu")
    lama.model = MagicMock(side_effect=MemoryError("CUDA out of memory"))
    lama.inpaint = MagicMock(side_effect=lambda img, m: img.copy())

    imgs = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
    masks = [np.ones((64, 64, 1), dtype=np.float32) for _ in range(3)]
    res = LamaInpaint._inpaint_batch(lama, imgs, masks)
    assert len(res) == 3
    assert lama.inpaint.call_count == 3

    # Kiểm tra __call__ với mask list ngắn hơn input_frames không bị IndexError
    lama._inpaint_batch = MagicMock(side_effect=lambda c_imgs, c_masks: [im.copy() for im in c_imgs])
    full_frames = [np.zeros((160, 320, 3), dtype=np.uint8) for _ in range(3)]
    short_masks = [np.ones((160, 320), dtype=np.float32)]  # Chỉ có 1 phần tử cho 3 khung
    out = LamaInpaint.__call__(lama, full_frames, short_masks)
    assert len(out) == 3


def test_propainter_supports_per_frame_mask_list():
    """PropainterInpaint.__call__ hỗ trợ danh sách mặt nạ theo từng khung hình."""
    from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint

    pp = PropainterInpaint.__new__(PropainterInpaint)
    pp.mask_dilation = 1
    pp.flow_mask_dilation = 4

    seen_mask_types = []

    def fake_inpaint(frames, mask):
        seen_mask_types.append(type(mask))
        assert isinstance(mask, list) and len(mask) == len(frames)
        return [f.copy() for f in frames]

    pp.inpaint = fake_inpaint
    frames = [np.full((160, 320, 3), 80, dtype=np.uint8) for _ in range(3)]
    masks = []
    for i in range(3):
        m = np.zeros((160, 320), dtype=np.float32)
        m[100:120, 40 + i * 20 : 120 + i * 20] = 1.0
        masks.append(m)

    out = PropainterInpaint.__call__(pp, frames, masks)
    assert len(out) == 3
    assert seen_mask_types == [list]


def test_smart_router_selects_optimal_models():
    """Bộ điều phối Tự động thông minh chọn đúng mô hình cho từng kịch bản."""
    # 1. Ảnh tĩnh -> LaMa
    m_pic, _ = select_optimal_inpaint_mode(SegmentProfile(10.0, 0.05, 0.0, 1, 300, 60, 6.0, False, True))
    assert m_pic == "lama"

    # 2. Bám đuổi đối tượng di chuyển -> LaMa
    m_track, _ = select_optimal_inpaint_mode(SegmentProfile(6.0, 0.05, 0.4, 20, 300, 60, 6.0, True, False))
    assert m_track == "lama"

    # 3. Chuyển động mạnh + đủ VRAM -> ProPainter
    m_pp, _ = select_optimal_inpaint_mode(SegmentProfile(6.5, 0.06, 0.01, 20, 640, 120, 6.0, False, False))
    assert m_pp == "propainter"

    # 4. Chuyển động nhẹ/vừa hoặc VRAM hạn chế -> STTN Det
    m_sttn, _ = select_optimal_inpaint_mode(SegmentProfile(2.5, 0.06, 0.01, 20, 640, 120, 2.5, False, False))
    assert m_sttn == "sttn_det"

    # 5. Nền tĩnh -> LaMa
    m_static, _ = select_optimal_inpaint_mode(SegmentProfile(0.5, 0.06, 0.0, 20, 640, 120, 6.0, False, False))
    assert m_static == "lama"

    # Kiểm tra analyze_segment đo đúng motion_score cho nền tĩnh vs nền chuyển động
    static_frames = [np.full((90, 160, 3), 100, dtype=np.uint8) for _ in range(6)]
    prof_static = analyze_segment(static_frames, np.zeros((90, 160), dtype=np.float32))
    assert prof_static.motion_score < 1.0

    moving_frames = [np.full((90, 160, 3), (i * 30) % 255, dtype=np.uint8) for i in range(6)]
    prof_moving = analyze_segment(moving_frames, np.zeros((90, 160), dtype=np.float32))
    assert prof_moving.motion_score >= 4.0


def test_smart_auto_enum_and_language_files_consistent():
    """InpaintMode.SMART_AUTO đồng bộ giữa các tệp cấu hình và toàn bộ 7 tệp ngôn ngữ .ini."""
    assert InpaintMode.SMART_AUTO.value == "smart-auto"
    ini_dir = Path(__file__).resolve().parents[1] / "src" / "core" / "interface"
    ini_files = sorted(ini_dir.glob("*.ini"))
    assert len(ini_files) == 7

    for ini_path in ini_files:
        cp = configparser.ConfigParser()
        cp.read(ini_path, encoding="utf-8-sig")
        assert "InpaintMode" in cp
        assert "SmartAuto" in cp["InpaintMode"], f"Thiếu SmartAuto trong {ini_path.name}"
        assert len(cp["InpaintMode"]) == len(list(InpaintMode)), f"Lệch số lượng InpaintMode trong {ini_path.name}"

    vi_cp = configparser.ConfigParser()
    vi_cp.read(ini_dir / "vi.ini", encoding="utf-8-sig")
    smart_label = vi_cp["InpaintMode"]["SmartAuto"]
    assert "(" not in smart_label and ")" not in smart_label
    assert not re.search(r"[\U0001F300-\U0001FAFF]", smart_label)
