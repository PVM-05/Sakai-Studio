import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401 - Phải nạp torch trước PySide6 trên Windows
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication
from src.core.config import config
from src.core.tools.inpaint_tools import (
    _build_text_stroke_uint8_mask,
    _resolve_effective_dilation,
    create_combined_mask,
)
from src.core.tools.subtitle_detect import SubtitleDetect
from src.ai_engines.inpaint.sttn_auto_inpaint import STTNAutoInpaint
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskOptions
from src.desktop.ui.component.video_display_component import VideoDisplayComponent


class TestSpeedTightMaskAndProtectArea(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_dilation_zero_respected_when_auto_disabled(self):
        old_auto = config.autoMaskDilation.value
        try:
            config.set(config.autoMaskDilation, False)
            crop = np.full((36, 120, 3), 25, dtype=np.uint8)
            cv2.putText(crop, "ABC", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            eff = _resolve_effective_dilation(36, crop, 0)
            self.assertEqual(eff, 0)

            frame = np.full((120, 320, 3), 25, dtype=np.uint8)
            cv2.putText(frame, "TEST", (80, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            m = _build_text_stroke_uint8_mask(frame, (120, 320), [(60, 220, 30, 90)], dilation=0)
            # Vùng xa chữ phải bằng 0 khi dilation=0
            self.assertEqual(int(m[0, 0]), 0)
            self.assertGreater(int(m.max()), 0)
        finally:
            config.set(config.autoMaskDilation, old_auto)

    def test_auto_dilation_scales_with_text_size(self):
        old_auto = config.autoMaskDilation.value
        try:
            config.set(config.autoMaskDilation, True)
            small_crop = np.full((18, 80, 3), 20, dtype=np.uint8)
            cv2.putText(small_crop, "hi", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            large_crop = np.full((64, 240, 3), 20, dtype=np.uint8)
            cv2.putText(large_crop, "HI", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
            small_d = _resolve_effective_dilation(18, small_crop, 0)
            large_d = _resolve_effective_dilation(64, large_crop, 0)
            self.assertGreaterEqual(small_d, 2)
            self.assertGreater(large_d, small_d)
        finally:
            config.set(config.autoMaskDilation, old_auto)

    def test_square_avatar_filtered_when_coexisting_with_text(self):
        # Ảnh 160x480: bên trái có avatar vuông 80x80 đặc ruột, bên phải có dòng chữ trắng
        frame = np.full((160, 480, 3), 20, dtype=np.uint8)
        cv2.rectangle(frame, (20, 40), (100, 120), (190, 175, 160), -1)
        cv2.putText(frame, "Hello World", (140, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        m = _build_text_stroke_uint8_mask(frame, (160, 480), [(10, 460, 25, 135)], dilation=2)
        avatar_region = m[45:115, 25:95]
        text_region = m[55:105, 140:380]
        self.assertGreater(int(np.count_nonzero(text_region)), 50)
        # Vùng lõi avatar vuông bị lọc bỏ, không bị đánh dấu xóa
        self.assertLess(int(np.count_nonzero(avatar_region)), 20)

    def test_protected_areas_and_eraser_resist_large_feather(self):
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.putText(frame, "SUBTITLE", (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        mask = create_combined_mask(
            (160, 320),
            coords_list=[(40, 280, 50, 115)],
            strokes_list=[{"radius": 18, "points": [(0.25, 0.5)], "is_eraser": True}],
            dilation=4,
            feather_pixels=12,
            frame=frame,
            mask_type="box",
            protected_areas=[(40, 120, 40, 100)],
        )
        # Vùng bảo vệ phải bằng 0 tuyệt đối dù feather=12
        self.assertEqual(float(mask[40:120, 40:100].max()), 0.0)
        # Vùng ngoài vùng bảo vệ và nét tẩy vẫn có mặt nạ
        self.assertGreater(float(mask[60:100, 150:250].max()), 0.5)

    def test_merge_close_boxes_does_not_bridge_wide_avatar_gap(self):
        # 2 box cao 24px cách nhau 70px theo trục X -> không được gộp thành 1 box khổng lồ
        boxes = [
            (20, 90, 50, 74),
            (160, 340, 50, 74),
        ]
        detector = SubtitleDetect.__new__(SubtitleDetect)
        merged = detector._merge_close_boxes(boxes, x_thresh=90, y_thresh=16)
        self.assertEqual(len(merged), 2)

    def test_sttn_auto_skips_empty_chunks_and_uses_chunk_area(self):
        # Tạo STTNAutoInpaint giả lập không cần file checkpoint thật
        obj = STTNAutoInpaint.__new__(STTNAutoInpaint)
        obj.sttn_inpaint = MagicMock()

        frames = [np.full((180, 320, 3), 42, dtype=np.uint8) for _ in range(2)]
        mock_reader = MagicMock()
        mock_reader.read.side_effect = [(True, frames[0]), (True, frames[1]), (False, None)]
        mock_reader.release = MagicMock()
        obj.read_frame_info_from_video = MagicMock(
            return_value=(mock_reader, {"W_ori": 320, "H_ori": 180, "fps": 25.0, "frame_count": 2})
        )

        mock_writer = MagicMock()
        mock_remover = MagicMock()
        mock_remover.ab_sections = None
        mock_remover.video_writer = mock_writer
        mock_remover.gui_mode = False
        mock_remover.protected_areas = []
        mock_remover.update_progress = MagicMock()

        obj(input_mask={}, input_sub_remover=mock_remover, tbar=None)

        self.assertEqual(mock_writer.write.call_count, 2)
        obj.sttn_inpaint.assert_not_called()

    def test_video_display_and_task_list_protected_areas(self):
        vdc = VideoDisplayComponent()
        self.addCleanup(vdc.close)
        vdc.toggle_protect_mode()
        self.assertEqual(vdc.draw_mode, "protect")
        vdc.set_protected_rects([(0.1, 0.3, 0.1, 0.2)])
        self.assertEqual(vdc.get_protected_rects(), [(0.1, 0.3, 0.1, 0.2)])
        vdc.clear_selections()
        self.assertEqual(vdc.get_protected_rects(), [])

        tlc = TaskListComponent()
        self.addCleanup(tlc.close)
        tlc.add_task("a.mp4")
        tlc.update_task_option(0, TaskOptions.PROTECTED_AREAS, [(0.2, 0.4, 0.1, 0.2)])
        tlc.add_task("b.mp4")
        tlc.apply_selection_to_pending_tasks(0)
        self.assertEqual(
            tlc.get_task_option(1, TaskOptions.PROTECTED_AREAS),
            [(0.2, 0.4, 0.1, 0.2)],
        )

    def test_restore_protected_regions_preserves_original_pixels(self):
        from src.core.main import GUISubtitleRemover

        dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
        dummy.protected_areas = [(10, 40, 20, 60)]
        orig = np.full((80, 100, 3), 123, dtype=np.uint8)
        inp = np.full((80, 100, 3), 10, dtype=np.uint8)
        out = dummy._restore_protected_regions(orig, inp)
        self.assertTrue(np.all(out[10:40, 20:60] == 123))
        self.assertTrue(np.all(out[0:10, 0:20] == 10))

    def test_attention_fp16_no_nan_and_stitch_preserves_original_bg(self):
        from src.ai_engines.inpaint.sttn.auto_sttn import Attention
        from src.ai_engines.inpaint.sttn_auto_inpaint import _stitch_2d_tiles

        attn = Attention()
        q = torch.full((1, 4, 128), 20.0, dtype=torch.float16)
        k = torch.full((1, 4, 128), 20.0, dtype=torch.float16)
        v = torch.ones((1, 4, 128), dtype=torch.float16)
        out, _ = attn(q, k, v)
        self.assertFalse(torch.isnan(out).any().item())

        orig = [np.full((80, 120, 3), 77, dtype=np.uint8)]
        patch = [np.full((40, 60, 3), 200, dtype=np.uint8)]
        stitched = _stitch_2d_tiles([patch], [(0, 40, 0, 60)], 0, 0, 80, 120, orig_frames=orig)
        # Vùng ngoài tile phải giữ nguyên pixel gốc 77 thay vì đen 0
        self.assertTrue(np.all(stitched[0][50:, 70:] == 77))

    def test_cjk_square_glyph_preserved_and_brush_after_eraser_survives(self):
        # Vẽ chữ Hán dạng vuông có khung + nhiều nét ngang dọc bên trong (giống 国/田)
        frame = np.full((120, 420, 3), 20, dtype=np.uint8)
        cv2.rectangle(frame, (30, 30), (80, 80), (255, 255, 255), 3)
        cv2.line(frame, (55, 34), (55, 76), (255, 255, 255), 3)
        cv2.line(frame, (34, 55), (76, 55), (255, 255, 255), 3)
        cv2.putText(frame, "Sub", (130, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        m = _build_text_stroke_uint8_mask(frame, (120, 420), [(15, 380, 20, 95)], dilation=2)
        self.assertGreater(int(np.count_nonzero(m[30:80, 30:80])), 120)

        # Nét tẩy trước, nét cọ vẽ sau cùng chỗ -> nét cọ vẽ sau phải còn nguyên
        strokes = [
            {"radius": 20, "points": [(0.5, 0.5)], "is_eraser": True},
            {"radius": 18, "points": [(0.5, 0.5)], "is_eraser": False},
        ]
        cm = create_combined_mask((100, 100), coords_list=[], strokes_list=strokes, dilation=0, feather_pixels=4)
        self.assertGreater(float(cm[50, 50]), 0.9)

    def test_finalize_float_mask_smooth_ramp_and_box_zero_dilation(self):
        from src.core.tools.inpaint_tools import _finalize_float_mask, _build_box_uint8_mask

        bin_m = np.zeros((40, 40), dtype=np.uint8)
        bin_m[15:25, 15:25] = 255
        fm = _finalize_float_mask(bin_m, feather_pixels=6)
        self.assertAlmostEqual(float(fm[20, 20]), 1.0, places=4)
        # 1px sát ngoài biên lõi phải chuyển mượt (> 0.65, không bị vách nhảy xuống < 0.45)
        self.assertGreater(float(fm[14, 20]), 0.65)

        old_auto = config.autoMaskDilation.value
        try:
            config.set(config.autoMaskDilation, False)
            bm = _build_box_uint8_mask((60, 100), [(20, 60, 15, 35)], dilation=0)
            self.assertEqual(int(bm[14, 40]), 0)
            self.assertEqual(int(bm[20, 40]), 255)
        finally:
            config.set(config.autoMaskDilation, old_auto)

    def test_flow_warp_fp16_wide_frame_and_temporal_restore_pure(self):
        from src.ai_engines.inpaint.video.model.modules.flow_loss_utils import flow_warp
        from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background

        # Khung rộng 1536 > 1024 với FP16: flow_warp không được làm tròn mất dịch chuyển 0.5px
        x = torch.arange(1536, dtype=torch.float16).view(1, 1, 1, 1536).expand(1, 1, 4, 1536).contiguous()
        flow = torch.zeros((1, 4, 1536, 2), dtype=torch.float16)
        flow[..., 0] = 0.5
        warped = flow_warp(x, flow)
        # Tại cột 1500, lấy mẫu tại 1500.5 -> ~1500.5 (nếu FP16 bị làm tròn lưới sẽ ra 1500.0)
        self.assertGreater(float(warped[0, 0, 0, 1500]), 1500.2)

        f_clean = np.full((40, 40, 3), 180, dtype=np.uint8)
        f_sub = f_clean.copy()
        f_sub[10:20, 10:20] = 15
        m_zero = np.zeros((40, 40), dtype=np.float32)
        m_sub = np.zeros((40, 40), dtype=np.float32)
        m_sub[10:20, 10:20] = 1.0
        restored, _, ratio = expose_true_background([f_clean, f_sub, f_clean], [m_zero, m_sub, m_zero])
        self.assertGreater(ratio, 0.9)
        self.assertTrue(np.all(restored[1][10:20, 10:20] == 180))

    def test_session_ab_range_roundtrip_and_vdc_protect_undo(self):
        import tempfile
        tlc = TaskListComponent()
        self.addCleanup(tlc.close)
        with tempfile.TemporaryDirectory() as tmpd:
            vid_p = os.path.join(tmpd, "sample_video.mp4")
            with open(vid_p, "wb") as fp:
                fp.write(b"0")
            sess_p = os.path.join(tmpd, "tasks_session.json")
            with patch.object(tlc, "get_session_file", return_value=sess_p):
                tlc.add_task(vid_p)
                tlc.update_task_option(0, TaskOptions.AB_SECTIONS, [range(5, 21)])
                tlc.save_session()
                self.assertTrue(os.path.exists(sess_p))
                self.assertTrue(tlc.load_session())
                ab = tlc.get_task_option(0, TaskOptions.AB_SECTIONS, [])
                self.assertEqual(len(ab), 1)
                self.assertIsInstance(ab[0], range)
                self.assertEqual((ab[0].start, ab[0].stop), (5, 21))

        from PySide6.QtCore import QPoint, Qt
        vdc = VideoDisplayComponent()
        self.addCleanup(vdc.close)
        vdc.toggle_protect_mode()
        vdc.update_cursor_shape(QPoint(10, 10))
        self.assertEqual(vdc.video_display.cursor().shape(), Qt.CrossCursor)
        vdc._push_selection_history()
        vdc.protected_rects.append((0.1, 0.2, 0.1, 0.2))
        self.assertTrue(vdc.undo_selection())
        self.assertEqual(vdc.protected_rects, [])
        self.assertTrue(vdc.redo_selection())
        self.assertEqual(vdc.protected_rects, [(0.1, 0.2, 0.1, 0.2)])

    def test_stroke_mask_captures_black_outline_even_at_dilation_zero(self):
        old_auto = config.autoMaskDilation.value
        try:
            config.set(config.autoMaskDilation, False)
            # Nền ô-liu tối (70, 75, 65) + chữ trắng viền đen dày 4px
            frame = np.full((120, 320, 3), (65, 75, 70), dtype=np.uint8)
            cv2.putText(frame, "TEST", (70, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 7)
            cv2.putText(frame, "TEST", (70, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
            # Phát hiện các pixel viền đen sát nét chữ
            m = _build_text_stroke_uint8_mask(frame, (120, 320), [(60, 220, 35, 90)], dilation=0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            black_outline = (gray < 15)
            covered_outline = np.count_nonzero(m[black_outline] > 0)
            total_outline = np.count_nonzero(black_outline)
            self.assertGreater(total_outline, 50)
            # Phủ >= 80% viền đen ngay cả khi dilation=0 và không lem ra góc ảnh
            self.assertGreater(covered_outline / float(total_outline), 0.80)
            self.assertEqual(int(m[0, 0]), 0)
        finally:
            config.set(config.autoMaskDilation, old_auto)

    def test_blend_inpaint_avoids_poisson_emboss_on_outlined_stroke_mask(self):
        from src.core.tools.inpaint_tools import blend_inpaint

        # Nền ô-liu đồng nhất, chữ trắng viền đen, đầu ra AI phẳng đúng màu ô-liu
        bg_color = np.array([65, 75, 70], dtype=np.uint8)
        orig = np.full((120, 320, 3), bg_color, dtype=np.uint8)
        cv2.putText(orig, "GHOST", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(orig, "GHOST", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        inp = np.full((120, 320, 3), bg_color, dtype=np.uint8)

        stroke_mask = _build_text_stroke_uint8_mask(orig, (120, 320), [(45, 250, 35, 90)], dilation=2)
        blended = blend_inpaint(orig, inp, stroke_mask.astype(np.float32) / 255.0, method="poisson", feather_pixels=6)
        max_diff = float(np.max(np.abs(blended.astype(np.float32) - inp.astype(np.float32))))
        self.assertLess(max_diff, 18.0)

    def test_refine_sttn_chunk_residual_catches_blurred_ghost_luma(self):
        obj = STTNAutoInpaint.__new__(STTNAutoInpaint)
        bg = np.full((100, 160, 3), 65, dtype=np.uint8)
        # Giả lập vết bóng ma mờ sáng hơn nền +55 bên trong vùng mặt nạ (ít cạnh Canny)
        dirty = bg.copy()
        dirty[35:65, 45:115] = 120
        m = np.zeros((100, 160, 1), dtype=np.float32)
        m[35:65, 45:115, 0] = 1.0

        mock_remover = MagicMock()
        mock_lama = MagicMock()
        mock_lama.inpaint.side_effect = lambda roi, _m: np.full_like(roi, 65)
        mock_remover._lama_inpaint_override = mock_lama
        mock_remover.protected_areas = []

        frames_hr = [dirty.copy()]
        orig_crops_by_k = {0: [bg.copy()]}
        obj._refine_sttn_chunk_residual(
            orig_crops_by_k, frames_hr, [m], [(0, 100, 0, 160)], mock_remover, feather_px=4, active_frame_flags=[True]
        )
        mock_lama.inpaint.assert_called()
        self.assertLess(abs(float(np.mean(frames_hr[0][40:60, 55:105])) - 65.0), 10.0)

    def test_subtitle_detect_heals_single_sample_dropout_no_flicker(self):
        sampled_results = {
            1: [(50, 250, 100, 130)],
            7: [(52, 252, 100, 130)],
        }
        sampled_empty = {4}
        healed = SubtitleDetect._interpolate_sampled_results(sampled_results, sampled_empty, max_gap=6)
        self.assertIn(4, healed)
        self.assertEqual(len(healed[4]), 1)

        # Nhưng nếu rớt >= 2 khung mẫu trống liên tiếp thì không bắc cầu
        sampled_empty_two = {4, 5}
        not_bridged = SubtitleDetect._interpolate_sampled_results(sampled_results, sampled_empty_two, max_gap=6)
        self.assertNotIn(4, not_bridged)

    def test_network_sttn_attention_applies_mask_and_fp16_safe(self):
        from src.ai_engines.inpaint.sttn.network_sttn import Attention

        attn = Attention()
        q = torch.full((1, 4, 64), 25.0, dtype=torch.float16)
        k = torch.full((1, 4, 64), 25.0, dtype=torch.float16)
        v = torch.ones((1, 4, 64), dtype=torch.float16)
        m = torch.tensor([[[False, False, True, True]] * 4], dtype=torch.bool)
        out, p_attn = attn(q, k, v, m)
        self.assertFalse(torch.isnan(out).any().item())
        # Các vị trí mask=True phải bị chặn về ~0
        self.assertLess(float(p_attn[:, :, 2:].max().item()), 1e-4)

    def test_subtitle_detect_batch_path_matches_single(self):
        det = SubtitleDetect.__new__(SubtitleDetect)
        det.sub_areas = [(10, 90, 20, 200)]
        mock_engine = MagicMock()
        mock_engine.predict_batch.return_value = [
            [{"dt_polys": [[[10, 10], [80, 10], [80, 30], [10, 30]]]}],
            [{"dt_polys": [[[15, 12], [90, 12], [90, 32], [15, 32]]]}],
        ]
        det.text_detector = mock_engine
        frames = [np.zeros((120, 240, 3), dtype=np.uint8) for _ in range(2)]
        res = det.detect_subtitle_batch(frames)
        self.assertEqual(len(res), 2)
        mock_engine.predict_batch.assert_called_once()
        self.assertEqual(len(res[0]), 1)
        self.assertEqual(len(res[1]), 1)

    def test_sttn_auto_mode_expand_frame_ranges_and_translation_no_crash(self):
        from src.core.main import GUISubtitleRemover

        dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
        dummy.video_path = "dummy.mp4"
        dummy.sub_areas = [(10, 50, 10, 100)]
        dummy.strokes = []
        dummy.ab_sections = None
        dummy.frame_count = 10
        dummy.append_output = MagicMock()
        dummy._is_moving_tracking_enabled = MagicMock(return_value=False)
        dummy._has_positive_strokes = MagicMock(return_value=False)
        dummy._get_subtitle_map = MagicMock(return_value={4: [(10, 100, 10, 50)], 5: [(10, 100, 10, 50)]})
        dummy._release_detect_cache = MagicMock()
        dummy._is_low_vram_6gb = MagicMock(return_value=False)
        dummy.hardware_accelerator = MagicMock()
        dummy.hardware_accelerator.device = "cpu"
        dummy.model_config = MagicMock()
        dummy.model_config.STTN_AUTO_MODEL_PATH = "dummy.pth"
        dummy.process_subtitle_translation = MagicMock()

        mock_sttn_inst = MagicMock()
        with patch("src.core.main.SubtitleDetect", autospec=True) as mock_sd_cls, patch(
            "src.core.main.STTNAutoInpaint", return_value=mock_sttn_inst
        ):
            mock_sd_cls.find_continuous_ranges.return_value = [(4, 5)]
            mock_sd_cls.filter_and_merge_intervals.return_value = [(2, 7)]
            dummy.sttn_auto_mode(MagicMock())

        # Đảm bảo không lỗi AttributeError và process_subtitle_translation nhận đúng list khoảng [(2, 7)]
        dummy.process_subtitle_translation.assert_called_once_with([(2, 7)])
        called_mask = mock_sttn_inst.call_args.kwargs["input_mask"]
        self.assertIn(2, called_mask)
        self.assertIn(7, called_mask)

    def test_sttn_auto_skips_sttn_when_temporal_bg_restores_all(self):
        obj = STTNAutoInpaint.__new__(STTNAutoInpaint)
        obj.sttn_inpaint = MagicMock()
        obj.clip_gap = 10

        # Lô 4 khung giống hệt nhau ở nền (100,100,100), chỉ khung 2 có chữ trắng -> expose_true_background lấp 100% -> bỏ qua STTN!
        f_clean = np.full((120, 240, 3), 100, dtype=np.uint8)
        f_sub = f_clean.copy()
        cv2.putText(f_sub, "CLEAN", (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        frames = [f_clean.copy(), f_sub, f_clean.copy(), f_clean.copy()]

        mock_reader = MagicMock()
        mock_reader.read.side_effect = [(True, f) for f in frames] + [(False, None)]
        mock_reader.release = MagicMock()
        obj.read_frame_info_from_video = MagicMock(
            return_value=(mock_reader, {"W_ori": 240, "H_ori": 120, "fps": 25.0, "len": 4})
        )
        mock_writer = MagicMock()
        mock_remover = MagicMock()
        mock_remover.ab_sections = None
        mock_remover.video_writer = mock_writer
        mock_remover.gui_mode = False
        mock_remover.protected_areas = []
        mock_remover.update_progress = MagicMock()

        def _fake_mask(_frm, _coords):
            m = np.zeros((120, 240), dtype=np.float32)
            m[45:78, 55:175] = 1.0
            return m

        mock_remover.get_mask.side_effect = _fake_mask
        sub_dict = {2: [(55, 175, 45, 78)]}

        obj(input_mask=sub_dict, input_sub_remover=mock_remover, tbar=None)
        self.assertEqual(mock_writer.write.call_count, 4)
        obj.sttn_inpaint.inpaint.assert_not_called()

    def test_subtitle_detect_batch_still_deduplicates_static_frames(self):
        det = SubtitleDetect.__new__(SubtitleDetect)
        det.sub_areas = [(20, 100, 20, 220)]
        det.video_path = "dummy.mp4"
        det.SAMPLE_STEP = 1

        mock_engine = MagicMock()
        mock_engine.predict_batch.return_value = [
            [{"dt_polys": [[[10, 10], [80, 10], [80, 30], [10, 30]]]}],
            [{"dt_polys": [[[15, 12], [95, 12], [95, 32], [15, 32]]]}],
        ]
        det.text_detector = mock_engine

        f1 = np.full((120, 240, 3), 50, dtype=np.uint8)
        cv2.putText(f1, "HELLO", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        f2 = np.full((120, 240, 3), 50, dtype=np.uint8)
        cv2.putText(f2, "WORLD", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        seq = [f1.copy(), f1.copy(), f1.copy(), f2.copy(), f2.copy(), f2.copy()]
        mock_cap = MagicMock()
        mock_cap.isOpened.side_effect = [True] * 7
        mock_cap.read.side_effect = [(True, x) for x in seq] + [(False, None)]
        mock_cap.get.return_value = 6

        with patch("src.core.tools.subtitle_detect.cv2.VideoCapture", return_value=mock_cap):
            res = det.find_subtitle_frame_no(sub_remover=None)

        self.assertEqual(len(res), 6)
        # Chỉ gửi đúng 2 khung khác nhau lên GPU, 4 khung trùng lặp được tái sử dụng
        mock_engine.predict_batch.assert_called_once()
        self.assertEqual(len(mock_engine.predict_batch.call_args[0][0]), 2)

    def test_video_ocr_engine_default_crop_ratio_and_area_norm(self):
        from src.ai_engines.ocr_engine import VideoOcrEngine

        eng = VideoOcrEngine.__new__(VideoOcrEngine)
        eng.default_crop_ratio = 0.65
        areas = eng._normalize_sub_areas_list(None, 1920, 1080)
        self.assertEqual(areas, [(702, 1080, 0, 1920)])
        single = eng._normalize_single_area((1.0, 50.0, 1.0, 200.0), 1920, 1080)
        self.assertEqual(single, (1, 50, 1, 200))

    def test_clamp_intervals_to_ab_sections(self):
        from src.core.main import GUISubtitleRemover

        clamped = GUISubtitleRemover._clamp_intervals_to_ab([(1, 10), (15, 30)], [range(4, 20)], frame_count=25)
        # range(4, 20) là 0-indexed [4..19] => 1-indexed [5..20]
        self.assertEqual(clamped, [(5, 10), (15, 20)])


if __name__ == "__main__":
    unittest.main()
