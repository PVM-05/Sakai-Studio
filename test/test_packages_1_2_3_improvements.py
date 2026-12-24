import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch  # noqa: F401 - luôn nạp trước PySide6 trên Windows
import cv2
import numpy as np

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402
from src.ai_engines.inpaint.lama_inpaint import LamaInpaint  # noqa: E402
from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background  # noqa: E402
from src.ai_engines.translator import _normalize_timestamp_str, LLMTranslator  # noqa: E402
from src.core.main import GUISubtitleRemover  # noqa: E402
from src.core.quality import residual_ocr_verification  # noqa: E402
from src.core.tools.inpaint_tools import _expand_translucent_bar_mask  # noqa: E402
from src.core.tools.mmo_fx import MMOFXEngine  # noqa: E402
from src.core.tools.subtitle_cache import build_subtitle_cache_key  # noqa: E402
from src.core.tools.subtitle_exporter import SubtitleExporter  # noqa: E402
from src.core.tools.video_io import FFmpegVideoWriter, FramePrefetcher  # noqa: E402
from src.desktop.ui.component.video_display_component import VideoDisplayComponent  # noqa: E402
from src.desktop.ui.extractor_interface import ExtractorInterface  # noqa: E402


def _get_qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class TestPackages123Improvements(unittest.TestCase):
    def test_lama_mask_threshold_avoids_feather_halo(self):
        src_inpaint = inspect.getsource(LamaInpaint._inpaint_one)
        src_batch = inspect.getsource(LamaInpaint._inpaint_batch)
        self.assertIn("mask > 0.1", src_inpaint)
        self.assertIn("mask_tensor > 0.1", src_batch)

    def test_temporal_bg_restore_rejects_single_sample_and_keeps_local_window(self):
        # Tạo 4 khung hình: chỉ 1 khung sạch, 3 khung có chữ -> không được lấy mẫu đơn lẻ khi min_clean_samples=2
        frames = []
        masks = []
        for i in range(4):
            frm = np.full((60, 100, 3), 100, dtype=np.uint8)
            m = np.zeros((60, 100), dtype=np.float32)
            if i != 1:
                frm[20:40, 20:80] = 240
                m[20:40, 20:80] = 1.0
            frames.append(frm)
            masks.append(m)

        _, res_masks, ratio = expose_true_background(frames, masks, min_clean_samples=2)
        self.assertEqual(ratio, 0.0)
        self.assertGreater(float(np.max(res_masks[0])), 0.9)

    def test_expand_translucent_bar_mask_ignores_horizon_split_scene(self):
        # Nửa trên sáng (220), nửa dưới tối (40) -> chênh lệch biên > 22 => không mở rộng thành khối
        crop = np.zeros((40, 120, 3), dtype=np.uint8)
        crop[:20, :] = 220
        crop[20:, :] = 40
        crop_mask = np.zeros((40, 120), dtype=np.uint8)
        cv2.putText(crop_mask, "SUB", (30, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)

        out = _expand_translucent_bar_mask(crop, crop_mask)
        self.assertEqual(np.count_nonzero(out), np.count_nonzero(crop_mask))

    def test_main_sharpening_no_random_grain_and_single_lama_path(self):
        src_sharp = inspect.getsource(GUISubtitleRemover.apply_sharpening_to_inpainted_frame)
        self.assertNotIn("np.random.normal", src_sharp)
        self.assertTrue(hasattr(GUISubtitleRemover, "_inpaint_single_with_lama"))

    def test_ffmpeg_writer_odd_dimensions_and_prefetcher_exception_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = os.path.join(tmp, "odd_size.mp4")
            writer = FFmpegVideoWriter(out_mp4, fps=15.0, size=(123, 81))
            for _ in range(20):
                writer.write(np.zeros((81, 123, 3), dtype=np.uint8))
            # Đã giải phóng đệm 16 khung khi qua khung 16
            self.assertEqual(len(writer._fallback_buffer), 0)
            writer.release()
            self.assertTrue(os.path.exists(out_mp4))
            self.assertGreater(os.path.getsize(out_mp4), 0)

        class _BrokenCap:
            def read(self):
                raise RuntimeError("broken cap")

        prefetcher = FramePrefetcher(_BrokenCap(), buffer_size=2)
        ret, frm = prefetcher.read()
        self.assertFalse(ret)
        self.assertIsNone(frm)

    def test_video_display_compare_mode_blocks_draw_and_undo_redo_works(self):
        _get_qapp()
        vdc = VideoDisplayComponent()
        try:
            vdc.set_video_parameters(1280, 720)
            vdc.add_default_selection()
            self.assertEqual(len(vdc.selection_rects), 1)

            vdc.add_default_selection()
            self.assertEqual(len(vdc.selection_rects), 2)
            self.assertTrue(vdc.undo_selection())
            self.assertEqual(len(vdc.selection_rects), 1)
            self.assertTrue(vdc.redo_selection())
            self.assertEqual(len(vdc.selection_rects), 2)

            vdc.compare_mode = True
            src_press = inspect.getsource(VideoDisplayComponent.selection_mouse_press)
            self.assertIn("if getattr(self, 'compare_mode', False)", src_press)
        finally:
            vdc.close()

    def test_extractor_uses_correct_set_video_parameters_signature(self):
        _get_qapp()
        panel = ExtractorInterface()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "preview.avi")
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 64))
                self.assertTrue(writer.isOpened())
                writer.write(np.full((64, 96, 3), 80, dtype=np.uint8))
                writer.release()
                display = panel.video_display_component
                # Kiểm tra giải mã hình ảnh mà không để trình phát âm thanh giữ tệp trên Windows.
                with patch.object(display.media_player, "setSource"):
                    panel._load_video(path)
                self.assertEqual((display.frame_width, display.frame_height), (96, 64))
                self.assertAlmostEqual(display.fps, 12)
                self.assertIsNotNone(display.current_pixmap)
                display.clear_display()
        finally:
            panel.close()

    def test_subtitle_exporter_playres_and_srt_sequential_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            ass_path = os.path.join(tmp, "out.ass")
            srt_path = os.path.join(tmp, "out.srt")
            items = [
                {"start_frame": 0, "end_frame": 30, "text": ""},
                {"start_frame": 30, "end_frame": 60, "text": "Xin chào"},
                {"start_frame": 60, "end_frame": 90, "text": "Tạm biệt"},
            ]
            SubtitleExporter.export_ass(ass_path, items, fps=30.0, video_width=1080, video_height=1920)
            ass_text = Path(ass_path).read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", ass_text)
            self.assertIn("PlayResY: 1920", ass_text)

            SubtitleExporter.export_srt(srt_path, items, fps=30.0)
            srt_text = Path(srt_path).read_text(encoding="utf-8")
            self.assertTrue(srt_text.startswith("1\n"))
            self.assertIn("\n2\n", srt_text)

    def test_mmo_fx_resamples_before_asetrate_and_clamps_speed(self):
        src_mmo = inspect.getsource(MMOFXEngine.apply_copyright_bypass)
        self.assertIn('af_filters.append("aresample=44100")', src_mmo)
        self.assertIn("max(0.25, min(4.0", src_mmo)

    def test_translator_timestamp_rollover_and_custom_endpoint(self):
        self.assertEqual(_normalize_timestamp_str("00:01:59.9999"), "00:02:00,000")
        src_llm = inspect.getsource(LLMTranslator._translate_batch)
        self.assertIn("openrouter.ai", src_llm)

    def test_quality_3ch_mask_and_subtitle_cache_fractional_key(self):
        frm = np.zeros((40, 80, 3), dtype=np.uint8)
        m3 = np.zeros((40, 80, 3), dtype=np.uint8)
        m3[10:30, 10:70, :] = 255
        with patch("src.core.quality._get_residual_rapid_ocr", side_effect=RuntimeError("mock")):
            res = residual_ocr_verification(frm, mask=m3)
        self.assertFalse(res["has_residual"])

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"abc")
            tmp_vid = f.name
        try:
            k1 = build_subtitle_cache_key(tmp_vid, [(0.7, 0.9, 0.1, 0.9)], "auto", "stroke", "auto")
            k2 = build_subtitle_cache_key(tmp_vid, [(0.6, 0.8, 0.2, 0.8)], "auto", "stroke", "auto")
            self.assertNotEqual(k1, k2)
        finally:
            os.remove(tmp_vid)


if __name__ == "__main__":
    unittest.main()
