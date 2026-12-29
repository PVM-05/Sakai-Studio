import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import cv2
import numpy as np

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestPackageACoreIOAndTools(unittest.TestCase):
    def test_get_readable_path_nonexistent_windows(self):
        from src.core.tools.common_tools import get_readable_path

        missing = r"E:\Sakai-Studio\__nonexistent_dir__\output_video.mp4"
        res = get_readable_path(missing)
        self.assertEqual(res, missing)

    def test_read_image_grayscale_width_4(self):
        from src.core.tools.common_tools import read_image

        img = np.full((10, 4), 128, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "gray4.png")
            cv2.imwrite(p, img)
            loaded = read_image(p)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (10, 4))

    def test_probe_video_color_metadata_slash_order(self):
        from src.core.tools.video_io import probe_video_color_metadata

        fake_res = MagicMock(
            returncode=0,
            stderr=b"Stream #0:0: Video: hevc, yuv420p10le(tv, bt2020nc/bt2020/smpte2084), 1920x1080",
        )
        with patch("src.core.tools.video_io._resolve_ffprobe_path", return_value=None), \
             patch("src.core.tools.video_io.subprocess.run", return_value=fake_res):
            meta = probe_video_color_metadata("dummy.mp4")
        self.assertEqual(meta.get("color_space"), "bt2020nc")
        self.assertEqual(meta.get("color_primaries"), "bt2020")
        self.assertEqual(meta.get("color_transfer"), "smpte2084")
        self.assertEqual(meta.get("color_range"), "tv")

    def test_ffmpeg_writer_validation_sdr_filter_and_idempotent_release(self):
        from src.core.tools.video_io import FFmpegVideoWriter

        class FakeStdin:
            def __init__(self):
                self.closed = False
                self.written = 0

            def write(self, data):
                self.written += len(data)
                return len(data)

            def close(self):
                self.closed = True

        class FakeProc:
            def __init__(self):
                self.stdin = FakeStdin()
                self.stderr = io.BytesIO(b"")
                self.returncode = 0

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        fake_proc = FakeProc()
        with patch("src.core.tools.video_io.FFmpegVideoWriter.detect_gpu_encoder", return_value="libx264"), \
             patch("src.core.tools.video_io.subprocess.Popen", return_value=fake_proc):
            writer = FFmpegVideoWriter(
                "out.mp4", 30.0, (64, 64),
                color_metadata={"color_space": "bt709", "color_transfer": "smpte2084", "color_primaries": "bt2020", "color_range": "tv"},
            )
            extra = writer._build_extra_args("libx264")
            self.assertNotIn("smpte2084", extra)
            self.assertNotIn("bt2020", extra)
            vf = writer._build_vf_args(64, 64)
            self.assertTrue(vf and "out_color_matrix=bt709" in vf[1])

            with self.assertRaises(ValueError):
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))

            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            writer.release()
            self.assertTrue(fake_proc.stdin.closed)

    def test_frame_prefetcher_stop_does_not_release_cap(self):
        from src.core.tools.video_io import FramePrefetcher

        class DummyCap:
            def __init__(self):
                self.released = False

            def read(self):
                return False, None

            def release(self):
                self.released = True

        cap = DummyCap()
        pf = FramePrefetcher(cap, buffer_size=2)
        pf.stop()
        self.assertFalse(cap.released)
        pf.release()
        self.assertTrue(cap.released)

    def test_subtitle_exporter_ass_escape_and_mkdir(self):
        from src.core.tools.subtitle_exporter import SubtitleExporter

        with tempfile.TemporaryDirectory() as td:
            out_ass = os.path.join(td, "nested", "dir", "sub.ass")
            SubtitleExporter.export_ass(
                out_ass,
                [{"start_frame": 0, "end_frame": 30, "text": "Hello {tag}\r\nWorld"}],
                fps=30.0,
                sub_areas=[(0.1, 0.2, 0.1, 0.9)],
            )
            self.assertTrue(os.path.exists(out_ass))
            content = Path(out_ass).read_text(encoding="utf-8")
            self.assertIn(r"Hello \{tag\}\NWorld", content)
            self.assertNotIn(r"\fs0", content)


class TestPackageBMaskDetectOcrTracker(unittest.TestCase):
    def test_stroke_mask_bold_white_text_polarity(self):
        from src.core.tools.inpaint_tools import _build_text_stroke_uint8_mask

        frame = np.full((80, 200, 3), 20, dtype=np.uint8)
        # Vẽ chữ trắng dày đặc chiếm >60% hộp crop
        cv2.rectangle(frame, (42, 24), (158, 56), (245, 245, 245), thickness=-1)
        mask = _build_text_stroke_uint8_mask(frame, (80, 200), [(40, 160, 22, 58)], dilation=0)
        # Vùng chữ trắng ở giữa phải được chọn, vùng nền tối bên ngoài phải là 0
        self.assertGreater(int(mask[40, 100]), 127)
        self.assertEqual(int(mask[5, 5]), 0)

    def test_get_inpaint_area_by_mask_merges_two_line_subtitles(self):
        from src.core.tools.inpaint_tools import get_inpaint_area_by_mask

        mask = np.zeros((300, 600), dtype=np.uint8)
        # Hai dòng phụ đề cách nhau 12px nền trống
        mask[200:220, 150:450] = 255
        mask[232:252, 160:440] = 255
        areas = get_inpaint_area_by_mask(600, 300, 120, mask, multiple=1)
        self.assertEqual(len(areas), 1)

    def test_create_combined_mask_polygon_honors_auto_dilation(self):
        from src.core.tools.inpaint_tools import create_combined_mask
        from src.core.config import config

        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        poly = np.array([[60, 50], [140, 50], [140, 62], [60, 62]], dtype=np.int32)
        orig_auto = config.autoMaskDilation.value
        try:
            config.autoMaskDilation.value = True
            m_auto = create_combined_mask((120, 200), [poly], mask_type="polygon", dilation=0, feather_pixels=0, frame=frame)
            config.autoMaskDilation.value = False
            m_no = create_combined_mask((120, 200), [poly], mask_type="polygon", dilation=0, feather_pixels=0, frame=frame)
            self.assertGreater(int(np.count_nonzero(m_auto)), int(np.count_nonzero(m_no)))
        finally:
            config.autoMaskDilation.value = orig_auto

    def test_subtitle_detect_distant_rois_moving_noise_and_polygon_hull(self):
        from src.core.tools.subtitle_detect import SubtitleDetect

        rois = SubtitleDetect._plan_ocr_rois([(20, 60, 20, 160), (960, 1040, 300, 1600)], frame_w=1920, frame_h=1080)
        self.assertEqual(len(rois), 2)

        # Phụ đề di chuyển ngang 45px giữa các khung lấy mẫu không bị rớt, nhiễu cô lập 1 khung bị lọc
        sampled = {
            1: [(100, 220, 900, 940)],
            3: [(145, 265, 900, 940)],
            5: [(190, 310, 900, 940)],
            7: [(235, 355, 900, 940)],
            9: [(280, 400, 900, 940)],
            20: [(50, 120, 50, 80)],  # Nhiễu cô lập
        }
        cleaned = SubtitleDetect.filter_transient_noise(sampled, max_gap=4)
        self.assertIn(1, cleaned)
        self.assertIn(9, cleaned)
        self.assertNotIn(20, cleaned)

        sd = SubtitleDetect.__new__(SubtitleDetect)
        p1 = np.array([[100, 900], [200, 900], [200, 940], [100, 940]], dtype=np.int32)
        p2 = np.array([[110, 900], [215, 900], [215, 945], [110, 945]], dtype=np.int32)
        unified = sd.unify_regions({1: [p1], 2: [p2]})
        self.assertEqual(int(np.max(unified[1][0][:, 0])), 215)
        self.assertEqual(int(np.min(unified[2][0][:, 0])), 100)

    def test_detection_rapid_vertical_gate_and_legacy_poly(self):
        from src.ai_engines.detection import SubtitleDetector

        det = SubtitleDetector.__new__(SubtitleDetector)
        det.vertical = True
        det._rapid_model = MagicMock(return_value=([], None))
        with patch.object(det, "detect_with_confidence", return_value=[(10, 20, 50, 40, 0.9)]) as mock_det:
            res = det.detect_polygons_with_confidence(np.zeros((60, 80, 3), dtype=np.uint8), 0.5)
        mock_det.assert_called_once()
        self.assertEqual(len(res), 1)

        # Structured output empty after threshold should NOT fall through
        structured = {"boxes": [np.array([[0, 0], [10, 0], [10, 10], [0, 10]])], "scores": [0.1]}
        self.assertEqual(SubtitleDetector._rapid_output_to_polygons_conf(structured, 0.5), [])

        # Legacy polygon preserves skewed vertices
        skewed = np.array([[10, 10], [50, 15], [48, 35], [8, 30]], dtype=np.int32)
        legacy = [[skewed, "hi", 0.95]]
        parsed = SubtitleDetector._rapid_output_to_polygons_conf(legacy, 0.5)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(tuple(parsed[0][0][1]), (50, 15))

    def test_ocr_engine_filters_low_confidence_and_handles_none(self):
        from src.ai_engines.ocr_engine import VideoOcrEngine

        eng = VideoOcrEngine.__new__(VideoOcrEngine)
        eng._is_stopped = False
        fake_cap = MagicMock()
        self.assertEqual(eng._ocr_frame_loop(fake_cap, None, 30.0, 10, 100, 100, 0, 50, 0, 100, 1, None), [])

        from src.core.tools.constant import SubtitleDetectMode
        fake_rapid = MagicMock(spec=["__call__"])
        fake_rapid.return_value = MagicMock(txts=["good", "noise"], scores=[0.91, 0.12])
        crop = np.zeros((20, 40, 3), dtype=np.uint8)
        crop[:, 10:30] = 220
        with patch("src.core.config.config.subtitleDetectMode") as mock_mode:
            mock_mode.value = SubtitleDetectMode.RAPID_OCR.value
            txt = eng._ocr_single_frame(fake_rapid, crop)
        self.assertEqual(txt, "good")

    def test_object_tracker_ema_clamp_and_zero_iou(self):
        from src.core.tools.object_tracker import RobustWatermarkTracker, ObjectTracker

        tr = RobustWatermarkTracker.__new__(RobustWatermarkTracker)
        tr.bbox = (100, 200, 40, 20)
        alpha = 0.7
        nx = int(round(alpha * 101 + (1 - alpha) * tr.bbox[0]))
        self.assertEqual(nx, 101)

        ot = ObjectTracker.__new__(ObjectTracker)
        ot.sub_areas = None
        self.assertEqual(ot.find_subtitle_frame_no(), {})

        # _update_trackers with None tracker & offscreen box does not crash or emit inverted box
        fake_sub_det = MagicMock()
        fake_sub_det.detect_subtitle.return_value = []
        boxes = [(-50, -50, 10, 10)]
        lost = [0]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = ot._update_trackers(frame, [None], boxes, lost, fake_sub_det, None, padding=5)
        self.assertEqual(out, [])


class TestPackageCTranslator(unittest.TestCase):
    def test_bilingual_no_duplicate_and_adjacent_srt_parse(self):
        from src.ai_engines.translator import SubtitleBlock, parse_srt

        blk = SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "Xin chào", translated_text="")
        self.assertEqual(blk.to_bilingual_srt().count("Xin chào"), 1)

        adjacent_srt = "1\n00:00:01,000 --> 00:00:02,000\nLine one\n2\n00:00:02,500 --> 00:00:03,500\nLine two\n"
        parsed = parse_srt(adjacent_srt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0].text, "Line one")
        self.assertEqual(parsed[1].text, "Line two")

    def test_llm_translator_claude_routing_and_balanced_json(self):
        from src.ai_engines.translator import LLMTranslator

        llm = LLMTranslator(api_key="sk-ant-test", api_base="https://api.openai.com/v1", model="claude-3-5-sonnet")
        extracted = llm._extract_json_array('Note [1]:\n```json\n["Xin chào", "Tạm biệt",]\n```', 2)
        self.assertEqual(extracted, ["Xin chào", "Tạm biệt"])

        captured_urls = []

        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return json.dumps({"content": [{"text": '["Chào"]'}]}).encode("utf-8")

        def fake_urlopen(req, timeout=None):
            captured_urls.append(req.full_url)
            return FakeResp()

        with patch("src.ai_engines.translator.urllib.request.urlopen", side_effect=fake_urlopen):
            res = llm._translate_batch(["Hello"], "English", "Vietnamese")
        self.assertEqual(res, ["Chào"])
        self.assertTrue(captured_urls and "api.anthropic.com/v1/messages" in captured_urls[0])

    def test_cancel_does_not_emit_100_percent_and_utf16_file(self):
        from src.ai_engines.translator import FreeGoogleTranslator, SubtitleBlock, SubtitleTranslator

        fg = FreeGoogleTranslator()
        self.assertEqual(fg._normalize_nl("A [ nl ] B [NL ] C"), "A \n B \n C")

        seen_progress = []
        blocks = [SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "Hello")]
        fg.translate_blocks(
            blocks,
            progress_callback=lambda p, m: seen_progress.append((p, m)),
            cancel_callback=lambda: True,
        )
        self.assertTrue(all(p < 1.0 for p, _ in seen_progress))

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in_utf16.srt"
            out_p = Path(td) / "sub" / "out.srt"
            in_p.write_text("1\n00:00:01,000 --> 00:00:02,000\nXin chào\n", encoding="utf-16")
            st = SubtitleTranslator(engine="google")
            with patch.object(st.translator, "translate_blocks", side_effect=lambda b, **kw: b):
                st.translate_file(in_p, out_p)
            self.assertTrue(out_p.exists())


class TestPackageDDesktopUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_qapp()

    def test_extractor_has_qtimer_and_translation_save_works(self):
        import src.desktop.ui.extractor_interface as ext_mod
        self.assertTrue(hasattr(ext_mod, "QTimer"))

        from src.desktop.ui.translation_interface import TranslationInterface, PROVIDERS_INFO
        ui = TranslationInterface()
        try:
            keys = list(PROVIDERS_INFO.keys())
            custom_idx = keys.index("Custom Endpoint")
            ui.provider_combo.setCurrentIndex(custom_idx)
            ui.custom_base_url_edit.setText("https://custom.example/v1")
            ui.api_key_edit.setText("sk-1234567890abcdef")
            self.assertEqual(ui.provider_combo.currentIndex(), custom_idx)
            with tempfile.TemporaryDirectory() as td:
                cfg_file = Path(td) / "api.json"
                with patch("src.desktop.ui.translation_interface.CONFIG_API_FILE", cfg_file):
                    ui._save_api_config(show_toast=False)
                saved = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["base_url"], "https://custom.example/v1")
        finally:
            ui.close()

    def test_video_display_protected_rects_move_delete_undo(self):
        from PySide6.QtWidgets import QPushButton
        from src.desktop.ui.component.video_display_component import VideoDisplayComponent

        vdc = VideoDisplayComponent()
        try:
            vdc.resize(640, 360)
            vdc.video_display.resize(640, 360)
            vdc.protect_area_btn = QPushButton(vdc)
            vdc.protected_rects = [(0.2, 0.4, 0.2, 0.4)]
            vdc.active_protected_index = 0
            vdc.selected_protected_indices = {0}
            self.assertTrue(vdc._VideoDisplayComponent__handle_delete_selection())
            self.assertEqual(vdc.protected_rects, [])
            self.assertTrue(vdc.undo_selection())
            self.assertEqual(len(vdc.protected_rects), 1)

            # Kiểm tra di chuyển vùng bảo vệ tự lưu lịch sử hoàn tác
            vdc._drag_target_kind = "protect"
            vdc.active_protected_index = 0
            vdc.resize_edge = "move"
            vdc.drag_start_pos = (0.3, 0.3)
            vdc._drag_history_pushed = False
            local = QPointF(0.35 * 640, 0.35 * 360)
            move_evt = QMouseEvent(
                QMouseEvent.MouseMove,
                local, vdc.video_display.mapToGlobal(local),
                Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
            )
            vdc.selection_mouse_move(move_evt)
            self.assertTrue(vdc._drag_history_pushed)
            self.assertTrue(vdc.undo_selection())

            vdc.set_player_mode("extractor")
            self.assertFalse(vdc.protect_area_btn.isVisible())
        finally:
            vdc.close()

    def test_home_interface_async_seek_cache_hit_clears_seeking_flag(self):
        import time
        from src.desktop.ui.home_interface import HomeInterface

        hi = HomeInterface.__new__(HomeInterface)
        hi._seek_state_lock = threading.Lock()
        hi._cache_lock = threading.Lock()
        hi._video_cap_lock = threading.Lock()
        hi.video_cap = None
        hi._is_seeking_frame = False
        hi._pending_seek_value = 5
        hi._frame_cache = {}
        hi.async_seek_signal = MagicMock()
        hi._apply_seek_frame = MagicMock()

        HomeInterface._do_async_seek(hi)
        for _ in range(40):
            if not hi._is_seeking_frame:
                break
            time.sleep(0.02)
        self.assertFalse(hi._is_seeking_frame)

    def test_setting_interface_reset_and_retranslate_short_labels(self):
        from PySide6.QtWidgets import QWidget
        from src.desktop.ui.setting_interface import SettingInterface
        from src.core.config import config

        parent = QWidget()
        si = SettingInterface(parent)
        try:
            si.retranslateUi()
            items = [si.mask_type_combo.itemText(i) for i in range(si.mask_type_combo.count())]
            self.assertEqual(items, ["Nét chữ", "Hộp chữ nhật", "Đa giác"])

            config.set(config.maskDilation, 25)
            si.reset_setting()
            self.assertEqual(config.maskDilation.value, config.maskDilation.defaultValue)
        finally:
            parent.close()


if __name__ == "__main__":
    unittest.main()
