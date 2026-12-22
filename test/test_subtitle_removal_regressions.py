"""Kiểm thử hồi quy cho luồng xóa phụ đề, chạy trên video thật nhỏ thay vì thay thế toàn bộ thành phần."""
import ast
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

os.environ.setdefault("SAKAI_TESTING", "1")

import torch  # noqa: F401  Phải nạp trước PySide6
import cv2
import numpy as np

from src.ai_engines.inpaint.clean_plate import CleanPlateSource
from src.core.config import config
from src.core.main import GUISubtitleRemover
from src.core.tools.constant import InpaintMode
from src.core.tools.inpaint_tools import batch_generator
from src.core.tools.subtitle_detect import SubtitleDetect
from src.core.tools.video_io import FFmpegVideoWriter, FramePrefetcher

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 192
BOX = (55, 235, 130, 165)


def make_video(path, n=40, text=range(12, 30), pan=0):
    rng = np.random.default_rng(3)
    base = cv2.resize(rng.integers(40, 200, (12, 40, 3), np.uint8), (W + 200, H), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 25, (W, H))
    truth = []
    for i in range(n):
        frame = base[:, i * pan:i * pan + W].copy()
        truth.append(frame.copy())
        if i in text:
            cv2.putText(frame, "HELLO SUB", (60, 158), 0, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return truth


def read_all(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return out
        out.append(frame)


class RemovalRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.video = os.path.join(self.tmp.name, "a.avi")
        old = config.inpaintMode.value
        self.addCleanup(lambda: setattr(config.inpaintMode, "value", old))
        config.inpaintMode.value = InpaintMode.OPENCV

    def remover(self, path=None, sub_map=None):
        r = GUISubtitleRemover(path or self.video)
        self.addCleanup(r._close_clean_plates)
        r.video_out_path = os.path.join(self.tmp.name, "out" + (".png" if r.is_picture else ".mp4"))
        r.sub_areas = [(125, 175, 40, 250)]
        if sub_map is not None:
            r._get_subtitle_map = lambda *a, **k: dict(sub_map)
        return r

    def run_guarded(self, r, seconds=60):
        thread = threading.Thread(target=r.run, daemon=True)
        thread.start()
        thread.join(seconds)
        self.assertFalse(thread.is_alive(), "Quá trình xử lý bị treo")

    def test_default_mode_reaches_model_with_real_detector_helpers(self):
        make_video(self.video)
        config.inpaintMode.value = InpaintMode.STTN_AUTO
        r = self.remover(sub_map={i: [BOX] for i in range(13, 31)})
        r.ab_sections = [range(0, 25)]
        r.process_subtitle_translation = MagicMock()
        with patch("src.core.main.STTNAutoInpaint") as model:
            r.sttn_auto_mode(MagicMock())
        mask = model.return_value.call_args.kwargs["input_mask"]
        self.assertIn(13, mask)
        self.assertLessEqual(max(mask), 25)

    def test_default_mode_without_subtitles_copies_source(self):
        make_video(self.video, n=10, text=())
        config.inpaintMode.value = InpaintMode.STTN_AUTO
        r = self.remover(sub_map={})
        self.run_guarded(r)
        self.assertEqual(r.run_status, "no_target_found")
        self.assertEqual(len(read_all(r.video_out_path)), 10)

    def test_metadata_longer_than_stream_does_not_hang(self):
        make_video(self.video, text=range(12, 40))
        r = self.remover(sub_map={i: [BOX] for i in range(13, 43)})
        r.frame_count = 42
        self.run_guarded(r)

    def test_picture_finishes(self):
        path = os.path.join(self.tmp.name, "i.png")
        cv2.imwrite(path, np.full((H, W, 3), 90, np.uint8))
        r = self.remover(path)
        with patch.object(SubtitleDetect, "detect_subtitle", return_value=[BOX]):
            r.run()
        self.assertEqual(r.run_status, "success")
        self.assertTrue(os.path.exists(r.video_out_path))

    def test_strokes_only_does_not_scan_text(self):
        make_video(self.video, n=6)
        r = GUISubtitleRemover(self.video)
        r.sub_areas = []
        r.strokes = [{"points": [(0.1, 0.1), (0.2, 0.1)], "radius": 0.02}]
        detector = MagicMock()
        self.assertEqual(r._get_subtitle_map(detector), {})
        detector.find_subtitle_frame_no.assert_not_called()

    def test_static_background_is_restored(self):
        truth = make_video(self.video)
        r = self.remover(sub_map={i: [BOX] for i in range(13, 31)})
        self.run_guarded(r)
        self.assertEqual(r.run_status, "success")
        out = read_all(r.video_out_path)
        self.assertEqual(len(out), 40)
        err = np.abs(out[20].astype(int) - truth[20])[130:165, 55:235].mean()
        self.assertLess(err, 6)
        self.assertTrue(r.subtitle_intervals)

    def test_detector_load_failure_does_not_open_source(self):
        make_video(self.video, n=6)
        detector = SubtitleDetect(self.video, [(125, 175, 40, 250)])
        with patch.object(SubtitleDetect, "text_detector", new_callable=PropertyMock, side_effect=ImportError("thiếu thư viện")), \
                patch("src.core.tools.subtitle_detect.cv2.VideoCapture") as capture:
            with self.assertRaises(ImportError):
                detector.find_subtitle_frame_no()
        capture.assert_not_called()

    def test_split_long_intervals_covers_every_frame_once(self):
        parts = GUISubtitleRemover._split_long_intervals([(5, 1004), (2000, 2010)], 300)
        frames = [f for s, e in parts for f in range(s, e + 1)]
        self.assertEqual(frames, list(range(5, 1005)) + list(range(2000, 2011)))
        self.assertLessEqual(max(e - s + 1 for s, e in parts), 300)

    def test_tall_box_kept_only_inside_tall_selection(self):
        r = GUISubtitleRemover.__new__(GUISubtitleRemover)
        r.size = (W, H)
        tall = (10, 30, 5, 180)
        r.sub_areas = [(0, 190, 5, 40)]
        self.assertTrue(r._is_expected_shape(tall))
        r.sub_areas = [(125, 175, 40, 250)]
        self.assertFalse(r._is_expected_shape(tall))


class CleanPlateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.video = os.path.join(self.tmp.name, "a.avi")
        self.mask = np.zeros((H, W), np.float32)
        self.mask[130:165, 55:235] = 1

    def fill(self, frame_no, **kwargs):
        source = CleanPlateSource(self.video, [(13, 30)], 40, **kwargs)
        self.addCleanup(source.close)
        frame = read_all(self.video)[frame_no - 1]
        return frame, *source.fill(frame, self.mask, frame_no)

    def test_static_scene_recovers_truth(self):
        truth = make_video(self.video)
        _, out, rest = self.fill(20)
        self.assertEqual(rest.max(), 0)
        self.assertLess(np.abs(out.astype(int) - truth[19]).max(), 6)

    def test_moving_scene_is_left_for_the_model(self):
        make_video(self.video, pan=3)
        frame, out, rest = self.fill(20)
        self.assertLess((rest < self.mask).mean(), 0.02)

    def test_frames_outside_sections_are_never_used(self):
        make_video(self.video)
        frame, out, rest = self.fill(20, is_allowed=lambda f: f >= 12)
        self.assertIs(out, frame)
        self.assertIs(rest, self.mask)


class IoAndPackagingTests(unittest.TestCase):
    def test_exact_multiple_batches_stay_whole(self):
        self.assertEqual([len(b) for b in batch_generator(list(range(60)), 60)], [60])
        self.assertEqual([len(b) for b in batch_generator(list(range(120)), 60)], [60, 60])

    def test_reading_past_end_keeps_returning_false(self):
        cap = MagicMock()
        cap.read.side_effect = [(True, np.zeros((2, 2, 3), np.uint8))] + [(False, None)] * 10
        reader = FramePrefetcher(cap)
        results = []
        thread = threading.Thread(target=lambda: results.extend(reader.read()[0] for _ in range(4)), daemon=True)
        thread.start()
        thread.join(10)
        self.assertEqual(results, [True, False, False, False])

    def test_writer_reports_earlier_failure(self):
        writer = FFmpegVideoWriter.__new__(FFmpegVideoWriter)
        writer._write_error = OSError("hết dung lượng")
        writer._process = None
        writer.size = (2, 2)
        with self.assertRaises(RuntimeError):
            writer.write(np.zeros((2, 2, 3), np.uint8))

    def test_dockerfile_uses_current_layout(self):
        self.assertNotIn("backend/", (ROOT / "Dockerfile").read_text(encoding="utf-8"))

    @unittest.skipUnless((ROOT / "SakaiStudio.spec").exists(), "Tệp đóng gói chỉ có trên máy phát triển")
    def test_packaging_spec_points_to_existing_sources(self):
        spec = (ROOT / "SakaiStudio.spec").read_text(encoding="utf-8")
        ast.parse(spec)
        paths = re.findall(r"\('((?:src|assets)[^']*)', '", spec) + re.findall(r"\['(\S+\.py)'\]", spec)
        self.assertIn("src/desktop/main.py", paths)
        for path in paths:
            if path != "src/ai_engines/models":  # Mô hình tải riêng, không có trong kho mã nguồn
                self.assertTrue((ROOT / path).exists(), path)


if __name__ == "__main__":
    unittest.main()
