import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch  # noqa: F401 - nạp trước PySide6 trên Windows
import cv2
import numpy as np

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402
from src.core.config import config  # noqa: E402
from src.core.main import GUISubtitleRemover  # noqa: E402
from src.core.processor import ProSubtitleRemover  # noqa: E402
from src.core.tools.subtitle_cache import build_subtitle_cache_key  # noqa: E402
from src.core.tools.inpaint_tools import (  # noqa: E402
    blend_inpaint,
    create_polygon_mask,
    get_inpaint_area_by_mask,
)
from src.core.tools.object_tracker import ObjectTracker  # noqa: E402
from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background  # noqa: E402
from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint  # noqa: E402
from src.ai_engines.inpaint.smart_router import analyze_segment  # noqa: E402
from src.desktop.ui.home_interface import HomeInterface  # noqa: E402
from src.desktop.ui.setting_interface import SettingInterface  # noqa: E402
from src.desktop.ui.auto_pipeline_interface import AutoPipelineWorker  # noqa: E402
from src.desktop.ui.component.task_list_component import (  # noqa: E402
    TaskListComponent,
    TaskOptions,
    TaskStatus,
)


def _get_qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class TestDeepBugfixesAndVramSafety(unittest.TestCase):
    def test_build_segment_masks_inherits_padding_frames(self):
        from src.core.config import config
        old_mask_type = config.maskType.value
        config.set(config.maskType, "stroke")
        try:
            dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
            dummy.mask_size = (120, 200)
            dummy.strokes = []
            frames = [np.full((120, 200, 3), 80, dtype=np.uint8) for _ in range(5)]
            # Chỉ khung 2 và 3 có chữ; khung 1, 4, 5 là khung đệm mở rộng
            sub_list = {
                2: [(20, 180, 70, 100)],
                3: [(20, 180, 70, 100)],
            }
            masks = dummy._build_segment_masks(frames, 1, 5, sub_list)
            self.assertIsInstance(masks, list)
            self.assertEqual(len(masks), 5)
            for m in masks:
                self.assertGreater(np.count_nonzero(m > 0), 0)
        finally:
            config.set(config.maskType, old_mask_type)

    def test_refine_until_clean_lazy_loads_lama_when_clean(self):
        class _FailIfAccessed:
            def __get__(self, obj, objtype=None):
                raise AssertionError("Không được nạp LaMa khi không có khung bẩn")

        class _TestRemover(GUISubtitleRemover):
            lama_inpaint = _FailIfAccessed()

        dummy = _TestRemover.__new__(_TestRemover)
        dummy._lama_inpaint_override = None
        clean_frame = np.full((80, 160, 3), 100, dtype=np.uint8)
        mask = np.zeros((80, 160), dtype=np.float32)
        mask[20:50, 20:140] = 1.0

        out = dummy.refine_until_clean([clean_frame], [clean_frame.copy()], [mask], check_stride=1, max_passes=1)
        self.assertEqual(len(out), 1)

    def test_subtitle_cache_key_includes_ab_sections(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"12345")
            tmp_path = f.name
        try:
            k_full = build_subtitle_cache_key(tmp_path, [(0, 10, 0, 10)], "auto", "stroke", "auto", ab_sections=None)
            k_ab = build_subtitle_cache_key(tmp_path, [(0, 10, 0, 10)], "auto", "stroke", "auto", ab_sections=[range(10, 50)])
            self.assertIsNotNone(k_full)
            self.assertNotEqual(k_full, k_ab)
        finally:
            os.remove(tmp_path)

    def test_temporal_bg_restore_clears_tiny_feather_residues(self):
        frames = []
        masks = []
        for i in range(4):
            frm = np.full((60, 100, 3), 120, dtype=np.uint8)
            m = np.zeros((60, 100), dtype=np.float32)
            if i == 0:
                frm[20:40, 20:80] = 250
                m[20:40, 20:80] = 1.0
                m[19, 20:80] = 0.03  # Viền mờ <= 0.05
            frames.append(frm)
            masks.append(m)

        restored, res_masks, ratio = expose_true_background(frames, masks, min_clean_samples=2)
        self.assertGreater(ratio, 0.9)
        self.assertEqual(float(np.max(res_masks[0])), 0.0)

    def test_vertical_video_multiline_area_and_3ch_mask(self):
        # Video dọc 720x1280 với phụ đề cao 220 px (> split_h = 135)
        mask_3ch = np.zeros((1280, 720, 3), dtype=np.uint8)
        mask_3ch[800:1020, 100:620, :] = 255
        areas = get_inpaint_area_by_mask(720, 1280, 135, mask_3ch, multiple=16, padding=32)
        self.assertEqual(len(areas), 1)
        ymin, ymax, xmin, xmax = areas[0]
        self.assertLessEqual(ymin, 800)
        self.assertGreaterEqual(ymax, 1020)

    def test_blend_inpaint_and_polygon_mask_box_and_smart_router(self):
        orig = np.full((40, 40, 3), 50, dtype=np.uint8)
        inp = np.full((40, 40, 3), 200, dtype=np.uint8)
        feathered = np.zeros((40, 40), dtype=np.float32)
        feathered[10:30, 10:30] = 0.6
        blended = blend_inpaint(orig, inp, feathered)
        # Không bị ép 0.6 -> 1.0 (tức không đạt 200)
        self.assertLess(int(blended[15, 15, 0]), 190)

        poly_m = create_polygon_mask((40, 40), [(5, 25, 10, 30)], dilation=0, feather_pixels=0)
        self.assertGreater(np.count_nonzero(poly_m > 0), 0)

        # Smart router dùng mặt nạ hợp nhất khi khung đầu rỗng
        empty_m = np.zeros((100, 100), dtype=np.float32)
        box_m = np.zeros((100, 100), dtype=np.float32)
        box_m[70:95, 10:90] = 1.0
        prof = analyze_segment([np.zeros((100, 100, 3), dtype=np.uint8)] * 2, [empty_m, box_m])
        self.assertGreater(prof.mask_area_ratio, 0.0)
        self.assertEqual(prof.crop_width, 80)

    def test_propainter_single_frame_scene_safe(self):
        pp = PropainterInpaint.__new__(PropainterInpaint)
        frm = np.zeros((64, 64, 3), dtype=np.uint8)
        m = np.zeros((64, 64), dtype=np.uint8)
        m[10:20, 10:20] = 255
        out = pp._inpaint_single_scene([frm], [m])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].shape, frm.shape)

    def test_object_tracker_handles_polygon_ndarray(self):
        poly_a = np.array([[10, 20], [50, 20], [50, 40], [10, 40]], dtype=np.int32)
        poly_b = np.array([[14, 20], [54, 20], [54, 40], [14, 40]], dtype=np.int32)
        filled, report = ObjectTracker.interpolate_and_analyze_tracks(
            {1: [poly_a], 4: [poly_b]},
            total_frames=4,
        )
        self.assertIn(2, filled)
        self.assertIn(3, filled)

    def test_setting_preset_reset_and_label_sync(self):
        _get_qapp()
        host = QtWidgets.QWidget()
        prev_mode = config.inpaintMode.value
        prev_auto = config.autoMaskDilation.value
        prev_dil = config.maskDilation.value
        try:
            ui = SettingInterface(host)
            ui._apply_quality_preset(4)
            self.assertEqual(ui.dilation_label.text(), "14 điểm ảnh")
            ui.dilation_slider.setValue(20)
            self.assertEqual(ui.preset_combo.currentIndex(), 0)
        finally:
            config.set(config.inpaintMode, prev_mode)
            config.set(config.autoMaskDilation, prev_auto)
            config.set(config.maskDilation, prev_dil)
            host.close()

    def test_task_list_selection_applied_clears_stale_strokes_and_blocks_dup_processing(self):
        _get_qapp()
        comp = TaskListComponent()
        emitted = []
        comp.selection_applied.connect(lambda idxs: emitted.append(idxs))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p1 = os.path.join(tmp, "a.mp4")
                p2 = os.path.join(tmp, "b.mp4")
                Path(p1).write_bytes(b"0")
                Path(p2).write_bytes(b"0")
                comp.tasks.clear()
                comp.table.setRowCount(0)
                comp.add_task(p1)
                comp.add_task(p2)

                comp.tasks[0].options[TaskOptions.SUB_AREAS.value] = [(0.7, 0.9, 0.1, 0.9)]
                comp.tasks[1].options[TaskOptions.FREEHAND_STROKES.value] = [[(10, 10), (20, 20)]]

                updated = comp.apply_selection_to_pending_tasks(0)
                self.assertEqual(updated, 1)
                self.assertEqual(comp.tasks[1].options[TaskOptions.FREEHAND_STROKES.value], [])
                self.assertEqual(emitted, [[1]])

                comp.update_task_status(0, TaskStatus.PROCESSING)
                self.assertFalse(comp.add_task(p1))
                self.assertEqual(len(comp.tasks), 2)
        finally:
            comp.close()

    def test_unicode_safe_imwrite_and_coordinate_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_img = os.path.join(tmp, "thư mục tiếng Việt", "ảnh_đầu_ra.png")
            img = np.full((32, 32, 3), 150, dtype=np.uint8)
            self.assertTrue(ProSubtitleRemover._safe_imwrite(out_img, img))
            self.assertTrue(os.path.exists(out_img))

        px_home = HomeInterface._scale_normalized_areas_to_pixels([(0.5, 0.9, 0.1, 0.9)], 1920, 1080)
        self.assertEqual(px_home, [(540, 972, 192, 1728)])
        px_auto = AutoPipelineWorker._scale_sub_areas_to_pixels([(0.5, 0.9, 0.1, 0.9)], 720, 1280)
        self.assertEqual(px_auto, [(640, 1152, 72, 648)])

        # Kiểm tra lọc ngôn ngữ trên chữ Trung khi đang chọn tiếng Việt
        raw = [([(0, 0), (50, 0), (50, 20), (0, 20)], "中文测试", 0.95)]
        self.assertEqual(HomeInterface._filter_detected_ocr_boxes(raw, "vi", 200, 100), [])


if __name__ == "__main__":
    unittest.main()
