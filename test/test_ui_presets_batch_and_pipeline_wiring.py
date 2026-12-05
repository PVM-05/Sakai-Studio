import inspect
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import torch  # noqa: F401 - luôn nạp trước PySide6 trên Windows
import cv2
import numpy as np

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402
from src.core.config import config  # noqa: E402
from src.core.tools.constant import InpaintMode  # noqa: E402
from src.core.tools.inpaint_tools import _expand_translucent_bar_mask  # noqa: E402
from src.core.main import GUISubtitleRemover  # noqa: E402
from src.desktop.ui.home_interface import HomeInterface  # noqa: E402
from src.desktop.ui.setting_interface import SettingInterface  # noqa: E402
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


class TestUIPresetsBatchAndPipelineWiring(unittest.TestCase):
    def test_main_pipeline_wiring_refine_until_clean_and_clear_cache(self):
        src_propainter = inspect.getsource(GUISubtitleRemover.propainter_mode)
        src_smart = inspect.getsource(GUISubtitleRemover.smart_auto_mode)
        src_video = inspect.getsource(GUISubtitleRemover.video_inpaint)

        self.assertIn("refine_until_clean", src_propainter)
        self.assertIn("refine_until_clean", src_smart)
        self.assertIn("ModelCacheManager.clear()", src_smart)
        self.assertIn("refine_until_clean", src_video)
        self.assertIn("_run_adaptive_mask_tracker_fallback", src_video)

    def test_run_adaptive_mask_tracker_fallback_on_synthetic_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "moving_sub.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(vid_path, fourcc, 15.0, (240, 140))
            self.assertTrue(writer.isOpened())
            for i in range(6):
                frm = np.full((140, 240, 3), 45, dtype=np.uint8)
                cv2.putText(frm, "HELLO", (40 + i * 6, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                writer.write(frm)
            writer.release()

            dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
            dummy.video_path = vid_path
            dummy.sub_areas = [(80, 120, 30, 150)]
            sub_map = dummy._run_adaptive_mask_tracker_fallback()
            self.assertGreaterEqual(len(sub_map), 4)
            self.assertIn(1, sub_map)

    def test_expand_translucent_bar_mask_covers_semi_transparent_bar(self):
        # Nền sáng (180), thanh nền đen bán trong suốt (60) ở giữa, chữ trắng (255)
        crop = np.full((40, 120, 3), 180, dtype=np.uint8)
        crop[10:30, :] = 60
        crop_mask = np.zeros((40, 120), dtype=np.uint8)
        cv2.putText(crop, "SUB", (30, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(crop_mask, "SUB", (30, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)

        expanded = _expand_translucent_bar_mask(crop, crop_mask)
        # Vùng thanh nền bên trái chữ cũng phải được tô mặt nạ
        self.assertGreater(np.count_nonzero(expanded[15:25, 5:20]), 50)
        # Vùng nền ngoài thanh nền phải giữ nguyên bằng 0
        self.assertEqual(np.count_nonzero(expanded[:5, :]), 0)

        # Trên nền nhiễu ngẫu nhiên biên lớn, không được mở rộng bừa
        rng = np.random.default_rng(7)
        noisy = rng.integers(0, 255, size=(40, 120, 3), dtype=np.uint8)
        untouched = _expand_translucent_bar_mask(noisy, crop_mask)
        self.assertEqual(np.count_nonzero(untouched), np.count_nonzero(crop_mask))

    def test_home_interface_merge_rects_and_preview_cleanliness(self):
        rects = [(100, 140, 50, 200), (105, 142, 60, 210), (20, 50, 10, 80)]
        merged = HomeInterface._merge_detected_rects(rects)
        self.assertEqual(len(merged), 2)
        self.assertIn((100, 142, 50, 210), merged)

        orig = np.full((120, 200, 3), 90, dtype=np.uint8)
        cv2.putText(orig, "TEST TEXT", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        clean = np.full((120, 200, 3), 90, dtype=np.uint8)
        mask = np.zeros((120, 200), dtype=np.uint8)
        mask[45:85, 15:185] = 255

        report_clean = HomeInterface._evaluate_preview_cleanliness(orig, clean, mask)
        self.assertIsNotNone(report_clean["clean_pct"])
        self.assertGreaterEqual(report_clean["clean_pct"], 90)

        report_dirty = HomeInterface._evaluate_preview_cleanliness(orig, orig.copy(), mask)
        self.assertIn("tăng độ giãn nở", report_dirty["suggestion"])

    def test_setting_interface_presets_apply_and_design_rules(self):
        _get_qapp()
        host = QtWidgets.QWidget()
        prev_mode = config.inpaintMode.value
        prev_auto_dil = config.autoMaskDilation.value
        prev_dil = config.maskDilation.value
        prev_temp = config.temporalSmoothing.value
        prev_sharp = config.sharpenInpaintedArea.value
        prev_ocr = config.ocrMode.value
        try:
            ui = SettingInterface(host)
            self.assertEqual(ui.preset_combo.count(), 5)
            for idx in range(ui.preset_combo.count()):
                txt = ui.preset_combo.itemText(idx)
                self.assertNotIn("(", txt)
                self.assertFalse(re.search(r"[\U0001F300-\U0001FAFF]", txt))

            ui._apply_quality_preset(1)
            self.assertEqual(config.inpaintMode.value, InpaintMode.SMART_AUTO)
            self.assertTrue(config.autoMaskDilation.value)

            ui._apply_quality_preset(3)
            self.assertEqual(config.inpaintMode.value, InpaintMode.LAMA)
            self.assertFalse(config.temporalSmoothing.value)

            ui._apply_quality_preset(4)
            self.assertFalse(config.autoMaskDilation.value)
            self.assertEqual(config.maskDilation.value, 14)
        finally:
            config.set(config.inpaintMode, prev_mode)
            config.set(config.autoMaskDilation, prev_auto_dil)
            config.set(config.maskDilation, prev_dil)
            config.set(config.temporalSmoothing, prev_temp)
            config.set(config.sharpenInpaintedArea, prev_sharp)
            config.set(config.ocrMode, prev_ocr)
            host.close()

    def test_task_list_apply_selection_to_pending_tasks(self):
        _get_qapp()
        comp = TaskListComponent()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p1 = os.path.join(tmp, "v1.mp4")
                p2 = os.path.join(tmp, "v2.mp4")
                p3 = os.path.join(tmp, "v3.mp4")
                for p in (p1, p2, p3):
                    Path(p).write_bytes(b"0")
                comp.tasks.clear()
                comp.table.setRowCount(0)
                comp.add_task(p1)
                comp.add_task(p2)
                comp.add_task(p3)
                comp.update_task_status(2, TaskStatus.COMPLETED)

                comp.tasks[0].options[TaskOptions.SUB_AREAS.value] = [(80, 120, 10, 200)]
                comp.tasks[0].options[TaskOptions.FREEHAND_STROKES.value] = [[(15, 90), (40, 95)]]

                updated = comp.apply_selection_to_pending_tasks(0)
                self.assertEqual(updated, 1)
                self.assertEqual(comp.tasks[1].options[TaskOptions.SUB_AREAS.value], [(80, 120, 10, 200)])
                self.assertEqual(comp.tasks[1].options[TaskOptions.FREEHAND_STROKES.value], [[(15, 90), (40, 95)]])
                self.assertNotIn(TaskOptions.SUB_AREAS.value, comp.tasks[2].options)

                # Xác nhận sao chép sâu độc lập
                comp.tasks[1].options[TaskOptions.SUB_AREAS.value].append((10, 20, 10, 20))
                self.assertEqual(len(comp.tasks[0].options[TaskOptions.SUB_AREAS.value]), 1)
        finally:
            comp.close()


if __name__ == "__main__":
    unittest.main()
