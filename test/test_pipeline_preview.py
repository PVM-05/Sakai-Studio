import os
os.environ["SAKAI_TESTING"] = "1"

import torch
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from src.desktop.ui import auto_pipeline_interface as pipeline


@pytest.fixture
def ui(monkeypatch):
    app = QApplication.instance() or QApplication([])
    for level in ("success", "warning", "error"):
        monkeypatch.setattr(pipeline.InfoBar, level, lambda *a, **kw: None)
    widget = pipeline.AutoPipelineInterface()
    try:
        yield widget
    finally:
        for timer in widget.findChildren(QTimer):
            timer.stop()
        widget.close()


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "test.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    assert writer.isOpened()
    for level in (10, 220):
        writer.write(np.full((64, 96, 3), level, np.uint8))
    writer.release()
    return path


def test_empty_folder_resets_preview(ui, clip, tmp_path, monkeypatch):
    ui._select_video_file_by_path(clip)
    assert ui.video_display.current_pixmap is not None
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "directory.mp4").mkdir()
    monkeypatch.setattr(pipeline.FolderMemoryDialog, "getExistingDirectory", lambda *a, **kw: str(folder))
    ui._select_video_folder()
    assert ui.video_display.current_pixmap is None
    assert not ui.btn_run_pipeline.isEnabled()
    assert not ui.video_queue


def test_paused_seek(ui, clip):
    ui._select_video_file_by_path(clip)
    display = ui.video_display
    display.video_slider.setValue(2)
    image = display.current_pixmap.toImage()
    assert image.pixelColor(image.width() // 2, image.height() // 2).red() > 180


def test_corrupt_source_is_not_ready(ui, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.touch()
    ui._select_video_file_by_path(str(bad))
    assert ui.current_video_path is None
    assert not ui.btn_run_pipeline.isEnabled()


def test_queue_status_follows_source_and_worker(ui, clip):
    assert not ui.btn_run_pipeline.isEnabled()
    assert ui.stepper_widget.current_step == 0
    ui._set_video_queue([clip, clip])
    assert ui.video_queue == [clip]
    assert ui.btn_run_pipeline.isEnabled()
    ui._set_pipeline_busy(True)
    assert not ui.acceptDrops()
    assert not ui.btn_view_queue.isEnabled()
    assert not ui.btn_select_folder.isEnabled()
    assert ui.btn_cancel_pipeline.isEnabled()
    ui._on_worker_terminated()
    assert ui.btn_run_pipeline.isEnabled()
    assert ui.acceptDrops()
    ui._on_progress(100, "Đã xong")
    ui.video_display._push_selection_history()
    ui._set_video_queue([])
    assert not ui.video_display._selection_undo_stack
    assert ui.progress_bar.value() == 0
    assert not ui.btn_run_pipeline.isEnabled()


def test_empty_preview_clears_time_and_saved_rect(ui, clip):
    ui._set_video_queue([clip])
    display = ui.video_display
    display.video_slider.setRange(1, 300)
    display.selection_rect = (0.6, 0.8, 0.1, 0.9)
    ui._set_video_queue([])
    assert display.get_selection_coordinates() == []
    assert display.transport.scene.property("clock") == "00:00 / 00:00"


def test_drag_decodes_only_one_frame_on_release(ui, clip, monkeypatch):
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest, QSignalSpy
    ui._set_video_queue([clip])
    slider = ui.video_display.video_slider
    released = QSignalSpy(slider.sliderReleased)
    calls = []
    open_video = cv2.VideoCapture
    def count_open(path):
        calls.append(path)
        return open_video(path)
    monkeypatch.setattr(cv2, "VideoCapture", count_open)
    QTest.mousePress(slider, Qt.LeftButton, pos=QPoint(slider.width() - 1, 3))
    assert not calls
    QTest.mouseRelease(slider, Qt.LeftButton, pos=QPoint(slider.width() - 1, 3))
    assert released.count() == 1
    assert calls == [clip]
    assert slider.value() == 2


def test_append_preserves_order_preview_and_busy_lock(ui, clip, tmp_path):
    ui._set_video_queue([clip])
    ui.video_display.video_slider.setValue(2)
    other = str(tmp_path / "next.avi")
    ui.append_videos([clip, other, other])
    assert ui.video_queue == [clip, other]
    assert ui.video_display.video_slider.value() == 2
    ui._set_pipeline_busy(True)
    ui.append_videos([str(tmp_path / "third.avi")])
    assert ui.video_queue == [clip, other]


def test_exact_seek_confirm_and_cancel(ui, clip, monkeypatch):
    from qfluentwidgets import MessageBoxBase, SpinBox
    ui._set_video_queue([clip])
    ui.resize(960, 600)
    ui.show()
    QApplication.processEvents()
    display = ui.video_display
    assert display.transport.scene.property("canSeek")
    def choose_frame(dialog):
        number = dialog.findChild(SpinBox)
        assert number.minimum() == 1 and number.maximum() == 2
        number.setValue(2)
        return 1

    monkeypatch.setattr(MessageBoxBase, "exec", choose_frame)
    display.go_to_frame()
    assert display.video_slider.value() == 2
    monkeypatch.setattr(MessageBoxBase, "exec", lambda box: 0)
    display.go_to_frame()
    assert display.video_slider.value() == 2
