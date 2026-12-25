"""Kiểm thử màn hình Xóa phụ đề gộp: một video, một hàng đợi, một nút Chạy."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.core import dynamic_text as dt
from src.desktop.ui import removal_workspace as rw
from src.desktop.ui.component.task_list_component import TaskStatus


def box(x=10):
    return np.float32([[x, 20], [x+60, 20], [x+60, 44], [x, 44]])


@pytest.fixture
def clips(tmp_path):
    paths = []
    for name in ("mot", "hai"):
        path = tmp_path/f"{name}.avi"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
        for i in range(30):
            out.write(np.full((96, 160, 3), 4*i, np.uint8))
        out.release()
        paths.append(str(path))
    return paths


@pytest.fixture
def space(monkeypatch):
    rw.data_file("removal_options.json").unlink(missing_ok=True)
    app = QApplication.instance() or QApplication([])
    w = rw.RemovalWorkspace()
    w.resize(1280, 760)
    w.show()
    app.processEvents()
    monkeypatch.setattr(w.home, "_check_session_recovery", lambda: None)
    yield w
    w.editor.stop = None
    w.home.close()
    w.editor.close()
    w.close()
    app.processEvents()
    rw.data_file("removal_options.json").unlink(missing_ok=True)


def finish_at_once(space, monkeypatch, outcome):
    """Chạy tác vụ của phần bám chữ ngay trên luồng kiểm thử."""
    calls = []

    def run(task, worker):
        calls.append((task, space.editor.source_path))
        space.editor.stop = rw_event()
        space.editor._sync()
        assert space.home._is_processing and not space.goal.isEnabled()
        value, error = outcome(task, len(calls))
        space.editor._finished(task, value, error)

    from threading import Event as rw_event
    monkeypatch.setattr(space.editor, "_run", run)
    return calls


def test_goal_switches_parts_without_second_page(space, clips):
    home, editor = space.home, space.editor
    home._add_and_select_media_files(clips[:1])
    assert home.settings_scroll.isVisible() and not editor.canvas.isVisible()
    space.goal.setCurrentIndex(rw.ERASE)
    assert editor.canvas.isVisible() and editor.source_path == clips[0]
    assert not home.settings_scroll.isVisible() and home.run_button.isVisible()
    assert editor.translation_box.isHidden()
    space.goal.setCurrentIndex(rw.TRANSLATE)
    assert not editor.translation_box.isHidden()
    space.goal.setCurrentIndex(rw.REGION)
    assert not editor.canvas.isVisible() and home.settings_scroll.isVisible()


def test_one_timeline_drives_both_views(space, clips):
    view = space.home.video_display_component
    space.home._add_and_select_media_files(clips[:1])
    view.video_slider.setValue(13)
    space.goal.setCurrentIndex(rw.ERASE)
    assert space.editor.index == 12
    space.editor._jump(18)
    assert view.video_slider.value() == 19
    view.video_slider.setValue(5)
    space.editor._seek()
    assert space.editor.index == 4 and view.video_slider.value() == 5


def test_protected_regions_follow_into_text_goals(space, clips, monkeypatch):
    view = space.home.video_display_component
    space.home._add_and_select_media_files(clips[:1])
    monkeypatch.setattr(view, "get_protected_rects", lambda: [(2, 22, 30, 90)])
    monkeypatch.setattr(view, "preview_coordinates_to_video_coordinates", lambda rects: rects)
    space.goal.setCurrentIndex(rw.ERASE)
    shield, = space.editor.processing_tracks()
    assert shield.action == "protect" and shield.end == 29
    assert shield.quad(12)[0].tolist() == [30, 2]
    assert "1 vùng" in space.hint.text()


def test_each_video_keeps_its_own_text_list(space, clips):
    home, editor = space.home, space.editor
    home._add_and_select_media_files(clips)
    space.goal.setCurrentIndex(rw.ERASE)
    track = dt.Track("字幕", {0: box()}, action="erase")
    editor._show_tracks([track])
    editor.dirty = True
    home.task_list_component.select_task(0)
    assert editor.source_path == clips[0] and editor.tracks == []
    home.task_list_component.select_task(1)
    assert editor.tracks == [track] and editor.dirty


def test_run_processes_queue_and_never_overwrites(space, clips, monkeypatch, tmp_path):
    home = space.home
    home._add_and_select_media_files(clips)
    space.goal.setCurrentIndex(rw.ERASE)
    (tmp_path/"mot_xoa.mp4").write_bytes(b"cu")
    outputs = []
    destination = space._destination
    monkeypatch.setattr(space, "_destination", lambda p: outputs.append(destination(p)) or outputs[-1])

    def outcome(task, number):
        if number == 1:
            return None, "hỏng"
        open(outputs[-1], "wb").close()
        return (outputs[-1], outputs[-1]+".json", [dt.Track("字幕", {0: box()}, action="erase")]), ""

    calls = finish_at_once(space, monkeypatch, outcome)
    home.run_button.click()
    assert calls == [("auto", clips[1]), ("auto", clips[0])]
    first, second = home.task_list_component.tasks
    assert first.status == TaskStatus.COMPLETED and second.status == TaskStatus.FAILED
    assert os.path.basename(first.output_path) == "mot_xoa_2.mp4"
    assert (tmp_path/"mot_xoa.mp4").read_bytes() == b"cu"
    assert home.btn_open_last_output.isEnabled() and not home._is_processing
    assert home.run_button.isVisible() and space.goal.isEnabled()


def test_stop_ends_queue_and_returns_video_to_waiting(space, clips, monkeypatch):
    space.home._add_and_select_media_files(clips)
    space.goal.setCurrentIndex(rw.ERASE)

    def outcome(task, number):
        assert space.home.stop_button.isVisible()
        space.home.stop_button.click()
        return None, "cancel"

    calls = finish_at_once(space, monkeypatch, outcome)
    space.home.run_button.click()
    assert len(calls) == 1
    assert {t.status for t in space.home.task_list_component.tasks} == {TaskStatus.PENDING}


def test_reviewed_list_is_erased_without_inserting_translation(space, clips, monkeypatch):
    seen = []
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    editor._show_tracks([dt.Track("字幕", {0: box()}, "Chữ", "replace"), dt.Track("logo", {0: box(80)})])
    monkeypatch.setattr(rw.DynamicTextInterface, "_run", lambda self, task, worker: worker(None, None))
    from src.desktop.ui import dynamic_text_interface as ui
    monkeypatch.setattr(ui.jobs, "export", lambda path, dest, tracks, *a, **k: seen.extend(tracks))
    space.home.run_button.click()
    assert [t.action for t in seen] == ["erase", "keep"]
    assert editor.tracks[0].action == "replace"


def test_kept_rows_only_does_not_start(space, clips, monkeypatch):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    space.editor._show_tracks([dt.Track("字幕", {0: box()})])
    calls = finish_at_once(space, monkeypatch, lambda *_: (None, ""))
    space.home.run_button.click()
    assert not calls and "Giữ" in space.editor.status.text()


def test_translation_uses_saved_backdrop_of_same_video(space, clips, tmp_path):
    home, editor = space.home, space.editor
    home._add_and_select_media_files(clips[:1])
    clean = tmp_path/"sach.avi"
    clean.write_bytes(open(clips[0], "rb").read())
    task = home.task_list_component.tasks[0]
    task.status, task.output_path = TaskStatus.COMPLETED, str(clean)
    space.goal.setCurrentIndex(rw.TRANSLATE)
    assert editor.queue_output == str(clean) and not editor.use_output.isEnabled()
    track = dt.Track("字幕", {0: box()}, "Chữ", "replace")
    editor._show_tracks([track])
    editor.use_output.click()
    assert editor.path == str(clean) and editor.source_path == clips[0]
    assert editor._model() == "overlay" and editor.tracks == [track]
    space.goal.setCurrentIndex(rw.ERASE)
    assert editor.path == clips[0] and editor._model() != "overlay"


def test_scan_marks_chinese_rows_for_current_goal(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    editor.corner.setChecked(False)
    editor._finished("scan", [dt.Track("字幕", {0: box()}), dt.Track("12:30", {0: box()})], "")
    assert [t.action for t in editor.tracks] == ["erase", "keep"]


def test_removing_last_video_clears_text_view(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    space.home.task_list_component.delete_task(0, force=True)
    assert not space.editor.path and not space.editor.canvas.isVisible()
    assert not space.editor.scan_btn.isEnabled()


@pytest.mark.parametrize("size", [(940, 560), (1280, 700)])
def test_columns_fit_small_windows(space, clips, size):
    space.home._add_and_select_media_files(clips[:1])
    for goal in (rw.REGION, rw.ERASE, rw.TRANSLATE):
        space.goal.setCurrentIndex(goal)
        space.resize(*size)
        for _ in range(4):
            QApplication.processEvents()
        assert (space.width(), space.height()) == size
        panel = space.editor.panel if goal else space.home.settings_container
        assert panel.width() <= panel.parentWidget().width()
        assert space.home.run_button.geometry().bottom() <= space.home.run_button.parentWidget().height()
