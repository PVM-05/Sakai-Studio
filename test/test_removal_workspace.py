"""Kiểm thử màn hình Xóa phụ đề gộp: một video, một hàng đợi, một nút Chạy."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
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


def test_timeline_and_edit_tools_follow_current_source(space, clips):
    home = space.home
    timeline = home.timeline
    assert not timeline.ruler.isVisible() and timeline.empty_hint.isVisible()
    assert home.setting_interface.tools_card.isHidden() and home.mask_preview_button.isHidden()
    home._add_and_select_media_files(clips[:1])
    assert timeline.ruler.isVisible() and timeline.empty_hint.isHidden()
    assert timeline.ruler.source_name == "mot.avi"
    assert timeline.ruler.view.scene.property("clipName") == "mot.avi"
    from PySide6.QtQuick import QQuickItem
    assert timeline.ruler.view.scene.findChild(QQuickItem, "clipCover").property("loaded")
    assert not timeline.ruler.thumbnail.isNull()
    assert home.setting_interface.tools_card.isVisible() and home.mask_preview_button.isVisible()
    home.task_list_component.delete_task(0, force=True)
    assert not timeline.ruler.isVisible() and timeline.empty_hint.isVisible()
    assert home.setting_interface.tools_card.isHidden() and home.mask_preview_button.isHidden()


def test_timeline_zoom_preserves_frames_and_can_fit_clip(space, clips):
    home = space.home
    home._add_and_select_media_files(clips[:1])
    home.video_slider.setValue(21)
    timeline = home.timeline
    timeline.zoom_in.click()
    QApplication.processEvents()
    scroll = timeline.track_scroll
    assert scroll.zoom == 2
    assert timeline.ruler.width() == 2 * scroll.viewport().width()
    assert scroll.horizontalScrollBar().value() > 0
    assert home.video_slider.value() == 21
    timeline.zoom_in.click()
    timeline.zoom_in.click()
    QApplication.processEvents()
    view = timeline.ruler.view
    assert scroll.zoom == 8
    assert view.width() == scroll.viewport().width()
    assert view.scene.property("trackWidth") == 8 * view.width()
    assert view.scene.property("offset") == scroll.horizontalScrollBar().value() == view.x()
    assert view.scene.property("current") == 20
    home.setting_interface.ab_start_btn.click()
    assert home.video_display_component.current_ab_start == 20
    assert view.scene.property("pending") == 20
    timeline.zoom_fit.click()
    QApplication.processEvents()
    assert scroll.zoom == 1 and scroll.horizontalScrollBar().maximum() == 0
    assert home.video_slider.value() == 21


def test_preview_focus_restores_panels_and_closes_when_clip_is_removed(space, clips):
    home = space.home
    home._add_and_select_media_files(clips[:1])
    assert home.media_panel.isVisible() and home.right_pane.isVisible()
    home.btn_preview_focus.click()
    assert not home.media_panel.isVisible() and not home.right_pane.isVisible()
    assert home.status_bar_card.isHidden() and home.setting_interface.tools_card.isHidden()
    home.resize(940, 560)
    QApplication.processEvents()
    assert not home.right_pane.isVisible()
    home.btn_preview_focus.click()
    assert home.inspector.isVisible() and home.status_bar_card.isVisible()
    home.btn_preview_focus.click()
    home.task_list_component.delete_task(0, force=True)
    assert home.btn_preview_focus.isHidden() and not home.btn_preview_focus.isChecked()
    assert home.right_pane.isVisible()


def test_clicking_a_text_cue_selects_it_and_seeks_to_its_start(space, clips):
    home, editor = space.home, space.editor
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor._show_tracks([
        dt.Track("Chữ đầu", {0: box(), 7: box()}, action="erase"),
        dt.Track("Chữ sau", {16: box(), 25: box()}, action="erase"),
    ])
    ruler = home.timeline.ruler
    QApplication.processEvents()
    assert len(ruler.cues) == 2 and ruler.selected_cue == 0
    assert ruler.height() > ruler.SOURCE_HEIGHT
    rect = ruler._cue_rect(16, 25)
    QTest.mouseClick(ruler, Qt.LeftButton, pos=QPoint(round(rect.center().x()), round(rect.center().y())))
    assert ruler.selected_cue == 1
    assert ruler.view.scene.property("selection") == 1
    assert home.video_slider.value() == 17
    space.goal.setCurrentIndex(rw.REGION)
    assert ruler.cues == [] and ruler.height() == ruler.SOURCE_HEIGHT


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
    from src.desktop.ui.dynamic_text_interface import SCOPES
    editor.scope.setCurrentIndex(list(SCOPES).index("chinese"))
    editor.corner.setChecked(False)
    editor._finished("scan", [dt.Track("字幕", {0: box()}), dt.Track("12:30", {0: box()})], "")
    assert [t.action for t in editor.tracks] == ["erase", "keep"]


def test_removing_last_video_clears_text_view(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    space.home.task_list_component.delete_task(0, force=True)
    assert space.home.video_cap is None
    assert not space.home._frame_cache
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


def test_media_queue_keeps_current_clip_when_switching_layouts(space, clips):
    home = space.home
    home._add_and_select_media_files(clips)
    home.task_list_component.select_task(1)
    assert home.main_splitter.widget(0) is home.media_panel

    space.resize(940, 560)
    QApplication.processEvents()
    assert home.inspector.isVisible()
    home.btn_media.click()
    assert home.media_panel.isVisible()
    assert home.task_list_component.get_current_task_index() == 1

    space.resize(1280, 760)
    QApplication.processEvents()
    assert home.main_splitter.widget(0) is home.media_panel
    assert home.media_panel.isVisible()
    assert home.inspector.isVisible()
    assert home.task_list_component.get_current_task_index() == 1


def test_shift_drag_and_history_are_local_to_clip(space, clips):
    home = space.home
    home._add_and_select_media_files(clips[:1])
    QApplication.processEvents()
    timeline, player = home.timeline, home.video_display_component
    ruler = timeline.ruler
    a, b = QPoint(ruler.width() // 4, 28), QPoint(ruler.width() * 3 // 4, 28)
    QTest.mousePress(ruler, Qt.LeftButton, Qt.ShiftModifier, b)
    end = home.video_slider.value()
    QTest.mouseRelease(ruler, Qt.LeftButton, Qt.ShiftModifier, a)
    section = range(home.video_slider.value() - 1, end)
    assert player.ab_sections == [section]
    player.add_ab_range(0, section.start + 1)
    assert player.ab_sections == [range(0, end)]
    home.setting_interface.ab_clear_btn.click()
    assert not player.ab_sections
    timeline.undo.click()
    assert player.ab_sections == [range(0, end)]
    timeline.undo.click()
    assert player.ab_sections == [section]
    timeline.redo.click()
    assert player.ab_sections == [range(0, end)]
    home._add_and_select_media_files(clips[1:])
    assert not player.ab_sections and not timeline.undo.isEnabled()
    home.task_list_component.select_task(0)
    assert player.ab_sections == [range(0, end)] and not timeline.undo.isEnabled()


def test_ctrl_wheel_zooms_around_pointer_without_seeking(space, clips):
    from PySide6.QtGui import QWheelEvent
    home = space.home
    home._add_and_select_media_files(clips[:1])
    QApplication.processEvents()
    home.video_slider.setValue(17)
    ruler = home.timeline.ruler
    scroll = home.timeline.track_scroll
    point = QPoint(ruler.width() // 3, 20)
    wheel = QWheelEvent(point, ruler.mapToGlobal(point), QPoint(), QPoint(0, 120), Qt.NoButton,
                        Qt.ControlModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(ruler, wheel)
    assert scroll.zoom == 2 and home.video_slider.value() == 17
    assert abs(scroll.horizontalScrollBar().value() - point.x()) < 8

def test_qml_modes_transport_and_library(space, clips):
    home = space.home
    space.resize(960, 600)
    home._add_and_select_media_files(clips)
    QTest.qWait(80)
    goal = space.goal
    assert goal.height() >= 145
    QTest.mouseClick(goal, Qt.LeftButton, pos=QPoint(goal.width() // 2, 15))
    assert goal.currentIndex() == rw.ERASE
    QTest.mouseClick(goal, Qt.LeftButton, pos=QPoint(24, 15))
    assert goal.currentIndex() == rw.REGION
    display = home.video_display_component
    bar = display.transport
    from PySide6.QtQuick import QQuickItem
    for name in ("play", "play", "mute", "mute"):
        control = bar.scene.findChild(QQuickItem, name)
        before = bar.scene.property("volume" if name == "mute" else "playing")
        QTest.mouseClick(bar, Qt.LeftButton, pos=control.mapToScene(control.boundingRect().center()).toPoint())
        assert bar.scene.property("volume" if name == "mute" else "playing") != before
    queue = home.task_list_component
    queue.select_task(0)
    queue._move_task(0, 1)
    assert queue.tasks[1].path == clips[0]
    assert queue.library.scene.property("selected") == 1


def test_ocr_picker_respects_installed_engines_and_thai(space, monkeypatch):
    from src.core.config import config
    from src.core.tools.constant import SubtitleDetectMode as Mode
    from src.core.ocr_policy import LANGUAGES
    goal = space.goal
    monkeypatch.setattr(config.ocrLanguage, "value", "en")
    monkeypatch.setattr(config.subtitleDetectMode, "value", Mode.RAPID_OCR)
    monkeypatch.setattr(goal, "has_paddle", True)
    goal._sync()
    goal.scene.pick.emit("engine", list(goal.ENGINES).index(Mode.PP_OCRv5_SERVER))
    assert config.subtitleDetectMode.value == Mode.PP_OCRv5_SERVER
    goal.scene.pick.emit("language", list(LANGUAGES).index("th"))
    assert config.subtitleDetectMode.value == Mode.RAPID_OCR
    assert list(goal._fields["engine"][1]) == [Mode.RAPID_OCR, Mode.NONE]
    goal.scene.pick.emit("language", list(LANGUAGES).index("vi"))
    assert Mode.PP_OCRv5_MOBILE in goal._fields["engine"][1]
    goal.has_paddle = False
    goal._sync()
    goal.scene.pick.emit("engine", 1)
    assert config.subtitleDetectMode.value == Mode.NONE


def test_manual_review_blocks_unseen_videos_and_requires_explicit_actions(space, clips, monkeypatch):
    space.home._add_and_select_media_files(clips)
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    editor.manual_review.setChecked(True)
    assert editor.problem()
    from src.desktop.ui.dynamic_text_interface import SCOPES
    editor.scope.setCurrentIndex(list(SCOPES).index("all"))
    editor.corner.setChecked(False)
    tracks = [dt.Track("CAFE OPEN", {0: box()}), dt.Track("Hello", {0: box(80)})]
    editor._finished("scan", tracks, "")
    assert [t.action for t in tracks] == ["keep", "keep"] and editor.problem()
    editor.table.scene.change.emit(1, 1)
    assert not editor.problem()
    assert [t.action for t in tracks] == ["keep", "erase"]
    monkeypatch.setattr(space, "_next", lambda: None)
    space.run()
    assert len(space.queue) == 1 and space.queue[0].path == editor.source_path
    editor.manual_review.setChecked(False)
    monkeypatch.setattr(editor, "_confirm", lambda *_: False)
    editor.manual_review.setChecked(True)
    assert not editor.manual_review.isChecked() and tracks[1].action == "erase"
    monkeypatch.setattr(editor, "_confirm", lambda *_: True)
    editor.manual_review.setChecked(True)
    assert editor.manual_review.isChecked() and tracks[1].action == "keep"


def test_review_filters_keep_source_indices_and_undo(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    tracks = [dt.Track("Logo", {0: box()}, action="protect"),
              dt.Track("CAFE", {3: box()}, review_reason="Nghi biển hiệu"),
              dt.Track("Hello", {4: box()}, action="erase"),
              dt.Track("SHOP", {8: box()}, review_reason="Chữ di chuyển")]
    editor._show_tracks(tracks)
    app = QApplication.instance()
    app.processEvents()
    bar = editor.review_bar
    table = editor.table
    assert not editor.setup_box.isVisible()
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(bar.width()//2-10, 15))
    assert table.model.order == [1, 3] and editor._rows() == [1]
    table.scene.pick.emit(1, False, True, False)
    assert editor._rows() == [1, 3]
    QTest.keyClick(table, Qt.Key_B)
    assert [t.action for t in tracks] == ["protect", "protect", "erase", "protect"]
    assert editor.review_tab == 0
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(bar.width()-16, 15))
    assert editor._rows() == [1, 3] and tracks[1].review_reason and tracks[3].review_reason
    bar.scene.filterRequested.emit(1)
    table.scene.change.emit(0, 0)
    assert tracks[1].action == "keep" and not tracks[1].review_reason
    assert table.model.order == [3] and editor._rows() == [3]
    editor.select_timeline_track(2)
    assert editor.review_tab == 0 and editor.index == 4 and editor._rows() == [2]
    table.selectAll()
    editor.erase.click()
    assert tracks[0].action == "protect"
    editor._show_tracks([dt.Track("Next", {0: box()})])
    assert not editor.decisions and table.model.order == [0]


def test_review_protect_matching_text_across_filters_and_switch_translation(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    tracks = [dt.Track("Cafe Open", {0: box()}, action="erase"),
              dt.Track("Cafe Open!", {6: box()}, action="keep"),
              dt.Track("CAFE   OPEN", {9: box()}, review_reason="Chữ đứng yên"),
              dt.Track("", {10: box()})]
    editor._show_tracks(tracks)
    editor._review_filter(1)
    assert editor._matching_rows(0) == [0, 2]
    editor.table.scene.protectMatches.emit(0)
    assert [t.action for t in tracks] == ["protect", "keep", "protect", "keep"]
    editor._undo_decision()
    assert [t.action for t in tracks] == ["erase", "keep", "keep", "keep"]
    assert tracks[2].review_reason and not editor._matching_rows(3)
    editor.table.scene.change.emit(1, 2)
    assert space.goal.currentIndex() == rw.TRANSLATE
    assert tracks[1].action == "replace"
    space.goal.setCurrentIndex(rw.ERASE)
    assert editor.table.model.rows[1][2] == "Xóa"


def test_review_timeline_omits_passive_logos_and_maps_back_to_source(space, clips):
    space.home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor = space.editor
    tracks = [dt.Track("logo", {i:box()}) for i in range(10)]
    tracks[5].action = "erase"
    tracks[8].action = "erase"
    editor._show_tracks(tracks)
    ruler = space.home.timeline.ruler
    assert editor.review_tab == 2 and sorted(c[0] for c in ruler.cues) == [5, 8]
    editor._review_filter(0)
    assert len(ruler.cues) == 10
    editor._review_filter(2)
    editor.select_timeline_track(8)
    assert editor._rows() == [8] and editor.index == 8


def test_linked_timeline_ignores_unrelated_sign_and_resets_audio(space, clips):
    home, editor = space.home, space.editor
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.ERASE)
    editor._show_tracks([
        dt.Track("Hotel", {0: box(), 29: box()}, action="keep"),
        dt.Track("Xin chào!", {11: box(), 18: box()}, action="erase"),
    ])
    rows = [(0, 0, 8, "Chỉ có tiếng"), (1, 10, 19, "Xin chào")]
    space.attach_extraction(clips[0], rows, [(0, 9, "Chỉ có tiếng")], [.3,.7])
    ruler = home.timeline.ruler
    QApplication.processEvents()
    assert len(ruler.cues) == 2
    assert ruler._cue_rect(10,19).bottom() < ruler.SOURCE_HEIGHT
    assert ruler.height() == ruler.SOURCE_HEIGHT + ruler.CUE_HEIGHT + ruler.AUDIO_HEIGHT
    QTest.mouseClick(ruler, Qt.LeftButton, pos=ruler._cue_rect(10,19).center().toPoint())
    assert editor.canvas.selected == 1 and editor.index == 11 and home.video_slider.value() == 12
    QTest.mouseClick(ruler, Qt.LeftButton, pos=ruler._cue_rect(0,8).center().toPoint())
    assert editor.canvas.selected == -1 and editor.index == 0
    assert [t.action for t in editor.tracks] == ["keep", "erase"]
    QTest.mouseClick(ruler, Qt.LeftButton, pos=QPoint(ruler.width()//2, ruler.height()-8))
    assert abs(home.video_slider.value()-15) <= 1
    home.timeline.lane_toggle.click()
    assert ruler.cues[0][0] >= 0
    home._add_and_select_media_files(clips[1:])
    assert not ruler.speech and not ruler.cues and not ruler.view.scene.property("hasAudio")


def test_project_roundtrip_and_drag_preserve_links(space,clips,tmp_path):
    home, editor, project = space.home, space.editor, space.project
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.TRANSLATE)
    editor._show_tracks([dt.Track("Hello", {3:box(),17:box()}, "Chào", "replace")])
    space.attach_extraction(clips[0],[(0,3,17,"Hello")],[(1,9,"Hello")],[.2,.8])
    ruler = home.timeline.ruler
    QApplication.processEvents()
    assert ruler.translations == {-2:"Chào"}
    rect = ruler._cue_rect(3,17)
    start = rect.center().toPoint()
    end = start+QPoint(round(4*(ruler.width()-12)/29),0)
    QTest.mousePress(ruler,Qt.LeftButton,pos=start)
    QTest.mouseMove(ruler,end)
    QTest.mouseRelease(ruler,Qt.LeftButton,pos=end)
    assert project.session.subtitles[0].start == 7
    assert editor.tracks[0].start == 3
    editor._jump(10)
    project.cut.click()
    assert len(project.session.subtitles)==2
    project.translate(-3)
    editor._vi_changed("Xin chào")
    assert ruler.translations == {-2:"Chào",-3:"Xin chào"}
    project.change("audio",0,"move",10)
    saved = tmp_path/"Dự án.sakai.json"
    project.save_file(saved)
    home._add_and_select_media_files(clips[1:])
    assert not ruler.cues and editor.audio_plan is None
    project.load_file(saved)
    assert space._links == {-2:0,-3:0}
    assert ruler.translations == {-2:"Chào",-3:"Xin chào"}
    assert ruler.speech==[(10,18,"Hello")]
    assert editor.audio_plan is not None
    project.pick(-3)
    assert editor.canvas.selected==0 and editor.index==10
    assert editor.vi.text()=="Xin chào"
    assert editor.table.model.rows[0][1]=="Xin chào"
    assert editor.tracks[0].quad(5) is not None


@pytest.mark.parametrize("separate_first", [True, False])
def test_dialogue_follows_captions_bed_is_locked(space, clips, monkeypatch, separate_first):
    home, editor, project = space.home, space.editor, space.project
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.TRANSLATE)
    monkeypatch.setattr(project.timeline.player, "set_audio_edits", lambda plan: None)
    result = (("voice.wav", "background.wav"), [.1, .5], [.6, .3])
    if separate_first:
        project.audio_ready("separate", result, "")
    space.attach_extraction(clips[0], [(0, 3, 17, "Hello")], [(1, 9, "Hello")], [.2, .8])
    editor._show_tracks([dt.Track("Hello", {3: box(), 17: box()}, "Chào", "replace")])
    if not separate_first:
        project.audio_ready("separate", result, "")
    ruler = project.ruler
    QApplication.processEvents()
    assert ruler.bed_height > 0 and ruler.hit_clip(QPoint(ruler.width()//2, ruler.height()-10)) is None
    assert project.session.peaks == [.1, .5]
    project.select("audio", 0)
    assert editor.canvas.selected == 0
    project.change("audio", 0, "move", 6)
    assert project.session.speech == project.session.subtitles
    assert project.session.speech[0].start == 6 and editor.tracks[0].start == 3
    project.change("text", -2, "split", 11)
    assert [c.start for c in project.session.speech] == [6, 11]
    assert ruler.translations == {-2: "Chào", -3: "Chào"}
    project.restore()
    assert [c.start for c in project.session.speech] == [6]
    assert project.session.background == [.6, .3]


def test_typography_panel_roundtrip(space, clips, tmp_path):
    home, editor, project = space.home, space.editor, space.project
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.TRANSLATE)
    tracks = [dt.Track("Hello", {3:box(),17:box()}, "Chào", "replace"),
              dt.Track("Bye", {18:box(),24:box()}, "Tạm biệt", "replace"),
              dt.Track("Cafe", {1:box()}, action="protect")]
    editor._show_tracks(tracks)
    project.translate(0)
    assert space.type_button.isChecked() and editor.canvas.preview_type
    editor.presets[1].click()
    editor.font_size.setValue(135)
    editor.apply_type.click()
    assert [t.font_scale for t in tracks] == [135,135,100]
    assert [t.face for t in tracks] == ["black","black","bold"]
    assert tracks[0].ink.lower() == "#ffda54"
    assert tracks[0].quad(3).tolist() == box().tolist()
    QTest.qWait(100)
    assert editor.canvas.picture.image != editor.canvas.image
    space.type_button.click()
    assert editor.canvas.picture.image == editor.canvas.image
    saved = tmp_path / "style.sakai.json"
    project.save_file(saved)
    home._add_and_select_media_files(clips[1:])
    project.load_file(saved)
    assert editor.tracks[0].font_scale == 135
    assert editor.tracks[0].face == "black"
    assert editor.tracks[1].vi == "Tạm biệt"


def test_title_without_ocr_survives_edits_and_keeps_background(space, clips, tmp_path):
    from src.core.timeline_edit import expand_captions
    home, editor, project = space.home, space.editor, space.project
    home._add_and_select_media_files(clips[:1])
    space.goal.setCurrentIndex(rw.REGION)
    space.type_button.click()
    assert space.type_button.isChecked() and space.type_scroll.isVisible()
    space.new_text.click()
    assert editor._current().caption_only and editor.vi.isVisible()
    editor._vi_changed("Hồng Tuyến")
    project.change("translation", 0, "left", 5)
    project.change("translation", 0, "split", 12)
    saved = tmp_path / "title.sakai.json"
    project.save_file(saved)
    home._add_and_select_media_files(clips[1:])
    assert not space.type_button.isChecked()
    project.load_file(saved)
    assert editor.tracks[0].caption_only
    layers = expand_captions(editor.tracks)
    for frame in (0, 7, 15):
        mask, _ = dt.removal_mask(editor.raw.shape, layers, frame)
        assert not mask.any()
        assert bool(np.any(dt.render(editor.raw, layers, frame) != editor.raw)) == (frame >= 5)
    space.type_button.click()
    space.type_button.click()
    assert space.text_scroll.isVisible() and not space.type_scroll.isVisible()


def test_title_layers_resize_duplicate_delete_and_restore(space, clips):
    e, project = space.editor, space.project
    space.home._add_and_select_media_files(clips[:1])
    space.type_button.click()
    space.new_text.click()
    e._vi_changed("Hà Nội")
    e._jump(7)
    space.duplicate_text.click()
    e._vi_changed("Hồ Gươm")
    assert [t.vi for t in e.tracks] == ["Hà Nội", "Hồ Gươm"]
    assert space.titles.count() == 2 and space.titles.currentIndex() == 1
    assert not np.shares_memory(e.tracks[0].samples[0], e.tracks[1].samples[0])
    QApplication.processEvents()
    canvas = e.canvas
    title = e.tracks[1]
    original = title.quad(7).copy()
    scale, origin = canvas.transform()

    def drag(start, delta):
        point = QPoint(*np.rint(origin + scale*start).astype(int))
        target = point + QPoint(*np.rint(scale*np.array(delta)).astype(int))
        QTest.mousePress(canvas, Qt.LeftButton, pos=point)
        QTest.mouseMove(canvas, target)
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=target)

    drag(original.mean(axis=0), (12, 4))
    moved = title.quad(7)
    assert not np.allclose(original, moved)
    assert np.allclose(title.quad(0), moved) and np.allclose(title.quad(29), moved)
    drag(moved[2], (8, 5))
    resized = title.quad(7)
    assert resized[2,0] > moved[2,0] and resized[1,0] == resized[2,0]
    assert resized[2,1] == resized[3,1] and np.allclose(resized[0], moved[0])
    canvas._preview_caption()
    assert canvas.picture.image != canvas.image
    space.titles.setCurrentIndex(0)
    assert e.vi.text() == "Hà Nội"
    space.delete_text.click()
    assert [t.vi for t in e.tracks] == ["Hồ Gươm"]
    project.restore()
    assert [t.vi for t in e.tracks] == ["Hà Nội", "Hồ Gươm"]
    assert space.titles.count() == 2


def test_title_trim_and_move_use_destination_for_canvas(space, clips):
    e, project = space.editor, space.project
    space.home._add_and_select_media_files(clips[:1])
    space.type_button.click()
    e._jump(15)
    space.new_text.click()
    title = e._current()
    assert title.start == 15
    project.change("translation", 0, "right", 21)
    project.change("translation", 0, "move", 2)
    e._jump(2)
    assert e.canvas._quad(title) is not None
    image = e.canvas.image
    playback = space.home.video_display_component.playback_filter
    assert playback(image, 2) != image
    assert playback(image, 8) == image
    ruler = project.ruler
    ruler.grabbed = (("translation", 0, 2, 8, "right", 0), 0)
    assert ruler._drag(ruler.width())[3] == 30
    ruler.grabbed = (("audio", 0, 2, 8, "right", 0), 0)
    assert ruler._drag(ruler.width())[3] == 8
    ruler.grabbed = None
    e._jump(15)
    assert e.canvas._quad(title) is None
    project.change("translation", 0, "right", 30)
    e._jump(29)
    assert e.canvas._quad(title) is not None
    project.change("translation", 0, "delete", 29)
    assert not e.tracks and not project.ruler.cues
    assert space.title_actions.isHidden()
    project.restore()
    assert e._current() is title and e.canvas._quad(title) is not None


def test_title_export_only_runs_on_selected_video(space, clips, monkeypatch):
    space.home._add_and_select_media_files(clips)
    space.type_button.click()
    space.new_text.click()
    e = space.editor
    monkeypatch.setattr(rw, "load_translation_api_config", lambda: pytest.fail("Unexpected translation"))
    calls = []
    monkeypatch.setattr(e, "start", lambda path, config: calls.append((e.source_path, config)))
    monkeypatch.setattr(e, "_notice", lambda msg: None)
    e._vi_changed("")
    space.run()
    assert not calls
    e._vi_changed("Chữ mới")
    space.run()
    assert calls == [(space.home.current_video_path, None)]
    assert space.queue == []


def test_video_inspector_trim_split_and_restore(space, clips, tmp_path):
    from src.core.video_cuts import Shot
    home, v = space.home, space.video
    home._add_and_select_media_files(clips[:1])
    QApplication.processEvents()
    QTest.mouseClick(home.video_display, Qt.LeftButton)
    assert v.active()
    r = home.timeline.ruler
    def point(frame):
        return QPoint(round(6+frame*(r.width()-12)/29),r.height()-10)
    QTest.mousePress(r, Qt.LeftButton, pos=point(0))
    QTest.mouseMove(r, point(4))
    QTest.mouseRelease(r, Qt.LeftButton, pos=point(4))
    assert v.shots == [Shot(4,30)]
    QTest.mouseClick(r, Qt.LeftButton, pos=point(14))
    space.project.cut.click()
    assert v.shots == [Shot(4,14),Shot(14,30)]
    v.select(0)
    v.join.click()
    assert v.shots == [Shot(4,30)]
    space.project.undo.click()
    v.adjust("angle", 15)
    v.leave()
    space.goal.setCurrentIndex(rw.TRANSLATE)
    target = tmp_path/"video.sakai.json"
    space.project.save_file(target)
    home._add_and_select_media_files(clips[1:])
    assert v.shots == [Shot(0,30)]
    space.project.load_file(target)
    assert v.shots == [Shot(4,14,angle=15),Shot(14,30)]


@pytest.mark.parametrize("size", [(960,600),(1600,900)])
def test_multiple_video_drop_drag_and_project(space,clips,size,tmp_path):
    from PySide6.QtCore import QMimeData, QUrl, QPointF
    from PySide6.QtGui import QDropEvent, QDragEnterEvent
    h, v = space.home,space.video
    space.resize(*size)
    QApplication.processEvents()
    seq = v.sequence
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(f) for f in clips])
    pt = h.timeline.geometry().center()
    QApplication.sendEvent(h,QDragEnterEvent(pt,Qt.CopyAction,mime,Qt.LeftButton,Qt.NoModifier))
    drop = QDropEvent(QPointF(pt),Qt.CopyAction,mime,Qt.LeftButton,Qt.NoModifier)
    QApplication.sendEvent(h,drop)
    QApplication.processEvents()
    assert drop.isAccepted() and seq.engaged and len(seq.items)==2
    assert not h.timeline.track_scroll.isVisible()
    lane = seq.view
    def drag(a,b):
        def pos(f):
            return QPoint(round(6+f*(lane.width()-12)),35)
        QTest.mousePress(lane,Qt.LeftButton,pos=pos(a))
        QTest.mouseMove(lane,pos(b))
        QTest.mouseRelease(lane,Qt.LeftButton,pos=pos(b))
        QApplication.processEvents()
    drag(.7,.15)
    assert [s.source for s in seq.items]==clips[::-1]
    drag(.998,.9)
    assert seq.items[1].stop==24
    seq.pick(0,10)
    space.project.cut.click()
    assert len(seq.items)==3
    seq.change("delete")
    assert seq.items[0].stop==10 and len(seq.items)==2
    seq.undo()
    assert seq.items[1].start==10
    saved = seq.items.copy()
    path = tmp_path/"multiple.sakai.json"
    space.project.save_file(path)
    seq.change("delete")
    space.project.load_file(path)
    assert seq.items==saved and seq.engaged
