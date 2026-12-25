"""Trích xuất và Xóa phụ đề: không mất việc, không báo nhầm, hàng đợi dùng đúng vùng."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import torch  # noqa: F401  Phải nạp trước PySide6
except ImportError:
    torch = None
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.ai_engines import ocr_engine as oe
from src.desktop.ui import extractor_interface as ext
from src.desktop.ui.component import workflow
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskOptions, TaskStatus

AREAS = TaskOptions.SUB_AREAS.value
BOX = (0.8, 0.95, 0.1, 0.9)


@pytest.fixture(autouse=True)
def private_data(tmp_path, monkeypatch):
    folder = tmp_path / "du_lieu"
    monkeypatch.setenv("SAKAI_CONFIG_DIR", str(folder))
    return folder


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def make_clip(path, frames=30):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
    for i in range(frames):
        out.write(np.full((96, 160, 3), 4 * i % 255, np.uint8))
    out.release()
    return str(path)


@pytest.fixture
def clips(tmp_path):
    return [make_clip(tmp_path / f"{name}.avi") for name in ("mot", "hai", "ba")]


def read(monkeypatch, clip, texts, **options):
    """Đọc phụ đề với lời đáp dựng sẵn cho từng lần đọc. Một phần tử là lỗi thì ném lỗi đó."""
    answers = iter(texts)

    def reader(_crop):
        answer = next(answers, "")
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(txts=[answer] if answer else None, scores=None)

    engine = oe.VideoOcrEngine(use_typo_map=False, use_whisper_fallback=False, **options)
    monkeypatch.setattr(engine, "_load_ocr_engine", lambda: reader)
    monkeypatch.setattr(engine, "_get_sample_step", lambda fps: 3)
    frame = np.zeros((96, 160, 3), np.uint8)
    frame[::2] = 255
    capture = cv2.VideoCapture

    class Striped:
        def __init__(self, path):
            self.cap = capture(path)

        def read(self):
            ok, _ = self.cap.read()
            return ok, frame

        def __getattr__(self, name):
            return getattr(self.cap, name)

    monkeypatch.setattr(oe.cv2, "VideoCapture", Striped)
    return engine, engine.extract_subtitles(clip)


# Bộ đọc phụ đề
def test_one_missed_reading_does_not_split_a_line(monkeypatch, clips):
    _, lines = read(monkeypatch, clips[0], ["xin chào", "xin chào", "", "xin chào", "", "", "tạm biệt"])
    assert [(s.text, s.start_frame, s.end_frame) for s in lines] == [("xin chào", 0, 12), ("tạm biệt", 18, 21)]


def test_most_frequent_reading_wins(monkeypatch, clips):
    _, lines = read(monkeypatch, clips[0], ["xin chào bạn", "xin chào bạn", "xin chào bạn |]", "xin chào bạn"])
    assert [s.text for s in lines] == ["xin chào bạn"]


def test_lines_follow_each_other_without_overlap(monkeypatch, clips):
    _, lines = read(monkeypatch, clips[0], ["câu thứ nhất", "hoàn toàn khác"])
    assert lines[0].end_frame == lines[1].start_frame == 3


def test_broken_reader_stops_early_and_says_why(monkeypatch, tmp_path):
    clip = make_clip(tmp_path / "dai.avi", 90)
    engine, lines = read(monkeypatch, clip, [RuntimeError("thiếu mô hình")] * 99)
    assert lines == [] and "thiếu mô hình" in engine.problem and "Đã dừng đọc" in engine.problem


def test_occasional_error_is_not_a_problem(monkeypatch, clips):
    engine, lines = read(monkeypatch, clips[0], ["xin chào", RuntimeError("chớp"), "xin chào"])
    assert len(lines) == 1 and engine.problem == ""


def test_missing_reader_is_not_reported_as_no_subtitles(monkeypatch, clips):
    engine = oe.VideoOcrEngine(use_whisper_fallback=False)
    monkeypatch.setattr(engine, "_load_ocr_engine", lambda: None)
    assert engine.extract_subtitles(clips[0]) == [] and engine.problem


def test_broken_rules_file_is_reported(private_data):
    private_data.mkdir()
    rules = private_data / "typoMap.json"
    assert oe.typo_map_problem() == ""
    rules.write_text('{\n"a": "b"\n"c": "d"}', encoding="utf-8")
    assert "dòng 3" in oe.typo_map_problem()
    rules.write_text('{"a": "b"}', encoding="utf-8")
    assert oe.typo_map_problem() == ""


# Ghi tệp phụ đề
def extract(monkeypatch, clip, save_dir="", source="ocr", problem=""):
    line = SimpleNamespace(start_frame=0, end_frame=10, text="Xin chào", source=source)
    engine = SimpleNamespace(extract_subtitles=lambda *a: [line], problem=problem, stop=lambda: None)
    monkeypatch.setattr(ext, "VideoOcrEngine", lambda **kw: engine)
    worker, done = ext.FastSrtExtractThread(clip, [], save_dir), []
    worker.finished_signal.connect(lambda *args: done.append(args))
    worker.run()
    return done[0]


def test_deleted_save_folder_is_created_again(monkeypatch, app, clips, tmp_path):
    folder = tmp_path / "da_xoa"
    path, ok, message = extract(monkeypatch, clips[0], str(folder))
    assert ok and Path(path).parent == folder and "Không ghi được" not in message


def test_unwritable_folders_fall_back_to_app_data(monkeypatch, app, clips, private_data):
    export = ext.SubtitleExporter.export_srt

    def refuse(path, *args, **kwargs):
        if private_data not in Path(path).parents:
            raise PermissionError("chỉ đọc")
        return export(path, *args, **kwargs)

    monkeypatch.setattr(ext.SubtitleExporter, "export_srt", refuse)
    path, ok, message = extract(monkeypatch, clips[0])
    assert ok and Path(path).is_file() and Path(path).parent.name == "phu_de"
    assert "đã lưu ở" in message


def test_result_says_when_it_came_from_speech_or_is_incomplete(monkeypatch, app, clips):
    assert "giọng nói" in extract(monkeypatch, clips[0], source="whisper")[2]
    assert "Mới đọc được" in extract(monkeypatch, clips[0], problem="Bộ đọc chữ gặp lỗi")[2]


# Hàng đợi trích xuất
class Worker(ext.QThread):
    finished_signal = ext.Signal(str, bool, str)
    made = []

    def __init__(self, path, areas, *args, parent=None):
        super().__init__(parent)
        self.path, self.areas = path, areas
        Worker.made.append(self)

    def start(self):
        pass

    def isRunning(self):
        return True


@pytest.fixture
def page(app, monkeypatch):
    Worker.made = []
    bar = MagicMock()
    monkeypatch.setattr(ext, "InfoBar", bar)
    monkeypatch.setattr(ext, "FastSrtExtractThread", Worker)
    widget = ext.ExtractorInterface()
    widget.bar = bar
    widget.show()
    yield widget
    widget._extract_thread = None
    widget.close()


def test_area_can_be_shared_with_the_whole_queue(page, clips):
    page._add_videos(clips)
    assert page.btn_same_area.isHidden()
    page._store_areas([BOX])
    assert not page.btn_same_area.isHidden()
    page.btn_same_area.click()
    assert [task.options[AREAS] for task in page.task_list_component.tasks] == [[BOX]] * 3
    assert page.btn_same_area.isHidden()


def test_queue_uses_each_videos_own_area_and_sums_up(page, clips):
    page._add_videos(clips)
    tasks = page.task_list_component
    tasks.update_task_option(1, TaskOptions.SUB_AREAS, [BOX])
    page._start_extraction()
    page._on_extraction_finished("", False, "Bộ đọc chữ gặp lỗi")
    assert tasks.table.item(0, 2).toolTip() == "Bộ đọc chữ gặp lỗi"
    for number in (1, 2):
        page._next_task.stop()
        page._continue_queue()
        out = Path(clips[number]).with_suffix(".srt")
        out.write_text("1", encoding="utf-8")
        page._on_extraction_finished(str(out), True, "Xong")
    assert [worker.path for worker in Worker.made] == clips
    assert [worker.areas for worker in Worker.made] == [[], [BOX], []]
    assert "Xong 2 video, 1 video bị lỗi: mot.avi" in page.status_label.text()
    assert page.bar.warning.called


def test_extract_again_does_not_start_the_rest_of_the_queue(page, clips):
    page._add_videos(clips)
    page._extract_again()
    out = Path(clips[0]).with_suffix(".srt")
    out.write_text("1", encoding="utf-8")
    page._on_extraction_finished(str(out), True, "Xong")
    assert not page._next_task.isActive() and len(page.task_list_component.get_pending_tasks()) == 2


def test_remaining_time():
    assert workflow.remaining_text(5, .5) == workflow.remaining_text(60, .001) == workflow.remaining_text(60, 1) == ""
    assert workflow.remaining_text(60, .5) == "Còn khoảng 1 phút"
    assert workflow.remaining_text(3600, .25) == "Còn khoảng 3 giờ 0 phút"


def test_failure_note_is_cleared_when_run_again(app, clips):
    tasks = TaskListComponent()
    tasks.add_task(clips[0])
    tasks.update_task_status(0, TaskStatus.FAILED)
    tasks.set_task_note(0, "hỏng")
    tasks.refresh_table()
    assert tasks.table.item(0, 2).toolTip() == "hỏng"
    tasks.update_task_status(0, TaskStatus.PENDING)
    assert tasks.table.item(0, 2).toolTip() == ""


# Xóa phụ đề
@pytest.fixture
def space(app, monkeypatch):
    pytest.importorskip("torch")
    from src.desktop.ui import removal_workspace as rw
    monkeypatch.setattr(rw, "InfoBar", MagicMock())
    made = []

    def build():
        w = rw.RemovalWorkspace()
        monkeypatch.setattr(w.home, "_check_session_recovery", lambda: None)
        made.append(w)
        return w

    build.rw = rw
    yield build
    for w in made:
        w.editor.stop = None
        w.home.close()
        w.editor.close()
        w.close()


def track(text="字幕", action="erase"):
    from src.core import dynamic_text as dt
    return dt.Track(text, {0: np.float32([[10, 20], [70, 20], [70, 44], [10, 44]])}, action=action)


def test_edited_text_list_survives_closing_the_app(space, clips):
    first = space()
    first.home._add_and_select_media_files(clips[:1])
    first.goal.setCurrentIndex(space.rw.ERASE)
    first.editor._show_tracks([track()])
    first.editor._modified()
    first.editor.keep_draft()
    second = space()
    second.home._add_and_select_media_files(clips[:1])
    second.goal.setCurrentIndex(space.rw.ERASE)
    assert [t.text for t in second.editor.tracks] == ["字幕"] and second.editor.dirty
    assert "mở lại 1 cụm chữ" in second.editor.status.text()


def test_exported_list_comes_back_without_counting_as_unsaved(space, clips):
    first = space()
    first.editor.load_video(clips[0])
    first.editor._show_tracks([track()])
    first.editor._modified()
    first.editor.keep_draft()
    first.editor._finished("export", clips[0], "")
    second = space()
    second.editor.load_video(clips[0])
    assert len(second.editor.tracks) == 1 and not second.editor.dirty


def test_changed_video_never_gets_the_old_list(space, clips):
    first = space()
    first.editor.load_video(clips[0])
    first.editor._show_tracks([track()])
    first.editor._modified()
    first.editor.keep_draft()
    make_clip(clips[0], 20)
    second = space()
    second.editor.load_video(clips[0])
    assert second.editor.tracks == []


def test_choices_are_remembered(space):
    first = space()
    first.goal.setCurrentIndex(space.rw.ERASE)
    first.editor.scope.setCurrentIndex(1)
    first.editor.corner.setChecked(False)
    second = space()
    assert second.goal.currentIndex() == space.rw.ERASE
    assert second.editor.scope.currentIndex() == 1 and not second.editor.corner.isChecked()


@pytest.mark.parametrize("agree", [True, False])
def test_videos_without_an_area_are_not_wiped_silently(space, clips, monkeypatch, agree):
    asked = []
    monkeypatch.setattr(workflow, "ask", lambda *args: asked.append(args) or agree)
    w = space()
    ran = []
    monkeypatch.setattr(w.home, "run_button_clicked", lambda: ran.append(True))
    tasks = w.home.task_list_component
    for clip in clips:
        tasks.add_task(clip)
    own = (0.1, 0.2, 0.1, 0.9)
    for row, areas in enumerate(([BOX], [], [own])):
        tasks.tasks[row].options[AREAS] = areas
    tasks.current_task_index = 0
    w.run()
    assert ran and "1 mục" in asked[0][2]
    assert [task.options[AREAS] for task in tasks.tasks] == [[BOX], [BOX] if agree else [], [own]]
    w.run()
    assert len(asked) == (1 if agree else 2)


def test_region_queue_reports_failures_at_the_end(space, clips, monkeypatch):
    w = space()
    monkeypatch.setattr(w.home, "run_button_clicked", lambda: None)
    tasks = w.home.task_list_component
    tasks.add_task(clips[0])
    w.run()
    w.home.task_failed_signal.emit(0, "Hết bộ nhớ đồ họa")
    tasks.update_task_status(0, TaskStatus.FAILED)
    w.home.toggle_buttons_signal.emit(True)
    text = space.rw.InfoBar.warning.call_args.args[1]
    assert "1 mục bị lỗi" in text and "Hết bộ nhớ đồ họa" in text


def test_unplugged_save_drive_falls_back_beside_the_video(space, clips, monkeypatch):
    w = space()
    monkeypatch.setattr(space.rw, "reachable_dir", lambda path, fallback: str(fallback))
    assert Path(w._destination(clips[0])).parent == Path(clips[0]).parent
