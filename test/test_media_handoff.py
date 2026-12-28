import os
os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import torch
import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from src.desktop.ui import extractor_interface as ext, ytdlp_interface as dl


@pytest.fixture
def editor(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ext, "InfoBar", MagicMock())
    widget = ext.ExtractorInterface()
    try:
        yield widget
    finally:
        widget.close()


def run_download(monkeypatch, tmp_path, final, info):
    class Stub:
        def __init__(self, opts):
            self.opts = opts
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def extract_info(self, url, download):
            for hook in self.opts.get("post_hooks", []):
                hook(str(final))
            return info
        def prepare_filename(self, data):
            return str(tmp_path / "old.webm")
    monkeypatch.setattr(dl.yt_dlp, "YoutubeDL", Stub)
    worker = dl.YtdlpWorker("https://example.org/clip", str(tmp_path), "best")
    results, errors = [], []
    worker.finished_sig.connect(results.append)
    worker.error_sig.connect(errors.append)
    worker.run()
    return results, errors


def test_final_download_path_wins_over_old_file(tmp_path, monkeypatch):
    (tmp_path / "old.mp4").write_bytes(b"old")
    final = tmp_path / "output.mkv"
    final.write_bytes(b"new")
    assert run_download(monkeypatch, tmp_path, final, {"id": "1"}) == ([str(final)], [])


@pytest.mark.parametrize("kind", ["empty", "folder", "missing", "playlist"])
def test_no_success_for_invalid_output(tmp_path, monkeypatch, kind):
    info = {"id": "1"}
    final = tmp_path / "output.mp4"
    if kind == "empty":
        final.touch()
    elif kind == "folder":
        final.mkdir()
    elif kind == "playlist":
        info = {"_type": "playlist", "entries": []}
    results, errors = run_download(monkeypatch, tmp_path, final, info)
    assert not results and len(errors) == 1


@pytest.fixture
def video(tmp_path):
    path = str(tmp_path / "lesson.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    assert writer.isOpened()
    writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()
    return path


def test_extract_preserves_edited_srt(video, monkeypatch):
    old = Path(video).with_suffix(".srt")
    old.write_text("Bản đã sửa", encoding="utf8")
    engine = MagicMock()
    engine.extract_subtitles.return_value = [SimpleNamespace(start_frame=0, end_frame=10, text="New")]
    monkeypatch.setattr(ext, "VideoOcrEngine", lambda **kw: engine)
    worker = ext.FastSrtExtractThread(video, [])
    done = []
    worker.finished_signal.connect(lambda *args: done.append(args))
    worker.run()
    assert old.read_text("utf8") == "Bản đã sửa"
    assert done[0][1] and "New" in Path(done[0][0]).read_text("utf8")


def test_engine_init_error_notifies_interface(video, monkeypatch):
    monkeypatch.setattr(ext, "VideoOcrEngine", MagicMock(side_effect=RuntimeError("model unavailable")))
    worker = ext.FastSrtExtractThread(video, [])
    done = []
    worker.finished_signal.connect(lambda *args: done.append(args))
    worker.run()
    assert len(done) == 1 and not done[0][1] and "model unavailable" in done[0][2]


def test_missing_video_never_stuck_processing(editor, tmp_path):
    editor.task_list_component.add_task(str(tmp_path / "gone.mp4"))
    editor._start_extraction()
    assert editor.task_list_component.tasks[0].status == ext.TaskStatus.FAILED
    assert editor._extract_thread is None


def test_switching_tasks_restores_only_matching_subtitle(editor, video, tmp_path, monkeypatch):
    monkeypatch.setattr(editor.video_display_component, "load_video_preview", lambda path: True)
    other = tmp_path / "other.mp4"
    other.touch()
    out = tmp_path / "new.srt"
    out.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi", encoding="utf8")
    tasks = editor.task_list_component
    tasks.add_task(video)
    editor._load_video(video)
    editor._current_extract_task_index = 0
    editor._on_extraction_finished(str(out), True, "OK")
    assert tasks.tasks[0].output_path == str(out)
    tasks.add_task(str(other))
    editor._load_video(str(other))
    assert not editor.btn_jump_translate.isEnabled()
    editor._load_video(video)
    assert editor.btn_jump_translate.isEnabled()
    out.unlink()
    editor._jump_to_translate()
    assert not editor.btn_jump_translate.isEnabled()


def test_extraction_has_separate_session(editor):
    other = ext.TaskListComponent()
    try:
        assert editor.task_list_component.get_session_file() != other.get_session_file()
    finally:
        other.close()


def test_area_follows_task_and_survives_restore(editor, video, tmp_path, monkeypatch):
    import shutil
    other = tmp_path / "other.avi"
    shutil.copyfile(video, other)
    tasks = editor.task_list_component
    display = editor.video_display_component
    monkeypatch.setattr(display.media_player, "setSource", lambda *args: None)
    monkeypatch.setattr(tasks, "get_session_file", lambda: str(tmp_path / "session.json"))
    monkeypatch.setattr(tasks, "_is_test_or_temp_file", lambda path: False)
    editor._add_videos([video, str(other)])
    display.add_default_selection()
    expected = list(display.selection_rects)
    tasks.select_task(1)
    assert not display.selection_rects
    tasks.select_task(0)
    assert display.selection_rects == expected
    assert tasks.load_session()
    assert [tuple(rect) for rect in display.selection_rects] == expected


def test_downloaded_media_via_loopback(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    path = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    assert writer.isOpened()
    writer.write(np.full((64, 96, 3), 127, np.uint8))
    writer.release()
    payload = path.read_bytes()

    class LocalClip(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(dl, "resolve_cookies_file", lambda *a: None)
    with HTTPServer(("127.0.0.1", 0), LocalClip) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/test.mp4"
            worker = dl.YtdlpWorker(url, str(tmp_path), "best", custom_filename="Kết quả 100%")
            results, errors = [], []
            worker.finished_sig.connect(results.append)
            worker.error_sig.connect(errors.append)
            worker.run()
            assert not errors and len(results) == 1, errors
            output = Path(results[0])
            assert output.name == "Kết quả 100%.mp4"
            assert output.read_bytes() == payload
        finally:
            server.shutdown()
            thread.join()


def test_missing_first_video_continues_and_cancel_is_retryable(editor, video, tmp_path, monkeypatch):
    tasks = editor.task_list_component
    monkeypatch.setattr(editor.video_display_component, "load_video_preview", lambda path: True)
    tasks.add_tasks([str(tmp_path / "missing.mp4"), video])
    editor._start_extraction()
    assert tasks.tasks[0].status == ext.TaskStatus.FAILED
    assert editor._next_task.isActive()
    fake = MagicMock()
    fake.isRunning.return_value = True
    monkeypatch.setattr(ext, "FastSrtExtractThread", lambda *a, **kw: fake)
    editor._continue_queue()
    assert not editor._next_task.isActive()
    assert tasks.tasks[1].status == ext.TaskStatus.PROCESSING
    assert not editor.btn_open.isEnabled() and not editor.acceptDrops()
    editor._start_extraction()
    fake.stop.assert_called_once()
    editor._on_extraction_finished("", False, "Đã hủy")
    assert tasks.tasks[1].status == ext.TaskStatus.PENDING
    assert not editor._next_task.isActive()
    assert editor.btn_open.isEnabled() and editor.acceptDrops()


def test_removed_download_clears_actions(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(dl, "load_settings", lambda: {})
    monkeypatch.setattr(dl, "InfoBar", MagicMock())
    panel = dl.YtdlpInterface()
    try:
        panel.downloaded_filepath = str(tmp_path / "moved.mp4")
        panel.open_folder_btn.show()
        panel.open_remover_btn.show()
        panel.open_in_remover()
        assert panel.downloaded_filepath is None
        assert panel.open_folder_btn.isHidden() and panel.open_remover_btn.isHidden()
        dl.InfoBar.warning.assert_called_once()
    finally:
        panel.close()


def test_reimport_preserves_extraction_task(editor, video):
    editor._add_videos([video])
    task = editor.task_list_component.tasks[0]
    task.progress = 46
    editor._add_videos([video])
    assert len(editor.task_list_component.tasks) == 1
    assert editor.task_list_component.tasks[0] is task and task.progress == 46


def test_voice_keeps_previous_ocr_cues(editor, video, tmp_path):
    ocr, voice = tmp_path/"test.srt", tmp_path/"test.voice.srt"
    for file, text in [(ocr, "Chữ"), (voice, "Lời")]:
        file.write_text(f"1\n00:00:00,000 --> 00:00:01,000\n{text}", encoding="utf8")
    editor.task_list_component.add_task(video)
    editor._load_video(video)
    editor._current_extract_task_index = 0
    editor._before_extraction = str(ocr)
    editor._extract_thread = SimpleNamespace(voice_only=True, speech=[(0, 1, "Lời")], peaks=[.2,.8])
    editor._on_extraction_finished(str(voice), True, "OK")
    assert editor.timeline.ruler.speech[0][-1] == "Lời"
    assert editor.timeline.ruler.cues[0][-1] == "Chữ"
    assert editor.last_exported_srt_path == str(ocr)


def test_ocr_starts_on_first_decoded_frame_and_keeps_custom_regions(video, monkeypatch):
    engine = ext.VideoOcrEngine(use_typo_map=False)
    monkeypatch.setattr(engine, "_ocr_single_frame", lambda *_: "A")
    cap = cv2.VideoCapture(video)
    try:
        items = engine._ocr_frame_loop(cap, object(), 30, 1, 96, 64, 0, 64, 0, 96, 1, None)
    finally:
        cap.release()
    assert [(item["start_frame"], item["end_frame"]) for item in items] == [(0, 1)]
    boxes = [[[870, 10], [990, 10], [990, 40], [870, 40]],
             [[220, 20], [780, 20], [780, 60], [220, 60]]]
    engine._automatic_band = True
    assert engine._caption_text(["LOGO", "Hello"], boxes, 1000) == "Hello"
    engine._automatic_band = False
    assert engine._caption_text(["LOGO", "Hello"], boxes, 1000) == "LOGO Hello"
