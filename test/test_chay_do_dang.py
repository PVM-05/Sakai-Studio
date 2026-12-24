"""Kiểm thử các tình huống chạy dở: hủy, lỗi giữa chừng, làm lại, để không mất tệp và không làm lại việc đã xong."""
import os
import subprocess

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.ai_engines import translator as translator_module
from src.ai_engines.translator import LlamaCppTranslator, SubtitleBlock
from src.core.tools.ffmpeg_cli import FFmpegCLI
from src.desktop.ui import auto_pipeline_interface as auto_module
from src.desktop.ui.auto_pipeline_interface import AutoPipelineInterface, AutoPipelineWorker, SubtitleReviewDialog
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskOptions, TaskStatus
from src.desktop.ui.extractor_interface import ExtractorInterface
from src.desktop.ui.ytdlp_interface import YtdlpInterface, tr

OLD = b"tep cu cua nguoi dung"


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


def make_video(path, seconds=2.0):
    subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"color=black:s=320x180:r=20:d={seconds}", "-f", "lavfi", "-i", f"sine=d={seconds}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


def make_worker(monkeypatch, sources, outputs):
    """Luồng tự động thật, chỉ thay phần mô hình OCR, dịch và xóa chữ."""
    worker = AutoPipelineWorker(sources[0], outputs[0], "zh", "vi", "google", {}, "sttn_auto", [], "tiktok_yellow",
                                video_queue=sources, output_map=dict(zip(sources, outputs)))
    monkeypatch.setattr(worker, "_extract_ocr_subtitles", lambda: [
        SubtitleBlock(1, "00:00:01,000", "00:00:01,800", "你好")])
    monkeypatch.setattr(worker, "_run_subtitle_remover", lambda path, **_: make_video(path))
    monkeypatch.setattr(translator_module.FreeGoogleTranslator, "translate_blocks",
                        lambda self, blocks, **_: [setattr(b, "translated_text", "XIN CHAO") for b in blocks])
    return worker


def text_seen(path, second):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    ok, frame = cap.read()
    cap.release()
    assert ok
    return int(np.max(frame)) > 120


def test_success_replaces_old_output_and_leaves_no_temp_file(monkeypatch, tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(OLD)
    worker = make_worker(monkeypatch, [make_video(tmp_path / "a.mp4")], [str(out)])
    worker.run()
    assert worker.final_status == auto_module.PIPELINE_SUCCESS
    assert text_seen(str(out), 1.4) and not text_seen(str(out), 0.4)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mp4", "out.mp4"]


@pytest.mark.parametrize("cancel", [False, True])
def test_old_output_survives_a_failed_or_cancelled_export(monkeypatch, tmp_path, cancel):
    out = tmp_path / "out.mp4"
    out.write_bytes(OLD)
    worker = make_worker(monkeypatch, [make_video(tmp_path / "a.mp4")], [str(out)])

    def broken(video_in, ass_in, video_out):
        open(video_out, "wb").write(b"do dang")
        if cancel:
            worker.stop()
        else:
            raise RuntimeError("Hết dung lượng.")

    monkeypatch.setattr(worker, "_overlay_subtitle_ffmpeg", broken)
    messages = []
    worker.finished_signal.connect(lambda ok, path, text: messages.append((ok, text)))
    worker.run()
    assert out.read_bytes() == OLD
    assert not [p for p in tmp_path.iterdir() if "dang_xuat" in p.name]
    kept = list(tmp_path.glob("*_ban_dich.srt"))
    if cancel:
        assert worker.final_status == auto_module.PIPELINE_CANCELLED and not kept
    else:
        assert "XIN CHAO" in kept[0].read_text(encoding="utf-8")
        assert messages[0][0] is False and str(kept[0]) in messages[0][1]


def test_locked_output_is_saved_under_another_name(monkeypatch, tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(OLD)
    worker = make_worker(monkeypatch, [make_video(tmp_path / "a.mp4")], [str(out)])
    real = os.replace

    def replace(src, dst):
        if str(dst) == str(out):
            raise PermissionError("đang mở")
        return real(src, dst)

    monkeypatch.setattr(auto_module.os, "replace", replace)
    results = []
    worker.finished_signal.connect(lambda ok, path, text: results.append((ok, path)))
    worker.run()
    assert results == [(True, str(tmp_path / "out_1.mp4"))]
    assert out.read_bytes() == OLD and cv2.VideoCapture(results[0][1]).isOpened()


def test_internal_type_error_does_not_run_the_remover_twice(monkeypatch, tmp_path):
    worker = make_worker(monkeypatch, [make_video(tmp_path / "a.mp4")], [str(tmp_path / "out.mp4")])
    calls = []

    def remover(path, **_):
        calls.append(path)
        raise TypeError("lỗi bên trong")

    monkeypatch.setattr(worker, "_run_subtitle_remover", remover)
    worker.run()
    assert len(calls) == 1 and worker.final_status == auto_module.PIPELINE_FAILED


def test_closing_the_review_stops_instead_of_exporting(monkeypatch):
    view = AutoPipelineInterface()
    dialog = SubtitleReviewDialog([SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "a", "b")], view)
    monkeypatch.setattr(auto_module, "ask", lambda *_: False)
    dialog.show()
    dialog.close()
    assert dialog.isVisible()
    monkeypatch.setattr(auto_module, "ask", lambda *_: True)
    dialog.close()
    assert not dialog.isVisible() and dialog.result() == 0

    stopped = []
    monkeypatch.setattr(view, "_cancel_pipeline", lambda: stopped.append(True))
    monkeypatch.setattr(SubtitleReviewDialog, "exec", lambda self: 0)
    event = auto_module.threading.Event()
    view._on_review_requested([], event)
    assert stopped and event.is_set()


@pytest.mark.parametrize("cancelled", [False, True])
def test_rerun_keeps_only_unfinished_videos_and_the_area(monkeypatch, tmp_path, cancelled):
    clips = [make_video(tmp_path / f"{n}.mp4", 0.5) for n in "ab"]
    outs = [str(tmp_path / f"{n}_out.mp4") for n in "ab"]
    view = AutoPipelineInterface()
    view._set_video_queue(clips)
    worker = make_worker(monkeypatch, clips, outs)
    worker.sub_areas = [(0.7, 0.9, 0.1, 0.9)]
    monkeypatch.setattr(worker, "_process_single_video", lambda path, *_: (
        ("SUCCESS", "") if path == clips[0] else ("CANCELLED" if cancelled else "FAILED", "dừng")))
    make_video(outs[0], 0.5)
    view.pipeline_worker = worker
    worker.finished_signal.connect(view._on_finished)
    worker.run()
    view._on_worker_terminated()
    assert view.video_queue == [clips[1]] and view.current_video_path == clips[1]
    assert view.video_display.get_selection_coordinates() == [(0.7, 0.9, 0.1, 0.9)]
    assert view.btn_run_pipeline.isEnabled() and view.btn_open_result.isEnabled()
    assert view.btn_run_pipeline.text() == ("Bắt đầu xử lý" if cancelled else "Chạy lại video lỗi")


def test_auto_asks_for_api_key_before_starting(monkeypatch, tmp_path):
    view = AutoPipelineInterface()
    view._set_video_queue([make_video(tmp_path / "a.mp4", 0.5)])
    monkeypatch.setattr(view, "_resolve_synced_translation_settings", lambda: (
        {"provider_name": "Google Gemini", "api_key": ""}, "zh", "vi", "llm", "", ""))
    monkeypatch.setattr(AutoPipelineWorker, "start", lambda self: pytest.fail("Không được chạy khi thiếu khóa"))
    view._start_pipeline()
    assert view.pipeline_worker is None


def test_gguf_name_from_settings_uses_that_model(monkeypatch, tmp_path):
    model = tmp_path / "rieng.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(translator_module, "get_available_gguf_models", lambda: [model])
    monkeypatch.setattr(translator_module, "download_default_gguf_model",
                        lambda **_: pytest.fail("Không được âm thầm đổi sang mô hình khác"))
    loaded = []
    fake = type("M", (), {"Llama": lambda *_, **kw: loaded.append(kw["model_path"]) or object()})
    monkeypatch.setitem(__import__("sys").modules, "llama_cpp", fake)
    LlamaCppTranslator("rieng.gguf")._load_model()
    assert loaded == [str(model)]
    with pytest.raises(FileNotFoundError, match="da_xoa.gguf"):
        LlamaCppTranslator("da_xoa.gguf")._load_model()


def test_new_task_keeps_area_but_not_the_ab_range(tmp_path):
    tasks = TaskListComponent()
    tasks.add_task(str(tmp_path / "a.mp4"))
    tasks.update_task_option(0, TaskOptions.SUB_AREAS, [(0.7, 0.9, 0.1, 0.9)])
    tasks.update_task_option(0, TaskOptions.AB_SECTIONS, [range(5, 20)])
    tasks.add_task(str(tmp_path / "b.mp4"))
    assert tasks.get_task_option(1, TaskOptions.SUB_AREAS) == [(0.7, 0.9, 0.1, 0.9)]
    assert not tasks.get_task_option(1, TaskOptions.AB_SECTIONS)


def test_extractor_keeps_results_and_redoes_the_open_video(monkeypatch, tmp_path):
    a, b = (make_video(tmp_path / f"{n}.mp4", 0.5) for n in "ab")
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
    view = ExtractorInterface()
    view._add_videos([a])
    tasks = view.task_list_component
    tasks.tasks[0].output_path = str(srt)
    tasks.update_task_status(0, TaskStatus.COMPLETED)

    view._add_videos([a, b])
    assert [t.status for t in tasks.tasks] == [TaskStatus.COMPLETED, TaskStatus.PENDING]
    assert view.last_exported_srt_path == str(srt)

    started = []
    monkeypatch.setattr("src.desktop.ui.extractor_interface.FastSrtExtractThread.start",
                        lambda self: started.append(self.video_path))
    view.btn_again.click()
    assert started == [a]
    view._extract_thread = None


def test_cancel_works_after_removing_the_item_between_two_downloads(monkeypatch):
    panel = YtdlpInterface()
    labels = tr["Ytdlp"]
    panel.download_queue = [
        {"status": labels["StatusQueueDownloading"], "title": "a", "url": "x", "format_desc": "", "save_dir": "",
         "progress": 0, "thumbnail_bytes": None} for _ in range(2)]
    panel.download_queue[1]["status"] = labels["StatusQueuePending"]
    monkeypatch.setattr(panel, "update_queue_table", lambda: None)
    monkeypatch.setattr(panel, "add_to_history", lambda *_: None)
    panel.current_queue_index = 0
    panel._set_queue_controls_enabled(False)
    panel.on_queue_finished("a.mp4")
    monkeypatch.setattr(panel.queue_table, "currentRow", lambda: 0)
    panel.remove_selected_queue()
    assert panel.is_busy()
    panel.cancel_download()
    assert not panel.is_busy() and panel.start_queue_btn.isEnabled()
