"""A finished queue must not claim that failed or absent downloads succeeded."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # Load native libraries before Qt on Windows.
import pytest
from PySide6.QtWidgets import QApplication

from src.desktop.ui import ytdlp_interface as downloader


@pytest.fixture
def panel(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(downloader, "load_settings", lambda: {})
    monkeypatch.setattr(downloader, "save_settings", lambda settings: None)
    widget = downloader.YtdlpInterface()
    try:
        yield widget
    finally:
        widget.close()
        widget.deleteLater()


def test_empty_queue_does_not_report_success(panel):
    panel.start_queue_download()
    assert panel.status_label.text() != downloader.tr["Ytdlp"]["StatusSuccess"]
    assert panel.progress_bar.value() == 0
    assert panel.start_queue_btn.isEnabled()


@pytest.mark.parametrize("successes", [0, 1])
def test_queue_reports_failures_for_current_run(panel, monkeypatch, tmp_path, successes):
    labels = downloader.tr["Ytdlp"]
    item = dict(title="clip", format_desc="mp4", save_dir=str(tmp_path),
                status=labels["StatusQueuePending"], progress=0, thumbnail_bytes=None,
                url="https://example.org/clip", format_opt="best", selected_format_id=None,
                selected_format_type=None, cookie_file=None, preferred_container="mp4")
    panel.download_queue = [dict(item, status=labels["StatusQueueFailed"])]
    panel.download_queue.extend(item.copy() for _ in range(successes + 1))
    # Drive the real queue slots synchronously without network or timer delays.
    monkeypatch.setattr(downloader.YtdlpWorker, "start", lambda self: None)
    monkeypatch.setattr(downloader.QtCore.QTimer, "singleShot", lambda ms, callback: callback())
    monkeypatch.setattr(panel, "add_to_history", lambda *args: None)
    panel.start_queue_download()
    panel.on_queue_error("network unavailable")
    if successes:
        panel.on_queue_finished(str(tmp_path / "clip.mp4"))
    summary = panel.status_label.text()
    assert labels["StatusSuccess"] not in summary
    assert f'{labels["StatusQueueFailed"]}: 1' in summary
    assert f'{labels["StatusQueueSuccess"]}: {successes}' in summary
    assert panel.progress_bar.value() == (50 if successes else 0)
    assert panel.start_queue_btn.isEnabled()

    # A later successful run must not inherit the previous failures.
    panel.download_queue.append(item.copy())
    panel.start_queue_download()
    panel.on_queue_finished(str(tmp_path / "next.mp4"))
    assert panel.status_label.text() == labels["StatusSuccess"]
    assert panel.progress_bar.value() == 100


def test_cancel_between_downloads_ignores_old_callback(panel, monkeypatch, tmp_path):
    labels = downloader.tr["Ytdlp"]
    pending = dict(title="clip", format_desc="mp4", save_dir=str(tmp_path),
                   status=labels["StatusQueuePending"], progress=0, thumbnail_bytes=None,
                   url="https://example.org/clip", format_opt="best", selected_format_id=None,
                   selected_format_type=None, cookie_file=None, preferred_container="mp4")
    panel.download_queue = [pending.copy() for _ in range(3)]
    starts, callbacks = [], []
    monkeypatch.setattr(downloader.YtdlpWorker, "start", lambda worker: starts.append(worker))
    monkeypatch.setattr(downloader.QtCore.QTimer, "singleShot", lambda ms, cb: callbacks.append(cb))
    monkeypatch.setattr(panel, "add_to_history", lambda *args: None)
    panel.start_queue_download()
    panel.on_queue_finished("one.mp4")
    panel.cancel_download()
    panel.start_queue_download()
    callbacks[0]()
    assert len(starts) == 2
    assert panel.current_queue_index == 1
    assert panel.download_queue[2]["status"] == labels["StatusQueuePending"]


def test_full_disk_stops_queue_and_allows_retry(panel, monkeypatch, tmp_path):
    labels = downloader.tr["Ytdlp"]
    panel.download_queue = [dict(title="clip", format_desc="mp4", save_dir=str(tmp_path),
                                 status=labels["StatusQueuePending"], progress=0)]
    monkeypatch.setattr(panel, "check_disk_space", lambda *a: (False, 1, 100))
    monkeypatch.setattr(downloader.InfoBar, "error", lambda **kw: None)
    panel.start_queue_download()
    assert panel.current_queue_index == -1
    assert panel.download_queue[0]["status"] == labels["StatusQueuePending"]
    assert "dung lượng" in panel.status_label.text().lower()
    assert panel.start_queue_btn.isEnabled()


def test_requeue_resets_only_failed_and_cancelled_items(panel):
    labels = downloader.tr["Ytdlp"]
    statuses = ["StatusQueueSuccess", "StatusQueueFailed", "StatusCancelled", "StatusQueuePending"]
    panel.download_queue = [
        dict(title=key, format_desc="mp4", save_dir="clips", status=labels[key], progress=value)
        for key, value in zip(statuses, [100, 20, 40, 0])
    ]
    panel.update_queue_table()
    assert not panel.retry_queue_btn.isHidden()
    panel.retry_queue_btn.click()
    assert [item["status"] for item in panel.download_queue] == [
        labels["StatusQueueSuccess"], *([labels["StatusQueuePending"]] * 3)
    ]
    assert [item["progress"] for item in panel.download_queue] == [100, 0, 0, 0]
    assert panel.retry_queue_btn.isHidden()
    assert panel.worker is None
