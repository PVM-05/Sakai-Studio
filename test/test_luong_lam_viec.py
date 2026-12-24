"""Kiểm thử luồng làm việc giữa các màn hình: làm tiếp, quay lại, báo việc đang chạy và hỏi trước khi mất dữ liệu."""
import os
import sys

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.desktop.main import MainWindow
from src.desktop.ui.component import workflow
from src.desktop.ui.home_interface import HomeInterface

SRT = "1\n00:00:00,500 --> 00:00:02,000\n你好\n\n2\n00:00:02,500 --> 00:00:04,000\n学习\n"


@pytest.fixture
def window(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(HomeInterface, "_check_session_recovery", lambda self: None)
    if QApplication.platformName() == "offscreen" and sys.platform == "win32":
        from qframelesswindow.utils import win32_utils
        monkeypatch.setattr(win32_utils, "isMaximized", lambda handle: False)
    view = MainWindow()
    view.showNormal()
    view.resize(1180, 780)
    QTest.qWait(100)
    yield view
    view.close()


@pytest.fixture
def clips(tmp_path):
    paths = []
    for name in ("a", "b", "c"):
        path = str(tmp_path / f"{name}.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
        for _ in range(5):
            writer.write(np.zeros((64, 96, 3), np.uint8))
        writer.release()
        paths.append(path)
    return paths


@pytest.fixture
def srt(tmp_path):
    path = tmp_path / "a.srt"
    path.write_text(SRT, encoding="utf-8")
    return str(path)


def test_next_button_offers_only_screens_that_accept_the_file(window, clips, srt, tmp_path):
    button = window.toolsInterface.removal.next_button
    button.set_result(clips[0])
    assert [name for _, name, _, _ in button.targets()] == ["Tự động", "Trích xuất phụ đề", "Lồng tiếng"]
    button.set_result(srt)
    assert [name for _, name, _, _ in button.targets()] == ["Dịch phụ đề"]
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"x")
    for path in (str(audio), str(tmp_path / "missing.mp4"), "", None):
        button.set_result(path)
        assert button.isHidden() and not button.targets()


def test_menu_opens_file_in_chosen_screen(window, clips):
    button = window.ytdlpInterface.next_btn
    button.set_result(clips[0])
    actions = {action.text(): action for action in button.build_menu().actions()}
    actions["Trích xuất phụ đề"].trigger()
    assert window._current_page() == "ExtractorSubInterface"
    assert os.path.samefile(window.extractorInterface.video_path, clips[0])
    actions["Xóa phụ đề"].trigger()
    assert os.path.samefile(window.homeInterface.current_video_path, clips[0])
    actions["Tự động"].trigger()
    assert window.autoPipelineInterface.video_queue == [clips[0]]


def test_dubbing_keeps_subtitle_when_only_video_arrives(window, clips, srt):
    dub = window.omnivoiceInterface
    window.open_in_omnivoice(srt_path=srt)
    window.continue_with(workflow.DUB, clips[1])
    assert len(dub.subtitle_blocks) == 2 and dub.current_video_path == clips[1]


def test_replacing_casted_subtitle_asks_first(window, srt, monkeypatch):
    dub = window.omnivoiceInterface
    window.open_in_omnivoice(srt_path=srt)
    dub.subtitle_blocks[0].speaker = "Người nói 1"
    monkeypatch.setattr(workflow, "ask", lambda *args, **kwargs: False)
    window.open_in_omnivoice(srt_path=srt)
    assert dub.subtitle_blocks[0].speaker == "Người nói 1"


def test_busy_screen_refuses_new_file(window, clips, monkeypatch):
    monkeypatch.setattr(window.extractorInterface, "is_busy", lambda: True)
    before = window._current_page()
    window.continue_with(workflow.EXTRACT, clips[0])
    assert window._current_page() == before and not window.extractorInterface.task_list_component.tasks


def test_auto_adds_to_queue_then_starts_new_one_after_finish(window, clips):
    auto = window.autoPipelineInterface
    auto.add_videos(clips[:1])
    auto.add_videos(clips[:2])
    assert auto.video_queue == clips[:2] and "2 video" in auto.btn_view_queue.text()
    auto._on_finished(True, clips[1], "Xong")
    assert auto.btn_open_result.path == auto.btn_next.path == clips[1]
    assert not auto.btn_open_result.isHidden() and auto.btn_run_pipeline.text() == "Chạy lại"
    auto.add_videos(clips[2:])
    assert auto.video_queue == clips[2:] and auto.btn_open_result.isHidden()
    auto._on_finished(False, "", "Lỗi")
    auto.add_videos(clips[:1])
    assert len(auto.video_queue) == 2


def test_auto_settings_open_with_way_back(window):
    tools = window.toolsInterface
    window.autoPipelineInterface.btn_nav_remover.click()
    assert window._current_page() == "HomeSubInterface" and not tools.return_bar.isHidden()
    assert window.homeInterface.setting_interface.inpaint_combo.isVisible()
    tools.return_btn.click()
    assert window._current_page() == "AutoPipelineInterface"
    window.open_tool(3)
    assert tools.return_bar.isHidden()


def test_auto_summary_follows_erase_model_saved_earlier(window, tmp_path, monkeypatch):
    from src.core.config import config
    from src.desktop.ui import auto_pipeline_interface as auto
    saved = tmp_path / "auto.json"
    saved.write_text('{"inpaint_mode": "opencv"}', encoding="utf-8")
    monkeypatch.setattr(auto, "CONFIG_PIPELINE_FILE", saved)
    old = config.inpaintMode.value
    combo = window.homeInterface.setting_interface.inpaint_combo
    try:
        for index, mode in enumerate(config.inpaintMode.validator.options):
            if "lama" in str(getattr(mode, "value", mode)).lower():
                combo.setCurrentIndex(index)
        assert window.autoPipelineInterface._resolve_synced_inpaint_mode() == "lama"
    finally:
        config.set(config.inpaintMode, old)


def test_extractor_main_button_becomes_translate(window, srt):
    page = window.extractorInterface
    page._set_subtitle(srt)
    assert page.btn_extract.isHidden() and not page.btn_again.isHidden() and not page.btn_jump_translate.isHidden()
    page._set_subtitle(None)
    assert not page.btn_extract.isHidden() and page.btn_again.isHidden() and page.btn_jump_translate.isHidden()


def test_empty_main_buttons_open_file_picker(window, monkeypatch):
    opened = []
    monkeypatch.setattr(window.extractorInterface, "_open_file", lambda: opened.append("extract"))
    monkeypatch.setattr(window.homeInterface, "open_file", lambda: opened.append("remove"))
    window.extractorInterface.btn_extract.click()
    window.homeInterface.run_button.click()
    assert opened == ["extract", "remove"]


def test_translation_moves_to_save_and_protects_unsaved_text(window, srt, monkeypatch, tmp_path):
    page = window.translationInterface
    page.load_subtitle_file(srt)
    assert not page.translate_btn.isHidden() and page.save_primary_btn.isHidden()
    for row in range(2):
        page.table.item(row, 3).setText(f"Câu {row}")
    assert page.translate_btn.isHidden() and not page.save_primary_btn.isHidden()
    assert page.export_srt_button.isHidden() and page.has_unsaved_changes()

    answers = []
    monkeypatch.setattr(workflow, "ask", lambda *args, **kwargs: answers.append(args[1]) or False)
    page.load_subtitle_file(srt)
    assert answers and page.subtitle_blocks[0].translated_text == "Câu 0"
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted() and len(answers) == 2

    from src.desktop.ui import translation_interface as translation
    target = str(tmp_path / "out.srt")
    monkeypatch.setattr(translation.FolderMemoryDialog, "getSaveFileName", lambda *a, **k: (target, ""))
    page.save_primary_btn.click()
    assert os.path.isfile(target) and not page.has_unsaved_changes() and window._confirm_close()


def test_running_work_shows_dot_and_reports_when_done(window, monkeypatch):
    told = []
    monkeypatch.setattr(window, "_tell_finished", lambda key, *_: told.append(key))
    dot = window._dots["TranslationSubInterface"]
    window._check_running_work()
    assert dot.isHidden()
    window.translationInterface._is_translating = True
    window._check_running_work()
    assert not dot.isHidden() and not told
    window.translationInterface._is_translating = False
    window._check_running_work()
    assert dot.isHidden() and told == ["TranslationSubInterface"]


def test_shortcuts_switch_screens_and_never_press_while_running(window, srt, monkeypatch):
    window.activateWindow()
    QTest.keyClick(window, Qt.Key_3, Qt.ControlModifier)
    assert window._current_page() == "ExtractorSubInterface"
    QTest.keyClick(window, Qt.Key_4, Qt.ControlModifier)
    page = window.translationInterface
    page.load_subtitle_file(srt)
    pressed = []
    page.translate_btn.clicked.disconnect()
    page.translate_btn.clicked.connect(lambda: pressed.append(1))
    QTest.keyClick(window, Qt.Key_Return, Qt.ControlModifier)
    assert pressed == [1]
    monkeypatch.setattr(page, "is_busy", lambda: True)
    QTest.keyClick(window, Qt.Key_Return, Qt.ControlModifier)
    assert pressed == [1]


def test_finished_notice_opens_screen_and_goes_away(window):
    from qfluentwidgets import PushButton
    window.switchTo(window.autoPipelineInterface)
    page = window.translationInterface
    for _ in range(2):
        page._is_translating = True
        window._check_running_work()
        page._is_translating = False
        window._check_running_work()
        bar = window._finished_bars["TranslationSubInterface"]
        QTest.qWait(400)  # Chờ thanh báo trượt vào chỗ
        assert bar.geometry().right() <= window.stackedWidget.width()
        next(b for b in bar.findChildren(PushButton) if b.text() == "Mở").click()
        assert window._current_page() == "TranslationSubInterface" and not window._finished_bars
        window.switchTo(window.autoPipelineInterface)
