import os
from unittest.mock import Mock

os.environ["SAKAI_TESTING"] = "1"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401
import pytest
from PySide6.QtWidgets import QApplication

from src.desktop.ui import translation_interface as translation


@pytest.fixture
def editor(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("SAKAI_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(translation, "CONFIG_API_FILE", tmp_path / "config.json")
    monkeypatch.setattr(translation, "InfoBar", Mock())
    widget = translation.TranslationInterface()
    try:
        first = tmp_path / "first.srt"
        first.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello", encoding="utf-8")
        widget.load_subtitle_file(str(first))
        widget.table.item(0, 3).setText("Xin chào")
        widget.search_edit.setText("không khớp")
        assert widget.table.isRowHidden(0)
        widget.progress_bar.setValue(100)
        translation.InfoBar.reset_mock()
        yield widget
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("content", ["", "Không có mốc thời gian"])
def test_invalid_file_preserves_edits_and_filter(editor, tmp_path, content):
    invalid = tmp_path / "invalid.srt"
    invalid.write_text(content, encoding="utf-8")
    editor.load_subtitle_file(str(invalid))
    assert editor.current_srt_path == str(tmp_path / "first.srt")
    assert editor.subtitle_blocks[0].translated_text == "Xin chào"
    assert editor.table.item(0, 3).text() == "Xin chào"
    assert editor.search_edit.text() == "không khớp"
    assert editor.progress_bar.value() == 100
    translation.InfoBar.warning.assert_called_once()
    translation.InfoBar.success.assert_not_called()


def test_valid_replacement_resets_filter_and_progress(editor, tmp_path):
    second = tmp_path / "second.srt"
    second.write_text("1\n00:00:00,000 --> 00:00:01,000\nBye", encoding="utf-8")
    editor.load_subtitle_file(str(second))
    assert editor.search_edit.text() == ""
    assert not editor.table.isRowHidden(0)
    assert editor.table.item(0, 2).text() == "Bye"
    assert editor.progress_bar.value() == 0
    assert editor.status_label.text() == "Sẵn sàng."
    translation.InfoBar.success.assert_not_called()


def test_busy_translation_rejects_file_switch_even_from_other_tab(editor, tmp_path):
    second = tmp_path / "second.srt"
    second.write_text("1\n00:00:00,000 --> 00:00:01,000\nBye", encoding="utf8")
    editor._is_translating = True
    editor.load_subtitle_file(str(second))
    assert editor.subtitle_blocks[0].translated_text == "Xin chào"
    assert editor.search_edit.text() == "không khớp"
    translation.InfoBar.warning.assert_called_once()


def test_source_video_travels_to_dubbing_and_detaches_on_manual_load(editor, tmp_path, monkeypatch):
    from src.desktop.ui.tools_interface import ToolsInterface
    from src.desktop.ui.extractor_interface import ExtractorInterface
    from types import SimpleNamespace
    video = tmp_path / "source.avi"
    video.touch()
    subtitle = editor.current_srt_path
    tools = SimpleNamespace(translationInterface=editor, switch_to_sub_tab=Mock())
    tools.open_srt_in_translator = ToolsInterface.open_srt_in_translator.__get__(tools)
    window = SimpleNamespace(toolsInterface=tools, switchTo=Mock(), open_in_omnivoice=Mock())
    source = SimpleNamespace(window=lambda: window, video_path=str(video), last_exported_srt_path=subtitle)
    ExtractorInterface._jump_to_translate(source)
    monkeypatch.setattr(editor, "window", lambda: window)
    editor.table.item(0, 3).setText("Bản sửa")
    editor._send_to_omnivoice()
    sent = window.open_in_omnivoice.call_args.kwargs
    assert sent["video_path"] == str(video)
    assert sent["blocks"][0].translated_text == "Bản sửa"
    editor.load_subtitle_file(subtitle)
    assert editor.current_video_path is None


def test_resume_keeps_edits_and_blocks_export_while_running(editor, monkeypatch):
    from types import SimpleNamespace
    editor.engine_combo.setCurrentIndex(0)
    editor.subtitle_blocks.append(translation.SubtitleBlock(index=2, text="Thanks"))
    editor._populate_table(editor.subtitle_blocks)
    batches = []

    def translate(blocks, **kwargs):
        batches.append([b.text for b in blocks])
        assert not editor.export_srt_button.isEnabled()
        assert not editor.send_to_tts_button.isEnabled()
        for b in blocks:
            b.translated_text = "Cảm ơn"

    monkeypatch.setattr(translation, "SubtitleTranslator", lambda **kw: SimpleNamespace(
        translator=SimpleNamespace(translate_blocks=translate)))
    monkeypatch.setattr(translation, "threading", SimpleNamespace(
        Thread=lambda target, daemon: SimpleNamespace(start=target)))
    editor._start_translation()
    assert batches == [["Thanks"]]
    assert editor.subtitle_blocks[0].translated_text == "Xin chào"
    assert editor.table.item(1, 3).text() == "Cảm ơn"
    assert editor.export_srt_button.isEnabled()
    assert editor.send_to_tts_button.isEnabled()
    editor.keep_existing.setChecked(False)
    editor._start_translation()
    assert batches[-1] == ["Hello", "Thanks"]


def test_filter_tracks_live_and_manual_changes(editor):
    editor.search_edit.setText("cảm ơn")
    assert editor.table.isRowHidden(0)
    editor.subtitle_blocks[0].translated_text = "Cảm ơn"
    editor._update_table_live()
    assert not editor.table.isRowHidden(0)
    editor.table.item(0, 3).setText("Khác")
    assert editor.table.isRowHidden(0)
    editor.search_edit.clear()
    editor.only_missing.setChecked(True)
    assert editor.table.isRowHidden(0)
    editor.table.item(0, 3).setText("  ")
    assert not editor.table.isRowHidden(0)


def test_stop_cannot_be_overridden_by_late_progress(editor):
    editor._is_translating = True
    editor._is_paused = True
    editor._stop_translation()
    editor._update_progress(0.0, "Tiến độ muộn")
    assert "đang dừng" in editor.status_label.text().lower()
    assert editor.progress_bar.value() == 100
    assert not editor.pause_btn.isEnabled() and not editor.stop_btn.isEnabled()
    editor._on_translation_finished(True, "Đã dừng dịch thuật theo yêu cầu!")
    assert editor.pause_btn.isEnabled() and editor.stop_btn.isEnabled()


def test_read_utf16_subtitle_without_losing_accents(editor, tmp_path):
    path = tmp_path / "utf16.srt"
    path.write_text("1\n00:00:00,000 --> 00:00:01,000\nChào buổi sáng", encoding="utf-16")
    editor.load_subtitle_file(str(path))
    assert editor.table.item(0, 2).text() == "Chào buổi sáng"


@pytest.mark.parametrize("bilingual", [False, True])
def test_filtered_save_includes_hidden_edits_and_untranslated_rows(editor, tmp_path, monkeypatch, bilingual):
    destination = tmp_path / "output.srt"
    editor.subtitle_blocks.append(translation.SubtitleBlock(index=2, text="Thanks"))
    editor._populate_table(editor.subtitle_blocks)
    editor.search_edit.clear()
    editor.only_missing.setChecked(True)
    assert editor.table.isRowHidden(0)
    monkeypatch.setattr(translation.FolderMemoryDialog, "getSaveFileName", Mock(return_value=(str(destination), "")))
    editor._save_subtitles(bilingual)
    content = destination.read_text(encoding="utf-8")
    assert "Xin chào" in content and "Thanks" in content
    assert ("Hello" in content) == bilingual


def test_error_keeps_completed_rows_and_restores_controls(editor):
    editor._is_translating = True
    editor.keep_existing.setChecked(False)
    editor._sync_actions()
    editor.subtitle_blocks[0].translated_text = "Kết quả mới"
    editor._on_translation_finished(False, "offline")
    assert editor.table.item(0, 3).text() == "Kết quả mới"
    assert editor.keep_existing.isChecked()
    assert editor.file_button.isEnabled() and editor.acceptDrops()
    translation.InfoBar.error.assert_called_once()


def test_source_caption_and_busy_toolbar(editor):
    assert "first.srt" in editor.source_label.text()
    from PySide6.QtQuick import QQuickItem
    assert editor.table.scene.findChild(QQuickItem, "captionHeader") is not None
    editor._is_translating = True
    editor._sync_actions()
    assert editor.export_srt_button.isHidden()
    assert editor.export_menu.isHidden()
    editor._on_translation_finished(True, "")
    assert not editor.export_srt_button.isHidden()
    assert not editor.export_menu.isHidden()
    assert editor.send_to_tts_button.isHidden()
    menu = editor.export_menu.build_menu()
    actions = menu.actions()
    assert [(action.text(), action.isEnabled()) for action in actions] == [
        (editor.export_bilingual_srt_button.text(), True),
        (editor.send_to_tts_button.text(), True),
    ]


def test_filtered_navigation_and_empty_recovery(editor):
    editor.subtitle_blocks.extend([translation.SubtitleBlock(index=2, text="Other"),
                                   translation.SubtitleBlock(index=3, text="Hello again")])
    editor._populate_table(editor.subtitle_blocks)
    assert not editor.no_match.isHidden()
    editor.search_edit.setText("hello")
    editor.table.select(0)
    editor.search_edit.returnPressed.emit()
    assert editor.table.currentRow() == 2
    editor._next_result(-1)
    assert editor.table.currentRow() == 0
    editor.only_missing.setChecked(True)
    editor.table.item(2, 3).setText("Xin chào lần nữa")
    assert editor.result_count.text() == "Hiện 0/3 · Còn 1 câu trống"
    assert not editor.no_match.isHidden() and editor.table.isHidden()
    editor._clear_filters()
    assert editor.result_count.text() == "Hiện 3/3 · Còn 1 câu trống"
    assert editor.no_match.isHidden() and not editor.table.isHidden()


def test_edit_updates_one_row_and_handles_last_blank(editor, monkeypatch):
    editor.search_edit.clear()
    editor.table.item(0, 3).setText(" ")
    editor.only_missing.setChecked(True)
    monkeypatch.setattr(editor, "_filter_table", Mock(side_effect=AssertionError("full rescan")))
    editor.table.item(0, 3).setText("Đã xong")
    assert editor.filter_hint.text() == "Đã dịch hết các câu."
    assert editor.result_count.text() == "Hiện 0/1 · Còn 0 câu trống"
    editor._filter_table.assert_not_called()


def test_draft_restores_exact_source_and_survives_fast_switch(editor, tmp_path):
    first = editor.current_srt_path
    alternate = tmp_path / "other.srt"
    alternate.write_bytes((tmp_path / "first.srt").read_bytes())
    editor.load_subtitle_file(str(alternate))
    assert editor.restore_draft.isHidden()
    editor.load_subtitle_file(first)
    assert not editor.restore_draft.isHidden()
    editor.restore_draft.click()
    assert editor.subtitle_blocks[0].translated_text == "Xin chào"
    assert editor.table.item(0, 3).text() == "Xin chào"
    assert editor._missing_count == 0 and not editor._draft_dirty
    (tmp_path / "first.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nChanged", encoding="utf8")
    editor.load_subtitle_file(first)
    assert editor.restore_draft.isHidden()
    assert not editor.subtitle_blocks[0].translated_text


def test_damaged_draft_does_not_change_source(editor):
    assert editor.flush_draft()
    editor._draft_path.write_text('[42]', encoding="utf8")
    editor.load_subtitle_file(editor.current_srt_path)
    editor.restore_draft.click()
    assert not editor.subtitle_blocks[0].translated_text
    translation.InfoBar.warning.assert_called_once()


def test_draft_failure_can_cancel_file_switch(editor, tmp_path):
    other = tmp_path / "other.srt"
    other.write_bytes((tmp_path / "first.srt").read_bytes())
    good_path = editor._draft_path
    editor._draft_path = other / "unwritable.json"
    editor.load_subtitle_file(str(other))
    assert editor.subtitle_blocks[0].translated_text == "Xin chào" and editor._draft_dirty
    assert editor.current_srt_path != str(other)
    editor._draft_path = good_path
    assert editor.flush_draft()


def test_review_steps_out_of_filters_and_preserves_text(editor):
    editor.subtitle_blocks.extend([
        translation.SubtitleBlock(index=2, text="The weather is nice today.", translated_text="Bản weather is nice today."),
        translation.SubtitleBlock(index=3, text="Platform 10", translated_text="Sân ga 5"),
    ])
    editor._populate_table(editor.subtitle_blocks)
    assert set(editor._review_rows) == {1, 2}
    editor.only_missing.setChecked(True)
    editor.review_btn.click()
    assert editor.table.currentRow() == 1 and not editor.only_missing.isChecked()
    assert not editor.search_edit.text()
    assert "weather" in editor.subtitle_blocks[1].translated_text
    editor.table.item(1, 3).setText("Hôm nay thời tiết đẹp.")
    editor.review_btn.click()
    assert editor.table.currentRow() == 2
    editor.table.item(2, 3).setText("Sân ga 10")
    assert not editor._review_rows and editor.review_btn.isHidden()

def test_edit_caption_directly_in_qml(editor):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    editor.search_edit.clear()
    editor.table.item(0, 3).setText("")
    editor.only_missing.setChecked(True)
    editor.resize(960, 600)
    editor.show()
    editor.activateWindow()
    QTest.qWait(120)
    table = editor.table
    assert table.model.rowCount() == 1
    point = table.rect().topLeft()
    point.setX(round(table.width() * 0.78))
    point.setY(48)
    QTest.mouseClick(table, Qt.LeftButton, pos=point)
    QTest.keyClick(table, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClicks(table, "Xin chao!")
    assert editor.subtitle_blocks[0].translated_text == "Xin chao!"
    assert table.item(0, 3).text() == "Xin chao!"
    assert table.model.rowCount() == 1
    editor.search_edit.setFocus()
    QTest.qWait(60)
    assert table.model.rowCount() == 0
