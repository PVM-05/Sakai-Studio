"""Kiểm thử khung giao diện: thanh bên, chữ trong thẻ cài đặt, nút chính ở cửa sổ nhỏ và nền tối."""
import os
import sys

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    # Chế độ ẩn không tự tìm phông chữ của Windows, thiếu phông thì kích thước chữ đo ra bị sai
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

import torch  # noqa: F401  Phải nạp trước PySide6
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from qfluentwidgets import SettingCard, Theme, isDarkTheme, qconfig, setTheme

from src.desktop.main import MainWindow
from src.desktop.ui.home_interface import HomeInterface
from src.desktop.ui.tools_interface import TOOLS


@pytest.fixture(scope="module")
def window():
    QApplication.instance() or QApplication([])
    patch = pytest.MonkeyPatch()
    recovery = HomeInterface._check_session_recovery
    HomeInterface._check_session_recovery = lambda self: None  # Hộp hỏi khôi phục phiên cũ sẽ chặn kiểm thử
    if QApplication.platformName() == "offscreen" and sys.platform == "win32":
        # Chế độ ẩn không có cửa sổ Windows thật nên không hỏi hệ điều hành được
        from qframelesswindow.utils import win32_utils
        patch.setattr(win32_utils, "isMaximized", lambda handle: False)
    view = MainWindow()
    view.setMicaEffectEnabled(False)  # Nền Mica do Windows vẽ, ảnh chụp cửa sổ chỉ thấy phần trong suốt
    view.showNormal()
    view.resize(960, 600)
    QTest.qWait(200)
    yield view
    setTheme(Theme.AUTO)
    view.close()
    HomeInterface._check_session_recovery = recovery
    patch.undo()


def test_editor_first_and_configuration_is_in_the_settings_menu(window):
    assert window.stackedWidget.currentWidget() is window.toolsInterface
    assert window.toolsInterface.current_tool() == "HomeSubInterface"
    assert window.workspace_bar.scene.property("activeRoute") == "HomeSubInterface"
    window.advanced_settings_action.trigger()
    assert window.stackedWidget.currentWidget() is window.advancedSettingInterface
    assert window.workspace_bar.scene.property("activeRoute") == window.advancedSettingInterface.objectName()


def test_tools_share_a_single_editor_return_button(window):
    bar = window.workspace_bar
    assert set(window.tool_actions) == set(window.workspace_routes) - {"HomeSubInterface"}
    for index, (key, _name, _icon) in enumerate(TOOLS):
        if key == "HomeSubInterface":
            continue
        window.tool_actions[key].trigger()
        assert window.stackedWidget.currentWidget() is window.toolsInterface
        assert window.toolsInterface.stacked_widget.currentIndex() == index
        assert bar.scene.property("activeRoute") == key
        assert not bar.scene.property("editing")
        QTest.mouseClick(bar, Qt.LeftButton)
        assert bar.scene.property("editing")
        assert window.toolsInterface.current_tool() == "HomeSubInterface"


def test_workspace_shortcuts_select_the_corresponding_tool(window):
    bar = window.workspace_bar
    window.activateWindow()
    QTest.qWait(80)
    for number, route in enumerate(window.workspace_routes, 1):
        QTest.keyClick(window, getattr(Qt, f"Key_{number}"), Qt.ControlModifier)
        QTest.qWait(230)
        assert bar.scene.property("activeRoute") == route
        assert bar.scene.property("editing") == (route == "HomeSubInterface")


@pytest.mark.parametrize("width", [960, 1080, 1600])
def test_toolbar_fits_between_brand_and_window_controls(window, width):
    window.resize(width, 600)
    QTest.qWait(120)
    bar = window.workspace_bar
    assert bar.isVisible() and bar.visibleRegion().boundingRect() == bar.rect()
    assert bar.mapTo(window, QPoint(bar.width(), 0)).x() <= window.command_button.mapTo(window, QPoint()).x()
    button = window.tool_button
    assert button.isVisible() and button.visibleRegion().boundingRect() == button.rect()
    assert button.mapTo(window, QPoint(button.width(), 0)).x() <= window.command_button.mapTo(window, QPoint()).x()


def test_download_settings_follow_link_analysis(window):
    window.open_tool(0)
    page = window.ytdlpInterface
    page.url_input.setText("https://example.test/source")
    assert page.download_settings.isHidden() and page.download_btn.isHidden()
    page.on_analysis_success({
        "title": "Mẫu kiểm thử", "duration": 60,
        "formats": [{"format_id": "test", "ext": "mp4", "width": 1280, "height": 720,
                     "vcodec": "avc1", "acodec": "aac"}],
    })
    assert page.download_settings.isVisible() and page.download_btn.isVisible()
    page.url_input.setText("https://example.test/another")
    assert page.download_settings.isHidden() and page.download_btn.isHidden()


@pytest.mark.parametrize("name", ["mmoSettingInterface", "advancedSettingInterface"])
@pytest.mark.parametrize("width", [960, 1400])
def test_setting_cards_show_all_text(window, name, width):
    page = getattr(window, name)
    window.switchTo(page)
    window.resize(width, 700)
    QTest.qWait(400)
    seen = 0
    for card in page.findChildren(SettingCard):
        if not card.isVisible():
            continue
        seen += 1
        for label in (card.titleLabel, card.contentLabel):
            if label.isVisible() and label.text():
                assert label.geometry().top() >= 0 and label.geometry().bottom() <= card.height(), label.text()
                assert label.height() >= label.heightForWidth(label.width()), label.text()
    assert seen


def test_main_buttons_are_visible_in_smallest_window(window):
    window.resize(960, 600)
    tools = window.toolsInterface
    pages = [(lambda: window.switchTo(window.autoPipelineInterface), window.autoPipelineInterface.btn_run_pipeline),
             (lambda: window.open_tool(1), tools.extractorInterface.btn_extract),
             (lambda: window.open_tool(2), tools.translationInterface.translate_btn),
             (lambda: window.open_tool(3), tools.homeInterface.run_button),
             (lambda: window.switchTo(window.omnivoiceInterface), window.omnivoiceInterface.btn_next_step)]
    for show, button in pages:
        show()
        QTest.qWait(300)
        corner = button.mapTo(window, QPoint(button.width(), button.height()))
        assert button.isVisible() and corner.x() <= window.width() and corner.y() <= window.height(), button.text()
        assert button.height() >= 28, button.text()
        assert button.visibleRegion().boundingRect() == button.rect(), button.text()


def test_every_page_is_dark_in_dark_theme(window):
    setTheme(Theme.DARK)
    for page in (window.autoPipelineInterface, window.toolsInterface, window.omnivoiceInterface,
                 window.mmoSettingInterface, window.advancedSettingInterface):
        window.switchTo(page)
        QTest.qWait(400)
        corner = page.mapTo(window, QPoint(8, page.height() - 8))
        assert window.grab().toImage().pixelColor(corner * window.devicePixelRatioF()).lightness() < 90, page.objectName()


def test_appearance_menu_changes_active_theme(window):
    original = qconfig.themeMode.value
    try:
        for mode in (Theme.LIGHT, Theme.DARK):
            window.theme_actions[mode].trigger()
            assert window.theme_actions[mode].isChecked()
            assert qconfig.themeMode.value == mode
            assert isDarkTheme() == (mode == Theme.DARK)
    finally:
        setTheme(original, save=True)


def test_home_only_offers_one_visible_import_action(window, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    calls = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: (calls.append(True) or [], ""))
    window.open_tool(3)
    home = window.homeInterface
    library = home.task_list_component.library
    window.resize(1600, 900)
    QTest.qWait(300)
    assert library.isVisible() and not home.file_button.isVisible()
    QTest.mouseClick(home.video_display, Qt.LeftButton)
    QTest.mouseClick(home.timeline.empty_tracks, Qt.LeftButton)
    QTest.mouseClick(home.shelf, Qt.LeftButton)
    assert not calls
    QTest.mouseClick(library, Qt.LeftButton)
    assert len(calls) == 1
    window.activateWindow()
    library.setFocus()
    QTest.keyClick(library, Qt.Key_O, Qt.ControlModifier)
    assert len(calls) == 2
    window.resize(960, 600)
    QTest.qWait(180)
    assert not library.isVisible() and home.file_button.isVisible()
    home.btn_media.click()
    assert library.isVisible() and not home.file_button.isVisible()
    home.btn_media.click()
    assert home.file_button.isVisible()


def test_clicking_empty_stage_asks_for_a_video(window):
    stage = window.toolsInterface.extractorInterface.video_display_component
    asked = []
    stage.open_requested.disconnect()
    stage.open_requested.connect(lambda: asked.append(True))
    window.open_tool(1)
    QTest.mouseClick(stage.video_display, Qt.LeftButton)
    assert asked


def test_unassigned_lines_do_not_fill_the_casting_progress():
    from src.ai_engines.translator import SubtitleBlock
    from src.desktop.ui.omnivoice_interface import CastingProgressBarWidget

    lines = [SubtitleBlock(i, "00:00:01,000", "00:00:02,000", "Câu thoại") for i in range(4)]
    lines[0].speaker = "Người nói 1"
    lines[0].confidence_level = "high"
    bar = CastingProgressBarWidget()
    bar.update_progress(lines)
    assert (bar.ratio_high, bar.ratio_unassigned) == (0.25, 0.75)
    assert "3 câu chưa xác định" in bar.lbl_details.text()
    bar.close()


def test_rare_actions_live_in_menus_and_still_work(window):
    window.open_tool(3)
    home = window.toolsInterface.homeInterface
    settings = home.setting_interface
    assert settings.brush_mode_btn.isHidden() and home.btn_save_config.isHidden()
    texts = [action.text() for action in settings.more_tools.build_menu().actions()]
    assert texts == [button.text() for button in settings.more_tools.sources]
    log = next(a for a in home.more_button.build_menu().actions() if a.text() == "Xem nhật ký")
    log.trigger()
    assert not home.log_panel.isHidden()
    next(a for a in home.more_button.build_menu().actions() if a.text() == "Thu gọn nhật ký").trigger()
    assert home.log_panel.isHidden()


def test_fine_tuning_starts_closed_and_fits_when_open(window):
    window.resize(960, 600)
    window.open_tool(3)
    home = window.toolsInterface.homeInterface
    fold = home.setting_interface.fine_tuning
    assert not home.setting_interface.inpaint_combo.isVisible()
    fold.button.click()
    QTest.qWait(200)
    assert home.setting_interface.inpaint_combo.isVisible()
    assert home.settings_container.minimumSizeHint().width() <= home.settings_scroll.viewport().width()
    fold.button.click()


def test_dubbing_options_appear_only_when_usable(window):
    page = window.mmoSettingInterface
    window.switchTo(page)
    page.enableTTSCard.setChecked(False)
    assert page.ttsModeCard.isHidden() and page.cloneGroup.isHidden() and page.advancedTTSGroup.isHidden()
    page.enableTTSCard.setChecked(True)
    assert not page.ttsModeCard.isHidden() and not page.previewCard.isHidden()
    assert page.advancedTTSGroup.isHidden()
    page.advancedCard.button.click()
    assert not page.advancedTTSGroup.isHidden()
    page.advancedCard.button.click()
    page.enableTTSCard.setChecked(False)


@pytest.mark.parametrize("width,height", [(960, 600), (1600, 900)])
def test_return_from_settings_and_search_unaccented(window, width, height):
    window.resize(width, height)
    window.open_tool(2)
    window.advanced_settings_action.trigger()
    page = window.advancedSettingInterface
    QTest.qWait(220)
    page.search_edit.setText("ngon ngu")
    assert not page.no_results.isVisible()
    assert any("Ngôn ngữ" in card.titleLabel.text() and card.isVisible()
               for card in page.findChildren(SettingCard))
    page.search_edit.setText("zzzxyznomatch")
    assert page.no_results.isVisible() and not page.stackedWidget.isVisible()
    page.search_edit.clear()
    assert page.stackedWidget.isVisible()
    window.switchTo(window.mmoSettingInterface)
    QTest.qWait(220)
    window.mmoSettingInterface.title.actions.itemAt(0).widget().click()
    assert window.workspace_bar.scene.property("activeRoute") == "TranslationSubInterface"


def test_shortcuts_use_only_the_active_workspace(window, monkeypatch):
    calls = []
    window.open_tool(2)
    page = window.translationInterface
    # Chặn hộp chọn tệp thật khi nhấn phím tắt.
    from src.core.tools.folder_memory import FolderMemoryDialog
    monkeypatch.setattr(FolderMemoryDialog, "getOpenFileName", lambda *a, **kw: (calls.append("sub") or "", ""))
    QTest.qWait(280)
    window.activateWindow()
    page.file_button.setFocus()
    QTest.keyClick(page.file_button, Qt.Key_O, Qt.ControlModifier)
    assert calls == ["sub"]


@pytest.mark.parametrize("size", [(960, 600), (1600, 900)])
def test_commands_scoped_search_and_keyboard(window, size):
    window.resize(*size)
    window.open_tool(3)
    QTest.qWait(260)
    window.command_button.click()
    QTest.qWait(80)
    palette = window.command_palette
    assert palette.isVisible() and palette.width() < window.width()
    palette.search.setText("khongkhop123")
    assert not palette.matches
    palette.search.setText("dich phu de")
    assert palette.matches
    QTest.keyClick(palette.search, Qt.Key_Return)
    QTest.qWait(280)
    assert window.workspace_bar.scene.property("activeRoute") == "TranslationSubInterface"
    window.command_button.click()
    palette = window.command_palette
    palette.search.setText("mo phu de")
    assert len(palette.matches) == 1
    QTest.keyClick(palette.search, Qt.Key_Escape)
    assert not palette.isVisible()


def test_dubbing_invalid_or_busy_import_keeps_edits(window, tmp_path, monkeypatch):
    from src.desktop.ui import omnivoice_interface as voice_module
    voice = window.omnivoiceInterface
    window.switchTo(voice)
    monkeypatch.setattr(voice_module.InfoBar, "error", lambda *args, **kwargs: None)
    monkeypatch.setattr(voice_module.InfoBar, "warning", lambda *args, **kwargs: None)
    valid = tmp_path / "correct.srt"
    valid.write_text("1\n00:00:01,000 --> 00:00:02,000\nTrời nắng", encoding="utf16")
    bad = tmp_path / "bad.srt"
    bad.write_text("missing time", encoding="utf8")
    assert voice._load_subtitle_file_internal(str(valid))
    assert voice.subtitle_blocks[0].text == "Trời nắng"
    voice.subtitle_blocks[0].translated_text = "Sunny"
    voice.load_subtitle_and_video(srt_path=str(bad))
    assert voice.current_subtitle_path == str(valid)
    assert voice.subtitle_blocks[0].translated_text == "Sunny"
    voice._set_task_running_state(True)
    try:
        assert not voice.acceptDrops()
        window.open_in_omnivoice(blocks=[])
        assert voice.subtitle_blocks[0].translated_text == "Sunny"
    finally:
        voice._set_task_running_state(False)
    assert voice.acceptDrops()
