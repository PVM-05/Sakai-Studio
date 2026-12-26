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
from qfluentwidgets import SettingCard, Theme, setTheme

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


def test_quick_switch_keyboard_and_empty_result(window):
    window.switchTo(window.autoPipelineInterface)
    window._show_switcher()
    QTest.qWait(50)
    dialog = window.quick_switch
    dialog.query.setText("khong co ket qua")
    assert dialog.results.count() == 0
    QTest.keyClick(dialog.query, Qt.Key_Return)
    assert dialog.isVisible()
    dialog.query.setText("dich phu de")
    assert dialog.results.count() == 1
    QTest.keyClick(dialog.query, Qt.Key_Return)
    assert not dialog.isVisible()
    assert window.stackedWidget.currentWidget() is window.toolsInterface
    assert window.toolsInterface.current_tool() == TOOLS[2][0]


def test_settings_search_and_reset(window):
    page = window.advancedSettingInterface
    window.switchTo(page)
    page.search_edit.setText("zzzzzzzzzzzzz")
    assert "Không tìm thấy" in page.search_feedback.text()
    page.search_edit.setText("ngon ngu")
    assert "Tìm thấy" in page.search_feedback.text()
    page.search_edit.clear()
    assert page.search_feedback.text() == page.search_hint


def test_each_tool_opens_from_sidebar_and_stays_marked(window):
    nav = window.navigationInterface
    for index, (key, _name, _icon) in enumerate(TOOLS):
        nav.widget(key).clicked.emit(True)
        assert window.stackedWidget.currentWidget() is window.toolsInterface
        assert window.toolsInterface.stacked_widget.currentIndex() == index
        assert nav.panel.currentItem() is nav.widget(key)
    window.switchTo(window.omnivoiceInterface)
    window.open_tool(1)
    assert nav.panel.currentItem() is nav.widget("ExtractorSubInterface")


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


def test_workspace_and_timeline(window):
    from src.desktop.ui.component.editor_timeline import timecode
    assert timecode(1, 30) == "00:00"
    assert timecode(108001, 30) == "1:00:00"
    page = window.autoPipelineInterface
    window.switchTo(page)
    window.resize(1500, 850)
    QTest.qWait(250)
    assert page.media_panel.isVisible()
    assert page.timeline.slider is page.video_display.video_slider
    page.focus_preview.click()
    assert not page.media_panel.isVisible() and not page.inspector.isVisible()
    assert page.timeline.isVisible() and page.video_display.isVisible()
    page.focus_preview.click()
    window.resize(960, 600)
    QTest.qWait(250)
    assert not page.media_panel.isVisible() and page.inspector.isVisible()
    assert page.timeline.slider.height() == 46


def test_promote_keeps_other_sources_in_order(window, monkeypatch):
    page = window.autoPipelineInterface
    original = page.video_queue
    try:
        page.video_queue = ["a.mp4", "b.mp4", "c.mp4"]
        result = []
        monkeypatch.setattr(page, "_set_video_queue", result.extend)
        monkeypatch.setattr(page.sources, "currentRow", lambda: 2)
        page._promote_source()
        assert result == ["c.mp4", "a.mp4", "b.mp4"]
    finally:
        page.video_queue = original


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
