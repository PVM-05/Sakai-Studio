"""Kiểm thử khung giao diện: thanh bên, chữ trong thẻ cài đặt, nút chính ở cửa sổ nhỏ và nền tối."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from qfluentwidgets import SettingCard, Theme, setTheme

from src.desktop.main import MainWindow
from src.desktop.ui.tools_interface import TOOLS


@pytest.fixture(scope="module")
def window():
    QApplication.instance() or QApplication([])
    view = MainWindow()
    view.showNormal()
    view.resize(960, 600)
    QTest.qWait(200)
    yield view
    setTheme(Theme.AUTO)
    view.close()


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
