"""Kiểm thử bố cục thẻ Xóa phụ đề khi đổi cỡ cửa sổ và nút đặt đoạn A-B."""
import os

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  Phải nạp trước PySide6
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.core.config import CONFIG_FILE
from src.desktop.ui.home_interface import HomeInterface
from src.desktop.ui.translation_interface import CONFIG_API_FILE


@pytest.fixture
def home():
    app = QApplication.instance() or QApplication([])
    view = HomeInterface()
    view.resize(1280, 700)
    view.show()
    app.processEvents()
    view.frame_width, view.frame_height, view.fps = 1280, 720, 25
    view.update_preview(np.zeros((720, 1280, 3), np.uint8))
    view.video_slider.setMaximum(300)
    view.video_display_component.set_controls_enabled(True)
    yield view
    view.close()


def test_tests_never_touch_real_settings():
    private = os.path.normcase(os.environ["SAKAI_CONFIG_DIR"])
    assert os.path.normcase(str(CONFIG_FILE)).startswith(private)
    assert os.path.normcase(str(CONFIG_API_FILE)).startswith(private)


@pytest.mark.parametrize("size", [(940, 560), (1280, 700), (1920, 1000)])
def test_video_fits_without_cropping(home, size):
    home.resize(*size)
    for _ in range(5):
        QApplication.processEvents()
    player = home.video_display_component
    label = player.video_display
    assert label.width() <= player.width()
    assert label.height() + player.control_container.height() <= player.height()
    assert label.width() / label.height() == pytest.approx(16 / 9, rel=0.02)
    assert (label.pixmap().width(), label.pixmap().height()) == (label.width(), label.height())
    settings = home.settings_container
    assert settings.width() <= settings.parentWidget().width()


def test_ab_buttons_use_zero_based_frames_and_report_state(home):
    panel, player = home.setting_interface, home.video_display_component
    assert not panel.ab_clear_btn.isEnabled()
    player.video_slider.setValue(10)
    panel.ab_start_btn.click()
    assert "10" in panel.ab_status_label.text()
    player.video_slider.setValue(20)
    panel.ab_end_btn.click()
    assert player.ab_sections == [range(9, 20)]
    assert panel.ab_status_label.text() == "Chỉ xử lý khung 10 đến 20"
    panel.ab_clear_btn.click()
    assert player.ab_sections == []
    assert panel.ab_status_label.text() == "Xử lý toàn bộ video"


def test_ab_end_alone_starts_from_first_frame(home):
    player = home.video_display_component
    player.video_slider.setValue(50)
    home.setting_interface.ab_end_btn.click()
    assert player.ab_sections == [range(0, 50)]
