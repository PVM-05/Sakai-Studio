"""Kiểm thử các điều khiển kiểm chứng thị giác trên giao diện OmniVoiceInterface."""

import os
import re
import sys
from PySide6.QtWidgets import QApplication

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from src.core.config import app_config


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_visual_ui_controls_and_enable_disable_sync(tmp_path):
    """Xác minh widget tồn tại, đồng bộ tắt mở phụ thuộc và tuân thủ quy chuẩn tiếng Việt."""
    _get_app()
    from src.desktop.ui.omnivoice_interface import OmniVoiceInterface

    orig_vis = app_config.mmoTTSVisualVerification.value
    orig_mode = app_config.mmoTTSVisualMode.value
    orig_all = app_config.mmoTTSVisualVerifyAll.value
    try:
        app_config.mmoTTSVisualVerification.value = False
        app_config.mmoTTSVisualMode.value = "cartoon"
        app_config.mmoTTSVisualVerifyAll.value = False

        win = OmniVoiceInterface()
        try:
            assert hasattr(win, "chk_visual_verification")
            assert hasattr(win, "combo_visual_mode")
            assert hasattr(win, "chk_visual_verify_all")

            # Khi checkbox chưa bật, các điều khiển con phải bị vô hiệu hóa
            assert win.chk_visual_verification.isChecked() is False
            assert win.combo_visual_mode.isEnabled() is False
            assert win.chk_visual_verify_all.isEnabled() is False

            # Kiểm tra không có tiếng Anh trong ngoặc đơn bên cạnh tiếng Việt
            texts = [
                win.chk_visual_verification.text(),
                win.chk_visual_verify_all.text(),
                *(win.combo_visual_mode.itemText(i) for i in range(win.combo_visual_mode.count())),
            ]
            for txt in texts:
                assert not re.search(r"\([A-Za-z0-9\s\-_]+\)", txt), f"Vi phạm quy chuẩn văn bản: {txt}"

            # Khi bật kiểm chứng thị giác, điều khiển con mở khóa
            win.chk_visual_verification.setChecked(True)
            assert win.combo_visual_mode.isEnabled() is True
            assert win.chk_visual_verify_all.isEnabled() is True

            win._sync_visual_verification_config()
            assert app_config.mmoTTSVisualVerification.value is True
        finally:
            win.close()
            win.deleteLater()
    finally:
        app_config.mmoTTSVisualVerification.value = orig_vis
        app_config.mmoTTSVisualMode.value = orig_mode
        app_config.mmoTTSVisualVerifyAll.value = orig_all
