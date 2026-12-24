"""
Cấu hình kiểm thử tự động pytest toàn cục cho Sakai Studio.
Đảm bảo môi trường kiểm thử không bao giờ bị chặn bởi các hộp thoại đồ họa hệ điều hành.
"""

import os
import tempfile

# Phải đặt trước khi nạp mã ứng dụng để kiểm thử không ghi đè thiết lập và khóa dịch vụ thật.
os.environ["SAKAI_CONFIG_DIR"] = tempfile.mkdtemp(prefix="sakai_test_config_")

import pytest
from unittest.mock import MagicMock


@pytest.fixture(autouse=True)
def prevent_blocking_dialogs(monkeypatch):
    """
    Tự động vô hiệu hóa các hộp thoại mở/lưu tệp tin và thông báo xác nhận đồ họa
    để ngăn chặn triệt để tình trạng kiểm thử bị treo (hang) trên môi trường CI và máy trạm.
    """
    try:
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        # Trả về đường dẫn giả lập hợp lệ khi hàm lưu/mở tệp được gọi
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("/tmp/mock_output.wav", "WAV"))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("/tmp/mock_input.srt", "SRT"))
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: "/tmp/mock_dir")
        monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
        monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
        monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
        from src.desktop.ui.component import workflow
        monkeypatch.setattr(workflow, "ask", lambda *args, **kwargs: True)
        monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    except Exception:
        pass

@pytest.fixture(autouse=True)
def dispose_test_windows():
    """Thu hồi cửa sổ Sakai của từng ca trước khi Qt tạo giao diện kế tiếp."""
    from PySide6.QtCore import QEvent, QTimer
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    app = QApplication.instance()
    existing = set(app.topLevelWidgets()) if app else set()
    yield
    app = QApplication.instance()
    if not app:
        return
    for widget in app.topLevelWidgets():
        if not isValid(widget) or widget in existing:
            continue
        if not type(widget).__module__.startswith("src.desktop."):
            continue
        for timer in widget.findChildren(QTimer):
            timer.stop()
        if widget.isVisible():
            widget.close()
        if isValid(widget):
            widget.deleteLater()
    # processEvents() không bảo đảm thực thi các sự kiện DeferredDelete.
    app.sendPostedEvents(None, QEvent.DeferredDelete)
