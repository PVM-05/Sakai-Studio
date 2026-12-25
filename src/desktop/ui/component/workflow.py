# -*- coding: utf-8 -*-
"""Nối các màn hình thành một luồng: mở kết quả, làm tiếp ở công cụ sau và hỏi trước khi mất việc đang dở."""
import os
import platform
import subprocess

from PySide6.QtCore import QEvent, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPainter
from PySide6.QtWidgets import QWidget
from qfluentwidgets import (Action, DropDownPushButton, FluentIcon, MessageBox, PushButton, RoundMenu,
                            TransparentDropDownToolButton, themeColor)

from src.core.tools.common_tools import is_video_file

AUTO, EXTRACT, TRANSLATE, REMOVE, DUB = "auto", "extract", "translate", "remove", "dub"

# Mã màn hình, tên hiển thị, biểu tượng và loại tệp nhận được
TARGETS = (
    (AUTO, "Tự động", FluentIcon.HOME, "video"),
    (EXTRACT, "Trích xuất phụ đề", FluentIcon.DOCUMENT, "video"),
    (TRANSLATE, "Dịch phụ đề", FluentIcon.LANGUAGE, "subtitle"),
    (REMOVE, "Xóa phụ đề", FluentIcon.ERASE_TOOL, "video"),
    (DUB, "Lồng tiếng", FluentIcon.MICROPHONE, "video"),
)

# is_video_file nhận cả vài đuôi chỉ chứa âm thanh
AUDIO_SUFFIXES = {".m4a", ".m4b", ".m4r", ".f4a", ".f4b", ".oga", ".ogg", ".wma", ".mp2"}


def usable_file(path):
    try:
        return bool(path and os.path.isfile(path) and os.path.getsize(path) > 0)
    except OSError:
        return False


def remaining_text(elapsed, done):
    """Ước lượng thời gian còn lại từ phần đã xong (0 đến 1). Lúc đầu chưa đủ dữ liệu thì trả về chuỗi rỗng."""
    if elapsed < 20 or not .02 <= done < 1:
        return ""
    minutes = max(1, round(elapsed * (1 - done) / done / 60))
    return f"Còn khoảng {minutes // 60} giờ {minutes % 60} phút" if minutes >= 60 else f"Còn khoảng {minutes} phút"


def reveal(path):
    """Mở thư mục và chọn sẵn tệp nếu hệ điều hành hỗ trợ."""
    path = os.path.abspath(path)
    if platform.system() == "Windows":
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))


def ask(parent, title, text, yes, no="Hủy"):
    """Hỏi trước một thao tác làm mất việc đang dở. Trả về True khi người dùng đồng ý."""
    box = MessageBox(title, text, parent.window())
    box.yesButton.setText(yes)
    box.cancelButton.setText(no)
    return bool(box.exec())


class RunDot(QWidget):
    """Chấm tròn trên mục thanh bên, cho biết màn hình đó đang chạy việc."""

    def __init__(self, item):
        super().__init__(item)
        self.setFixedSize(8, 8)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        item.installEventFilter(self)
        self._place()
        self.hide()

    def _place(self):
        item = self.parentWidget()
        narrow = item.width() < 80  # Thanh bên thu gọn chỉ còn biểu tượng
        self.move(item.width() - (12 if narrow else 20), 5 if narrow else (item.height() - 8) // 2)

    def eventFilter(self, item, event):
        if event.type() == QEvent.Resize:
            self._place()
        return False

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(themeColor())
        painter.drawEllipse(self.rect())


class _NextMenu:
    """Danh sách màn hình nhận được tệp vừa xong. Nút tự ẩn khi chưa có tệp."""

    def prepare(self, exclude, auto_hide=True):
        self.exclude = exclude
        self.auto_hide = auto_hide
        self.path = None
        if auto_hide:
            self.hide()

    def set_result(self, path):
        self.path = path if usable_file(path) else None
        if self.auto_hide:
            self.setVisible(bool(self.targets()))

    def targets(self):
        if not self.path:
            return []
        suffix = os.path.splitext(self.path)[1].lower()
        kind = "subtitle" if suffix == ".srt" else "video" if (
            is_video_file(self.path) and suffix not in AUDIO_SUFFIXES) else ""
        return [target for target in TARGETS if target[3] == kind and target[0] != self.exclude]

    def build_menu(self):
        menu = RoundMenu(parent=self)
        for key, name, icon, _ in self.targets():
            menu.addAction(Action(icon, name, triggered=lambda _=False, k=key: self.chosen.emit(k, self.path)))
        return menu

    def _showMenu(self):
        if self.menu():
            self.menu().deleteLater()
        self.setMenu(self.build_menu())
        super()._showMenu()


def _continue(button, key, path):
    window = button.window()
    if hasattr(window, "continue_with"):
        window.continue_with(key, path)


class NextButton(_NextMenu, DropDownPushButton):
    """Nút Làm tiếp ở thanh tác vụ."""

    chosen = Signal(str, str)

    def __init__(self, exclude, parent):
        super().__init__(parent)
        self.setText("Làm tiếp")
        self.setIcon(FluentIcon.SEND)
        self.setToolTip("Mở tệp vừa xong ở công cụ khác")
        self.chosen.connect(lambda key, path: _continue(self, key, path))
        self.prepare(exclude)


class NextToolButton(_NextMenu, TransparentDropDownToolButton):
    """Bản chỉ có biểu tượng, dùng trong hàng của bảng."""

    chosen = Signal(str, str)

    def __init__(self, exclude, path, parent):
        super().__init__(parent)
        self.setIcon(FluentIcon.SEND)
        self.setToolTip("Mở ở công cụ khác")
        self.chosen.connect(lambda key, path: _continue(self, key, path))
        self.prepare(exclude, auto_hide=False)
        self.path = path


class RevealButton(PushButton):
    """Nút Mở kết quả. Chỉ hiện khi tệp vừa xuất còn trên ổ đĩa."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setText("Mở kết quả")
        self.setIcon(FluentIcon.FOLDER)
        self.setToolTip("Mở thư mục chứa tệp vừa xuất")
        self.path = None
        self.clicked.connect(lambda: self.path and reveal(self.path))
        self.hide()

    def set_result(self, path):
        self.path = path if usable_file(path) else None
        self.setVisible(bool(self.path))
