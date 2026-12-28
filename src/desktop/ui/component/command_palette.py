# EN: Quick search box for tools and commands.
"""Bảng tìm công cụ và lệnh theo ngữ cảnh của cửa sổ Sakai Studio."""
import unicodedata

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QListWidget, QVBoxLayout
from qfluentwidgets import LineEdit, SubtitleLabel, isDarkTheme

from src.desktop.ui.component.design import PANEL, WORKSPACE, caption, tone_color


def _fold(text):
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class CommandPalette(QDialog):
    def __init__(self, window, commands):
        super().__init__(window, Qt.Dialog | Qt.FramelessWindowHint)
        self.setWindowTitle("Tìm lệnh")
        self.setModal(True)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setFixedSize(530, 410)
        self.commands = [(title, callback, _fold(f"{title} {tags}")) for title, tags, callback in commands]
        body = QVBoxLayout(self)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(10)
        body.addWidget(SubtitleLabel("Tìm lệnh", self))
        self.search = LineEdit(self)
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Tìm công cụ hoặc thao tác")
        self.search.setPlaceholderText("Nhập tên lệnh, ví dụ “trich phu de”")
        body.addWidget(self.search)
        self.results = QListWidget(self)
        self.results.setAccessibleName("Lệnh phù hợp")
        self.results.setFocusPolicy(Qt.NoFocus)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        dark = isDarkTheme()
        self.setObjectName("studioCommands")
        self.setStyleSheet(f"""
            QDialog#studioCommands {{ background: {WORKSPACE[dark]}; border: 1px solid {tone_color("accent").name()}; }}
            QListWidget {{ background: {PANEL[dark]}; border: none; border-radius: 6px;
                           color: {tone_color("normal").name()}; font-size: 14px; }}
            QScrollBar:vertical {{ background: transparent; width: 8px; }}
            QScrollBar::handle:vertical {{ background: {tone_color("muted").name()}; min-height: 24px; border-radius: 4px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
            QListWidget::item {{ padding: 8px 12px; }}
            QListWidget::item:hover {{ background: rgba(132,104,219,45); }}
            QListWidget::item:selected {{ background: {tone_color("accent").name()}; color: {WORKSPACE[dark]}; }}
        """)
        body.addWidget(self.results, 1)
        self.hint = caption("", self)
        body.addWidget(self.hint)
        self.search.installEventFilter(self)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._run)
        self.results.itemClicked.connect(self._run)
        self._filter("")
        self.search.setFocus()

    def _filter(self, query):
        words = _fold(query).split()
        self.matches = [(title, callback) for title, callback, keywords in self.commands
                        if all(word in keywords for word in words)]
        self.results.clear()
        self.results.addItems([title for title, _ in self.matches])
        self.results.setCurrentRow(0)
        self.hint.setText("↑ ↓  Chọn      Enter  Thực hiện      Esc  Đóng" if self.matches
                          else "Chưa tìm thấy lệnh. Thử từ khóa ngắn hơn hoặc xóa từ khóa.")

    def eventFilter(self, obj, event):
        if obj is self.search and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Down, Qt.Key_Up) and self.matches:
                delta = 1 if event.key() == Qt.Key_Down else -1
                self.results.setCurrentRow((self.results.currentRow() + delta) % len(self.matches))
                return True
        return super().eventFilter(obj, event)

    def _run(self, *_):
        row = self.results.currentRow()
        if 0 <= row < len(self.matches):
            callback = self.matches[row][1]
            self.accept()
            callback()

