"""Chuyển màn hình bằng bàn phím hoặc chuột."""
from PySide6.QtCore import QEvent, Qt, QSize
from PySide6.QtWidgets import QDialog, QListWidget, QListWidgetItem, QVBoxLayout
from qfluentwidgets import SearchLineEdit, isDarkTheme

from src.desktop.ui.component.design import caption, search_key


class QuickSwitch(QDialog):
    def __init__(self, parent, pages):
        super().__init__(parent)
        self.setWindowTitle("Chuyển nhanh")
        self.resize(480, 464)
        self.pages = pages
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)
        self.query = SearchLineEdit(self)
        self.query.setPlaceholderText("Tìm công cụ, ví dụ “dich”, “OCR”, “giong noi”…")
        self.query.setAccessibleName("Tìm công cụ")
        self.query.installEventFilter(self)
        self.results = QListWidget(self)
        self.results.setAccessibleName("Màn hình phù hợp")
        self.results.setIconSize(QSize(18, 18))
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results.setMouseTracking(True)
        self.hint = caption(parent=self)
        layout.addWidget(self.query)
        layout.addWidget(self.results, 1)
        layout.addWidget(self.hint)
        self.query.textChanged.connect(self.filter_pages)
        self.query.returnPressed.connect(self.open_current)
        self.results.itemClicked.connect(self.open_current)
        self.results.itemActivated.connect(self.open_current)
        self.filter_pages("")

    def showEvent(self, event):
        super().showEvent(event)
        bg, fg, hover, selected = (
            ("#202629", "#F1F7F7", "#303A3E", "#19575B") if isDarkTheme() else
            ("#F6F9FA", "#16272C", "#E9EFF1", "#CDEEE9"))
        self.setStyleSheet(f"QDialog {{ background: {bg}; }}")
        self.results.setStyleSheet(
            f"QListWidget {{ background: transparent; border: none; color: {fg}; font-size: 14px; }}"
            "QListWidget::item { padding-left: 12px; border-radius: 7px; }"
            f"QListWidget::item:hover {{ background: {hover}; }}"
            f"QListWidget::item:selected {{ background: {selected}; color: {fg}; }}")
        self.query.clear()
        self.filter_pages("")
        self.query.setFocus()

    def filter_pages(self, text):
        self.results.clear()
        terms = search_key(text).split()
        for index, (title, icon, keywords, _) in enumerate(self.pages):
            key = search_key(title + " " + keywords)
            if all(term in key for term in terms):
                item = QListWidgetItem(icon.icon(), title)
                item.setData(Qt.UserRole, index)
                item.setSizeHint(QSize(0, 42))
                self.results.addItem(item)
        if self.results.count():
            self.results.setCurrentRow(0)
            self.hint.setText("↑ ↓  Chọn     Enter  Mở     Esc  Đóng")
        else:
            self.hint.setText("Không tìm thấy công cụ. Thử “video” hoặc “phụ đề”.")

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Up, Qt.Key_Down):
            if self.results.count():
                delta = 1 if event.key() == Qt.Key_Down else -1
                self.results.setCurrentRow((self.results.currentRow() + delta) % self.results.count())
            return True
        return super().eventFilter(obj, event)

    def open_current(self, *_):
        item = self.results.currentItem()
        if item is not None and self.isVisible():
            callback = self.pages[item.data(Qt.UserRole)][3]
            self.accept()
            callback()
