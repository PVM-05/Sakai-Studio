# -*- coding: utf-8 -*-
"""Bộ thành phần dùng chung cho mọi màn hình: màu, đầu trang, thanh tác vụ, ô chọn và thẻ cài đặt."""
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer, QTranslator, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (Action, BodyLabel, CaptionLabel, CardWidget, CheckableMenu, DropDownPushButton, FlowLayout,
                            FluentIcon, SettingCard, SettingCardGroup, SubtitleLabel, ThemeColor,
                            TransparentDropDownPushButton, TransparentPushButton, isDarkTheme, setCustomStyleSheet,
                            setFont)

ACCENT = "#0E7C86"          # Màu nhấn của nút chính, thẻ đang chọn và tiến trình
SUBTITLE_YELLOW = "#FFD84D"  # Vàng phụ đề, chỉ dùng trên khung video
PAGE_MARGINS = (24, 14, 24, 16)
PAGE_SPACING = 12

# Mỗi sắc thái gồm màu cho nền sáng và nền tối, đủ tương phản để đọc chữ nhỏ
TONES = {
    "normal": ("#1A1D1F", "#F2F4F5"),
    "muted": ("#5B6468", "#A9B2B6"),
    "accent": ("#0B636B", "#62CBD4"),
    "success": ("#0F6B39", "#6CCB8F"),
    "warning": ("#8A5300", "#F2B84B"),
    "error": ("#B3261E", "#FF9A92"),
}

# Nền hàng câu thoại cần để ý. Màu trong suốt nên dùng chung cho nền sáng và nền tối
ROW_REVIEW = QColor(242, 184, 75, 48)
ROW_UNASSIGNED = QColor(255, 110, 100, 34)


class _FluentVietnamese(QTranslator):
    """Việt hóa chữ có sẵn trong thư viện giao diện, ví dụ On và Off cạnh công tắc."""

    WORDS = {"On": "Bật", "Off": "Tắt", "OK": "Đồng ý", "Cancel": "Hủy", "Cut": "Cắt", "Copy": "Sao chép",
             "Paste": "Dán", "Select all": "Chọn tất cả", "Undo": "Hoàn tác", "Redo": "Làm lại",
             "Open Navigation": "Mở thanh bên", "Close Navigation": "Thu gọn thanh bên", "Back": "Quay lại"}

    def translate(self, _context, text, _note=None, _count=-1):
        return self.WORDS.get(text, "")


def install_vietnamese():
    app = QCoreApplication.instance()
    if app is not None and not hasattr(app, "_fluent_vietnamese"):
        app._fluent_vietnamese = _FluentVietnamese(app)
        app.installTranslator(app._fluent_vietnamese)


def tone_color(tone):
    """Màu của một sắc thái theo nền đang dùng, cho ô bảng và phần tự vẽ."""
    return QColor(TONES[tone][isDarkTheme()])


def set_tone(label, tone="normal"):
    """Đổi màu chữ của nhãn Fluent, tự đúng theo nền sáng hoặc tối."""
    light, dark = TONES[tone]
    label.setTextColor(QColor(light), QColor(dark))
    return label


def style_step(button, state):
    """Vẽ nút của một quy trình nhiều bước: đang mở, đã xong hoặc đang chờ."""
    rules = []
    for dark, base in enumerate((ACCENT, "#4FBAC3")):
        color = {"current": ("#FFFFFF", "#0B1F21")[dark], "done": TONES["success"][dark],
                 "waiting": TONES["normal"][dark]}[state]
        fill = f"background-color: {base};" if state == "current" else ""
        rules.append(f"TransparentPushButton, TransparentPushButton:hover {{ color: {color}; {fill} border-radius: 5px; }}"
                     f"TransparentPushButton:disabled {{ color: {'#6B7377' if dark else '#9AA2A6'}; }}")
    setCustomStyleSheet(button, *rules)


def _accent_shade(self):
    """Thư viện đẩy màu nhấn lên độ sáng tối đa ở nền tối, làm màu xanh này thành chói mắt. Giữ nó dịu hơn."""
    if not isDarkTheme():
        return _library_shade(self)
    hue = QColor("#4FBAC3")
    return {"DARK_1": hue.darker(112), "DARK_2": hue.darker(125), "DARK_3": hue.darker(145),
            "LIGHT_1": hue.lighter(108), "LIGHT_2": hue.lighter(116), "LIGHT_3": hue.lighter(124)}.get(
                self._name_, hue)


_library_shade = ThemeColor.color
ThemeColor.color = _accent_shade


def caption(text="", parent=None, tone="muted"):
    label = CaptionLabel(text, parent)
    label.setWordWrap(True)
    return set_tone(label, tone)


class PageHeader(QWidget):
    """Đầu trang: tên việc, một dòng hướng dẫn và các nút chọn nguồn ở bên phải."""

    def __init__(self, title, hint="", parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title = SubtitleLabel(title, self)
        self.hint = caption(hint, self)
        self.hint.setVisible(bool(hint))
        text.addWidget(self.title)
        text.addWidget(self.hint)
        row.addLayout(text, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        row.addLayout(self.actions)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

    def add(self, *widgets):
        for widget in widgets:
            self.actions.addWidget(widget, 0, Qt.AlignVCenter)


class ActionBar(CardWidget):
    """Thanh tác vụ cuối trang. Trạng thái ở bên trái, nút chính luôn ở ngoài cùng bên phải."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 10, 14, 10)
        self.body.setSpacing(8)
        self.row = QHBoxLayout()
        self.row.setSpacing(8)
        self.body.addLayout(self.row)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

    def add(self, *widgets, stretch=0):
        for widget in widgets:
            self.row.addWidget(widget, stretch)


class Field(QWidget):
    """Tên thiết lập nằm trên, ô chọn nằm dưới. Dùng ở cột hẹp, nơi thẻ cài đặt không đủ chỗ."""

    def __init__(self, title, control, note="", parent=None):
        super().__init__(parent)
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        self.titleLabel = BodyLabel(title, self)
        self.titleLabel.setWordWrap(True)
        body.addWidget(self.titleLabel)
        body.addWidget(control)
        self.contentLabel = caption(note, self)
        self.contentLabel.setVisible(bool(note))
        body.addWidget(self.contentLabel)

    def setContent(self, text):
        self.contentLabel.setText(text)
        self.contentLabel.setVisible(bool(text))


class Fold(QWidget):
    """Mục thu gọn cho tùy chọn ít dùng. Mặc định đóng để màn hình chỉ còn việc chính."""

    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.content = content
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        self.button = TransparentPushButton(title, self)
        self.button.clicked.connect(lambda: self.set_open(self.content.isHidden()))
        body.addWidget(self.button, 0, Qt.AlignLeft)
        body.addWidget(content)
        self.set_open(False)

    def set_open(self, on):
        self.content.setVisible(on)
        self.button.setIcon(FluentIcon.CHEVRON_DOWN_MED if on else FluentIcon.CHEVRON_RIGHT_MED)


class ToolFlow(FlowLayout):
    """Hàng công cụ tự xuống dòng và không chừa chỗ cho nút đang ẩn."""

    def __init__(self, spacing=4):
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.setHorizontalSpacing(spacing)
        self.setVerticalSpacing(spacing)

    def _doLayout(self, rect, move):
        items = self._items
        self._items = [item for item in items if not item.widget().isHidden()]
        try:
            return super()._doLayout(rect, move)
        finally:
            self._items = items


class _MoreActions:
    """Gom các nút ít dùng vào một nút thả xuống.

    Nút gốc vẫn giữ chữ, trạng thái khóa và tín hiệu, chỉ không chiếm chỗ trên màn hình.
    """

    def set_sources(self, buttons):
        self.sources = list(buttons)
        for button in self.sources:
            button.hide()

    def build_menu(self):
        menu = CheckableMenu(parent=self)
        for source in self.sources:
            action = Action(source.icon(), source.text())
            action.setToolTip(source.toolTip())
            action.setEnabled(source.isEnabled())
            action.setCheckable(source.isCheckable())
            action.setChecked(source.isChecked())
            action.triggered.connect(source.click)
            menu.addAction(action)
        return menu

    def _showMenu(self):
        # Dựng lại mỗi lần mở để chữ, dấu chọn và trạng thái khóa luôn đúng
        if self.menu():
            self.menu().deleteLater()
        self.setMenu(self.build_menu())
        super()._showMenu()


class MoreButton(_MoreActions, DropDownPushButton):
    def __init__(self, title, buttons, parent):
        super().__init__(parent)
        self.setText(title)
        self.set_sources(buttons)


class MoreToolButton(_MoreActions, TransparentDropDownPushButton):
    def __init__(self, title, buttons, parent):
        super().__init__(parent)
        self.setText(title)
        self.set_sources(buttons)


class _HideDisabled(QObject):
    def eventFilter(self, widget, event):
        if event.type() == QEvent.EnabledChange:
            for each in (widget, *self.partners):
                each.setVisible(widget.isEnabled())
        return False


def show_when_enabled(widget, *partners):
    """Chỉ hiện nút khi dùng được, để màn hình trống không đầy nút mờ."""
    widget._hide_disabled = _HideDisabled(widget)
    widget._hide_disabled.partners = partners
    widget.installEventFilter(widget._hide_disabled)
    for each in (widget, *partners):
        each.setVisible(widget.isEnabled())


class _RowWatcher(QObject):
    """Là con của khối danh sách nên tự ngắt tín hiệu khi khối đó bị xóa."""

    def __init__(self, widget, model, minimum):
        super().__init__(widget)
        self.model, self.minimum = model, minimum
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            signal.connect(self.sync)
        self.sync()

    @Slot()
    def sync(self, *_):
        self.parent().setVisible(self.model.rowCount() >= self.minimum)


def show_with_rows(widget, table, minimum=1):
    """Chỉ hiện khối danh sách khi bảng có đủ số dòng."""
    _RowWatcher(widget, table.model(), minimum)


class _CardFitter(QObject):
    """Giữ chiều cao thẻ cài đặt vừa với chữ khi đổi cỡ cửa sổ hoặc đổi nội dung."""

    def eventFilter(self, card, event):
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            # Đợi bố cục của thẻ xử lý xong sự kiện này, nếu không chữ nằm theo cỡ cũ
            QTimer.singleShot(0, card, lambda: fit_card(card))
        return False


def _text_width(card):
    """Chỗ còn lại cho chữ sau khi trừ biểu tượng, khoảng cách và ô điều khiển."""
    layout, used = card.hBoxLayout, 0
    margins = layout.contentsMargins()
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item.layout() is not card.vBoxLayout and not (item.widget() and item.widget().isHidden()):
            used += item.sizeHint().width() if not item.widget() else max(
                item.widget().minimumWidth(), item.sizeHint().width())
    return max(120, card.width() - used - margins.left() - margins.right())


def fit_card(card):
    width, height = _text_width(card), 0
    for label in (card.titleLabel, card.contentLabel):
        if not label.isHidden() and label.text():
            height += max(label.heightForWidth(width), label.fontMetrics().height())
    height = max(52, height + 26)
    if card.height() != height or card.minimumHeight() != height:
        card.setFixedHeight(height)
        group = card.parentWidget()
        if isinstance(group, SettingCardGroup):
            QTimer.singleShot(0, group, group.adjustSize)


def fit_setting_cards(root):
    """Cho chữ trong mọi thẻ cài đặt dùng hết bề ngang, tự xuống dòng và không bị che."""
    for group in root.findChildren(SettingCardGroup):
        setFont(group.titleLabel, 16)
        group.titleLabel.adjustSize()
    for card in root.findChildren(SettingCard):
        if getattr(card, "_fitter", None) is not None or not hasattr(card, "contentLabel"):
            continue
        layout = card.hBoxLayout
        for index in range(layout.count()):
            layout.setStretch(index, 1 if layout.itemAt(index).layout() is card.vBoxLayout else 0)
        # Căn giữa bằng khoảng co giãn, vì căn giữa cả bố cục làm chữ xuống dòng bị đẩy ra ngoài thẻ
        layout.setAlignment(Qt.Alignment())
        card.vBoxLayout.setAlignment(Qt.Alignment())
        card.vBoxLayout.insertStretch(0, 1)
        card.vBoxLayout.addStretch(1)
        card.vBoxLayout.setSpacing(2)
        for label in (card.titleLabel, card.contentLabel):
            label.setWordWrap(True)
            card.vBoxLayout.setAlignment(label, Qt.Alignment())
        card._fitter = _CardFitter(card)
        card.installEventFilter(card._fitter)
        fit_card(card)
