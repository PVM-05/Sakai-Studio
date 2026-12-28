# EN: Base classes that place Qt Quick (QML) views inside the Qt Widgets window.
# VI: Các lớp nền để đặt giao diện Qt Quick (QML) vào trong cửa sổ Qt Widgets.
"""Qt Quick surfaces embedded in the existing Sakai desktop window."""
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider
from PySide6.QtQuickWidgets import QQuickWidget
from qfluentwidgets import isDarkTheme, qconfig

from src.desktop.ui.component.design import PANEL, tone_color


class ClipCover(QQuickImageProvider):
    """Giữ một ảnh nhỏ cho timeline, không ghi ảnh video ra đĩa."""

    def __init__(self):
        super().__init__(QQuickImageProvider.Image)
        self.image = QImage()
        self.revision = 0

    def update(self, pixmap):
        self.image = pixmap.toImage()
        self.revision += 1
        return "" if self.image.isNull() else f"image://cover/{self.revision}"

    def requestImage(self, key, size, requested_size):
        image = self.image
        size.setWidth(image.width())
        size.setHeight(image.height())
        return image


class QuickSurface(QQuickWidget):
    def __init__(self, filename, parent):
        super().__init__(parent)
        self.setResizeMode(QQuickWidget.SizeRootObjectToView)
        self.setClearColor(Qt.transparent)
        path = Path(__file__).resolve().parents[1] / "qml" / filename
        self.setSource(QUrl.fromLocalFile(str(path)))
        if self.status() != QQuickWidget.Ready:
            errors = "\n".join(error.toString() for error in self.errors())
            raise RuntimeError(f"Không thể mở {path}\n{errors}")
        self.scene = self.rootObject()
        self._sync_theme()
        qconfig.themeChangedFinished.connect(self._sync_theme)

    def _sync_theme(self):
        self.scene.setProperty("ink", tone_color("normal"))
        self.scene.setProperty("muted", tone_color("muted"))
        self.scene.setProperty("accent", tone_color("accent"))
        self.scene.setProperty("surface", PANEL[isDarkTheme()])
        self.scene.setProperty("dark", isDarkTheme())


class Heading(QuickSurface):
    def __init__(self, title, hint, parent):
        super().__init__("workflow/Heading.qml", parent)
        self.setTitle(title)
        self.setText(hint)
        self.setFocusPolicy(Qt.NoFocus)

    def setTitle(self, title):
        self.setAccessibleName(title)
        self.scene.setProperty("title", title)

    def setText(self, text):
        self.setAccessibleDescription(text)
        self.scene.setProperty("hint", text)
        self.setFixedHeight(round(self.scene.implicitHeight()))

    def text(self):
        return self.scene.property("hint")

class LibraryCovers(QQuickImageProvider):
    """Keep only low-resolution thumbnails of clips opened during this session."""

    def __init__(self):
        super().__init__(QQuickImageProvider.Image)
        self.images = {}
        self.revision = 0

    def add(self, pixmap):
        self.revision += 1
        key = str(self.revision)
        self.images[key] = pixmap.scaled(112, 68, Qt.KeepAspectRatio, Qt.SmoothTransformation).toImage()
        return "image://media/" + key

    def requestImage(self, key, size, requested_size):
        image = self.images.get(key, QImage())
        size.setWidth(image.width())
        size.setHeight(image.height())
        return image
