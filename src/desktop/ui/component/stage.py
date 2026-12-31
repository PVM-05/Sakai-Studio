# EN: Displays the current video frame with Qt Quick.
# VI: Hiển thị khung hình video hiện tại bằng Qt Quick.
"""Render the composited frame in Qt Quick without encoding a new image URL per frame."""
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtQuick import QQuickPaintedItem

from src.desktop.ui.component.quick import QuickSurface


class FrameItem(QQuickPaintedItem):
    def __init__(self, parent):
        super().__init__(parent)
        self.image = QImage()
        self.shot = None
        self.setZ(1)
        parent.widthChanged.connect(self.fit)
        parent.heightChanged.connect(self.fit)
        self.fit()

    def fit(self):
        self.setSize(self.parentItem().size())

    def paint(self, painter):
        if not self.image.isNull():
            rect = self.boundingRect()
            if self.shot:
                painter.save()
                painter.setClipRect(rect)
                painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform)
                painter.translate(rect.width() * (.5 + self.shot.x/100), rect.height() * (.5 + self.shot.y/100))
                painter.rotate(self.shot.angle)
                painter.scale(self.shot.zoom/100, self.shot.zoom/100)
                rect.moveCenter(rect.topLeft())
            painter.drawImage(rect, self.image)
            if self.shot:
                painter.restore()


class VideoStage(QuickSurface):
    def __init__(self, parent):
        super().__init__("player/Stage.qml", parent)
        self.frame = FrameItem(self.scene)

    def pixmap(self):
        return QPixmap.fromImage(self.frame.image)

    def setPixmap(self, pixmap):
        self.frame.image = pixmap.toImage()
        self.frame.update()

    def text(self):
        return self.scene.property("prompt")

    def setText(self, text):
        self.setAccessibleName(text or "Khung xem video")
        self.scene.setProperty("prompt", text)
