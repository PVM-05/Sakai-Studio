"""Thanh tua theo khung hình với ảnh mẫu từ video đang mở."""
import os
from threading import Event

import cv2
from PySide6.QtCore import QObject, QEvent, QPoint, QRect, QRunnable, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPolygon
from PySide6.QtWidgets import QVBoxLayout, QWidget


def timecode(frame, fps):
    minutes, seconds = divmod(int(max(0, frame - 1) / fps), 60)
    if minutes >= 60:
        return f"{minutes // 60}:{minutes % 60:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


class _Signals(QObject):
    ready = Signal(int, list)


class _Samples(QRunnable):
    def __init__(self, path, count, version):
        super().__init__()
        self.path, self.count, self.version = path, count, version
        self.stop = Event()
        self.signals = _Signals()

    def run(self):
        if self.stop.is_set():
            return
        cap = None
        images = []
        try:
            cap = cv2.VideoCapture(self.path)
            n = min(12, self.count)
            for i in range(n):
                if self.stop.is_set() or not cap.isOpened():
                    return
                if i:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i * self.count // n)
                ok, frame = cap.read()
                if not ok:
                    return
                h, w = frame.shape[:2]
                scale = min(240 / w, 120 / h)
                small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
                images.append(QImage(small.data, small.shape[1], small.shape[0],
                                     small.strides[0], QImage.Format_BGR888).copy())
        except cv2.error:
            return
        finally:
            if cap is not None:
                cap.release()
        if not self.stop.is_set():
            self.signals.ready.emit(self.version, images)


class EditorTimeline(QWidget):
    def __init__(self, player, parent):
        super().__init__(parent)
        self.player = player
        self.slider = player.video_slider
        self.version = 0
        self.images = []
        self.path = self.cancel = None
        self.setObjectName("sourceTrack")
        self.setStyleSheet("QWidget#sourceTrack {background: #191B20; border-radius: 8px;}")
        self.setAttribute(Qt.WA_StyledBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        player.control_container.layout().removeWidget(self.slider)
        layout.addWidget(self.slider)
        self.slider.installEventFilter(self)
        self.slider.setAccessibleName("Dòng thời gian video nguồn")
        self.slider.setMouseTracking(True)
        self.slider.valueChanged.connect(lambda _: self.slider.update())
        self.set_compact(False)

    def set_compact(self, compact):
        self.slider.setFixedHeight(46 if compact else 88)

    def load_source(self, path):
        if self.cancel:
            self.cancel.set()
        self.version += 1
        self.path = path
        self.images = []
        self.slider.update()
        if path:
            job = _Samples(path, self.slider.maximum(), self.version)
            self.cancel = job.stop
            job.signals.ready.connect(self._receive, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(job, -1)

    @Slot(int, list)
    def _receive(self, version, images):
        if version == self.version:
            self.images = images
            self.slider.update()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Paint:
            with QPainter(obj) as painter:
                self._paint(painter)
            return True
        if event.type() == QEvent.MouseMove and self.path:
            frame = obj._value_from_x(event.position().x())
            obj.setToolTip(f"{timecode(frame, self.player.fps)} · Khung {frame}")
        return False

    def _paint(self, p):
        s = self.slider
        w, h = s.width(), s.height()
        if w < 4:
            return
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor("#ABB3BF"))
        if not self.path:
            p.drawText(s.rect(), Qt.AlignCenter, "Chọn video để xem dòng thời gian")
            return
        span = max(1, s.maximum() - s.minimum())
        divisions = max(1, min(w // 105, int(span / self.player.fps)))
        for i in range(divisions):
            x = round(i * (w - 1) / divisions)
            p.drawLine(x, 12, x, 17)
            p.drawText(x + 4, 12, timecode(s.minimum() + i * span / divisions, self.player.fps))
            for j in range(1, 5):
                tick = x + round(j * w / (5 * divisions))
                p.drawLine(tick, 15, tick, 17)
        track = QRect(0, 20, w, h - 21)
        p.fillRect(track, QColor("#214348"))
        if self.images and h > 60:
            for i, image in enumerate(self.images):
                left = i * w // len(self.images)
                right = (i + 1) * w // len(self.images)
                box = QRect(left, 21, right - left, h - 23)
                target = QRect(QPoint(), image.size().scaled(box.size(), Qt.KeepAspectRatio))
                target.moveCenter(box.center())
                p.drawImage(target, image)
        p.setPen(QColor("#38D9D4"))
        p.drawRect(track.adjusted(0, 0, -1, -1))
        label = p.fontMetrics().elidedText(os.path.basename(self.path), Qt.ElideMiddle, w // 2)
        p.fillRect(2, 21, p.fontMetrics().horizontalAdvance(label) + 16, 19, QColor(8, 32, 36, 220))
        p.setPen(Qt.white)
        p.drawText(10, 35, label)
        x = round((s.value() - s.minimum()) * (w - 1) / span)
        p.fillRect(x, 6, 2, h - 6, Qt.white)
        p.setBrush(Qt.white)
        p.drawPolygon(QPolygon([QPoint(x - 5, 0), QPoint(x + 5, 0), QPoint(x, 8)]))
        if s.hasFocus():
            p.setPen(QColor("#70FFF2"))
            p.drawRect(s.rect().adjusted(0, 0, -1, -1))
