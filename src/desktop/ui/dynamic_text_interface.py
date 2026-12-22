"""Interactive moving text editor in the Tools hub."""
from __future__ import annotations

import threading
from pathlib import Path

import torch  # noqa: F401
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, Slot, QRectF, QPointF, QTimer, QItemSelection, QItemSelectionModel
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QSplitter, QAbstractItemView,
                               QHeaderView, QTableWidgetItem, QSizePolicy, QColorDialog)
from qfluentwidgets import (isDarkTheme, BodyLabel, CaptionLabel, CheckBox, ComboBox, FluentIcon, InfoBar, LineEdit,
                            MessageBox, PrimaryPushButton, ProgressBar, PushButton,
                            Slider, SubtitleLabel, TableWidget)

from src.core import dynamic_text as dt, dynamic_text_auto as auto
from src.core import dynamic_text_video as jobs
from src.core.tools.folder_memory import FolderMemoryDialog
from src.desktop.ui.translation_interface import load_translation_api_config

ACTIONS = {"keep": "Giữ", "erase": "Xóa", "replace": "Việt hóa", "protect":"Bảo vệ"}
MODELS = (False,True,"compact","overlay","video")
STYLES = {"plain":"Chữ thường","fade":"Hiện dần","gold":"Giữ vật tối phía trước",
          "tag":"Chữ thu nhỏ","vertical":"Xoay dọc","fadeout":"Mờ dần","dissolve":"Hiện rồi mờ"}


def timecode(i, fps):
    ms = round(1000*i/fps)
    return f"{ms//60000:02}:{ms//1000%60:02}.{ms%1000:03}"


class TextCanvas(QWidget):
    picked = Signal(int)
    changed = Signal()
    added = Signal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumSize(300, 175)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = None
        self.frame = None
        self.tracks = []
        self.selected = -1
        self.index = 0
        self.drag = self.draft = None
        self.drawing = self.result = False

    def display(self, frame, result=False):
        self.frame = frame
        self.image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                            QImage.Format_BGR888).copy()
        self.result = result
        self.drag = self.draft = None
        self.update()

    def transform(self):
        h,w = self.frame.shape[:2]
        scale = min(self.width()/w, self.height()/h)
        return scale, np.float32([(self.width()-scale*w)/2, (self.height()-scale*h)/2])

    def point(self, event):
        scale, origin = self.transform()
        p = (np.float32(event.position().toTuple())-origin)/scale
        return np.clip(p, (0,0), (self.frame.shape[1]-1, self.frame.shape[0]-1)).astype(np.float32)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setBrush(QColor("#131c26"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(self.rect()), 9, 9)
        if self.image is None:
            p.setPen(QColor("#d1deee"))
            p.drawText(self.rect(), Qt.AlignCenter, "Mở video để quét chữ\nhoặc tự khoanh một vùng cần sửa")
            return
        scale, origin = self.transform()
        p.drawImage(QRectF(*origin, self.image.width()*scale, self.image.height()*scale), self.image)
        if self.result:
            return
        for row, t in enumerate(self.tracks):
            q = t.quad(self.index)
            if q is None:
                continue
            focus = row == self.selected
            if focus and self.draft is not None and not self.drawing:
                q = self.draft
            points = QPolygonF([QPointF(float(x),float(y)) for x,y in q*scale+origin])
            color = QColor({"keep":"#bfc9db", "erase":"#ffb25a", "replace":"#37ebc3","protect":"#62bbff"}[t.action])
            p.setPen(QPen(color, 2 if focus else 1, Qt.SolidLine if focus else Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(points)
            if focus:
                p.setBrush(color)
                for point in points:
                    p.drawEllipse(point, 4, 4)
        if self.drawing and self.draft is not None:
            p.setPen(QPen(QColor("#37ebc3"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(QPolygonF([QPointF(float(x),float(y)) for x,y in self.draft*scale+origin]))

    def mousePressEvent(self, event):
        if self.frame is None or self.result or event.button() != Qt.LeftButton:
            return
        point = self.point(event)
        if self.drawing:
            self.drag = (point, None, -1)
            return
        for row in sorted(range(len(self.tracks)), key=lambda r: r != self.selected):
            q = self.tracks[row].quad(self.index)
            if q is None:
                continue
            distances = np.linalg.norm(q-point, axis=1)
            corner = int(distances.argmin()) if distances.min()*self.transform()[0] < 10 else -1
            if corner >= 0 or cv2.pointPolygonTest(q, tuple(map(float,point)), False) >= 0:
                self.picked.emit(row)
                self.drag = (point, q.copy(), corner)
                return

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        point = self.point(event)
        start, q, corner = self.drag
        if self.drawing:
            x,y = np.minimum(point,start)
            r,b = np.maximum(point,start)
            self.draft = np.float32([[x,y],[r,y],[r,b],[x,b]])
        elif corner < 0:
            self.draft = q + point - start
        else:
            self.draft = q.copy()
            self.draft[corner] = point
        self.update()

    def mouseReleaseEvent(self, event):
        q = self.draft
        self.drag = self.draft = None
        if q is not None and cv2.isContourConvex(q) and cv2.contourArea(q, oriented=True) >= 32:
            if self.drawing:
                self.added.emit(q)
            elif self.selected >= 0:
                self.tracks[self.selected].adjust(self.index, q)
                self.changed.emit()
        self.update()


class DynamicTextInterface(QWidget):
    videoOpened = Signal(str)
    progress = Signal(int, str)
    finished = Signal(str, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DynamicTextInterface")
        self.path = self.source_path = ""
        self.shared_protection = []
        self.queue_output = None
        self.fps, self.total, self.index = 1, 0, 0
        self.tracks = []
        self.raw = self.stop = None
        self.dirty = False
        self.auto_draft = None
        self._build()
        self.progress.connect(self._progress)
        self.finished.connect(self._finished)
        self._sync()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202020" if isDarkTheme() else "#f5f7fa"))

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 6, 12, 8)
        outer.setSpacing(10)

        def row(parent):
            lay = QHBoxLayout()
            lay.setSpacing(6)
            parent.addLayout(lay)
            return lay

        def button(lay, label, callback, icon=None, primary=False):
            btn = (PrimaryPushButton if primary else PushButton)(label, self)
            if icon is not None:
                btn.setIcon(icon)
            btn.clicked.connect(callback)
            lay.addWidget(btn)
            return btn

        top = row(outer)
        self.title = SubtitleLabel("Chữ động", self)
        top.addWidget(self.title)
        self.use_output = button(top, "Dùng kết quả xóa", self._use_output, FluentIcon.VIDEO)
        self.use_output.hide()
        top.addStretch()
        self.open_btn = button(top, "Mở video", self._open, FluentIcon.FOLDER)
        self.speed = ComboBox(self)
        self.speed.addItems(["Quét mỗi 5 khung", "Quét từng khung", "Quét mỗi 10 khung", "Bám hai chiều"])
        self.speed.setCurrentIndex(3)
        self.speed.setToolTip("Bám hai chiều đọc chữ mỗi 6 khung rồi dò tới và lui giữa các mốc. "
                              "Chọn quét từng khung nếu chữ nhỏ hoặc chỉ lóe lên.")
        top.addWidget(self.speed)
        self.scan_btn = button(top, "Quét chữ", self._scan, FluentIcon.SEARCH, True)
        self.mode = ComboBox(self)
        self.mode.addItems(["Nhanh · OpenCV", "Chi tiết · LaMa", "LaMa tiết kiệm","Chỉ chèn chữ","Đẹp nhất · ProPainter"])
        self.mode.setToolTip("Đẹp nhất xử lý nhiều khung liền nhau để nền không nháy và giữ chi tiết, cần GPU NVIDIA và chạy lâu hơn. "
                             "LaMa tiết kiệm phục hồi từng vùng ở kích thước nhỏ để giảm bộ nhớ. "
                             "Chỉ chèn chữ dùng cho video đã xóa chữ gốc.")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        top.addWidget(self.mode)
        self.export_btn = button(top, "Xuất MP4", self._export, FluentIcon.SAVE, True)

        splitter = QSplitter(Qt.Horizontal, self)
        outer.addWidget(splitter, 1)
        left, right = QWidget(), QWidget()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        a,b = QVBoxLayout(left), QVBoxLayout(right)
        a.setContentsMargins(0,0,8,0)
        b.setContentsMargins(8,0,0,0)
        self.canvas = TextCanvas(self)
        a.addWidget(self.canvas, 1)
        self.canvas.picked.connect(self._select)
        self.canvas.added.connect(self._add)
        self.canvas.changed.connect(self._modified)
        self.slider = Slider(Qt.Horizontal, self)
        self.slider.setRange(0,0)
        self.slider.valueChanged.connect(self._seek_later)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._seek)
        a.addWidget(self.slider)
        controls = row(a)
        self.prev = button(controls, "‹", lambda: self._jump(self.index-1))
        self.prev.setToolTip("Khung trước")
        self.next = button(controls, "›", lambda: self._jump(self.index+1))
        self.next.setToolTip("Khung sau")
        self.clock = CaptionLabel("00:00.000", self)
        self.clock.setMinimumWidth(self.clock.fontMetrics().horizontalAdvance("00:00:00.000 · 9999999"))
        controls.addWidget(self.clock)
        controls.addStretch()
        self.review_btn = button(controls,"Rà chữ sót",self._review)
        self.review_btn.setToolTip("Đọc từng khung từ một giây trước đến một giây sau vị trí này. Giữ các mốc đã chỉnh.")
        self.preview = button(controls, "Xem kết quả", self._preview)
        extra = row(a)
        self.draw = button(extra, "Khoanh thêm", self._drawing)
        self.undo = button(extra, "Bỏ mốc", self._reset_point)
        self.undo.setToolTip("Bỏ điều chỉnh vị trí tại khung này")
        extra.addStretch()
        self.restore = button(extra, "Mở nháp", self._restore)
        self.save = button(extra, "Lưu nháp", self._save)
        self.hint = CaptionLabel("Kéo khung để di chuyển, kéo từng góc để chỉnh phối cảnh.", self)
        self.hint.setWordWrap(True)
        a.addWidget(self.hint)
        automatic = row(a)
        self.auto_btn = button(automatic,"Chỉ xóa",self._auto)
        self.auto_btn.setToolTip("Quét toàn video, bám hai chiều, lưu nháp từng đoạn và xuất. Dùng ProPainter khi đã chọn Đẹp nhất, còn lại dùng LaMa tiết kiệm.")
        self.localize_btn = button(automatic,"Việt hóa tự động",self._localize,FluentIcon.LANGUAGE,True)
        self.localize_btn.setToolTip("Quét nếu chưa có mốc, dịch các vùng cần xử lý và chèn tiếng Việt theo chuyển động.")
        self.corner = CheckBox("Bỏ qua góc trên trái",self)
        self.corner.setChecked(True)
        self.corner.setToolTip("Bỏ qua chữ mới nhận diện trong vùng thường có logo. Áp dụng cả khi chọn Chữ Trung.")
        automatic.addWidget(self.corner)
        self.stabilize = CheckBox("Ổn định nền",self)
        self.stabilize.setToolTip("Khi xuất, so sánh khung trước và sau để giảm nháy trong vùng chữ trên nền đã xóa. Xem trước một khung không áp dụng bộ lọc này.")
        automatic.addWidget(self.stabilize)
        automatic.addStretch()
        self.note = CaptionLabel("Việt hóa sẽ dịch và chèn chữ theo các mốc. Nếu chưa có mốc, ứng dụng tự quét.", self)
        self.note.setWordWrap(True)
        a.addWidget(self.note)

        self.count = BodyLabel("Chưa có cụm chữ", self)
        b.addWidget(self.count)
        self.table = TableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Bắt đầu", "Nội dung", "Xử lý"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i in (0,2):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setMinimumHeight(92)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.cellClicked.connect(self._locate)
        self.table.setToolTip("Bấm vào thời gian để đến đầu đoạn. Giữ Ctrl hoặc Shift để chọn nhiều dòng.")
        b.addWidget(self.table,1)
        actions = row(b)
        self.keep = button(actions,"Giữ",lambda: self._action("keep"))
        self.erase = button(actions,"Xóa",lambda: self._action("erase"))
        self.replace = button(actions,"Việt hóa",lambda: self._action("replace"))
        self.all_btn = button(actions,"Chọn hết",self.table.selectAll)
        self.han_btn = button(actions,"Chữ Trung",self._select_chinese)
        self.han_btn.setToolTip("Bỏ qua ký tự đơn dễ nhầm với hình ảnh. Bạn vẫn có thể chọn từng dòng.")
        self.han_btn.setToolTip("Chọn các dòng chứa chữ Hán theo tùy chọn bỏ qua góc trên trái. "
                                "Kiểm tra trước khi bấm Xóa hoặc Dịch.")
        self.source = LineEdit(self)
        self.source.setPlaceholderText("Chữ gốc · có thể sửa khi nhận diện sai")
        self.source.textEdited.connect(self._source_changed)
        b.addWidget(self.source)
        edit = row(b)
        self.vi = LineEdit(self)
        self.vi.setPlaceholderText("Một dòng · dùng dấu | để ngắt")
        self.vi.textEdited.connect(self._vi_changed)
        edit.addWidget(self.vi,1)
        self.color = ComboBox(self)
        self.color.addItems(["Chữ trắng", "Chữ đen"])
        self.color.currentIndexChanged.connect(self._style_changed)
        edit.addWidget(self.color)
        styles = row(b)
        self.style = ComboBox(self)
        self.style.addItems(list(STYLES.values()))
        self.style.currentIndexChanged.connect(self._graphic_changed)
        self.style.setToolTip("Chỉ chèn chữ, giữ nền cảnh. Dùng dấu | có khoảng trắng hai bên để xuống dòng.")
        styles.addWidget(self.style)
        self.touchup = CheckBox("Xóa sót",self)
        self.touchup.setToolTip("Dùng OpenCV xóa lại vùng này trên nền đã xử lý, trước khi chèn chữ.")
        self.touchup.clicked.connect(self._touchup)
        styles.addWidget(self.touchup)
        self.backdrop = button(styles,"Dùng nền đã xóa",self._backdrop)
        self.backdrop.setToolTip("Mở video đã xóa cùng thời lượng và kích thước, giữ lại vị trí và bản dịch.")
        typography = row(b)
        self.face = ComboBox(self)
        self.face.addItems(["Segoe đậm","Segoe thường","Times đậm","Arial hẹp","Consolas","Arial đậm"])
        self.face.currentIndexChanged.connect(self._face_changed)
        typography.addWidget(self.face)
        self.outline = CheckBox("Viền",self)
        self.outline.clicked.connect(self._outline_changed)
        typography.addWidget(self.outline)
        self.ink_btn = button(typography,"Màu",self._ink)
        self.sample_btn = button(typography,"Lấy màu",self._sample)
        self.sample_btn.setToolTip("Ước lượng màu nét chữ ở khung hiện tại. Dùng video gốc khi nền đã sạch.")
        self.protect_btn = button(typography,"Bảo vệ",lambda:self._action("protect"))
        self.protect_btn.setToolTip("Giữ nguyên hình ảnh đầu vào trong vùng này, kể cả khi có vùng xóa chồng lên.")
        self.translate = button(row(b),"Dịch dòng đã chọn sang tiếng Việt",self._translate,FluentIcon.LANGUAGE)
        self.translate.setToolTip("Chỉ dịch dòng chưa có bản dịch. Dùng cấu hình đã lưu ở thẻ Dịch phụ đề.")
        buttons = row(b)
        self.start_btn = button(buttons, "Đặt đầu", lambda: self._trim(True))
        self.end_btn = button(buttons, "Đặt cuối", lambda: self._trim(False))
        self.span = CaptionLabel("",self)
        buttons.addWidget(self.span,1)
        splitter.setSizes([555,400])

        bottom = row(outer)
        self.status = CaptionLabel("Chọn video, quét chữ rồi chọn các dòng cần xử lý.", self)
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(90)
        bottom.addWidget(self.status,1)
        self.bar = ProgressBar(self)
        self.bar.setFixedWidth(145)
        bottom.addWidget(self.bar)
        self.cancel = button(bottom,"Dừng",self._cancel)

    def _rows(self):
        return sorted(idx.row() for idx in self.table.selectionModel().selectedRows())

    def _current(self):
        i = self.canvas.selected
        return self.tracks[i] if 0 <= i < len(self.tracks) else None

    def _sync(self):
        idle = self.stop is None
        loaded = idle and bool(self.path)
        rows = self._rows()
        one = loaded and len(rows) == 1
        t = self._current() if one else None
        active = sum(t.action in ("erase","replace") for t in self.tracks)
        missing = sum(t.action == "replace" and not t.vi.strip() for t in self.tracks)
        self.count.setText(f"{len(self.tracks)} cụm · {active} xử lý · {missing} thiếu bản dịch")
        for widget in (self.open_btn,self.mode,self.speed):
            widget.setEnabled(idle)
        for widget in (self.slider,self.canvas,self.draw,self.scan_btn,self.auto_btn,self.corner,self.review_btn):
            widget.setEnabled(loaded)
        self.prev.setEnabled(loaded and self.index > 0)
        self.next.setEnabled(loaded and self.index < self.total-1)
        self.table.setEnabled(loaded)
        self.restore.setEnabled(loaded)
        self.save.setEnabled(loaded and bool(self.tracks))
        self.all_btn.setEnabled(loaded and bool(self.tracks))
        self.han_btn.setEnabled(loaded and bool(self.tracks))
        self.backdrop.setEnabled(loaded and bool(self.tracks))
        self.use_output.setVisible(bool(self.queue_output and self.queue_output != self.path))
        self.use_output.setEnabled(loaded and bool(self.tracks))
        self.use_output.setToolTip(str(self.queue_output) if self.tracks else "Quét chữ trên video gốc trước khi đổi nền.")
        overlay = self._model()=="overlay"
        self.stabilize.setVisible(overlay)
        self.stabilize.setEnabled(loaded and overlay)
        self.touchup.setVisible(overlay)
        self.touchup.setEnabled(bool(t))
        self.localize_btn.setEnabled(loaded and (bool(self.tracks) or not overlay))
        self.auto_btn.setEnabled(loaded and not overlay)
        if overlay:
            active = sum(t.action=="replace" or (t.action=="erase" and t.touchup) for t in self.tracks)
        for widget in (self.keep,self.erase,self.replace,self.protect_btn):
            widget.setEnabled(loaded and bool(rows))
        self.translate.setEnabled(loaded and any(self.tracks[i].action!="protect" and self.tracks[i].text.strip() and not self.tracks[i].vi.strip()
                                                 for i in rows))
        for widget in (self.source,self.vi,self.style,self.start_btn,self.end_btn,self.face,self.outline,self.ink_btn):
            widget.setEnabled(bool(t))
        self.sample_btn.setEnabled(bool(t and t.start<=self.index<=t.end))
        self.color.setEnabled(bool(t))
        self.undo.setEnabled(bool(t and self.index in t.corrections))
        self.span.setText(f"{t.start+1} – {t.end+1} / {self.total}" if t else "")
        self.export_btn.setEnabled(loaded and active > 0 and not missing)
        self.preview.setEnabled(loaded and (self.canvas.result or (active > 0 and not missing)))
        self.cancel.setVisible(not idle)
        self.cancel.setEnabled(not idle and not self.stop.is_set())
        self.bar.setVisible(not idle)

    def _notice(self, msg):
        self.status.setText(msg)
        InfoBar.warning("Chữ động", msg, parent=self, duration=4500)

    def _confirm(self, title, body):
        box = MessageBox(title, body, self.window())
        box.yesButton.setText("Tiếp tục")
        box.cancelButton.setText("Hủy")
        return box.exec()

    def _save(self):
        path, _ = FolderMemoryDialog.getSaveFileName(
            self, "Lưu bản nháp chữ động", default_filename=Path(self.path).stem+".sakai.json",
            filter_str="Bản nháp (*.json)", category="dynamic_text")
        if path:
            try:
                jobs.save_draft(path, self.path, self.processing_tracks(), mode=self._model())
                self.dirty = False
                self.status.setText(f"Đã lưu bản nháp {Path(path).name}")
            except Exception as exc:
                self._notice(str(exc))

    def _restore(self):
        path, _ = FolderMemoryDialog.getOpenFileName(
            self, "Mở bản nháp chữ động", filter_str="Bản nháp (*.json)", category="dynamic_text")
        if path:
            try:
                tracks,mode = jobs.load_draft(path, self.path, self.total, with_mode=True)
            except Exception as exc:
                self._notice(f"Không mở được bản nháp. {exc}")
                return
            if self.dirty and not self._confirm("Mở bản nháp?", "Các chỉnh sửa chưa lưu sẽ mất."):
                return
            if mode in MODELS:
                self.mode.setCurrentIndex(MODELS.index(mode))
            self._show_tracks(tracks)
            self.dirty = False
            self.status.setText(f"Đã mở bản nháp {Path(path).name}")

    def _open(self):
        path, _ = FolderMemoryDialog.getOpenFileName(self, "Mở video", filter_str="Video (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)", category="video")
        if path and self.load_video(path):
            self.videoOpened.emit(self.source_path)

    def load_video(self, path):
        if self.stop is not None:
            return
        try:
            frame, fps, total = jobs.read_frame(path, 0)
        except Exception as exc:
            self._notice(str(exc))
            return
        if self.dirty and not self._confirm("Mở video khác?", "Các chỉnh sửa chữ của video hiện tại sẽ mất."):
            return
        self.timer.stop()
        self.source_path = str(path)
        self.shared_protection = []
        self.queue_output = None
        self.path, self.fps, self.total = self.source_path, fps, total
        if self._model()=="overlay":
            self.mode.setCurrentIndex(MODELS.index("compact"))
        self.slider.setRange(0,total-1)
        self.index, self.raw = 0, frame
        self._jump(0)
        self._show_tracks([])
        self.dirty = False
        self.status.setText(f"{Path(path).name} · {total} khung · {fps:.2f} hình/giây")
        self.status.setToolTip(str(path))
        return True

    def processing_tracks(self):
        return self.tracks + self.shared_protection if self.shared_protection else self.tracks

    def _original(self, *_):
        if self.raw is not None:
            self.canvas.index = self.index
            self.canvas.display(self.raw)
            self.preview.setText("Xem kết quả")
            self.clock.setText(f"{timecode(self.index,self.fps)} · {self.index+1}")

    def _mode_changed(self,*_):
        self.note.setText("Chèn bản dịch trên nền sạch. Bật Xóa sót cho vùng còn chữ gốc."
                          if self._model()=="overlay" else
                          "Việt hóa sẽ dịch và chèn chữ theo các mốc. Nếu chưa có mốc, ứng dụng tự quét.")
        self._original()
        self._sync()

    def _seek_later(self, value):
        self.clock.setText(timecode(value,self.fps))
        self.timer.start(80)

    def _seek(self):
        self._jump(self.slider.value())

    def _jump(self, index):
        if not self.path or self.stop is not None:
            return
        self.timer.stop()
        i = min(max(0,index),self.total-1)
        try:
            if self.index != i:
                self.raw = jobs.read_frame(self.path,i)[0]
                self.index = i
        except Exception as exc:
            self._notice(str(exc))
        # Fluent repositions the thumb from valueChanged. Cancel only the
        # deferred read, so a programmatic jump updates the thumb as well.
        self.slider.setValue(self.index)
        self.timer.stop()
        self._original()
        self._sync()

    def _populate_row(self, i):
        t = self.tracks[i]
        for col, value in enumerate((timecode(t.start,self.fps),t.vi if t.action=="replace" and t.vi else t.text,
                                     "Xóa sót" if t.touchup and t.action=="erase" else ACTIONS[t.action])):
            item = self.table.item(i,col)
            if item is None:
                item = QTableWidgetItem()
                self.table.setItem(i,col,item)
            item.setText(value)
            item.setToolTip(f"{t.text} → {t.vi}" if t.vi else t.text)

    def _show_tracks(self, tracks):
        self.tracks = self.canvas.tracks = tracks
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(tracks))
        for i in range(len(tracks)):
            self._populate_row(i)
        self.table.blockSignals(False)
        self.canvas.drawing = False
        self.draw.setText("Khoanh thêm")
        self.timer.stop()
        self._original()
        if tracks:
            self._select(0)
        else:
            self._selection()

    def _select(self, row):
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row,0))
        self._selection()

    def _select_chinese(self):
        selection = QItemSelection()
        model = self.table.model()
        count = 0
        for i,t in enumerate(self.tracks):
            if t.action=="protect" or not dt.is_chinese(t.text) or dt.ambiguous_glyph(t.text):
                continue
            q = t.quad(t.start)
            if self.corner.isChecked() and dt.logo_corner(q,self.raw.shape):
                continue
            selection.select(model.index(i,0),model.index(i,2))
            count += 1
        self.table.selectionModel().select(selection, QItemSelectionModel.ClearAndSelect)
        self.status.setText(f"Đã chọn {count} cụm chữ Trung. "
                            "Kiểm tra vùng chọn rồi bấm Xóa hoặc Dịch.")

    def _selection(self):
        rows = self._rows()
        self.canvas.selected = rows[0] if len(rows)==1 else -1
        t = self._current()
        self.source.setText(t.text if t else "")
        self.vi.setText(t.vi if t else "")
        self.touchup.setChecked(bool(t and t.touchup))
        self.outline.setChecked(bool(t and t.outline))
        self.face.blockSignals(True)
        self.face.setCurrentIndex(list(dt.FACES).index(t.face) if t else 0)
        self.face.blockSignals(False)
        self.ink_btn.setToolTip(t.ink if t and t.ink else "Chọn màu chữ")
        self.color.blockSignals(True)
        if t and t.ink:
            self.color.setPlaceholderText(t.ink.upper())
            self.color.setCurrentIndex(-1)
        else:
            self.color.setCurrentIndex(int(bool(t and not t.light)))
        self.color.blockSignals(False)
        self.style.blockSignals(True)
        self.style.setCurrentIndex(list(STYLES).index(t.style) if t and t.style in STYLES else 0)
        self.style.blockSignals(False)
        if t and t.quad(self.index) is None:
            self._jump(t.start)
        self.canvas.update()
        self._sync()

    def _locate(self, row, col):
        if col == 0:
            self._jump(self.tracks[row].start)

    def _modified(self):
        self.dirty = True
        if self.canvas.result:
            self._original()
        for i in self._rows():
            self._populate_row(i)
        self.canvas.update()
        self._sync()

    def _source_changed(self, text):
        self._current().text = text
        self._modified()

    def _vi_changed(self, text):
        t = self._current()
        t.vi = text
        t.action = "replace"
        self._modified()

    def _style_changed(self, index):
        if self._current():
            self._current().light = index == 0
            self._current().ink = ""
            self._modified()

    def _face_changed(self,index):
        if self._current():
            self._current().face = list(dt.FACES)[index]
            self._modified()

    def _outline_changed(self,checked):
        self._current().outline = checked
        self._modified()

    def _ink(self):
        t = self._current()
        color = QColorDialog.getColor(QColor(t.ink or ("white" if t.light else "black")),self,"Chọn màu chữ")
        if color.isValid():
            dt.set_ink(t,color.getRgb()[:3])
            self._selection()
            self._modified()

    def _sample(self):
        t = self._current()
        frame = self.raw
        if self._model()=="overlay":
            path,_ = FolderMemoryDialog.getOpenFileName(self,"Chọn video gốc có chữ",
                        filter_str="Video (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)",category="video")
            if not path:
                return
            try:
                frame,fps,total = jobs.read_frame(path,self.index)
                if frame.shape!=self.raw.shape or total!=self.total or abs(fps-self.fps)>.001:
                    raise ValueError("Video gốc không khớp với nền.")
            except Exception as exc:
                self._notice(str(exc))
                return
        rgb = dt.sample_ink(frame,t.quad(self.index))
        if rgb is None:
            self._notice("Khó phân biệt màu chữ và nền. Hãy chọn màu thủ công.")
            return
        dt.set_ink(t,rgb)
        self._selection()
        self._modified()
        self.status.setText(f"Đã lấy màu {t.ink} cho cả cụm chữ.")

    def _graphic_changed(self,index):
        if self._current():
            self._current().style = list(STYLES)[index]
            self._modified()

    def _touchup(self,checked):
        t = self._current()
        if t:
            t.touchup = checked
            if checked and t.action=="keep":
                t.action="erase"
            self._modified()

    def _action(self, action):
        for i in self._rows():
            self.tracks[i].action = action
        self._modified()

    def _drawing(self):
        self._original()
        self.canvas.drawing = not self.canvas.drawing
        self.draw.setText("Hủy khoanh" if self.canvas.drawing else "Khoanh thêm")
        self.status.setText("Kéo chuột tạo vùng mới rồi đặt khung cuối." if self.canvas.drawing else "Đã hủy khoanh.")

    def _add(self, q):
        t = dt.Track("", {self.index:q}, action="erase",touchup=self._model()=="overlay")
        self.tracks.append(t)
        self.table.setRowCount(len(self.tracks))
        self._populate_row(len(self.tracks)-1)
        self.canvas.drawing = False
        self.draw.setText("Khoanh thêm")
        self._select(len(self.tracks)-1)
        self._modified()
        self.status.setText("Vùng mới có hiệu lực một khung. Kéo thanh thời gian rồi bấm Đặt cuối để kéo dài.")

    def _trim(self, start):
        t = self._current()
        lo,hi = (self.index,t.end) if start else (t.start,self.index)
        if lo > hi:
            self._notice("Khung đầu phải đứng trước hoặc trùng khung cuối.")
            return
        if lo < t.keys[0]:
            t.samples[lo] = t.samples[t.keys[0]].copy()
        if hi > t.keys[-1]:
            t.samples[hi] = t.samples[t.keys[-1]].copy()
        t.keys = sorted(t.samples)
        t.start,t.end = lo,hi
        self._modified()

    def _reset_point(self):
        self._current().corrections.pop(self.index, None)
        self._modified()

    def _scan(self):
        if self.dirty and not self._confirm("Quét lại video?", "Kết quả mới sẽ thay danh sách và các chỉnh sửa hiện tại."):
            return
        mode = self.speed.currentIndex()
        step = (5,1,10,6)[mode]
        path = self.path
        self._run("scan", lambda stop, report: jobs.scan(path,step,stop,report,mode==3))

    def _review(self):
        self._seek()
        source,tracks,center = self.path,self.tracks,self.index
        protect,overlay = self.corner.isChecked(),self._model()=="overlay"
        self._run("review",lambda stop,report:auto.review_segment(
            source,tracks,center,stop,report,protect_corner=protect,overlay=overlay))

    def _translate(self):
        rows = [i for i in self._rows() if self.tracks[i].action!="protect" and self.tracks[i].text.strip() and not self.tracks[i].vi.strip()]
        config = load_translation_api_config()
        if not config:
            self._notice("Hãy lưu cấu hình trong thẻ Dịch phụ đề hoặc nhập tiếng Việt trực tiếp.")
            return
        provider = "Google Dịch" if config.get("engine_type")=="google" else config.get("provider_name","")
        if not self._confirm("Dịch sang tiếng Việt?", f"Dùng {provider} cho {len(rows)} dòng chữ Trung đã chọn. Dịch vụ trực tuyến sẽ nhận nội dung chữ. Bản dịch đã có được giữ nguyên."):
            return
        texts = [self.tracks[i].text for i in rows]
        self._run("translate", lambda stop, report: (rows,jobs.translate(texts,config,stop,report)))

    def _preview(self):
        if self.canvas.result:
            self._original()
            return
        self._seek()
        raw, tracks, index, lama = self.raw, self.processing_tracks(), self.index, self._model()
        self._run("preview", lambda stop, report: jobs.preview(raw,tracks,index,lama,stop))

    def _quality(self):
        """Mô hình phục hồi nền của các bước tự động."""
        return "video" if self._model()=="video" else "compact"

    def _model(self):
        return MODELS[self.mode.currentIndex()]

    def _use_output(self):
        if self.queue_output and self.tracks and self.stop is None:
            self._apply_backdrop(self.queue_output)

    def _backdrop(self):
        path,_ = FolderMemoryDialog.getOpenFileName(self,"Mở video đã xóa chữ",
            filter_str="Video (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)",category="video")
        if path:
            self._apply_backdrop(path)

    def _apply_backdrop(self, path):
        try:
            frame,fps,total = jobs.read_frame(path,self.index)
            if total!=self.total or abs(fps-self.fps)>.001 or frame.shape!=self.raw.shape:
                raise ValueError("Nền phải cùng kích thước, số khung và tốc độ với video gốc.")
        except Exception as exc:
            self._notice(str(exc))
            return
        self.path,self.raw = str(path),frame
        self.mode.setCurrentIndex(MODELS.index("overlay"))
        self._modified()
        self._original()
        self.status.setText(f"Đã đổi nền sang {Path(path).name}. Bấm Việt hóa tự động để chèn bản dịch.")
        self.status.setToolTip(str(path))

    def _localize(self):
        path,tracks = self.path,self.tracks
        overlay,protect = self._model()=="overlay",self.corner.isChecked()
        active = [t for t in tracks if t.action in ("replace","erase") and not (t.action=="erase" and t.touchup)]
        if tracks and not active:
            self._notice("Các dòng đều đang đặt Giữ. Chọn dòng cần dịch rồi bấm Việt hóa.")
            return
        config = {}
        if not tracks or any(t.text.strip() and not t.vi.strip() for t in active):
            config = load_translation_api_config()
            if not config:
                self._notice("Hãy lưu cấu hình tại Dịch phụ đề hoặc nhập bản dịch trước.")
                return
            provider = config.get("provider_name") or config.get("engine_type","")
            scope = "Quét toàn video" if not tracks else f"Dùng {len(active)} vùng Xóa và Việt hóa"
            if not self._confirm("Dịch và chèn tiếng Việt?",
                    f"{scope}. Dùng {provider} cho phần chưa dịch. Dịch vụ trực tuyến sẽ nhận nội dung chữ. "
                    "Bản dịch có sẵn được giữ lại. Video và nháp sẽ được lưu cạnh nhau."):
                return
        dest,_ = FolderMemoryDialog.getSaveFileName(self,"Xuất video tiếng Việt",
            default_filename=Path(path).stem+"_vi.mp4",filter_str="Video (*.mp4)",category="video")
        if dest:
            self.auto_draft = draft = auto.draft_path(dest)
            tracks = self.processing_tracks()
            stabilize,quality = overlay and self.stabilize.isChecked(),self._quality()
            self._run("localize",lambda stop,report:auto.localize(path,dest,tracks,config,stop,report,
                      draft=draft,protect_corner=protect,overlay=overlay,stabilize=stabilize,quality=quality))

    def _auto(self):
        kept = sum(t.action=="keep" for t in self.tracks)
        if self.tracks and not self._confirm("Quét bổ sung và xóa chữ Trung?",
                f"Bỏ qua {kept} dòng đang đặt Giữ. Để xóa các dòng này, hãy hủy và đổi chúng sang Xóa trước. "
                "Các vùng Xóa và Việt hóa sẽ dùng mốc hiện có để xóa, không chèn bản dịch. "
                "Kết quả được lưu thành bản nháp mới."):
            return
        path = self.path
        dest,_ = FolderMemoryDialog.getSaveFileName(
            self,"Xóa chữ Trung",default_filename=Path(path).stem+"_xoa.mp4",
            filter_str="Video (*.mp4)",category="video")
        if not dest:
            return
        protect,tracks,quality = self.corner.isChecked(),self.processing_tracks(),self._quality()
        self.auto_draft = draft = auto.draft_path(dest)
        self._run("auto",lambda stop,report: auto.run(path,dest,tracks,stop,report,
                                                      protect_corner=protect,draft=draft,quality=quality))

    def _export(self):
        dest, _ = FolderMemoryDialog.getSaveFileName(self, "Xuất video", default_filename=Path(self.path).stem+"_vi.mp4",
                                                       filter_str="Video (*.mp4)", category="video")
        if dest:
            path, tracks, lama = self.path, self.processing_tracks(), self._model()
            stabilize = lama=="overlay" and self.stabilize.isChecked()
            self._run("export", lambda stop, report: jobs.export(path,dest,tracks,lama,stop,report,stabilize=stabilize))

    def _run(self, task, worker):
        if self.stop is not None:
            return
        self.timer.stop()
        self.stop = stop = threading.Event()
        self.bar.setRange(0,100 if task=="translate" else self.total)
        self.bar.setValue(0)
        self.status.setText({"review":"Đang rà từng khung quanh vị trí hiện tại…",
                             "localize":"Đang chuẩn bị bản dịch và vị trí chữ…",
                             "auto":"Đang chuẩn bị quét hai chiều và xóa…",
                             "scan":"Đang nạp nhận diện chữ…", "translate":"Đang dịch…",
                             "preview":"Đang dựng khung xem trước…", "export":"Đang chuẩn bị video…"}[task])
        self._sync()
        def work():
            value, error = None, ""
            try:
                value = worker(stop,self.progress.emit)
            except dt.Cancelled:
                error = "cancel"
            except Exception as exc:
                error = str(exc) or "Không thể hoàn tất tác vụ."
            try:
                self.finished.emit(task,value,error)
            except RuntimeError:
                pass
        threading.Thread(target=work,daemon=True).start()

    @Slot(int,str)
    def _progress(self,n,msg):
        if self.stop is not None and not self.stop.is_set():
            self.status.setText(msg)
            self.bar.setValue(n)

    @Slot(str,object,str)
    def _finished(self,task,value,error):
        cancelled = self.stop is not None and self.stop.is_set()
        self.stop = None
        if error == "cancel" or (cancelled and not (task in ("export","auto","localize") and value)):
            self.status.setText("Đã dừng. Các chỉnh sửa trước đó được giữ nguyên.")
        elif error:
            self._notice(error)
        elif task in ("auto","localize"):
            dest,draft,tracks = value
            if task=="auto" or self._model()!="overlay":
                self.mode.setCurrentIndex(MODELS.index(self._quality()))
            self._show_tracks([t for t in tracks if not t.shared])
            self.dirty = False
            self.status.setText(f"Đã xuất {Path(dest).name} · Bản nháp {Path(draft).name}")
            self.status.setToolTip(str(dest)+"\n"+str(draft))
            InfoBar.success("Đã Việt hóa" if task=="localize" else "Đã xóa chữ Trung",Path(dest).name,parent=self)
        elif task=="review":
            if value:
                self._show_tracks(value+self.tracks)
                self.dirty = True
                self.status.setText(f"Thêm {len(value)} vùng nghi sót ở đầu danh sách. "
                                    "Đang đặt Giữ. Chọn Xóa nếu đã có bản dịch ở vị trí này, hoặc Việt hóa.")
            else:
                self.status.setText("Không phát hiện thêm chữ trong đoạn vừa rà. Có thể dùng Khoanh thêm.")
        elif task=="scan":
            self._show_tracks(value)
            self.dirty = False
            self.status.setText(f"Tìm thấy {len(value)} cụm. Chọn các dòng cần xóa hoặc dịch." if value else
                                "Không phát hiện chữ. Thử quét từng khung hoặc khoanh thêm.")
        elif task=="translate":
            rows, translations = value
            for i in rows:
                t = self.tracks[i]
                t.vi = translations[t.text]
                t.action = "replace"
            self._selection()
            self._modified()
            self.status.setText(f"Đã dịch {len(rows)} dòng. Kiểm tra bản dịch trước khi xuất.")
        elif task=="preview":
            self.canvas.display(value,True)
            self.preview.setText("Xem gốc")
            self.status.setText("Kết quả tại khung hiện tại, trước khi nén video.")
        elif task=="export":
            self.status.setText(f"Đã lưu {value}")
            InfoBar.success("Xuất video hoàn tất",Path(value).name,parent=self)
        if task in ("auto","localize") and not value and self.auto_draft and self.auto_draft.exists():
            self.status.setText(self.status.text()+f" Đã lưu nháp {self.auto_draft.name}")
            self.status.setToolTip(str(self.auto_draft))
        self._sync()

    def _cancel(self):
        if self.stop is not None:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.status.setText("Đang dừng…")

    def closeEvent(self,event):
        self.timer.stop()
        self._cancel()
        super().closeEvent(event)
