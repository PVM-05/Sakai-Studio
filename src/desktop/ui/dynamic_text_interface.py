"""Interactive moving text editor in the Tools hub."""
from __future__ import annotations

import threading
from copy import copy
from pathlib import Path

import torch  # noqa: F401
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, Slot, QRectF, QPointF, QTimer, QItemSelection, QItemSelectionModel
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (QWidget, QFormLayout, QHBoxLayout, QVBoxLayout, QAbstractItemView,
                               QHeaderView, QTableWidgetItem, QSizePolicy, QColorDialog)
from qfluentwidgets import (BodyLabel, CaptionLabel, CardWidget, CheckBox, ComboBox, FluentIcon,
                            InfoBar, LineEdit, MessageBox, ProgressBar, PushButton,
                            Slider, TableWidget, TransparentPushButton)

from src.ai_engines import text_strokes
from src.core import dynamic_text as dt, dynamic_text_auto as auto
from src.core import dynamic_text_video as jobs
from src.core.tools.folder_memory import FolderMemoryDialog
from src.core.tools import text_draft
from src.desktop.ui.component.design import Fold, MoreToolButton, ToolFlow
from src.desktop.ui.translation_interface import load_translation_api_config

ACTIONS = {"keep": "Giữ", "erase": "Xóa", "replace": "Việt hóa", "protect":"Bảo vệ"}
MODELS = (False,True,"compact","overlay","video")
SCOPES = {"chinese":"Chữ Trung và dòng dịch","subtitle":"Chỉ phụ đề phía dưới","all":"Mọi chữ"}
STYLES = {"plain":"Chữ thường","fade":"Hiện dần","gold":"Giữ vật tối phía trước",
          "tag":"Chữ thu nhỏ","vertical":"Xoay dọc","fadeout":"Mờ dần","dissolve":"Hiện rồi mờ"}


def default_model():
    """Trên GPU NVIDIA, chế độ đẹp nhất chạy lâu gần bằng chế độ tiết kiệm nhưng ít nháy hơn."""
    return "video" if torch.cuda.is_available() else "compact"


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
        p.setBrush(QColor("#000000"))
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
    busyChanged = Signal(bool)
    taskEnded = Signal(str, object, str)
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
        self.sessions = {}  # Danh sách chữ của các video khác trong hàng đợi
        self.translating = True
        self._busy = False
        self.draft_timer = QTimer(self)
        self.draft_timer.setSingleShot(True)
        self.draft_timer.setInterval(3000)
        self.draft_timer.timeout.connect(self.keep_draft)
        self._build()
        self.progress.connect(self._progress)
        self.finished.connect(self._finished)
        self._sync()

    def _build(self):
        """Tạo khung hình, thanh công cụ, danh sách chữ và dòng trạng thái.

        Màn hình Xóa phụ đề đặt từng phần này vào bố cục chung của nó.
        """
        def row(parent):
            lay = QHBoxLayout()
            lay.setSpacing(6)
            parent.addLayout(lay)
            return lay

        def button(lay, label, callback, icon=None, kind=PushButton):
            btn = kind(self)
            btn.setText(label)
            if icon is not None:
                btn.setIcon(icon)
            btn.clicked.connect(callback)
            lay.addWidget(btn)
            return btn

        def combo(lay, items, tip=""):
            box = ComboBox(self)
            box.addItems(items)
            box.setMinimumWidth(90)
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            box.setToolTip(tip)
            lay.addWidget(box, 1)
            return box

        self.canvas = TextCanvas(self)
        self.canvas.picked.connect(self._select)
        self.canvas.added.connect(self._add)
        self.canvas.changed.connect(self._modified)

        # Thanh công cụ dưới khung hình
        self.tools = CardWidget(self)
        body = QVBoxLayout(self.tools)
        body.setContentsMargins(10, 6, 10, 8)
        body.setSpacing(4)
        flow = ToolFlow()
        body.addLayout(flow)

        def tool(label, callback, icon, tip):
            btn = button(flow, label, callback, icon, TransparentPushButton)
            btn.setToolTip(tip)
            return btn

        self.scan_btn = tool("Quét chữ", self._scan, FluentIcon.SEARCH,
                             "Quét toàn video và lập danh sách chữ để bạn xem lại trước khi chạy.")
        self.draw = tool("Khoanh thêm", self._drawing, FluentIcon.ADD, "Tự khoanh vùng chữ mà bước quét bỏ sót")
        self.review_btn = tool("Rà chữ sót", self._review, FluentIcon.ZOOM_IN,
                               "Đọc từng khung từ một giây trước đến một giây sau vị trí này. Giữ các mốc đã chỉnh.")
        self.prev = tool("Khung trước", lambda: self._jump(self.index-1), FluentIcon.LEFT_ARROW, "Lùi một khung")
        self.next = tool("Khung sau", lambda: self._jump(self.index+1), FluentIcon.RIGHT_ARROW, "Tới một khung")
        self.start_btn = tool("Đặt đầu", lambda: self._trim(True), FluentIcon.FLAG,
                              "Cụm chữ đang chọn bắt đầu từ khung này")
        self.end_btn = tool("Đặt cuối", lambda: self._trim(False), FluentIcon.CHECKBOX,
                            "Cụm chữ đang chọn kết thúc tại khung này")
        self.undo = tool("Bỏ mốc", self._reset_point, FluentIcon.CANCEL, "Bỏ điều chỉnh vị trí tại khung này")
        self.restore = tool("Mở nháp", self._restore, FluentIcon.FOLDER, "Mở danh sách chữ đã lưu của video này")
        self.save = tool("Lưu nháp", self._save, FluentIcon.SAVE, "Lưu danh sách chữ, mốc và bản dịch ra tệp")
        self.more_tools = MoreToolButton("Công cụ khác", (
            self.review_btn, self.start_btn, self.end_btn, self.undo, self.restore, self.save), self)
        flow.addWidget(self.more_tools)
        info = row(body)
        self.hint = CaptionLabel("Kéo khung để di chuyển, kéo từng góc để chỉnh phối cảnh.", self)
        self.hint.setWordWrap(True)
        info.addWidget(self.hint, 1)
        self.span = CaptionLabel("", self)
        info.addWidget(self.span)
        self.clock = CaptionLabel("00:00.000", self)
        info.addWidget(self.clock)
        self.slider = Slider(Qt.Horizontal, self)
        self.slider.setRange(0,0)
        self.slider.valueChanged.connect(self._seek_later)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._seek)

        # Danh sách chữ và cách xử lý từng cụm
        self.panel = CardWidget(self)
        b = QVBoxLayout(self.panel)
        b.setContentsMargins(16, 14, 16, 14)
        b.setSpacing(8)
        def new_form(parent):
            form = QFormLayout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            form.setSpacing(8)
            parent.addLayout(form)
            return form

        def group(parent):
            box = QWidget(self)
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(8)
            parent.addWidget(box)
            return box, lay

        # Chỉ loại chữ là lựa chọn ai cũng cần, cách quét và phục hồi nền nằm trong mục Tinh chỉnh
        basic_form = new_form(b)
        fine_tuning = QWidget(self)
        fine = QVBoxLayout(fine_tuning)
        fine.setContentsMargins(0, 0, 0, 0)
        fine.setSpacing(8)
        form = new_form(fine)
        holder = QHBoxLayout()
        self.mode = combo(holder, ["Nhanh · OpenCV", "Chi tiết · LaMa", "LaMa tiết kiệm", "Chỉ chèn chữ", "Đẹp nhất · ProPainter"],
                          "Đẹp nhất xử lý nhiều khung liền nhau để nền không nháy và giữ chi tiết, cần GPU NVIDIA và chạy lâu hơn. "
                          "LaMa tiết kiệm phục hồi từng vùng ở kích thước nhỏ để giảm bộ nhớ. "
                          "Chỉ chèn chữ dùng cho video đã xóa chữ gốc.")
        self.mode.setCurrentIndex(MODELS.index(default_model()))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow(BodyLabel("Phục hồi nền:", self), holder)
        holder = QHBoxLayout()
        self.scope = combo(holder, list(SCOPES.values()),
                           "Dòng dịch là dòng nằm sát chữ Trung, ví dụ phụ đề song ngữ. "
                           "Chỉ phụ đề phía dưới tự tìm hàng phụ đề của từng video, giữ nguyên biểu trưng, biển hiệu và chữ trên quần áo, đồng thời chạy nhanh hơn.")
        basic_form.addRow(BodyLabel("Chữ cần xử lý:", self), holder)
        holder = QHBoxLayout()
        self.speed = combo(holder, ["Quét mỗi 5 khung", "Quét từng khung", "Quét mỗi 10 khung", "Bám hai chiều"],
                           "Áp dụng cho nút Quét chữ. Bám hai chiều đọc chữ mỗi 6 khung rồi dò tới và lui giữa các mốc. "
                           "Chọn quét từng khung nếu chữ nhỏ hoặc chỉ lóe lên.")
        self.speed.setCurrentIndex(3)
        form.addRow(BodyLabel("Cách quét:", self), holder)
        self.corner = CheckBox("Bỏ qua góc trên trái",self)
        self.corner.setChecked(True)
        self.corner.setToolTip("Bỏ qua chữ mới nhận diện trong vùng thường có logo. Áp dụng cả khi chọn Chữ Trung.")
        fine.addWidget(self.corner)
        self.stabilize = CheckBox("Ổn định nền",self)
        self.stabilize.setToolTip("Khi xuất, so sánh khung trước và sau để giảm nháy trong vùng chữ trên nền đã xóa. Xem trước một khung không áp dụng bộ lọc này.")
        fine.addWidget(self.stabilize)
        self.careful = CheckBox("Giữ chi tiết kỹ",self)
        self.no_careful = text_strokes.problem()
        self.careful.setToolTip(self.no_careful or "Dùng thêm mô hình tách nét chữ để giữ ngôi sao, hình vẽ và viền biển hiệu nằm sát chữ. "
                                "Xuất lâu hơn và cần GPU NVIDIA.")
        fine.addWidget(self.careful)
        b.addWidget(Fold("Tinh chỉnh", fine_tuning, self))
        self.note = CaptionLabel("", self)
        self.note.setWordWrap(True)
        b.addWidget(self.note)

        # Danh sách chỉ hiện khi đã có chữ, phần sửa chỉ hiện khi đang chọn dòng
        self.list_box, listing = group(b)
        self.count = BodyLabel("Chưa có cụm chữ", self)
        self.count.setWordWrap(True)
        listing.addWidget(self.count)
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
        self.table.setMinimumHeight(150)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.cellClicked.connect(self._locate)
        self.table.setToolTip("Bấm vào thời gian để đến đầu đoạn. Giữ Ctrl hoặc Shift để chọn nhiều dòng.")
        listing.addWidget(self.table,1)
        picks = row(listing)
        self.all_btn = button(picks,"Chọn hết",self.table.selectAll)
        self.han_btn = button(picks,"Chọn chữ Trung",self._select_chinese)
        self.han_btn.setToolTip("Chọn các dòng chứa chữ Hán theo tùy chọn bỏ qua góc trên trái. "
                                "Bỏ qua ký tự đơn dễ nhầm với hình ảnh.")
        self.edit_box, edit = group(listing)
        actions = row(edit)
        self.keep = button(actions,"Giữ",lambda: self._action("keep"))
        self.erase = button(actions,"Xóa",lambda: self._action("erase"))
        self.replace = button(actions,"Việt hóa",lambda: self._action("replace"))
        self.protect_btn = button(actions,"Bảo vệ",lambda:self._action("protect"))
        self.protect_btn.setToolTip("Giữ nguyên hình ảnh đầu vào trong vùng này, kể cả khi có vùng xóa chồng lên.")
        self.source = LineEdit(self)
        self.source.setPlaceholderText("Chữ gốc · có thể sửa khi nhận diện sai")
        self.source.textEdited.connect(self._source_changed)
        edit.addWidget(self.source)

        # Chỉ dùng khi chèn tiếng Việt
        self.translation_box = QWidget(self)
        c = QVBoxLayout(self.translation_box)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(8)
        self.vi = LineEdit(self)
        self.vi.setPlaceholderText("Bản dịch · dùng dấu | để ngắt dòng")
        self.vi.textEdited.connect(self._vi_changed)
        c.addWidget(self.vi)
        self.translate = button(row(c),"Dịch các dòng đã chọn",self._translate,FluentIcon.LANGUAGE)
        self.translate.setToolTip("Chỉ dịch dòng chưa có bản dịch. Dùng cấu hình đã lưu ở thẻ Dịch phụ đề.")
        style_box = QWidget(self)
        look = QVBoxLayout(style_box)
        look.setContentsMargins(0, 0, 0, 0)
        look.setSpacing(8)
        c.addWidget(Fold("Kiểu chữ", style_box, self))
        styles = row(look)
        self.style = combo(styles, list(STYLES.values()),
                           "Chỉ chèn chữ, giữ nền cảnh. Dùng dấu | có khoảng trắng hai bên để xuống dòng.")
        self.style.currentIndexChanged.connect(self._graphic_changed)
        self.face = combo(styles, ["Segoe đậm","Segoe thường","Times đậm","Arial hẹp","Consolas","Arial đậm"])
        self.face.currentIndexChanged.connect(self._face_changed)
        colors = row(look)
        self.color = combo(colors, ["Chữ trắng", "Chữ đen"])
        self.color.currentIndexChanged.connect(self._style_changed)
        self.ink_btn = button(colors,"Màu",self._ink)
        self.sample_btn = button(colors,"Lấy màu",self._sample)
        self.sample_btn.setToolTip("Ước lượng màu nét chữ ở khung hiện tại. Dùng video gốc khi nền đã sạch.")
        marks = row(look)
        self.outline = CheckBox("Viền chữ",self)
        self.outline.clicked.connect(self._outline_changed)
        marks.addWidget(self.outline)
        self.touchup = CheckBox("Xóa sót",self)
        self.touchup.setToolTip("Dùng OpenCV xóa lại vùng này trên nền đã xử lý, trước khi chèn chữ.")
        self.touchup.clicked.connect(self._touchup)
        marks.addWidget(self.touchup)
        marks.addStretch()
        backs = row(listing)
        self.backdrop = button(backs,"Dùng nền đã xóa",self._backdrop,FluentIcon.VIDEO)
        self.backdrop.setToolTip("Mở video đã xóa cùng thời lượng và kích thước, giữ lại vị trí và bản dịch.")
        self.use_output = button(backs, "Dùng kết quả xóa", self._use_output)
        self.use_output.hide()
        edit.addWidget(self.translation_box)
        b.addStretch(1)

        # Các lệnh chính
        self.commands = QWidget(self)
        main = QHBoxLayout(self.commands)
        self.preview = button(main, "Xem kết quả", self._preview, FluentIcon.VIEW)

        self.status = BodyLabel("Chọn video rồi bấm Chạy, hoặc quét chữ để xem lại từng dòng trước.", self)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.bar = ProgressBar(self)

        layout = QVBoxLayout(self)
        for part in (self.canvas, self.slider, self.tools, self.panel, self.commands, self.status, self.bar):
            layout.addWidget(part)
        self.set_translating(True)

    def set_translating(self, on):
        """Chọn mục tiêu của danh sách: chỉ xóa, hoặc xóa rồi chèn tiếng Việt."""
        self.translating = on
        if not on and self._model()=="overlay":
            self._restore_backdrop()
        self.translation_box.setVisible(on)
        self.backdrop.setVisible(on)
        self.replace.setVisible(on)
        self._mode_changed()

    def _restore_backdrop(self):
        """Trở về video gốc khi không còn chèn chữ trên nền đã xóa."""
        self.mode.setCurrentIndex(MODELS.index(default_model()))
        if self.path != self.source_path:
            self.path, self.raw = self.source_path, jobs.read_frame(self.source_path,self.index)[0]
            self._original()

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
        self.count.setText("Chưa có cụm chữ" if not self.tracks else f"{len(self.tracks)} cụm · {active} xử lý"
                           + (f" · {missing} thiếu bản dịch" if self.translating else ""))
        for widget in (self.mode,self.speed,self.scope):
            widget.setEnabled(idle)
        for widget in (self.slider,self.canvas,self.draw,self.scan_btn,self.corner,self.review_btn):
            widget.setEnabled(loaded)
        self.list_box.setVisible(bool(self.tracks))
        self.edit_box.setVisible(bool(rows))
        for widget in (self.prev,self.next,self.hint,self.span,self.clock):
            widget.setVisible(bool(self.tracks))
        self.note.setVisible(not self.tracks or self._model()=="overlay")
        self.prev.setEnabled(loaded and self.index > 0)
        self.next.setEnabled(loaded and self.index < self.total-1)
        self.table.setEnabled(loaded)
        self.restore.setEnabled(loaded)
        self.save.setEnabled(loaded and bool(self.tracks))
        self.all_btn.setEnabled(loaded and bool(self.tracks))
        self.han_btn.setEnabled(loaded and bool(self.tracks))
        self.backdrop.setEnabled(loaded and bool(self.tracks))
        self.use_output.setVisible(bool(self.translating and self.queue_output and self.queue_output != self.path))
        self.use_output.setEnabled(loaded and bool(self.tracks))
        self.use_output.setToolTip(str(self.queue_output) if self.tracks else "Quét chữ trên video gốc trước khi đổi nền.")
        overlay = self._model()=="overlay"
        self.stabilize.setVisible(overlay)
        self.stabilize.setEnabled(loaded and overlay)
        self.careful.setVisible(not overlay)
        self.careful.setEnabled(loaded and not overlay and not self.no_careful)
        self.touchup.setVisible(overlay)
        self.touchup.setEnabled(bool(t))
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
        self.preview.setEnabled(loaded and (self.canvas.result or (active > 0 and not (missing and self.translating))))
        self.bar.setVisible(not idle)
        if self._busy == idle:
            self._busy = not idle
            self.busyChanged.emit(self._busy)

    def _notice(self, msg):
        self.status.setText(msg)
        InfoBar.warning("Xóa phụ đề", msg, parent=self.window(), duration=4500)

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

    def keep_draft(self):
        """Tự lưu danh sách chưa xuất vào thư mục dữ liệu của ứng dụng."""
        self.draft_timer.stop()
        if self.dirty and self.source_path and self.tracks:
            # Nền thay thế không được lưu kèm, nên khi mở lại dùng cách phục hồi mặc định
            text_draft.save(self.source_path, self.tracks, None if self._model()=="overlay" else self._model())
    def _stash(self):
        """Giữ danh sách chữ của video đang mở để quay lại không mất chỉnh sửa."""
        self.keep_draft()
        if self.source_path and self.tracks:
            self.sessions[self.source_path] = (self.tracks,self.path,self.mode.currentIndex(),self.dirty)
        else:
            self.sessions.pop(self.source_path,None)

    def unload(self):
        """Bỏ video khỏi khung hình khi hàng đợi không còn video để bám chữ."""
        if self.stop is not None or not self.source_path:
            return
        self._stash()
        self.timer.stop()
        self.path = self.source_path = ""
        self.shared_protection,self.queue_output,self.raw = [],None,None
        self.canvas.image = self.canvas.frame = None
        self._show_tracks([])
        self.canvas.update()
        self.dirty = False
        self.status.setText("Chọn video rồi bấm Chạy, hoặc quét chữ để xem lại từng dòng trước.")

    def load_video(self, path):
        if self.stop is not None:
            return
        try:
            frame, fps, total = jobs.read_frame(path, 0)
        except Exception as exc:
            self._notice(str(exc))
            return
        self._stash()
        self.timer.stop()
        self.source_path = str(path)
        self.shared_protection = []
        self.queue_output = None
        restored = False
        if self.source_path in self.sessions:
            tracks,backdrop,mode,dirty = self.sessions.pop(self.source_path)
        else:
            tracks,mode,dirty = text_draft.restore(self.source_path,total)
            backdrop,restored = self.source_path,bool(tracks)
            mode = MODELS.index(mode) if mode in MODELS and tracks else None
        if backdrop != self.source_path and not Path(backdrop).is_file():
            backdrop,mode = self.source_path,None
        self.path, self.fps, self.total = backdrop, fps, total
        if mode is not None:
            self.mode.setCurrentIndex(mode)
        elif self._model()=="overlay":
            self.mode.setCurrentIndex(MODELS.index(default_model()))
        self.slider.setRange(0,total-1)
        self.index, self.raw = 0, frame if backdrop==self.source_path else jobs.read_frame(backdrop,0)[0]
        self._jump(0)
        self._show_tracks(tracks)
        self.dirty = dirty
        self.status.setText(f"Đã mở lại {len(tracks)} cụm chữ của lần trước." if restored else
                            f"{Path(path).name} · {total} khung · {fps:.2f} hình/giây")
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
                          "Chưa quét thì ứng dụng tự quét khi bấm Chạy. Đã có danh sách thì chỉ xử lý các dòng trong danh sách.")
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
            if self.corner.isChecked() and dt.logo_corner(t.quad(t.start),self.raw.shape):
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
        self.draft_timer.start()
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
        t.action,t.companion = "replace",False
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
            if action=="replace":
                self.tracks[i].companion = False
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
        raw, tracks, index, lama = self.raw, self._goal_tracks(), self.index, self._model()
        careful = self._careful()
        self._run("preview", lambda stop, report: jobs.preview(raw,tracks,index,lama,stop,careful))

    def _scope(self):
        return list(SCOPES)[self.scope.currentIndex()]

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
        self.status.setText(f"Đã đổi nền sang {Path(path).name}. Bấm Chạy để chèn bản dịch.")
        self.status.setToolTip(str(path))

    def _goal_tracks(self):
        """Danh sách dùng để dựng hình. Khi chỉ xóa, bản dịch có sẵn không được chèn vào."""
        tracks = self.processing_tracks()
        if self.translating:
            return tracks
        tracks = [copy(t) for t in tracks]
        for t in tracks:
            if t.action=="replace":
                t.action = "erase"
        return tracks

    def problem(self):
        """Lý do chưa thể chạy với danh sách hiện có, hoặc chuỗi rỗng."""
        if self.tracks and not any(t.action in ("replace","erase") for t in self.tracks):
            return "Các dòng đều đang đặt Giữ. Chọn dòng cần xử lý rồi bấm " + ("Việt hóa." if self.translating else "Xóa.")
        if self._model()=="overlay" and not self.tracks:
            return "Chỉ chèn chữ cần danh sách chữ có sẵn. Hãy quét video gốc hoặc mở bản nháp trước."
        return ""

    def needs_translation(self):
        return self.translating and (not self.tracks or any(
            not t.companion and t.text.strip() and not t.vi.strip() and (t.action=="replace" or (t.action=="erase" and not t.touchup))
            for t in self.tracks))

    def _careful(self):
        return self.careful.isChecked() and not self.no_careful and self._model()!="overlay"

    def start(self, destination, config=None):
        """Xử lý trọn video hiện tại và ghi ra tệp đích, dùng danh sách chữ nếu đã có."""
        path,tracks = self.path,self.processing_tracks()
        overlay,protect,quality = self._model()=="overlay",self.corner.isChecked(),self._model()
        scope,careful = self._scope(),self._careful()
        if self.translating:
            self.auto_draft = draft = auto.draft_path(destination)
            stabilize = overlay and self.stabilize.isChecked()
            self._run("localize",lambda stop,report:auto.localize(path,destination,tracks,config or {},stop,report,
                      draft=draft,protect_corner=protect,overlay=overlay,stabilize=stabilize,quality=quality,scope=scope,careful=careful))
        elif self.tracks:
            # Danh sách đã được xem lại: chỉ xóa đúng những dòng đó, không chèn bản dịch.
            erased = self._goal_tracks()
            self._run("export",lambda stop,report:jobs.export(path,destination,erased,quality,stop,report,careful=careful))
        else:
            self.auto_draft = draft = auto.draft_path(destination)
            self._run("auto",lambda stop,report:auto.run(path,destination,tracks,stop,report,
                                                         protect_corner=protect,draft=draft,quality=quality,scope=scope,careful=careful))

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
            self._show_tracks([t for t in tracks if not t.shared])
            self.dirty = False
            text_draft.save(self.source_path,self.tracks,None if self._model()=="overlay" else self._model(),finished=True)
            self.status.setText(f"Đã xuất {Path(dest).name} · Bản nháp {Path(draft).name}")
            self.status.setToolTip(str(dest)+"\n"+str(draft))
        elif task=="review":
            if value:
                self._show_tracks(value+self.tracks)
                self.dirty = True
                self.keep_draft()
                self.status.setText(f"Thêm {len(value)} vùng nghi sót ở đầu danh sách. "
                                    "Đang đặt Giữ. Chọn Xóa nếu đã có bản dịch ở vị trí này, hoặc Việt hóa.")
            else:
                self.status.setText("Không phát hiện thêm chữ trong đoạn vừa rà. Có thể dùng Khoanh thêm.")
        elif task=="scan":
            auto.mark_companions(value)
            for t in auto.choose(value,self.raw.shape,self._scope(),self.corner.isChecked()):
                t.action = "replace" if self.translating and not t.companion else "erase"
            chosen = sum(t.action!="keep" for t in value)
            self._show_tracks(value)
            self.dirty = bool(value)
            self.keep_draft()
            self.status.setText(f"Tìm thấy {len(value)} cụm, đã đánh dấu {chosen} cụm cần xử lý. Xem lại rồi bấm Chạy." if value else
                                "Không phát hiện chữ. Thử quét từng khung hoặc khoanh thêm.")
        elif task=="translate":
            rows, translations = value
            for i in rows:
                t = self.tracks[i]
                t.vi = translations[t.text]
                t.action,t.companion = "replace",False
            self._selection()
            self._modified()
            self.status.setText(f"Đã dịch {len(rows)} dòng. Kiểm tra bản dịch trước khi xuất.")
        elif task=="preview":
            self.canvas.display(value,True)
            self.preview.setText("Xem gốc")
            self.status.setText("Kết quả tại khung hiện tại, trước khi nén video.")
        elif task=="export":
            self.dirty = False
            text_draft.save(self.source_path,self.tracks,None if self._model()=="overlay" else self._model(),finished=True)
            self.status.setText(f"Đã xuất {Path(value).name}")
            self.status.setToolTip(str(value))
        if task in ("auto","localize") and not value and self.auto_draft and self.auto_draft.exists():
            self.status.setText(self.status.text()+f" Đã lưu nháp {self.auto_draft.name}")
            self.status.setToolTip(str(self.auto_draft))
        self._sync()
        self.taskEnded.emit(task,value,"cancel" if cancelled and not value else error)

    def _cancel(self):
        if self.stop is not None:
            self.stop.set()
            self.status.setText("Đang dừng…")

    def closeEvent(self,event):
        self.keep_draft()
        self.timer.stop()
        self._cancel()
        super().closeEvent(event)
