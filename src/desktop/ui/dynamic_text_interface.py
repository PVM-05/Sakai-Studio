# EN: Editor for moving text: shows the detected text on the video and lets the user
# translate, keep or erase each line.
# VI: Trình chỉnh sửa chữ chuyển động: hiện chữ đã tìm thấy trên video để người dùng dịch, giữ
# hoặc xóa từng dòng.
"""Interactive moving text editor in the Tools hub."""
from __future__ import annotations

import threading
from copy import copy
from pathlib import Path

import torch  # noqa: F401
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, Slot, QTimer
from PySide6.QtGui import QImage, QColor, QPixmap
from PySide6.QtQuick import QQuickItem
from src.desktop.ui.component.track_list import TrackList
from src.desktop.ui.component.stage import FrameItem
from src.desktop.ui.component.quick import QuickSurface
from PySide6.QtWidgets import (QWidget, QFormLayout, QHBoxLayout, QVBoxLayout, QSizePolicy, QColorDialog, QLabel)
from qfluentwidgets import (BodyLabel, CaptionLabel, CardWidget, CheckBox, ComboBox, FluentIcon,
                            InfoBar, LineEdit, MessageBox, ProgressBar, PushButton,
                            Slider, TransparentPushButton, TransparentToolButton)

from src.ai_engines import sharpen, text_strokes
from src.core import dynamic_text as dt, dynamic_text_auto as auto
from src.core import dynamic_text_video as jobs
from src.core.config import config as studio_config
from src.core.ocr_policy import Recognition
from src.core.tools.constant import SubtitleDetectMode
from src.core.tools.folder_memory import FolderMemoryDialog
from src.desktop.ui.component.design import Fold, MoreToolButton, ToolFlow
from src.desktop.ui.translation_interface import load_translation_api_config

ACTIONS = {"keep": "Giữ", "erase": "Xóa", "replace": "Việt hóa", "protect":"Bảo vệ"}
MODELS = (False,True,"compact","overlay","video")
SCOPES = {"subtitle":"Phụ đề phía dưới","all":"Mọi chữ phù hợp","chinese":"Chữ Hán và dòng dịch"}
STYLES = {"plain":"Chữ thường","fade":"Hiện dần","gold":"Giữ vật tối phía trước",
          "tag":"Chữ thu nhỏ","vertical":"Xoay dọc","fadeout":"Mờ dần","dissolve":"Hiện rồi mờ"}


def default_model():
    """Trên GPU NVIDIA, chế độ đẹp nhất chạy lâu gần bằng chế độ tiết kiệm nhưng ít nháy hơn."""
    return "video" if torch.cuda.is_available() else "compact"


def timecode(i, fps):
    ms = round(1000*i/fps)
    return f"{ms//60000:02}:{ms//1000%60:02}.{ms%1000:03}"


# EN: Draws the video frame with the text outlines and converts mouse positions to video
# coordinates.
# VI: Vẽ khung video kèm đường viền chữ và đổi vị trí chuột sang tọa độ video.
class TextCanvas(QuickSurface):
    backgroundClicked = Signal()
    picked = Signal(int)
    editRequested = Signal()
    changed = Signal()
    added = Signal(object)
    hidden = Signal()

    def hideEvent(self, event):
        self.hidden.emit()
        super().hideEvent(event)

    def __init__(self, parent):
        super().__init__("editor/TextStage.qml", parent)
        self.picture = FrameItem(self.scene.findChild(QQuickItem, "picture"))
        self.setAccessibleName("Vùng chữ trên video")
        self.setMinimumSize(300, 96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = None
        self.frame = None
        self.tracks = []
        self.selected = -1
        self.index = 0
        self.drag = self.draft = None
        self.drawing = self.result = False
        self.preview_type = False
        self.clean_layer = False
        self.type_timer = QTimer(self)
        self.type_timer.setSingleShot(True)
        self.type_timer.timeout.connect(self._preview_caption)

    def _quad(self, track):
        # Timeline windows use destination time, while geometry is keyed in source time.
        if track.caption_only and track.windows is not None:
            for start, stop, source in track.windows:
                if start <= self.index < stop:
                    return track.quad(max(track.start, min(track.end, source+self.index-start)))
            return None
        return track.quad(self.index)

    def playback_image(self, image, index):
        """Paint only added titles. Existing burned-in text needs the processed preview."""
        if not self.preview_type or self.frame is None:
            return image
        from src.core.timeline_edit import expand_captions
        titles = [t for t in self.tracks if t.caption_only and t.action == "replace" and t.vi.strip()]
        active = [t for t in expand_captions(titles) if t.action == "replace" and t.start <= index <= t.end]
        if not active or (image.height(), image.width()) != self.frame.shape[:2]:
            return image
        active.extend(t for t in self.tracks if t.action == "protect")
        source = image.convertToFormat(QImage.Format_BGR888)
        pixels = np.ndarray((source.height(), source.width(), 3), np.uint8, source.constBits(),
                            strides=(source.bytesPerLine(), 3, 1))
        try:
            result = dt.render(pixels, active, index, overlay_only=True)
        except (ValueError, RuntimeError, cv2.error):
            return image
        return QImage(result.data, result.shape[1], result.shape[0], result.strides[0],
                      QImage.Format_BGR888).copy()

    def _preview_caption(self):
        if self.result or not self.preview_type or self.image is None:
            return
        from src.core.timeline_edit import expand_captions
        layers = []
        for row, track in enumerate(self.tracks):
            if track.action == "protect":
                layers.append(track)
            elif track.action == "replace" and track.vi.strip() and (track.caption_only or row == self.selected):
                if track.caption_only and self._quad(track) is None:
                    continue
                if row == self.selected and self.draft is not None and not self.drawing and track.caption_only:
                    track = copy(track)
                    track.samples = {k: self.draft for k in track.keys}
                    track.corrections = {}
                layers.extend(expand_captions([track]))
        if not layers:
            return
        try:
            titles_only = all(t.caption_only or t.action == "protect" for t in layers)
            frame = dt.render(self.frame, layers, self.index, overlay_only=self.clean_layer or titles_only)
        except (ValueError, RuntimeError, cv2.error):
            return
        self.picture.image = QImage(frame.data,frame.shape[1],frame.shape[0],frame.strides[0],
                                    QImage.Format_BGR888).copy()
        self.picture.update()

    def display(self, frame, result=False):
        self.frame = frame
        self.image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                            QImage.Format_BGR888).copy()
        self.result = result
        self.drag = self.draft = None
        self.refresh()

    def transform(self):
        h,w = self.frame.shape[:2]
        scale = min(self.width()/w, self.height()/h)
        return scale, np.float32([(self.width()-scale*w)/2, (self.height()-scale*h)/2])

    def point(self, event):
        scale, origin = self.transform()
        p = (np.float32(event.position().toTuple())-origin)/scale
        return np.clip(p, (0,0), (self.frame.shape[1]-1, self.frame.shape[0]-1)).astype(np.float32)

    def refresh(self):
        if self.image is None:
            self.picture.image = QImage()
            self.picture.update()
        elif self.picture.image is not self.image:
            self.scene.setProperty("frameWidth", self.image.width())
            self.scene.setProperty("frameHeight", self.image.height())
            self.picture.image = self.image
            self.picture.update()
        regions = []
        if self.image is not None and not self.result:
            colors = {"keep":"#bfc9db", "erase":"#ffb25a", "replace":"#37ebc3", "protect":"#62bbff"}
            for row, track in enumerate(self.tracks):
                quad = self._quad(track)
                if quad is None:
                    continue
                focus = row == self.selected
                if focus and self.draft is not None and not self.drawing:
                    quad = self.draft
                regions.append(dict(points=quad.tolist(), color=colors[track.action], focused=focus))
            if self.drawing and self.draft is not None:
                regions.append(dict(points=self.draft.tolist(), color="#37ebc3", focused=True))
        self.scene.setProperty("regions", regions)
        if self.preview_type and not self.result:
            if self.drag is None:
                self.type_timer.start(35)
            elif self.selected >= 0 and self.tracks[self.selected].caption_only:
                self._preview_caption()

    def mouseDoubleClickEvent(self, event):
        self.mousePressEvent(event)
        if self.drag is not None and not self.drawing:
            self.drag = self.draft = None
            self.editRequested.emit()

    def mousePressEvent(self, event):
        if self.frame is None or self.result or event.button() != Qt.LeftButton:
            return
        point = self.point(event)
        if self.drawing:
            self.drag = (point, None, -1)
            return
        for row in sorted(reversed(range(len(self.tracks))), key=lambda r: r != self.selected):
            q = self._quad(self.tracks[row])
            if q is None:
                continue
            distances = np.linalg.norm(q-point, axis=1)
            corner = int(distances.argmin()) if distances.min()*self.transform()[0] < 10 else -1
            if corner >= 0 or cv2.pointPolygonTest(q, tuple(map(float,point)), False) >= 0:
                self.setFocus(Qt.MouseFocusReason)
                self.picked.emit(row)
                self.drag = (point, q.copy(), corner)
                return
        self.backgroundClicked.emit()

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        point = self.point(event)
        start, q, corner = self.drag
        if self.drawing:
            x,y = np.minimum(point,start)
            r,b = np.maximum(point,start)
            self.draft = np.float32([[x,y],[r,y],[r,b],[x,b]])
        elif self.selected >= 0 and self.tracks[self.selected].caption_only:
            if corner < 0:
                limit = np.float32(self.frame.shape[1::-1])-1
                self.draft = q + np.clip(point-start, -q.min(axis=0), limit-q.max(axis=0))
            else:
                # Keep the opposite corner fixed. Never mirror or skew a title.
                anchor = q[(corner+2) % 4]
                delta = np.sign(q[corner]-anchor)
                if np.any((point-anchor)*delta < 6):
                    return
                x,y = np.minimum(anchor, point)
                r,b = np.maximum(anchor, point)
                self.draft = np.float32([[x,y],[r,y],[r,b],[x,b]])
        elif corner < 0:
            self.draft = q + point - start
        else:
            self.draft = q.copy()
            self.draft[corner] = point
        self.refresh()

    def mouseReleaseEvent(self, event):
        q = self.draft
        self.drag = self.draft = None
        if q is not None and cv2.isContourConvex(q) and cv2.contourArea(q, oriented=True) >= 32:
            if self.drawing:
                self.added.emit(q)
            elif self.selected >= 0:
                track = self.tracks[self.selected]
                if track.caption_only:
                    track.samples = {k: q.copy() for k in track.keys}
                    track.corrections.clear()
                else:
                    track.adjust(self.index, q)
                self.changed.emit()
        self.refresh()


# EN: Page logic. The processing itself is in core/dynamic_text*.py.
# VI: Phần điều khiển của trang. Việc xử lý nằm trong core/dynamic_text*.py.
class DynamicTextInterface(QWidget):
    tracksChanged = Signal()
    translationRequested = Signal()
    reviewFilterChanged = Signal()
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
        self.audio_plan = None
        self.segment_source = None
        self.review_tab = 0
        self.decisions = []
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
        self.prev = TransparentToolButton(FluentIcon.LEFT_ARROW, self.tools)
        self.next = TransparentToolButton(FluentIcon.RIGHT_ARROW, self.tools)
        for frame_button, offset, label in ((self.prev, -1, "Khung trước"), (self.next, 1, "Khung sau")):
            frame_button.setToolTip(label)
            frame_button.setAccessibleName(label)
            frame_button.clicked.connect(lambda checked=False, step=offset: self._jump(self.index + step))
            flow.addWidget(frame_button)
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
        b.setContentsMargins(10, 8, 10, 8)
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
        self.setup_box, setup = group(b)
        basic_form = new_form(setup)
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
                           "Phụ đề phía dưới ưu tiên các câu thay nhau ở cùng vị trí. Chữ nghi là biển hiệu được đặt Giữ để bạn xem lại.")
        basic_form.addRow(BodyLabel("Chữ cần xử lý:", self), holder)
        holder = QHBoxLayout()
        self.speed = combo(holder, ["Quét mỗi 5 khung", "Quét từng khung", "Quét mỗi 10 khung", "Bám hai chiều"],
                           "Áp dụng cho nút Quét chữ. Bám hai chiều đọc chữ mỗi 6 khung rồi dò tới và lui giữa các mốc. "
                           "Chọn quét từng khung nếu chữ nhỏ hoặc chỉ lóe lên.")
        self.speed.setCurrentIndex(3)
        form.addRow(BodyLabel("Cách quét:", self), holder)
        self.manual_review = CheckBox("Duyệt từng dòng trước khi xóa", self)
        self.manual_review.setToolTip("Sau khi quét, đặt mọi dòng ở Giữ. Chỉ chạy video đang mở với các dòng bạn chọn.")
        self.manual_review.toggled.connect(self._review_mode_changed)
        setup.addWidget(self.manual_review)
        self.corner = CheckBox("Bỏ qua góc trên trái",self)
        self.corner.setChecked(True)
        self.corner.setToolTip("Bỏ qua chữ mới nhận diện trong vùng thường có logo. Áp dụng cả khi chọn Chữ Trung.")
        fine.addWidget(self.corner)
        self.stabilize = CheckBox("Giảm nhấp nháy nền", self)
        self.stabilize.setChecked(True)
        self.stabilize.setToolTip("Khi xuất, so sánh khung trước và sau để giảm nháy trong vùng chữ trên nền đã xóa. Xem trước một khung không áp dụng bộ lọc này.")
        setup.addWidget(self.stabilize)
        self.careful = CheckBox("Giữ chi tiết kỹ",self)
        self.no_careful = text_strokes.problem()
        self.careful.setToolTip(self.no_careful or "Dùng thêm mô hình tách nét chữ để giữ ngôi sao, hình vẽ và viền biển hiệu nằm sát chữ. "
                                "Xuất lâu hơn và cần GPU NVIDIA.")
        fine.addWidget(self.careful)
        self.sharp = CheckBox("Làm nét bằng AI",self)
        self.no_sharp = sharpen.problem()
        self.sharp.setToolTip(self.no_sharp or "Vẽ lại từng khung cho đường viền sạch và bớt vỡ khối, giữ nguyên kích thước video. "
                              "Hợp với phim hoạt hình nén nhiều. Có thể làm mịn mất hạt và vân nhỏ. Xuất lâu hơn và cần GPU NVIDIA.")
        fine.addWidget(self.sharp)
        setup.addWidget(Fold("Tinh chỉnh", fine_tuning, self))
        self.note = CaptionLabel("", self)
        self.note.setWordWrap(True)
        setup.addWidget(self.note)

        # Danh sách chỉ hiện khi đã có chữ, phần sửa chỉ hiện khi đang chọn dòng
        self.list_box, listing = group(b)
        self.review_bar = QuickSurface("editor/ReviewBar.qml", self)
        self.review_bar.setFixedHeight(31)
        self.review_bar.setFocusPolicy(Qt.StrongFocus)
        self.review_bar.scene.filterRequested.connect(self._review_filter)
        self.review_bar.scene.undoRequested.connect(self._undo_decision)
        self.review_bar.scene.settingsRequested.connect(self._toggle_settings)
        b.insertWidget(0, self.review_bar)
        self.count = BodyLabel("Chưa có cụm chữ", self)
        self.count.setWordWrap(True)

        self.table = TrackList(self, ACTIONS)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.seek.connect(self.select_timeline_track)
        self.table.decide.connect(self._action)
        self.table.scene.inspect.connect(self._inspect_matches)
        self.table.scene.protectMatches.connect(self._protect_matches)
        self.table.setToolTip("G để giữ, X để xóa, B để bảo vệ. Ctrl hoặc Shift để chọn nhiều dòng.")
        listing.addWidget(self.table,1)
        listing.addWidget(self.count)
        picks = row(listing)
        self.all_btn = button(picks,"Chọn hết",self.table.selectAll)
        self.match_btn = button(picks,"Chọn theo bộ lọc",self._select_matching_text)
        self.match_btn.setToolTip("Chọn theo phạm vi và ngôn ngữ OCR. Bỏ qua vùng bảo vệ và góc đã loại trừ.")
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
        self.style_fold = Fold("Kiểu chữ", style_box, self)
        c.addWidget(self.style_fold)
        self.sample_text = QLabel(style_box)
        self.sample_text.setFixedHeight(54)
        self.sample_text.setAlignment(Qt.AlignCenter)
        self.sample_text.setStyleSheet("background:#181a23; color:#ddd; border-radius:6px")
        self.sample_text.setMinimumWidth(0)
        self.sample_text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        look.addWidget(self.sample_text)
        presets = row(look)
        self.presets = []
        for title, face, ink, outline in (
            ("Phim","bold","#ffffff",True), ("Nổi bật","black","#ffda54",True),
            ("Nghiêng","times_italic","#fff1d3",True), ("Mảnh","light","#ffffff",False)
        ):
            btn = button(presets,title,lambda _, f=face, i=ink, o=outline: self._preset(f,i,o))
            btn.setMinimumWidth(0)
            btn.setToolTip(title)
            btn.setStyleSheet("PushButton { padding: 2px; }")
            btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.presets.append(btn)
        styles = row(look)
        self.style = combo(styles, list(STYLES.values()),
                           "Chỉ chèn chữ, giữ nền cảnh. Dùng dấu | có khoảng trắng hai bên để xuống dòng.")
        self.style.currentIndexChanged.connect(self._graphic_changed)
        self.face = combo(styles, ["Segoe đậm","Segoe thường","Times đậm","Arial hẹp","Consolas","Arial đậm",
                                  "Segoe nghiêng","Đậm nghiêng","Times nghiêng","Georgia","Tahoma đậm",
                                  "Verdana","Calibri","Cambria đậm","Segoe Black","Segoe Light"])
        self.face.setToolTip("Phông chữ")
        styles.insertWidget(0,self.face,1)
        sizes = row(look)
        sizes.addWidget(CaptionLabel("Cỡ chữ",self))
        self.font_size = Slider(Qt.Horizontal,self)
        self.font_size.setRange(50,180)
        self.font_size.setValue(100)
        self.font_size.setToolTip("Tỉ lệ so với vùng chữ gốc · 100% vừa khung")
        sizes.addWidget(self.font_size,1)
        self.size_label = CaptionLabel("100%",self)
        sizes.addWidget(self.size_label)
        self.font_size.valueChanged.connect(self._scale_changed)
        self.vi.textChanged.connect(self._render_type)
        self.style_fold.button.clicked.connect(self._render_type)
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
        self.apply_type = button(row(look),"Áp dụng cho mọi dòng Việt hóa", self._apply_type)
        self.edit_layout = edit
        edit.addWidget(self.translation_box)
        b.addStretch(1)

        # Các lệnh chính
        self.commands = QWidget(self)
        main = QHBoxLayout(self.commands)
        self.motion = button(main, "Xem đoạn", self._preview_motion, FluentIcon.PLAY)
        self.motion.setToolTip("Dựng thử tối đa 1,5 giây quanh đầu phát để kiểm tra nháy nền, không ghi ra đĩa.")
        self.loop = QTimer(self)
        self.loop.setTimerType(Qt.PreciseTimer)
        self.loop.timeout.connect(self._next_preview_frame)
        self.loop_frames = []
        self.canvas.hidden.connect(self._hide_preview)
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
        for i, track in enumerate(self.tracks):
            if track.action == "replace":
                self._populate_row(i)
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
        return sorted(self.table.model.selected)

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
        self.count.setVisible(self.translating and missing > 0)
        self.count.setText(f"Còn {missing} dòng thiếu bản dịch")
        for widget in (self.mode,self.speed,self.scope,self.manual_review):
            widget.setEnabled(idle)
        for widget in (self.slider,self.canvas,self.draw,self.corner):
            widget.setEnabled(loaded)
        for button in (self.scan_btn, self.review_btn):
            button.setEnabled(loaded and studio_config.subtitleDetectMode.value != SubtitleDetectMode.NONE)
        self.list_box.setVisible(bool(self.tracks))
        self.review_bar.setEnabled(loaded)
        self.review_bar.setVisible(bool(self.tracks))
        self.review_bar.scene.setProperty("active", active)
        self.review_bar.scene.setProperty("total", len(self.tracks))
        self.review_bar.scene.setProperty("pending", sum(t.action == "keep" and bool(t.review_reason) for t in self.tracks))
        self.review_bar.scene.setProperty("canUndo", bool(self.decisions))
        self.hint.setText((t.review_reason if t and t.action == "keep" else "") or
                          ("G giữ · X xóa · B bảo vệ" if self.table.hasFocus() else
                           "Kéo khung để di chuyển, kéo từng góc để chỉnh phối cảnh."))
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
        self.match_btn.setEnabled(loaded and bool(self.tracks))
        self.backdrop.setEnabled(loaded and bool(self.tracks))
        self.use_output.setVisible(bool(self.translating and self.queue_output and self.queue_output != self.path))
        self.use_output.setEnabled(loaded and bool(self.tracks))
        self.use_output.setToolTip(str(self.queue_output) if self.tracks else "Quét chữ trên video gốc trước khi đổi nền.")
        overlay = self._model()=="overlay"
        self.stabilize.setEnabled(idle)
        self.careful.setVisible(not overlay)
        self.careful.setEnabled(loaded and not overlay and not self.no_careful)
        self.sharp.setVisible(not overlay)
        self.sharp.setEnabled(loaded and not overlay and not self.no_sharp)
        self.touchup.setVisible(overlay)
        self.touchup.setEnabled(bool(t))
        if self.canvas.preview_type:
            self.canvas.clean_layer = overlay
            self.translate.setVisible(bool(t and not t.vi and t.text))
        if overlay:
            active = sum(t.action=="replace" or (t.action=="erase" and t.touchup) for t in self.tracks)
        for widget in (self.keep,self.erase,self.replace,self.protect_btn):
            widget.setEnabled(loaded and bool(rows))
        self.translate.setEnabled(loaded and any(self.tracks[i].action!="protect" and self.tracks[i].text.strip() and not self.tracks[i].vi.strip()
                                                 for i in rows))
        for widget in (self.source,self.vi,self.style,self.start_btn,self.end_btn,self.face,self.outline,self.ink_btn):
            widget.setEnabled(bool(t))
        for control in (*self.presets,self.font_size,self.apply_type):
            control.setEnabled(bool(t and t.action != "protect"))
        self.sample_btn.setEnabled(bool(t and t.start<=self.index<=t.end))
        self.color.setEnabled(bool(t))
        self.undo.setEnabled(bool(t and self.index in t.corrections))
        self.span.setText(f"{t.start+1} – {t.end+1} / {self.total}" if t else "")
        self.preview.setEnabled(loaded and (self.canvas.result or (active > 0 and not (missing and self.translating))))
        self.motion.setEnabled(loaded and (bool(self.loop_frames) or (active > 0 and not (missing and self.translating))))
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

    def _stash(self):
        """Giữ danh sách chữ của video đang mở để quay lại không mất chỉnh sửa."""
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
        self.canvas.refresh()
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
        tracks,backdrop,mode,dirty = self.sessions.pop(self.source_path,([],self.source_path,None,False))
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
        self.status.setText(f"{Path(path).name} · {total} khung · {fps:.2f} hình/giây")
        self.status.setToolTip(str(path))
        return True

    def processing_tracks(self):
        return self.tracks + self.shared_protection if self.shared_protection else self.tracks

    def _original(self, *_):
        self._stop_loop()
        if self.raw is not None:
            self.canvas.index = self.index
            self.canvas.display(self.raw)
            self.preview.setText("Xem kết quả")
            self.clock.setText(f"{timecode(self.index,self.fps)} · {self.index+1}")

    def _mode_changed(self,*_):
        self._update_scan_hint()
        self._original()
        self._sync()

    def _update_scan_hint(self):
        self.note.setText("Chèn bản dịch trên nền sạch. Bật Xóa sót cho vùng còn chữ gốc."
                          if self._model()=="overlay" else
                          "Duyệt thủ công · Quét chữ, rồi chọn dòng cần xóa. Chỉ chạy video đang mở."
                          if self.manual_review.isChecked() else
                          "Quét chữ để duyệt từng dòng. Bấm Chạy ngay để tự động xử lý.")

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

    def _track_row(self, t):
        review = t.review_reason if t.action == "keep" else ""
        stamp = timecode(t.start, self.fps) + (" · Cần xem" if review else "")
        action = "erase" if not self.translating and t.action == "replace" else t.action
        vi = t.vi
        if t.segment_text and self.segment_source is not None and self._current() is t:
            vi = t.segment_text.get(self.segment_source) or t.vi
        return (stamp, vi if action == "replace" and vi else t.text,
                "Xóa sót" if t.touchup and action == "erase" else ACTIONS[action],
                f"{t.text} · {review}" if review else (f"{t.text} → {vi}" if vi else t.text))

    def _populate_row(self, i):
        self.table.model.update_row(i, self._track_row(self.tracks[i]))

    def _show_tracks(self, tracks, *, selected=None):
        self.segment_source = None
        self.tracks = self.canvas.tracks = tracks
        self.decisions.clear()
        self.review_tab = 0
        self.review_bar.scene.setProperty("tab", 0)
        self.setup_box.setVisible(not tracks)
        self.review_bar.scene.setProperty("settingsOpen", False)
        self.table.load([self._track_row(t) for t in tracks])
        self._fit_track_list()
        self.canvas.drawing = False
        self.draw.setText("Khoanh thêm")
        self.timer.stop()
        self._original()
        if selected is not None and 0 <= selected < len(tracks):
            self._select(selected)
        elif len(tracks) > 8 and any(t.action in ("erase", "replace") for t in tracks) and not any(
                t.review_reason and t.action == "keep" for t in tracks):
            self._review_filter(2, focus=False)
        elif tracks:
            self._select(0)
        else:
            self._selection()
        self.tracksChanged.emit()

    def _fit_track_list(self):
        limit = 3 if self.window().height() < 680 else 6
        self.table.setFixedHeight(44 * max(1, min(limit, len(self.table.model.order))))

    def _toggle_settings(self):
        opening = self.setup_box.isHidden()
        self.setup_box.setVisible(opening)
        self.review_bar.scene.setProperty("settingsOpen", opening)

    def _review_filter(self, tab, *, focus=True):
        if self.stop is not None or tab not in (0, 1, 2):
            return
        rows = [i for i, t in enumerate(self.tracks) if tab == 0 or
                (tab == 1 and t.action == "keep" and t.review_reason) or
                (tab == 2 and t.action in ("erase", "replace"))]
        if not rows:
            tab, rows = 0, list(range(len(self.tracks)))
        changed = self.review_tab != tab
        self.review_tab = tab
        self.review_bar.scene.setProperty("tab", tab)
        self.table.model.show_rows(rows)
        self._fit_track_list()
        selected = [i for i in self._rows() if i in self.table.model.positions]
        self.table.select_rows(selected or rows[:1])
        if changed:
            self.reviewFilterChanged.emit()
        if focus:
            self.table.setFocus()

    def _select(self, row):
        if row not in self.table.model.positions:
            self._review_filter(0, focus=False)
        self.table.select_rows([row])
        self._selection()

    def _select_matching_text(self):
        policy = Recognition.current()
        candidates = auto.choose(self.tracks, self.raw.shape, self._scope(), self.corner.isChecked(), fps=self.fps)
        eligible = {id(t) for t in candidates if policy.accepts(t.text, 1)}
        selected = [i for i in self.table.model.order if id(self.tracks[i]) in eligible]
        self.table.select_rows(selected)
        count = len(selected)
        self.status.setText(f"Đã chọn {count} cụm chữ phù hợp. "
                            "Kiểm tra vùng chọn rồi bấm Xóa hoặc Dịch.")

    def _selection(self):
        rows = self._rows()
        previous = self.canvas.selected
        self.canvas.selected = rows[0] if len(rows)==1 else -1
        t = self._current()
        self.source.setText(t.text if t else "")
        self.segment_source = None
        if 0 <= previous < len(self.tracks) and self.tracks[previous].segment_text:
            self._populate_row(previous)
        self.vi.setPlaceholderText("Nhập chữ, dùng | để xuống dòng" if t and t.caption_only else "Bản dịch · dùng dấu | để ngắt dòng")
        self.vi.setText(t.vi if t else "")
        self.touchup.setChecked(bool(t and t.touchup))
        self.outline.setChecked(bool(t and t.outline))
        self.font_size.blockSignals(True)
        self.font_size.setValue(t.font_scale if t else 100)
        self.size_label.setText(f"{self.font_size.value()}%")
        self.font_size.blockSignals(False)
        self._render_type()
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
        if t and self.canvas._quad(t) is None:
            self._jump(t.windows[0][0] if t.caption_only and t.windows else t.start)
        if t and t.caption_only and t.windows:
            self.segment_source = next((src for a,b,src in t.windows if a <= self.index < b), None)
            self.vi.setText(t.segment_text.get(self.segment_source, t.vi))
        self.canvas.refresh()
        self._sync()

    def select_timeline_track(self, row):
        if self.path and self.stop is None and 0 <= row < len(self.tracks):
            self._select(row)
            self._jump(self.tracks[row].start)

    def _render_type(self, *_):
        t = self._current()
        if not t:
            self.sample_text.setText("Chọn một câu trên timeline")
            return
        text = self.vi.text().strip() or "Sakai · Tiếng Việt"
        scale = min(1.0,t.font_scale / 100)
        try:
            rgba = dt._lettering(text,round(272*scale),round(48*scale),t.light,t.face,t.ink,t.outline)
        except ValueError:
            self.sample_text.setText("Hãy rút gọn nội dung")
            return
        h,w = rgba.shape[:2]
        image = QImage(rgba.data,w,h,rgba.strides[0],QImage.Format_RGBA8888)
        pixmap = QPixmap.fromImage(image)
        self.sample_text.setPixmap(pixmap)

    def _preset(self,face,ink,outline):
        t = self._current()
        if not t:
            return
        t.face,t.outline = face,outline
        dt.set_ink(t,QColor(ink).getRgb()[:3])
        self._refresh_style()

    def _refresh_style(self):
        source = self.segment_source
        frame = self.index
        self._selection()
        if frame != self.index:
            self._jump(frame)
        self.segment_source = source
        t = self._current()
        if t and source is not None:
            self.vi.setText(t.segment_text.get(source) or t.vi)
        self._modified()

    def _scale_changed(self,value):
        if self._current():
            self._current().font_scale = value
            self.size_label.setText(f"{value}%")
            self._modified()

    def _apply_type(self):
        t = self._current()
        if not t:
            return
        targets = [other for other in self.tracks if other.action == "replace" and other is not t]
        for other in targets:
            for name in ("face","ink","light","font_scale","outline","style"):
                setattr(other,name,getattr(t,name))
        self._modified()
        self.status.setText(f"Đã áp dụng kiểu chữ cho {len(targets)} dòng khác.")

    def _modified(self):
        self._render_type()
        self.dirty = True
        if self.canvas.result:
            self._original()
        for i in self._rows():
            self._populate_row(i)
        if self.review_tab:
            self._review_filter(self.review_tab, focus=False)
        self.canvas.refresh()
        self._sync()
        self.tracksChanged.emit()

    def _source_changed(self, text):
        self._current().text = text
        self._modified()

    def _vi_changed(self, text):
        t = self._current()
        if not t:
            return
        if self.segment_source is not None and t.windows and len(t.windows)>1:
            t.segment_text[self.segment_source] = text
            if not t.vi:
                t.vi = text
        else:
            t.vi = text
            t.segment_text.clear()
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
            self._refresh_style()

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
        self._refresh_style()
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

    def _matching_rows(self, position):
        if not 0 <= position < len(self.table.model.order):
            return []
        def key(track):
            return " ".join(track.text.casefold().split())
        target = key(self.tracks[self.table.model.order[position]])
        return [i for i, track in enumerate(self.tracks) if key(track) == target] if target else []

    def _inspect_matches(self, position):
        self.table.scene.setProperty("matches", len(self._matching_rows(position)))

    def _protect_matches(self, position):
        if self.stop is not None:
            return
        rows = self._matching_rows(position)
        if len(rows) > 1:
            self._review_filter(0, focus=False)
            self.table.select_rows(rows)
            self._action("protect")

    def _action(self, action):
        rows = self._rows()
        if self.stop is not None or not rows or action not in ACTIONS:
            return
        if action == "replace" and not self.translating:
            self.translationRequested.emit()
        changes = []
        for i in rows:
            track = self.tracks[i]
            if len(rows) > 1 and track.action == "protect":
                continue
            if track.action == action and not track.review_reason:
                continue
            changes.append((i, track.action, track.companion, track.review_reason))
            track.action = action
            track.review_reason = ""
            if action == "replace":
                track.companion = False
        if changes:
            self.decisions.append(changes)
            del self.decisions[:-50]
            self._modified()
            self.status.setText(f"{ACTIONS[action]} · Đã cập nhật {len(changes)} dòng.")

    def _undo_decision(self):
        if self.stop is not None or not self.decisions:
            return
        changes = self.decisions.pop()
        for i, action, companion, reason in changes:
            track = self.tracks[i]
            track.action, track.companion, track.review_reason = action, companion, reason
            self._populate_row(i)
        self._review_filter(0, focus=False)
        self.table.select_rows([i for i, *_ in changes])
        self._modified()
        self.status.setText(f"Đã hoàn tác xử lý {len(changes)} dòng.")

    def _drawing(self):
        self._original()
        self.canvas.drawing = not self.canvas.drawing
        self.draw.setText("Hủy khoanh" if self.canvas.drawing else "Khoanh thêm")
        self.status.setText("Kéo chuột tạo vùng mới rồi đặt khung cuối." if self.canvas.drawing else "Đã hủy khoanh.")

    def _add(self, q):
        t = dt.Track("", {self.index:q}, action="erase",touchup=self._model()=="overlay")
        if self.review_tab:
            self._review_filter(0, focus=False)
        self.tracks.append(t)
        self._populate_row(len(self.tracks)-1)
        self._fit_track_list()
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

    def _review_mode_changed(self, checked):
        if not checked:
            self._update_scan_hint()
            self.status.setText("Lần quét tiếp theo sẽ tự đánh dấu các dòng phù hợp.")
            return
        if any(t.action in ("erase", "replace") for t in self.tracks):
            if not self._confirm("Duyệt lại từ đầu?", "Đặt các dòng Xóa và Việt hóa về Giữ. "
                                 "Bản dịch, vị trí và vùng Bảo vệ được giữ lại."):
                self.manual_review.blockSignals(True)
                self.manual_review.setChecked(False)
                self.manual_review.blockSignals(False)
                return
            self.decisions.clear()
            for i, track in enumerate(self.tracks):
                if track.action in ("erase", "replace"):
                    track.action = "keep"
                    self._populate_row(i)
            self._modified()
        self._update_scan_hint()
        self.status.setText("Duyệt thủ công · Quét chữ rồi chọn Xóa hoặc Việt hóa trên dòng cần xử lý.")

    def _scan(self):
        if self.dirty and not self._confirm("Quét lại video?", "Kết quả mới sẽ thay danh sách và các chỉnh sửa hiện tại."):
            return
        mode = self.speed.currentIndex()
        step = (5,1,10,6)[mode]
        path = self.path
        subtitle_rows = self._scope() == "subtitle"
        self._run("scan", lambda stop, report: jobs.scan(path,step,stop,report,mode==3,subtitle_rows=subtitle_rows))

    def _review(self):
        self._seek()
        source,tracks,center = self.path,self.tracks,self.index
        protect,overlay = self.corner.isChecked(),self._model()=="overlay"
        scope = self._scope()
        self._run("review",lambda stop,report:auto.review_segment(
            source,tracks,center,stop,report,protect_corner=protect,overlay=overlay,scope=scope))

    def _translate(self):
        rows = [i for i in self._rows() if self.tracks[i].action!="protect" and self.tracks[i].text.strip() and not self.tracks[i].vi.strip()]
        config = load_translation_api_config()
        if not config:
            self._notice("Hãy lưu cấu hình trong thẻ Dịch phụ đề hoặc nhập tiếng Việt trực tiếp.")
            return
        provider = "Google Dịch" if config.get("engine_type")=="google" else config.get("provider_name","")
        if not self._confirm("Dịch sang tiếng Việt?", f"Dùng {provider} cho {len(rows)} dòng đã chọn. Dịch vụ trực tuyến sẽ nhận nội dung chữ. Bản dịch đã có được giữ nguyên."):
            return
        config = dict(config, ocr_source=studio_config.ocrLanguage.value)
        texts = [self.tracks[i].text for i in rows]
        self._run("translate", lambda stop, report: (rows,jobs.translate(texts,config,stop,report)))

    def _hide_preview(self):
        if self.loop_frames:
            self._original()

    def _stop_loop(self):
        if self.loop_frames:
            self.loop.stop()
            self.loop_frames = []
            self.motion.setText("Xem đoạn")
            self.status.setText("Đã dừng xem thử.")

    def _next_preview_frame(self):
        if not self.loop_frames:
            return
        i = self.loop_index
        self.canvas.display(self.loop_frames[i], True)
        self.clock.setText(timecode(self.loop_start + i, self.fps))
        self.loop_index = (i + 1) % len(self.loop_frames)

    def _preview_motion(self):
        if self.loop_frames:
            self._original()
            return
        self._seek()
        args = self.path, self._goal_tracks(), self.index, self.fps, self.total, self._preview_model()
        options = dict(stabilize=self.stabilize.isChecked(), careful=self._careful(), sharp=self._sharp())
        self._run("motion", lambda stop, report: jobs.motion_preview(*args, stop, report, **options))

    def _preview(self):
        if self.canvas.result:
            self._original()
            return
        self._seek()
        raw, tracks, index, lama = self.raw, self._goal_tracks(), self.index, self._preview_model()
        careful,sharp = self._careful(),self._sharp()
        self._run("preview", lambda stop, report: jobs.preview(raw,tracks,index,lama,stop,careful,sharp))

    def _preview_model(self):
        if self.tracks and all(t.caption_only or t.action in ("keep", "protect") for t in self.tracks):
            return "overlay"
        return self._model()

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

    def audio_only(self):
        return self.audio_plan is not None and not any(
            t.action in ("erase","replace") for t in self.tracks)

    def problem(self):
        if self.audio_only():
            return ""
        """Lý do chưa thể chạy với danh sách hiện có, hoặc chuỗi rỗng."""
        if self.manual_review.isChecked() and not self.tracks:
            return "Đang duyệt thủ công. Quét chữ rồi chọn các dòng cần xử lý trước khi chạy."
        if self.tracks and not any(t.action in ("replace","erase") for t in self.tracks):
            return "Các dòng đều đang đặt Giữ. Chọn dòng cần xử lý rồi bấm " + ("Việt hóa." if self.translating else "Xóa.")
        if studio_config.subtitleDetectMode.value == SubtitleDetectMode.NONE and not self.tracks:
            return "Chọn bộ OCR hoặc khoanh vùng chữ trước khi chạy."
        if self._model()=="overlay" and not self.tracks:
            return "Chỉ chèn chữ cần danh sách chữ có sẵn. Hãy quét video gốc hoặc mở bản nháp trước."
        return ""

    def needs_translation(self):
        return self.translating and not self.audio_only() and (not self.tracks or any(
            not t.companion and t.text.strip() and not t.vi.strip() and (t.action=="replace" or (t.action=="erase" and not t.touchup))
            for t in self.tracks))

    def _careful(self):
        return self.careful.isChecked() and not self.no_careful and self._model()!="overlay"

    def _sharp(self):
        return self.sharp.isChecked() and not self.no_sharp and self._model()!="overlay"

    def start(self, destination, config=None):
        """Xử lý trọn video hiện tại và ghi ra tệp đích, dùng danh sách chữ nếu đã có."""
        if self.manual_review.isChecked() and self.problem():
            self._notice(self.problem())
            return
        path,tracks = self.path,self.processing_tracks()
        overlay,protect,quality = self._model()=="overlay",self.corner.isChecked(),self._model()
        scope,careful,sharp = self._scope(),self._careful(),self._sharp()
        stabilize = self.stabilize.isChecked()
        if self.audio_only():
            from src.core.timeline_edit import export_audio_edit
            plan, total, fps = self.audio_plan, self.total, self.fps
            self._run("export",lambda stop,report:export_audio_edit(path,destination,plan,total,fps,stop,report))
            return
        extra = {"audio_plan": self.audio_plan} if self.audio_plan is not None else {}
        if self.translating:
            self.auto_draft = draft = auto.draft_path(destination)
            config = dict(config or {}, ocr_source=studio_config.ocrLanguage.value)
            self._run("localize",lambda stop,report:auto.localize(path,destination,tracks,config or {},stop,report,
                      draft=draft,protect_corner=protect,overlay=overlay,stabilize=stabilize,quality=quality,scope=scope,careful=careful,sharp=sharp,**extra))
        elif self.tracks:
            # Danh sách đã được xem lại: chỉ xóa đúng những dòng đó, không chèn bản dịch.
            erased = self._goal_tracks()
            self._run("export",lambda stop,report:jobs.export(path,destination,erased,quality,stop,report,careful=careful,sharp=sharp,stabilize=stabilize,**extra))
        else:
            self.auto_draft = draft = auto.draft_path(destination)
            self._run("auto",lambda stop,report:auto.run(path,destination,tracks,stop,report,
                                                         protect_corner=protect,draft=draft,quality=quality,scope=scope,careful=careful,sharp=sharp,stabilize=stabilize,**extra))

    def _run(self, task, worker):
        if self.stop is not None:
            return
        if self.loop_frames:
            self._original()
        self.timer.stop()
        self.stop = stop = threading.Event()
        self.bar.setRange(0,100 if task=="translate" else self.total)
        self.bar.setValue(0)
        self.status.setText({"separate":"Đang tách thoại và nhạc nền…","sound":"Đang đọc dạng sóng âm thanh…","review":"Đang rà từng khung quanh vị trí hiện tại…",
                             "localize":"Đang chuẩn bị bản dịch và vị trí chữ…",
                             "auto":"Đang chuẩn bị quét hai chiều và xóa…",
                             "scan":"Đang nạp nhận diện chữ…", "translate":"Đang dịch…",
                             "motion":"Đang dựng đoạn xem thử…",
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
            self.status.setText(f"Đã xuất {Path(dest).name} · Bản nháp {Path(draft).name}")
            self.status.setToolTip(str(dest)+"\n"+str(draft))
        elif task=="review":
            if value:
                self._show_tracks(value+self.tracks)
                self.dirty = True
                self.status.setText(f"Thêm {len(value)} vùng nghi sót ở đầu danh sách. "
                                    "Đang đặt Giữ. Chọn Xóa nếu đã có bản dịch ở vị trí này, hoặc Việt hóa.")
            else:
                self.status.setText("Không phát hiện thêm chữ trong đoạn vừa rà. Có thể dùng Khoanh thêm.")
        elif task=="scan":
            if self._scope() == "chinese":
                auto.mark_companions(value)
            candidates = auto.choose(value, self.raw.shape, self._scope(), self.corner.isChecked(),
                                     fps=self.fps, explain=True)
            if self.manual_review.isChecked():
                for t in value:
                    if t.action != "protect":
                        t.action = "keep"
            else:
                for t in candidates:
                    t.action = "replace" if self.translating and not t.companion else "erase"
            chosen = sum(t.action!="keep" for t in value)
            held = sum(bool(t.review_reason) for t in value)
            self._show_tracks(value)
            self.dirty = bool(value)
            self.status.setText(f"Tìm thấy {len(value)} cụm, đã đánh dấu {chosen} cụm cần xử lý. Xem lại rồi bấm Chạy." if value else
                                "Không phát hiện chữ. Thử quét từng khung hoặc khoanh thêm.")
            if self.manual_review.isChecked() and value:
                self.status.setText(f"Đã giữ {len(value)} cụm. Chọn Xóa hoặc Việt hóa cho các dòng cần xử lý.")
            elif held:
                self.status.setText(f"Đã chọn {chosen} cụm. Giữ {held} cụm có thể là chữ trong cảnh. "
                                    "Xem các dòng Cần xem trước khi chạy.")
        elif task=="translate":
            rows, translations = value
            for i in rows:
                t = self.tracks[i]
                t.vi = translations[t.text]
                t.action,t.companion = "replace",False
            self._selection()
            self._modified()
            self.status.setText(f"Đã dịch {len(rows)} dòng. Kiểm tra bản dịch trước khi xuất.")
        elif task=="motion":
            self.loop_start, self.loop_frames = value
            self.loop_index = 0
            self._next_preview_frame()
            self.loop.start(max(1, round(1000/self.fps)))
            self.motion.setText("Dừng xem")
            self.preview.setText("Xem gốc")
            self.status.setText(f"Phát lặp {len(self.loop_frames)/self.fps:.1f} giây · Không âm thanh")
        elif task=="preview":
            self.canvas.display(value,True)
            self.preview.setText("Xem gốc")
            self.status.setText("Kết quả tại khung hiện tại, trước khi nén video.")
        elif task=="export":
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
        self._stop_loop()
        self.timer.stop()
        self._cancel()
        super().closeEvent(event)
