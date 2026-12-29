# EN: Timeline with zoom, playhead and the A-B section to process.
# VI: Thanh thời gian có phóng to, con trỏ phát và đoạn A-B cần xử lý.
"""Thước thời gian và vùng xử lý A–B của màn hình xóa phụ đề."""
from bisect import bisect_left
from pathlib import Path
from threading import Event

import cv2

from PySide6.QtCore import QEvent, QObject, QRectF, QRunnable, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import PushButton, FluentIcon, StrongBodyLabel, TransparentToolButton

from src.desktop.ui.component.design import ACCENT, ACCENT_DARK, StudioPanel, caption, style_studio_widget
from src.desktop.ui.component.quick import ClipCover, QuickSurface


class _StripProvider(ClipCover):
    def requestImage(self, key, size, requested_size):
        index = int(key.split("/")[-1])
        size.setWidth(128)
        size.setHeight(72)
        return self.image.copy(index * 128, 0, 128, 72)


class _FilmstripResult(QObject):
    ready = Signal(object, QImage)


class _Filmstrip(QRunnable):
    """Decode representative frames off the GUI thread, one video handle per request."""

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        self.cancel = Event()
        self.result = _FilmstripResult()

    def run(self):
        if self.cancel.is_set():
            return
        cap = cv2.VideoCapture(self.path)
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frames < 2:
                return
            tiles = []
            count = min(24, frames)
            previous = -1
            for i in range(count):
                if self.cancel.is_set():
                    return
                target = int((i+.5)*frames/count)
                if frames < count*24:
                    for _ in range(target - previous - 1):
                        cap.grab()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                previous = target
                ok, image = cap.read()
                if not ok:
                    return
                h,w = image.shape[:2]
                scale = max(128/w,72/h)
                dx,dy = round(64/scale),round(36/scale)
                crop = image[max(0,h//2-dy):h//2+dy,max(0,w//2-dx):w//2+dx]
                tiles.append(cv2.resize(crop,(128,72),interpolation=cv2.INTER_AREA))
            strip = cv2.hconcat(tiles)
            image = QImage(strip.data,strip.shape[1],72,strip.strides[0],QImage.Format_BGR888)
            try:
                self.result.ready.emit(self.cancel,image.copy())
            except RuntimeError:
                # Qt may already have destroyed the sender during application shutdown.
                from shiboken6 import isValid
                if isValid(self.result):
                    raise
        except (cv2.error,ValueError,OverflowError):
            return
        finally:
            cap.release()


class _TimeRuler(QWidget):
    cue_clicked = Signal(int)
    edit_requested = Signal(str, int, str, int)
    clip_pressed = Signal(str, int)
    translated_clicked = Signal(int)
    clip_menu_requested = Signal(str, int, int, object)
    SOURCE_HEIGHT = 48
    CUE_HEIGHT = 24
    AUDIO_HEIGHT = 26
    CUE_TOP = 22

    def __init__(self, player, parent):
        super().__init__(parent)
        self.player = player
        self.drag_start = None
        self.show_regions = True
        self.source_name = ""
        self.thumbnail = QPixmap()
        self.editable = False
        self.snap_enabled = False
        self.snap_frame = -1
        self.snap_edges = []
        self.snap_playhead = 0
        self.extendable_titles = set()
        self.translations = {}
        self.grabbed = None
        self.cues = []
        self.speech = []
        self.bed_height = 0
        self.selected_cue = -1
        self.setFixedHeight(self.SOURCE_HEIGHT)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.view = QuickSurface("TimeRuler.qml", self)
        self.strip = _StripProvider()
        self.view.engine().addImageProvider("strip", self.strip)
        self.cover = ClipCover()
        self.view.engine().addImageProvider("cover", self.cover)
        self.view.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.view.setFocusPolicy(Qt.NoFocus)
        self.view.scene.setProperty("sourceHeight", self.SOURCE_HEIGHT)
        self._scroll = None
        player.video_slider.valueChanged.connect(self.sync_position)

    def attach_viewport(self, scroll):
        self._scroll = scroll
        scroll.horizontalScrollBar().valueChanged.connect(self.sync_window)
        self.sync_window()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.sync_window()

    def sync_position(self):
        slider = self.player.video_slider
        self.view.scene.setProperty("current", slider.value() - slider.minimum())
        self.view.scene.setProperty("dragStart", self.drag_start if self.drag_start is not None else -1)

    def sync_window(self):
        # Không cấp texture bằng 8 lần chiều rộng màn hình khi zoom hết mức.
        if self._scroll is None:
            return
        slider = self.player.video_slider
        frames = max(0, slider.maximum() - slider.minimum())
        offset = self._scroll.horizontalScrollBar().value()
        width = self._scroll.viewport().width()
        self.view.setGeometry(offset, 0, width, self.height())
        root = self.view.scene
        root.setProperty("offset", offset)
        root.setProperty("trackWidth", self.width())
        root.setProperty("frames", frames)
        root.setProperty("fps", float(self.player.fps or 30))
        root.setProperty("pending", self.player.current_ab_start if self.show_regions else -1)
        root.setProperty("regions", [dict(start=r.start, stop=r.stop) for r in self.player.ab_sections]
                         if self.show_regions else [])
        root.setProperty("selection", self.selected_cue)
        root.setProperty("hasCues", bool(self.cues))
        root.setProperty("hasTranslation", bool(self.translations))
        root.setProperty("editable", self.editable)
        root.setProperty("cueHeight", self.CUE_HEIGHT)
        scale = max(1, self.width() - 12) / max(1, frames)
        left, right = (offset - 9) / scale, (offset + width - 6) / scale
        root.setProperty("cues", [
            dict(row=row, start=max(0, start), stop=min(frames, end + 1), label=label, translated=self.translations.get(row,""))
            for row, start, end, label in self.cues if start <= right and end + 1 >= left
        ])
        root.setProperty("speech", [dict(start=a, stop=b, label=text, row=i)
                                    for i,(a,b,text) in enumerate(self.speech) if a <= right and b >= left])
        self.sync_position()

    def leaveEvent(self, event):
        self.view.scene.setProperty("hoverFrame", -1)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        slider = self.player.video_slider
        if event.button() == Qt.LeftButton and slider.isEnabled() and slider.maximum() > slider.minimum():
            if self.player.is_playing:
                self.player.toggle_play_pause()
            if self.editable:
                hit = self.hit_clip(event.position())
                if hit:
                    lane, row, start, stop, edge, top = hit
                    self.grabbed = (hit, event.position().x())
                    endpoints = {0, slider.maximum()}
                    for first,last in ([(a,b+1) for _,a,b,_ in self.cues]
                                       + [(a,b) for a,b,_ in self.speech]):
                        if (first,last) != (start,stop):
                            endpoints.update((first,last))
                    self.snap_edges = sorted(endpoints)
                    self.snap_playhead = slider.value() - slider.minimum()
                    slider.setFocus(Qt.MouseFocusReason)
                    self.clip_pressed.emit(lane, row)
                    event.accept()
                    return
            if self._pick_cue(event.position()):
                event.accept()
                return
            slider.setFocus(Qt.MouseFocusReason)
            slider.setSliderDown(True)
            slider.setValue(self.frame_at(event.position().x()) + slider.minimum())
            self.drag_start = (slider.value() - 1 if self.show_regions
                               and event.modifiers() & Qt.ShiftModifier else None)
            self.sync_position()
            event.accept()
            return
        super().mousePressEvent(event)

    def hit_clip(self, pos):
        bottom = self.height()-self.bed_height
        if pos.y() >= bottom:
            return
        if self.speech and pos.y() >= bottom-self.AUDIO_HEIGHT:
            items = ((i,a,b-1,t) for i,(a,b,t) in reversed(list(enumerate(self.speech))))
            top, lane = bottom-self.AUDIO_HEIGHT, "audio"
        else:
            top = self.CUE_TOP
            if not top <= pos.y() < top+self.CUE_HEIGHT*(1+bool(self.translations)):
                return
            if self.translations and pos.y() < top+self.CUE_HEIGHT:
                lane = "translation"
            else:
                lane = "text"
                top += self.CUE_HEIGHT*bool(self.translations)
            items = reversed(self.cues)
        for row,a,b,_ in items:
            rect = self._cue_rect(a,b)
            if rect.left() <= pos.x() < rect.right():
                edge = min(6, rect.width()/4)
                op = "left" if pos.x()-rect.left()<edge else "right" if rect.right()-pos.x()<edge else "move"
                return lane,row,a,b+1,op,top

    def contextMenuEvent(self, event):
        hit = self.hit_clip(event.pos()) if self.editable else None
        if hit:
            self.clip_menu_requested.emit(hit[0], hit[1], self.frame_at(event.pos().x()), event.globalPos())
            event.accept()
        else:
            super().contextMenuEvent(event)

    def frame_at(self, x):
        last = self.player.video_slider.maximum() - self.player.video_slider.minimum()
        return max(0, min(last, round((x - 6) * last / max(1, self.width() - 12))))

    def _snap(self, a, b, op, low, high):
        marks = self.snap_edges
        playhead = self.snap_playhead
        scale = max(1, self.width() - 12) / max(1, self.player.video_slider.maximum() - 1)
        best = None
        edges = (a,) if op == "left" else (b,) if op == "right" else (a, b)
        for edge in edges:
            i = bisect_left(marks, edge)
            for mark in (*marks[max(0,i-1):i+1], playhead):
                offset = mark - edge
                if low <= offset <= high and abs(offset) * scale <= 8:
                    candidate = (abs(offset), offset, mark)
                    if best is None or candidate < best:
                        best = candidate
        if best is None:
            return a,b
        _, offset, self.snap_frame = best
        return a + (offset if op != "right" else 0), b + (offset if op != "left" else 0)

    def _drag(self, x, modifiers=Qt.NoModifier):
        (lane,row,a,b,op,top),origin = self.grabbed
        total = self.player.video_slider.maximum()
        delta = round((x-origin)*(total-1)/max(1,self.width()-12))
        extend = lane != "audio" and row in self.extendable_titles
        if op == "left":
            a = max(0 if extend else a, min(b-1, a+delta))
        elif op == "right":
            b = min(total if extend else b, max(a+1,b+delta))
        else:
            shift = min(total-b,max(-a,delta))
            a,b = a+shift,b+shift
        self.snap_frame = -1
        if self.snap_enabled and delta and not modifiers & Qt.AltModifier:
            orig_a, orig_b = self.grabbed[0][2:4]
            if op == "left":
                low, high = (0 if extend else orig_a)-a, b-1-a
            elif op == "right":
                low, high = a+1-b, (total if extend else orig_b)-b
            else:
                low, high = -a,total-b
            a,b = self._snap(a,b,op,low,high)
        return lane,row,a,b,op,top

    def _pick_cue(self, pos):
        if not self.CUE_TOP <= pos.y() < self.CUE_TOP+self.CUE_HEIGHT:
            return False
        for cue in reversed(self.cues):
            row, start, end, _ = cue
            if self._cue_rect(start, end).contains(pos):
                self.cue_clicked.emit(row)
                return True
        return False

    def _cue_rect(self, start, end):
        frames = max(1, self.player.video_slider.maximum() - self.player.video_slider.minimum())
        scale = max(1, self.width() - 12) / frames
        left = min(max(0, start), frames) * scale
        right = min(max(0, end + 1), frames) * scale
        return QRectF(6 + left, self.CUE_TOP + 2 + self.CUE_HEIGHT*bool(self.translations), max(3, right - left), self.CUE_HEIGHT - 4)

    def mouseMoveEvent(self, event):
        slider = self.player.video_slider
        if self.editable:
            if self.grabbed:
                lane,row,a,b,op,top = self._drag(event.position().x(), event.modifiers())
                self.view.scene.setProperty("ghost", dict(start=a,stop=b,y=top,snap=self.snap_frame))
            else:
                hit = self.hit_clip(event.position())
                self.setCursor(Qt.SizeHorCursor if hit and hit[4] != "move" else Qt.OpenHandCursor if hit else Qt.PointingHandCursor)
        fraction = max(0.0, min(1.0, (event.position().x() - 6) / max(1, self.width() - 12)))
        self.view.scene.setProperty("hoverY", int(event.position().y()))
        self.view.scene.setProperty("hoverFrame", round(fraction * (slider.maximum() - slider.minimum())))
        if slider.isSliderDown() and event.buttons() & Qt.LeftButton:
            slider.setValue(self.frame_at(event.position().x()) + slider.minimum())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        slider = self.player.video_slider
        if self.grabbed and event.button() == Qt.LeftButton:
            lane,row,a,b,op,top = self._drag(event.position().x(), event.modifiers())
            original, origin = self.grabbed
            self.grabbed = None
            self.view.scene.setProperty("ghost", None)
            if abs(event.position().x()-origin) >= 3:
                if (a,b) != original[2:4]:
                    self.edit_requested.emit(lane,row,op,b if op == "right" else a)
            elif lane == "audio":
                slider.setValue(self.frame_at(event.position().x()) + slider.minimum())
            elif lane == "translation":
                self.translated_clicked.emit(row)
            else:
                self.cue_clicked.emit(row)
            event.accept()
            return
        if slider.isSliderDown() and event.button() == Qt.LeftButton:
            start, self.drag_start = self.drag_start, None
            if start is not None and self.show_regions and slider.isEnabled():
                slider.setValue(self.frame_at(event.position().x()) + slider.minimum())
                self.player.add_ab_range(start, slider.value() - 1)
            self.sync_position()
            slider.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _TimelineScroll(QScrollArea):
    """Phóng to thanh thời gian mà vẫn giữ một miền khung hình duy nhất."""

    def __init__(self, content, parent):
        super().__init__(parent)
        self.zoom = 1
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(content)
        self.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        style_studio_widget(self, *(
            f"""
            QScrollBar:horizontal {{ height: 8px; background: transparent; }}
            QScrollBar::handle:horizontal {{ min-width: 24px; background: {handle}; border-radius: 3px; }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
            """
            for handle in ("#C0C4D5", "#53586E")
        ))
        self.set_zoom(1, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_track()

    def _resize_track(self):
        if self.widget() is not None:
            self.widget().resize(max(1, self.viewport().width()) * self.zoom, self.widget().sizeHint().height())

    def sync_height(self):
        self.setFixedHeight(self.widget().sizeHint().height() + (8 if self.zoom > 1 else 0))
        self._resize_track()

    def set_zoom(self, zoom, position):
        self.zoom = zoom
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn if zoom > 1 else Qt.ScrollBarAlwaysOff)
        self.sync_height()
        self.horizontalScrollBar().setValue(round(self.widget().width() * position - self.viewport().width() / 2))

    def follow(self, position):
        if self.zoom > 1:
            x = round(self.widget().width() * position)
            if not self.viewport().rect().contains(self.widget().pos().x() + x, 0):
                self.ensureVisible(x, 0, 24, 0)


class Timeline(StudioPanel):
    cue_clicked = Signal(int)

    def __init__(self, player, settings, parent=None):
        super().__init__(parent)
        self.player = player
        self.history = []
        self.history_index = -1
        self._region_mode = settings is not None
        self._source_path = None
        self._strip_request = None
        body = QVBoxLayout(self)
        body.setContentsMargins(12, 4, 12, 5)
        body.setSpacing(1)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        heading = QHBoxLayout()
        heading.setSpacing(5)
        heading.addWidget(StrongBodyLabel("Timeline", self))
        heading.addSpacing(8)
        self.lane_toggle = PushButton("SRT", self)
        self.lane_toggle.setCheckable(True)
        self.lane_toggle.setFixedHeight(24)
        self.lane_toggle.setToolTip("Chuyển giữa câu SRT và các vùng chữ OCR")
        self.lane_toggle.hide()
        heading.addWidget(self.lane_toggle)
        self.heading = heading
        self.readout = caption("", self)
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.readout.setFixedHeight(21)
        heading.addWidget(self.readout, 1)
        self.status = settings.ab_status_label if settings else caption("", self)
        self.status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        heading.addWidget(self.status, 1)
        self.empty_hint = caption("Thêm video để tua và chọn đoạn xử lý.", self)
        heading.addWidget(self.empty_hint, 1)
        self.undo = self._tool_button(FluentIcon.LEFT_ARROW, "Hoàn tác chọn đoạn (Ctrl+Z)", lambda: self._step(-1))
        self.redo = self._tool_button(FluentIcon.RIGHT_ARROW, "Làm lại chọn đoạn (Ctrl+Y)", lambda: self._step(1))
        heading.addWidget(self.undo)
        heading.addWidget(self.redo)
        self.region_buttons = (settings.ab_start_btn, settings.ab_end_btn, settings.ab_clear_btn) if settings else ()
        for button in self.region_buttons:
            settings.tools_flow.removeWidget(button)
            heading.addWidget(button)
        self.zoom_out = self._tool_button(FluentIcon.ZOOM_OUT, "Thu nhỏ timeline", lambda: self._change_zoom(0.5))
        self.zoom_in = self._tool_button(FluentIcon.ZOOM_IN, "Phóng to timeline", lambda: self._change_zoom(2))
        self.zoom_fit = self._tool_button(FluentIcon.FIT_PAGE, "Hiện toàn bộ clip", self._fit_clip)
        for button in (self.zoom_out, self.zoom_in, self.zoom_fit):
            heading.addWidget(button)
        body.addLayout(heading)

        track = QWidget(self)
        track_layout = QVBoxLayout(track)
        track_layout.setContentsMargins(0, 0, 0, 0)
        track_layout.setSpacing(0)
        self.ruler = _TimeRuler(player, track)
        self.ruler.cue_clicked.connect(self.cue_clicked)
        track_layout.addWidget(self.ruler)
        slider = player.video_slider
        player.control_container.layout().removeWidget(slider)
        slider.setStyleSheet("")
        style_studio_widget(slider, *(
            f"""
            QSlider::groove:horizontal {{ height: 5px; border-radius: 2px; background: {track}; }}
            QSlider::sub-page:horizontal {{ border-radius: 2px; background: {accent}; }}
            QSlider::handle:horizontal {{
                width: 12px; margin: -4px 0; border-radius: 6px; background: {accent};
            }}
            QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{ background: {track}; }}
            QSlider:focus {{ border: 1px solid {accent}; border-radius: 3px; }}
            """
            for track, accent in (("#DFE1ED", ACCENT), ("#424659", ACCENT_DARK))
        ))
        track_layout.addWidget(slider)
        self.track_scroll = _TimelineScroll(track, self)
        body.addWidget(self.track_scroll)
        self.empty_tracks = QuickSurface("EmptyTracks.qml", self)
        self.empty_tracks.setFixedHeight(104 if settings else 0)
        body.addWidget(self.empty_tracks)
        self.ruler.attach_viewport(self.track_scroll)
        for target in (self.ruler, slider):
            target.installEventFilter(self)
        self.zoom_in.setToolTip("Phóng to timeline • Ctrl + cuộn chuột")
        self.zoom_out.setToolTip("Thu nhỏ timeline • Ctrl + cuộn chuột")
        play = QShortcut(QKeySequence(Qt.Key_Space), slider)
        play.setContext(Qt.WidgetShortcut)
        play.activated.connect(player._shortcut_toggle_play_pause)
        self.region_shortcuts = []
        for key, button in zip(("[", "]"), self.region_buttons):
            shortcut = QShortcut(QKeySequence(key), slider)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(button.click)
            self.region_shortcuts.append(shortcut)
        for key, button in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)
            self.region_shortcuts.append(shortcut)
        player.ab_loaded.connect(self._reset_history)
        player.ab_state_changed.connect(self._record_state)
        self._reset_history()
        slider.rangeChanged.connect(self._sync_controls)
        slider.valueChanged.connect(self._follow_playhead)
        self._sync_controls()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel and event.modifiers() & Qt.ShiftModifier:
            bar = self.track_scroll.horizontalScrollBar()
            delta = event.pixelDelta().y() or event.angleDelta().y()
            bar.setValue(bar.value() - delta)
            event.accept()
            return True
        if event.type() == QEvent.Wheel and event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                scroll = self.track_scroll
                bar = scroll.horizontalScrollBar()
                old_width = max(1, scroll.widget().width() - 12)
                anchor = event.position().x() - 6
                viewport_x = anchor - bar.value()
                self._change_zoom(2 if delta > 0 else 0.5)
                bar.setValue(round(anchor * (scroll.widget().width() - 12) / old_width - viewport_x))
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _reset_history(self):
        self.history.clear()
        self.history_index = -1
        self.ruler.drag_start = None
        self._record_state()

    def _record_state(self):
        state = (tuple(self.player.ab_sections), self.player.current_ab_start)
        if not self.history or self.history[self.history_index] != state:
            del self.history[self.history_index + 1:]
            self.history.append(state)
            self.history = self.history[-51:]
            self.history_index = len(self.history) - 1
        self._sync_controls()

    def _step(self, delta):
        index = self.history_index + delta
        if self._region_mode and self.player.video_slider.isEnabled() and 0 <= index < len(self.history):
            self.history_index = index
            self.player.restore_ab_state(*self.history[index])

    def _tool_button(self, icon, text, callback):
        button = TransparentToolButton(icon, self)
        button.setAccessibleName(text)
        button.setToolTip(text)
        button.setFixedSize(28, 28)
        button.clicked.connect(callback)
        return button

    def _position(self):
        slider = self.player.video_slider
        return (slider.value() - slider.minimum()) / max(1, slider.maximum() - slider.minimum())

    def _follow_playhead(self, _):
        self.track_scroll.follow(self._position())
        self._readout()

    def _readout(self):
        ruler = self.ruler
        text = ruler.view.scene.property("currentLabel") or ""
        voice = bool(ruler.speech)
        self.readout.setVisible(bool(ruler.cues or voice) and not self._region_mode)
        speech = ruler.view.scene.property("currentSpeech") or ""
        voice_text = speech if speech=="Âm thanh gốc" else "Giọng nói  "+speech
        detail = "  ·  ".join(filter(None, (text, voice_text if speech and speech != text else "")))
        self.readout.setText(detail[:65])
        self.readout.setToolTip(detail)

    def _change_zoom(self, factor):
        self.track_scroll.set_zoom(max(1, min(8, int(self.track_scroll.zoom * factor))), self._position())
        self._sync_tool_buttons()

    def _fit_clip(self):
        self.track_scroll.set_zoom(1, self._position())
        self._sync_tool_buttons()

    def _sync_tool_buttons(self):
        if hasattr(self,"sequence"):
            self.sequence.zoom()
        zoom = self.track_scroll.zoom
        self.zoom_out.setEnabled(zoom > 1)
        self.zoom_fit.setEnabled(zoom > 1)
        self.zoom_in.setEnabled(zoom < 8)

    def set_source(self, path, thumbnail=None):
        if path == self._source_path:
            return
        self._source_path = path
        if self._strip_request is not None:
            self._strip_request.set()
            self._strip_request = None
        self.ruler.view.scene.setProperty("stripUrl","")
        if path and self.player.video_slider.maximum() > 1:
            worker = _Filmstrip(path)
            self._strip_request = worker.cancel
            worker.result.ready.connect(self._show_strip, Qt.QueuedConnection)
            QThreadPool.globalInstance().start(worker)
        self.ruler.translations = {}
        self.ruler.grabbed = None
        self.lane_toggle.setChecked(False)
        self.set_audio([], [])
        self.set_rows([])
        self.ruler.source_name = Path(path).name if path else ""
        self._reset_history()
        self.ruler.thumbnail = (thumbnail.scaled(72, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                                if thumbnail is not None and not thumbnail.isNull() else QPixmap())
        self.ruler.view.scene.setProperty("clipName", self.ruler.source_name)
        self.ruler.view.scene.setProperty("thumbnailUrl", self.ruler.cover.update(self.ruler.thumbnail))
        self._fit_clip()
        self._sync_controls()

    @Slot(object,QImage)
    def _show_strip(self, request, image):
        if request is self._strip_request:
            provider = self.ruler.strip
            provider.image = image
            provider.revision += 1
            url = f"image://strip/{provider.revision}/"
            self.ruler.view.scene.setProperty("stripCount",image.width() // 128)
            self.ruler.view.scene.setProperty("stripUrl",url)

    def fit_editor(self, height):
        self.empty_tracks.setFixedHeight(max(94, min(310, round(height * .29) - 34)))
        self.ruler.SOURCE_HEIGHT = 48 if height < 700 else min(116, round(height * .12))
        self.ruler.view.scene.setProperty("sourceHeight", self.ruler.SOURCE_HEIGHT)
        self._resize_lanes()

    def show_region_tools(self, visible):
        self._region_mode = visible
        self._sync_controls()

    def set_cues(self, tracks, selected=-1, *, visible=None):
        cues = [(row, track.start, track.end, (track.text or "").partition("\n")[0])
                for row, track in enumerate(tracks) if track.action != "protect" and (visible is None or row in visible)]
        self.set_rows(cues, selected)

    def set_audio(self, speech, peaks):
        self.ruler.speech = speech
        self.ruler.view.scene.setProperty("peaks", peaks)
        self.ruler.view.scene.setProperty("hasAudio", bool(speech or peaks))
        self._resize_lanes()

    def set_rows(self, cues, selected=-1):
        cues = list(cues)
        # Đoạn đang chọn luôn nằm trên cùng khi hai cụm chữ trùng thời gian.
        cues.sort(key=lambda cue: cue[0] == selected)
        self.ruler.cues = cues
        self.ruler.selected_cue = selected
        self._resize_lanes()

    def _resize_lanes(self):
        height = self.ruler.SOURCE_HEIGHT + (self.ruler.CUE_HEIGHT if self.ruler.cues else 0)
        if self.ruler.translations:
            height += self.ruler.CUE_HEIGHT
        if self.ruler.view.scene.property("hasAudio"):
            height += self.ruler.AUDIO_HEIGHT + self.ruler.bed_height
        if height != self.ruler.height():
            self.ruler.setFixedHeight(height)
            self.track_scroll.sync_height()
        self.ruler.sync_window()
        self._readout()

    def _sync_controls(self, *_):
        slider = self.player.video_slider
        has_video = slider.maximum() > slider.minimum() and (slider.isEnabled() or self._source_path is not None)
        regions = self._region_mode and has_video
        self.empty_hint.setText("00:00:00")
        self.empty_hint.setVisible(not has_video)
        self.empty_tracks.setVisible(not has_video)
        self.track_scroll.setVisible(has_video and not getattr(getattr(self,"sequence",None),"engaged",False))
        for button in (self.zoom_out, self.zoom_in, self.zoom_fit):
            button.setVisible(has_video)
        self._sync_tool_buttons()
        self.ruler.show_regions = self._region_mode
        if not regions:
            self.ruler.drag_start = None
        self.ruler.setToolTip("Kéo để tua • Shift + kéo để chọn đoạn" if regions else self.ruler.source_name)
        for button in (self.undo, self.redo):
            button.setVisible(regions and len(self.history) > 1)
        self.undo.setEnabled(slider.isEnabled() and self.history_index > 0)
        self.redo.setEnabled(slider.isEnabled() and self.history_index + 1 < len(self.history))
        self.ruler.sync_window()
        self._readout()
        self.status.setVisible(regions)
        for button in self.region_buttons[:2]:
            button.setVisible(regions)
        if self.region_buttons:
            self.region_buttons[2].setVisible(regions and bool(
                self.player.ab_sections or self.player.current_ab_start >= 0
            ))
        for shortcut in self.region_shortcuts:
            shortcut.setEnabled(regions)
