# EN: Video preview with playback controls and tools for drawing the regions to erase or
# protect.
# VI: Khung xem video có điều khiển phát và công cụ khoanh vùng cần xóa hoặc cần giữ.
import os
import cv2
from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Qt, Signal, QRect, QObject, QEvent, QUrl, QPoint, QSignalBlocker
from PySide6.QtGui import QShortcut, QCursor, QKeySequence
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QVideoSink
from PySide6 import QtCore, QtWidgets, QtGui
from qfluentwidgets import qconfig, CardWidget, TransparentToolButton, FluentIcon, RoundMenu, Action

from src.core.config import config, tr
from src.desktop.ui.component.stage import VideoStage
from src.desktop.ui.component.quick import QuickSurface


def format_seconds_to_hms(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    total_sec = int(seconds)
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


class ClickableSlider(QtWidgets.QSlider):
    """Thanh tua video: Nhấp hoặc kéo chuột để nhảy ngay đến vị trí, cuộn chuột để tua mượt."""

    wheel_seek = Signal(int)

    def seek_at(self, x_pos: float):
        option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        slider_control = QtWidgets.QStyle.ComplexControl.CC_Slider
        sub_control = QtWidgets.QStyle.SubControl
        groove = style.subControlRect(slider_control, option, sub_control.SC_SliderGroove, self)
        handle = style.subControlRect(slider_control, option, sub_control.SC_SliderHandle, self)
        span = max(1, groove.width() - handle.width())
        position = round(x_pos - groove.left() - handle.width() / 2)
        value = style.sliderValueFromPosition(self.minimum(), self.maximum(), position, span, option.upsideDown)
        self.setValue(value)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.setSliderDown(True)
            self.seek_at(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (event.buttons() & Qt.LeftButton) and self.isSliderDown() and self.isEnabled():
            self.seek_at(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if not self.isEnabled() or self.maximum() <= self.minimum():
            event.ignore()
            return
        delta = event.angleDelta().y()
        step = 5 if delta > 0 else -5
        new_val = max(self.minimum(), min(self.maximum(), self.value() + step))
        self.setValue(new_val)
        self.wheel_seek.emit(new_val)
        event.accept()

# EN: Region coordinates are converted between the scaled preview and the real video size.
# VI: Tọa độ vùng chọn được quy đổi giữa ảnh xem trước đã thu nhỏ và kích thước thật của
# video.
class VideoDisplayComponent(QWidget):
    """
    EN: Video preview with selectable regions.
    VI: Khung xem video có thể khoanh vùng.
    """
    
    # Định nghĩa tín hiệu
    selections_changed = Signal(list)  # Tín hiệu thay đổi vùng chọn
    protected_areas_changed = Signal(list)  # Tín hiệu thay đổi vùng bảo vệ không xóa
    freehand_strokes_changed = Signal(list)  # Tín hiệu thay đổi nét cọ vẽ
    ab_loaded = Signal()
    ab_state_changed = Signal()  # Điểm đầu, điểm cuối hoặc danh sách đoạn A-B vừa đổi
    ab_sections_changed = Signal(list)  # Tín hiệu thay đổi AB section
    auto_detect_clicked = Signal()  # Tín hiệu tự động nhận diện chữ AI
    open_requested = Signal()  # Bấm vào khung trống để chọn video
    compare_mode_changed = Signal(bool)  # Tín hiệu bật/tắt so sánh trước và sau

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fit_to_space = False
        self._source_frame = None
        self._source_draw_selection = True
        self._compare_frames = None
        self.current_pixmap = None
        self._owner_parent = parent
        
        self.is_drawing = False
        # EN: Region being drawn or resized (ymin, ymax, xmin, xmax)
        # VI: Vùng đang vẽ hoặc đổi cỡ (ymin, ymax, xmin, xmax)
        self.selection_rect = (0, 0, 0, 0)
        # EN: All regions, each as (ymin, ymax, xmin, xmax)
        # VI: Mọi vùng chọn, mỗi vùng là (ymin, ymax, xmin, xmax)
        self.selection_rects = []
        self.protected_rects = []  # Vùng bảo vệ không xóa (tỷ lệ chuẩn hóa 0..1)
        self.active_selection_index = -1
        self.selected_indices = set()  # Tập hợp các chỉ mục ô được chọn (Multi-Select)
        self.active_protected_index = -1
        self.selected_protected_indices = set()
        self._drag_target_kind = None
        self._drag_history_pushed = False
        self._context_protected_index = -1
        self._selection_undo_stack = []
        self._selection_redo_stack = []
        self.drag_start_pos = None
        self.tracked_dict = {}  # Lưu trữ kết quả AI tracking {frame_no: [(xmin, xmax, ymin, ymax)]}
        self.resize_edge = None
        self.edge_size = 10
        self.enable_mouse_events = True
        
        # EN: A-B sections as [range(start, end), ...]
        # VI: Các đoạn A-B dạng [range(start, end), ...]
        self.ab_sections = []
        self.current_ab_start = -1
        
        self.__init_context_menu()
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._undo_shortcut.activated.connect(lambda: self.undo_selection() if self._can_handle_shortcut() else None)
        self._redo_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        self._redo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._redo_shortcut.activated.connect(lambda: self.redo_selection() if self._can_handle_shortcut() else None)
        
        screen = QtWidgets.QApplication.primaryScreen().size()
        self.screen_width = screen.width()
        self.screen_height = screen.height()
        
        self.video_preview_width = 960
        self.video_preview_height = self.video_preview_width * 9 // 16
        if self.screen_width // 2 < 960:
            self.video_preview_width = 640
            self.video_preview_height = self.video_preview_width * 9 // 16
            
        self.frame_width = None
        self.frame_height = None
        self.scaled_width = None
        self.scaled_height = None
        self.border_left = 0
        self.border_top = 0
        self.fps = 30

        # Timer phát video tự động
        self.playback_timer = QtCore.QTimer(self)
        self.playback_timer.timeout.connect(self._on_playback_tick)

        # QMediaPlayer & QAudioOutput phát âm thanh đồng bộ + QVideoSink Hardware Decode
        self.audio_plan = None
        self.bed_player = None
        self.stem_mix = None
        self.edit_player = None
        self.audio_offset = None
        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.media_player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(1.0)
        
        self.video_sink = QVideoSink(self)
        self.media_player.setVideoSink(self.video_sink)
        self.video_sink.videoFrameChanged.connect(self._on_video_frame_changed)
        
        self.media_player.positionChanged.connect(self._on_audio_position_changed)
        self.cut_preview = None
        self.video_source_path = None

        #  Red Mask Overlay & ️ Freehand Brush Masking
        self.show_red_mask = False
        self.draw_mode = 'box'  # 'box' hoặc 'brush'
        self.brush_size = 20
        self.freehand_strokes = []  # list các stroke {'radius': int, 'points': [(x_ratio, y_ratio)...]}
        self.current_stroke = None
        self.is_playing = False

        # Chế độ so sánh Trước và Sau dạng màn kéo chia đôi
        self.compare_mode = False
        self.compare_split_ratio = 0.5
        self._compare_orig_pixmap = None
        self._compare_after_pixmap = None
        self._dragging_compare_divider = False

        self.__init_widgets()
        self.__init_shotcuts()
        
    def __init_widgets(self):
        """
        EN: Create the child widgets.
        VI: Tạo các thành phần con.
        """
        self.regions_locked = False
        self.overlay = None  # Khung hình khác tạm thay khung xem, dùng khi bám chữ
        self.playback_filter = None
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        self.video_container = CardWidget(self)
        self.video_container.setObjectName('videoContainer')
        video_layout = QVBoxLayout()
        video_layout.setSpacing(0)
        video_layout.setContentsMargins(2, 2, 2, 2)
        video_layout.setAlignment(Qt.AlignCenter)
        
        self.black_container = QWidget(self)
        self.black_container.setObjectName('blackContainer')
        self.black_container.setStyleSheet("""
            #blackContainer {
                background-color: black;
                border-radius: 10px;
                border: 0px solid transparent;
            }
        """)
        black_layout = QVBoxLayout()
        black_layout.setContentsMargins(0, 0, 0, 0)
        black_layout.setSpacing(0)
        black_layout.setAlignment(Qt.AlignCenter)
        
        self.video_display = VideoStage(self)
        self.video_display.setMinimumSize(480, 270)
        
        self.video_display.setMouseTracking(True)
        self.empty_text = "Thả video vào đây hoặc bấm để chọn"
        self._show_empty_stage()
        self.video_display.mousePressEvent = self.selection_mouse_press
        self.video_display.mouseMoveEvent = self.selection_mouse_move
        self.video_display.mouseReleaseEvent = self.selection_mouse_release
        
        # EN: Seek slider
        # VI: Thanh tua video
        self.video_slider = ClickableSlider(Qt.Horizontal)
        self.video_slider.setMinimum(1)
        self.video_slider.setFixedHeight(16)
        self.video_slider.setMaximum(100)
        self.video_slider.setValue(1)
        self.video_slider.setCursor(Qt.PointingHandCursor)
        self.video_slider.setAccessibleName("Vị trí phát video")
        self.video_slider.wheel_seek.connect(self.sync_audio_position)
        self.video_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 4px;
                background: rgba(255, 255, 255, 0.25);
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #B9A6FA;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal:disabled {
                background: rgba(255, 255, 255, 0.14);
            }
            QSlider::add-page:horizontal {
                background: rgba(255, 255, 255, 0.25);
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #B9A6FA;
                width: 12px;
                height: 12px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 6px;
            }
            QSlider::handle:horizontal:disabled {
                background: #555555;
            }
            QSlider::handle:horizontal:hover {
                background: #B9A6FA;
                width: 14px;
                height: 14px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 7px;
            }
        """)
        self.video_slider.valueChanged.connect(self.update_time_display)
        
        # Khung chứa hiển thị video linh hoạt theo tỉ lệ khung hình (Aspect Ratio)
        self.video_display.setObjectName('videoDisplay')
        self.ratio_container = QWidget()
        ratio_layout = QVBoxLayout(self.ratio_container)
        ratio_layout.setContentsMargins(0, 0, 0, 0)
        ratio_layout.setAlignment(Qt.AlignCenter)
        ratio_layout.addWidget(self.video_display)

        self.target_aspect_ratio = 9.0 / 16.0
        self.ratio_container.setMinimumWidth(220)

        black_layout.addWidget(self.ratio_container, 1, Qt.AlignCenter)
        self.black_layout = black_layout

        outer_self = self
        class RatioEventFilter(QObject):
            def eventFilter(self, obj, event):
                if event.type() == QEvent.Resize and not outer_self._fit_to_space:
                    aspect = getattr(outer_self, 'target_aspect_ratio', 9.0 / 16.0)
                    w = obj.width()
                    if w > 0 and aspect > 0:
                        new_h = min(480, int(round(w * aspect)))
                        if new_h > 0:
                            if obj.height() != new_h:
                                obj.setFixedHeight(new_h)
                            if getattr(outer_self, 'video_display', None) is not None:
                                outer_self.video_display.setFixedSize(w, new_h)
                return False

        self._ratio_filter = RatioEventFilter(self.ratio_container)
        self.ratio_container.installEventFilter(self._ratio_filter)

        # EN: Playback controls
        # VI: Bảng điều khiển phát video
        control_container = QWidget(self)
        self.control_container = control_container
        control_layout = QVBoxLayout()
        control_layout.setContentsMargins(8, 4, 8, 6)
        control_layout.setSpacing(4)
        control_layout.addWidget(self.video_slider)
        
        self.transport = QuickSurface("player/Transport.qml", control_container)
        self.transport.setFixedHeight(34)
        bar = self.transport.scene
        bar.play.connect(self.toggle_play_pause)
        bar.stop.connect(self.stop_playback)
        bar.back.connect(self.seek_rewind)
        bar.forward.connect(self.seek_forward)
        bar.seek.connect(self.go_to_frame)
        bar.mute.connect(self.toggle_mute)
        bar.adjust.connect(self.on_volume_changed)
        control_layout.addWidget(self.transport)

        control_container.setLayout(control_layout)
        control_container.setStyleSheet("""
            background-color: #0F0F0F;
            border-bottom-left-radius: 8px;
            border-bottom-right-radius: 8px;        
        """)
        black_layout.addWidget(control_container)
        
        self.black_container.setLayout(black_layout)
        video_layout.addWidget(self.black_container)
        self.video_container.setLayout(video_layout)
        main_layout.addWidget(self.video_container)

        # Chưa chọn video thì vô hiệu hóa nút bấm
        self.set_controls_enabled(False)

    def _show_empty_stage(self):
        """Hiện thao tác thêm tệp giữa khung xem trống."""
        self.video_display.setCursor(Qt.PointingHandCursor if self.empty_text else Qt.ArrowCursor)
        self.video_display.setText(self.empty_text)

    def set_empty_text(self, text):
        self.empty_text = text
        if self.current_pixmap is None:
            self._show_empty_stage()

    def set_overlay(self, widget):
        """Đặt một khung hình khác vào đúng chỗ của khung xem, ban đầu ẩn."""
        self.overlay = widget
        self.black_layout.insertWidget(1, widget, 1)
        widget.hide()

    def show_overlay(self, visible: bool):
        """Đổi giữa khung xem và khung thay thế. Phím tắt sửa vùng tắt khi khung xem bị ẩn."""
        self.ratio_container.setVisible(not visible)
        self.overlay.setVisible(visible)

    def set_regions_enabled(self, enabled: bool):
        """Khóa thao tác vẽ, xóa vùng và đặt đoạn khi vùng không được dùng cho việc đang chọn."""
        self.regions_locked = not enabled
        for shortcut in (self.shortcut_ab_start, self.shortcut_ab_end, self.shortcut_ab_delete):
            shortcut.setEnabled(enabled)

    def enable_fit_to_space(self):
        """Cho khung hình lớn nhỏ theo chỗ trống thay vì giữ cỡ cố định gây cắt hình khi thu nhỏ cửa sổ."""
        self._fit_to_space = True
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.video_display.setMinimumSize(1, 1)
        self.ratio_container.setMinimumWidth(1)
        self._fit_preview_to_space()

    def _fit_preview_to_space(self):
        aspect = self.target_aspect_ratio
        if aspect <= 0:
            return
        room_w = max(160, self.width() - 4)
        controls_height = 0 if self.control_container.isHidden() else self.control_container.sizeHint().height()
        room_h = max(90, self.height() - controls_height - 4)
        width = min(room_w, int(room_h / aspect))
        height = max(1, int(round(width * aspect)))
        self.ratio_container.setFixedSize(width, height)
        self.video_display.setFixedSize(width, height)
        if (width, height) == (getattr(self, 'video_preview_width', 0), getattr(self, 'video_preview_height', 0)):
            return
        self.video_preview_width, self.video_preview_height = width, height
        if self._compare_frames is not None:
            self._compare_orig_pixmap, self._compare_after_pixmap = (
                self._bgr_to_qpixmap(f, width, height) for f in self._compare_frames
            )
        if self.current_pixmap is not None and self._source_frame is not None:
            self.current_pixmap = self._bgr_to_qpixmap(self._source_frame, width, height)
            self.update_preview_with_rect(draw_selection=self._source_draw_selection)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_to_space:
            self._fit_preview_to_space()

    def set_controls_enabled(self, enabled: bool):
        """Bật / Tắt bộ điều khiển video khi có / chưa có video"""
        show_controls = enabled or self.current_pixmap is not None or getattr(self,"player_mode",None) == "remover"
        if self.control_container.isHidden() == show_controls:
            self.control_container.setVisible(show_controls)
            if self._fit_to_space:
                self._fit_preview_to_space()
        self.transport.setEnabled(enabled)
        self.video_slider.setEnabled(enabled)
        self.ab_state_changed.emit()
        if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
            self.red_mask_btn.setEnabled(enabled)
        if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
            self.brush_mode_btn.setEnabled(enabled)
        if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
            self.protect_area_btn.setEnabled(enabled)
        if hasattr(self, 'clear_brush_btn') and self.clear_brush_btn:
            self.clear_brush_btn.setEnabled(enabled)

    def set_player_mode(self, mode: str):
        """Cấu hình giao diện trình phát phù hợp với từng tab chức năng:
        - 'remover': Đầy đủ trình phát + Cọ vẽ tự do + Red Mask + So sánh chia đôi + Khung chọn
        - 'extractor': Trình phát + Khung chọn khoanh vùng phụ đề (Không có cọ vẽ/Red Mask)
        - 'translator' / 'player': Trình phát video tiêu chuẩn (Không vẽ/khoanh vùng)
        """
        self.player_mode = mode
        if mode == "remover":
            if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
                self.red_mask_btn.setVisible(True)
            if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
                self.brush_mode_btn.setVisible(True)
            if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
                self.protect_area_btn.setVisible(True)
            if hasattr(self, 'clear_brush_btn') and self.clear_brush_btn:
                self.clear_brush_btn.setVisible(True)
            self.enable_mouse_events = True
        elif mode == "extractor":
            if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
                self.red_mask_btn.setVisible(False)
            if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
                self.brush_mode_btn.setVisible(False)
            if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
                self.protect_area_btn.setVisible(False)
            if hasattr(self, 'clear_brush_btn') and self.clear_brush_btn:
                self.clear_brush_btn.setVisible(False)

            self.enable_mouse_events = True
            self.draw_mode = 'box'
            self._sync_tool_mode_ui()
        else:
            if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
                self.red_mask_btn.setVisible(False)
            if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
                self.brush_mode_btn.setVisible(False)
            if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
                self.protect_area_btn.setVisible(False)
            if hasattr(self, 'clear_brush_btn') and self.clear_brush_btn:
                self.clear_brush_btn.setVisible(False)

            self.enable_mouse_events = False
            self.draw_mode = 'box'
            self._sync_tool_mode_ui()

    def toggle_mute(self):
        """Bật / Tắt tiếng preview video"""
        volume = self.transport.scene.property("volume")
        if volume:
            self._last_volume = volume
        self.on_volume_changed(0 if volume else getattr(self, "_last_volume", 80))

    def on_volume_changed(self, value: int):
        """Thay đổi âm lượng âm thanh từ 0 đến 100"""
        vol_float = max(0.0, min(1.0, value / 100.0))
        if hasattr(self, 'audio_output'):
            try:
                self.audio_output.setVolume(vol_float)
                if self.bed_player:
                    self.bed_output.setVolume(vol_float)
            except Exception:
                pass
        self.transport.scene.setProperty("volume", value)

    def set_tracked_dict(self, tracked_dict):
        """Nhận dữ liệu theo dõi từ AI và cập nhật hiển thị"""
        self.tracked_dict = tracked_dict if tracked_dict else {}
        self.update_preview_with_rect()

    def load_video_preview(self, path: str) -> bool:
        """Chỉ bật công cụ sau khi giải mã được khung hình đầu tiên."""
        with QSignalBlocker(self.video_slider):
            self.clear_display()
        if not path or not os.path.isfile(path):
            return False
        cap = cv2.VideoCapture(path)
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                return False
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        except (cv2.error, ValueError, OverflowError):
            return False
        finally:
            cap.release()

        self.set_video_path(path)
        self.set_video_parameters(frame.shape[1], frame.shape[0], fps=fps)
        self.video_slider.setRange(1, count)
        if not getattr(self, "_preview_connected", False):
            self.video_slider.valueChanged.connect(self._preview_paused_frame)
            self.video_slider.sliderReleased.connect(self._preview_after_drag)
            self._preview_connected = True
        self.set_controls_enabled(True)
        self.update_video_display(frame)
        self.update_time_display()
        return True

    def _preview_after_drag(self):
        self._preview_paused_frame(self.video_slider.value())

    def _preview_paused_frame(self, frame_no: int):
        if self.video_slider.isSliderDown() or self.is_playing or not self.video_source_path:
            return
        cap = cv2.VideoCapture(self.video_source_path)
        try:
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_no - 1))
                ok, frame = cap.read()
                if ok:
                    self.update_video_display(frame)
        finally:
            cap.release()

    def set_video_path(self, path: str):
        """Cài đặt đường dẫn tệp video nguồn để phát âm thanh đồng bộ"""
        self.video_source_path = path
        if path and os.path.exists(path) and not path.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp')):
            try:
                self.media_player.stop()
                self.media_player.setSource(QUrl.fromLocalFile(os.path.abspath(path)))
            except Exception as e:
                print(f"Lỗi nạp âm thanh video: {e}")
        else:
            try:
                self.media_player.stop()
                self.media_player.setSource(QUrl())
            except Exception:
                pass

    def set_audio_edits(self, plan):
        from src.core.audio_stems import StemMix
        if self.stem_mix is None and self.audio_plan is plan:
            return
        if self.stem_mix is not None and self.stem_mix == plan:
            return
        if self.is_playing:
            self.toggle_play_pause()
        if self.edit_player:
            self.edit_player.stop()
            self.edit_player.setSource(QUrl())
        if self.bed_player:
            self.bed_player.stop()
            self.bed_player.setSource(QUrl())
        self.stem_mix = plan if isinstance(plan,StemMix) else None
        if self.stem_mix:
            if not self.bed_player:
                self.bed_player = QMediaPlayer(self)
                self.bed_output = QAudioOutput(self)
                self.bed_player.setAudioOutput(self.bed_output)
            self.bed_player.setSource(QUrl.fromLocalFile(plan.bed))
            self.bed_output.setVolume(self.audio_output.volume())
            self.bed_output.setMuted(plan.mute_bed)
            plan = [] if plan.mute_voice else plan.parts
        self.audio_plan = plan
        self.audio_offset = None
        if plan is None:
            if self.edit_player:
                self.edit_player.setAudioOutput(None)
            self.media_player.setAudioOutput(self.audio_output)
            return
        if self.edit_player is None:
            self.edit_player = QMediaPlayer(self)
            self.media_player.playbackStateChanged.connect(self._follow_edit_state)
            self.video_slider.valueChanged.connect(self._follow_edit_audio)
        self.media_player.setAudioOutput(None)
        self.edit_player.setAudioOutput(self.audio_output)
        self.edit_player.setSource(QUrl.fromLocalFile(self.stem_mix.voice) if self.stem_mix
                                   else self.media_player.source())

    def _follow_edit_state(self, state):
        if self.audio_plan is None:
            return
        self.audio_offset = None
        if state == QMediaPlayer.PlayingState:
            self._follow_edit_audio(self.video_slider.value())
        else:
            self.edit_player.pause()
            if self.stem_mix:
                self.bed_player.pause()

    def _follow_edit_audio(self, value):
        if self.audio_plan is None or self.media_player.playbackState() != QMediaPlayer.PlayingState:
            return
        frame = value-1
        if self.stem_mix:
            target = round(frame*1000/(self.fps or 30))
            if (self.bed_player.playbackState()!=QMediaPlayer.PlayingState
                    or abs(self.bed_player.position()-target)>160):
                self.bed_player.setPosition(target)
                self.bed_player.play()
        clip = next((c for c in self.audio_plan if c.start<=frame<c.stop),None)
        if clip is None:
            self.audio_offset = None
            self.edit_player.pause()
            return
        offset = clip.source-clip.start
        target = round((frame+offset)*1000/(self.fps or 30))
        if offset != self.audio_offset or abs(self.edit_player.position()-target)>160:
            self.edit_player.setPosition(target)
            self.audio_offset = offset
        if self.edit_player.playbackState() != QMediaPlayer.PlayingState:
            self.edit_player.play()

    def sync_audio_position(self, frame_no=None):
        """Đồng bộ vị trí phát âm thanh theo khung hình hiện tại"""
        if frame_no is None:
            frame_no = self.video_slider.value()
        fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30
        target_ms = int((frame_no - 1) / fps_val * 1000)
        try:
            if abs(self.media_player.position() - target_ms) > 30:
                self.media_player.setPosition(target_ms)
        except Exception:
            pass

    def toggle_play_pause(self):
        """Phát hoặc Tạm dừng video kèm âm thanh"""
        if not self.transport.isEnabled() or self.video_slider.maximum() <= 1:
            return
        if hasattr(self, 'playback_timer') and self.playback_timer.isActive():
            self.is_playing = False
            self.transport.scene.setProperty("playing", self.is_playing)
            self.playback_timer.stop()
            try:
                self.media_player.pause()
            except Exception:
                pass
            self.video_slider.valueChanged.emit(self.video_slider.value())
        else:
            self.set_compare_mode(False)
            if self.video_slider.value() >= self.video_slider.maximum():
                self.video_slider.setValue(1)
            fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30
            interval_ms = max(10, int(1000 / fps_val))

            if self.cut_preview and self.cut_preview.active():
                self.video_slider.setValue(self.cut_preview.next_frame(self.video_slider.value())
                                           or self.cut_preview.shots[0].start+1)
            current_frame = self.video_slider.value()
            current_ms = int((current_frame - 1) / fps_val * 1000)
            try:
                self.media_player.setPosition(current_ms)
                self.media_player.play()
            except Exception as e:
                print(f"Lỗi phát âm thanh: {e}")

            import time
            self._last_tick_time = time.time()
            self._last_frame = current_frame
            self.is_playing = True
            self.transport.scene.setProperty("playing", self.is_playing)

            self.playback_timer.start(interval_ms)

    def stop_playback(self):
        """Dừng video và quay về khung hình đầu tiên"""
        self.is_playing = False
        self.transport.scene.setProperty("playing", self.is_playing)
        if hasattr(self, 'playback_timer') and self.playback_timer.isActive():
            self.playback_timer.stop()
        try:
            self.media_player.stop()
            self.media_player.setPosition(0)
        except Exception:
            pass
        self.video_slider.setValue(1)

    def seek_rewind(self):
        """Tua lùi 5 giây"""
        if not self.transport.isEnabled() or self.video_slider.maximum() <= 1:
            return
        fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30
        step = max(1, int(5 * fps_val))
        current_val = self.video_slider.value()
        new_val = max(self.video_slider.minimum(), current_val - step)
        self.video_slider.setValue(new_val)
        self.sync_audio_position(new_val)

    def seek_forward(self):
        """Tua tới 5 giây"""
        if not self.transport.isEnabled() or self.video_slider.maximum() <= 1:
            return
        fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30
        step = max(1, int(5 * fps_val))
        current_val = self.video_slider.value()
        new_val = min(self.video_slider.maximum(), current_val + step)
        self.video_slider.setValue(new_val)
        self.sync_audio_position(new_val)

    def _on_audio_position_changed(self, position_ms: int):
        """Đồng bộ mượt mờ 100% không bị lag âm thanh bằng clock thực tế của QMediaPlayer"""
        # Không còn dùng tín hiệu nhảy quãng lớn từ âm thanh, chuyển sang dùng time.time() từng frame
        pass

    def _on_video_frame_changed(self, frame):
        """Bắt khung hình từ trình phát và căn giữ tỷ lệ khớp với lớp đệm xem trước."""
        if not getattr(self, 'is_playing', False):
            return
        if not frame.isValid():
            return
        image = frame.toImage()
        if image.isNull():
            return
        if self.playback_filter is not None:
            stamp = frame.startTime()
            index = round(stamp * self.fps / 1_000_000) if stamp >= 0 and self.fps else self.video_slider.value()-1
            image = self.playback_filter(image, index)

        target_w = max(1, int(getattr(self, 'video_preview_width', 640)))
        target_h = max(1, int(getattr(self, 'video_preview_height', 360)))
        scaled_img = image.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        canvas = QtGui.QPixmap(target_w, target_h)
        canvas.fill(Qt.black)
        p = QtGui.QPainter(canvas)
        offset_x = (target_w - scaled_img.width()) // 2
        offset_y = (target_h - scaled_img.height()) // 2
        p.drawImage(offset_x, offset_y, scaled_img)
        p.end()
        self.current_pixmap = canvas
        self.update_preview_with_rect(draw_selection=True)

    def _on_playback_tick(self):
        """Tiến tới khung hình tiếp theo khi đang phát bằng cách tính toán theo thời gian thực (wall clock)"""
        import time
        fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30

        # ƯU TIÊN: Nếu người dùng đang giữ chuột kéo thanh trượt, ngừng tự động chạy và chỉ cập nhật vị trí âm thanh
        if self.video_slider.isSliderDown():
            self._last_tick_time = time.time()
            self._last_frame = self.video_slider.value()
            if hasattr(self, 'media_player') and self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                current_ms = int((self._last_frame - 1) / fps_val * 1000)
                try:
                    self.media_player.setPosition(current_ms)
                except:
                    pass
            return

        if not hasattr(self, '_last_tick_time'):
            self._last_tick_time = time.time()
            self._last_frame = self.video_slider.value()
            
        current_val = self.video_slider.value()
        max_val = self.video_slider.maximum()
        
        # Nếu user vừa kéo slider (lệch > 1 frame), cập nhật lại gốc thời gian để tránh giật lùi
        if hasattr(self, '_last_frame') and abs(current_val - self._last_frame) > 1:
            self._last_tick_time = time.time()
            self._last_frame = current_val
            # Đồng bộ lại âm thanh khi người dùng seek thủ công
            if hasattr(self, 'media_player') and self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                current_ms = int((current_val - 1) / fps_val * 1000)
                try:
                    self.media_player.setPosition(current_ms)
                except:
                    pass
            
        now = time.time()
        elapsed = now - self._last_tick_time
        frames_to_advance = int(elapsed * fps_val)
        
        if frames_to_advance >= 1:
            if self.cut_preview and self.cut_preview.sequence.engaged:
                seq = self.cut_preview.sequence
                if current_val + frames_to_advance > seq.current.stop:
                    seq.advance()
                    return
                self.video_slider.setValue(current_val + frames_to_advance)
                self._last_frame = self.video_slider.value()
                self._last_tick_time += frames_to_advance / fps_val
                return
            new_val = min(max_val, current_val + frames_to_advance)
            self._last_tick_time += (frames_to_advance / fps_val)
            
            if self.cut_preview and self.cut_preview.active():
                target = self.cut_preview.next_frame(new_val)
                if target is None:
                    self.stop_playback()
                    self.video_slider.setValue(self.cut_preview.shots[0].start+1)
                    return
                if target != new_val:
                    self.sync_audio_position(target)
                    new_val = target
            if new_val < max_val:
                self.video_slider.setValue(new_val)
                self._last_frame = new_val
            else:
                self.video_slider.setValue(max_val)
                self._last_frame = max_val
                self.stop_playback()

    def go_to_frame(self):
        slider = self.video_slider
        if not self.isVisible() or not slider.isEnabled() or slider.maximum() <= 1:
            return
        from qfluentwidgets import MessageBoxBase, SpinBox, SubtitleLabel
        if self.playback_timer.isActive():
            self.toggle_play_pause()
        dialog = MessageBoxBase(self.window())
        dialog.widget.setMinimumWidth(340)
        dialog.viewLayout.addWidget(SubtitleLabel("Đi đến khung hình", dialog))
        number = SpinBox(dialog)
        number.setRange(1, slider.maximum())
        number.setValue(slider.value())
        number.setAccessibleName("Số khung hình")
        dialog.viewLayout.addWidget(number)
        dialog.yesButton.setText("Đi đến")
        dialog.cancelButton.setText("Hủy")
        number.lineEdit().returnPressed.connect(dialog.yesButton.click)
        number.setFocus()
        number.selectAll()
        if dialog.exec() and slider.isEnabled():
            slider.setValue(number.value())
        dialog.deleteLater()

    def update_time_display(self):
        """Cập nhật đồng hồ thời gian chuẩn YouTube (MM:SS / MM:SS) và Badge Khung hình"""
        current_frame = self.video_slider.value()
        total_frames = max(1, self.video_slider.maximum())
        fps_val = self.fps if hasattr(self, 'fps') and self.fps and self.fps > 0 else 30

        current_sec = (current_frame - 1) / fps_val
        total_sec = total_frames / fps_val

        curr_str = format_seconds_to_hms(current_sec)
        total_str = format_seconds_to_hms(total_sec)

        # Rút gọn 00:MM:SS -> MM:SS kiểu YouTube
        if curr_str.startswith("00:"):
            curr_str = curr_str[3:]
        if total_str.startswith("00:"):
            total_str = total_str[3:]

        bar = self.transport.scene
        bar.setProperty("clock", f"{curr_str} / {total_str}")
        bar.setProperty("canSeek", total_frames > 1 and self.frame_width is not None)
        bar.setProperty("frames", "-- / --" if self.frame_width is None or self.frame_height is None
                        else f"{current_frame} / {total_frames}")

    def _can_handle_shortcut(self) -> bool:
        """Kiểm tra phím tắt chỉ chạy khi trình phát đang hiển thị và không gõ trong ô nhập."""
        if not self.isVisible():
            return False
        if hasattr(self, 'video_slider') and not self.video_slider.isEnabled():
            return False
        fw = QtWidgets.QApplication.focusWidget()
        if fw is not None and isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox)):
            return False
        return True

    def _shortcut_toggle_play_pause(self):
        if self._can_handle_shortcut():
            self.toggle_play_pause()

    def _shortcut_delete_selection(self):
        if self._can_handle_shortcut() and self.enable_mouse_events and not self.regions_locked:
            self.__handle_delete_selection()

    def _shortcut_clear_selections(self):
        if self._can_handle_shortcut() and self.enable_mouse_events and not self.regions_locked:
            self.clear_selections()

    def __init_shotcuts(self):
        """Khởi tạo phím tắt trong phạm vi thành phần trình phát."""
        ctx = Qt.WidgetWithChildrenShortcut
        self.shortcut_ab_start = QShortcut(QtGui.QKeySequence("["), self)
        self.shortcut_ab_start.activated.connect(self.__handle_mark_for_ab_start)
        self.shortcut_ab_start.setContext(ctx)

        self.shortcut_ab_end = QShortcut(QtGui.QKeySequence("]"), self)
        self.shortcut_ab_end.activated.connect(self.__handle_mark_for_ab_end)
        self.shortcut_ab_end.setContext(ctx)

        self.shortcut_ab_delete = QShortcut(QtGui.QKeySequence("\\"), self)
        self.shortcut_ab_delete.activated.connect(self.__handle_delete_ab_section)
        self.shortcut_ab_delete.setContext(ctx)

        self.shortcut_delete_selection = QShortcut(QtGui.QKeySequence.Delete, self)
        self.shortcut_delete_selection.activated.connect(self._shortcut_delete_selection)
        self.shortcut_delete_selection.setContext(ctx)

        self.shortcut_clear_all_selections = QShortcut(QtGui.QKeySequence("Ctrl+Delete"), self)
        self.shortcut_clear_all_selections.activated.connect(self._shortcut_clear_selections)
        self.shortcut_clear_all_selections.setContext(ctx)

        self.shortcut_right = QShortcut(QtGui.QKeySequence(Qt.Key_Right), self)
        self.shortcut_right.activated.connect(lambda: self.__adjust_slider_value(self.fps))
        self.shortcut_right.setContext(ctx)

        self.shortcut_left = QShortcut(QtGui.QKeySequence(Qt.Key_Left), self)
        self.shortcut_left.activated.connect(lambda: self.__adjust_slider_value(-self.fps))
        self.shortcut_left.setContext(ctx)

        self.shortcut_ctrl_right = QShortcut(QtGui.QKeySequence("Ctrl+Right"), self)
        self.shortcut_ctrl_right.activated.connect(lambda: self.__adjust_slider_value(self.fps * 5))
        self.shortcut_ctrl_right.setContext(ctx)

        self.shortcut_ctrl_left = QShortcut(QtGui.QKeySequence("Ctrl+Left"), self)
        self.shortcut_ctrl_left.activated.connect(lambda: self.__adjust_slider_value(-self.fps * 5))
        self.shortcut_ctrl_left.setContext(ctx)

        self.shortcut_shift_right = QShortcut(QtGui.QKeySequence("Shift+Right"), self)
        self.shortcut_shift_right.activated.connect(lambda: self.__adjust_slider_value(1))
        self.shortcut_shift_right.setContext(ctx)

        self.shortcut_shift_left = QShortcut(QtGui.QKeySequence("Shift+Left"), self)
        self.shortcut_shift_left.activated.connect(lambda: self.__adjust_slider_value(-1))
        self.shortcut_shift_left.setContext(ctx)

        self.shortcut_j = QShortcut(QtGui.QKeySequence("J"), self)
        self.shortcut_j.activated.connect(lambda: self.__adjust_slider_value(int(-self.fps * 10)))
        self.shortcut_j.setContext(ctx)

        self.shortcut_k = QShortcut(QtGui.QKeySequence("K"), self)
        self.shortcut_k.activated.connect(self._shortcut_toggle_play_pause)
        self.shortcut_k.setContext(ctx)

        self.shortcut_l = QShortcut(QtGui.QKeySequence("L"), self)
        self.shortcut_l.activated.connect(lambda: self.__adjust_slider_value(int(self.fps * 10)))
        self.shortcut_l.setContext(ctx)

        self.shortcut_comma = QShortcut(QtGui.QKeySequence(","), self)
        self.shortcut_comma.activated.connect(lambda: self.__adjust_slider_value(-1))
        self.shortcut_comma.setContext(ctx)

        self.shortcut_period = QShortcut(QtGui.QKeySequence("."), self)
        self.shortcut_period.activated.connect(lambda: self.__adjust_slider_value(1))
        self.shortcut_period.setContext(ctx)

        self.shortcut_space = QShortcut(QtGui.QKeySequence(Qt.Key_Space), self)
        self.shortcut_space.activated.connect(self._shortcut_toggle_play_pause)
        self.shortcut_space.setContext(ctx)

        self.shortcut_num_0 = QShortcut(QtGui.QKeySequence("0"), self); self.shortcut_num_0.activated.connect(lambda: self.__jump_to_percent(0.0)); self.shortcut_num_0.setContext(ctx)
        self.shortcut_num_1 = QShortcut(QtGui.QKeySequence("1"), self); self.shortcut_num_1.activated.connect(lambda: self.__jump_to_percent(0.1)); self.shortcut_num_1.setContext(ctx)
        self.shortcut_num_2 = QShortcut(QtGui.QKeySequence("2"), self); self.shortcut_num_2.activated.connect(lambda: self.__jump_to_percent(0.2)); self.shortcut_num_2.setContext(ctx)
        self.shortcut_num_3 = QShortcut(QtGui.QKeySequence("3"), self); self.shortcut_num_3.activated.connect(lambda: self.__jump_to_percent(0.3)); self.shortcut_num_3.setContext(ctx)
        self.shortcut_num_4 = QShortcut(QtGui.QKeySequence("4"), self); self.shortcut_num_4.activated.connect(lambda: self.__jump_to_percent(0.4)); self.shortcut_num_4.setContext(ctx)
        self.shortcut_num_5 = QShortcut(QtGui.QKeySequence("5"), self); self.shortcut_num_5.activated.connect(lambda: self.__jump_to_percent(0.5)); self.shortcut_num_5.setContext(ctx)
        self.shortcut_num_6 = QShortcut(QtGui.QKeySequence("6"), self); self.shortcut_num_6.activated.connect(lambda: self.__jump_to_percent(0.6)); self.shortcut_num_6.setContext(ctx)
        self.shortcut_num_7 = QShortcut(QtGui.QKeySequence("7"), self); self.shortcut_num_7.activated.connect(lambda: self.__jump_to_percent(0.7)); self.shortcut_num_7.setContext(ctx)
        self.shortcut_num_8 = QShortcut(QtGui.QKeySequence("8"), self); self.shortcut_num_8.activated.connect(lambda: self.__jump_to_percent(0.8)); self.shortcut_num_8.setContext(ctx)
        self.shortcut_num_9 = QShortcut(QtGui.QKeySequence("9"), self); self.shortcut_num_9.activated.connect(lambda: self.__jump_to_percent(0.9)); self.shortcut_num_9.setContext(ctx)

    def update_video_display(self, frame, draw_selection=True, source=None):
        """Cập nhật khung hình xem trước siêu tốc, mượt mà không giật lag."""
        if frame is None:
            return
        # Giữ bản gốc để vẽ lại sắc nét khi cửa sổ đổi kích thước
        self._source_frame = frame if source is None else source
        self._source_draw_selection = draw_selection

        target_w = getattr(self, 'video_preview_width', 640)
        target_h = getattr(self, 'video_preview_height', 360)
        if frame.shape[1] != target_w or frame.shape[0] != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Chuyển đổi OpenCV BGR sang QImage và QPixmap siêu nhanh
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        image = QtGui.QImage(rgb_frame.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(image)
        
        # Lưu trữ pixmap hiện tại và thực hiện vẽ phủ khung chọn trong duy nhất một lượt
        if self.video_display.text():
            self.video_display.setText("")
            self.video_display.setCursor(Qt.ArrowCursor)
        self.current_pixmap = pix
        self.update_preview_with_rect(draw_selection=draw_selection)

    @staticmethod
    def _bgr_to_qpixmap(frame, target_w: int, target_h: int) -> QtGui.QPixmap:
        if frame.shape[1] != target_w or frame.shape[0] != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        image = QtGui.QImage(rgb_frame.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(image.copy())

    def set_comparison_frames(self, orig_frame, after_frame):
        """Nạp cặp khung hình trước và sau để so sánh chia đôi trực tiếp trên khung video."""
        if orig_frame is None or after_frame is None:
            self.clear_comparison_frames()
            return
        target_w = max(1, int(getattr(self, 'video_preview_width', 640)))
        target_h = max(1, int(getattr(self, 'video_preview_height', 360)))
        self._compare_frames = (orig_frame, after_frame)
        self._compare_orig_pixmap = self._bgr_to_qpixmap(orig_frame, target_w, target_h)
        self._compare_after_pixmap = self._bgr_to_qpixmap(after_frame, target_w, target_h)
        self.compare_mode = True
        self.compare_mode_changed.emit(True)
        self.update_preview_with_rect(draw_selection=False)

    def set_compare_mode(self, enabled: bool):
        """Bật hoặc tắt chế độ so sánh chia đôi trước và sau."""
        want = bool(enabled) and (self._compare_orig_pixmap is not None and self._compare_after_pixmap is not None)
        if getattr(self, 'compare_mode', False) == want:
            return
        self.compare_mode = want
        self.compare_mode_changed.emit(want)
        if want:
            self.update_preview_with_rect(draw_selection=False)
        else:
            if self._compare_orig_pixmap is not None:
                self.current_pixmap = self._compare_orig_pixmap.copy()
            self.update_preview_with_rect(draw_selection=True)

    def clear_comparison_frames(self):
        """Xóa bộ nhớ đệm khung hình so sánh trước và sau."""
        was_compare = getattr(self, 'compare_mode', False)
        self._compare_frames = None
        self._compare_orig_pixmap = None
        self._compare_after_pixmap = None
        self.compare_mode = False
        self._dragging_compare_divider = False
        if was_compare:
            self.compare_mode_changed.emit(False)

    def clear_display(self):
        """Đặt lại trình phát về trạng thái trống ban đầu khi không còn tác vụ."""
        self.stop_playback()
        self.set_video_path(None)
        self.clear_comparison_frames()
        self.current_pixmap = None
        self._source_frame = None
        self.frame_width = None
        self.frame_height = None
        self.video_slider.setRange(1, 1)
        self.clear_selection_history()
        self.selection_rect = (0, 0, 0, 0)
        self.is_drawing = False
        self.brush_strokes = []
        self.current_stroke = None
        self.selection_rects = []
        self.protected_rects = []
        self.freehand_strokes = []
        self.tracked_dict = {}
        self.ab_sections = []
        self.current_ab_start = -1
        self.ab_state_changed.emit()
        self.active_selection_index = -1
        self.selected_indices.clear()
        self.video_display.setPixmap(QtGui.QPixmap())
        self._show_empty_stage()
        self.set_controls_enabled(False)
        self.update_time_display()
    
    def _sync_tool_mode_ui(self):
        """Đồng bộ trạng thái bật/tắt của các nút công cụ và nhãn trạng thái tương ứng."""
        if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
            self.brush_mode_btn.blockSignals(True)
            self.brush_mode_btn.setChecked(self.draw_mode == 'brush')
            self.brush_mode_btn.blockSignals(False)
        if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
            self.protect_area_btn.blockSignals(True)
            self.protect_area_btn.setChecked(self.draw_mode == 'protect')
            self.protect_area_btn.blockSignals(False)
        if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
            self.red_mask_btn.blockSignals(True)
            self.red_mask_btn.setChecked(bool(self.show_red_mask))
            self.red_mask_btn.blockSignals(False)
        if hasattr(self, 'tool_mode_status_label') and self.tool_mode_status_label:
            if self.draw_mode == 'brush':
                base_text = "Chế độ: Vẽ cọ tự do"
            elif self.draw_mode == 'protect':
                base_text = "Chế độ: Khoanh vùng bảo vệ không xóa"
            else:
                base_text = "Chế độ: Khoanh hộp vùng xóa"
            if self.show_red_mask:
                base_text = f"{base_text} | Đang bật lớp phủ đỏ"
            self.tool_mode_status_label.setText(base_text)

    def toggle_protect_mode(self):
        """Chuyển đổi chế độ khoanh vùng bảo vệ không xóa (kéo chuột trái để thêm, chuột phải vào khung để xóa)."""
        if self.draw_mode != 'protect':
            self.draw_mode = 'protect'
            if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
                self.protect_area_btn.setToolTip("Đang bật: Khoanh vùng bảo vệ (chuột phải vào khung xanh để xóa)")
            self.video_display.setCursor(Qt.CrossCursor)
        else:
            self.draw_mode = 'box'
            if hasattr(self, 'protect_area_btn') and self.protect_area_btn:
                self.protect_area_btn.setToolTip("Khoanh vùng bảo vệ không xóa")
            self.video_display.setCursor(Qt.ArrowCursor)
        self._sync_tool_mode_ui()
        self.update_preview_with_rect()

    def toggle_red_mask(self):
        """Bật / Tắt xem trước lớp phủ đỏ vùng mặt nạ"""
        self.show_red_mask = not self.show_red_mask
        if hasattr(self, 'red_mask_btn') and self.red_mask_btn:
            if self.show_red_mask:
                self.red_mask_btn.setToolTip("Tắt xem trước lớp phủ đỏ vùng mặt nạ")
            else:
                self.red_mask_btn.setToolTip("Bật xem trước lớp phủ đỏ vùng mặt nạ")
        self._sync_tool_mode_ui()
        self.update_preview_with_rect()

    def toggle_draw_mode(self):
        """Chuyển đổi qua lại giữa chế độ khoanh hộp và vẽ cọ tự do"""
        if self.draw_mode != 'brush':
            self.draw_mode = 'brush'
            if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
                self.brush_mode_btn.setToolTip("Chế độ: Vẽ cọ tự do. Chuột trái để vẽ, chuột phải để xóa")
            self.video_display.setCursor(Qt.CrossCursor)
        else:
            self.draw_mode = 'box'
            if hasattr(self, 'brush_mode_btn') and self.brush_mode_btn:
                self.brush_mode_btn.setToolTip("Chế độ: Khoanh hộp vùng xóa")
            self.video_display.setCursor(Qt.ArrowCursor)
        self._sync_tool_mode_ui()
        self.update_preview_with_rect()

    def clear_freehand_strokes(self):
        """Xóa tất cả các nét cọ vẽ tự do"""
        if getattr(self, 'freehand_strokes', None) or getattr(self, 'brush_strokes', None):
            self._push_selection_history()
        self.freehand_strokes = []
        self.brush_strokes = []
        self.current_stroke = None
        self.update_preview_with_rect()
        self.freehand_strokes_changed.emit([])

    def update_preview_with_rect(self, rect=None, draw_selection=True):
        """Cập nhật bản xem trước kèm khung vùng chọn, cọ vẽ và màn so sánh chia đôi."""
        if not hasattr(self, 'current_pixmap') or self.current_pixmap is None:
            return

        if rect is not None and 0 <= self.active_selection_index < len(self.selection_rects):
            self.selection_rects[self.active_selection_index] = rect

        # Chế độ so sánh Trước và Sau dạng chia đôi màn hình
        if getattr(self, 'compare_mode', False) and self._compare_orig_pixmap is not None and self._compare_after_pixmap is not None:
            pw = self._compare_orig_pixmap.width()
            ph = self._compare_orig_pixmap.height()
            split_x = max(12, min(pw - 12, int(pw * getattr(self, 'compare_split_ratio', 0.5))))
            comp_pix = self._compare_after_pixmap.copy()
            cp = QtGui.QPainter(comp_pix)
            cp.setRenderHint(QtGui.QPainter.Antialiasing)
            cp.drawPixmap(QRect(0, 0, split_x, ph), self._compare_orig_pixmap, QRect(0, 0, split_x, ph))
            cp.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 2))
            cp.drawLine(split_x, 0, split_x, ph)
            cy = ph // 2
            cp.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 255, 245)))
            cp.setPen(QtGui.QPen(QtGui.QColor(15, 23, 42, 200), 1.5))
            cp.drawEllipse(QPoint(split_x, cy), 10, 10)
            font = QtGui.QFont("Segoe UI", 9, QtGui.QFont.Bold)
            cp.setFont(font)
            for lbl, lx, bg_col in (("Trước", 10, QtGui.QColor(15, 23, 42, 185)), ("Sau", max(10, pw - 58), QtGui.QColor(16, 124, 65, 200))):
                badge_rect = QRect(lx, 10, 48, 22)
                cp.setPen(Qt.NoPen)
                cp.setBrush(QtGui.QBrush(bg_col))
                cp.drawRoundedRect(badge_rect, 6, 6)
                cp.setPen(QtGui.QColor(255, 255, 255))
                cp.drawText(badge_rect, Qt.AlignCenter, lbl)
            cp.end()
            self.video_display.setPixmap(comp_pix)
            return

        pixmap_copy = self.current_pixmap.copy()
        if not draw_selection or self.video_display.frame.shot is not None:
            self.video_display.setPixmap(pixmap_copy)
            return
            
        painter = QtGui.QPainter(pixmap_copy)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        
        pixmap_size = self.current_pixmap.size()
        pw, ph = pixmap_size.width(), pixmap_size.height()

        # 1 & 2. VẼ LỚP PHỦ ĐỎ VÙNG XÓA + NÉT CỌ TỰ DO VÀ ĐỤC LỖ THEO NÉT TẨY / VÙNG BẢO VỆ
        all_strokes = list(self.freehand_strokes)
        if getattr(self, 'current_stroke', None) and self.current_stroke.get('points'):
            all_strokes.append(self.current_stroke)

        if self.show_red_mask or len(all_strokes) > 0:
            mask_pix = QtGui.QPixmap(pw, ph)
            mask_pix.fill(QtCore.Qt.transparent)
            mpainter = QtGui.QPainter(mask_pix)
            mpainter.setRenderHint(QtGui.QPainter.Antialiasing)

            if self.show_red_mask:
                mpainter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)
                mpainter.setBrush(QtGui.QBrush(QtGui.QColor(255, 0, 0, 110)))
                mpainter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0, 160), 2))
                for r in self.selection_rects:
                    ymin, ymax, xmin, xmax = r
                    pixel_rect = QRect(int(xmin * pw), int(ymin * ph), int((xmax - xmin) * pw), int((ymax - ymin) * ph))
                    mpainter.drawRect(pixel_rect)

            b_left = float(getattr(self, 'border_left', 0.0) or 0.0)
            b_top = float(getattr(self, 'border_top', 0.0) or 0.0)
            w_scale = max(1e-4, 1.0 - 2.0 * b_left)
            h_scale = max(1e-4, 1.0 - 2.0 * b_top)
            for stroke in all_strokes:
                pts = stroke.get('points', [])
                if not pts:
                    continue
                r_val = stroke.get('radius', 20)
                is_norm_r = isinstance(r_val, (int, float)) and 0 < r_val <= 1.0
                thick = max(6, int(r_val * pw * w_scale * 2.0)) if is_norm_r else max(6, int(r_val))
                is_eraser = stroke.get('is_eraser', False)
                is_video_space = bool(stroke.get('video_space', False))

                if is_eraser:
                    mpainter.setCompositionMode(QtGui.QPainter.CompositionMode_Clear)
                    stroke_pen = QtGui.QPen(QtCore.Qt.transparent, thick, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                else:
                    mpainter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)
                    if self.show_red_mask:
                        stroke_pen = QtGui.QPen(QtGui.QColor(255, 0, 0, 140), thick, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                    else:
                        stroke_pen = QtGui.QPen(QtGui.QColor(0, 230, 255, 180), thick, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

                mpainter.setPen(stroke_pen)
                def _to_px_pt(pt_xy):
                    rx, ry = float(pt_xy[0]), float(pt_xy[1])
                    if is_video_space:
                        rx = rx * w_scale + b_left
                        ry = ry * h_scale + b_top
                    return QPoint(int(rx * pw), int(ry * ph))

                if len(pts) == 1:
                    mpainter.drawPoint(_to_px_pt(pts[0]))
                else:
                    for i in range(len(pts) - 1):
                        mpainter.drawLine(_to_px_pt(pts[i]), _to_px_pt(pts[i + 1]))

            if self.show_red_mask and getattr(self, 'protected_rects', None):
                mpainter.setCompositionMode(QtGui.QPainter.CompositionMode_Clear)
                mpainter.setPen(QtCore.Qt.NoPen)
                mpainter.setBrush(QtGui.QBrush(QtCore.Qt.transparent))
                for prect in self.protected_rects:
                    pymin, pymax, pxmin, pxmax = prect
                    p_rect = QRect(int(pxmin * pw), int(pymin * ph), int((pxmax - pxmin) * pw), int((pymax - pymin) * ph))
                    mpainter.drawRect(p_rect)

            mpainter.end()
            painter.drawPixmap(0, 0, mask_pix)

        # 3. VẼ HỘP VÙNG TÌM KIẾM ROI VÀ KHUNG CHỌN ĐA VÙNG (NÉT ĐỨT PHÂN BIỆT RÕ VỚI MASK)
        if draw_selection:
            for i, rect in enumerate(self.selection_rects):
                is_selected = (i in self.selected_indices) or (i == self.active_selection_index)
                if is_selected:
                    # ROI đang chọn: Nét đứt màu xanh chàm (#6366F1), độ dày 2px kèm nền trong suốt nhẹ
                    pen = QtGui.QPen(QtGui.QColor(99, 102, 241), 2, Qt.DashLine)
                    brush = QtGui.QBrush(QtGui.QColor(99, 102, 241, 35))
                else:
                    # ROI không chọn: Nét đứt màu xanh lam trung tính (#38BDF8), độ dày 1.5px
                    pen = QtGui.QPen(QtGui.QColor(56, 189, 248), 1.5, Qt.DashLine)
                    brush = Qt.NoBrush
                
                painter.setPen(pen)
                painter.setBrush(brush)
                ymin, ymax, xmin, xmax = rect
                pixel_rect = QRect(int(xmin * pw), int(ymin * ph), int((xmax - xmin) * pw), int((ymax - ymin) * ph))
                painter.drawRect(pixel_rect)
            
            for prect in getattr(self, 'protected_rects', []):
                pymin, pymax, pxmin, pxmax = prect
                p_rect = QRect(int(pxmin * pw), int(pymin * ph), int((pxmax - pxmin) * pw), int((pymax - pymin) * ph))
                painter.setPen(QtGui.QPen(QtGui.QColor(34, 197, 94), 2, Qt.DashLine))
                painter.setBrush(QtGui.QBrush(QtGui.QColor(34, 197, 94, 40)))
                painter.drawRect(p_rect)
                if p_rect.height() >= 16 and p_rect.width() >= 48:
                    painter.setPen(QtGui.QPen(QtGui.QColor(187, 247, 208)))
                    painter.drawText(p_rect.left() + 4, p_rect.top() + 14, "Bảo vệ")

            if self.is_drawing and any(self.selection_rect):
                if getattr(self, 'draw_mode', 'box') == 'protect':
                    pen = QtGui.QPen(QtGui.QColor(34, 197, 94), 2, Qt.DashLine)
                    painter.setBrush(QtGui.QBrush(QtGui.QColor(34, 197, 94, 35)))
                else:
                    pen = QtGui.QPen(QtGui.QColor(99, 102, 241), 2, Qt.DashLine)
                    painter.setBrush(QtGui.QBrush(QtGui.QColor(99, 102, 241, 25)))
                painter.setPen(pen)
                ymin, ymax, xmin, xmax = self.selection_rect
                pixel_rect = QRect(int(xmin * pw), int(ymin * ph), int((xmax - xmin) * pw), int((ymax - ymin) * ph))
                painter.drawRect(pixel_rect)

        # 4. VẼ KHUNG BÁM ĐUỔI AI (TRACKED BOXES) MÀU ĐỎ TRONG SUỐT
        if hasattr(self, 'tracked_dict') and getattr(self, 'video_slider', None):
            current_frame_no = self.video_slider.value()
            tracked_boxes = self.tracked_dict.get(current_frame_no, [])
            if tracked_boxes:
                # Nền đỏ nhạt, viền đỏ đậm
                track_pen = QtGui.QPen(QtGui.QColor(255, 0, 0, 200), 2, Qt.DashLine)
                track_brush = QtGui.QBrush(QtGui.QColor(255, 0, 0, 50))
                painter.setPen(track_pen)
                painter.setBrush(track_brush)
                
                vw = getattr(self, 'frame_width', None)
                vh = getattr(self, 'frame_height', None)
                if vw and vh and vw > 0 and vh > 0:
                    border_left = getattr(self, 'border_left', 0.0)
                    border_top = getattr(self, 'border_top', 0.0)
                    w_scale = 1.0 - 2 * border_left
                    h_scale = 1.0 - 2 * border_top

                    for box in tracked_boxes:
                        # tracked_dict có dạng (xmin, xmax, ymin, ymax) theo pixel tuyệt đối của video
                        xmin, xmax, ymin, ymax = box
                        # Chuyển đổi sang tỷ lệ gốc rồi ánh xạ lên preview (có padding)
                        true_xmin_ratio = xmin / vw
                        true_xmax_ratio = xmax / vw
                        true_ymin_ratio = ymin / vh
                        true_ymax_ratio = ymax / vh
                        
                        display_xmin = int((true_xmin_ratio * w_scale + border_left) * pw)
                        display_xmax = int((true_xmax_ratio * w_scale + border_left) * pw)
                        display_ymin = int((true_ymin_ratio * h_scale + border_top) * ph)
                        display_ymax = int((true_ymax_ratio * h_scale + border_top) * ph)
                        
                        pixel_rect = QRect(display_xmin, display_ymin, display_xmax - display_xmin, display_ymax - display_ymin)
                        painter.drawRect(pixel_rect)

        # Đã gỡ bỏ tính năng vẽ đường ranh giới chia đôi màn hình
            
        # EN: Draw the A-B sections
        # VI: Vẽ các đoạn A-B
        total_frames = self.video_slider.maximum()
        if total_frames > 0 and self.ab_sections:
            ab_rect_height = 5
            ab_rect_y = pixmap_copy.height() - ab_rect_height
            
            painter.setPen(Qt.NoPen)
            painter.setBrush(QtGui.QColor(255, 255, 255, 128))
            
            left_margin = 15
            right_margin = 15
            available_width = pixmap_copy.width() - left_margin - right_margin
            
            for section_range in self.ab_sections:
                start_x = left_margin + int((section_range.start / total_frames) * available_width)
                end_x = left_margin + int((section_range.stop / total_frames) * available_width)
                
                painter.drawRect(start_x, ab_rect_y, end_x - start_x, ab_rect_height)
        
        if self.current_ab_start >= 0 and total_frames > 0:
            left_margin = 15
            right_margin = 15
            available_width = pixmap_copy.width() - left_margin - right_margin
            
            start_x = left_margin + int((self.current_ab_start / total_frames) * available_width)
            
            pen = QtGui.QPen(QtGui.QColor(255, 255, 255))
            pen.setWidth(2)
            painter.setPen(pen)
            
            ab_line_height = 5
            ab_line_y = pixmap_copy.height() - ab_line_height
            painter.drawLine(start_x, ab_line_y, start_x, pixmap_copy.height())
        
        painter.end()
        
        self.video_display.setPixmap(pixmap_copy)
    
    def selection_mouse_press(self, event):
        """Xử lý sự kiện nhấn chuột trên vùng hiển thị video."""
        if self.current_pixmap is None:
            if self.video_display.text() and event.button() == Qt.LeftButton:
                self.open_requested.emit()
            return
        pos = event.position().toPoint()
        video_display_width = self.video_display.width()
        video_display_height = self.video_display.height()

        if getattr(self, 'compare_mode', False) and video_display_width > 0:
            if event.button() == Qt.LeftButton:
                split_x = int(video_display_width * getattr(self, 'compare_split_ratio', 0.5))
                if abs(pos.x() - split_x) <= 14:
                    self._dragging_compare_divider = True
            return

        if self.regions_locked or not self.enable_mouse_events:
            if event.button() == Qt.RightButton:
                self.context_menu.exec(event.globalPosition().toPoint())
            return

        y_ratio = max(0, min(1, pos.y() / video_display_height if video_display_height > 0 else 0))
        x_ratio = max(0, min(1, pos.x() / video_display_width if video_display_width > 0 else 0))

        if getattr(self, 'draw_mode', 'box') == 'brush':
            b_left = float(getattr(self, 'border_left', 0.0) or 0.0)
            b_top = float(getattr(self, 'border_top', 0.0) or 0.0)
            w_scale = max(1e-4, 1.0 - 2.0 * b_left)
            h_scale = max(1e-4, 1.0 - 2.0 * b_top)
            vx = max(0.0, min(1.0, (x_ratio - b_left) / w_scale))
            vy = max(0.0, min(1.0, (y_ratio - b_top) / h_scale))
            norm_r = float(getattr(self, 'brush_size', 20)) / max(1.0, float(video_display_width) * w_scale * 2.0) if video_display_width > 0 else float(getattr(self, 'brush_size', 20))
            if event.button() == Qt.RightButton:
                self.is_drawing_stroke = True
                self.current_stroke = {
                    'radius': norm_r,
                    'points': [(vx, vy)],
                    'is_eraser': True,
                    'video_space': True,
                }
                self.update_preview_with_rect()
            elif event.button() == Qt.LeftButton:
                self.is_drawing_stroke = True
                self.current_stroke = {
                    'radius': norm_r,
                    'points': [(vx, vy)],
                    'is_eraser': False,
                    'video_space': True,
                }
                self.update_preview_with_rect()
            return

        self._drag_history_pushed = False
        self._drag_target_kind = None
        self._context_protected_index = -1

        if getattr(self, 'draw_mode', 'box') == 'protect':
            for pi in range(len(self.protected_rects) - 1, -1, -1):
                py1, py2, px1, px2 = self.protected_rects[pi]
                p_rect = QRect(
                    int(px1 * video_display_width),
                    int(py1 * video_display_height),
                    int((px2 - px1) * video_display_width),
                    int((py2 - py1) * video_display_height),
                )
                if self.is_on_rect_edge(pos, p_rect) or p_rect.contains(pos):
                    if event.button() == Qt.RightButton:
                        self._push_selection_history()
                        self.protected_rects.pop(pi)
                        self.selected_protected_indices.clear()
                        self.active_protected_index = len(self.protected_rects) - 1
                        self.protected_areas_changed.emit(self.protected_rects)
                        self.update_preview_with_rect()
                        return
                    if event.button() == Qt.LeftButton:
                        self.selected_indices.clear()
                        self.active_selection_index = -1
                        self.selected_protected_indices = {pi}
                        self.active_protected_index = pi
                        self._drag_target_kind = 'protect'
                        self.resize_edge = self.get_resize_edge(pos, p_rect) if self.is_on_rect_edge(pos, p_rect) else "move"
                        self.drag_start_pos = (y_ratio, x_ratio)
                        self.update_preview_with_rect()
                        return
            if event.button() == Qt.RightButton:
                self._exec_context_menu(event.globalPosition().toPoint(), protected_index=-1)
                return
            if event.button() == Qt.LeftButton:
                self.selected_protected_indices.clear()
                self.active_protected_index = -1
                self.is_drawing = True
                self.selection_rect = (y_ratio, y_ratio, x_ratio, x_ratio)
                self.drag_start_pos = (y_ratio, x_ratio)
                self.resize_edge = None
                self.active_selection_index = -1
                self.update_preview_with_rect()
            return

        clicked_index = -1
        for i in range(len(self.selection_rects) - 1, -1, -1):
            rect = self.selection_rects[i]
            ymin, ymax, xmin, xmax = rect
            pixel_rect = QRect(
                int(xmin * video_display_width),
                int(ymin * video_display_height),
                int((xmax - xmin) * video_display_width),
                int((ymax - ymin) * video_display_height)
            )

            if self.is_on_rect_edge(pos, pixel_rect) or pixel_rect.contains(pos):
                clicked_index = i
                self.selected_protected_indices.clear()
                self.active_protected_index = -1
                if event.button() == Qt.RightButton:
                    if i not in self.selected_indices:
                        self.selected_indices = {i}
                        self.active_selection_index = i
                        self.update_preview_with_rect()
                    self._exec_context_menu(event.globalPosition().toPoint(), protected_index=-1)
                    return
                elif event.button() != Qt.LeftButton:
                    return
                elif event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
                    if i in self.selected_indices:
                        self.selected_indices.remove(i)
                        if self.active_selection_index == i:
                            self.active_selection_index = next(iter(self.selected_indices), -1)
                    else:
                        self.selected_indices.add(i)
                        self.active_selection_index = i
                    self.update_preview_with_rect()
                    return
                else:
                    if i not in self.selected_indices:
                        self.selected_indices = {i}
                    self.active_selection_index = i
                    self._drag_target_kind = 'selection'
                    self.resize_edge = self.get_resize_edge(pos, pixel_rect) if self.is_on_rect_edge(pos, pixel_rect) else "move"
                    self.drag_start_pos = (y_ratio, x_ratio)
                    self.update_preview_with_rect()
                    return

        for pi in range(len(self.protected_rects) - 1, -1, -1):
            py1, py2, px1, px2 = self.protected_rects[pi]
            p_rect = QRect(
                int(px1 * video_display_width),
                int(py1 * video_display_height),
                int((px2 - px1) * video_display_width),
                int((py2 - py1) * video_display_height),
            )
            if self.is_on_rect_edge(pos, p_rect) or p_rect.contains(pos):
                self.selected_indices.clear()
                self.active_selection_index = -1
                self.selected_protected_indices = {pi}
                self.active_protected_index = pi
                if event.button() == Qt.RightButton:
                    self.update_preview_with_rect()
                    self._exec_context_menu(event.globalPosition().toPoint(), protected_index=pi)
                    return
                if event.button() == Qt.LeftButton:
                    self._drag_target_kind = 'protect'
                    self.resize_edge = self.get_resize_edge(pos, p_rect) if self.is_on_rect_edge(pos, p_rect) else "move"
                    self.drag_start_pos = (y_ratio, x_ratio)
                    self.update_preview_with_rect()
                    return

        if event.button() == Qt.RightButton:
            self._exec_context_menu(event.globalPosition().toPoint(), protected_index=-1)
            return

        if event.button() != Qt.LeftButton:
            return

        if event.modifiers() & Qt.ControlModifier or clicked_index == -1:
            if not (event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)):
                self.selected_indices.clear()
            self.is_drawing = True
            self.selection_rect = (y_ratio, y_ratio, x_ratio, x_ratio)
            self.drag_start_pos = (y_ratio, x_ratio)
            self.resize_edge = None
            self.active_selection_index = -1
            self.update_preview_with_rect()

    def is_on_rect_edge(self, pos, pixel_rect):
        """
        EN: True when the point is on the edge of the rectangle, in pixels.
        VI: Trả về True nếu điểm nằm trên cạnh hình chữ nhật, tính theo điểm ảnh.
        """
        if abs(pos.x() - pixel_rect.right()) <= self.edge_size and abs(pos.y() - pixel_rect.bottom()) <= self.edge_size:
            return True
        elif abs(pos.x() - pixel_rect.right()) <= self.edge_size and abs(pos.y() - pixel_rect.top()) <= self.edge_size:
            return True
        elif abs(pos.x() - pixel_rect.left()) <= self.edge_size and abs(pos.y() - pixel_rect.bottom()) <= self.edge_size:
            return True
        elif abs(pos.x() - pixel_rect.left()) <= self.edge_size and abs(pos.y() - pixel_rect.top()) <= self.edge_size:
            return True
        elif abs(pos.x() - pixel_rect.left()) <= self.edge_size and pixel_rect.top() <= pos.y() <= pixel_rect.bottom():
            return True
        elif abs(pos.x() - pixel_rect.right()) <= self.edge_size and pixel_rect.top() <= pos.y() <= pixel_rect.bottom():
            return True
        elif abs(pos.y() - pixel_rect.top()) <= self.edge_size and pixel_rect.left() <= pos.x() <= pixel_rect.right():
            return True
        elif abs(pos.y() - pixel_rect.bottom()) <= self.edge_size and pixel_rect.left() <= pos.x() <= pixel_rect.right():
            return True
        return False

    def get_resize_edge(self, pos, rect):
        """
        EN: Return which edge or corner is being dragged.
        VI: Trả về cạnh hoặc góc đang được kéo.
        """
        if abs(pos.x() - rect.right()) <= self.edge_size and abs(pos.y() - rect.bottom()) <= self.edge_size:
            return "bottomright"
        elif abs(pos.x() - rect.right()) <= self.edge_size and abs(pos.y() - rect.top()) <= self.edge_size:
            return "topright"
        elif abs(pos.x() - rect.left()) <= self.edge_size and abs(pos.y() - rect.bottom()) <= self.edge_size:
            return "bottomleft"
        elif abs(pos.x() - rect.left()) <= self.edge_size and abs(pos.y() - rect.top()) <= self.edge_size:
            return "topleft"
        elif abs(pos.x() - rect.left()) <= self.edge_size and rect.top() <= pos.y() <= rect.bottom():
            return "left"
        elif abs(pos.x() - rect.right()) <= self.edge_size and rect.top() <= pos.y() <= rect.bottom():
            return "right"
        elif abs(pos.y() - rect.top()) <= self.edge_size and rect.left() <= pos.x() <= rect.right():
            return "top"
        elif abs(pos.y() - rect.bottom()) <= self.edge_size and rect.left() <= pos.x() <= rect.right():
            return "bottom"
        return None

    def selection_mouse_move(self, event):
        """Xử lý di chuyển chuột trên vùng hiển thị video."""
        video_display_width = self.video_display.width()
        video_display_height = self.video_display.height()
        pos = event.position().toPoint()
        y_ratio = max(0, min(1, pos.y() / video_display_height if video_display_height > 0 else 0))
        x_ratio = max(0, min(1, pos.x() / video_display_width if video_display_width > 0 else 0))

        if getattr(self, '_dragging_compare_divider', False):
            self.compare_split_ratio = max(0.05, min(0.95, x_ratio))
            self.update_preview_with_rect(draw_selection=False)
            return

        if self.regions_locked or not self.enable_mouse_events:
            if getattr(self, 'compare_mode', False):
                self.update_cursor_shape(pos)
            return

        if getattr(self, 'is_drawing_stroke', False) and getattr(self, 'current_stroke', None):
            if self.current_stroke.get('video_space', False):
                b_left = float(getattr(self, 'border_left', 0.0) or 0.0)
                b_top = float(getattr(self, 'border_top', 0.0) or 0.0)
                w_scale = max(1e-4, 1.0 - 2.0 * b_left)
                h_scale = max(1e-4, 1.0 - 2.0 * b_top)
                vx = max(0.0, min(1.0, (x_ratio - b_left) / w_scale))
                vy = max(0.0, min(1.0, (y_ratio - b_top) / h_scale))
                self.current_stroke['points'].append((vx, vy))
            else:
                self.current_stroke['points'].append((x_ratio, y_ratio))
            self.update_preview_with_rect()
            return

        if self.is_drawing:
            start_y, _, start_x, _ = self.selection_rect
            self.selection_rect = (start_y, y_ratio, start_x, x_ratio)
            self.update_preview_with_rect()
        elif self.resize_edge and getattr(self, '_drag_target_kind', None) == 'protect' and 0 <= getattr(self, 'active_protected_index', -1) < len(self.protected_rects):
            if not getattr(self, '_drag_history_pushed', False):
                self._push_selection_history()
                self._drag_history_pushed = True
            ymin, ymax, xmin, xmax = self.protected_rects[self.active_protected_index]
            start_y, start_x = self.drag_start_pos
            if self.resize_edge == "move":
                dy = y_ratio - start_y
                dx = x_ratio - start_x
                h_span = ymax - ymin
                w_span = xmax - xmin
                ny1 = max(0.0, min(1.0 - h_span, ymin + dy))
                ny2 = min(1.0, ny1 + h_span)
                nx1 = max(0.0, min(1.0 - w_span, xmin + dx))
                nx2 = min(1.0, nx1 + w_span)
                self.protected_rects[self.active_protected_index] = (ny1, ny2, nx1, nx2)
                self.drag_start_pos = (y_ratio, x_ratio)
            else:
                if "left" in self.resize_edge:
                    xmin = min(xmax - 0.01, x_ratio)
                if "right" in self.resize_edge:
                    xmax = max(xmin + 0.01, x_ratio)
                if "top" in self.resize_edge:
                    ymin = min(ymax - 0.01, y_ratio)
                if "bottom" in self.resize_edge:
                    ymax = max(ymin + 0.01, y_ratio)
                xmin, xmax = max(0.0, min(xmin, 1.0)), max(0.0, min(xmax, 1.0))
                ymin, ymax = max(0.0, min(ymin, 1.0)), max(0.0, min(ymax, 1.0))
                if xmin > xmax:
                    xmin, xmax = xmax, xmin
                if ymin > ymax:
                    ymin, ymax = ymax, ymin
                self.protected_rects[self.active_protected_index] = (ymin, ymax, xmin, xmax)
            self.update_preview_with_rect()
        elif self.resize_edge and 0 <= self.active_selection_index < len(self.selection_rects):
            if not getattr(self, '_drag_history_pushed', False):
                self._push_selection_history()
                self._drag_history_pushed = True
            ymin, ymax, xmin, xmax = self.selection_rects[self.active_selection_index]
            start_y, start_x = self.drag_start_pos

            if self.resize_edge == "move":
                dy = y_ratio - start_y
                dx = x_ratio - start_x
                move_indices = self.selected_indices if self.selected_indices else {self.active_selection_index}
                for idx in move_indices:
                    if 0 <= idx < len(self.selection_rects):
                        cy1, cy2, cx1, cx2 = self.selection_rects[idx]
                        h_span = cy2 - cy1
                        w_span = cx2 - cx1
                        ny1 = max(0.0, min(1.0 - h_span, cy1 + dy))
                        ny2 = min(1.0, ny1 + h_span)
                        nx1 = max(0.0, min(1.0 - w_span, cx1 + dx))
                        nx2 = min(1.0, nx1 + w_span)
                        self.selection_rects[idx] = (ny1, ny2, nx1, nx2)
                self.drag_start_pos = (y_ratio, x_ratio)
            else:
                if "left" in self.resize_edge:
                    xmin = min(xmax - 0.01, x_ratio)
                if "right" in self.resize_edge:
                    xmax = max(xmin + 0.01, x_ratio)
                if "top" in self.resize_edge:
                    ymin = min(ymax - 0.01, y_ratio)
                if "bottom" in self.resize_edge:
                    ymax = max(ymin + 0.01, y_ratio)

                xmin = max(0, min(xmin, 1))
                xmax = max(0, min(xmax, 1))
                ymin = max(0, min(ymin, 1))
                ymax = max(0, min(ymax, 1))

                if xmin > xmax:
                    xmin, xmax = xmax, xmin
                if ymin > ymax:
                    ymin, ymax = ymax, ymin

                self.selection_rects[self.active_selection_index] = (ymin, ymax, xmin, xmax)

            self.update_preview_with_rect()
        else:
            self.update_cursor_shape(pos)

    def selection_mouse_release(self, event):
        """Xử lý nhả chuột trên vùng hiển thị video."""
        if getattr(self, '_dragging_compare_divider', False):
            self._dragging_compare_divider = False
            return

        if self.regions_locked or not self.enable_mouse_events:
            return

        if getattr(self, 'is_drawing_stroke', False) and getattr(self, 'current_stroke', None):
            self.is_drawing_stroke = False
            if len(self.current_stroke['points']) > 0:
                self._push_selection_history()
                self.freehand_strokes.append(self.current_stroke)
            self.current_stroke = None
            self.update_preview_with_rect()
            self.selections_changed.emit(self.selection_rects)
            self.freehand_strokes_changed.emit(self.freehand_strokes)
            return

        if self.is_drawing:
            ymin, ymax, xmin, xmax = self.selection_rect
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            self.selection_rect = (ymin, ymax, xmin, xmax)

            width_ratio = abs(xmax - xmin)
            height_ratio = abs(ymax - ymin)
            pixel_width = width_ratio * self.video_display.width()
            pixel_height = height_ratio * self.video_display.height()

            if pixel_width > 5 and pixel_height > 5:
                self._push_selection_history()
                if getattr(self, 'draw_mode', 'box') == 'protect':
                    self.protected_rects.append(self.selection_rect)
                    self.protected_areas_changed.emit(self.protected_rects)
                else:
                    self.selection_rects.append(self.selection_rect)
                    self.active_selection_index = len(self.selection_rects) - 1
                    self.selected_indices = {self.active_selection_index}
                    self.selections_changed.emit(self.selection_rects)

            self.is_drawing = False
            self.selection_rect = (0, 0, 0, 0)
            self.update_preview_with_rect()
        elif self.resize_edge and getattr(self, '_drag_target_kind', None) == 'protect' and 0 <= getattr(self, 'active_protected_index', -1) < len(self.protected_rects):
            ymin, ymax, xmin, xmax = self.protected_rects[self.active_protected_index]
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            self.protected_rects[self.active_protected_index] = (ymin, ymax, xmin, xmax)
            self.protected_areas_changed.emit(self.protected_rects)
            self.resize_edge = None
            self._drag_target_kind = None
            self.update_preview_with_rect()
        elif self.resize_edge and 0 <= self.active_selection_index < len(self.selection_rects):
            ymin, ymax, xmin, xmax = self.selection_rects[self.active_selection_index]
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            self.selection_rects[self.active_selection_index] = (ymin, ymax, xmin, xmax)
            self.selections_changed.emit(self.selection_rects)
            self.resize_edge = None
            self._drag_target_kind = None
            self.update_preview_with_rect()

    def update_cursor_shape(self, pos):
        """Cập nhật hình dạng con trỏ chuột theo chế độ vẽ hoặc vị trí hộp chọn."""
        video_display_height = self.video_display.height()
        video_display_width = self.video_display.width()

        if getattr(self, 'compare_mode', False) and video_display_width > 0:
            split_x = int(video_display_width * getattr(self, 'compare_split_ratio', 0.5))
            if abs(pos.x() - split_x) <= 14:
                self.video_display.setCursor(Qt.SplitHCursor)
                return

        if getattr(self, 'draw_mode', 'box') == 'brush':
            self.video_display.setCursor(Qt.CrossCursor)
            return

        def _cursor_for_rect(rect_tuple):
            ymin, ymax, xmin, xmax = rect_tuple
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            pixel_rect = QRect(
                round(xmin * video_display_width),
                round(ymin * video_display_height),
                round((xmax - xmin) * video_display_width),
                round((ymax - ymin) * video_display_height)
            )
            if self.is_on_rect_edge(pos, pixel_rect):
                edge_type = self.get_resize_edge(pos, pixel_rect)
                if edge_type in ("left", "right"):
                    return Qt.SizeHorCursor
                if edge_type in ("top", "bottom"):
                    return Qt.SizeVerCursor
                if edge_type in ("topleft", "bottomright"):
                    return Qt.SizeFDiagCursor
                if edge_type in ("topright", "bottomleft"):
                    return Qt.SizeBDiagCursor
            elif pixel_rect.contains(pos):
                return Qt.SizeAllCursor
            return None

        if getattr(self, 'draw_mode', 'box') == 'protect':
            for rect in reversed(self.protected_rects):
                c = _cursor_for_rect(rect)
                if c is not None:
                    self.video_display.setCursor(c)
                    return
            self.video_display.setCursor(Qt.CrossCursor)
            return

        if 0 <= self.active_selection_index < len(self.selection_rects):
            c = _cursor_for_rect(self.selection_rects[self.active_selection_index])
            if c is not None:
                self.video_display.setCursor(c)
                return

        for rect in self.selection_rects:
            c = _cursor_for_rect(rect)
            if c is not None:
                self.video_display.setCursor(c)
                return

        for rect in self.protected_rects:
            c = _cursor_for_rect(rect)
            if c is not None:
                self.video_display.setCursor(c)
                return

        self.video_display.setCursor(Qt.ArrowCursor)
    
    def set_video_parameters(self, frame_width, frame_height, 
                             scaled_width=None, scaled_height=None, 
                             border_left=0, border_top=0, 
                             fps=30):
        """Cài đặt thông số video và tự động tính toán tỷ lệ khung hình (Aspect Ratio) chính xác không bị méo."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.scaled_width = scaled_width
        self.scaled_height = scaled_height
        self.border_left = border_left
        self.border_top = border_top
        self.fps = fps if fps and fps > 0 else 30

        if frame_width and frame_height and frame_width > 0 and frame_height > 0:
            aspect = float(frame_height) / float(frame_width)
            self.target_aspect_ratio = aspect

            if aspect > 1.0:  # Video dọc
                self.video_preview_height = 440
                self.video_preview_width = max(220, int(round(440 / aspect)))
            elif aspect == 1.0:  # Video vuông 1:1
                self.video_preview_height = 380
                self.video_preview_width = 380
            else:  # Video ngang (bao gồm 4:3, 16:9, 21:9) không vượt 480 gây cắt đáy
                self.video_preview_height = min(480, int(round(680 * aspect)))
                self.video_preview_width = max(240, int(round(self.video_preview_height / aspect)))

            if self._fit_to_space:
                self._fit_preview_to_space()
                return
            if hasattr(self, 'ratio_container') and self.ratio_container:
                self.ratio_container.setFixedWidth(self.video_preview_width)
                self.ratio_container.setFixedHeight(self.video_preview_height)
            if hasattr(self, 'video_display') and self.video_display:
                self.video_display.setFixedSize(self.video_preview_width, self.video_preview_height)

    def get_selection_coordinates(self):
        """Lấy danh sách tọa độ các vùng chọn (ymin, ymax, xmin, xmax)."""
        if hasattr(self, 'selection_rects') and self.selection_rects:
            return list(self.selection_rects)
        if hasattr(self, 'selection_rect') and any(self.selection_rect):
            return [self.selection_rect]
        return []

    def set_mask_mode(self, mode):
        """Thiết lập chế độ chọn mặt nạ: ô chữ nhật hoặc cọ vẽ tự do."""
        self.mask_mode = mode
        if mode == "brush":
            self.draw_mode = "brush"
            self.video_display.setCursor(Qt.CrossCursor)
        else:
            self.draw_mode = "box"
            self.video_display.setCursor(Qt.ArrowCursor)
        self._sync_tool_mode_ui()
        self.update_preview_with_rect()

    def set_brush_size(self, size):
        """Thiết lập đường kính cọ vẽ (điểm ảnh)"""
        self.brush_size = max(2, min(200, size))

    def clear_brush_strokes(self):
        """Xóa tất cả các nét cọ vẽ"""
        self.clear_freehand_strokes()


    def set_selection_rects(self, rects):
        """
        EN: Set the selected regions.
        VI: Gán các vùng chọn.
        """
        self.selection_rects = rects
        self.selected_indices.clear()
        self.selection_rect = rects[-1] if rects else (0, 0, 0, 0)
        self.active_selection_index = len(rects) - 1
        self.update_preview_with_rect()
        
    def add_default_selection(self):
        """Thêm một vùng chọn mặc định ở nửa dưới màn hình"""
        # Tỷ lệ chuẩn so với kích thước video (không còn liên quan tới viền đen widget)
        self._push_selection_history()
        default_rect = (0.7, 0.9, 0.1, 0.9)
        self.selection_rects.append(default_rect)
        self.active_selection_index = len(self.selection_rects) - 1
        self.selections_changed.emit(self.selection_rects)
        self.update_preview_with_rect()
        return True
    
    def load_selections_from_config(self):
        """
        EN: Load the regions from the settings.
        VI: Nạp các vùng chọn từ cấu hình.
        """
        # EN: Regions are stored as ratios, so they fit videos of any size
        # VI: Vùng chọn lưu theo tỷ lệ nên dùng được cho mọi kích thước video
        areas_str = config.subtitleSelectionAreas.value
        
        if not areas_str:
            return False

        self.selection_rects = []
        self.selected_indices.clear()
        
        areas = areas_str.split(";")
        for area in areas:
            try:
                parts = area.split(",")
                ymin, ymax, xmin, xmax = map(float, parts)
                self.selection_rects.append((ymin, ymax, xmin, xmax))
            except ValueError:
                continue
        
        if self.selection_rects:
            self.active_selection_index = len(self.selection_rects) - 1
        else:
            self.active_selection_index = -1
        self.selections_changed.emit(self.selection_rects)

        self.update_preview_with_rect()
        
        return len(self.selection_rects) > 0
    

    def preview_coordinates_to_video_coordinates(self, preview_selection_rects):
        """Chuyển đổi tỷ lệ chọn (0..1) sang tọa độ pixel tuyệt đối trong độ phân giải video gốc (ymin, ymax, xmin, xmax)."""
        if not hasattr(self, 'frame_width') or not hasattr(self, 'frame_height') or not self.frame_width or not self.frame_height:
            return []
            
        selection_rects = []
        border_left = getattr(self, 'border_left', 0.0)
        border_top = getattr(self, 'border_top', 0.0)
        w_scale = 1.0 - 2 * border_left
        h_scale = 1.0 - 2 * border_top

        for rect in preview_selection_rects:
            ymin_ratio, ymax_ratio, xmin_ratio, xmax_ratio = rect

            # Idempotent: nếu bất kỳ tọa độ nào > 1.0001, đầu vào đã là tọa độ pixel (ymin, ymax, xmin, xmax)
            if max(abs(ymin_ratio), abs(ymax_ratio), abs(xmin_ratio), abs(xmax_ratio)) > 1.0001:
                xmin = int(round(xmin_ratio))
                xmax = int(round(xmax_ratio))
                ymin = int(round(ymin_ratio))
                ymax = int(round(ymax_ratio))
            else:
                if w_scale > 0:
                    true_xmin_ratio = (xmin_ratio - border_left) / w_scale
                    true_xmax_ratio = (xmax_ratio - border_left) / w_scale
                else:
                    true_xmin_ratio = xmin_ratio
                    true_xmax_ratio = xmax_ratio
                    
                if h_scale > 0:
                    true_ymin_ratio = (ymin_ratio - border_top) / h_scale
                    true_ymax_ratio = (ymax_ratio - border_top) / h_scale
                else:
                    true_ymin_ratio = ymin_ratio
                    true_ymax_ratio = ymax_ratio
                
                xmin = round(true_xmin_ratio * self.frame_width)
                xmax = round(true_xmax_ratio * self.frame_width)
                ymin = round(true_ymin_ratio * self.frame_height)
                ymax = round(true_ymax_ratio * self.frame_height)
            
            # Đảm bảo tọa độ nằm trong khoảng hợp lệ của video
            xmin = max(0, min(xmin, self.frame_width))
            xmax = max(0, min(xmax, self.frame_width))
            ymin = max(0, min(ymin, self.frame_height))
            ymax = max(0, min(ymax, self.frame_height))
            
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            if ymin > ymax:
                ymin, ymax = ymax, ymin
                
            selection_rects.append((ymin, ymax, xmin, xmax))
        return selection_rects

    def video_coordinates_to_preview_coordinates(self, video_selection_rects):
        """Chuyển đổi tọa độ pixel thực tế của video sang tỷ lệ hiển thị preview (0..1) của khung hình video."""
        if not hasattr(self, 'frame_width') or not hasattr(self, 'frame_height') or not self.frame_width or not self.frame_height:
            return []
            
        preview_rects = []
        border_left = getattr(self, 'border_left', 0.0)
        border_top = getattr(self, 'border_top', 0.0)
        w_scale = 1.0 - 2 * border_left
        h_scale = 1.0 - 2 * border_top

        for rect in video_selection_rects:
            pixel_ymin, pixel_ymax, pixel_xmin, pixel_xmax = rect

            # Idempotent: nếu tất cả tọa độ đều nằm trong [0.0, 1.0001], đầu vào đã là tỷ lệ preview
            if max(abs(pixel_ymin), abs(pixel_ymax), abs(pixel_xmin), abs(pixel_xmax)) <= 1.0001:
                ymin_ratio = max(0.0, min(1.0, float(pixel_ymin)))
                ymax_ratio = max(0.0, min(1.0, float(pixel_ymax)))
                xmin_ratio = max(0.0, min(1.0, float(pixel_xmin)))
                xmax_ratio = max(0.0, min(1.0, float(pixel_xmax)))
                if xmin_ratio > xmax_ratio:
                    xmin_ratio, xmax_ratio = xmax_ratio, xmin_ratio
                if ymin_ratio > ymax_ratio:
                    ymin_ratio, ymax_ratio = ymax_ratio, ymin_ratio
                preview_rects.append((ymin_ratio, ymax_ratio, xmin_ratio, xmax_ratio))
                continue
            
            true_xmin_ratio = pixel_xmin / self.frame_width
            true_xmax_ratio = pixel_xmax / self.frame_width
            true_ymin_ratio = pixel_ymin / self.frame_height
            true_ymax_ratio = pixel_ymax / self.frame_height
            
            xmin_ratio = max(0.0, min(1.0, true_xmin_ratio * w_scale + border_left))
            xmax_ratio = max(0.0, min(1.0, true_xmax_ratio * w_scale + border_left))
            ymin_ratio = max(0.0, min(1.0, true_ymin_ratio * h_scale + border_top))
            ymax_ratio = max(0.0, min(1.0, true_ymax_ratio * h_scale + border_top))
            
            preview_rects.append((ymin_ratio, ymax_ratio, xmin_ratio, xmax_ratio))

        return preview_rects

    def set_dragger_enabled(self, enabled):
        """
        EN: Enable or disable dragging.
        VI: Bật hoặc tắt thao tác kéo.
        """
        self.enable_mouse_events = enabled
        self.video_display.setMouseTracking(enabled)
        self.video_display.setCursor(Qt.ArrowCursor)

    def save_selections_to_config(self):
        """
        EN: Save all regions to the settings.
        VI: Lưu mọi vùng chọn vào cấu hình.
        """
        areas_str_parts = []
        
        for rect in self.selection_rects:
            ymin, ymax, xmin, xmax = rect
            # EN: Ratios rounded to 4 decimals
            # VI: Tỷ lệ làm tròn đến 4 chữ số
            areas_str_parts.append(f"{round(ymin,4)},{round(ymax,4)},{round(xmin,4)},{round(xmax,4)}")
        
        # Cập nhật cấu hình qua config.set để phát tín hiệu và kiểm tra hợp lệ
        areas_val = ";".join(areas_str_parts)
        if not areas_val:
            areas_val = config.subtitleSelectionAreas.defaultValue
        config.set(config.subtitleSelectionAreas, areas_val)
        qconfig.save()
    
    def get_selection_rects(self):
        """
        EN: Return all regions.
        VI: Trả về mọi vùng chọn.
        """
        return self.selection_rects

    def set_protected_rects(self, rects):
        """Đặt danh sách vùng bảo vệ không xóa (tỷ lệ chuẩn hóa 0..1)."""
        self.protected_rects = list(rects) if rects else []
        self.update_preview_with_rect()

    def get_protected_rects(self):
        """Lấy danh sách vùng bảo vệ không xóa (tỷ lệ chuẩn hóa 0..1)."""
        return list(getattr(self, 'protected_rects', []))
    
    def clear_selection_history(self):
        """Xóa lịch sử hoàn tác/làm lại khi chuyển sang tác vụ khác."""
        self._selection_undo_stack.clear()
        self._selection_redo_stack.clear()

    def _selection_snapshot(self):
        from copy import deepcopy
        return deepcopy((self.selection_rects, self.freehand_strokes, self.protected_rects))

    def _push_selection_history(self):
        self._selection_undo_stack.append(self._selection_snapshot())
        if len(self._selection_undo_stack) > 30:
            self._selection_undo_stack.pop(0)
        self._selection_redo_stack.clear()

    def _restore_selection(self, source, destination) -> bool:
        if not source:
            return False
        destination.append(self._selection_snapshot())
        self.selection_rects, self.freehand_strokes, self.protected_rects = source.pop()
        self.selection_rect = (0, 0, 0, 0)
        self.selected_indices.clear()
        self.selected_protected_indices.clear()
        self.active_protected_index = -1
        self.active_selection_index = len(self.selection_rects) - 1
        self.update_preview_with_rect()
        self.selections_changed.emit(self.selection_rects)
        self.protected_areas_changed.emit(self.protected_rects)
        self.freehand_strokes_changed.emit(self.freehand_strokes)
        return True

    def undo_selection(self) -> bool:
        return self._restore_selection(self._selection_undo_stack, self._selection_redo_stack)

    def redo_selection(self) -> bool:
        return self._restore_selection(self._selection_redo_stack, self._selection_undo_stack)

    def clear_selections(self):
        """Xóa toàn bộ vùng chọn, vùng bảo vệ và nét cọ vẽ tự do."""
        if self.selection_rects or getattr(self, 'freehand_strokes', None) or getattr(self, 'protected_rects', None):
            self._push_selection_history()
        self.selection_rect = (0, 0, 0, 0)
        self.selection_rects = []
        self.protected_rects = []
        self.freehand_strokes = []
        self.brush_strokes = []
        self.current_stroke = None
        self.selected_indices.clear()
        self.active_selection_index = -1
        self.tracked_dict = {}
        self.update_preview_with_rect()
        self.selections_changed.emit(self.selection_rects)
        self.protected_areas_changed.emit(self.protected_rects)
        self.freehand_strokes_changed.emit(self.freehand_strokes)

    def select_all_selections(self):
        """Chọn tất cả các ô khung rectangle đang có"""
        self.selected_indices = set(range(len(self.selection_rects)))
        if self.selection_rects:
            self.active_selection_index = len(self.selection_rects) - 1
        self.update_preview_with_rect()

    def __handle_delete_selection(self):
        """Xóa các vùng chọn đang được chọn (Hỗ trợ Multi-Select Delete)"""
        try:
            targets = set(self.selected_indices)
            if self.active_selection_index >= 0:
                targets.add(self.active_selection_index)

            prot_targets = set(getattr(self, 'selected_protected_indices', set()))
            if getattr(self, 'active_protected_index', -1) >= 0:
                prot_targets.add(self.active_protected_index)

            deleted_any = False
            if (targets and self.selection_rects) or (prot_targets and self.protected_rects):
                self._push_selection_history()
                if targets and self.selection_rects:
                    for idx in sorted(targets, reverse=True):
                        if 0 <= idx < len(self.selection_rects):
                            self.selection_rects.pop(idx)
                    self.selected_indices.clear()
                    if self.selection_rects:
                        self.active_selection_index = len(self.selection_rects) - 1
                        self.selected_indices.add(self.active_selection_index)
                    else:
                        self.active_selection_index = -1
                    self.selections_changed.emit(self.selection_rects)
                    deleted_any = True

                if prot_targets and self.protected_rects:
                    for pi in sorted(prot_targets, reverse=True):
                        if 0 <= pi < len(self.protected_rects):
                            self.protected_rects.pop(pi)
                    self.selected_protected_indices.clear()
                    self.active_protected_index = len(self.protected_rects) - 1 if self.protected_rects else -1
                    self.protected_areas_changed.emit(self.protected_rects)
                    deleted_any = True

                if deleted_any:
                    self.update_preview_with_rect()
                    return True
            return False
        finally:
            global_pos = QCursor.pos()
            pos = self.video_display.mapFromGlobal(global_pos)
            self.update_cursor_shape(pos)

    def _current_frame_index(self) -> int:
        """Chỉ số khung bắt đầu từ 0 như bộ xử lý dùng, còn thanh trượt đánh số từ 1."""
        return self.video_slider.value() - 1

    def mark_ab_start(self):
        return self.__handle_mark_for_ab_start()

    def mark_ab_end(self):
        return self.__handle_mark_for_ab_end()

    def __handle_mark_for_ab_start(self):
        """Xử lý đánh dấu điểm bắt đầu phân đoạn A-B."""
        if not self._can_handle_shortcut():
            return False
        current_frame = self._current_frame_index()
        if current_frame >= 0:
            adjusted = False
            for i, section_range in enumerate(self.ab_sections):
                if current_frame in section_range:
                    s_val = min(current_frame, section_range.stop - 1)
                    self.ab_sections[i] = range(s_val, section_range.stop)
                    adjusted = True
                    break

            if not adjusted:
                self.current_ab_start = current_frame
            else:
                self.ab_sections_changed.emit(self.ab_sections)

            self.update_preview_with_rect()
            self.ab_state_changed.emit()
            return True
        return False

    def __handle_mark_for_ab_end(self):
        """Xử lý đánh dấu điểm kết thúc phân đoạn A-B."""
        if not self._can_handle_shortcut():
            return False
        current_frame = self._current_frame_index()
        if current_frame >= 0:
            if self.current_ab_start < 0 and not any(current_frame in s for s in self.ab_sections):
                # Chỉ đặt điểm cuối thì hiểu là xử lý từ đầu video
                self.current_ab_start = 0
            adjusted = False
            for i, section_range in enumerate(self.ab_sections):
                if current_frame in section_range:
                    e_val = max(section_range.start, current_frame)
                    self.ab_sections[i] = range(section_range.start, e_val + 1)
                    adjusted = True
                    break

            if adjusted:
                self.current_ab_start = -1
                self.ab_sections_changed.emit(self.ab_sections)
            elif self.current_ab_start != current_frame:
                s_val, e_val = sorted((self.current_ab_start, current_frame))
                self.ab_sections.append(range(s_val, e_val + 1))
                self.current_ab_start = -1
                self.ab_sections_changed.emit(self.ab_sections)

            self.update_preview_with_rect()
            self.ab_state_changed.emit()
            return True
        return False

    def __handle_delete_ab_section(self):
        """Xử lý xóa phân đoạn A-B tại khung hình hiện tại."""
        if not self._can_handle_shortcut():
            return False
        current_frame = self._current_frame_index()
        if current_frame >= 0 and self.ab_sections:
            for i, section_range in enumerate(self.ab_sections):
                if current_frame in section_range:
                    self.ab_sections.pop(i)
                    if self.current_ab_start in section_range:
                        self.current_ab_start = -1
                    self.ab_sections_changed.emit(self.ab_sections)
                    self.update_preview_with_rect()
                    self.ab_state_changed.emit()
                    return True
        return False

    def __adjust_slider_value(self, delta):
        """Điều chỉnh vị trí thanh trượt kèm đồng bộ âm thanh."""
        if not self._can_handle_shortcut():
            return
        current_value = self.video_slider.value()
        max_value = self.video_slider.maximum()
        new_value = current_value + int(delta)

        if new_value < self.video_slider.minimum():
            new_value = self.video_slider.minimum()
        elif new_value > max_value:
            new_value = max_value

        self.video_slider.setValue(new_value)
        self.sync_audio_position(new_value)

    def __jump_to_percent(self, pct: float):
        """Nhảy trực tiếp đến vị trí phần trăm thời lượng video và đồng bộ âm thanh."""
        if not self._can_handle_shortcut():
            return
        max_val = self.video_slider.maximum()
        if max_val > 1:
            target = max(1, int(max_val * pct))
            self.video_slider.setValue(target)
            self.sync_audio_position(target)

    def eventFilter(self, obj, event):
        """
        EN: Handle keyboard events.
        VI: Xử lý sự kiện bàn phím.
        """
        if event.type() == QEvent.KeyPress:
            # EN: Backspace and Delete remove the selected region
            # VI: Phím Backspace và Delete xóa vùng đang chọn
            if event.key() == Qt.Key_Backspace or event.key() == Qt.Key_Delete:
                if self.__handle_delete_selection():
                    return True
        return super().eventFilter(obj, event)

    def __init_context_menu(self):
        """Khởi tạo menu chuột phải chuẩn Fluent kèm biểu tượng."""
        self.context_menu = RoundMenu(parent=self)

        self.action_mark_ab_start = Action(FluentIcon.FLAG, tr['SubtitleExtractorGUI']['MarkABStart'], self)
        self.action_mark_ab_start.triggered.connect(self.__handle_mark_for_ab_start)
        self.context_menu.addAction(self.action_mark_ab_start)

        self.action_mark_ab_end = Action(FluentIcon.CHECKBOX, tr['SubtitleExtractorGUI']['MarkABEnd'], self)
        self.action_mark_ab_end.triggered.connect(self.__handle_mark_for_ab_end)
        self.context_menu.addAction(self.action_mark_ab_end)

        self.action_mark_ab_delete = Action(FluentIcon.REMOVE, tr['SubtitleExtractorGUI']['DeleteABSection'], self)
        self.action_mark_ab_delete.triggered.connect(self.__handle_delete_ab_section)
        self.context_menu.addAction(self.action_mark_ab_delete)

        self.context_menu.addSeparator()

        self.action_delete_protected = Action(FluentIcon.DELETE, 'Xóa vùng bảo vệ này', self)
        self.action_delete_protected.triggered.connect(self._delete_context_protected_rect)
        self.action_delete_protected.setVisible(False)
        self.context_menu.addAction(self.action_delete_protected)

        self.action_delete_selection = Action(FluentIcon.DELETE, tr['SubtitleExtractorGUI']['DeleteSelection'], self)
        self.action_delete_selection.triggered.connect(self.__handle_delete_selection)
        self.context_menu.addAction(self.action_delete_selection)

        self.action_clear_all_selections = Action(FluentIcon.CANCEL, tr['SubtitleExtractorGUI'].get('ClearAllSelections', 'Xóa tất cả vùng chọn'), self)
        self.action_clear_all_selections.triggered.connect(self.clear_selections)
        self.context_menu.addAction(self.action_clear_all_selections)

    def _exec_context_menu(self, global_pos, protected_index: int = -1):
        self._context_protected_index = protected_index
        if hasattr(self, 'action_delete_protected'):
            self.action_delete_protected.setVisible(0 <= protected_index < len(self.protected_rects))
        self.context_menu.exec(global_pos)

    def _delete_context_protected_rect(self):
        pi = getattr(self, '_context_protected_index', -1)
        if 0 <= pi < len(self.protected_rects):
            self._push_selection_history()
            self.protected_rects.pop(pi)
            self.selected_protected_indices.clear()
            self.active_protected_index = len(self.protected_rects) - 1 if self.protected_rects else -1
            self.protected_areas_changed.emit(self.protected_rects)
            self.update_preview_with_rect()
        self._context_protected_index = -1

    def get_ab_sections(self):
        """Lấy danh sách phân đoạn A-B."""
        return self.ab_sections

    def set_ab_sections(self, sections):
        """Thiết lập danh sách phân đoạn A-B."""
        self.ab_sections = list(sections)
        self.current_ab_start = -1
        self.ab_loaded.emit()
        self.update_preview_with_rect()
        self.ab_state_changed.emit()

    def add_ab_range(self, first, last):
        """Gộp phần chồng lấn để mỗi khung chỉ được xử lý một lần."""
        if not self.video_slider.isEnabled() or first == last:
            return
        start, end = sorted((first, last))
        if start < 0 or end >= self.video_slider.maximum():
            return
        sections = [*self.ab_sections, range(start, end + 1)]
        merged = []
        for section in sorted(sections, key=lambda item: item.start):
            if merged and section.start < merged[-1].stop:
                previous = merged.pop()
                section = range(previous.start, max(previous.stop, section.stop))
            merged.append(section)
        self.restore_ab_state(merged, -1)

    def restore_ab_state(self, sections, start):
        self.ab_sections = list(sections)
        self.current_ab_start = start
        self.ab_sections_changed.emit(self.ab_sections)
        self.update_preview_with_rect()
        self.ab_state_changed.emit()

    def clear_ab_sections(self):
        """Xóa toàn bộ phân đoạn A-B."""
        self.restore_ab_state([], -1)

    def retranslateUi(self):
        """Cập nhật ngôn ngữ cho menu chuột phải và các nhãn điều khiển."""
        self.action_mark_ab_start.setText(tr['SubtitleExtractorGUI']['MarkABStart'])
        self.action_mark_ab_end.setText(tr['SubtitleExtractorGUI']['MarkABEnd'])
        self.action_mark_ab_delete.setText(tr['SubtitleExtractorGUI']['DeleteABSection'])
        self.action_delete_selection.setText(tr['SubtitleExtractorGUI']['DeleteSelection'])
        self.action_clear_all_selections.setText(tr['SubtitleExtractorGUI'].get('ClearAllSelections', 'Xóa tất cả vùng chọn'))

    def closeEvent(self, event):
        """Dừng trình phát và giải phóng tín hiệu khi đóng."""
        try:
            self.is_playing = False
            self.transport.scene.setProperty("playing", self.is_playing)
            if hasattr(self, 'playback_timer') and self.playback_timer.isActive():
                self.playback_timer.stop()
            if hasattr(self, 'media_player'):
                self.media_player.stop()
        except Exception:
            pass
        try:
            self.shortcut_ab_start.activated.disconnect(self.__handle_mark_for_ab_start)
            self.shortcut_ab_end.activated.disconnect(self.__handle_mark_for_ab_end)
            self.shortcut_ab_delete.activated.disconnect(self.__handle_delete_ab_section)
            self.action_mark_ab_start.triggered.disconnect(self.__handle_mark_for_ab_start)
            self.action_mark_ab_end.triggered.disconnect(self.__handle_mark_for_ab_end)
            self.action_mark_ab_delete.triggered.disconnect(self.__handle_delete_ab_section)
            self.action_delete_selection.triggered.disconnect(self.__handle_delete_selection)
            self.shortcut_delete_selection.activated.disconnect(self._shortcut_delete_selection)
            self.action_clear_all_selections.triggered.disconnect(self.clear_selections)
            self.shortcut_clear_all_selections.activated.disconnect(self._shortcut_clear_selections)
        except Exception:
            pass
        super().closeEvent(event)
