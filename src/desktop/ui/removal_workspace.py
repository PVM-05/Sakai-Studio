"""Two editing modes sharing one removal queue and its original video."""
from pathlib import Path

from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, InfoBar, RadioButton

from src.core.dynamic_text import Track
from src.core.tools.common_tools import is_image_file
from src.desktop.ui.dynamic_text_interface import DynamicTextInterface
from src.desktop.ui.home_interface import HomeInterface


class RemovalWorkspace(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("HomeSubInterface")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(16, 10, 16, 0)
        self.regions = RadioButton("Xóa theo vùng", self)
        self.letters = RadioButton("Bám chữ và Việt hóa", self)
        self.regions.setToolTip("Khoanh vùng, bảo vệ vật thể và xử lý hàng đợi.")
        self.letters.setToolTip("Nhận diện chữ, chỉnh mốc và chèn bản dịch theo chuyển động.")
        self.regions.setChecked(True)
        self.hint = CaptionLabel(self)
        bar.addWidget(self.regions)
        bar.addSpacing(12)
        bar.addWidget(self.letters)
        bar.addStretch()
        bar.addWidget(self.hint)
        layout.addLayout(bar)
        self.pages = QStackedWidget(self)
        layout.addWidget(self.pages, 1)
        self.home = HomeInterface(self.pages)
        self.editor = DynamicTextInterface(self.pages)
        self.editor.title.hide()
        self.pages.addWidget(self.home)
        self.pages.addWidget(self.editor)
        self.editor.videoOpened.connect(self._add_video)
        self.regions.clicked.connect(lambda: self.select(False))
        self.letters.clicked.connect(lambda: self.select(True))

    def _inherit_protection(self):
        view = self.home.video_display_component
        rects = view.preview_coordinates_to_video_coordinates(view.get_protected_rects())
        shields = []
        for top, bottom, left, right in rects:
            if bottom-top < 2 or right-left < 2:
                continue
            quad = [[left,top],[right,top],[right,bottom],[left,bottom]]
            shields.append(Track("", {0:quad, self.editor.total-1:quad}, action="protect", shared=True))
        self.editor.shared_protection = shields
        index = self.home.task_list_component.find_task_index_by_path(self.editor.source_path)
        self.editor.queue_output = self.home.completed_output(index)
        self.editor._sync()
        self.hint.setText(f"Đang giữ {len(shields)} vùng bảo vệ" if shields else "")

    def _add_video(self, path):
        self.home.open_downloaded_video(path)
        self._inherit_protection()

    def select(self, text_mode):
        home, editor = self.home, self.editor
        current = self.pages.currentWidget() is editor
        (self.letters if current else self.regions).setChecked(True)
        if current == text_mode:
            return True
        if editor.stop is not None or home._is_processing:
            InfoBar.warning("Xóa phụ đề", "Hãy dừng tác vụ trước khi đổi chế độ.", parent=self)
            return False
        path = home.current_video_path
        same = bool(path and editor.source_path and Path(path) == Path(editor.source_path))
        view = home.video_display_component
        if text_mode:
            if path and is_image_file(path):
                InfoBar.warning("Xóa phụ đề", "Chọn video trong hàng đợi để bám chữ.", parent=self)
                return False
            if view.is_playing:
                view.toggle_play_pause()
            if path and not same and not editor.load_video(path):
                return False
            if path:
                self._inherit_protection()
                editor._jump(view.video_slider.value()-1)
            elif editor.source_path:
                self._add_video(editor.source_path)
        else:
            self.hint.clear()
            if same:
                editor.timer.stop()
                view.video_slider.setValue(editor.slider.value()+1)
        self.pages.setCurrentWidget(editor if text_mode else home)
        (self.letters if text_mode else self.regions).setChecked(True)
        return True
