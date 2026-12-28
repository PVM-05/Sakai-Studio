# -*- coding: utf-8 -*-
# EN: Container of the four tools: download, extract, translate and remove. It also passes
# files between them.
# VI: Khung chứa bốn công cụ: tải, trích xuất, dịch và xóa phụ đề. Tệp này cũng chuyển dữ liệu
# giữa các công cụ.
"""Các công cụ tải, trích xuất, dịch và xóa phụ đề."""

import os
from PySide6.QtWidgets import QWidget, QVBoxLayout, QStackedWidget
from PySide6.QtCore import Signal
from qfluentwidgets import FluentIcon

from src.desktop.ui.ytdlp_interface import YtdlpInterface
from src.desktop.ui.extractor_interface import ExtractorInterface
from src.desktop.ui.translation_interface import TranslationInterface
from src.desktop.ui.removal_workspace import RemovalWorkspace


# Thứ tự ở đây là thứ tự trong thanh bên và là số dùng khi gọi switch_to_sub_tab
TOOLS = (
    ("YtdlpSubInterface", "Tải video", FluentIcon.DOWNLOAD),
    ("ExtractorSubInterface", "Trích xuất phụ đề", FluentIcon.DOCUMENT),
    ("TranslationSubInterface", "Dịch phụ đề", FluentIcon.LANGUAGE),
    ("HomeSubInterface", "Xóa phụ đề", FluentIcon.ERASE_TOOL),
)


class ToolsInterface(QWidget):
    """Bốn công cụ của nhóm Công Cụ. Thanh bên của cửa sổ chọn công cụ nào đang hiện."""

    toolChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("ToolsInterface")
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # QStackedWidget chứa 4 giao diện con
        self.stacked_widget = QStackedWidget(self)

        # Khởi tạo 4 sub-interface
        self.ytdlpInterface = YtdlpInterface(self)
        self.ytdlpInterface.setObjectName("YtdlpSubInterface")

        self.extractorInterface = ExtractorInterface(self)
        self.extractorInterface.setObjectName("ExtractorSubInterface")

        self.translationInterface = TranslationInterface(self)
        self.translationInterface.setObjectName("TranslationSubInterface")

        self.removal = RemovalWorkspace(self)
        self.homeInterface = self.removal.home
        self.dynamicTextInterface = self.removal.editor
        self.extractorInterface.timelineReady.connect(self.removal.attach_extraction)

        # Thêm các sub-interface vào stacked widget
        self.stacked_widget.addWidget(self.ytdlpInterface)
        self.stacked_widget.addWidget(self.extractorInterface)
        self.stacked_widget.addWidget(self.translationInterface)
        self.stacked_widget.addWidget(self.removal)

        self.stacked_widget.setCurrentIndex(0)
        main_layout.addWidget(self.stacked_widget, 1)
        self.stacked_widget.currentChanged.connect(self._on_stacked_changed)

    def _pause_inactive_players(self):
        """Tạm dừng phát video/âm thanh trên các thẻ công cụ khi người dùng chuyển thẻ."""
        for sub_w in (getattr(self, 'homeInterface', None), getattr(self, 'extractorInterface', None)):
            vdc = getattr(sub_w, 'video_display_component', None) if sub_w is not None else None
            if vdc is not None and getattr(vdc, 'is_playing', False):
                try:
                    vdc.toggle_play_pause()
                except Exception:
                    pass

    def current_tool(self):
        """Tên công cụ đang hiện, trùng với tên mục trong thanh bên."""
        return self.stacked_widget.currentWidget().objectName()

    def _on_stacked_changed(self, index: int):
        if index >= 0:
            self.toolChanged.emit(self.current_tool())

    def switch_to_sub_tab(self, index: int):
        """Chuyển sang sub-tab theo index (0=yt-dlp, 1=extractor, 2=translation, 3=remover)."""
        if 0 <= index < self.stacked_widget.count():
            if self.stacked_widget.currentIndex() != index:
                self._pause_inactive_players()
            self.stacked_widget.setCurrentIndex(index)

    def review_extraction(self, path, frame):
        workspace = self.removal
        if workspace.editor.stop is not None or self.homeInterface._is_processing:
            self.switch_to_sub_tab(3)
            return
        self.open_video_in_remover(path)
        workspace.review_frame(path, frame)

    def open_video_in_remover(self, filepath: str):
        """Mở video đã tải trong công cụ xóa phụ đề."""
        if not filepath or not os.path.exists(filepath):
            return
        self.switch_to_sub_tab(3)
        if hasattr(self.homeInterface, 'open_downloaded_video'):
            self.homeInterface.open_downloaded_video(filepath)

    def open_srt_in_translator(self, srt_path: str, video_path: str | None = None):
        """Mở tệp phụ đề SRT đã trích xuất trong công cụ dịch phụ đề."""
        if not srt_path or not os.path.exists(srt_path):
            return
        self.switch_to_sub_tab(2)
        if hasattr(self.translationInterface, 'load_subtitle_file'):
            self.translationInterface.load_subtitle_file(srt_path, video_path=video_path)

    def closeEvent(self, event):
        for sub_w in (
            getattr(self, 'ytdlpInterface', None),
            getattr(self, 'extractorInterface', None),
            getattr(self, 'translationInterface', None),
            getattr(self, 'homeInterface', None),
            getattr(self, 'dynamicTextInterface', None),
        ):
            if sub_w is not None:
                try:
                    sub_w.close()
                except Exception:
                    pass
        super().closeEvent(event)

    def retranslateUi(self):
        try:
            for sub_w in (
                self.ytdlpInterface,
                self.extractorInterface,
                self.translationInterface,
                self.homeInterface,
            ):
                if hasattr(sub_w, "retranslateUi"):
                    sub_w.retranslateUi()
        except Exception:
            pass
