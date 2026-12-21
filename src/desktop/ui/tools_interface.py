# -*- coding: utf-8 -*-
"""Các công cụ tải, trích xuất, dịch và xóa phụ đề."""

import os
from PySide6.QtWidgets import QWidget, QVBoxLayout, QStackedWidget
from PySide6.QtCore import Qt
from qfluentwidgets import Pivot, FluentIcon

from src.desktop.ui.ytdlp_interface import YtdlpInterface
from src.desktop.ui.extractor_interface import ExtractorInterface
from src.desktop.ui.translation_interface import TranslationInterface
from src.desktop.ui.removal_workspace import RemovalWorkspace


class ToolsInterface(QWidget):
    """Giao diện gộp 4 công cụ chuyên sâu với thanh chuyển sub-tab mượt mà."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("ToolsInterface")
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # 1. Thanh Sub-Navigation Pivot ở trên cùng
        self.pivot = Pivot(self)
        
        # 2. QStackedWidget chứa 4 giao diện con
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

        # Thêm các sub-interface vào stacked widget
        self.stacked_widget.addWidget(self.ytdlpInterface)
        self.stacked_widget.addWidget(self.extractorInterface)
        self.stacked_widget.addWidget(self.translationInterface)
        self.stacked_widget.addWidget(self.removal)

        # Thêm các item vào Pivot bar
        self._add_sub_tab(self.ytdlpInterface.objectName(), "Tải Video", 0, icon=FluentIcon.DOWNLOAD)
        self._add_sub_tab(self.extractorInterface.objectName(), "Trích Xuất Phụ Đề", 1, icon=FluentIcon.DOCUMENT)
        self._add_sub_tab(self.translationInterface.objectName(), "Dịch Phụ Đề", 2, icon=FluentIcon.LANGUAGE)
        self._add_sub_tab(self.removal.objectName(), "Xóa phụ đề", 3, icon=FluentIcon.ERASE_TOOL)


        # Đặt tab mặc định là Trích Xuất Phụ Đề ở vị trí 1 hoặc Tải Video ở vị trí 0
        self.pivot.setCurrentItem(self.ytdlpInterface.objectName())
        self.stacked_widget.setCurrentIndex(0)

        main_layout.addWidget(self.pivot, 0, Qt.AlignLeft)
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

    def _on_stacked_changed(self, index: int):
        widget = self.stacked_widget.widget(index)
        if widget is not None:
            self.pivot.blockSignals(True)
            self.pivot.setCurrentItem(widget.objectName())
            self.pivot.blockSignals(False)

    def _add_sub_tab(self, route_key: str, text: str, index: int, icon=None):
        """Thêm 1 tab con vào Pivot bar với icon chuẩn Fluent."""
        self.pivot.addItem(
            routeKey=route_key,
            text=text,
            onClick=lambda: self.switch_to_sub_tab(index),
            icon=icon
        )

    def switch_to_sub_tab(self, index: int):
        """Chuyển sang sub-tab theo index (0=yt-dlp, 1=extractor, 2=translation, 3=remover, 4=chữ động)."""
        if index == 4:  # Legacy shortcut to the text editor.
            self.removal.select(True)
            index = 3
        elif index == 3 and self.stacked_widget.currentIndex() == 3:
            self.removal.select(False)
        if 0 <= index < self.stacked_widget.count():
            if self.stacked_widget.currentIndex() != index:
                self._pause_inactive_players()
            widget = self.stacked_widget.widget(index)
            if widget:
                self.pivot.blockSignals(True)
                self.pivot.setCurrentItem(widget.objectName())
                self.pivot.blockSignals(False)
                self.stacked_widget.setCurrentIndex(index)

    def open_video_in_remover(self, filepath: str):
        """Mở video đã tải trong công cụ xóa phụ đề."""
        if not filepath or not os.path.exists(filepath):
            return
        if not self.removal.select(False):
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
        # Update Pivot tab labels and forward to child interfaces
        try:
            self.pivot.item(self.ytdlpInterface.objectName()).setText("Tải Video")
            self.pivot.item(self.extractorInterface.objectName()).setText("Trích Xuất Phụ Đề")
            self.pivot.item(self.translationInterface.objectName()).setText("Dịch Phụ Đề")
            self.pivot.item(self.removal.objectName()).setText("Xóa phụ đề")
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
