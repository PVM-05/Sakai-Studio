# -*- coding: utf-8 -*-
import os
import subprocess
import time
import cv2
import numpy as np
from pathlib import Path
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QFileDialog, QSizePolicy
from PySide6.QtCore import Slot, Signal, Qt, QThread, QTimer
from PySide6 import QtWidgets
from qfluentwidgets import (PushButton, PrimaryPushButton, CardWidget, ComboBox, FluentIcon, HyperlinkButton, InfoBar)

from src.desktop.ui.component.design import (PAGE_MARGINS, PAGE_SPACING, ActionBar, Field, MoreButton, PageHeader,
                                             caption, show_when_enabled, show_with_rows)
from src.desktop.ui.component.video_display_component import VideoDisplayComponent
from src.desktop.ui.component.task_list_component import SameAreaButton, TaskListComponent, TaskStatus, TaskOptions
from src.desktop.ui.component.workflow import RevealButton, remaining_text
from src.core.config import config, tr
from src.core.tools.app_data import data_dir, data_file, reachable_dir, read_json, write_json, write_text
from src.core.tools.subtitle_exporter import SubtitleExporter
from src.core.tools.common_tools import get_readable_path, is_video_file
from src.core.tools.folder_memory import FolderMemoryDialog
from src.ai_engines.ocr_engine import VideoOcrEngine, typo_map_problem

SAME_FOLDER = "Đang lưu cạnh video gốc"
READY = "Khoanh vùng chứa phụ đề để đọc nhanh và chính xác hơn. Bỏ qua cũng được."


class FastSrtExtractThread(QThread):
    progress_signal = Signal(float, str)
    finished_signal = Signal(str, bool, str)  # (output_path, success, message)

    def __init__(self, video_path: str, sub_areas: list, save_dir: str = "", ocr_mode: str = "auto", ocr_lang: str = "vi", parent=None):
        super().__init__(parent=parent)
        self.video_path = video_path
        self.sub_areas = sub_areas
        self.save_dir = save_dir
        self.ocr_mode = ocr_mode
        self.ocr_lang = ocr_lang
        self._is_stopped = False
        self._engine = None
    def stop(self):
        self._is_stopped = True
        if self._engine is not None:
            self._engine.stop()

    def run(self):
        try:
            self._extract()
        except Exception as exc:
            self.finished_signal.emit("", False, f"Lỗi trích xuất: {exc}")

    def _extract(self):
        if not self.video_path or not os.path.exists(self.video_path):
            self.finished_signal.emit("", False, "Tệp video không tồn tại.")
            return

        cap = cv2.VideoCapture(get_readable_path(self.video_path))
        try:
            if not cap.isOpened():
                self.finished_signal.emit("", False, "Không thể mở tệp video.")
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        finally:
            cap.release()

        engine = VideoOcrEngine(
            ocr_mode=self.ocr_mode,
            ocr_lang=self.ocr_lang,
            use_typo_map=True,
            use_whisper_fallback=config.whisperFallback.value,
            use_voice_separation=config.voiceSeparation.value
        )

        self._engine = engine
        def progress_callback(pct, msg):
            if self._is_stopped:
                engine.stop()
            self.progress_signal.emit(pct, msg)

        segments = engine.extract_subtitles(self.video_path, self.sub_areas, progress_callback)

        if self._is_stopped:
            self.finished_signal.emit("", False, "Đã hủy trích xuất.")
            return

        if not segments:
            self.finished_signal.emit("", False, engine.problem or
                                      "Không phát hiện được chữ phụ đề hay giọng nói trong video.")
            return

        items = []
        for seg in segments:
            items.append({
                'start_frame': seg.start_frame,
                'end_frame': seg.end_frame,
                'text': seg.text
            })

        message = f"Trích xuất thành công {len(items)} câu phụ đề."
        if getattr(segments[0], "source", "ocr") == "whisper":
            message = f"Không thấy chữ trên hình nên đã nghe giọng nói, được {len(items)} câu. Nên kiểm tra lại."
        elif engine.problem:
            message = f"Mới đọc được {len(items)} câu. {engine.problem}"
        out_srt_path, note = self._write(items, fps)
        self.finished_signal.emit(out_srt_path, True, f"{message} {note}".strip())
    def _write(self, items, fps):
        """Ghi phụ đề. Nơi đã chọn không ghi được thì lưu chỗ khác, để không mất kết quả đã đọc."""
        video = Path(self.video_path)
        beside = str(video.parent)
        wanted = self.save_dir or beside
        error = None
        for folder in dict.fromkeys((reachable_dir(wanted, beside), beside, str(data_dir() / "phu_de"))):
            try:
                path = SubtitleExporter.export_srt(os.path.join(folder, f"{video.stem}.srt"), items, fps,
                                                   keep_existing=True)
                return path, "" if folder == wanted else f"Không ghi được vào {wanted} nên đã lưu ở {folder}."
            except OSError as exc:
                error = exc
        raise error


class ExtractorInterface(QWidget):
    """Thẻ chuyên biệt cho việc Trích xuất Phụ đề Video (Chuẩn VSE)."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("ExtractorInterface")
        self.video_path = None
        self.last_exported_srt_path = None
        self._extract_thread = None
        self._current_extract_task_index = -1
        self._only_current = False
        self._done, self._failed = 0, []  # Kết quả của cả lượt chạy
        self._started = 0.0
        self._next_task = QTimer(self)
        self._next_task.setSingleShot(True)
        self._next_task.timeout.connect(self._continue_queue)
        self._init_ui()

    def _init_ui(self):
        page = QVBoxLayout(self)
        page.setContentsMargins(*PAGE_MARGINS)
        page.setSpacing(PAGE_SPACING)
        header = PageHeader("Trích xuất phụ đề", "Đọc chữ hoặc giọng nói trong video rồi lưu thành tệp phụ đề.", self)
        page.addWidget(header)
        main_layout = QHBoxLayout()
        main_layout.setSpacing(PAGE_SPACING)
        page.addLayout(main_layout, 1)

        # Cột bên trái: Khung trình phát video
        self.video_display_component = VideoDisplayComponent(self)
        self.video_display_component.set_player_mode("extractor")
        self.video_display_component.enable_fit_to_space()
        self.video_display_component.open_requested.connect(self._open_file)
        main_layout.addWidget(self.video_display_component, 1)

        # Cột bên phải: thiết lập và hàng đợi
        side = QWidget(self)
        side.setFixedWidth(320)
        right_layout = QVBoxLayout(side)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        settings_card = CardWidget(self)
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(14, 12, 14, 14)
        settings_layout.setSpacing(10)

        self.mode_card = self._option_field("Cách nhận diện", config.ocrMode, [
            "Tự động chọn mô hình tối ưu", "Ưu tiên tốc độ xử lý nhanh", "Ưu tiên độ chính xác cao nhất"], settings_card)
        self.lang_card = self._option_field("Ngôn ngữ trong video", config.ocrLanguage, [
            "Tự động phát hiện", "Tiếng Việt", "Tiếng Anh", "Tiếng Trung", "Tiếng Nhật", "Tiếng Hàn"], settings_card)
        settings_layout.addWidget(self.mode_card)
        settings_layout.addWidget(self.lang_card)

        saved_srt_dir = config.srtSaveDirectory.value or ""
        choose_dir = PushButton(FluentIcon.FOLDER, "Chọn thư mục", settings_card)
        choose_dir.clicked.connect(self._on_choose_save_dir)
        self.save_dir_card = Field("Nơi lưu tệp phụ đề", choose_dir, saved_srt_dir or SAME_FOLDER, settings_card)
        config.srtSaveDirectory.valueChanged.connect(lambda val: self.save_dir_card.setContent(val or SAME_FOLDER))
        settings_layout.addWidget(self.save_dir_card)

        # Quy tắc sửa lỗi và lọc quảng cáo nằm trong typoMap.json
        self.typo_card = HyperlinkButton(settings_card)
        self.typo_card.setText("Sửa quy tắc lọc chữ")
        self.typo_card.setIcon(FluentIcon.EDIT)
        self.typo_card.setToolTip("Mở danh sách từ quảng cáo cần bỏ và lỗi chính tả cần sửa")
        self.typo_card.clicked.connect(self._on_open_typo_map)
        settings_layout.addWidget(self.typo_card)

        settings_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        right_layout.addWidget(settings_card)

        # Danh sách tệp video xử lý hàng loạt
        task_container = CardWidget(self)
        task_layout = QHBoxLayout(task_container)
        task_layout.setContentsMargins(0, 0, 0, 0)
        self.task_list_component = TaskListComponent(self, extraction=True)
        self.task_list_component.task_selected.connect(self._on_task_selected)
        self.task_list_component.task_deleted.connect(self._on_task_deleted)
        # Chuyển thao tác thả về thẻ để chỉ nhận video và đồng bộ phần xem trước.
        self.task_list_component.setAcceptDrops(False)
        self.task_list_component.table.setAcceptDrops(False)
        self.task_list_component.table.viewport().setAcceptDrops(False)
        self.video_display_component.selections_changed.connect(self._store_areas)
        task_layout.addWidget(self.task_list_component)
        right_layout.addWidget(task_container, 1)
        show_with_rows(task_container, self.task_list_component.table, 2)
        self.btn_restore = PushButton("Khôi phục hàng đợi trích xuất", self)
        self.btn_restore.setIcon(FluentIcon.HISTORY)
        self.btn_restore.setVisible(self.task_list_component.has_saved_session())
        self.btn_restore.clicked.connect(self._restore_queue)
        right_layout.addWidget(self.btn_restore)
        right_layout.addStretch(0)

        main_layout.addWidget(side)

        self.btn_open = PushButton(FluentIcon.FOLDER, "Chọn video", self)
        self.btn_open.clicked.connect(self._open_file)
        self.btn_save_config = PushButton(FluentIcon.SAVE, "Lưu cài đặt", self)
        self.btn_save_config.setToolTip("Dùng các thiết lập này cho cả màn hình Tự động")
        self.btn_save_config.clicked.connect(self._save_extractor_config)
        self.more_button = MoreButton("Thêm", (self.btn_save_config,), self)
        header.add(self.more_button, self.btn_open)

        self.status_label = caption(READY, self)
        self.btn_add_area = PushButton(FluentIcon.ADD, "Thêm vùng chọn", self)
        self.btn_add_area.clicked.connect(self._add_area)
        self.btn_same_area = SameAreaButton(self.task_list_component, self)
        self.btn_open_result = RevealButton(self)
        self.btn_again = PushButton(FluentIcon.SYNC, "Trích xuất lại", self)
        self.btn_again.clicked.connect(self._extract_again)
        self.btn_again.hide()
        # Có phụ đề rồi thì bước tiếp theo là dịch, nên nút này thay chỗ nút chính
        self.btn_jump_translate = PrimaryPushButton(FluentIcon.LANGUAGE, "Dịch phụ đề này", self)
        self.btn_jump_translate.setEnabled(False)
        show_when_enabled(self.btn_jump_translate)
        self.btn_jump_translate.clicked.connect(self._jump_to_translate)
        self.btn_extract = PrimaryPushButton(FluentIcon.DOCUMENT, "Trích xuất phụ đề", self)
        self.btn_extract.clicked.connect(self._extract_or_open)
        bar = ActionBar(self)
        bar.add(self.status_label, stretch=1)
        bar.add(self.btn_same_area, self.btn_add_area, self.btn_open_result, self.btn_again, self.btn_jump_translate, self.btn_extract)
        page.addWidget(bar)

        self.setAcceptDrops(True)

    @staticmethod
    def _option_field(title, item, texts, parent):
        """Ô chọn gắn với một mục cấu hình, hai chiều."""
        combo = ComboBox(parent)
        for text, value in zip(texts, item.options):
            combo.addItem(text, userData=value)
        combo.setCurrentIndex(combo.findData(item.value))
        combo.currentIndexChanged.connect(lambda index: config.set(item, combo.itemData(index)))
        item.valueChanged.connect(lambda value: combo.setCurrentIndex(combo.findData(value)))
        field = Field(title, combo, parent=parent)
        field.comboBox = combo
        return field

    @staticmethod
    def _dropped_videos(event):
        mime = event.mimeData()
        if mime and mime.hasUrls():
            for url in mime.urls():
                path = url.toLocalFile()
                if path and is_video_file(path) and os.path.isfile(path):
                    yield os.path.abspath(path)

    def dragEnterEvent(self, event):
        if self.acceptDrops() and any(self._dropped_videos(event)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        files = list(self._dropped_videos(event))
        if self.acceptDrops() and files:
            self._add_videos(files)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _restore_queue(self):
        if not self.task_list_component.tasks:
            if not self.task_list_component.load_session():
                InfoBar.warning("Không thể khôi phục", "Không còn video nguồn khả dụng.", parent=self)
        self.btn_restore.hide()

    def _store_areas(self, areas):
        tasks = self.task_list_component
        index = tasks.find_task_index_by_path(self.video_path)
        if index >= 0:
            tasks.update_task_option(index, TaskOptions.SUB_AREAS, list(areas))

    def _add_videos(self, files):
        self.btn_restore.hide()
        tasks = self.task_list_component
        # Video đã có trong danh sách thì giữ kết quả và vùng chọn, chỉ video lỗi mới được nạp lại
        for path in dict.fromkeys(files):
            task = tasks.get_task(tasks.find_task_index_by_path(path))
            if task is None or task.status == TaskStatus.FAILED:
                tasks.add_task(path)
        tasks.select_task(tasks.find_task_index_by_path(files[0]))

    def _open_file(self):
        files, _ = FolderMemoryDialog.getOpenFileNames(
            self,
            "Chọn tệp Video để trích xuất phụ đề",
            filter_str="Tệp Video (*.mp4 *.mkv *.avi *.mov *.flv *.webm);;Tất cả tệp (*)",
            category="video",
        )
        if files:
            self._add_videos(files)

    def _on_task_selected(self, index, file_path):
        self._load_video(file_path)

    def _on_task_deleted(self, index):
        tasks = self.task_list_component
        if tasks.find_task_index_by_path(self.video_path) >= 0:
            return
        if tasks.tasks:
            tasks.select_task(min(index, len(tasks.tasks) - 1))
        else:
            self.video_path = None
            self.video_display_component.clear_display()
            self._set_subtitle(None)

    def _set_subtitle(self, path):
        valid = bool(path and os.path.isfile(path) and str(path).lower().endswith(".srt"))
        self.last_exported_srt_path = path if valid else None
        self.btn_jump_translate.setEnabled(valid)
        self.btn_jump_translate.setToolTip(path if valid else "Trích xuất phụ đề trước khi dịch")
        self.btn_open_result.set_result(self.last_exported_srt_path)
        self.btn_again.setVisible(valid)
        self.btn_add_area.setVisible(not valid)
        self.btn_extract.setVisible(not valid)

    def _load_video(self, video_path):
        self.video_path = video_path
        tasks = self.task_list_component
        task = tasks.get_task(tasks.find_task_index_by_path(video_path))
        self._set_subtitle(task.output_path if task and task.status == TaskStatus.COMPLETED else None)
        self.status_label.setText("Đã có phụ đề cho video này." if self.last_exported_srt_path else READY)
        if self.video_display_component.load_video_preview(video_path):
            if task:
                areas = task.options.get(TaskOptions.SUB_AREAS.value, [])
                self.video_display_component.set_selection_rects([tuple(area) for area in areas])
        else:
            InfoBar.warning("Không thể xem trước", os.path.basename(video_path), parent=self, duration=3000)

    def _set_busy(self, busy):
        self.setAcceptDrops(not busy)
        for widget in (self.btn_open, self.btn_add_area, self.btn_same_area, self.task_list_component, self.video_display_component):
            widget.setEnabled(not busy)

    def _add_area(self):
        self.video_display_component.add_default_selection()

    def _on_choose_save_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu tệp phụ đề SRT",
            config.srtSaveDirectory.value or ""
        )
        if directory:
            config.set(config.srtSaveDirectory, directory)
            self.save_dir_card.setContent(directory)

    def _save_extractor_config(self):
        try:
            cfg_file = data_file("auto_pipeline_config.json")
            data = read_json(cfg_file)

            lang_idx = self.lang_card.comboBox.currentIndex()
            lang_codes = list(config.ocrLanguage.validator.options)
            data["ocr_lang_index"] = lang_idx
            data["ocr_lang"] = lang_codes[lang_idx] if 0 <= lang_idx < len(lang_codes) else "auto"
            data["ocr_lang_label"] = self.lang_card.comboBox.currentText()
            data["ocr_mode"] = self.mode_card.comboBox.currentText()
            write_json(cfg_file, data)

            InfoBar.success(
                "Đã lưu cài đặt trích xuất",
                f"Ngôn ngữ nhận diện: {data['ocr_lang_label']}. Màn hình Tự động dùng cùng thiết lập này.",
                parent=self,
                duration=3500
            )
        except Exception as e:
            InfoBar.error("Lỗi", f"Không thể lưu cài đặt trích xuất: {e}", parent=self, duration=3000)

    def _on_open_typo_map(self):
        typo_file = data_file("typoMap.json")
        if not typo_file.exists():
            write_text(typo_file, '{\n\t"l\'m": "I\'m"\n}')
        try:
            try:
                os.startfile(os.path.abspath(typo_file))
            except OSError:  # Máy chưa gán ứng dụng cho tệp .json
                subprocess.Popen(["notepad", os.path.abspath(typo_file)])
        except Exception as e:
            InfoBar.error("Lỗi mở tệp", str(e), parent=self, duration=3000)

    def is_busy(self):
        return self._extract_thread is not None or self._next_task.isActive()

    def _extract_or_open(self):
        """Chưa có video thì nút chính mở hộp chọn tệp thay vì báo lỗi."""
        if self._extract_thread is None and not self.video_path and not self.task_list_component.tasks:
            self._open_file()
        else:
            self._start_extraction()
    def _continue_queue(self):
        if self._extract_thread is None and self.task_list_component.get_pending_tasks():
            self._start_extraction(resumed=True)

    def _extract_again(self):
        """Làm lại đúng video đang mở, kể cả khi danh sách còn video khác đang chờ."""
        self._start_extraction(current_only=True)

    def _start_extraction(self, *_, current_only=False, resumed=False):
        self._next_task.stop()
        if self._extract_thread is not None:
            try:
                is_running = self._extract_thread.isRunning()
            except RuntimeError:
                self._extract_thread = None
                is_running = False
            if is_running:
                self._is_cancelling = True
                self._extract_thread.stop()
                self.btn_extract.setText("Đang hủy...")
                self.btn_extract.setEnabled(False)
                InfoBar.info("Đang hủy", "Đang dừng tiến trình trích xuất phụ đề...", parent=self, duration=2000)
                return

        self._is_cancelling = False
        self._only_current = current_only
        if not resumed:
            self._done, self._failed = 0, []
            problem = typo_map_problem()
            if problem:
                InfoBar.warning("Chưa dùng được quy tắc lọc chữ", f"{problem} Bấm Sửa quy tắc lọc chữ để xem lại.",
                                parent=self, duration=6000)
        tasks = self.task_list_component
        pending = tasks.get_pending_tasks()
        target_idx = tasks.find_task_index_by_path(self.video_path)
        if pending and not (current_only and target_idx >= 0):
            target_idx, target_task = pending[0]
            if self.video_path != target_task.path:
                tasks.select_task(target_idx)
        self._current_extract_task_index = target_idx
        if not self.video_path or not os.path.isfile(self.video_path):
            self._on_extraction_finished("", False, "Tệp nguồn không tồn tại. Hãy chọn lại video.")
            return

        if target_idx >= 0:
            tasks.update_task_status(target_idx, TaskStatus.PROCESSING)
            tasks.update_task_progress(target_idx, 0)
        self._set_subtitle(None)
        self._set_busy(True)

        idx = self.mode_card.comboBox.currentIndex()
        ocr_mode = "fast" if idx == 1 else ("precise" if idx == 2 else "auto")

        lang_idx = self.lang_card.comboBox.currentIndex()
        lang_codes = list(config.ocrLanguage.validator.options)
        ocr_lang = lang_codes[lang_idx] if 0 <= lang_idx < len(lang_codes) else "auto"

        # Vùng của chính video này, kể cả khi không xem trước được
        task = tasks.get_task(target_idx)
        sub_areas = (list(task.options.get(TaskOptions.SUB_AREAS.value) or []) if task else
                     list(self.video_display_component.selection_rects))
        self._started = time.monotonic()
        save_dir = config.srtSaveDirectory.value or ""

        self.btn_extract.setEnabled(True)
        self.btn_extract.setText("Hủy trích xuất")
        self.btn_extract.setIcon(FluentIcon.CANCEL)

        InfoBar.info("Đang xử lý", "Đang bắt đầu nhận diện chữ và trích xuất phụ đề...", parent=self, duration=3000)

        worker = FastSrtExtractThread(self.video_path, sub_areas, save_dir, ocr_mode, ocr_lang, parent=self)
        self._extract_thread = worker
        if hasattr(worker, "progress_signal"):
            worker.progress_signal.connect(self._on_extraction_progress)
        worker.finished_signal.connect(self._on_extraction_finished)
        worker.finished.connect(lambda w=worker: setattr(self, "_extract_thread", None) if self._extract_thread is w else None)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_extraction_progress(self, percent: float, message: str):
        if self._extract_thread is not None and not getattr(self, "_is_cancelling", False):
            pct = max(0, min(100, int(percent)))
            self.btn_extract.setText(f"Hủy, đang ở {pct}%")
            if message:
                self.btn_extract.setToolTip(message)
                left = remaining_text(time.monotonic() - self._started, percent / 100)
                self.status_label.setText(f"{message} {left}." if left else message)
            cur_idx = getattr(self, "_current_extract_task_index", -1)
            if cur_idx >= 0 and hasattr(self, "task_list_component"):
                self.task_list_component.update_task_progress(cur_idx, pct)

    def closeEvent(self, event):
        self._next_task.stop()
        self._is_cancelling = True
        try:
            if self._extract_thread is not None and self._extract_thread.isRunning():
                self._extract_thread.stop()
                if not self._extract_thread.wait(3000):
                    self._extract_thread.setParent(None)
        except Exception:
            pass
        super().closeEvent(event)

    def _on_extraction_finished(self, out_srt_path: str, success: bool, message: str):
        self._extract_thread = None
        was_cancelling = getattr(self, "_is_cancelling", False)
        self._is_cancelling = False
        self._set_busy(False)
        self.btn_extract.setToolTip("")
        self.status_label.setText(message or READY)
        if success and not os.path.isfile(out_srt_path):
            success = False
            message = "Không tìm thấy tệp phụ đề vừa xuất."
        self.btn_extract.setEnabled(True)
        self.btn_extract.setText("Trích xuất phụ đề")
        self.btn_extract.setIcon(FluentIcon.DOCUMENT)

        cur_idx = getattr(self, "_current_extract_task_index", -1)
        if cur_idx >= 0 and hasattr(self, "task_list_component"):
            if success and out_srt_path:
                self.task_list_component.tasks[cur_idx].output_path = out_srt_path
                self.task_list_component.update_task_progress(cur_idx, 100)
                self.task_list_component.update_task_status(cur_idx, TaskStatus.COMPLETED)
            else:
                status = TaskStatus.PENDING if was_cancelling else TaskStatus.FAILED
                self.task_list_component.update_task_status(cur_idx, status)
                self.task_list_component.update_task_progress(cur_idx, 0)
                if status == TaskStatus.FAILED:
                    self.task_list_component.set_task_note(cur_idx, message)
                    self._failed.append(self.task_list_component.tasks[cur_idx].name)
        self._current_extract_task_index = -1

        self._set_subtitle(out_srt_path if success else None)
        if was_cancelling and not success:
            InfoBar.info("Đã hủy", "Bạn có thể bắt đầu lại khi sẵn sàng.", parent=self, duration=2500)
            return
        if not success:
            InfoBar.error("Trích xuất thất bại", message, parent=self, duration=3500)
        else:
            self._done += 1
        # Trích xuất lại chỉ làm đúng video đang mở
        if not was_cancelling and not self._only_current and self.task_list_component.get_pending_tasks():
            self._next_task.start(150)
        elif self._failed and self._done + len(self._failed) > 1:
            text = f"Xong {self._done} video, {len(self._failed)} video bị lỗi: {', '.join(self._failed[:3])}"
            text += " và video khác." if len(self._failed) > 3 else "."
            self.status_label.setText(text)
            InfoBar.warning("Đã chạy hết hàng đợi", f"{text} Di chuột vào cột trạng thái để xem lý do.",
                            parent=self, duration=8000)
        elif self._done > 1:
            self.status_label.setText(f"Đã trích xuất xong {self._done} video.")
            InfoBar.success("Hoàn thành trích xuất", f"Đã lưu phụ đề của {self._done} video.",
                            parent=self, duration=4500)
        elif success:
            InfoBar.success("Hoàn thành trích xuất", f"{message}\nĐã lưu {os.path.basename(out_srt_path)}",
                            parent=self, duration=4500)

    def _jump_to_translate(self):
        path = self.last_exported_srt_path
        if not path or not os.path.isfile(path):
            self._set_subtitle(None)
            InfoBar.warning("Không tìm thấy phụ đề", "Hãy kiểm tra vị trí tệp hoặc trích xuất lại.",
                            parent=self, duration=3000)
            return
        main_win = self.window()
        if hasattr(main_win, 'toolsInterface'):
            main_win.switchTo(main_win.toolsInterface)
            main_win.toolsInterface.open_srt_in_translator(path, video_path=self.video_path)
