# -*- coding: utf-8 -*-
import os
import cv2
import json
import numpy as np
from pathlib import Path
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QFileDialog
from PySide6.QtCore import Slot, Signal, Qt, QThread, QTimer
from PySide6 import QtWidgets
from qfluentwidgets import (PushButton, PrimaryPushButton, CardWidget, FluentIcon, InfoBar,
                           ComboBoxSettingCard, PushSettingCard)

from src.desktop.ui.component.video_display_component import VideoDisplayComponent
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskStatus, TaskOptions
from src.core.config import config, tr
from src.core.tools.subtitle_exporter import SubtitleExporter
from src.core.tools.common_tools import is_video_file
from src.ai_engines.ocr_engine import VideoOcrEngine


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

    def stop(self):
        self._is_stopped = True

    def run(self):
        try:
            self._extract()
        except Exception as exc:
            self.finished_signal.emit("", False, f"Lỗi trích xuất: {exc}")

    def _extract(self):
        if not self.video_path or not os.path.exists(self.video_path):
            self.finished_signal.emit("", False, "Tệp video không tồn tại.")
            return

        cap = cv2.VideoCapture(self.video_path)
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

        def progress_callback(pct, msg):
            if self._is_stopped:
                engine.stop()
            self.progress_signal.emit(pct, msg)

        segments = engine.extract_subtitles(self.video_path, self.sub_areas, progress_callback)

        if self._is_stopped:
            self.finished_signal.emit("", False, "Đã hủy trích xuất.")
            return

        if not segments:
            self.finished_signal.emit("", False, "Không phát hiện được chữ phụ đề hay giọng nói trong video.")
            return

        items = []
        for seg in segments:
            items.append({
                'start_frame': seg.start_frame,
                'end_frame': seg.end_frame,
                'text': seg.text
            })

        # Đường dẫn file SRT đầu ra
        video_p = Path(self.video_path)
        srt_name = f"{video_p.stem}.srt"
        if self.save_dir and os.path.isdir(self.save_dir):
            out_srt_path = os.path.join(self.save_dir, srt_name)
        else:
            out_srt_path = str(video_p.with_suffix('.srt'))

        try:
            out_srt_path = SubtitleExporter.export_srt(out_srt_path, items, fps, keep_existing=True)
            self.finished_signal.emit(out_srt_path, True, f"Trích xuất thành công {len(items)} câu phụ đề.")
        except Exception as e:
            self.finished_signal.emit("", False, f"Lỗi ghi tệp phụ đề: {e}")


class ExtractorInterface(QWidget):
    """Thẻ chuyên biệt cho việc Trích xuất Phụ đề Video (Chuẩn VSE)."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("ExtractorInterface")
        self.video_path = None
        self.last_exported_srt_path = None
        self._extract_thread = None
        self._current_extract_task_index = -1
        self._next_task = QTimer(self)
        self._next_task.setSingleShot(True)
        self._next_task.timeout.connect(self._continue_queue)
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # Cột bên trái: Khung trình phát video
        self.video_display_component = VideoDisplayComponent(self)
        self.video_display_component.set_player_mode("extractor")
        main_layout.addWidget(self.video_display_component, 2)

        # Cột bên phải: Cài đặt và Nút bấm hành động
        right_layout = QVBoxLayout()
        right_layout.setSpacing(10)

        settings_card = CardWidget(self)
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(16, 16, 16, 16)
        settings_layout.setSpacing(10)

        # 1. Chế độ nhận diện phụ đề
        self.mode_card = ComboBoxSettingCard(
            configItem=config.ocrMode,
            icon=FluentIcon.SPEED_HIGH,
            title="Chế độ nhận diện phụ đề",
            content="Lựa chọn mức độ ưu tiên tốc độ xử lý hoặc độ chính xác",
            texts=["Tự động chọn mô hình tối ưu", "Ưu tiên tốc độ xử lý nhanh", "Ưu tiên độ chính xác cao nhất"],
            parent=settings_card
        )
        settings_layout.addWidget(self.mode_card)

        # 2. Ngôn ngữ nhận diện phụ đề
        self.lang_card = ComboBoxSettingCard(
            configItem=config.ocrLanguage,
            icon=FluentIcon.LANGUAGE,
            title="Ngôn ngữ phụ đề nhận diện",
            content="Chọn ngôn ngữ của phụ đề hoặc giọng nói có trong video",
            texts=["Tự động phát hiện", "Tiếng Việt", "Tiếng Anh", "Tiếng Trung", "Tiếng Nhật", "Tiếng Hàn"],
            parent=settings_card
        )
        settings_layout.addWidget(self.lang_card)

        # 3. Thư mục lưu file SRT
        saved_srt_dir = config.srtSaveDirectory.value or ""
        self.save_dir_card = PushSettingCard(
            text="Chọn thư mục",
            icon=FluentIcon.FOLDER,
            title="Thư mục lưu tệp phụ đề",
            content=saved_srt_dir if saved_srt_dir else "Mặc định lưu cùng vị trí với tệp video gốc",
            parent=settings_card
        )
        self.save_dir_card.clicked.connect(self._on_choose_save_dir)
        config.srtSaveDirectory.valueChanged.connect(
            lambda val: self.save_dir_card.setContent(val if val else "Mặc định lưu cùng vị trí với tệp video gốc")
        )
        settings_layout.addWidget(self.save_dir_card)

        # 4. Quản lý quy tắc sửa lỗi & Watermark (typoMap.json)
        self.typo_card = PushSettingCard(
            text="Mở tệp quy tắc",
            icon=FluentIcon.EDIT,
            title="Bộ lọc quảng cáo và sửa lỗi chính tả",
            content="Tự động lọc các từ quảng cáo hoặc sửa từ OCR viết sai theo quy tắc",
            parent=settings_card
        )
        self.typo_card.clicked.connect(self._on_open_typo_map)
        settings_layout.addWidget(self.typo_card)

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
        self.btn_restore = PushButton("Khôi phục hàng đợi trích xuất", self)
        self.btn_restore.setIcon(FluentIcon.HISTORY)
        self.btn_restore.setVisible(self.task_list_component.has_saved_session())
        self.btn_restore.clicked.connect(self._restore_queue)
        right_layout.addWidget(self.btn_restore)

        # Bảng nút bấm điều khiển
        button_container = CardWidget(self)
        button_layout = QGridLayout(button_container)
        button_layout.setContentsMargins(12, 12, 12, 12)
        button_layout.setSpacing(8)

        self.btn_open = PushButton("Mở Video", self)
        self.btn_open.setIcon(FluentIcon.FOLDER)
        self.btn_open.clicked.connect(self._open_file)
        button_layout.addWidget(self.btn_open, 0, 0)

        self.btn_add_area = PushButton("Thêm vùng chọn", self)
        self.btn_add_area.setIcon(FluentIcon.ADD)
        self.btn_add_area.clicked.connect(self._add_area)
        button_layout.addWidget(self.btn_add_area, 0, 1)

        self.btn_extract = PrimaryPushButton("Trích xuất SRT", self)
        self.btn_extract.setIcon(FluentIcon.DOCUMENT)
        self.btn_extract.clicked.connect(self._start_extraction)
        button_layout.addWidget(self.btn_extract, 1, 0)

        self.btn_jump_translate = PushButton("Dịch SRT", self)
        self.btn_jump_translate.setIcon(FluentIcon.CHAT)
        self.btn_jump_translate.setEnabled(False)
        self.btn_jump_translate.clicked.connect(self._jump_to_translate)
        button_layout.addWidget(self.btn_jump_translate, 1, 1)

        self.btn_save_config = PrimaryPushButton("Lưu Cài Đặt", self)
        self.btn_save_config.setIcon(FluentIcon.SAVE)
        self.btn_save_config.clicked.connect(self._save_extractor_config)
        button_layout.addWidget(self.btn_save_config, 2, 0, 1, 2)

        right_layout.addWidget(button_container)
        main_layout.addLayout(right_layout, 1)

        self.setAcceptDrops(True)

        # Cải tiến: Cho phép nhãn cấu hình tự động xuống dòng tránh bị che khuất
        from PySide6.QtWidgets import QWidget
        for child in self.findChildren(QWidget):
            if hasattr(child, 'contentLabel') and hasattr(child, 'titleLabel'):
                child.contentLabel.setWordWrap(True)
                child.titleLabel.setWordWrap(True)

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
        tasks.add_tasks(list(dict.fromkeys(files)))
        tasks.select_task(tasks.find_task_index_by_path(files[0]))

    def _open_file(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn tệp Video để trích xuất phụ đề",
            "",
            "Tệp Video (*.mp4 *.mkv *.avi *.mov *.flv *.webm);;Tất cả tệp (*)"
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

    def _load_video(self, video_path):
        self.video_path = video_path
        tasks = self.task_list_component
        task = tasks.get_task(tasks.find_task_index_by_path(video_path))
        self._set_subtitle(task.output_path if task and task.status == TaskStatus.COMPLETED else None)
        if self.video_display_component.load_video_preview(video_path):
            if task:
                areas = task.options.get(TaskOptions.SUB_AREAS.value, [])
                self.video_display_component.set_selection_rects([tuple(area) for area in areas])
        else:
            InfoBar.warning("Không thể xem trước", os.path.basename(video_path), parent=self, duration=3000)

    def _set_busy(self, busy):
        self.setAcceptDrops(not busy)
        for widget in (self.btn_open, self.btn_add_area, self.task_list_component, self.video_display_component):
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
            cfg_file = Path(__file__).resolve().parent.parent / "config" / "auto_pipeline_config.json"
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if cfg_file.exists():
                try:
                    data = json.loads(cfg_file.read_text(encoding="utf-8"))
                except Exception:
                    data = {}

            lang_idx = self.lang_card.comboBox.currentIndex()
            lang_codes = list(config.ocrLanguage.validator.options)
            data["ocr_lang_index"] = lang_idx
            data["ocr_lang"] = lang_codes[lang_idx] if 0 <= lang_idx < len(lang_codes) else "auto"
            data["ocr_lang_label"] = self.lang_card.comboBox.currentText()
            data["ocr_mode"] = self.mode_card.comboBox.currentText()
            cfg_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

            InfoBar.success(
                "Đã Lưu Cài Đặt Trích Xuất",
                f"Ngôn ngữ nhận diện: {data['ocr_lang_label']}. Thẻ Tự Động đã được đồng bộ!",
                parent=self,
                duration=3500
            )
        except Exception as e:
            InfoBar.error("Lỗi", f"Không thể lưu cài đặt trích xuất: {e}", parent=self, duration=3000)

    def _on_open_typo_map(self):
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        typo_file = os.path.join(str(project_root), "config", "typoMap.json")
        if not os.path.exists(typo_file):
            os.makedirs(os.path.dirname(typo_file), exist_ok=True)
            with open(typo_file, "w", encoding="utf-8") as f:
                f.write('{\n\t"l\'m": "I\'m"\n}')
        try:
            os.startfile(os.path.abspath(typo_file))
        except Exception as e:
            InfoBar.error("Lỗi mở tệp", str(e), parent=self, duration=3000)

    def _continue_queue(self):
        if self._extract_thread is None and self.task_list_component.get_pending_tasks():
            self._start_extraction()

    def _start_extraction(self):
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
        tasks = self.task_list_component
        pending = tasks.get_pending_tasks()
        target_idx = tasks.find_task_index_by_path(self.video_path)
        if pending:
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

        sub_areas = list(self.video_display_component.selection_rects)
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
            self.btn_extract.setText(f"Hủy trích xuất ({pct}%)")
            if message:
                self.btn_extract.setToolTip(message)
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
        if success and not os.path.isfile(out_srt_path):
            success = False
            message = "Không tìm thấy tệp phụ đề vừa xuất."
        self.btn_extract.setEnabled(True)
        self.btn_extract.setText("Trích xuất SRT")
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
        self._current_extract_task_index = -1

        self._set_subtitle(out_srt_path if success else None)
        if was_cancelling and not success:
            InfoBar.info("Đã hủy", "Bạn có thể bắt đầu lại khi sẵn sàng.", parent=self, duration=2500)
            return
        if not success:
            InfoBar.error("Trích xuất thất bại", message, parent=self, duration=3500)
        if not was_cancelling and self.task_list_component.get_pending_tasks():
            self._next_task.start(150)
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
