# -*- coding: utf-8 -*-
"""
Giao diện Dịch Thuật Phụ Đề SRT / VTT / ASS Chuyên Nghiệp.
Tích hợp nạp Video / Phụ đề, Trình phát Video Preview, Trích phụ đề OCR tự động & Đồng bộ thời gian.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QTableWidgetItem,
    QHeaderView, QAbstractItemView
)
from PySide6.QtCore import Qt, Signal, Slot, QSaveFile, QIODevice, QTimer
from qfluentwidgets import (
    CardWidget, PushButton, ComboBox, EditableComboBox, TableWidget, TitleLabel,
    BodyLabel, InfoBar, FluentIcon, ProgressBar, PrimaryPushButton, LineEdit,
    PasswordLineEdit, CheckBox, CaptionLabel, SubtitleLabel
)

from src.ai_engines.translator import SubtitleTranslator, parse_srt, blocks_to_srt, SubtitleBlock, fetch_accessible_models
from src.ai_engines.translator import DEFAULT_MODELS, blocks_to_bilingual_srt
from src.desktop.ui.component import workflow
from src.desktop.ui.component.design import PAGE_MARGINS, PAGE_SPACING, ActionBar, Field, PageHeader, caption
from src.core.tools import translation_draft
from src.core.tools.app_data import data_file, read_json, write_json
from src.core.tools.folder_memory import FolderMemoryDialog
from src.core.tools.secret_store import protect, unprotect

# File cấu hình lưu API Settings người dùng
CONFIG_API_FILE = data_file("translation_api_config.json")


def _encrypt_secret(plain_key: str) -> str:
    """Bảo vệ khóa API bằng kho bảo mật của Windows. Khóa đã mã hóa được giữ nguyên."""
    raw = (plain_key or "").strip()
    if not raw or raw.startswith(("dpapi:", "obf:", "enc:")):
        return raw
    return protect(raw)


def _decrypt_secret(stored_key: str) -> str:
    """Giải mã khóa API đã lưu, chấp nhận cả khóa văn bản thuần của bản cũ."""
    raw = (stored_key or "").strip()
    if not raw.startswith(("dpapi:", "obf:", "enc:")):
        return raw
    return unprotect(raw) or ""


obfuscate_api_key = _encrypt_secret
deobfuscate_api_key = _decrypt_secret


def load_translation_api_config() -> dict:
    """Đọc và giải mã cấu hình dịch thuật thống nhất dùng chung cho cả Tab Dịch và Tab Tự Động."""
    data = read_json(CONFIG_API_FILE)
    if "api_key" in data:
        data["api_key"] = _decrypt_secret(str(data["api_key"] or ""))
    return data


LANG_MAP_SOURCE = {
    "Tự động phát hiện": "auto",
    "Tiếng Trung": "zh",
    "Tiếng Anh": "en",
    "Tiếng Nhật": "ja",
    "Tiếng Hàn": "ko",
    "Tiếng Pháp": "fr",
    "Tiếng Đức": "de",
    "Tiếng Nga": "ru",
    "Tiếng Tây Ban Nha": "es",
    "Tiếng Việt": "vi",
}

LANG_MAP_TARGET = {
    "Tiếng Việt": "vi",
    "Tiếng Anh": "en",
    "Tiếng Trung": "zh",
    "Tiếng Nhật": "ja",
    "Tiếng Hàn": "ko",
    "Tiếng Pháp": "fr",
    "Tiếng Đức": "de",
    "Tiếng Tây Ban Nha": "es",
}

PROVIDERS_INFO = {
    "Google Gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": DEFAULT_MODELS["Google Gemini"],
        "key_prefix": ["AIzaSy", "AQ.Ab8RN"],
        "is_local": False,
    },
    "OpenAI": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": DEFAULT_MODELS["OpenAI"],
        "key_prefix": ["sk-proj-", "sk-admin-"],
        "is_local": False,
    },
    "Anthropic Claude": {
        "label": "Anthropic Claude",
        "base_url": "https://api.anthropic.com/v1",
        "models": DEFAULT_MODELS["Anthropic Claude"],
        "key_prefix": ["sk-ant-"],
        "is_local": False,
    },
    "DeepSeek AI": {
        "label": "DeepSeek AI",
        "base_url": "https://api.deepseek.com/v1",
        "models": DEFAULT_MODELS["DeepSeek AI"],
        "key_prefix": ["deepseek", "ds-"],
        "is_local": False,
    },
    "GGUF Model": {
        "label": "GGUF Model",
        "base_url": "local_gguf",
        "models": ["Tự động quét file .gguf trong models/"],
        "key_prefix": [],
        "is_local": True,
        "is_gguf": True,
    },
    "MarianMT": {
        "label": "MarianMT",
        "base_url": "local",
        "models": ["Tự động chọn theo ngôn ngữ nguồn sang tiếng Việt"],
        "key_prefix": [],
        "is_local": True,
    },
    "Ollama": {
        "label": "Ollama",
        "base_url": "http://localhost:11434/v1",
        "models": [],
        "key_prefix": [],
        "is_local": True,
    },
    "Custom Endpoint": {
        "label": "Custom Endpoint",
        "base_url": "https://api.openai.com/v1",
        "models": [],
        "key_prefix": [],
        "is_local": False,
    },
}



class TranslationInterface(QWidget):
    """
    Giao diện Chuyên biệt cho Dịch phụ đề SRT & Trích xuất Video.
    """
    progress_signal = Signal(float, str)
    finished_signal = Signal(bool, str)
    _fetch_models_done_signal = Signal(int, str, bool, list, str)

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("TranslationInterface")
        self.current_srt_path = None
        self.current_video_path = None
        self._is_stopped = False
        self._is_paused = False
        self.subtitle_blocks: list[SubtitleBlock] = []
        self._is_translating = False
        self._unsaved = False  # Có bản dịch chưa lưu ra tệp
        self._is_updating_provider = False
        self._is_loading_config = False
        self._pending_saved_model_name = ""
        self._model_provider = ""  # Nhà cung cấp của danh sách mô hình đang hiện
        self._chosen_models: dict[str, str] = {}  # Mô hình đã chọn của từng nhà cung cấp
        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.setInterval(1500)
        self._draft_timer.timeout.connect(self.save_draft)
        self._model_fetch_req_id: int = 0
        self.api_key_verified: bool = False

        self._init_ui()
        self._edit_triggers = self.table.editTriggers()
        self._load_saved_api_config()
        self._connect_signals()
        self._sync_actions()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(*PAGE_MARGINS)
        main_layout.setSpacing(PAGE_SPACING)

        header = PageHeader("Dịch phụ đề", "Chọn hoặc thả tệp SRT, VTT, ASS vào đây để bắt đầu.", self)
        self.source_label = header.hint
        self.source_label.setTextFormat(Qt.PlainText)
        self.file_button = PushButton(FluentIcon.FOLDER, "Chọn tệp phụ đề", self)
        header.add(self.file_button)
        main_layout.addWidget(header)

        # Một hàng thiết lập: dịch từ đâu, sang đâu, bằng gì
        control_card = CardWidget(self)
        control_layout = QHBoxLayout(control_card)
        control_layout.setContentsMargins(14, 10, 14, 12)
        control_layout.setSpacing(12)
        self.src_lang_combo = ComboBox(self)
        self.src_lang_combo.addItems(list(LANG_MAP_SOURCE.keys()))
        self.tgt_lang_combo = ComboBox(self)
        self.tgt_lang_combo.addItems(list(LANG_MAP_TARGET.keys()))
        self.engine_combo = ComboBox(self)
        self.engine_combo.addItems([
            "Google Translate",
            "Mô hình AI tùy chỉnh"
        ])
        for title, combo, stretch in (("Dịch từ", self.src_lang_combo, 2), ("Sang", self.tgt_lang_combo, 2),
                                      ("Dịch bằng", self.engine_combo, 3)):
            control_layout.addWidget(Field(title, combo, parent=control_card), stretch)
        self.btn_toggle_api = PushButton(FluentIcon.SETTING, "Cấu hình AI", self)
        control_layout.addWidget(self.btn_toggle_api, 0, Qt.AlignBottom)
        main_layout.addWidget(control_card)

        # -------------------------------------------------------------
        # 3. Expandable AI API Key & Model Config Card
        # -------------------------------------------------------------
        self.api_config_card = CardWidget(self)
        api_layout = QGridLayout(self.api_config_card)
        api_layout.setContentsMargins(16, 14, 16, 14)
        api_layout.setSpacing(10)

        # Provider Selector Row
        api_layout.addWidget(BodyLabel("Nhà cung cấp:"), 0, 0, Qt.AlignRight | Qt.AlignVCenter)

        provider_box = QHBoxLayout()
        self.provider_combo = ComboBox(self)
        for key, info in PROVIDERS_INFO.items():
            self.provider_combo.addItem(info["label"])
        provider_box.addWidget(self.provider_combo)
        provider_box.addStretch()

        api_layout.addLayout(provider_box, 0, 1, 1, 3)

        # API Key Row
        self.api_key_label = BodyLabel("Khóa API:")
        api_layout.addWidget(self.api_key_label, 1, 0, Qt.AlignRight | Qt.AlignVCenter)
        
        self.key_box_widget = QWidget(self)
        key_box = QHBoxLayout(self.key_box_widget)
        key_box.setContentsMargins(0, 0, 0, 0)
        self.api_key_edit = PasswordLineEdit(self)
        self.api_key_edit.setPlaceholderText("Nhập khóa API")
        key_box.addWidget(self.api_key_edit, 1)

        self.btn_verify_key = PrimaryPushButton("Kiểm tra khóa", self)
        self.btn_verify_key.setIcon(FluentIcon.ACCEPT)
        key_box.addWidget(self.btn_verify_key)

        api_layout.addWidget(self.key_box_widget, 1, 1)

        # Model Name Dropdown
        api_layout.addWidget(BodyLabel("Mô hình:"), 1, 2, Qt.AlignRight | Qt.AlignVCenter)
        self.model_combo = ComboBox(self)
        self.model_combo.setPlaceholderText("Kiểm tra khóa trước")
        self.model_combo.setEnabled(False)
        api_layout.addWidget(self.model_combo, 1, 3)

        # Custom Prompt Instruction
        api_layout.addWidget(BodyLabel("Yêu cầu khi dịch:"), 2, 0, Qt.AlignRight | Qt.AlignVCenter)
        self.prompt_edit = LineEdit(self)
        self.prompt_edit.setPlaceholderText("Ví dụ: Dịch phụ đề chuẩn ngữ cảnh video, tự nhiên và mượt mà.")
        api_layout.addWidget(self.prompt_edit, 2, 1, 1, 3)

        # Custom Base URL (hiển thị khi chọn Custom Endpoint)
        self.custom_base_url_label = BodyLabel("Đường dẫn gốc:", self)
        self.custom_base_url_edit = LineEdit(self)
        self.custom_base_url_edit.setPlaceholderText("https://api.openai.com/v1")
        self.custom_base_url_label.setVisible(False)
        self.custom_base_url_edit.setVisible(False)
        api_layout.addWidget(self.custom_base_url_label, 3, 0, Qt.AlignRight | Qt.AlignVCenter)
        api_layout.addWidget(self.custom_base_url_edit, 3, 1, 1, 3)

        # Save Settings Button
        self.btn_save_config = PrimaryPushButton("Lưu cài đặt", self)
        self.btn_save_config.setIcon(FluentIcon.SAVE)
        self.btn_save_config.clicked.connect(lambda: self._save_api_config(show_toast=True))
        api_layout.addWidget(self.btn_save_config, 4, 1, 1, 3)

        self.api_config_card.setVisible(False)
        main_layout.addWidget(self.api_config_card)



        # -------------------------------------------------------------
        # 5. Subtitle Editor Table Card
        # -------------------------------------------------------------
        self.table_card = CardWidget(self)
        table_layout = QVBoxLayout(self.table_card)
        table_layout.setContentsMargins(12, 12, 12, 12)
        table_layout.setSpacing(8)

        # Search Bar
        filter_layout = QHBoxLayout()
        self.search_edit = LineEdit(self)
        self.search_edit.setPlaceholderText("Tìm trong câu gốc và bản dịch")
        self.search_edit.setClearButtonEnabled(True)
        filter_layout.addWidget(self.search_edit, 1)
        self.only_missing = CheckBox("Chỉ hiện câu trống", self)
        self.only_missing.setToolTip("Khi lưu, tất cả các câu đều được xuất.")
        filter_layout.addWidget(self.only_missing)
        self.result_count = CaptionLabel("Chưa có phụ đề", self)
        filter_layout.addWidget(self.result_count)
        self.keep_existing = CheckBox("Giữ bản dịch đã có", self)
        self.keep_existing.setChecked(True)
        self.keep_existing.setToolTip("Bỏ chọn để dịch lại toàn bộ tệp, kể cả các câu đã sửa tay.")
        filter_layout.addWidget(self.keep_existing)
        self.filter_row = QWidget(self)
        self.filter_row.setLayout(filter_layout)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.addWidget(self.filter_row)

        # Table Widget
        self.table = TableWidget(self)
        self.table.verticalHeader().hide()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels([
            "STT", "Mốc thời gian", "Câu gốc", "Bản dịch, nhấp đúp để sửa"
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        table_layout.addWidget(self.table)
        self.empty_label = caption("Chưa có phụ đề. Bấm Chọn tệp phụ đề hoặc thả tệp SRT, VTT, ASS vào đây.", self)
        self.empty_label.setAlignment(Qt.AlignCenter)
        table_layout.addWidget(self.empty_label, 1)

        main_layout.addWidget(self.table_card, 1)

        # -------------------------------------------------------------
        # 6. Progress & Export Action Bar
        # -------------------------------------------------------------
        export_card = ActionBar(self)
        self.progress_bar = ProgressBar(self)
        self.progress_bar.setValue(0)
        export_card.body.insertWidget(0, self.progress_bar)

        self.status_label = BodyLabel("Sẵn sàng.", self)
        self.status_label.setWordWrap(True)
        self.pause_btn = PushButton(FluentIcon.PAUSE, "Tạm dừng", self)
        self.pause_btn.setVisible(False)
        self.stop_btn = PushButton(FluentIcon.CANCEL, "Dừng dịch", self)
        self.stop_btn.setVisible(False)
        self.export_srt_button = PushButton(FluentIcon.SAVE, "Lưu bản dịch", self)
        self.export_srt_button.setEnabled(False)
        self.export_bilingual_srt_button = PushButton(FluentIcon.SAVE_AS, "Lưu song ngữ", self)
        self.export_bilingual_srt_button.setEnabled(False)
        self.send_to_tts_button = PushButton(FluentIcon.MICROPHONE, "Lồng tiếng", self)
        self.send_to_tts_button.setToolTip("Chuyển bản dịch sang màn hình Lồng tiếng")
        self.send_to_tts_button.setEnabled(False)
        self.translate_btn = PrimaryPushButton(FluentIcon.PLAY, "Bắt đầu dịch", self)
        self.translate_btn.setEnabled(False)
        # Dịch đủ rồi thì bước tiếp theo là lưu, hai nút này thay chỗ cặp nút dịch và lưu ở trên
        self.retranslate_btn = PushButton(FluentIcon.SYNC, "Dịch lại", self)
        self.retranslate_btn.hide()
        self.save_primary_btn = PrimaryPushButton(FluentIcon.SAVE, "Lưu bản dịch", self)
        self.save_primary_btn.hide()
        export_card.add(self.status_label, stretch=1)
        export_card.add(self.pause_btn, self.stop_btn, self.retranslate_btn, self.export_srt_button,
                        self.export_bilingual_srt_button, self.send_to_tts_button, self.save_primary_btn,
                        self.translate_btn)
        main_layout.addWidget(export_card)

        self.setAcceptDrops(True)

    def _dropped_subtitle(self, event, *, require_file=False):
        mime = event.mimeData()
        if self._is_translating or not mime or not mime.hasUrls():
            return None
        for url in mime.urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in {".srt", ".vtt", ".ass", ".txt"}:
                if not require_file or path.is_file():
                    return str(path.absolute())
        return None

    def dragEnterEvent(self, event):
        if self._dropped_subtitle(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        path = self._dropped_subtitle(event, require_file=True)
        if path:
            self.load_subtitle_file(path)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _connect_signals(self):
        self.file_button.clicked.connect(self._open_single_file)
        self.btn_toggle_api.clicked.connect(self._toggle_api_card)
        self.btn_verify_key.clicked.connect(self._verify_and_load_api_key_with_toast)

        self.src_lang_combo.currentIndexChanged.connect(lambda *_: self._save_api_config(show_toast=False))
        self.tgt_lang_combo.currentIndexChanged.connect(lambda *_: self._save_api_config(show_toast=False))
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self.engine_combo.currentIndexChanged.connect(self._sync_api_button)
        self._sync_api_button()
        self.engine_combo.currentIndexChanged.connect(lambda *_: self._save_api_config(show_toast=False))
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.api_key_edit.textChanged.connect(self._on_api_key_typed)
        self.api_key_edit.textChanged.connect(lambda *_: self._schedule_save_api_config())
        self.model_combo.currentIndexChanged.connect(lambda *_: self._save_api_config(show_toast=False))
        self.prompt_edit.textChanged.connect(lambda *_: self._schedule_save_api_config())
        self.custom_base_url_edit.textChanged.connect(lambda *_: self._schedule_save_api_config())

        self.translate_btn.clicked.connect(self._start_translation)
        self.retranslate_btn.clicked.connect(self._retranslate)
        self.save_primary_btn.clicked.connect(self._export_srt)
        self.pause_btn.clicked.connect(self._toggle_pause_translation)
        self.stop_btn.clicked.connect(self._stop_translation)
        self.search_edit.textChanged.connect(self._filter_table)
        self.table.cellChanged.connect(self._on_table_cell_changed)
        self.only_missing.toggled.connect(lambda: self._filter_table(self.search_edit.text()))
        self.export_srt_button.clicked.connect(self._export_srt)
        self.export_bilingual_srt_button.clicked.connect(self._export_bilingual_srt)
        self.send_to_tts_button.clicked.connect(self._send_to_omnivoice)

        self.progress_signal.connect(self._update_progress)
        self.finished_signal.connect(self._on_translation_finished)
        self._fetch_models_done_signal.connect(self._on_fetch_models_done)

    def _toggle_api_card(self):
        is_vis = not self.api_config_card.isVisible()
        self.api_config_card.setVisible(is_vis)
        if is_vis:
            self._on_provider_changed(self.provider_combo.currentIndex())

    def _on_engine_changed(self, index: int):
        if index == 1:
            self.api_config_card.setVisible(True)
        self._on_provider_changed(self.provider_combo.currentIndex())

    def _detect_provider_from_key(self, key: str) -> str | None:
        key = key.strip()
        if not key or len(key) < 6:
            return None

        if (key.startswith("AIzaSy") or key.startswith("AQ.") or key.startswith("AQ-") or key.startswith("projects/")) and len(key) >= 15:
            return "Google Gemini"
        elif (key.startswith("sk-ant-api03-") or key.startswith("sk-ant-admin-") or key.startswith("sk-ant-")) and len(key) >= 12:
            return "Anthropic Claude"
        elif (key.startswith("sk-proj-") or key.startswith("sk-admin-") or key.startswith("sk-svcacct-") or key.startswith("sess-")) and len(key) >= 12:
            return "OpenAI"
        elif key.startswith("sk-or-v1-") or key.startswith("gsk_") or (key.startswith("sk-") and len(key) >= 15):
            return "OpenAI"
        elif key.startswith("deepseek") or key.startswith("ds-"):
            return "DeepSeek AI"
        elif any(loc in key.lower() for loc in ["localhost", "127.0.0.1", "http://", "https://", "ollama"]):
            return "Ollama"

        if len(key) >= 10:
            provider_keys = list(PROVIDERS_INFO.keys())
            curr_idx = self.provider_combo.currentIndex()
            if 0 <= curr_idx < len(provider_keys):
                return provider_keys[curr_idx]

        return "Google Gemini"

    def _provider_name(self) -> str:
        keys = list(PROVIDERS_INFO)
        index = self.provider_combo.currentIndex()
        return keys[index] if 0 <= index < len(keys) else ""

    def _remember_model(self):
        """Ghi nhớ mô hình đang chọn trước khi danh sách bị nạp lại."""
        name = self.model_combo.currentText().strip()
        if name and self._model_provider:
            self._chosen_models[self._model_provider] = name

    def _wanted_model(self) -> str:
        return self._pending_saved_model_name or self._chosen_models.get(self._provider_name(), "")

    def _start_async_fetch_models(self, provider_name: str, key: str, show_toast: bool = False):
        """Nạp danh sách mô hình bất đồng bộ trên luồng nền có gắn mã yêu cầu để chống ghi đè kết quả cũ."""
        self._remember_model()
        self._model_provider = provider_name
        api_base = self.custom_base_url_edit.text().strip()
        self._model_fetch_req_id += 1
        req_id = self._model_fetch_req_id
        self._pending_toast_provider = provider_name if show_toast else ""
        self.model_combo.clear()
        self.model_combo.setPlaceholderText("Đang kiểm tra khóa và nạp danh sách mô hình...")
        self.model_combo.setEnabled(False)

        def _fetch_worker():
            try:
                ok, models, msg = fetch_accessible_models(provider_name, key, api_base)
                try:
                    from shiboken6 import isValid
                    if not isValid(self):
                        return
                except Exception:
                    pass
                self._fetch_models_done_signal.emit(req_id, provider_name, ok, models, msg)
            except RuntimeError:
                pass
            except Exception as ex:
                try:
                    from shiboken6 import isValid
                    if not isValid(self):
                        return
                    self._fetch_models_done_signal.emit(req_id, provider_name, False, [], f"Lỗi kết nối: {ex}")
                except Exception:
                    pass

        threading.Thread(target=_fetch_worker, daemon=True).start()

    def _verify_and_load_api_key_with_toast(self):
        key = self.api_key_edit.text().strip()
        if not key:
            InfoBar.warning("Cảnh báo", "Vui lòng nhập khóa truy cập trước khi xác thực!", parent=self, duration=3000)
            self.model_combo.clear()
            self.model_combo.setPlaceholderText("Vui lòng nhập khóa truy cập...")
            self.model_combo.setEnabled(False)
            return

        detected = self._detect_provider_from_key(key)
        if not detected:
            InfoBar.error("Lỗi khóa truy cập", "Khóa truy cập không đúng định dạng nhận diện", parent=self, duration=3500)
            self.model_combo.clear()
            self.model_combo.setPlaceholderText("Khóa truy cập không đúng định dạng...")
            self.model_combo.setEnabled(False)
            return

        provider_keys = list(PROVIDERS_INFO.keys())
        if detected in provider_keys:
            idx = provider_keys.index(detected)
            self._is_updating_provider = True
            self.provider_combo.setCurrentIndex(idx)
            self._is_updating_provider = False

        self._save_api_config()
        self._start_async_fetch_models(detected, key, show_toast=True)

    def _on_provider_changed(self, index: int):
        if self._is_updating_provider:
            return

        provider_keys = list(PROVIDERS_INFO.keys())
        if 0 <= index < len(provider_keys):
            p_key = provider_keys[index]
            info = PROVIDERS_INFO[p_key]
            self._remember_model()
            if self._model_provider and self._model_provider != p_key and not self._is_loading_config:
                self._pending_saved_model_name = ""
            self._model_provider = p_key
            self._is_updating_provider = True
            self._model_fetch_req_id += 1  # Bỏ kết quả của nhà cung cấp trước còn đang về
            self.model_combo.clear()
            is_custom_ep = (p_key == "Custom Endpoint")
            if hasattr(self, "custom_base_url_label"):
                self.custom_base_url_label.setVisible(is_custom_ep)
            if hasattr(self, "custom_base_url_edit"):
                self.custom_base_url_edit.setVisible(is_custom_ep)

            if info.get("is_gguf"):
                from src.ai_engines.translator import get_available_gguf_models
                self.api_key_label.setVisible(False)
                self.key_box_widget.setVisible(False)
                self.model_combo.setEnabled(True)
                ggufs = get_available_gguf_models()
                if ggufs:
                    self.model_combo.addItems([p.name for p in ggufs])
                else:
                    self.model_combo.addItem("Tự động tải Qwen2.5 GGUF khi bắt đầu Dịch")
                self._select_wanted_model()
            elif p_key == "Ollama":
                self.api_key_label.setVisible(False)
                self.key_box_widget.setVisible(False)
                self._start_async_fetch_models(p_key, "")
            elif info.get("is_local"):
                self.api_key_label.setVisible(False)
                self.key_box_widget.setVisible(False)
                self.model_combo.setEnabled(True)
                self.model_combo.addItems(info["models"])
                self._select_wanted_model()
            else:
                self.api_key_label.setVisible(True)
                self.key_box_widget.setVisible(True)
                self.api_key_edit.setPlaceholderText("Nhập khóa truy cập")
                key = self.api_key_edit.text().strip()
                detected = self._detect_provider_from_key(key)
                if key and (detected == p_key or p_key == "Custom Endpoint"):
                    self._start_async_fetch_models(p_key, key, show_toast=False)
                else:
                    self.model_combo.setPlaceholderText("Vui lòng nhập khóa truy cập hợp lệ...")
                    self.model_combo.setEnabled(False)

            self._is_updating_provider = False
            self._save_api_config()

    def _select_wanted_model(self):
        index = self.model_combo.findText(self._wanted_model())
        self.model_combo.setCurrentIndex(max(0, index))

    @Slot(int, str, bool, list, str)
    def _on_fetch_models_done(self, req_id: int, provider_name: str, ok: bool, models: list, msg: str):
        if req_id != self._model_fetch_req_id:
            return
        provider_keys = list(PROVIDERS_INFO.keys())
        curr_idx = self.provider_combo.currentIndex()
        curr_provider = provider_keys[curr_idx] if 0 <= curr_idx < len(provider_keys) else ""
        if curr_provider and provider_name and curr_provider != provider_name:
            return

        toast_provider = getattr(self, "_pending_toast_provider", "")
        self._pending_toast_provider = ""
        self.model_combo.clear()
        if ok and models:
            self.api_key_verified = True
            self.model_combo.setEnabled(True)
            self.model_combo.blockSignals(True)
            self.model_combo.addItems(models)
            wanted = self._wanted_model()
            self._select_wanted_model()
            if wanted and wanted not in models:
                InfoBar.warning("Mô hình đã chọn không còn", f"{wanted} không có trong danh sách của {provider_name}. "
                                f"Đã chuyển sang {models[0]}.", parent=self, duration=6000)
            self._model_provider = provider_name
            self._pending_saved_model_name = ""
            self.model_combo.blockSignals(False)
            self._save_api_config(show_toast=False)
            if toast_provider:
                InfoBar.success(
                    "Xác thực thành công",
                    f"Đã kết nối {toast_provider}! Nạp thành công {len(models)} mô hình.",
                    parent=self,
                    duration=3500,
                )
        else:
            self.api_key_verified = False
            self.model_combo.setPlaceholderText(msg)
            # Lỗi mạng nhất thời không được làm mất mô hình đã chọn
            wanted = self._wanted_model()
            if wanted:
                self.model_combo.addItem(wanted)
                self.model_combo.setCurrentIndex(0)
            self.model_combo.setEnabled(bool(wanted))
            if toast_provider:
                InfoBar.error("Xác thực thất bại", msg, parent=self, duration=4000)
        self._save_api_config()

    def _on_api_key_typed(self, key_text: str):
        if hasattr(self, '_debounce_timer') and self._debounce_timer is not None:
            self._debounce_timer.stop()

        if getattr(self, "_is_loading_config", False):
            return
        self.api_key_verified = False
        provider_keys = list(PROVIDERS_INFO.keys())
        curr_idx = self.provider_combo.currentIndex()
        curr_p_key = ""
        if 0 <= curr_idx < len(provider_keys):
            curr_p_key = provider_keys[curr_idx]
            if PROVIDERS_INFO.get(curr_p_key, {}).get("is_local"):
                return

        key = key_text.strip()
        if curr_p_key == "Custom Endpoint":
            return
        detected_provider = self._detect_provider_from_key(key)

        if not detected_provider:
            self.model_combo.clear()
            self.model_combo.setPlaceholderText("Khóa truy cập không đúng định dạng...")
            self.model_combo.setEnabled(False)
            return

        provider_keys = list(PROVIDERS_INFO.keys())
        if detected_provider in provider_keys:
            idx = provider_keys.index(detected_provider)
            if self.provider_combo.currentIndex() != idx:
                self.provider_combo.setCurrentIndex(idx)
            else:
                self._pending_debounce_fetch = (detected_provider, key)
                if getattr(self, "_debounce_timer", None) is None:
                    self._debounce_timer = QTimer(self)
                    self._debounce_timer.setSingleShot(True)
                    self._debounce_timer.timeout.connect(
                        lambda: self._start_async_fetch_models(*self._pending_debounce_fetch, show_toast=False)
                        if getattr(self, "_pending_debounce_fetch", None) else None
                    )
                self._debounce_timer.start(500)

    def _open_single_file(self):
        filepath, _ = FolderMemoryDialog.getOpenFileName(
            self,
            "Chọn tệp phụ đề",
            filter_str="Tệp Phụ đề (*.srt *.vtt *.ass);;Tất cả tệp (*)",
            category="subtitle"
        )
        if filepath:
            self.load_subtitle_file(filepath)

    def load_subtitle_file(self, filepath: str, video_path: str | None = None):
        """Nạp trực tiếp tệp phụ đề từ đường dẫn"""
        if self._is_translating:
            InfoBar.warning("Đang dịch", "Hãy dừng dịch trước khi mở tệp khác.", parent=self)
            return
        if not filepath or not os.path.exists(filepath):
            return
        try:
            content = SubtitleTranslator._read_text_with_fallback(Path(filepath))
            blocks = parse_srt(content)
            if not blocks:
                InfoBar.warning(
                    "Không thể nạp phụ đề",
                    f"Không tìm thấy câu phụ đề có mốc thời gian trong {os.path.basename(filepath)}. "
                    "Hãy kiểm tra nội dung và định dạng tệp.",
                    parent=self,
                    duration=5000,
                )
                return

            if self.has_unsaved_changes() and not workflow.ask(
                    self, "Mở tệp khác?", "Bản dịch đang mở chưa lưu ra tệp. Bản nháp được giữ lại, "
                    "mở đúng phụ đề này là dịch tiếp.", "Mở tệp khác"):
                return
            self.save_draft()
            self._unsaved = False
            restored = translation_draft.restore(blocks)
            self._unsaved = bool(restored)
            self.subtitle_blocks = blocks
            self.current_srt_path = filepath
            self.current_video_path = video_path if video_path and os.path.isfile(video_path) else None
            caption = Path(filepath).name
            if self.current_video_path:
                caption += f"  ·  Video gốc: {Path(self.current_video_path).name}"
            self.source_label.setText(caption)
            self.source_label.setToolTip(str(filepath))
            self.search_edit.clear()
            self.only_missing.setChecked(False)
            self.keep_existing.setChecked(True)
            self._populate_table(self.subtitle_blocks)
            self.progress_bar.setValue(0)
            self.status_label.setText(f"Đã mở lại bản nháp có {restored} câu đã dịch." if restored else "Sẵn sàng.")
            InfoBar.success(
                "Đã nạp tệp phụ đề",
                f"Tệp {os.path.basename(filepath)} ({len(self.subtitle_blocks)} câu)",
                parent=self,
                duration=3500,
            )
        except Exception as e:
            InfoBar.error("Lỗi nạp phụ đề", str(e), parent=self, duration=3500)

    def _sync_api_button(self, *_):
        """Google Translate không cần khóa nên chỉ hiện nút cấu hình khi dùng mô hình AI."""
        self.btn_toggle_api.setVisible(self.engine_combo.currentIndex() == 1)

    def _sync_actions(self):
        idle = not self._is_translating
        for widget in (self.file_button, self.keep_existing, self.engine_combo, self.src_lang_combo,
                       self.tgt_lang_combo, self.btn_toggle_api, self.api_config_card):
            widget.setEnabled(idle)
        self.setAcceptDrops(idle)
        self.table.setEditTriggers(self._edit_triggers if idle else QAbstractItemView.NoEditTriggers)
        for button in (self.translate_btn, self.export_srt_button, self.export_bilingual_srt_button,
                       self.send_to_tts_button):
            button.setEnabled(idle and bool(self.subtitle_blocks))
            if button is not self.translate_btn:
                button.setVisible(idle and bool(self.subtitle_blocks))
        loaded = bool(self.subtitle_blocks)
        self.filter_row.setVisible(loaded)
        self.table.setVisible(loaded)
        self.empty_label.setVisible(not loaded)
        self._sync_next_step(sum(not self._has_translation(block) for block in self.subtitle_blocks))

    @staticmethod
    def _has_translation(block):
        return isinstance(block.translated_text, str) and bool(block.translated_text.strip())

    def _populate_table(self, blocks: list[SubtitleBlock]):
        self.table.blockSignals(True)
        self.table.setRowCount(len(blocks))
        for row, block in enumerate(blocks):
            item_idx = QTableWidgetItem(str(block.index))
            item_idx.setFlags(item_idx.flags() ^ Qt.ItemIsEditable)

            item_time = QTableWidgetItem(f"{block.start_time} --> {block.end_time}")
            item_time.setFlags(item_time.flags() ^ Qt.ItemIsEditable)

            item_orig = QTableWidgetItem(block.text)
            item_orig.setFlags(item_orig.flags() ^ Qt.ItemIsEditable)

            item_trans = QTableWidgetItem(block.translated_text if block.translated_text else "")

            self.table.setItem(row, 0, item_idx)
            self.table.setItem(row, 1, item_time)
            self.table.setItem(row, 2, item_orig)
            self.table.setItem(row, 3, item_trans)
        self.table.blockSignals(False)
        
        self._sync_actions()
        self._filter_table(self.search_edit.text())

    def _filter_table(self, query: str):
        query = query.casefold().strip()
        only_missing = self.only_missing.isChecked()
        visible = missing = 0
        for row, block in enumerate(self.subtitle_blocks):
            blank = not self._has_translation(block)
            missing += blank
            match = not query or query in block.text.casefold() or (
                not blank and query in block.translated_text.casefold())
            show = match and (blank or not only_missing)
            if self.table.isRowHidden(row) == show:
                self.table.setRowHidden(row, not show)
            visible += show
        self.result_count.setText(f"Hiện {visible}/{len(self.subtitle_blocks)} · Còn {missing} câu trống")
        self._sync_next_step(missing)

    def _sync_next_step(self, missing):
        """Còn câu trống thì nút chính là dịch. Dịch đủ rồi thì nút chính là lưu."""
        idle = not self._is_translating
        done = idle and bool(self.subtitle_blocks) and not missing
        self.translate_btn.setVisible(not done)
        self.export_srt_button.setVisible(idle and bool(self.subtitle_blocks) and not done)
        self.retranslate_btn.setVisible(done)
        self.save_primary_btn.setVisible(done)

    def is_busy(self):
        return self._is_translating

    def has_unsaved_changes(self):
        return self._unsaved and any(self._has_translation(block) for block in self.subtitle_blocks)

    def save_draft(self):
        self._draft_timer.stop()
        if self.has_unsaved_changes():
            translation_draft.save(self.subtitle_blocks)

    def _schedule_draft(self):
        # Không khởi động lại khi đang đếm, nếu không lúc dịch liên tục sẽ chẳng bao giờ ghi
        if not self._draft_timer.isActive():
            self._draft_timer.start()

    def _retranslate(self):
        if workflow.ask(self, "Dịch lại toàn bộ?", "Mọi câu đã dịch, kể cả câu sửa tay, sẽ được thay bằng bản mới.",
                        "Dịch lại"):
            self.keep_existing.setChecked(False)
            self._start_translation()

    def _on_table_cell_changed(self, row: int, column: int):
        if column == 3 and 0 <= row < len(self.subtitle_blocks):
            new_text = self.table.item(row, 3).text()
            self.subtitle_blocks[row].translated_text = new_text if new_text.strip() else ""
            self._unsaved = True
            self._schedule_draft()
            self._filter_table(self.search_edit.text())

    def _start_translation(self):
        if self._is_translating:
            return

        if not self.subtitle_blocks:
            InfoBar.warning("Cảnh báo", "Vui lòng mở tệp phụ đề trước khi dịch!", parent=self, duration=3000)
            return

        keep = self.keep_existing.isChecked()
        pending = [b for b in self.subtitle_blocks if not keep or not self._has_translation(b)]
        if not pending:
            InfoBar.info("Không còn câu trống", "Bỏ chọn “Giữ bản dịch đã có” để dịch lại toàn bộ.", parent=self)
            return

        src_selected = self.src_lang_combo.currentText()
        tgt_selected = self.tgt_lang_combo.currentText()

        source_lang = LANG_MAP_SOURCE.get(src_selected, "auto")
        target_lang = LANG_MAP_TARGET.get(tgt_selected, "vi")

        engine_idx = self.engine_combo.currentIndex()
        engine_type = "llm" if engine_idx == 1 else "google"

        provider_keys = list(PROVIDERS_INFO.keys())
        p_key = provider_keys[self.provider_combo.currentIndex()] if 0 <= self.provider_combo.currentIndex() < len(provider_keys) else "Google Gemini"
        p_info = PROVIDERS_INFO.get(p_key, {})
        is_local = p_info.get("is_local", False)

        model_name = self.model_combo.currentText().strip() or self._wanted_model()
        if engine_type == "llm":
            if p_key in ("MarianMT", "Local NMT GPU Ngoại tuyến"):
                engine_type = "local_nmt"
            elif p_key == "GGUF Model":
                engine_type = "gguf"
                from src.ai_engines.translator import get_available_gguf_models
                ggufs = get_available_gguf_models()
                selected_model_name = self.model_combo.currentText().strip()
                matched = [p for p in ggufs if p.name == selected_model_name]
                if matched:
                    model_name = str(matched[0])
                elif ggufs:
                    model_name = str(ggufs[0])
                else:
                    model_name = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

        api_key = self.api_key_edit.text().strip()
        if p_key == "Custom Endpoint" and self.custom_base_url_edit.text().strip():
            api_base = self.custom_base_url_edit.text().strip()
        else:
            api_base = p_info.get("base_url", "https://api.openai.com/v1")
        custom_prompt = self.prompt_edit.text().strip()

        if engine_type == "llm" and not is_local and not api_key:
            InfoBar.warning("Cần khóa API", "Vui lòng nhập API Key để dùng mô hình AI Online!", parent=self, duration=3500)
            self.api_config_card.setVisible(True)
            return

        if engine_type == "llm" and not model_name:
            InfoBar.warning("Chưa chọn mô hình", self.model_combo.placeholderText() or "Hãy chọn mô hình dịch.",
                            parent=self, duration=4000)
            self.api_config_card.setVisible(True)
            return

        self._is_translating = True
        self._is_paused = False
        self._is_stopped = False
        self._sync_actions()
        self.status_label.setText(f"Đang dịch {len(pending)} câu…")
        self.pause_btn.setVisible(True)
        self.pause_btn.setText("Tạm dừng")
        self.pause_btn.setIcon(FluentIcon.PAUSE)
        self.stop_btn.setVisible(True)
        self.progress_bar.setValue(0)

        def _cancel_check():
            if self._is_stopped:
                return True
            if self._is_paused:
                return "paused"
            return False

        def _worker():
            try:
                translator = SubtitleTranslator(
                    engine=engine_type,
                    api_key=api_key if engine_type == "llm" else None,
                    api_base=api_base if engine_type == "llm" else None,
                    model=model_name,
                )

                if engine_type in ("llm", "gguf") and custom_prompt and hasattr(translator.translator, 'custom_prompt'):
                    translator.translator.custom_prompt = custom_prompt + "\nRespond ONLY with a JSON array of translated strings matching the input array order."

                def _safe_prog(p, m):
                    try:
                        self.progress_signal.emit(p, m)
                    except RuntimeError:
                        pass

                translator.translator.translate_blocks(
                    pending,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    progress_callback=_safe_prog,
                    cancel_callback=_cancel_check,
                )
                try:
                    if self._is_stopped:
                        self.finished_signal.emit(True, "Đã dừng dịch thuật theo yêu cầu!")
                    else:
                        self.finished_signal.emit(True, "Dịch thành công tất cả phụ đề!")
                except RuntimeError:
                    pass
            except Exception as e:
                try:
                    self.finished_signal.emit(False, str(e))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _update_table_live(self):
        """Cập nhật trực tiếp nội dung văn bản dịch lên bảng phụ đề trong khi đang dịch."""
        if not self.subtitle_blocks:
            return
        row_count = self.table.rowCount()
        if row_count != len(self.subtitle_blocks):
            self._populate_table(self.subtitle_blocks)
            return

        self.table.blockSignals(True)
        for row, b in enumerate(self.subtitle_blocks):
            text = b.translated_text if self._has_translation(b) else ""
            item = self.table.item(row, 3)
            if item and item.text() != text:
                item.setText(text)
        self.table.blockSignals(False)
        self._filter_table(self.search_edit.text())

    def _toggle_pause_translation(self):
        if not self._is_translating or self._is_stopped:
            return
        self._is_paused = not self._is_paused
        if self._is_paused:
            self.pause_btn.setText("Tiếp tục")
            self.pause_btn.setIcon(FluentIcon.PLAY)
            self.status_label.setText("Đã tạm dừng dịch thuật.")
        else:
            self.pause_btn.setText("Tạm dừng")
            self.pause_btn.setIcon(FluentIcon.PAUSE)
            self.status_label.setText("Đang tiếp tục dịch...")

    def _stop_translation(self):
        if not self._is_translating:
            return
        self._is_stopped = True
        self._is_paused = False
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Đang dừng dịch thuật...")

    @Slot(float, str)
    def _update_progress(self, val: float, msg: str):
        if not self._is_translating or self._is_stopped or self._is_paused:
            return
        self.progress_bar.setValue(min(99, int(val * 100)))
        self.status_label.setText(msg)
        self._unsaved = True
        self._schedule_draft()
        self._update_table_live()

    @Slot(bool, str)
    def _on_translation_finished(self, success: bool, message: str):
        stopped = self._is_stopped
        self._is_translating = self._is_paused = self._is_stopped = False
        self._unsaved = True
        self.save_draft()
        self._sync_actions()
        self._update_table_live()
        for button in (self.pause_btn, self.stop_btn):
            button.setEnabled(True)
            button.setVisible(False)

        if stopped:
            self.status_label.setText("Đã dừng dịch.")
        elif success:
            self.progress_bar.setValue(100)
            self.status_label.setText("Đã dịch xong. Lưu bản dịch hoặc chuyển sang lồng tiếng.")
            self.keep_existing.setChecked(True)
        else:
            done = sum(self._has_translation(b) for b in self.subtitle_blocks)
            self.status_label.setText(f"Dừng vì lỗi. {done}/{len(self.subtitle_blocks)} câu đã dịch được giữ lại, bấm Bắt đầu dịch để dịch tiếp."
                                      if done else "Lỗi khi dịch.")
            InfoBar.error("Lỗi dịch thuật", message, parent=self, duration=6000)
        if stopped or not success:
            self.keep_existing.setChecked(True)

    def _export_srt(self):
        self._save_subtitles(bilingual=False)

    def _export_bilingual_srt(self):
        self._save_subtitles(bilingual=True)

    def _save_subtitles(self, bilingual: bool):
        if self._is_translating or not self.subtitle_blocks:
            return
        source = self.current_srt_path or self.current_video_path
        suffix = "bilingual" if bilingual else "translated"
        filename = f"{Path(source).stem}_{suffix}.srt" if source else f"{suffix}.srt"
        filepath, _ = FolderMemoryDialog.getSaveFileName(
            self, "Lưu phụ đề song ngữ" if bilingual else "Lưu phụ đề dịch",
            default_filename=filename, filter_str="Phụ đề (*.srt)", category="subtitle"
        )
        if not filepath:
            return
        try:
            content = (blocks_to_bilingual_srt(self.subtitle_blocks) if bilingual
                       else blocks_to_srt(self.subtitle_blocks, use_translated=True))
            data = content.encode("utf-8")
            output = QSaveFile(str(filepath))
            if not output.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(output.errorString())
            if output.write(data) != len(data) or not output.commit():
                raise OSError(output.errorString())
            self._unsaved = False
            self._draft_timer.stop()
            translation_draft.discard(self.subtitle_blocks)
            self.status_label.setText(f"Đã lưu {Path(filepath).name}.")
            missing = sum(not self._has_translation(b) for b in self.subtitle_blocks)
            if missing:
                InfoBar.warning("Đã lưu, còn câu chưa dịch", f"{missing} câu trống được giữ nguyên lời gốc trong tệp.",
                                parent=self, duration=5000)
            else:
                InfoBar.success("Đã lưu", Path(filepath).name, parent=self, duration=3000)
        except Exception as exc:
            InfoBar.error("Lỗi lưu tệp", str(exc), parent=self, duration=3500)

    def _send_to_omnivoice(self):
        if self._is_translating:
            return
        if not self.subtitle_blocks:
            InfoBar.warning("Cảnh báo", "Chưa có dữ liệu phụ đề để chuyển sang lồng tiếng!", parent=self, duration=2500)
            return
        missing = sum(not self._has_translation(b) for b in self.subtitle_blocks)
        if 0 < missing < len(self.subtitle_blocks) and not workflow.ask(
                self, "Còn câu chưa dịch", f"{missing} câu trống sẽ được đọc bằng lời gốc.", "Vẫn chuyển"):
            return
        win = self.window()
        if hasattr(win, "open_in_omnivoice"):
            win.open_in_omnivoice(
                srt_path=self.current_srt_path,
                video_path=self.current_video_path,
                blocks=self.subtitle_blocks,
            )

    def _schedule_save_api_config(self):
        """Giãn nhịp lưu cấu hình API để tránh mã hóa và ghi đĩa liên tục khi đang gõ."""
        if getattr(self, "_is_loading_config", False):
            return
        if not hasattr(self, "_save_cfg_timer") or self._save_cfg_timer is None:
            self._save_cfg_timer = QTimer(self)
            self._save_cfg_timer.setSingleShot(True)
            self._save_cfg_timer.timeout.connect(lambda: self._save_api_config(show_toast=False))
        self._save_cfg_timer.start(500)

    def closeEvent(self, event):
        self.save_draft()
        self._is_stopped = True
        self._is_paused = False
        super().closeEvent(event)

    def _save_api_config(self, show_toast=False):
        if getattr(self, "_is_loading_config", False):
            return
        try:
            CONFIG_API_FILE.parent.mkdir(parents=True, exist_ok=True)
            engine_idx = self.engine_combo.currentIndex()
            provider_idx = self.provider_combo.currentIndex()
            provider_keys = list(PROVIDERS_INFO.keys())
            provider_name = provider_keys[provider_idx] if 0 <= provider_idx < len(provider_keys) else ""

            if engine_idx == 0:
                engine_type = "google"
            elif provider_name == "GGUF Model":
                engine_type = "gguf"
            elif provider_name == "MarianMT":
                engine_type = "marian"
            else:
                engine_type = "llm"

            model_name = self.model_combo.currentText().strip() or self._wanted_model()
            src_label = self.src_lang_combo.currentText().strip()
            tgt_label = self.tgt_lang_combo.currentText().strip()
            if provider_name == "Custom Endpoint" and self.custom_base_url_edit.text().strip():
                base_url = self.custom_base_url_edit.text().strip()
            else:
                base_url = PROVIDERS_INFO.get(provider_name, {}).get("base_url", "")
            data = {
                "src_lang_index": self.src_lang_combo.currentIndex(),
                "tgt_lang_index": self.tgt_lang_combo.currentIndex(),
                "src_lang": LANG_MAP_SOURCE.get(src_label, "auto"),
                "tgt_lang": LANG_MAP_TARGET.get(tgt_label, "vi"),
                "src_lang_label": src_label,
                "tgt_lang_label": tgt_label,
                "engine_index": engine_idx,
                "provider_index": provider_idx,
                "engine_type": engine_type,
                "provider_name": provider_name,
                "base_url": base_url,
                "api_key": _encrypt_secret(self.api_key_edit.text().strip()),
                "api_key_verified": bool(getattr(self, "api_key_verified", False)),
                "model_name": model_name,
                "custom_prompt": self.prompt_edit.text().strip(),
            }
            write_json(CONFIG_API_FILE, data)

            if show_toast:
                engine_label = f"Mô hình GGUF cục bộ ({model_name})" if engine_type == "gguf" else (
                    "Mô hình MarianMT cục bộ" if engine_type == "marian" else (
                        f"Mô hình AI ({provider_name} - {model_name})" if engine_type == "llm" else "Google Translate"
                    )
                )
                InfoBar.success(
                    "Đã lưu cài đặt dịch",
                    f"Mô hình dịch: {engine_label}. Tab Tự Động đã được đồng bộ!",
                    parent=self,
                    duration=3500
                )
        except Exception as e:
            if show_toast:
                InfoBar.error("Lỗi", f"Không thể lưu cài đặt dịch: {e}", parent=self, duration=3000)

    def _load_saved_api_config(self):
        if CONFIG_API_FILE.exists():
            self._is_loading_config = True
            try:
                data = load_translation_api_config()
                if "src_lang_index" in data and 0 <= data["src_lang_index"] < self.src_lang_combo.count():
                    self.src_lang_combo.setCurrentIndex(data["src_lang_index"])
                if "tgt_lang_index" in data and 0 <= data["tgt_lang_index"] < self.tgt_lang_combo.count():
                    self.tgt_lang_combo.setCurrentIndex(data["tgt_lang_index"])
                if "engine_index" in data and 0 <= data["engine_index"] < self.engine_combo.count():
                    self.engine_combo.setCurrentIndex(data["engine_index"])
                if "provider_index" in data and 0 <= data["provider_index"] < self.provider_combo.count():
                    self.provider_combo.setCurrentIndex(data["provider_index"])
                if "api_key" in data and data["api_key"]:
                    self.api_key_edit.setText(data["api_key"])
                    self._on_api_key_typed(data["api_key"])
                self.api_key_verified = bool(data.get("api_key_verified", False))
                saved_model = str(data.get("model_name", "") or "").strip()
                self._pending_saved_model_name = saved_model
                self._chosen_models[self._provider_name()] = saved_model
                if "custom_prompt" in data and data["custom_prompt"]:
                    self.prompt_edit.setText(data["custom_prompt"])
                if "base_url" in data and data["base_url"]:
                    self.custom_base_url_edit.setText(str(data["base_url"]))
                provider_keys = list(PROVIDERS_INFO.keys())
                p_idx = self.provider_combo.currentIndex()
                p_name = provider_keys[p_idx] if 0 <= p_idx < len(provider_keys) else ""
                self.custom_base_url_label.setVisible(p_name == "Custom Endpoint")
                self.custom_base_url_edit.setVisible(p_name == "Custom Endpoint")
                self._on_provider_changed(self.provider_combo.currentIndex())
                if saved_model:
                    idx = self.model_combo.findText(saved_model)
                    if idx < 0:
                        self.model_combo.blockSignals(True)
                        self.model_combo.addItem(saved_model)
                        self.model_combo.setCurrentText(saved_model)
                        self.model_combo.blockSignals(False)
                    else:
                        self.model_combo.blockSignals(True)
                        self.model_combo.setCurrentIndex(idx)
                        self.model_combo.blockSignals(False)
            except Exception:
                pass
            finally:
                self._is_loading_config = False

    def retranslateUi(self):
        self.file_button.setText("Chọn tệp phụ đề")
        self.btn_toggle_api.setText("Cấu hình AI")
        self.translate_btn.setText("Bắt đầu dịch")
        self.btn_verify_key.setText("Kiểm tra khóa")
        self.btn_save_config.setText("Lưu cài đặt")
        self.export_srt_button.setText("Lưu bản dịch")
        self.export_bilingual_srt_button.setText("Lưu song ngữ")
        self.send_to_tts_button.setText("Lồng tiếng")
