import os
import json
from pathlib import Path
from PySide6 import QtWidgets, QtCore
from qfluentwidgets import (FluentWindow, PushButton, Slider, ProgressBar, PlainTextEdit,
                          setTheme, Theme, FluentIcon, CardWidget, SettingCardGroup,
                          ComboBoxSettingCard, SwitchSettingCard, RangeSettingCard,
                          PushSettingCard, PrimaryPushSettingCard, OptionsSettingCard,
                          FolderListSettingCard, HyperlinkCard, ColorSettingCard, 
                          CustomColorSettingCard, SettingCard, ComboBox, SwitchButton, 
                          BodyLabel, SubtitleLabel, CaptionLabel, TransparentToolButton)
from PySide6.QtCore import Qt
from src.core.config import config, tr, HARDWARD_ACCELERATION_OPTION
from src.core.tools.constant import InpaintMode, SubtitleDetectMode


def get_idx(val, options):
    try:
        return list(options).index(val)
    except Exception:
        return 0


def _set_combo_index_silent(combo: ComboBox, idx: int):
    """Đặt chỉ mục hộp chọn mà không kích hoạt lại tín hiệu vòng lặp."""
    combo.blockSignals(True)
    combo.setCurrentIndex(idx)
    combo.blockSignals(False)


class SettingInterface(QtWidgets.QVBoxLayout):

    def __init__(self, parent=None):
        super().__init__()
        self._applying_preset = False
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(12)
            
        def create_label(text):
            label = BodyLabel(text, parent)
            label.setMinimumHeight(26)
            label.setWordWrap(True)
            return label

        # ==========================================
        # Khối 1: Cấu hình Trí tuệ Nhân tạo
        # ==========================================
        ai_card = CardWidget(parent)
        ai_layout = QtWidgets.QVBoxLayout(ai_card)
        ai_layout.setContentsMargins(16, 16, 16, 16)
        ai_layout.setSpacing(12)
        
        ai_title = SubtitleLabel("Cấu hình Trí tuệ Nhân tạo", parent)
        ai_layout.addWidget(ai_title)
        
        ai_form = QtWidgets.QFormLayout()
        ai_form.setContentsMargins(0, 0, 0, 0)
        ai_form.setSpacing(12)
        ai_layout.addLayout(ai_form)

        # Bộ cấu hình mẫu nhanh
        self.preset_combo = ComboBox(parent)
        self.preset_combo.setMinimumHeight(34)
        self.preset_combo.addItems([
            "Tùy chỉnh",
            "Tự động chuẩn đẹp",
            "Phim người thật nền phức tạp",
            "Hoạt hình và truyện tranh",
            "Phụ đề viền dày hoặc bóng mờ",
        ])
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.currentIndexChanged.connect(self._apply_quality_preset)
        self.preset_combo.setToolTip("Áp dụng nhanh bộ thông số tối ưu cho từng loại video")
        ai_form.addRow(create_label("Bộ cấu hình mẫu:"), self.preset_combo)

        # Inpaint Mode
        self.inpaint_combo = ComboBox(parent)
        self.inpaint_combo.setMinimumHeight(34)
        inpaint_labels = list(tr['InpaintMode'].values())
        self.inpaint_combo.addItems([
            inpaint_labels[i] if i < len(inpaint_labels) else opt.value
            for i, opt in enumerate(config.inpaintMode.validator.options)
        ])
        self.inpaint_combo.setCurrentIndex(get_idx(config.inpaintMode.value, config.inpaintMode.validator.options))
        self.inpaint_combo.currentIndexChanged.connect(lambda idx: (config.set(config.inpaintMode, list(config.inpaintMode.validator.options)[idx]), self._mark_custom_preset()))
        config.inpaintMode.valueChanged.connect(lambda val: _set_combo_index_silent(self.inpaint_combo, get_idx(val, config.inpaintMode.validator.options)))
        self.inpaint_combo.setToolTip(tr["Setting"].get("InpaintModeTooltip", "Chọn mô hình xóa chữ trí tuệ nhân tạo"))
        ai_form.addRow(create_label("Mô hình xóa chữ:"), self.inpaint_combo)

        # Subtitle Detect Mode
        self.subtitle_detect_model_combo = ComboBox(parent)
        self.subtitle_detect_model_combo.setMinimumHeight(34)
        self.subtitle_detect_model_combo.addItems([list(tr['SubtitleDetectMode'].values())[i] for i,_ in enumerate(config.subtitleDetectMode.validator.options)])
        self.subtitle_detect_model_combo.setCurrentIndex(get_idx(config.subtitleDetectMode.value, config.subtitleDetectMode.validator.options))
        self.subtitle_detect_model_combo.currentIndexChanged.connect(lambda idx: config.set(config.subtitleDetectMode, list(config.subtitleDetectMode.validator.options)[idx]))
        config.subtitleDetectMode.valueChanged.connect(lambda val: _set_combo_index_silent(self.subtitle_detect_model_combo, get_idx(val, config.subtitleDetectMode.validator.options)))
        config.subtitleDetectMode.valueChanged.connect(self._sync_ocr_controls_state)
        ai_form.addRow(create_label("Mô hình quét chữ:"), self.subtitle_detect_model_combo)

        # OCR Language
        self.ocr_language_combo = ComboBox(parent)
        self.ocr_language_combo.setMinimumHeight(34)
        self.ocr_language_combo.addItems(["Tự động phát hiện", "Tiếng Việt", "Tiếng Anh", "Tiếng Trung", "Tiếng Nhật", "Tiếng Hàn"])
        self.ocr_language_combo.setCurrentIndex(get_idx(config.ocrLanguage.value, config.ocrLanguage.validator.options))
        self.ocr_language_combo.currentIndexChanged.connect(lambda idx: config.set(config.ocrLanguage, list(config.ocrLanguage.validator.options)[idx]))
        config.ocrLanguage.valueChanged.connect(lambda val: _set_combo_index_silent(self.ocr_language_combo, get_idx(val, config.ocrLanguage.validator.options)))
        ai_form.addRow(create_label("Ngôn ngữ chữ:"), self.ocr_language_combo)

        # OCR Speed
        self.ocr_mode_combo = ComboBox(parent)
        self.ocr_mode_combo.setMinimumHeight(34)
        self.ocr_mode_combo.addItems(["Tự động cân bằng", "Nhanh quét lướt", "Chính xác quét kỹ"])
        self.ocr_mode_combo.setCurrentIndex(get_idx(config.ocrMode.value, config.ocrMode.validator.options))
        self.ocr_mode_combo.currentIndexChanged.connect(lambda idx: (config.set(config.ocrMode, list(config.ocrMode.validator.options)[idx]), self._mark_custom_preset()))
        config.ocrMode.valueChanged.connect(lambda val: _set_combo_index_silent(self.ocr_mode_combo, get_idx(val, config.ocrMode.validator.options)))
        ai_form.addRow(create_label("Tốc độ quét chữ:"), self.ocr_mode_combo)
        self._sync_ocr_controls_state(config.subtitleDetectMode.value)

        # SAM 2
        self.sam2_switch = SwitchButton(parent)
        self.sam2_switch.setOnText("Bật")
        self.sam2_switch.setOffText("Tắt")
        self.sam2_switch.setChecked(config.sam2Refine.value)
        self.sam2_switch.checkedChanged.connect(lambda checked: config.set(config.sam2Refine, checked))
        config.sam2Refine.valueChanged.connect(lambda checked: self._set_switch_silent(self.sam2_switch, checked))
        self.sam2_switch.setToolTip("Sử dụng Segment Anything Model 2 để cắt mặt nạ ôm sát viền đối tượng, giảm vùng xóa thừa")
        ai_form.addRow(create_label("Tinh chỉnh bằng SAM 2:"), self.sam2_switch)

        self.addWidget(ai_card)

        # ==========================================
        # Khối 2: Tùy chỉnh Mặt nạ
        # ==========================================
        mask_card = CardWidget(parent)
        mask_layout = QtWidgets.QVBoxLayout(mask_card)
        mask_layout.setContentsMargins(16, 16, 16, 16)
        mask_layout.setSpacing(12)
        
        mask_title = SubtitleLabel("Tùy chỉnh Mặt nạ", parent)
        mask_layout.addWidget(mask_title)

        mask_form = QtWidgets.QFormLayout()
        mask_form.setContentsMargins(0, 0, 0, 0)
        mask_form.setSpacing(12)
        mask_layout.addLayout(mask_form)

        # Mask Type
        self.mask_type_combo = ComboBox(parent)
        self.mask_type_combo.setMinimumHeight(34)
        self.mask_type_combo.addItems(["Nét chữ", "Hộp chữ nhật", "Đa giác"])
        self.mask_type_combo.setCurrentIndex(get_idx(config.maskType.value, config.maskType.validator.options))
        self.mask_type_combo.currentIndexChanged.connect(lambda idx: (config.set(config.maskType, list(config.maskType.validator.options)[idx]), self._mark_custom_preset()))
        config.maskType.valueChanged.connect(lambda val: _set_combo_index_silent(self.mask_type_combo, get_idx(val, config.maskType.validator.options)))
        mask_form.addRow(create_label("Kiểu mặt nạ:"), self.mask_type_combo)

        # Auto Tighten
        self.auto_tighten_switch = SwitchButton(parent)
        self.auto_tighten_switch.setOnText("Bật")
        self.auto_tighten_switch.setOffText("Tắt")
        self.auto_tighten_switch.setChecked(config.autoTighten.value)
        self.auto_tighten_switch.checkedChanged.connect(lambda checked: config.set(config.autoTighten, checked))
        config.autoTighten.valueChanged.connect(lambda checked: self._set_switch_silent(self.auto_tighten_switch, checked))
        self.auto_tighten_switch.setToolTip("Tự động phân tích và co hẹp mặt nạ ôm khít chữ khi vẽ khung")
        mask_form.addRow(create_label("Tự động ôm khít:"), self.auto_tighten_switch)

        # Mask Dilation
        dilation_layout = QtWidgets.QHBoxLayout()
        self.dilation_slider = Slider(Qt.Horizontal, parent)
        self.dilation_slider.setRange(0, 50)
        self.dilation_slider.setValue(config.maskDilation.value)
        self.dilation_label = CaptionLabel(f"{config.maskDilation.value} điểm ảnh")
        self.dilation_label.setMinimumWidth(88)
        self.dilation_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.dilation_slider.valueChanged.connect(self._on_dilation_slider_changed)
        config.maskDilation.valueChanged.connect(self._on_config_dilation_changed)
        dilation_layout.addWidget(self.dilation_slider)
        dilation_layout.addWidget(self.dilation_label)
        mask_form.addRow(create_label("Giãn nở:"), dilation_layout)

        # Auto Mask Dilation
        self.auto_dilation_switch = SwitchButton(parent)
        self.auto_dilation_switch.setOnText("Bật")
        self.auto_dilation_switch.setOffText("Tắt")
        self.auto_dilation_switch.setChecked(config.autoMaskDilation.value)
        self.auto_dilation_switch.checkedChanged.connect(lambda checked: (config.set(config.autoMaskDilation, checked), self._mark_custom_preset()))
        self.auto_dilation_switch.checkedChanged.connect(self._sync_dilation_slider_state)
        config.autoMaskDilation.valueChanged.connect(lambda checked: self._set_switch_silent(self.auto_dilation_switch, checked))
        config.autoMaskDilation.valueChanged.connect(self._sync_dilation_slider_state)
        self.auto_dilation_switch.setToolTip("Tự động tính toán độ giãn nở mặt nạ dựa trên chiều cao của chữ hoặc biểu trưng")
        mask_form.addRow(create_label("Tự động giãn nở:"), self.auto_dilation_switch)
        self._sync_dilation_slider_state(config.autoMaskDilation.value)

        # Mask Feather
        feather_layout = QtWidgets.QHBoxLayout()
        self.feather_slider = Slider(Qt.Horizontal, parent)
        self.feather_slider.setRange(0, 30)
        self.feather_slider.setValue(config.maskFeather.value)
        self.feather_label = CaptionLabel(f"{config.maskFeather.value} điểm ảnh")
        self.feather_label.setMinimumWidth(88)
        self.feather_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.feather_slider.valueChanged.connect(lambda val: (self.feather_label.setText(f"{val} điểm ảnh"), config.set(config.maskFeather, val), self._mark_custom_preset()))
        config.maskFeather.valueChanged.connect(lambda val: (self._set_slider_silent(self.feather_slider, val), self.feather_label.setText(f"{val} điểm ảnh")))
        feather_layout.addWidget(self.feather_slider)
        feather_layout.addWidget(self.feather_label)
        mask_form.addRow(create_label("Làm mềm:"), feather_layout)

        # Mask Fade Padding
        fade_padding_layout = QtWidgets.QHBoxLayout()
        self.fade_padding_slider = Slider(Qt.Horizontal, parent)
        self.fade_padding_slider.setRange(0, 15)
        self.fade_padding_slider.setValue(config.maskFadePadding.value)
        self.fade_padding_label = CaptionLabel(f"{config.maskFadePadding.value} khung hình")
        self.fade_padding_label.setMinimumWidth(88)
        self.fade_padding_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.fade_padding_slider.valueChanged.connect(lambda val: (self.fade_padding_label.setText(f"{val} khung hình"), config.set(config.maskFadePadding, val), self._mark_custom_preset()))
        config.maskFadePadding.valueChanged.connect(lambda val: (self._set_slider_silent(self.fade_padding_slider, val), self.fade_padding_label.setText(f"{val} khung hình")))
        fade_padding_layout.addWidget(self.fade_padding_slider)
        fade_padding_layout.addWidget(self.fade_padding_label)
        mask_form.addRow(create_label("Bù trừ khung hình mờ:"), fade_padding_layout)

        self.addWidget(mask_card)

        # ==========================================
        # Khối 3: Công cụ và Tương tác
        # ==========================================
        tools_card = CardWidget(parent)
        tools_layout = QtWidgets.QVBoxLayout(tools_card)
        tools_layout.setContentsMargins(16, 16, 16, 16)
        tools_layout.setSpacing(12)
        tools_layout.addWidget(SubtitleLabel("Công cụ và Tương tác", parent))



        # Moving Subtitle Tracking
        self.moving_subtitle_card = PushButton("Bám đuổi phụ đề di chuyển", parent)
        self.moving_subtitle_card.setIcon(FluentIcon.RUN if hasattr(FluentIcon, 'RUN') else FluentIcon.VIDEO)
        self.moving_subtitle_card.setToolTip("Khoanh vùng chữ hoặc biểu trưng ở 1 khung hình rồi bấm để bám đuổi")
        tools_layout.addWidget(self.moving_subtitle_card)

        # Brush & Mask Tools
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.setSpacing(8)
        
        robot_icon = FluentIcon.ROBOT if hasattr(FluentIcon, 'ROBOT') else FluentIcon.SEARCH
        brush_icon = FluentIcon.BRUSH if hasattr(FluentIcon, 'BRUSH') else FluentIcon.EDIT
        red_icon = FluentIcon.VIEW if hasattr(FluentIcon, 'VIEW') else FluentIcon.SEARCH
        clear_icon = FluentIcon.DELETE if hasattr(FluentIcon, 'DELETE') else FluentIcon.CLOSE

        tool_btn_qss = """
            QToolButton {
                border-radius: 6px;
                padding: 4px;
                border: 1px solid transparent;
            }
            QToolButton:checked {
                background-color: rgba(0, 120, 212, 0.16);
                border: 1px solid rgba(0, 120, 212, 0.75);
            }
        """

        self.auto_detect_frame_btn = TransparentToolButton(robot_icon, parent)
        self.auto_detect_frame_btn.setToolTip("Quét nhận diện chữ trên khung hình hiện tại")
        
        self.brush_mode_btn = TransparentToolButton(brush_icon, parent)
        self.brush_mode_btn.setCheckable(True)
        self.brush_mode_btn.setStyleSheet(tool_btn_qss)
        self.brush_mode_btn.setToolTip("Chế độ: Khoanh hộp vùng xóa")
        
        self.red_mask_btn = TransparentToolButton(red_icon, parent)
        self.red_mask_btn.setCheckable(True)
        self.red_mask_btn.setStyleSheet(tool_btn_qss)
        self.red_mask_btn.setToolTip("Bật hoặc tắt xem lớp phủ đỏ vùng mặt nạ")
        
        self.clear_brush_btn = TransparentToolButton(clear_icon, parent)
        self.clear_brush_btn.setToolTip("Xóa toàn bộ nét cọ đã vẽ")

        btn_layout.addWidget(self.auto_detect_frame_btn)
        btn_layout.addWidget(self.brush_mode_btn)
        btn_layout.addWidget(self.red_mask_btn)
        btn_layout.addWidget(self.clear_brush_btn)
        btn_layout.addStretch()
        
        tools_layout.addLayout(btn_layout)

        self.tool_mode_status_label = CaptionLabel("Chế độ: Khoanh hộp vùng xóa", parent)
        self.tool_mode_status_label.setWordWrap(True)
        tools_layout.addWidget(self.tool_mode_status_label)

        self.addWidget(tools_card)

        # ==========================================
        # Khối 4: Cài đặt nâng cao
        # ==========================================
        self.open_advanced_card = PushSettingCard(
            text=tr["Setting"].get("OpenAdvancedSetting", "Mở Cài Đặt"),
            icon=FluentIcon.SETTING,
            title="Cài đặt nâng cao",
            content="Cấu hình chuyên sâu mô hình",
            parent=parent
        )
        if hasattr(self.open_advanced_card, 'titleLabel'):
            self.open_advanced_card.titleLabel.setWordWrap(True)
        if hasattr(self.open_advanced_card, 'contentLabel'):
            self.open_advanced_card.contentLabel.setWordWrap(True)
        self.open_advanced_card.clicked.connect(self._on_open_advanced_settings)
        self.addWidget(self.open_advanced_card)

        self.addStretch(1)

    @staticmethod
    def _set_switch_silent(switch: SwitchButton, checked: bool):
        switch.blockSignals(True)
        switch.setChecked(bool(checked))
        switch.blockSignals(False)

    @staticmethod
    def _set_slider_silent(slider: Slider, val: int):
        slider.blockSignals(True)
        slider.setValue(int(val))
        slider.blockSignals(False)

    def _mark_custom_preset(self):
        """Đặt lại hộp chọn bộ cấu hình mẫu về Tùy chỉnh khi người dùng tự thay đổi tham số."""
        if not getattr(self, '_applying_preset', False) and hasattr(self, 'preset_combo'):
            _set_combo_index_silent(self.preset_combo, 0)

    def _on_config_dilation_changed(self, val: int):
        """Đồng bộ thanh trượt và nhãn giãn nở khi cấu hình thay đổi từ mã nguồn."""
        self._set_slider_silent(self.dilation_slider, val)
        if not config.autoMaskDilation.value:
            self.dilation_label.setText(f"{val} điểm ảnh")

    def _apply_quality_preset(self, idx: int):
        """Áp dụng nhanh bộ thông số tối ưu theo kịch bản sử dụng."""
        presets = {
            1: {
                "inpaintMode": InpaintMode.SMART_AUTO,
                "maskType": "stroke",
                "autoMaskDilation": True,
                "temporalSmoothing": True,
                "sharpenInpaintedArea": True,
                "ocrMode": "auto",
            },
            2: {
                "inpaintMode": InpaintMode.PROPAINTER,
                "maskType": "stroke",
                "autoMaskDilation": True,
                "temporalSmoothing": True,
                "sharpenInpaintedArea": True,
                "ocrMode": "precise",
            },
            3: {
                "inpaintMode": InpaintMode.LAMA,
                "maskType": "stroke",
                "autoMaskDilation": True,
                "temporalSmoothing": False,
                "sharpenInpaintedArea": False,
                "ocrMode": "precise",
            },
            4: {
                "inpaintMode": InpaintMode.SMART_AUTO,
                "maskType": "stroke",
                "autoMaskDilation": False,
                "maskDilation": 14,
                "temporalSmoothing": True,
                "sharpenInpaintedArea": True,
                "ocrMode": "precise",
            },
        }
        spec = presets.get(int(idx))
        if not spec:
            return
        self._applying_preset = True
        try:
            if spec["inpaintMode"] in list(config.inpaintMode.validator.options):
                config.set(config.inpaintMode, spec["inpaintMode"])
            if spec["maskType"] in list(config.maskType.validator.options):
                config.set(config.maskType, spec["maskType"])
            config.set(config.autoMaskDilation, spec["autoMaskDilation"])
            if "maskDilation" in spec:
                config.set(config.maskDilation, spec["maskDilation"])
            config.set(config.temporalSmoothing, spec["temporalSmoothing"])
            config.set(config.sharpenInpaintedArea, spec["sharpenInpaintedArea"])
            if spec["ocrMode"] in list(config.ocrMode.validator.options):
                config.set(config.ocrMode, spec["ocrMode"])
        finally:
            self._applying_preset = False

    def _sync_ocr_controls_state(self, detect_mode):
        """Vô hiệu hóa tùy chọn ngôn ngữ và tốc độ quét chữ khi chọn chế độ không quét chữ."""
        mode_val = detect_mode.value if hasattr(detect_mode, 'value') else str(detect_mode)
        none_val = SubtitleDetectMode.NONE.value if hasattr(SubtitleDetectMode.NONE, 'value') else str(SubtitleDetectMode.NONE)
        ocr_enabled = (mode_val != none_val)
        if hasattr(self, 'ocr_language_combo'):
            self.ocr_language_combo.setEnabled(ocr_enabled)
        if hasattr(self, 'ocr_mode_combo'):
            self.ocr_mode_combo.setEnabled(ocr_enabled)

    def _on_dilation_slider_changed(self, val: int):
        """Cập nhật nhãn và giá trị độ giãn nở thủ công khi không dùng chế độ tự động."""
        if not config.autoMaskDilation.value:
            self.dilation_label.setText(f"{val} điểm ảnh")
        config.set(config.maskDilation, val)
        self._mark_custom_preset()

    def _sync_dilation_slider_state(self, is_auto: bool):
        """Tự động vô hiệu hóa thanh trượt giãn nở thủ công khi bật chế độ Tự động giãn nở."""
        auto_enabled = bool(is_auto)
        self.dilation_slider.setEnabled(not auto_enabled)
        if auto_enabled:
            self.dilation_label.setText("Tự động")
        else:
            self.dilation_label.setText(f"{self.dilation_slider.value()} điểm ảnh")



    def _on_open_advanced_settings(self):
        """Chuyển sang trang Cài Đặt Nâng Cao khi click vào thẻ cài đặt nâng cao"""
        w = self.parentWidget()
        while w and not hasattr(w, 'advancedSettingInterface'):
            w = w.parentWidget()
        if w and hasattr(w, 'advancedSettingInterface'):
            w.switchTo(w.advancedSettingInterface)



    def set_inpaint_mode_enabled(self, enabled):
        """Bật hoặc vô hiệu hóa hộp chọn chế độ phục hồi nền"""
        self.inpaint_combo.setEnabled(enabled)

    def reset_setting(self):
        """Đặt lại toàn bộ cài đặt về giá trị mặc định"""
        # Triển khai đặt lại cấu hình mặc định
        pass

    def update_gpu_info(self):
        """Cập nhật động thông tin GPU và hiệu năng đang chạy dựa trên cài đặt"""
        import torch
        
        # Nếu đang ở chế độ tự động tối ưu hóa hiệu năng
        is_auto = config.autoHardwareTuning.value
        
        if is_auto:
            if not torch.cuda.is_available():
                max_load_pp, max_load_sttn = 15, 20
                performance_tier = "Tự động - Chỉ dùng bộ xử lý"
            else:
                try:
                    device_idx = torch.cuda.current_device()
                    total_vram = torch.cuda.get_device_properties(device_idx).total_memory / (1024 ** 3)
                    if total_vram >= 16:
                        max_load_pp, max_load_sttn = 75, 100
                        performance_tier = "Tự động - Cao cấp"
                    elif total_vram >= 10:
                        max_load_pp, max_load_sttn = 55, 70
                        performance_tier = "Tự động - Trung cấp"
                    elif total_vram >= 6:
                        max_load_pp, max_load_sttn = 40, 50
                        performance_tier = "Tự động - Phổ thông"
                    else:
                        max_load_pp, max_load_sttn = 25, 30
                        performance_tier = "Tự động - Thấp"
                except Exception:
                    max_load_pp, max_load_sttn = 50, 50
                    performance_tier = "Tự động - Không xác định"
        else:
            # Nếu người dùng tắt tự động tối ưu hóa, lấy thông số thực tế của thanh trượt
            max_load_pp = config.propainterMaxLoadNum.value
            max_load_sttn = config.sttnMaxLoadNum.value
            performance_tier = "Thủ công"

        # Lấy thông tin thiết bị đồ họa
        gpu_title = "Thiết bị: Bộ xử lý trung tâm"
        if torch.cuda.is_available():
            try:
                device_idx = torch.cuda.current_device()
                gpu_name = torch.cuda.get_device_name(device_idx)
                total_vram = torch.cuda.get_device_properties(device_idx).total_memory / (1024 ** 3)
                gpu_title = f"Card đồ họa: {gpu_name} ({total_vram:.1f} GB bộ nhớ đồ họa)"
            except Exception:
                gpu_title = "Đã phát hiện card đồ họa CUDA"

        gpu_content = f"Chế độ: {performance_tier} | Cấu hình: ProPainter {max_load_pp} khung hình, STTN {max_load_sttn} khung hình."
        if hasattr(self, 'gpu_info_card'):
            self.gpu_info_card.setTitle(gpu_title)
            self.gpu_info_card.setContent(gpu_content)

        # Cảnh báo VRAM nếu chạy Tracking + ProPainter trên máy yếu
        is_moving_tracking = getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value
        inpaint_mode = getattr(config, 'inpaintMode', None) and config.inpaintMode.value
        mode_val = getattr(inpaint_mode, 'value', inpaint_mode)
        if torch.cuda.is_available() and is_moving_tracking and mode_val == "propainter":
            try:
                device_idx = torch.cuda.current_device()
                total_vram = torch.cuda.get_device_properties(device_idx).total_memory / (1024 ** 3)
                if total_vram < 6.0:
                    from qfluentwidgets import InfoBar, InfoBarPosition
                    InfoBar.warning(
                        title="Cảnh báo bộ nhớ đồ họa",
                        content="Bạn đang bật tính năng xóa phụ đề di chuyển cùng với ProPainter trong khi máy có dưới 6 GB bộ nhớ đồ họa. Vui lòng cân nhắc tắt tính năng hoặc giảm số khung xử lý tối đa.",
                        orient=QtCore.Qt.Horizontal,
                        isClosable=True,
                        position=InfoBarPosition.TOP,
                        duration=5000,
                        parent=self.parentWidget()
                    )
            except Exception:
                pass

    def retranslateUi(self):
        """Cập nhật lại văn bản hiển thị trên các SettingCard khi đổi ngôn ngữ nóng"""
        
        # Cập nhật combo inpaint mode (block signals để tránh kích hoạt thay đổi cấu hình)
        self.inpaint_combo.blockSignals(True)
        current_inpaint_idx = self.inpaint_combo.currentIndex()
        self.inpaint_combo.clear()
        inpaint_labels = list(tr['InpaintMode'].values())
        self.inpaint_combo.addItems([
            inpaint_labels[i] if i < len(inpaint_labels) else opt.value
            for i, opt in enumerate(config.inpaintMode.validator.options)
        ])
        self.inpaint_combo.setCurrentIndex(current_inpaint_idx)
        self.inpaint_combo.blockSignals(False)
        self.inpaint_combo.setToolTip(tr["Setting"].get("InpaintModeTooltip", "Chọn mô hình xóa phụ đề"))
        
        # Cập nhật combo subtitle detect mode
        self.subtitle_detect_model_combo.blockSignals(True)
        current_detect_idx = self.subtitle_detect_model_combo.currentIndex()
        self.subtitle_detect_model_combo.clear()
        self.subtitle_detect_model_combo.addItems([list(tr['SubtitleDetectMode'].values())[i] for i,_ in enumerate(config.subtitleDetectMode.validator.options)])
        self.subtitle_detect_model_combo.setCurrentIndex(current_detect_idx)
        self.subtitle_detect_model_combo.blockSignals(False)
        self.subtitle_detect_model_combo.setToolTip(tr["Setting"].get("SubtitleDetectModeTooltip", "Chọn mô hình quét nhận diện chữ"))
        
        # Cập nhật combo mask type
        self.mask_type_combo.blockSignals(True)
        current_mask_idx = self.mask_type_combo.currentIndex()
        self.mask_type_combo.clear()
        self.mask_type_combo.addItems([
            tr['Setting'].get('MaskTypeStroke', 'Nét chữ'),
            tr['Setting'].get('MaskTypeBox', 'Hộp chữ nhật'),
            tr['Setting'].get('MaskTypePolygon', 'Đa giác'),
        ])
        if 0 <= current_mask_idx < self.mask_type_combo.count():
            self.mask_type_combo.setCurrentIndex(current_mask_idx)
        else:
            self.mask_type_combo.setCurrentIndex(get_idx(config.maskType.value, config.maskType.validator.options))
        self.mask_type_combo.blockSignals(False)
        self.mask_type_combo.setToolTip(tr["Setting"].get("MaskTypeTooltip", "Chọn kiểu mặt nạ xóa chữ"))
        
        # Cập nhật combo OCR Language
        if hasattr(self, 'ocr_language_combo'):
            self.ocr_language_combo.setToolTip(tr["Setting"].get("OcrLanguageTooltip", "Chọn ngôn ngữ nhận diện chữ"))
            self.ocr_language_combo.blockSignals(True)
            current_ocr_idx = self.ocr_language_combo.currentIndex()
            self.ocr_language_combo.clear()
            if 'OcrLanguage' in tr:
                ocr_items = [list(tr['OcrLanguage'].values())[i] for i, _ in enumerate(config.ocrLanguage.validator.options)]
            else:
                ocr_items = ["Tự động phát hiện", "Tiếng Việt", "Tiếng Anh", "Tiếng Trung", "Tiếng Nhật", "Tiếng Hàn"]
            self.ocr_language_combo.addItems(ocr_items)
            self.ocr_language_combo.setCurrentIndex(current_ocr_idx)
            self.ocr_language_combo.blockSignals(False)
        
        if hasattr(self, 'gpu_info_card'):
            self.gpu_info_card.setToolTip(tr["Setting"].get("GpuInfoTooltip", "Thông tin bộ xử lý đồ họa"))
        self.update_gpu_info()

        # Cập nhật lại tự động xuống dòng sau khi đổi ngôn ngữ
        # Cải tiến WordWrap cho nhãn cài đặt và Fix chiều cao ComboBox bị ép trong QFormLayout
        for child in self.parentWidget().findChildren(QtWidgets.QWidget) if self.parentWidget() else []:
            if hasattr(child, 'contentLabel') and hasattr(child, 'titleLabel'):
                child.contentLabel.setWordWrap(True)
                child.titleLabel.setWordWrap(True)
            if isinstance(child, ComboBox):
                child.setMinimumHeight(34)