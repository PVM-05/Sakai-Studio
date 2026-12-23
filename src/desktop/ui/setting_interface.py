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
                          BodyLabel, StrongBodyLabel, CaptionLabel, TransparentPushButton,
                          TransparentTogglePushButton)
from PySide6.QtCore import Qt
from src.core.config import config, tr, HARDWARD_ACCELERATION_OPTION
from src.desktop.ui.component.design import Fold, MoreToolButton, ToolFlow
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
            label.setFixedWidth(118)
            label.setWordWrap(True)
            return label

        # ==========================================
        # Khối 1: Cấu hình Trí tuệ Nhân tạo
        # ==========================================
        ai_card = CardWidget(parent)
        ai_layout = QtWidgets.QVBoxLayout(ai_card)
        ai_layout.setContentsMargins(16, 16, 16, 16)
        ai_layout.setSpacing(12)
        
        ai_title = StrongBodyLabel("Nhận diện và xóa chữ", parent)
        ai_title.setWordWrap(True)
        ai_layout.addWidget(ai_title)

        def create_form(holder=None):
            form = QtWidgets.QFormLayout(holder)
            form.setContentsMargins(0, 0, 0, 0)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
            form.setSpacing(12)
            return form

        # Hai lựa chọn ai cũng cần hiện sẵn, phần còn lại nằm trong mục Tinh chỉnh
        basic_form = create_form()
        ai_layout.addLayout(basic_form)
        fine_tuning = QtWidgets.QWidget(ai_card)
        fine_layout = QtWidgets.QVBoxLayout(fine_tuning)
        fine_layout.setContentsMargins(0, 0, 0, 0)
        fine_layout.setSpacing(12)
        ai_form = create_form()
        fine_layout.addLayout(ai_form)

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
        basic_form.addRow(create_label("Loại video:"), self.preset_combo)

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
        self.subtitle_detect_model_combo.currentIndexChanged.connect(lambda idx: (config.set(config.subtitleDetectMode, list(config.subtitleDetectMode.validator.options)[idx]), self._mark_custom_preset()))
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
        basic_form.addRow(create_label("Ngôn ngữ chữ:"), self.ocr_language_combo)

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
        self.sam2_switch.checkedChanged.connect(lambda checked: (config.set(config.sam2Refine, checked), self._mark_custom_preset()))
        config.sam2Refine.valueChanged.connect(lambda checked: self._set_switch_silent(self.sam2_switch, checked))
        self.sam2_switch.setToolTip("Sử dụng mô hình phân đoạn thông minh để cắt mặt nạ ôm sát viền đối tượng, giảm vùng xóa thừa")
        ai_form.addRow(create_label("Tinh chỉnh bằng SAM 2:"), self.sam2_switch)

        # ==========================================
        # Khối 2: Tùy chỉnh Mặt nạ
        # ==========================================
        mask_layout = fine_layout
        mask_title = StrongBodyLabel("Vùng xóa", parent)
        mask_title.setWordWrap(True)
        mask_layout.addWidget(mask_title)

        mask_form = QtWidgets.QFormLayout()
        mask_form.setContentsMargins(0, 0, 0, 0)
        mask_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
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
        self.auto_tighten_switch.checkedChanged.connect(lambda checked: (config.set(config.autoTighten, checked), self._mark_custom_preset()))
        config.autoTighten.valueChanged.connect(lambda checked: self._set_switch_silent(self.auto_tighten_switch, checked))
        self.auto_tighten_switch.setToolTip("Tự động phân tích và co hẹp mặt nạ ôm khít chữ khi vẽ khung")
        mask_form.addRow(create_label("Tự động ôm khít:"), self.auto_tighten_switch)

        # Mask Dilation
        dilation_layout = QtWidgets.QHBoxLayout()
        self.dilation_slider = Slider(Qt.Horizontal, parent)
        self.dilation_slider.setRange(0, 50)
        self.dilation_slider.setValue(config.maskDilation.value)
        self.dilation_label = CaptionLabel(f"{config.maskDilation.value} điểm ảnh")
        self.dilation_label.setWordWrap(True)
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
        self.feather_label.setWordWrap(True)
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
        self.fade_padding_label.setWordWrap(True)
        self.fade_padding_label.setMinimumWidth(88)
        self.fade_padding_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.fade_padding_slider.valueChanged.connect(lambda val: (self.fade_padding_label.setText(f"{val} khung hình"), config.set(config.maskFadePadding, val), self._mark_custom_preset()))
        config.maskFadePadding.valueChanged.connect(lambda val: (self._set_slider_silent(self.fade_padding_slider, val), self.fade_padding_label.setText(f"{val} khung hình")))
        fade_padding_layout.addWidget(self.fade_padding_slider)
        fade_padding_layout.addWidget(self.fade_padding_label)
        mask_form.addRow(create_label("Bù trừ khung hình mờ:"), fade_padding_layout)

        self.fine_tuning = Fold("Tinh chỉnh", fine_tuning, ai_card)
        ai_layout.addWidget(self.fine_tuning)
        self.addWidget(ai_card)

        # ==========================================
        # Khối 3: Công cụ và Tương tác
        # ==========================================
        # Thẻ này được đặt ngay dưới trình phát để công cụ luôn hiện trước mắt.
        self.tools_card = CardWidget(parent)
        tools_layout = QtWidgets.QVBoxLayout(self.tools_card)
        tools_layout.setContentsMargins(10, 6, 10, 8)
        tools_layout.setSpacing(4)
        self.tools_flow = ToolFlow()
        tools_layout.addLayout(self.tools_flow)

        def add_tool(text, icon, tip, checkable=False):
            button = (TransparentTogglePushButton if checkable else TransparentPushButton)(self.tools_card)
            button.setText(text)
            button.setIcon(icon)
            button.setToolTip(tip)
            self.tools_flow.addWidget(button)
            return button

        self.auto_detect_frame_btn = add_tool("Quét chữ", FluentIcon.ROBOT, "Quét nhận diện chữ trên khung hình hiện tại")
        self.brush_mode_btn = add_tool("Cọ vẽ", FluentIcon.BRUSH, "Chế độ: Khoanh hộp vùng xóa", True)
        self.clear_brush_btn = add_tool("Xóa nét cọ", FluentIcon.DELETE, "Xóa toàn bộ nét cọ đã vẽ")
        self.protect_area_btn = add_tool("Vùng bảo vệ", FluentIcon.PIN, "Khoanh vùng bảo vệ không xóa", True)
        self.red_mask_btn = add_tool("Lớp phủ đỏ", FluentIcon.VIEW, "Bật hoặc tắt xem lớp phủ đỏ vùng mặt nạ", True)
        self.moving_subtitle_card = add_tool(
            "Bám chữ di chuyển", FluentIcon.VIDEO,
            "Khoanh vùng chữ hoặc biểu trưng ở 1 khung hình rồi bấm để bám đuổi")
        self.ab_start_btn = add_tool("Điểm đầu", FluentIcon.FLAG, "Chỉ xử lý từ khung hình này. Phím tắt [")
        self.ab_end_btn = add_tool("Điểm cuối", FluentIcon.CHECKBOX, "Chỉ xử lý đến khung hình này. Phím tắt ]")
        self.ab_clear_btn = add_tool("Bỏ đoạn", FluentIcon.CANCEL, "Bỏ mọi đoạn đã đặt và xử lý toàn bộ video")

        self.more_tools = MoreToolButton("Công cụ khác", (
            self.brush_mode_btn, self.clear_brush_btn, self.red_mask_btn, self.moving_subtitle_card,
            self.ab_start_btn, self.ab_end_btn, self.ab_clear_btn), self.tools_card)
        self.tools_flow.addWidget(self.more_tools)

        status_row = QtWidgets.QHBoxLayout()
        self.tool_mode_status_label = CaptionLabel("Chế độ: Khoanh hộp vùng xóa", self.tools_card)
        self.ab_status_label = CaptionLabel("Xử lý toàn bộ video", self.tools_card)
        self.ab_status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        status_row.addWidget(self.tool_mode_status_label)
        status_row.addStretch(1)
        status_row.addWidget(self.ab_status_label)
        tools_layout.addLayout(status_row)

        # ==========================================
        # Khối 4: Cài đặt nâng cao
        # ==========================================
        self.open_advanced_card = PushSettingCard(
            text=tr["Setting"].get("OpenAdvancedSetting", "Mở cài đặt"),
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
        self.open_advanced_card.hide()  # Cài đặt nâng cao đã có ở thanh bên

        self.addStretch(1)

        # Tên mô hình dài không được đẩy bảng cài đặt rộng quá khung
        for combo in (self.preset_combo, self.inpaint_combo, self.subtitle_detect_model_combo,
                      self.ocr_language_combo, self.ocr_mode_combo, self.mask_type_combo):
            combo.setMinimumWidth(120)
            combo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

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
            inpaint_locked = hasattr(self, 'inpaint_combo') and (not self.inpaint_combo.isEnabled())
            if (not inpaint_locked) and spec["inpaintMode"] in list(config.inpaintMode.validator.options):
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
        if hasattr(self, 'auto_detect_frame_btn'):
            is_auto_track = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
            self.auto_detect_frame_btn.setEnabled(ocr_enabled and not is_auto_track)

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
        items_to_reset = (
            config.inpaintMode,
            config.subtitleDetectMode,
            config.ocrLanguage,
            config.ocrMode,
            config.sam2Refine,
            config.maskType,
            config.autoTighten,
            config.maskDilation,
            config.autoMaskDilation,
            config.maskFeather,
            config.maskFadePadding,
        )
        for item in items_to_reset:
            default_val = getattr(item, "defaultValue", None)
            if default_val is not None:
                config.set(item, default_val)

        _set_combo_index_silent(self.inpaint_combo, get_idx(config.inpaintMode.value, config.inpaintMode.validator.options))
        _set_combo_index_silent(self.subtitle_detect_model_combo, get_idx(config.subtitleDetectMode.value, config.subtitleDetectMode.validator.options))
        _set_combo_index_silent(self.ocr_language_combo, get_idx(config.ocrLanguage.value, config.ocrLanguage.validator.options))
        _set_combo_index_silent(self.ocr_mode_combo, get_idx(config.ocrMode.value, config.ocrMode.validator.options))
        self._set_switch_silent(self.sam2_switch, config.sam2Refine.value)
        _set_combo_index_silent(self.mask_type_combo, get_idx(config.maskType.value, config.maskType.validator.options))
        self._set_switch_silent(self.auto_tighten_switch, config.autoTighten.value)
        self._set_slider_silent(self.dilation_slider, config.maskDilation.value)
        self.dilation_label.setText(f"{config.maskDilation.value} điểm ảnh")
        self._set_switch_silent(self.auto_dilation_switch, config.autoMaskDilation.value)
        self._set_slider_silent(self.feather_slider, config.maskFeather.value)
        self.feather_label.setText(f"{config.maskFeather.value} điểm ảnh")
        self._set_slider_silent(self.fade_padding_slider, config.maskFadePadding.value)
        self.fade_padding_label.setText(f"{config.maskFadePadding.value} khung hình")
        self._sync_ocr_controls_state(config.subtitleDetectMode.value)
        self._sync_dilation_slider_state(config.autoMaskDilation.value)
        if hasattr(self, 'preset_combo'):
            _set_combo_index_silent(self.preset_combo, 0)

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
        detect_labels = list(tr['SubtitleDetectMode'].values())
        self.subtitle_detect_model_combo.addItems([
            detect_labels[i] if i < len(detect_labels) else opt.value
            for i, opt in enumerate(config.subtitleDetectMode.validator.options)
        ])
        self.subtitle_detect_model_combo.setCurrentIndex(current_detect_idx)
        self.subtitle_detect_model_combo.blockSignals(False)
        self.subtitle_detect_model_combo.setToolTip(tr["Setting"].get("SubtitleDetectModeTooltip", "Chọn mô hình quét nhận diện chữ"))
        
        # Cập nhật combo mask type (giữ nhãn ngắn gọn đồng bộ giao diện)
        self.mask_type_combo.blockSignals(True)
        current_mask_idx = self.mask_type_combo.currentIndex()
        self.mask_type_combo.clear()
        self.mask_type_combo.addItems(["Nét chữ", "Hộp chữ nhật", "Đa giác"])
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
            default_ocr_items = ["Tự động phát hiện", "Tiếng Việt", "Tiếng Anh", "Tiếng Trung", "Tiếng Nhật", "Tiếng Hàn"]
            if 'OcrLanguage' in tr:
                ocr_vals = list(tr['OcrLanguage'].values())
                ocr_items = [
                    ocr_vals[i] if i < len(ocr_vals) else (default_ocr_items[i] if i < len(default_ocr_items) else str(opt.value))
                    for i, opt in enumerate(config.ocrLanguage.validator.options)
                ]
            else:
                ocr_items = default_ocr_items
            self.ocr_language_combo.addItems(ocr_items)
            self.ocr_language_combo.setCurrentIndex(current_ocr_idx)
            self.ocr_language_combo.blockSignals(False)

        # Cập nhật lại tự động xuống dòng sau khi đổi ngôn ngữ
        # Cải tiến WordWrap cho nhãn cài đặt và Fix chiều cao ComboBox bị ép trong QFormLayout
        for child in self.parentWidget().findChildren(QtWidgets.QWidget) if self.parentWidget() else []:
            if hasattr(child, 'contentLabel') and hasattr(child, 'titleLabel'):
                child.contentLabel.setWordWrap(True)
                child.titleLabel.setWordWrap(True)
            if isinstance(child, ComboBox):
                child.setMinimumHeight(34)