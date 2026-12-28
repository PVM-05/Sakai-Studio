# EN: Side panel for choosing the removal goal, the OCR engine, the language and the text
# filter. It reads and writes the shared configuration.
# VI: Bảng bên cạnh để chọn mục tiêu xóa, bộ OCR, ngôn ngữ và bộ lọc chữ. Bảng đọc và ghi vào
# cấu hình chung.
from PySide6.QtCore import Qt, Signal
from src.core.config import config
from src.core.ocr_policy import LANGUAGES, FILTERS, paddle_available
from src.core.tools.constant import SubtitleDetectMode as Mode
from src.desktop.ui.component.quick import QuickSurface


class RemovalInspector(QuickSurface):
    currentIndexChanged = Signal(int)
    ENGINES = {
        Mode.RAPID_OCR: "RapidOCR",
        Mode.PADDLE_OCR: "PaddleOCR",
        Mode.PP_OCRv5_MOBILE: "PaddleOCR v5 · Mobile",
        Mode.PP_OCRv5_SERVER: "PaddleOCR v5 · Server",
        Mode.NONE: "Tắt OCR · Xóa cả vùng",
    }

    def __init__(self, parent):
        super().__init__("editor/Inspector.qml", parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.has_paddle = paddle_available()
        self.rapid_only = {
            key: self.ENGINES[key] for key in (Mode.RAPID_OCR, Mode.NONE)}
        self._fields = {"engine": (config.subtitleDetectMode, self.ENGINES),
                        "language": (config.ocrLanguage, LANGUAGES), "filter": (config.ocrFilter, FILTERS)}
        for name, (setting, choices) in self._fields.items():
            self.scene.setProperty(name + "s", list(choices.values()))
            setting.valueChanged.connect(self._sync)
        self.scene.pick.connect(self._choose)
        self.scene.implicitHeightChanged.connect(self._fit)
        self._sync()
        self._fit()

    def _fit(self):
        self.setFixedHeight(round(self.scene.implicitHeight()))

    def currentIndex(self):
        return self.scene.property("goal")

    def setCurrentIndex(self, index):
        if index in range(3) and index != self.currentIndex():
            self.scene.setProperty("goal", index)
            self._sync()
            self.currentIndexChanged.emit(index)

    def _choose(self, field, index):
        if not self.isEnabled():
            return
        if field == "goal":
            self.setCurrentIndex(index)
        elif field in self._fields:
            setting, choices = self._fields[field]
            if index in range(len(choices)):
                config.set(setting, list(choices)[index])

    def _sync(self, *_):
        mode = config.subtitleDetectMode.value
        thai = config.ocrLanguage.value == "th"
        engines = self.rapid_only if thai or not self.has_paddle else self.ENGINES
        if self._fields["engine"][1] is not engines:
            self._fields["engine"] = (config.subtitleDetectMode, engines)
            self.scene.setProperty("engines", list(engines.values()))
        if mode not in engines:
            config.set(config.subtitleDetectMode, Mode.RAPID_OCR)
            return
        for name, (setting, choices) in self._fields.items():
            self.scene.setProperty("filtering" if name == "filter" else name, list(choices).index(setting.value))
        self.scene.setProperty("available", mode != Mode.NONE)
        if mode == Mode.NONE:
            help_text = ("Khoanh sát chữ. Toàn bộ vùng sẽ được xóa." if not self.currentIndex()
                         else "Bật OCR để quét chữ hoặc tự khoanh từng vùng.")
        elif config.ocrFilter.value == "strict":
            help_text = ("Đối chiếu nhiều khung để tránh biển hiệu. Chỉ lấy chữ rõ từ 85%."
                         if not self.currentIndex() else "Chỉ lấy chữ rõ từ 85%, bỏ ký tự đơn.")
        elif config.ocrFilter.value == "sensitive":
            help_text = "Lấy từ 35%. Kiểm tra các vùng nhận nhầm."
        elif self.currentIndex():
            help_text = "Quét chữ, xem lại các dòng rồi chạy. Chọn Giữ để bỏ qua."
        else:
            help_text = "Khoanh phụ đề hoặc tìm chữ và kiểm tra vùng xóa."
        if mode != Mode.NONE:
            if thai:
                help_text = "Tiếng Thái dùng RapidOCR. " + help_text
            elif not self.has_paddle:
                help_text = "Máy chưa có PaddleOCR. " + help_text
        self.scene.setProperty("help", help_text)
