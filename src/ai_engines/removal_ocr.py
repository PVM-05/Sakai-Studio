# EN: Makes the different OCR engines return the same format for text removal.
# VI: Đưa kết quả của các bộ OCR khác nhau về cùng một dạng để xóa chữ.
"""Adapt the installed OCR backends to the quadrilateral reader used for tracking."""
from types import SimpleNamespace

from src.core.ocr_policy import paddle_code
from src.core.tools.constant import SubtitleDetectMode as Mode


def paddle_options(mode, language, accelerated):
    from pathlib import Path
    options = {"lang": paddle_code(language), "device": "gpu" if accelerated else "cpu"}
    if mode in (Mode.PP_OCRv5_MOBILE, Mode.PP_OCRv5_SERVER):
        kind = "mobile" if mode == Mode.PP_OCRv5_MOBILE else "server"
        name = f"PP-OCRv5_{kind}_det"
        folder = Path(__file__).parent / "models" / "paddlex" / "official_models" / name
        options["text_detection_model_name"] = name
        # Paddle ignores lang when an explicit detector is supplied.
        group = {"korean": "korean", "ar": "arabic", "ru": "cyrillic"}.get(language, "latin")
        options["text_recognition_model_name"] = ("PP-OCRv5_server_rec"
            if language in ("auto", "ch", "en", "japan") else f"{group}_PP-OCRv3_mobile_rec")
        rec = folder.parent / options["text_recognition_model_name"]
        if (rec / "inference.pdiparams").is_file():
            options["text_recognition_model_dir"] = str(rec)
        if (folder / "inference.json").is_file():
            options["text_detection_model_dir"] = str(folder)
    if language == "th":
        raise ValueError("Bản PaddleOCR hiện tại chưa hỗ trợ tiếng Thái. Chọn RapidOCR.")
    return options


class PaddleReader:
    supports_dense = False

    def __init__(self, mode, language, accelerated):
        from src.ai_engines.paddle_compat import build_paddleocr
        self.engine = build_paddleocr(**paddle_options(mode, language, accelerated))

    def __call__(self, frame):
        from src.ai_engines.paddle_compat import extract_paddle_text
        lines = extract_paddle_text(self.engine, frame)
        return SimpleNamespace(boxes=[r[0] for r in lines], txts=[r[1] for r in lines],
                               scores=[r[2] for r in lines])


def make_reader(dense=False):
    from src.core.config import config
    from src.ai_engines.text_reader import TextReader
    mode = Mode(config.subtitleDetectMode.value)
    if mode == Mode.NONE:
        raise ValueError("OCR đang tắt. Chọn RapidOCR hoặc PaddleOCR trước khi quét chữ.")
    if mode == Mode.RAPID_OCR:
        return TextReader(limit=448 if dense else None, language=config.ocrLanguage.value,
                          threshold=0.35 if config.ocrFilter.value == "sensitive" else 0.5)
    try:
        return PaddleReader(mode, config.ocrLanguage.value, config.hardwareAcceleration.value)
    except Exception as exc:
        raise RuntimeError("Không mở được PaddleOCR. Kiểm tra gói ngôn ngữ hoặc chọn RapidOCR. "
                           + str(exc)[:180]) from exc
