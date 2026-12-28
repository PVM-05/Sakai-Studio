import numpy as np
import pytest

from src.core.ocr_policy import Recognition, matches_script, LANGUAGES, source_code


@pytest.mark.parametrize("language,text", [
    ("vi", "Xin chào"), ("en", "Welcome"), ("ch", "字幕"), ("japan", "さくら"),
    ("korean", "안녕하세요"), ("ru", "Привет"), ("ar", "مرحبا"), ("th", "สวัสดี"),
    ("pt", "Olá"), ("es", "Hola"), ("de", "Grüße"), ("fr", "Été"), ("id", "Selamat"),
])
def test_language_filter(language, text):
    assert language in LANGUAGES
    assert matches_script(text, language)
    assert Recognition(language, "balanced").accepts(text, 0.95)
    assert not Recognition(language, "strict").accepts(text, 0.61)
    assert not Recognition(language, "balanced").accepts("12:30", 0.99)


def test_scripts_and_noise():
    assert not matches_script("字幕", "vi")
    assert not matches_script("字幕", "korean")
    assert not matches_script("Welcome", "ch")
    assert Recognition("auto", "sensitive").accepts("Hello", 0.4)
    assert not Recognition("auto", "strict").accepts("米", 0.98)
    assert not Recognition("auto", "balanced").accepts("-----", 0.99)
    assert source_code("japan") == "ja"
    assert source_code("korean") == "ko"


def test_region_and_tracking_use_same_reader(monkeypatch):
    from src.core.config import config
    from src.core.tools.constant import SubtitleDetectMode as Mode
    from src.core.tools.subtitle_detect import SubtitleDetect
    from src.core.dynamic_text import read_ocr
    from src.ai_engines import paddle_compat
    box = np.array([[10, 10], [90, 10], [90, 30], [10, 30]], np.float32)
    calls = []

    class Engine:
        def predict(self, frame):
            return [dict(rec_polys=np.array([box]*3), rec_texts=["Cảm ơn", "字幕", "Logo"],
                         rec_scores=np.array([0.96, 0.99, 0.55]))]

    monkeypatch.setattr(config.subtitleDetectMode, "value", Mode.PP_OCRv5_MOBILE)
    monkeypatch.setattr(config.ocrLanguage, "value", "vi")
    monkeypatch.setattr(config.ocrFilter, "value", "strict")
    monkeypatch.setattr(paddle_compat, "build_paddleocr", lambda **options: calls.append(options) or Engine())
    frame = np.zeros((80, 200, 3), np.uint8)
    result = read_ocr(100)(frame)
    assert len(result) == 1 and result[0][0] == "Cảm ơn"
    np.testing.assert_allclose(result[0][1], box*2)
    assert calls[0]["text_recognition_model_name"].startswith("latin_")
    detector = SubtitleDetect.__new__(SubtitleDetect)
    assert detector.text_detector.predict(frame) == [{"dt_polys": box.tolist()}]
    monkeypatch.setattr(config.subtitleDetectMode, "value", Mode.NONE)
    with pytest.raises(ValueError, match="OCR đang tắt"):
        read_ocr()


def test_language_and_filter_invalidate_subtitle_cache(tmp_path):
    from src.core.tools.subtitle_cache import build_subtitle_cache_key
    video = tmp_path / "clip.avi"
    video.write_bytes(b"dummy")
    args = (str(video), [], "RAPID_OCR", "stroke", "auto")
    keys = {build_subtitle_cache_key(*args, language=lang, filtering=level)
            for lang in ("auto", "vi") for level in ("balanced", "strict")}
    assert len(keys) == 4


def test_failed_filtered_scan_never_downgrades_to_unfiltered_boxes(monkeypatch):
    from src.core.config import config
    from src.core.tools.subtitle_detect import SubtitleDetect
    from unittest.mock import Mock
    monkeypatch.setattr(config.ocrLanguage, "value", "vi")
    detector = SubtitleDetect.__new__(SubtitleDetect)
    detector.text_detector = Mock()
    detector.text_detector.predict.side_effect = MemoryError("out of memory")
    with pytest.raises(MemoryError):
        detector._get_polygons_from_ocr(np.zeros((32, 32, 3), np.uint8))
    assert not hasattr(detector, "_spare_reader")


def test_strict_region_picker_needs_different_sentences_on_distinct_frames():
    from src.desktop.ui.home_interface import HomeInterface
    detect = HomeInterface._confirmed_subtitle_regions
    policy = Recognition("en", "strict")
    def line(text, y):
        return ([[195, y], [445, y], [445, y+20], [195, y+20]], text, .98)
    sign = line("CAFE OPEN", 260)
    first, second = line("HELLO SAKAI", 295), line("WELCOME BACK", 295)
    assert detect({0: [sign, first, second]}, 640, 360, policy) == []
    assert detect({0: [sign], 1: [line("CAFE 0PEN", 260)]}, 640, 360, policy) == []
    assert detect({0: [sign, first], 18: [sign, second]}, 640, 360, policy) == [(295, 315, 195, 445)]
