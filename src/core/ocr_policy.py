# EN: Rules shared by all OCR features: supported languages and which text should be accepted.
# VI: Quy tắc dùng chung cho các tính năng OCR: ngôn ngữ hỗ trợ và chữ nào được chấp nhận.
"""OCR choices shared by region detection, moving text and subtitle extraction."""
import importlib.util
import re
import unicodedata
from dataclasses import dataclass

LANGUAGES = {
    "auto": "Đa ngôn ngữ", "vi": "Tiếng Việt", "en": "Tiếng Anh", "ch": "Tiếng Trung",
    "japan": "Tiếng Nhật", "korean": "Tiếng Hàn", "fr": "Tiếng Pháp", "de": "Tiếng Đức",
    "es": "Tiếng Tây Ban Nha", "pt": "Tiếng Bồ Đào Nha", "ru": "Tiếng Nga",
    "th": "Tiếng Thái", "ar": "Tiếng Ả Rập", "id": "Tiếng Indonesia",
}
FILTERS = {"balanced": "Cân bằng", "strict": "Giảm nhận nhầm", "sensitive": "Ưu tiên chữ mờ"}
SCRIPT = {
    "ch": re.compile("[㐀-鿿豈-﫿]"),
    "japan": re.compile("[ぁ-ヿ㐀-鿿豈-﫿]"),
    "korean": re.compile("[가-힣ㄱ-ㆎᄀ-ᇿ]"),
    "ru": re.compile("[Ѐ-ӿ]"),
    "th": re.compile("[ก-๎]"),
    "ar": re.compile("[؀-ۿݐ-ݿ]"),
}


def paddle_available():
    return all(importlib.util.find_spec(name) is not None for name in ("paddleocr", "paddle"))


def source_code(lang):
    return {"ch": "zh", "japan": "ja", "korean": "ko"}.get(lang, lang)


def paddle_code(lang):
    return {"auto": "ch", "de": "german"}.get(lang, lang)


def matches_script(text, lang):
    # Languages sharing an alphabet cannot be reliably distinguished from a short subtitle.
    if lang == "auto":
        return any(c.isalpha() for c in text)
    if lang in SCRIPT:
        return any(c.isalpha() and SCRIPT[lang].match(c) for c in text)
    return any(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text) and not any(
        pattern.search(text) for pattern in SCRIPT.values())


@dataclass(frozen=True)
class Recognition:
    language: str
    filtering: str

    @classmethod
    def current(cls):
        from src.core.config import config
        return cls(config.ocrLanguage.value, config.ocrFilter.value)

    def accepts(self, text, score, *, region=False):
        text = unicodedata.normalize("NFC", text.strip())
        if not matches_script(text, self.language) or re.fullmatch(r"[Oo0.|_*=#~ -]+", text):
            return False
        if len(text) >= 3 and len(set(text)) == 1:
            return False
        minimum = 0.5
        if region:
            minimum = 0.8 if self.language in ("vi", "en") else 0.7
        if self.filtering == "strict":
            minimum = 0.85
            if sum(c.isalpha() for c in text) < 2:
                return False
        elif self.filtering == "sensitive":
            minimum = 0.35
        return minimum <= score <= 1.0
