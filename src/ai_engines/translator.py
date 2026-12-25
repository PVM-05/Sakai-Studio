"""Subtitle Translation Backend for Sakai Studio SRT Translation Tab.

Supports:
- Parsing SRT, VTT, and ASS subtitle files.
- Translation via Free Google Translate API, OpenAI/Gemini/Ollama LLM APIs, Llama.cpp, and MarianNMT.
- Exporting single-language SRT/VTT/ASS and Bilingual (Song ngữ) SRT.
"""

from __future__ import annotations

import os
import re
import json
import time
import logging
import urllib.request
import urllib.parse
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable, Any

logger = logging.getLogger(__name__)

# Standard SRT & WebVTT Timestamp regex: supports HH:MM:SS,mmm, HH:MM:SS.mmm, and MM:SS.mmm plus optional WebVTT cue settings
SRT_TIMESTAMP_PATTERN = re.compile(
    r"^((?:\d{1,2}:)?\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[,\.]\d{1,3})(?:\s+.*)?$"
)


def _normalize_timestamp_str(ts: str) -> str:
    """Chuẩn hóa mốc thời gian (SRT / VTT / ASS) về định dạng chuẩn HH:MM:SS,mmm."""
    raw = ts.strip().replace(",", ".")
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            hrs = int(parts[0])
            mins = int(parts[1])
            sec_val = float(parts[2])
        elif len(parts) == 2:
            hrs = 0
            mins = int(parts[0])
            sec_val = float(parts[1])
        else:
            total = float(parts[0])
            hrs = int(total // 3600)
            mins = int((total % 3600) // 60)
            sec_val = total % 60.0
        secs = int(sec_val)
        millis = int(round((sec_val - secs) * 1000))
        if millis >= 1000:
            secs += 1
            millis -= 1000
        if secs >= 60:
            mins += secs // 60
            secs %= 60
        if mins >= 60:
            hrs += mins // 60
            mins %= 60
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"
    except Exception:
        return ts.replace(".", ",")


@dataclass
class SubtitleBlock:
    """Represents a single subtitle block with index, timestamps, and text lines."""
    index: int = 1
    start_time: Any = "00:00:00,000"
    end_time: Any = "00:00:01,000"
    text: str = ""
    translated_text: str = ""
    # Smart ASS Override coordinates
    xmin: int = -1
    xmax: int = -1
    ymin: int = -1
    ymax: int = -1
    # Multi-Speaker / Per-Block Voice Profile
    speaker: str = ""
    voice_ref_path: str = ""
    voice_instruct: str = ""
    confidence_level: str = "high"
    is_speaker_locked: bool = False
    visual_status: str = ""
    visual_reason: str = ""
    review_needed: bool = False
    coverage_ratio: float = 1.0

    def to_srt(self, use_translated: bool = True) -> str:
        content = self.translated_text if (use_translated and self.translated_text) else self.text
        return f"{self.index}\n{self.start_time} --> {self.end_time}\n{content}\n"

    def to_bilingual_srt(self) -> str:
        translated = (self.translated_text or "").strip()
        if not translated or translated == (self.text or "").strip():
            return f"{self.index}\n{self.start_time} --> {self.end_time}\n{self.text}\n"
        return f"{self.index}\n{self.start_time} --> {self.end_time}\n{self.text}\n{translated}\n"


def parse_ass_content(ass_content: str) -> List[SubtitleBlock]:
    """Phân tích nội dung phụ đề định dạng ASS/SSA thành danh sách SubtitleBlock."""
    blocks: List[SubtitleBlock] = []
    idx = 1
    for raw_line in ass_content.splitlines():
        line = raw_line.strip()
        if not line.startswith("Dialogue:"):
            continue
        payload = line[len("Dialogue:") :].lstrip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        start_t = _normalize_timestamp_str(parts[1])
        end_t = _normalize_timestamp_str(parts[2])
        speaker_col = parts[4].strip()
        raw_text = parts[9]
        # Loại bỏ các thẻ điều khiển ASS {\...} và chuyển đổi ký tự xuống dòng \N, \n
        cleaned_text = re.sub(r"\{[^}]*\}", "", raw_text)
        cleaned_text = cleaned_text.replace("\\N", "\n").replace("\\n", "\n").strip()
        if not cleaned_text:
            continue
        blocks.append(
            SubtitleBlock(
                index=idx,
                start_time=start_t,
                end_time=end_t,
                text=cleaned_text,
                speaker=speaker_col,
            )
        )
        idx += 1
    return blocks


def parse_srt(srt_content: str) -> List[SubtitleBlock]:
    """Parse an SRT, WebVTT, or ASS/SSA string content into a list of SubtitleBlock items."""
    if not srt_content or not srt_content.strip():
        return []

    cleaned_content = srt_content.lstrip("\ufeff").strip()
    if "Dialogue:" in cleaned_content and ("[Events]" in cleaned_content or "[Script Info]" in cleaned_content):
        ass_blocks = parse_ass_content(cleaned_content)
        if ass_blocks:
            return ass_blocks

    blocks: List[SubtitleBlock] = []
    # Tách thêm ranh giới khi hai khối SRT đứng sát nhau không có dòng trống
    normalized_lines = cleaned_content.splitlines()
    split_chunks: List[str] = []
    cur_chunk: List[str] = []
    for li, raw_l in enumerate(normalized_lines):
        stripped_l = raw_l.strip()
        if not stripped_l:
            if cur_chunk:
                split_chunks.append("\n".join(cur_chunk))
                cur_chunk = []
            continue
        is_new_block_idx = (
            stripped_l.isdigit()
            and cur_chunk
            and li + 1 < len(normalized_lines)
            and SRT_TIMESTAMP_PATTERN.match(normalized_lines[li + 1].strip())
        )
        if is_new_block_idx:
            split_chunks.append("\n".join(cur_chunk))
            cur_chunk = [raw_l]
        else:
            cur_chunk.append(raw_l)
    if cur_chunk:
        split_chunks.append("\n".join(cur_chunk))

    raw_blocks = split_chunks
    used_indices = set()

    for raw in raw_blocks:
        lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        if not lines:
            continue
        # Bỏ qua khối tiêu đề WEBVTT, NOTE hoặc STYLE
        first_upper = lines[0].upper()
        if first_upper.startswith("WEBVTT") or first_upper.startswith("NOTE") or first_upper.startswith("STYLE"):
            # Nếu trong cùng khối WEBVTT không có dòng thời gian thì bỏ qua
            if not any(SRT_TIMESTAMP_PATTERN.match(l) for l in lines):
                continue

        if len(lines) < 2:
            continue

        # Parse index
        try:
            index = int(lines[0])
            time_line_idx = 1
        except ValueError:
            index = len(blocks) + 1
            time_line_idx = 0

        if time_line_idx >= len(lines):
            continue

        match = SRT_TIMESTAMP_PATTERN.match(lines[time_line_idx])
        if not match:
            for i, l in enumerate(lines):
                m = SRT_TIMESTAMP_PATTERN.match(l)
                if m:
                    match = m
                    time_line_idx = i
                    break

        if not match:
            continue

        start_time = _normalize_timestamp_str(match.group(1))
        end_time = _normalize_timestamp_str(match.group(2))

        text_lines = lines[time_line_idx + 1 :]
        text = "\n".join(text_lines).strip()
        if not text:
            continue

        final_idx = len(blocks) + 1 if index <= 0 else index
        if final_idx in used_indices:
            final_idx = max(used_indices) + 1
        used_indices.add(final_idx)
        blocks.append(
            SubtitleBlock(
                index=final_idx,
                start_time=start_time,
                end_time=end_time,
                text=text,
            )
        )

    if not blocks and "Dialogue:" in cleaned_content:
        return parse_ass_content(cleaned_content)

    return blocks



def blocks_to_srt(blocks: List[SubtitleBlock], use_translated: bool = True) -> str:
    """Reconstruct SRT content string from SubtitleBlock list."""
    return "\n".join(b.to_srt(use_translated=use_translated) for b in blocks)


def blocks_to_bilingual_srt(blocks: List[SubtitleBlock]) -> str:
    """Generate Bilingual (Song ngữ) SRT string from SubtitleBlock list."""
    return "\n".join(b.to_bilingual_srt() for b in blocks)


def _apply_translation_batch(batch, translations):
    """Chỉ cập nhật khi nhận đủ câu, tránh đánh dấu nhầm bản gốc là bản dịch."""
    if len(translations) != len(batch) or any(not isinstance(t, str) or not t.strip() for t in translations):
        raise RuntimeError("Nhóm câu dịch bị thiếu hoặc trống. Hãy dịch lại các câu còn thiếu.")
    for block, text in zip(batch, translations):
        block.translated_text = text


# Mô hình chọn sẵn cho từng nhà cung cấp, chỉ dùng khi chưa hỏi được danh sách thật (tra ngày 2026-12-25)
DEFAULT_MODELS = {
    "Google Gemini": ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
    "OpenAI": ["gpt-6-luna", "gpt-5.6-terra", "gpt-5.6-sol"],
    "Anthropic Claude": ["claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"],
    "DeepSeek AI": ["deepseek-flash", "deepseek-v4-pro"],
}
NOT_FOR_TEXT = re.compile(r"image|tts|audio|realtime|transcribe|vision|embedding|live|search|computer|instruct|codex")


class IncompleteReply(RuntimeError):
    """Mô hình có trả lời nhưng thiếu câu hoặc sai định dạng, khác với lỗi khóa hay lỗi mạng."""


def _describe_http_error(err) -> str:
    detail = ""
    try:
        body = json.loads(err.read().decode("utf-8"))
        body = body[0] if isinstance(body, list) else body
        error = body.get("error", body)
        detail = str(error.get("message", "") if isinstance(error, dict) else error).strip()[:200]
    except Exception:
        pass
    reason = {
        401: "Khóa API bị từ chối. Mở Cấu hình AI để nhập lại khóa.",
        402: "Tài khoản đã hết tiền ở nhà cung cấp.",
        403: "Khóa API không có quyền dùng mô hình này.",
        404: "Mô hình không còn được cung cấp hoặc sai đường dẫn. Mở Cấu hình AI để chọn mô hình khác.",
        429: "Đã hết lượt dùng hoặc gửi quá nhanh. Đợi một lúc rồi dịch tiếp các câu còn trống.",
    }.get(err.code, "Máy chủ đang quá tải. Thử lại sau." if err.code >= 500 else "Máy chủ từ chối yêu cầu.")
    return f"{reason} (Mã {err.code}{': ' + detail if detail else ''})"


def _wait(seconds: float, cancel_callback=None):
    """Chờ thành từng nhịp ngắn để bấm Dừng có tác dụng ngay."""
    while seconds > 0 and not (cancel_callback and cancel_callback() is True):
        time.sleep(min(0.25, seconds))
        seconds -= 0.25


class BaseTranslator:
    """Base class for all translation engines."""

    @classmethod
    def _translate_or_split(cls, texts, translate, cancel_callback=None):
        """Nhóm câu bị trả lời thiếu thì chia đôi dịch lại, để một câu khó không làm hỏng cả tệp."""
        try:
            return translate(texts)
        except IncompleteReply:
            if len(texts) == 1:
                raise
            if cancel_callback and cancel_callback() is True:
                return list(texts)
        middle = len(texts) // 2
        return [text for part in (texts[:middle], texts[middle:])
                for text in cls._translate_or_split(part, translate, cancel_callback)]

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        raise NotImplementedError


class FreeGoogleTranslator(BaseTranslator):
    """Free Google Translate web API engine (No API Key required) with batching."""

    def __init__(self, timeout_sec: float = 12.0, batch_size: int = 25):
        self.timeout_sec = timeout_sec
        self.batch_size = batch_size

    def _normalize_lang_code(self, code: str) -> str:
        if not code or "auto" in code.lower():
            return "auto"
        c = code.lower().strip()
        mapping = {
            "vietnamese": "vi",
            "english": "en",
            "chinese": "zh-CN",
            "japanese": "ja",
            "korean": "ko",
            "spanish": "es",
            "french": "fr",
            "german": "de",
            "russian": "ru",
        }
        return mapping.get(c, c[:5].split("-")[0] if "-" not in c else c[:5])

    @staticmethod
    def _normalize_nl(text: str) -> str:
        return re.sub(r"\[\s*nl\s*\]", "\n", text, flags=re.IGNORECASE).strip()

    @staticmethod
    def _read_segments(data) -> str:
        if not data or not isinstance(data[0], list):
            raise ValueError("Phản hồi dịch thiếu nội dung")
        parts = []
        for item in data[0]:
            if not isinstance(item, list) or not item or not isinstance(item[0], str):
                raise ValueError("Đoạn dịch không hợp lệ")
            parts.append(item[0])
        return "".join(parts)

    def _translate_single_text(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text.strip():
            return ""

        sl = urllib.parse.quote(self._normalize_lang_code(source_lang))
        tl = urllib.parse.quote(self._normalize_lang_code(target_lang))
        clean_text = text.replace("\n", " [NL] ")
        url = (
            "https://translate.googleapis.com/translate_a/single?"
            f"client=gtx&sl={sl}&tl={tl}&dt=t&q="
            + urllib.parse.quote(clean_text)
        )

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            },
        )

        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    result = self._normalize_nl(self._read_segments(data))
                    if not result.strip():
                        raise ValueError("Phản hồi dịch trống")
                    return result
            except Exception as e:
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise RuntimeError("Google Dịch không phản hồi. Hãy kiểm tra kết nối và thử lại.") from e

    def _translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[str]:
        """Translate a list of texts in a single HTTP request using delimiters."""
        if not texts:
            return []
        if len(texts) == 1:
            return [self._translate_single_text(texts[0], source_lang, target_lang)]

        sl = urllib.parse.quote(self._normalize_lang_code(source_lang))
        tl = urllib.parse.quote(self._normalize_lang_code(target_lang))
        delimiter = " [SEP_BLK] "
        cleaned_texts = [t.replace("\n", " [NL] ") for t in texts]
        combined_text = delimiter.join(cleaned_texts)
        encoded_q = urllib.parse.quote(combined_text)

        # Giới hạn độ dài truy vấn GET để tránh lỗi 414 URI Too Long
        if len(encoded_q) > 1600 and len(texts) > 1:
            mid = max(1, len(texts) // 2)
            left = self._translate_batch(texts[:mid], source_lang, target_lang, cancel_callback=cancel_callback)
            if cancel_callback and cancel_callback() is True:
                return left + texts[mid:]
            right = self._translate_batch(texts[mid:], source_lang, target_lang, cancel_callback=cancel_callback)
            return left + right

        url = (
            "https://translate.googleapis.com/translate_a/single?"
            f"client=gtx&sl={sl}&tl={tl}&dt=t&q="
            + encoded_q
        )

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec * 2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_res = self._read_segments(data)

                # Split by delimiter variations
                parts = re.split(r"\s*\[\s*SEP_BLK\s*\]\s*", raw_res, flags=re.IGNORECASE)
                if len(parts) == len(texts):
                    return [self._normalize_nl(part) for part in parts]

                logger.warning(f"Batch delimiter split mismatch ({len(parts)} vs {len(texts)}), falling back to line-by-line")
        except Exception as e:
            logger.warning(f"Batch translation failed: {e}, falling back to single text mode")

        # Fallback to single line requests
        fallback_out = []
        for idx_t, t in enumerate(texts):
            if cancel_callback and cancel_callback() is True:
                fallback_out.extend(texts[idx_t:])
                break
            fallback_out.append(self._translate_single_text(t, source_lang, target_lang))
        return fallback_out

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        total = len(blocks)
        if total == 0:
            return blocks

        cancelled = False
        for i in range(0, total, self.batch_size):
            if cancel_callback:
                while cancel_callback() == "paused":
                    time.sleep(0.3)
                if cancel_callback() is True:
                    cancelled = True
                    break

            batch = blocks[i : i + self.batch_size]
            current_count = min(i + len(batch), total)
            if progress_callback:
                progress_callback(
                    current_count / total,
                    f"Đang dịch câu {current_count}/{total} (Lô {i // self.batch_size + 1})..."
                )

            texts_to_translate = [b.text for b in batch]
            translated_texts = self._translate_batch(texts_to_translate, source_lang, target_lang, cancel_callback=cancel_callback)

            if cancel_callback and cancel_callback() is True:
                cancelled = True
                break
            _apply_translation_batch(batch, translated_texts)

            time.sleep(0.05)  # Avoid rate limiting

        if progress_callback:
            if cancelled:
                progress_callback(0.0, "Đã dừng dịch phụ đề theo yêu cầu.")
            else:
                progress_callback(1.0, f"Đã dịch xong {total} câu phụ đề.")

        return blocks


class LlamaCppTranslator(BaseTranslator):
    """Local GGUF LLM Translation engine using llama-cpp-python (Direct GGUF execution without Ollama App)."""

    def __init__(self, model_path: str | Path, custom_prompt: Optional[str] = None, batch_size: int = 8):
        self.model_path = str(model_path)
        self.batch_size = batch_size
        self.llm = None
        self.custom_prompt = custom_prompt or (
            "You are a professional video subtitle translator.\n"
            "Translate the following subtitle lines from {source_lang} into natural, fluent {target_lang}.\n"
            "Keep line counts identical and preserve HTML formatting like <i> or <b>.\n"
            "Respond ONLY with a JSON array of translated strings matching the input array order."
        )

    def _load_model(self, progress_callback=None):
        if self.llm is None:
            model_p = Path(self.model_path)
            if not model_p.exists() or not model_p.is_file():
                # Cấu hình chỉ lưu tên tệp nên tìm lại trong thư mục models trước khi tải
                match = next((p for p in get_available_gguf_models() if p.name == model_p.name), None)
                if match is None and model_p.suffix.lower() == ".gguf" and model_p.name != DEFAULT_GGUF_NAME:
                    raise FileNotFoundError(f"Không tìm thấy mô hình {model_p.name}. Hãy chọn lại mô hình dịch.")
                model_p = match or download_default_gguf_model(progress_callback=progress_callback)
                self.model_path = str(model_p)

            threads_count = max(1, (os.cpu_count() or 4) - 2)
            from llama_cpp import Llama
            self.llm = Llama(
                model_path=self.model_path,
                n_gpu_layers=-1,
                n_threads=threads_count,
                n_threads_batch=threads_count,
                n_batch=512,
                n_ctx=2048,
                verbose=False
            )

    def unload(self):
        """Giải phóng mô hình GGUF khỏi VRAM và RAM."""
        self.llm = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        total = len(blocks)
        if total == 0:
            return blocks

        try:
            self._load_model(progress_callback=progress_callback)
        except Exception as e:
            raise RuntimeError(f"Không nạp được mô hình GGUF: {e}") from e

        lang_name_map = {
            "auto": "auto-detected original language",
            "vi": "Vietnamese",
            "en": "English",
            "zh": "Chinese",
            "ja": "Japanese",
            "ko": "Korean",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "ru": "Russian",
        }
        source_lang_full = lang_name_map.get(source_lang.lower(), source_lang)
        target_lang_full = lang_name_map.get(target_lang.lower(), target_lang)

        cancelled = False
        for i in range(0, total, self.batch_size):
            # Support pause/resume and cancel/stop
            if cancel_callback:
                while cancel_callback() == "paused":
                    time.sleep(0.3)
                if cancel_callback() is True:
                    logger.info("GGUF Translation cancelled by user.")
                    cancelled = True
                    break

            batch = blocks[i : i + self.batch_size]
            if progress_callback:
                progress_callback(i / total, f"GGUF Local AI đang dịch câu {i + 1}/{total}...")

            texts_to_translate = [b.text for b in batch]
            translated_texts = self._translate_or_split(
                texts_to_translate,
                lambda texts: self._translate_batch(
                    texts, source_lang_full, target_lang_full, source_lang_iso=source_lang, target_lang_iso=target_lang,
                ),
                cancel_callback,
            )

            if cancel_callback and cancel_callback() is True:
                cancelled = True
                break
            _apply_translation_batch(batch, translated_texts)

        if progress_callback:
            if cancelled:
                progress_callback(0.0, "Đã dừng dịch phụ đề theo yêu cầu.")
            else:
                progress_callback(1.0, f"Đã hoàn thành dịch {total} câu bằng GGUF Local AI.")
        return blocks

    def _parse_json_array_response(self, content: str, expected_count: int) -> Optional[List[str]]:
        if not content:
            return None
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
            cleaned = re.sub(r"```$", "", cleaned).strip()

        # Step 1: Standard json.loads
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            raw_json = match.group(0)
            raw_json = re.sub(r",\s*\]", "]", raw_json)
            try:
                arr = json.loads(raw_json)
                if isinstance(arr, list) and len(arr) == expected_count:
                    if all(isinstance(item, str) for item in arr):
                        return arr
            except ValueError:
                pass
            return None

        # Step 3: Extract numbered list if model responded with 1. xxx 2. yyy
        numbered_lines = re.findall(r'^\s*\d+[\.\:\-]\s*(.*)$', cleaned, re.MULTILINE)
        if len(numbered_lines) == expected_count:
            return [l.strip().strip('"').strip("'") for l in numbered_lines]

        return None

    def _translate_batch(
        self,
        texts: List[str],
        source_lang_full: str,
        target_lang_full: str,
        source_lang_iso: str = "auto",
        target_lang_iso: str = "vi",
    ) -> List[str]:
        if "{source_lang}" in self.custom_prompt or "{target_lang}" in self.custom_prompt:
            try:
                prompt_system = self.custom_prompt.format(source_lang=source_lang_full, target_lang=target_lang_full)
            except Exception:
                prompt_system = f"Translate from {source_lang_full} into {target_lang_full}. Respond ONLY with a valid JSON array of strings."
        else:
            prompt_system = f"{self.custom_prompt}\nTranslate from {source_lang_full} into {target_lang_full}. Respond ONLY with a valid JSON array of strings."

        user_content = json.dumps(texts, ensure_ascii=False)
        try:
            response = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": user_content}
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            content = response["choices"][0]["message"]["content"].strip()
            parsed = self._parse_json_array_response(content, len(texts))
            if parsed and all(text.strip() for text in parsed):
                return parsed
        except Exception as e:
            logger.debug(f"GGUF batch translation parse attempt: {e}")

        raise IncompleteReply("GGUF không trả về đủ câu dịch hợp lệ. Hãy kiểm tra mô hình và thử lại.")


DEFAULT_GGUF_NAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def get_available_gguf_models() -> List[Path]:
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return list(models_dir.glob("*.gguf"))


def download_default_gguf_model(progress_callback=None) -> Path:
    """Tải tự động mô hình Qwen2.5 GGUF từ HuggingFace về thư mục models/."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_file = models_dir / DEFAULT_GGUF_NAME
    if target_file.exists():
        return target_file

    try:
        from huggingface_hub import hf_hub_download
        if progress_callback:
            progress_callback(0.1, "Đang tự động tải mô hình Qwen2.5-1.5B GGUF từ HuggingFace...")
        downloaded = hf_hub_download(
            repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            filename=DEFAULT_GGUF_NAME,
            local_dir=str(models_dir)
        )
        return Path(downloaded)
    except Exception as e:
        logger.error(f"Failed to auto-download Qwen2.5 GGUF model: {e}")
        raise RuntimeError(f"Không thể tự động tải Qwen2.5 GGUF: {e}")


class MarianNMTTranslator(BaseTranslator):
    """Local Offline NMT Translation using HuggingFace MarianMT with PyTorch / GPU CUDA acceleration."""

    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-en-vi"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if (os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" and self._has_cuda()) else "cpu"

    def _has_cuda(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _load_model(self):
        if self.model is None:
            from transformers import MarianMTModel, MarianTokenizer
            self.tokenizer = MarianTokenizer.from_pretrained(self.model_name)
            self.model = MarianMTModel.from_pretrained(self.model_name).to(self.device).eval()

    def unload(self):
        """Giải phóng mô hình MarianMT khỏi bộ nhớ đồ họa."""
        self.model = None
        self.tokenizer = None
        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        total = len(blocks)
        if total == 0:
            return blocks

        # Dynamic model selection for MarianMT theo ngôn ngữ nguồn và đích
        src = source_lang.lower().strip()
        tgt = (target_lang or "vi").lower().strip()
        if src in ("zh", "zh-cn", "zh-tw", "chinese"):
            target_model_name = f"Helsinki-NLP/opus-mt-zh-{tgt}"
        else:
            target_model_name = f"Helsinki-NLP/opus-mt-en-{tgt}"

        if self.model is None or self.model_name != target_model_name:
            if hasattr(self, "unload"):
                self.unload()
            self.model_name = target_model_name
            self.model = None
            self.tokenizer = None

        try:
            self._load_model()
        except Exception as e:
            raise RuntimeError(f"Không nạp được mô hình MarianMT: {e}") from e

        batch_size = 32
        cancelled = False
        for i in range(0, total, batch_size):
            if cancel_callback:
                while cancel_callback() == "paused":
                    time.sleep(0.3)
                if cancel_callback() is True:
                    logger.info("MarianMT translation cancelled by user.")
                    cancelled = True
                    break

            batch = blocks[i : i + batch_size]
            if progress_callback:
                progress_callback(i / total, f"Offline GPU MarianMT đang dịch câu {i + 1}/{total}...")

            texts = [b.text for b in batch]
            try:
                import torch
                inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
                with torch.no_grad():
                    translated_tokens = self.model.generate(**inputs)
                results = self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
                if cancel_callback and cancel_callback() is True:
                    cancelled = True
                    break
                _apply_translation_batch(batch, results)
            except Exception as e:
                logger.warning(f"MarianMT batch translation error: {e}")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                raise RuntimeError(f"MarianMT không dịch được nhóm câu từ vị trí {i + 1}: {e}") from e

        if progress_callback:
            if cancelled:
                progress_callback(0.0, "Đã dừng dịch phụ đề theo yêu cầu.")
            else:
                progress_callback(1.0, f"Đã dịch xong {total} câu bằng GPU Offline NMT.")
        return blocks


class LLMTranslator(BaseTranslator):
    """LLM Translation engine (OpenAI, Gemini, Ollama, DeepSeek)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: str = "gpt-4o-mini",
        custom_prompt: Optional[str] = None,
        batch_size: int = 20,
    ):
        self.api_base = api_base or os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
        self.api_key = api_key or ""
        if api_key is None and self.api_base.rstrip("/") == "https://api.openai.com/v1":
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.batch_size = batch_size
        self.custom_prompt = custom_prompt or (
            "You are a professional video subtitle translator.\n"
            "Translate the following subtitle lines from {source_lang} into natural, fluent {target_lang}.\n"
            "Keep line counts identical and preserve HTML formatting like <i> or <b>.\n"
            "Respond ONLY with a JSON array of translated strings matching the input array order."
        )

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        total = len(blocks)
        if total == 0:
            return blocks

        lang_name_map = {
            "auto": "auto-detected original language",
            "vi": "Vietnamese",
            "en": "English",
            "zh": "Chinese",
            "ja": "Japanese",
            "ko": "Korean",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "ru": "Russian",
        }
        source_lang_full = lang_name_map.get(source_lang.lower(), source_lang)
        target_lang_full = lang_name_map.get(target_lang.lower(), target_lang)

        cancelled = False
        for i in range(0, total, self.batch_size):
            if cancel_callback:
                while cancel_callback() == "paused":
                    time.sleep(0.3)
                if cancel_callback() is True:
                    logger.info("LLM translation cancelled by user.")
                    cancelled = True
                    break

            batch = blocks[i : i + self.batch_size]
            if progress_callback:
                progress_callback(i / total, f"Đang dịch câu {i + 1} - {min(i + len(batch), total)}/{total}...")

            texts_to_translate = [b.text for b in batch]
            translated_texts = self._translate_or_split(
                texts_to_translate,
                lambda texts: self._translate_batch(
                    texts, source_lang_full, target_lang_full, source_lang_iso=source_lang, target_lang_iso=target_lang,
                    cancel_callback=cancel_callback,
                ),
                cancel_callback,
            )

            if cancel_callback and cancel_callback() is True:
                cancelled = True
                break
            _apply_translation_batch(batch, translated_texts)

            is_local = ("localhost" in self.api_base.lower() or "127.0.0.1" in self.api_base)
            if (i + len(batch)) < total and not is_local:
                _wait(3.0, cancel_callback)

        if progress_callback:
            if cancelled:
                progress_callback(0.0, "Đã dừng dịch phụ đề theo yêu cầu.")
            else:
                progress_callback(1.0, f"Đã hoàn thành dịch {total} câu phụ đề.")

        return blocks

    @staticmethod
    def _extract_json_array(content: str, expected_count: int) -> Optional[List[str]]:
        if not content or not content.strip():
            return None
        cleaned = content.strip()
        # Thử phân tích trực tiếp
        candidates = [cleaned]
        fenced = re.findall(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
        candidates.extend(c.strip() for c in fenced if c.strip())

        # Quét mảng ngoặc vuông cân bằng thay vì regex tham lam
        start_idx = cleaned.find("[")
        while start_idx != -1:
            depth = 0
            in_str = False
            escaped = False
            for idx in range(start_idx, len(cleaned)):
                ch = cleaned[idx]
                if escaped:
                    escaped = False
                    continue
                if ch == "\\" and in_str:
                    escaped = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if not in_str:
                    if ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
                        if depth == 0:
                            candidates.append(cleaned[start_idx : idx + 1])
                            break
            start_idx = cleaned.find("[", start_idx + 1)

        for cand in candidates:
            sanitized = re.sub(r",\s*\]", "]", cand)
            try:
                parsed = json.loads(sanitized)
                if isinstance(parsed, list) and len(parsed) == expected_count:
                    if all(isinstance(t, str) and t.strip() for t in parsed):
                        return parsed
            except Exception:
                continue
        return None

    def _translate_batch(
        self,
        texts: List[str],
        source_lang_full: str,
        target_lang_full: str,
        source_lang_iso: str = "auto",
        target_lang_iso: str = "vi",
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[str]:
        if "{source_lang}" in self.custom_prompt or "{target_lang}" in self.custom_prompt:
            try:
                prompt_system = self.custom_prompt.format(source_lang=source_lang_full, target_lang=target_lang_full)
            except Exception:
                prompt_system = (
                    f"You are a professional video subtitle translator.\n"
                    f"Translate the following subtitle lines from {source_lang_full} into natural, fluent {target_lang_full}.\n"
                    f"Keep line counts identical and preserve HTML formatting like <i> or <b>.\n"
                    f"Respond ONLY with a JSON array of translated strings matching the input array order."
                )
        else:
            prompt_system = (
                f"{self.custom_prompt}\n"
                f"Translate from {source_lang_full} into {target_lang_full}.\n"
                f"Respond ONLY with a JSON array of translated strings matching the input array order."
            )

        # Model name alias mapping & normalization
        model_name = self.model.lower().strip()
        model_name = {
            "sonnet": "claude-sonnet-5-6",
            "opus": "claude-opus-5-6",
            "haiku": "claude-haiku-5-5",
            "gemini": DEFAULT_MODELS["Google Gemini"][0],
        }.get(model_name, model_name)

        base_lower = self.api_base.lower()
        is_anthropic = "anthropic.com" in base_lower or (not base_lower or "api.openai.com" in base_lower) and model_name.startswith("claude-")
        is_gemini = "generativelanguage.googleapis.com" in base_lower or (
            ("generativelanguage.googleapis.com" in base_lower or not self.api_base or "api.openai.com" in base_lower)
            and model_name.startswith("gemini")
            and "openrouter.ai" not in base_lower
            and "localhost" not in base_lower
            and "127.0.0.1" not in base_lower
        )

        # Máy chủ tương thích OpenAI phân biệt chữ hoa trong tên mô hình, ví dụ Qwen/Qwen2.5-7B-Instruct
        current_model = model_name if (is_gemini or is_anthropic) else self.model.strip()
        failure: RuntimeError = IncompleteReply("Mô hình trả lời thiếu câu hoặc sai định dạng. Hãy thử mô hình khác.")
        if is_gemini:
            # Direct official Google Gemini REST API Endpoint
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent?key={self.api_key}"
            headers = {"Content-Type": "application/json"}
            combined_prompt = (
                f"{prompt_system}\n\n"
                f"Input subtitle lines JSON array to translate:\n{json.dumps(texts, ensure_ascii=False)}"
            )
            payload = {
                "contents": [{
                    "parts": [{"text": combined_prompt}]
                }],
            }
        elif is_anthropic:
            # Anthropic native /messages endpoint
            base = self.api_base.rstrip('/')
            if not base or "api.openai.com" in base.lower():
                base = "https://api.anthropic.com/v1"
            url = f"{base}/messages" if not base.endswith("/messages") else base
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            payload = {
                "model": current_model,
                "max_tokens": 16000,
                "system": prompt_system,
                "messages": [
                    {"role": "user", "content": json.dumps(texts, ensure_ascii=False)}
                ],
            }
        else:
            # Standard OpenAI-compatible /chat/completions endpoint
            url = f"{self.api_base.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
                headers["x-api-key"] = self.api_key
            payload = {
                "model": current_model,
                "messages": [
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": json.dumps(texts, ensure_ascii=False)},
                ],
            }
            # Mô hình mới của OpenAI, Gemini và Claude từ chối nhiệt độ khác mặc định
            if "api.openai.com" not in base_lower:
                payload["temperature"] = 0.3
        transient_retries = 0
        for attempt in range(4):
            if cancel_callback and cancel_callback() is True:
                return list(texts)
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                )
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    res_json = json.loads(resp.read().decode("utf-8"))

                    content = ""
                    cands = res_json.get("candidates")
                    if isinstance(cands, list) and len(cands) > 0:
                        cand = cands[0] or {}
                        parts = (cand.get("content") or {}).get("parts") or []
                        # Mô hình biết suy luận trả phần suy nghĩ trước, câu trả lời nằm ở các phần sau
                        content = "".join(str(p.get("text") or "") for p in parts
                                          if isinstance(p, dict) and not p.get("thought")).strip()
                    elif isinstance(res_json.get("content"), list) and len(res_json["content"]) > 0:
                        content = "".join(str(b.get("text") or "") for b in res_json["content"]
                                          if isinstance(b, dict)).strip()
                    elif isinstance(res_json.get("choices"), list) and len(res_json["choices"]) > 0:
                        msg = (res_json["choices"][0] or {}).get("message") or {}
                        content = str(msg.get("content") or "").strip()

                    if content:
                        parsed = self._extract_json_array(content, len(texts))
                        if parsed is not None:
                            return parsed
                    failure = IncompleteReply("Mô hình trả lời thiếu câu hoặc sai định dạng. Hãy thử mô hình khác.")
                    if transient_retries < 2:
                        transient_retries += 1
                        if cancel_callback and cancel_callback() is True:
                            return list(texts)
                        _wait(float(transient_retries), cancel_callback)
                        continue
                    break
            except urllib.error.HTTPError as err:
                failure = RuntimeError(_describe_http_error(err))

                if err.code in (429, 500, 502, 503, 504, 529) and attempt < 3:
                    wait_sec = (2 ** attempt) * 2  # 2, 4, 8 giây
                    logger.warning(f"HTTP {err.code} Service Unavailable / Rate Limit for model '{current_model}'. Waiting {wait_sec}s before retry (Attempt {attempt + 1}/4)...")
                    if cancel_callback and cancel_callback() is True:
                        return list(texts)
                    _wait(wait_sec, cancel_callback)
                    continue
                else:
                    logger.warning(f"HTTP Error {err.code} for model '{current_model}': {err}")
                    break
            except Exception as e:
                logger.warning(f"LLM translation request failed for model '{current_model}': {e}")
                failure = RuntimeError("Không kết nối được tới mô hình dịch. Kiểm tra mạng và đường dẫn rồi thử lại.")
                if transient_retries < 2:
                    transient_retries += 1
                    if cancel_callback and cancel_callback() is True:
                        return list(texts)
                    _wait(float(transient_retries), cancel_callback)
                    continue
                break
        raise failure


def _guess_legacy_encodings(raw: bytes) -> tuple:
    """Thứ tự bảng mã nên thử cho tệp không phải Unicode.

    cp1258 đọc được gần như mọi chuỗi byte nên không thể thử trước: phụ đề Trung, Nhật, Hàn sẽ thành chữ rác.
    """
    pairs = []
    lonely = position = 0
    while position < len(raw):
        if raw[position] < 0x80:
            position += 1
        elif position + 1 < len(raw) and raw[position + 1] >= 0x40:
            pairs.append((raw[position], raw[position + 1]))
            position += 2
        else:
            lonely += 1
            position += 1
    total = len(pairs) + lonely
    if not total:
        return ("cp1258",)
    if sum(lead in (0x82, 0x83) for lead, _ in pairs) >= total * 0.3:
        return "cp932", "cp1258"
    high = [lead for lead, trail in pairs if lead >= 0xA1 and trail >= 0xA1]
    if len(high) >= total * 0.8:
        letters = [lead for lead in high if lead >= 0xB0]
        korean = letters and sum(lead <= 0xC8 for lead in letters) >= len(letters) * 0.95
        return ("cp949", "gb18030", "cp1258") if korean else ("gb18030", "cp1258")
    return "cp1258", "gb18030", "cp932"


class SubtitleTranslator:
    """High-level wrapper for Subtitle Translation in Sakai Studio."""

    def __init__(
        self,
        engine: str = "google",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: str = "gpt-4o-mini",
    ):
        self.engine = engine
        if engine in ("gguf", "gguf_local"):
            self.translator: BaseTranslator = LlamaCppTranslator(model_path=model)
        elif engine in ("marian", "local_nmt"):
            self.translator = MarianNMTTranslator(model_name=model if model and "opus-mt" in model else "Helsinki-NLP/opus-mt-en-vi")
        elif engine == "llm":
            self.translator = LLMTranslator(api_key=api_key, api_base=api_base, model=model)
        elif engine == "google":
            self.translator = FreeGoogleTranslator()
        else:
            raise ValueError(f"Công cụ dịch không được hỗ trợ: {engine}")

    @staticmethod
    def _read_text_with_fallback(path: Path) -> str:
        raw = path.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            try:
                return raw.decode("utf-16")
            except UnicodeDecodeError:
                pass
        for enc in ("utf-8-sig", *_guess_legacy_encodings(raw)):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    def translate_file(
        self,
        srt_input_path: str | Path,
        srt_output_path: str | Path,
        source_lang: str = "auto",
        target_lang: str = "vi",
        bilingual: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Path:
        input_path = Path(srt_input_path)
        output_path = Path(srt_output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"SRT file not found: {input_path}")

        content = self._read_text_with_fallback(input_path)
        blocks = parse_srt(content)

        if not blocks:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            return output_path

        translated_blocks = self.translator.translate_blocks(
            blocks,
            source_lang=source_lang,
            target_lang=target_lang,
            progress_callback=progress_callback,
        )

        if bilingual:
            output_content = blocks_to_bilingual_srt(translated_blocks)
        else:
            output_content = blocks_to_srt(translated_blocks, use_translated=True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_content, encoding="utf-8")
        return output_path


def _list_models(url: str, headers: dict) -> list[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "SakaiStudio/1.0", **headers})
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = (data.get("data") or data.get("models") or []) if isinstance(data, dict) else []
    names = []
    for item in items:
        methods = item.get("supportedGenerationMethods")
        name = str(item.get("id") or item.get("name") or "").removeprefix("models/")
        if name and (methods is None or "generateContent" in methods):
            names.append(name)
    return names


def fetch_accessible_models(provider: str, api_key: str, api_base: str = "") -> tuple[bool, list[str], str]:
    """Hỏi máy chủ danh sách mô hình khóa này được dùng. Không kết nối được thì báo đúng như vậy, không coi là khóa hợp lệ."""
    key = api_key.strip()
    if provider == "MarianMT":
        return True, ["Helsinki-NLP/opus-mt-en-vi", "Helsinki-NLP/opus-mt-zh-vi"], "MarianMT sẵn sàng."
    if provider == "GGUF Model":
        return True, ["Tự động quét file .gguf trong models/"], "GGUF sẵn sàng."
    if provider != "Ollama" and not key:
        return False, [], "Chưa nhập khóa API."

    bearer = {"Authorization": f"Bearer {key}"}
    requests = {
        "Google Gemini": ("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000", {"x-goog-api-key": key}),
        "OpenAI": ("https://api.openai.com/v1/models", bearer),
        "Anthropic Claude": ("https://api.anthropic.com/v1/models?limit=1000",
                             {"x-api-key": key, "anthropic-version": "2023-06-01"}),
        "DeepSeek AI": ("https://api.deepseek.com/models", bearer),
        "Ollama": ("http://localhost:11434/api/tags", {}),
        "Custom Endpoint": (f"{api_base.rstrip('/')}/models", bearer),
    }
    if provider not in requests or (provider == "Custom Endpoint" and not api_base):
        return False, [], "Chưa nhập đường dẫn gốc."
    try:
        models = _list_models(*requests[provider])
    except urllib.error.HTTPError as err:
        return False, [], _describe_http_error(err)
    except Exception as err:
        logger.warning("Không lấy được danh sách mô hình của %s: %s", provider, err)
        if provider == "Ollama":
            return False, [], "Ollama chưa chạy trên máy này."
        return False, [], f"Không kết nối được tới {provider}. Kiểm tra mạng rồi thử lại."

    if provider in ("Google Gemini", "OpenAI"):
        wanted = "gemini" if provider == "Google Gemini" else "gpt"
        models = [m for m in models if wanted in m and not NOT_FOR_TEXT.search(m)]
    if not models:
        return False, [], "Không có mô hình nào dùng được." if provider != "Ollama" else "Ollama chưa tải mô hình nào."
    preferred = [m for m in DEFAULT_MODELS.get(provider, []) if m in models]
    models = preferred + [m for m in models if m not in preferred]
    return True, models, f"Tìm thấy {len(models)} mô hình."
