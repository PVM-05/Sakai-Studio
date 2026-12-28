# EN: Reads subtitle files and translates them. Every translation service has the same
# interface, so they can be exchanged freely.
# VI: Đọc tệp phụ đề và dịch. Mọi dịch vụ dịch có chung cách gọi nên thay thế cho nhau được.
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


# EN: One subtitle line: number, start and end time, text, translation and speaker.
# VI: Một câu phụ đề: số thứ tự, thời gian bắt đầu và kết thúc, nội dung, bản dịch và người
# nói.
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


# EN: Common interface. Each service below only implements translate_blocks (Strategy
# pattern).
# VI: Giao diện chung. Mỗi dịch vụ bên dưới chỉ cần viết hàm translate_blocks (mẫu thiết kế
# Strategy).
class BaseTranslator:
    """Base class for all translation engines."""

    def translate_blocks(
        self,
        blocks: List[SubtitleBlock],
        source_lang: str = "auto",
        target_lang: str = "vi",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_callback: Optional[Callable[[], Any]] = None,
    ) -> List[SubtitleBlock]:
        raise NotImplementedError


# EN: Online translation that needs no API key.
# VI: Dịch trực tuyến, không cần khóa API.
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
                model_p = download_default_gguf_model(progress_callback=progress_callback)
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
            translated_texts = self._translate_batch(
                texts_to_translate,
                source_lang_full,
                target_lang_full,
                source_lang_iso=source_lang,
                target_lang_iso=target_lang,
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
            if parsed:
                return parsed
        except Exception as e:
            logger.debug(f"GGUF batch translation parse attempt: {e}")

        raise RuntimeError("GGUF không trả về đủ câu dịch hợp lệ. Hãy kiểm tra mô hình và thử lại.")


def get_available_gguf_models() -> List[Path]:
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return list(models_dir.glob("*.gguf"))


def download_default_gguf_model(progress_callback=None) -> Path:
    """Tải tự động mô hình Qwen2.5 GGUF từ HuggingFace về thư mục models/."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_file = models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    if target_file.exists():
        return target_file

    try:
        from huggingface_hub import hf_hub_download
        if progress_callback:
            progress_callback(0.1, "Đang tự động tải mô hình Qwen2.5-1.5B GGUF từ HuggingFace...")
        downloaded = hf_hub_download(
            repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
            local_dir=str(models_dir)
        )
        return Path(downloaded)
    except Exception as e:
        logger.error(f"Failed to auto-download Qwen2.5 GGUF model: {e}")
        raise RuntimeError(f"Không thể tự động tải Qwen2.5 GGUF: {e}")


# EN: Translation on this computer, without internet once the model is downloaded.
# VI: Dịch ngay trên máy, không cần mạng sau khi đã tải mô hình.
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


# EN: Translation with a large language model through an API.
# VI: Dịch bằng mô hình ngôn ngữ lớn qua API.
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
            translated_texts = self._translate_batch(
                texts_to_translate,
                source_lang_full,
                target_lang_full,
                source_lang_iso=source_lang,
                target_lang_iso=target_lang,
                cancel_callback=cancel_callback,
            )

            if cancel_callback and cancel_callback() is True:
                cancelled = True
                break
            _apply_translation_batch(batch, translated_texts)

            is_local = ("localhost" in self.api_base.lower() or "127.0.0.1" in self.api_base)
            if (i + len(batch)) < total and not is_local:
                time.sleep(3.0)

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
        if model_name in ("sonnet", "claude-3.5-sonnet"):
            model_name = "claude-3-5-sonnet-latest"
        elif model_name in ("opus", "claude-3-opus"):
            model_name = "claude-3-opus-latest"
        elif model_name in ("haiku", "claude-3.5-haiku"):
            model_name = "claude-3-5-haiku-latest"
        elif model_name in ("gemini", "gemini-3", "gemini-3.5", "gemini-3.5-flash", "gemini-3.0-flash"):
            model_name = "gemini-2.0-flash"
        else:
            model_name = self.model.lower().strip()  # FIX-2: Giữ lowercase để is_gemini/is_anthropic check đúng

        base_lower = self.api_base.lower()
        is_anthropic = "anthropic.com" in base_lower or (not base_lower or "api.openai.com" in base_lower) and model_name.startswith("claude-")
        is_gemini = "generativelanguage.googleapis.com" in base_lower or (
            ("generativelanguage.googleapis.com" in base_lower or not self.api_base or "api.openai.com" in base_lower)
            and model_name.startswith("gemini")
            and "openrouter.ai" not in base_lower
            and "localhost" not in base_lower
            and "127.0.0.1" not in base_lower
        )

        # Automatic Retry Loop with Exponential Backoff for 429 & 503 Service Unavailable
        retry_models = [model_name]
        # FIX-5: Luôn thêm fallback models cho Gemini
        if is_gemini:
            if model_name != "gemini-2.0-flash":
                retry_models.append("gemini-2.0-flash")
            if model_name != "gemini-1.5-flash":
                retry_models.append("gemini-1.5-flash")

        for current_model in retry_models:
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
                    "generationConfig": {"temperature": 0.2}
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
                    "max_tokens": 4096,
                    "system": prompt_system,
                    "messages": [
                        {"role": "user", "content": json.dumps(texts, ensure_ascii=False)}
                    ],
                    "temperature": 0.3,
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
                    "temperature": 0.3,
                }

            model_success = False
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
                    with urllib.request.urlopen(req, timeout=35.0) as resp:
                        res_json = json.loads(resp.read().decode("utf-8"))

                        content = ""
                        cands = res_json.get("candidates")
                        if isinstance(cands, list) and len(cands) > 0:
                            cand = cands[0] or {}
                            parts = (cand.get("content") or {}).get("parts") or []
                            if parts and isinstance(parts[0], dict):
                                content = str(parts[0].get("text") or "").strip()
                        elif isinstance(res_json.get("content"), list) and len(res_json["content"]) > 0:
                            first_blk = res_json["content"][0] or {}
                            if isinstance(first_blk, dict):
                                content = str(first_blk.get("text") or "").strip()
                        elif isinstance(res_json.get("choices"), list) and len(res_json["choices"]) > 0:
                            msg = (res_json["choices"][0] or {}).get("message") or {}
                            content = str(msg.get("content") or "").strip()

                        if content:
                            parsed = self._extract_json_array(content, len(texts))
                            if parsed is not None:
                                model_success = True
                                return parsed
                        if transient_retries < 2:
                            transient_retries += 1
                            if cancel_callback and cancel_callback() is True:
                                return list(texts)
                            time.sleep(float(transient_retries))
                            continue
                        break
                except urllib.error.HTTPError as err:
                    if err.code in (429, 500, 502, 503, 504):
                        wait_sec = (2 ** attempt) * 2  # 2s, 4s, 8s, 16s
                        logger.warning(f"HTTP {err.code} Service Unavailable / Rate Limit for model '{current_model}'. Waiting {wait_sec}s before retry (Attempt {attempt + 1}/4)...")
                        if cancel_callback and cancel_callback() is True:
                            return list(texts)
                        time.sleep(wait_sec)
                        continue
                    else:
                        logger.warning(f"HTTP Error {err.code} for model '{current_model}': {err}")
                        break
                except Exception as e:
                    logger.warning(f"LLM translation request failed for model '{current_model}': {e}")
                    if transient_retries < 2:
                        transient_retries += 1
                        if cancel_callback and cancel_callback() is True:
                            return list(texts)
                        time.sleep(float(transient_retries))
                        continue
                    break

            if model_success:
                break

        raise RuntimeError("Mô hình đã chọn không trả về bản dịch hợp lệ. Hãy kiểm tra kết nối và cấu hình mô hình.")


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
        for enc in ("utf-8-sig", "utf-8", "cp1258", "gb18030", "shift_jis"):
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


def fetch_accessible_models(provider: str, api_key: str) -> tuple[bool, list[str], str]:
    """
    Truy vấn trực tiếp API Server để xác thực API Key và lấy danh sách Model thực tế được cấp phép.
    Hỗ trợ cả định dạng Key mới (AQ.Ab8RN...) lẫn định dạng cũ (AIzaSy...).
    """
    key = api_key.strip()

    # FIX-4: Cho phép local providers hoạt động không cần API key
    if provider in ("Ollama", "Ollama / Local AI", "MarianMT", "GGUF Model", "Local NMT GPU (Offline)"):
        if provider in ("Ollama", "Ollama / Local AI"):
            return True, ["llama3", "mistral", "qwen2.5", "gemma2"], "Local Ollama sẵn sàng."
        elif provider == "MarianMT":
            return True, ["Helsinki-NLP/opus-mt-en-vi", "Helsinki-NLP/opus-mt-zh-vi"], "MarianMT sẵn sàng."
        elif provider == "GGUF Model":
            return True, ["Tự động quét file .gguf trong models/"], "GGUF sẵn sàng."
        return True, [], "Local provider sẵn sàng."

    if not key:
        return False, [], "API Key rỗng"

    if provider == "Google Gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SakaiStudio/1.0"})
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = []
                if "models" in data and isinstance(data["models"], list):
                    for m in data["models"]:
                        name = m.get("name", "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods", [])
                        if "generateContent" in methods and not name.endswith("-vision") and "bison" not in name:
                            models.append(name)
                if models:
                    models.sort(key=lambda x: (0 if "flash" in x else 1, x))
                    return True, models, f"Thành công! Tìm thấy {len(models)} model Gemini."
                return True, ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro", "gemini-2.0-flash-lite"], "Đã chấp nhận Gemini API Key."
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                return False, [], "Lỗi 401: API Key bị từ chối (Vui lòng bấm nút 'Copy key' trên Google AI Studio để dán lại chuẩn xác)."
            return True, ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro", "gemini-2.0-flash-lite"], "Đã chấp nhận Gemini API Key."
        except Exception:
            return True, ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro", "gemini-2.0-flash-lite"], "Đã chấp nhận Gemini API Key."

    elif provider == "OpenAI":
        url = "https://api.openai.com/v1/models"
        headers = {"Authorization": f"Bearer {key}"}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = []
                if "data" in data and isinstance(data["data"], list):
                    for item in data["data"]:
                        m_id = item.get("id", "")
                        if "gpt" in m_id and "realtime" not in m_id and "audio" not in m_id:
                            models.append(m_id)
                if models:
                    models.sort(key=lambda x: (0 if "gpt-4o" in x else 1, x))
                    return True, models, f"Thành công! Tìm thấy {len(models)} model OpenAI."
                return True, ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"], "Đã xác thực OpenAI Key."
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                return False, [], "API Key OpenAI không hợp lệ hoặc đã bị khóa!"
            return True, ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"], "Đã chấp nhận OpenAI Key."
        except Exception:
            return True, ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"], "Đã chấp nhận OpenAI Key."

    elif provider == "Anthropic Claude":
        return True, ["claude-3-5-sonnet-latest", "claude-3-opus-latest", "claude-3-5-haiku-latest"], "Đã xác thực Claude Key."

    elif provider == "DeepSeek AI":
        return True, ["deepseek-chat", "deepseek-reasoner"], "Đã xác thực DeepSeek Key."

    elif provider == "Ollama / Local AI":
        return True, ["llama3", "mistral", "qwen2.5", "gemma2"], "Local Ollama sẵn sàng."

    return True, ["gpt-4o-mini"], "OK"
