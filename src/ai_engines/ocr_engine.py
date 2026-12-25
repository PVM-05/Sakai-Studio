# -*- coding: utf-8 -*-
"""
Unified Video OCR Engine cho Sakai Studio.

Module này gom toàn bộ logic OCR đang bị lặp 4 lần ở 4 file UI
vào 1 class duy nhất `VideoOcrEngine`, đảm bảo:
- RapidOCR frame extraction + SequenceMatcher clustering
- Whisper AI speech-to-text fallback (khi không phát hiện chữ trên màn hình)
- TypoMap filter (lọc quảng cáo, sửa lỗi chính tả OCR)
- Safe sub_areas normalization (xử lý mọi format)
- Progress callback support
- Voice separation preprocessing (tách giọng nói cho Whisper chính xác hơn)
"""

from __future__ import annotations

import os
import re
import json
import logging
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Callable, Tuple, Union
from dataclasses import dataclass
from difflib import SequenceMatcher

import cv2
import numpy as np

from src.core.tools.app_data import data_file

logger = logging.getLogger(__name__)


@dataclass
class SubtitleSegment:
    """Một đoạn phụ đề được trích xuất từ video."""
    index: int
    start_frame: int
    end_frame: int
    start_time: str  # SRT timestamp format: HH:MM:SS,mmm
    end_time: str
    text: str
    source: str = "ocr"  # "ocr" hoặc "whisper"
    xmin: int = -1
    xmax: int = -1
    ymin: int = -1
    ymax: int = -1


def frame_to_srt_timestamp(frame: int, fps: float) -> str:
    """Chuyển đổi số khung hình thành timestamp SRT."""
    if fps <= 0:
        fps = 30.0
    total_seconds = frame / fps
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    millis = int((total_seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


_TYPO_MAP_CACHE = {}
_TYPO_MAP_STAMP = None


def typo_map_problem() -> str:
    """Lý do quy tắc lọc chữ không dùng được, hoặc chuỗi rỗng."""
    path = data_file("typoMap.json")
    if not path.exists():
        return ""
    try:
        rules = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        return f"Tệp quy tắc sai cú pháp ở dòng {exc.lineno}, cột {exc.colno}."
    except (OSError, ValueError) as exc:
        return f"Không đọc được tệp quy tắc: {exc}"
    return "" if isinstance(rules, dict) else "Tệp quy tắc phải nằm trong một cặp ngoặc nhọn."


def apply_typo_map(text: str) -> str:
    """Thay thế văn bản theo quy tắc trong typoMap.json. Tệp được đọc lại khi người dùng vừa sửa."""
    global _TYPO_MAP_CACHE, _TYPO_MAP_STAMP
    if not text:
        return ""
    path = data_file("typoMap.json")
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:
        stamp = None
    if stamp != _TYPO_MAP_STAMP:
        _TYPO_MAP_STAMP = stamp
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig")) if stamp else {}
        except (OSError, ValueError) as exc:
            logger.warning("Bỏ qua typoMap.json vì không đọc được: %s", exc)
            loaded = {}
        _TYPO_MAP_CACHE = {k: v for k, v in loaded.items() if isinstance(v, str)} if isinstance(loaded, dict) else {}
    for k, v in _TYPO_MAP_CACHE.items():
        if k:
            text = text.replace(k, v)
    return text.strip()


# Lỗi liên tiếp chừng này lần thì dừng đọc, thay vì chạy hết video rồi báo không có phụ đề
MAX_FAILED_READS = 10


class VideoOcrEngine:
    """
    Unified OCR Engine dùng chung cho tất cả các tab UI.
    
    Tính năng:
    - RapidOCR frame-by-frame subtitle detection
    - SequenceMatcher clustering để gộp các khung hình có cùng text
    - Whisper AI speech-to-text fallback
    - TypoMap post-processing filter
    - Voice separation preprocessing cho Whisper
    - Safe sub_areas normalization
    
    Usage:
        engine = VideoOcrEngine(ocr_mode="auto", use_whisper_fallback=True, use_typo_map=True)
        segments = engine.extract_subtitles(
            video_path="video.mp4",
            sub_areas=[(0.7, 0.95, 0.05, 0.95)],
            progress_callback=lambda pct, msg: print(f"{pct}% - {msg}")
        )
    """

    def __init__(
        self,
        ocr_mode: str = "auto",
        ocr_lang: str = "auto",
        use_typo_map: bool = True,
        use_whisper_fallback: bool = True,
        use_voice_separation: bool = False,
        similarity_threshold: float = 0.7,
        default_crop_ratio: float = 0.65,
    ):
        self.ocr_mode = ocr_mode
        self.ocr_lang = ocr_lang
        self.use_typo_map = use_typo_map
        self.use_whisper_fallback = use_whisper_fallback
        self.use_voice_separation = use_voice_separation
        self.similarity_threshold = similarity_threshold
        self.default_crop_ratio = default_crop_ratio
        self._is_stopped = False
        self.problem = ""  # Lý do không đọc được chữ, để màn hình không báo nhầm là video không có phụ đề
    def stop(self):
        """Dừng quá trình trích xuất."""
        self._is_stopped = True

    def reset(self):
        """Reset trạng thái để chạy lại."""
        self._is_stopped = False
        self.problem = ""
    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def extract_subtitles(
        self,
        video_path: str,
        sub_areas: Optional[Union[list, tuple]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[SubtitleSegment]:
        """
        Trích xuất phụ đề từ video bằng OCR + optional Whisper fallback.
        
        Args:
            video_path: Đường dẫn tới tệp video.
            sub_areas: Vùng quét phụ đề. Hỗ trợ mọi format:
                - None / [] → Quét vùng mặc định (bottom 35%)
                - (ymin, ymax, xmin, xmax) → Single tuple (normalized 0..1 hoặc pixel)
                - [(ymin, ymax, xmin, xmax)] → List of tuples
            progress_callback: Callback(percentage: float, message: str)
            
        Returns:
            List[SubtitleSegment]: Danh sách các đoạn phụ đề phát hiện được.
        """
        self.reset()
        
        if not video_path or not os.path.exists(video_path):
            return []

        try:
            from src.core.tools.common_tools import get_readable_path
            readable_path = get_readable_path(video_path)
        except Exception:
            readable_path = video_path
        cap = cv2.VideoCapture(readable_path)
        if not cap.isOpened():
            self.problem = "Không mở được video."
            return []

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

            # Normalize sub_areas (giữ toàn bộ các vùng chọn)
            areas_list = self._normalize_sub_areas_list(sub_areas, width, height)
            ymin, ymax, xmin, xmax = areas_list[0]

            # Load RapidOCR
            ocr = self._load_ocr_engine()
            if ocr is None:
                self.problem = "Chưa cài bộ đọc chữ."

            # Determine sample step based on mode
            sample_step = self._get_sample_step(fps)

            # Phase 1: OCR Frame Extraction
            if progress_callback:
                progress_callback(0.0, "Đang khởi động nhận diện phụ đề OCR...")

            items = self._ocr_frame_loop(
                cap, ocr, fps, total_frames, width, height,
                ymin, ymax, xmin, xmax, sample_step, progress_callback,
                areas_list=areas_list,
            )
        finally:
            cap.release()

        if self._is_stopped:
            return []

        # Phase 2: Whisper AI Fallback (nếu OCR không phát hiện được gì)
        if not items and self.use_whisper_fallback:
            if progress_callback:
                progress_callback(50.0, "Không phát hiện chữ trên màn hình. Đang dùng Whisper AI trích xuất từ giọng nói...")
            whisper_items = self._run_whisper_fallback(video_path, fps)
            if whisper_items:
                items = whisper_items
                self.problem = ""

        if self._is_stopped:
            return []

        # Phase 3: Build SubtitleSegment list
        segments: List[SubtitleSegment] = []
        for idx, item in enumerate(items, 1):
            sf = item["start_frame"]
            ef = item["end_frame"]
            segments.append(SubtitleSegment(
                index=idx,
                start_frame=sf,
                end_frame=ef,
                start_time=frame_to_srt_timestamp(sf, fps),
                end_time=frame_to_srt_timestamp(ef, fps),
                text=item["text"],
                source=item.get("source", "ocr"),
            ))

        if progress_callback:
            progress_callback(100.0, f"Hoàn thành! Phát hiện {len(segments)} câu phụ đề.")

        return segments

    # =========================================================================
    # PRIVATE: sub_areas normalization
    # =========================================================================

    def _normalize_single_area(self, area, width: int, height: int) -> Optional[tuple]:
        if not isinstance(area, (list, tuple)) or len(area) != 4:
            return None
        if not all(isinstance(v, (int, float)) for v in area):
            return None
        y1, y2, x1, x2 = [float(v) for v in area]
        is_norm = all(0.0 <= v <= 1.0 for v in (y1, y2, x1, x2)) and (
            any(isinstance(v, float) for v in area) or max(y1, y2, x1, x2) <= 1.0
        )
        if is_norm:
            ymin, ymax = int(round(y1 * height)), int(round(y2 * height))
            xmin, xmax = int(round(x1 * width)), int(round(x2 * width))
        else:
            ymin, ymax, xmin, xmax = int(round(y1)), int(round(y2)), int(round(x1)), int(round(x2))
        ymin, ymax = min(ymin, ymax), max(ymin, ymax)
        xmin, xmax = min(xmin, xmax), max(xmin, xmax)
        ymin = max(0, min(ymin, height))
        ymax = max(0, min(ymax, height))
        xmin = max(0, min(xmin, width))
        xmax = max(0, min(xmax, width))
        if ymax <= ymin or xmax <= xmin:
            return None
        return ymin, ymax, xmin, xmax

    def _normalize_sub_areas_list(self, sub_areas, width: int, height: int) -> list:
        """Chuẩn hóa toàn bộ danh sách sub_areas thành danh sách (ymin, ymax, xmin, xmax)."""
        default_y = max(0, min(height - 1, int(round(height * float(getattr(self, 'default_crop_ratio', 0.65))))))
        default_box = (default_y, height, 0, width)
        if not sub_areas or (isinstance(sub_areas, (list, tuple)) and len(sub_areas) == 0):
            return [default_box]
        if isinstance(sub_areas, (list, tuple)) and len(sub_areas) == 4 and all(isinstance(v, (int, float)) for v in sub_areas):
            norm = self._normalize_single_area(sub_areas, width, height)
            return [norm] if norm else [default_box]
        results = []
        if isinstance(sub_areas, (list, tuple)):
            for area in sub_areas:
                norm = self._normalize_single_area(area, width, height)
                if norm:
                    results.append(norm)
        return results if results else [default_box]

    def _normalize_sub_areas(self, sub_areas, width: int, height: int) -> tuple:
        """
        Chuẩn hóa mọi format sub_areas thành (ymin, ymax, xmin, xmax) pixel.
        """
        return self._normalize_sub_areas_list(sub_areas, width, height)[0]

    # =========================================================================
    # PRIVATE: OCR Engine Loading
    # =========================================================================

    def _resolve_paddle_lang(self) -> str:
        """Ánh xạ mã ngôn ngữ người dùng chọn sang mã ngôn ngữ chuẩn của PaddleOCR."""
        raw = str(self.ocr_lang or "auto").strip().lower()
        lang_map = {
            "auto": "ch",
            "zh": "ch",
            "zh-cn": "ch",
            "zh-tw": "chinese_cht",
            "ch": "ch",
            "en": "en",
            "vi": "vi",
            "ja": "japan",
            "japan": "japan",
            "ko": "korean",
            "korean": "korean",
            "fr": "fr",
            "de": "german",
            "german": "german",
            "ru": "ru",
            "es": "es",
        }
        return lang_map.get(raw, "ch")

    def _load_ocr_engine(self):
        """Load OCR engine dựa trên cấu hình (RapidOCR, PaddleX hoặc PaddleOCR)."""
        from src.core.config import config
        from src.core.tools.constant import SubtitleDetectMode
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        paddle_lang = self._resolve_paddle_lang()
        
        if mode_val == SubtitleDetectMode.PADDLE_OCR.value:
            # PaddleOCR cổ điển: dùng build_paddleocr không truyền model dir
            from src.ai_engines.paddle_compat import build_paddleocr
            try:
                paddle_engine = build_paddleocr(
                    lang=paddle_lang,
                    device="gpu" if config.hardwareAcceleration.value else "cpu",
                )
                logger.info(f"Main OCR khởi tạo với PaddleOCR (ngôn ngữ: {paddle_lang})")
                return paddle_engine
            except Exception as e:
                logger.error(f"Lỗi khởi tạo PaddleOCR: {e}. Đang chuyển sang RapidOCR.")
        elif mode_val not in (SubtitleDetectMode.RAPID_OCR.value, SubtitleDetectMode.NONE.value):
            # PaddleX (PP-OCRv5 Mobile hoặc Server)
            from src.ai_engines.paddle_compat import build_paddleocr
            from src.core.tools.model_config import ModelConfig
            model_config = ModelConfig()
            try:
                paddle_engine = build_paddleocr(
                    lang=paddle_lang,
                    device="gpu" if config.hardwareAcceleration.value else "cpu",
                    text_detection_model_dir=model_config.DET_MODEL_DIR,
                    text_recognition_model_dir=model_config.REC_MODEL_DIR,
                )
                logger.info(f"Main OCR khởi tạo với PaddleX (ngôn ngữ: {paddle_lang})")
                return paddle_engine
            except Exception as e:
                logger.error(f"Lỗi khởi tạo PaddleX: {e}. Đang chuyển sang RapidOCR.")
        
        # Dự phòng hoặc chọn RapidOCR: tự dùng GPU, chỉ chuyển sang CPU khi hết bộ nhớ đồ họa
        try:
            import rapidocr  # noqa: F401
        except ImportError:
            logger.warning("RapidOCR không khả dụng. OCR sẽ bị bỏ qua.")
            return None
        from src.ai_engines.text_reader import TextReader
        return TextReader()

    def _get_sample_step(self, fps: float) -> int:
        """Tính bước nhảy mẫu theo chế độ OCR."""
        if self.ocr_mode == "fast":
            return max(6, int(fps / 2))
        elif self.ocr_mode == "precise":
            return max(2, int(fps / 5))
        else:  # auto
            return max(4, int(fps / 3))

    # =========================================================================
    # PRIVATE: OCR Frame Loop
    # =========================================================================

    def _ocr_frame_loop(
        self, cap, ocr, fps, total_frames, width, height,
        ymin, ymax, xmin, xmax, sample_step,
        progress_callback,
        areas_list: Optional[list] = None,
    ) -> list:
        """Vòng lặp OCR chính trên các khung hình video."""
        if ocr is None:
            return []
        current_frame = 0
        readings = {}  # Các cách đọc của câu đang hiện và số lần gặp
        active_text = ""
        start_frame = 0
        end_frame = 0
        missed = False
        self._failed_reads = 0
        items = []

        def close_line():
            items.append({
                "start_frame": start_frame,
                "end_frame": end_frame,
                "text": active_text,
                "source": "ocr"
            })
        regions = areas_list if areas_list else [(ymin, ymax, xmin, xmax)]

        while cap.isOpened() and not self._is_stopped:
            if sample_step > 1 and (current_frame % sample_step) != 0:
                if not cap.grab():
                    break
                current_frame += 1
                continue
            ret, frame = cap.read()
            if not ret:
                break
            current_frame += 1

            if total_frames > 0 and progress_callback:
                pct = (current_frame / total_frames) * 95  # Reserve 5% for post-processing
                progress_callback(pct, f"Đang nhận diện OCR khung hình {current_frame}/{total_frames}...")

            # Crop từng vùng phụ đề và ghép kết quả duy nhất
            region_texts = []
            for r_ymin, r_ymax, r_xmin, r_xmax in regions:
                crop = frame[max(0, r_ymin):min(height, r_ymax), max(0, r_xmin):min(width, r_xmax)]
                t = self._ocr_single_frame(ocr, crop)
                if t and t not in region_texts:
                    region_texts.append(t)
            detected_text = "\n".join(region_texts)
            if self._failed_reads >= MAX_FAILED_READS:
                self.problem += f" Đã dừng đọc ở giây {int(current_frame / fps)}."
                break

            # Apply typo map if enabled
            if detected_text and self.use_typo_map:
                detected_text = apply_typo_map(detected_text)

            # Clustering logic with SequenceMatcher
            shown = current_frame - 1  # current_frame đã tăng sau khi đọc
            max_end = min(total_frames, shown + sample_step) if total_frames > 0 else (shown + sample_step)
            if detected_text:
                same = active_text and self._text_similarity(active_text, detected_text) >= self.similarity_threshold
                if not same:
                    if active_text:
                        close_line()
                    readings = {}
                    start_frame = shown
                readings[detected_text] = readings.get(detected_text, 0) + 1
                # Cách đọc gặp nhiều nhất đáng tin hơn một lần đọc thừa ký tự, bằng nhau thì lấy câu dài hơn
                active_text = max(readings, key=lambda text: (readings[text], len(text)))
                end_frame = max_end
                missed = False
            elif active_text and not missed:
                missed = True  # Trượt đúng một lần đọc thì chưa coi là hết câu, tránh cắt đôi phụ đề
            elif active_text:
                close_line()
                active_text = ""
        if active_text:
            close_line()
        if items and self._failed_reads < MAX_FAILED_READS:
            self.problem = ""
        return items

    def _ocr_single_frame(self, ocr, crop: np.ndarray) -> str:
        """OCR trên một crop image duy nhất."""
        if ocr is None or crop.size == 0:
            return ""
        if crop.std() < 1.0:
            return ""
        try:
            from src.core.config import config
            from src.core.tools.constant import SubtitleDetectMode
            mode = config.subtitleDetectMode.value
            mode_val = mode.value if hasattr(mode, 'value') else str(mode)
            
            conf_thresh = 0.5
            try:
                cfg_th = getattr(config, "ocrConfidenceThreshold", None)
                if cfg_th is not None and getattr(cfg_th, "value", None) is not None:
                    conf_thresh = max(0.3, min(0.9, float(cfg_th.value)))
            except Exception:
                conf_thresh = 0.5

            if mode_val != SubtitleDetectMode.RAPID_OCR.value and (hasattr(ocr, "predict") or hasattr(ocr, "ocr")):
                from src.ai_engines.paddle_compat import extract_paddle_text
                entries = extract_paddle_text(ocr, crop, threshold=conf_thresh)
                lines = [txt.strip() for _, txt, _ in entries if txt and str(txt).strip()]
            else:
                res = ocr(crop)
                lines = []
                if res:
                    # RapidOCR format
                    if hasattr(res, "txts") and res.txts is not None:
                        scores = getattr(res, "scores", None)
                        for idx, txt in enumerate(res.txts):
                            if not txt:
                                continue
                            if scores is not None and idx < len(scores):
                                try:
                                    if float(scores[idx]) < conf_thresh:
                                        continue
                                except (TypeError, ValueError):
                                    pass
                            lines.append(str(txt).strip())
                    elif isinstance(res, (list, tuple)) and len(res) > 0 and res[0]:
                        for item in res[0]:
                            if item and len(item) > 1 and item[1]:
                                if len(item) >= 3 and item[2] is not None:
                                    try:
                                        if float(item[2]) < conf_thresh:
                                            continue
                                    except (TypeError, ValueError):
                                        pass
                                lines.append(str(item[1]).strip())
                            
            self._failed_reads = 0
            return " ".join(lines).strip()
        except Exception as e:
            from src.ai_engines.text_reader import TextReader, out_of_memory
            if out_of_memory(e) and not isinstance(ocr, TextReader):
                if getattr(self, "_spare_reader", None) is None:
                    logger.warning("Hết bộ nhớ đồ họa khi đọc phụ đề, chuyển sang bộ đọc dự phòng.")
                    self._spare_reader = TextReader()
                return self._ocr_single_frame(self._spare_reader, crop)
            self._failed_reads = getattr(self, "_failed_reads", 0) + 1
            if self._failed_reads == 1:
                logger.warning(f"Lỗi khi đọc chữ trong khung hình: {e}")
            self.problem = f"Bộ đọc chữ gặp lỗi: {e}"
        return ""

    def _text_similarity(self, s1: str, s2: str) -> float:
        """Tính độ tương đồng giữa 2 chuỗi text."""
        if not s1 or not s2:
            return 0.0
        if s1 == s2:
            return 1.0
            
        # 1. Sử dụng Levenshtein distance nếu có sẵn, ngược lại dùng SequenceMatcher
        try:
            import Levenshtein
            dist = Levenshtein.distance(s1, s2)
            max_len = max(len(s1), len(s2))
            ratio = 1.0 - (dist / max_len) if max_len > 0 else 0.0
        except ImportError:
            ratio = SequenceMatcher(None, s1, s2).ratio()
            
        # 2. Tăng điểm (boost) nếu một chuỗi nằm hoàn toàn trong chuỗi kia
        # Hữu ích khi OCR bị sót 1-2 từ ở đầu/cuối khung hình.
        if len(s1) > 3 and len(s2) > 3:
            if s1 in s2 or s2 in s1:
                ratio = max(ratio, 0.85)
                
        return ratio

    # =========================================================================
    # PRIVATE: Whisper AI Fallback
    # =========================================================================

    def _resolve_whisper_lang(self) -> Optional[str]:
        """Ánh xạ mã ngôn ngữ người dùng chọn sang mã ISO-639-1 chuẩn cho Whisper."""
        raw = str(self.ocr_lang or "auto").strip().lower()
        whisper_map = {
            "auto": None,
            "ch": "zh",
            "zh": "zh",
            "zh-cn": "zh",
            "zh-tw": "zh",
            "chinese_cht": "zh",
            "japan": "ja",
            "ja": "ja",
            "korean": "ko",
            "ko": "ko",
            "german": "de",
            "de": "de",
            "en": "en",
            "vi": "vi",
            "fr": "fr",
            "ru": "ru",
            "es": "es",
        }
        return whisper_map.get(raw, raw if len(raw) == 2 else None)

    def _run_whisper_fallback(self, video_path: str, fps: float) -> Optional[list]:
        """Chạy Whisper AI speech-to-text khi OCR không phát hiện được chữ."""
        try:
            from src.ai_engines import whisper_fallback as _wf
        except ImportError:
            try:
                from backend import whisper_fallback as _wf
            except ImportError:
                logger.info("whisper_fallback module không khả dụng.")
                return None

        temp_dir = None
        try:
            temp_dir = tempfile.mkdtemp(prefix="vsr_ocr_engine_whisper_")
            
            # Tách âm thanh từ video
            audio_path = _wf.extract_audio_to_temp(video_path, temp_dir)
            if not audio_path:
                return None

            # Optional: Tách giọng nói trước khi chạy Whisper (cải thiện chất lượng)
            if self.use_voice_separation:
                separated_path = self._separate_vocals(audio_path, temp_dir)
                if separated_path:
                    audio_path = separated_path

            # Chạy Whisper
            lang = self._resolve_whisper_lang()
            segments = _wf.run_whisper_segments(audio_path, model_size="tiny", language=lang)

            if not segments:
                return None

            items = []
            for s_sec, e_sec, txt in segments:
                clean_txt = txt.strip()
                if self.use_typo_map:
                    clean_txt = apply_typo_map(clean_txt)
                if clean_txt:
                    items.append({
                        "start_frame": int(s_sec * fps),
                        "end_frame": int(e_sec * fps),
                        "text": clean_txt,
                        "source": "whisper"
                    })
            return items if items else None

        except Exception as e:
            logger.warning(f"Whisper fallback error: {e}")
            return None
        finally:
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

    # =========================================================================
    # PRIVATE: Voice Separation
    # =========================================================================

    def _separate_vocals(self, audio_path: str, temp_dir: str) -> Optional[str]:
        """
        Tách giọng nói (vocals) từ file âm thanh.
        Sử dụng FFmpeg hoặc backend/voice_separator.py nếu có.
        """
        try:
            from src.ai_engines.voice_separator import VoiceSeparator
            separator = VoiceSeparator()
            output_path = os.path.join(temp_dir, "vocals.wav")
            success = separator.separate(audio_path, output_path)
            if success and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                logger.info(f"Voice separation thành công: {output_path}")
                return output_path
        except ImportError:
            logger.info("voice_separator module không khả dụng. Bỏ qua tách giọng nói.")
        except Exception as e:
            logger.warning(f"Voice separation error: {e}")
        return None
