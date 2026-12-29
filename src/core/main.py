# EN: Subtitle removal engine used by the graphical interface. It finds the text, fills the
# background behind it and writes a new video. The command-line version is a separate engine
# in core/processor.py.
# VI: Bộ xóa phụ đề dùng cho giao diện. Bộ này tìm chữ, phục hồi nền phía sau và ghi video
# mới. Bản dòng lệnh là một bộ riêng nằm trong core/processor.py.
import gc
try:
    import torch
except ImportError:
    torch = None
import shutil
import traceback
import subprocess
import os
import sys

from src.core.utils.logger import get_logger

logger = get_logger()

from pathlib import Path
import threading
import cv2
from functools import cached_property

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bisect import bisect_left
from src.core.config import *
from src.core.tools.constant import InpaintMode, SubtitleDetectMode
from src.core.tools.hardware_accelerator import HardwareAccelerator
from src.core.tools.common_tools import is_video_or_image, is_image_file, get_readable_path, read_image
try:
    from src.ai_engines.inpaint.sttn_auto_inpaint import STTNAutoInpaint
except ImportError:
    STTNAutoInpaint = None
try:
    from src.ai_engines.inpaint.sttn_det_inpaint import STTNDetInpaint
except ImportError:
    STTNDetInpaint = None
try:
    from src.ai_engines.inpaint.lama_inpaint import LamaInpaint
except ImportError:
    LamaInpaint = None
from src.ai_engines.inpaint.opencv_inpaint import OpenCVInpaint
from src.ai_engines.text_reader import card_free_mb
try:
    from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint
except ImportError:
    PropainterInpaint = None
from src.ai_engines.translator import SubtitleTranslator, SubtitleBlock
from src.core.tools.subtitle_exporter import SubtitleExporter
from src.core.tools.inpaint_tools import create_mask, batch_generator, expand_frame_ranges, apply_temporal_smoothing, create_stroke_mask, create_combined_mask, is_frame_number_in_ab_sections
from src.core.tools.model_config import ModelConfig
from src.core.tools.ffmpeg_cli import FFmpegCLI
from src.core.tools.subtitle_detect import SubtitleDetect
from src.core.tools.subtitle_cache import build_subtitle_cache_key, load_cached_subtitle_map, save_cached_subtitle_map
from src.core.tools.video_io import (
    FramePrefetcher,
    FFmpegVideoWriter,
    probe_video_color_metadata,
    build_color_metadata_ffmpeg_args,
)
import tempfile
import multiprocessing
import time
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable
import numpy as np

# EN: Keeps loaded AI models for reuse, because loading is slow. A model is released when its
# parameters change, to save GPU memory.
# VI: Giữ các mô hình AI đã nạp để dùng lại vì việc nạp khá chậm. Mô hình được giải phóng khi
# tham số thay đổi để tiết kiệm bộ nhớ đồ họa.
class ModelCacheManager:
    _cache = {}

    @classmethod
    def get_model(cls, model_type, loader_fn, param_key=None):
        # Hủy phiên bản cũ của cùng model nếu tham số thay đổi (để tiết kiệm VRAM)
        if model_type in cls._cache and cls._cache[model_type]['param_key'] != param_key:
            logger.info(f"[ModelCacheManager] Giải phóng model '{model_type}' VRAM cũ do đổi tham số...")
            del cls._cache[model_type]
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        if model_type not in cls._cache:
            logger.info(f"[ModelCacheManager] Nạp mới model '{model_type}' với tham số {param_key}...")
            cls._cache[model_type] = {
                'model': loader_fn(),
                'param_key': param_key
            }
        else:
            logger.info(f"[ModelCacheManager] Tái sử dụng model '{model_type}' từ cache!")
        return cls._cache[model_type]['model']

    @classmethod
    def evict(cls, model_type: str):
        """Giải phóng một mô hình cụ thể khỏi bộ nhớ đệm và thu hồi VRAM."""
        if model_type in cls._cache:
            del cls._cache[model_type]
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def clear(cls):
        cls._cache.clear()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

def has_audio_stream(video_path: str) -> bool:
    """
    Kiểm tra tệp video có chứa luồng âm thanh hợp lệ hay không bằng ffprobe hoặc ffmpeg.
    """
    if not video_path or not os.path.exists(video_path) or is_image_file(str(video_path)):
        return False

    try:
        ffprobe_path = FFmpegCLI.instance().ffprobe_path
        if ffprobe_path:
            proc = subprocess.run(
                [
                    ffprobe_path,
                    "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=codec_type",
                    "-of", "csv=p=0",
                    video_path,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0:
                return "audio" in (proc.stdout or "").lower()
    except Exception:
        pass

    try:
        ffmpeg_path = FFmpegCLI.instance().ffmpeg_path
        if ffmpeg_path:
            proc = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-i", video_path],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
            )
            stderr_text = (proc.stderr or "").lower()
            return "stream #" in stderr_text and "audio:" in stderr_text
    except Exception:
        pass

    return False


# EN: Checks that the exported file can be decoded and has the expected frames and audio. A
# job is only successful after this check.
# VI: Kiểm tra tệp xuất ra đọc được, đủ khung hình và âm thanh. Chỉ khi qua bước này công việc
# mới được coi là thành công.
def verify_media_output(
    output_path: str,
    is_picture: bool = False,
    expected_frames: int = 0,
    expected_fps: float = 0.0,
    require_audio: bool = False,
) -> bool:
    """
    Xác minh tệp đầu ra hình ảnh hoặc video tồn tại, có dung lượng > 0, giải mã được khung hình đầu/cuối,
    đạt số lượng khung hình kỳ vọng và bảo toàn luồng âm thanh khi được yêu cầu.
    """
    if not output_path or not os.path.exists(output_path):
        return False
    try:
        if os.path.getsize(output_path) <= 0:
            return False
    except OSError:
        return False

    if is_picture:
        try:
            img = read_image(output_path)
            return img is not None and img.size > 0
        except Exception:
            return False

    cap = cv2.VideoCapture(get_readable_path(output_path))
    try:
        if not cap.isOpened():
            return False
        ret, frame = cap.read()
        if not (ret and frame is not None and frame.size > 0):
            return False

        if expected_fps > 0:
            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if actual_fps <= 0.0:
                return False

        if expected_frames > 0:
            actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5)
            tolerance = max(2, int(round(expected_frames * 0.05)))
            min_required_frames = max(1, expected_frames - tolerance)
            if actual_frames > 0 and actual_frames < min_required_frames:
                return False

            target_tail = max(0, (actual_frames if actual_frames > 0 else expected_frames) - 1)
            if target_tail > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_tail)
                ret_tail, tail_frame = cap.read()
                if not (ret_tail and tail_frame is not None and tail_frame.size > 0):
                    # Dự phòng đọc tuần tự nếu container không hỗ trợ seek chính xác
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    decoded_count = 0
                    last_valid = False
                    while decoded_count <= expected_frames + tolerance:
                        ok, frm = cap.read()
                        if not ok:
                            break
                        if frm is not None and frm.size > 0:
                            decoded_count += 1
                            last_valid = True
                    if not last_valid or decoded_count < min_required_frames:
                        return False
    except Exception:
        return False
    finally:
        cap.release()

    if require_audio and not has_audio_stream(output_path):
        return False

    return True


# EN: Processes one image or video. Main steps: detect text, build masks, restore the
# background, merge the original audio, verify.
# VI: Xử lý một ảnh hoặc video. Các bước chính: tìm chữ, tạo mặt nạ, phục hồi nền, ghép âm
# thanh gốc, kiểm tra.
class GUISubtitleRemover:
    def __init__(self, vd_path, gui_mode=False, callback=None, cached_sub_list=None):
        self.callback = callback
        self._static_noise_map = None
        self.lock = threading.RLock()
        # EN: Subtitle regions selected by the user
        # VI: Các vùng phụ đề người dùng đã chọn
        self.sub_areas = []
        self.protected_areas = []
        self.strokes = []
        self.tracked_sub_list = {}
        self.moving_tracking = None
        self.run_status = "pending"
        self.tracking_report = None
        self.audio_merge_failed = False
        self.vram_fallback_used = False
        # EN: True when started from the interface, which needs a preview
        # VI: True khi chạy từ giao diện, vì cần gửi ảnh xem trước
        self.gui_mode = gui_mode
        self.hardware_accelerator = HardwareAccelerator.instance()
        self.hardware_accelerator.set_enabled(config.hardwareAcceleration.value)
        self.model_config = ModelConfig()
        self.is_picture = is_image_file(str(vd_path))
        self.video_path = vd_path
        self.source_has_audio = False if self.is_picture else has_audio_stream(self.video_path)
        self.video_cap = None
        if self.is_picture:
            img0 = read_image(get_readable_path(vd_path))
            img_h, img_w = (img0.shape[0], img0.shape[1]) if img0 is not None else (0, 0)
            self.frame_count = 1
            self.fps = 25.0
            self.size = (img_w, img_h)
            self.mask_size = (img_h, img_w)
            self.frame_height = img_h
            self.frame_width = img_w
            self.color_metadata = {}
            self.video_temp_file = None
            self.video_writer = None
        else:
            self.video_cap = cv2.VideoCapture(get_readable_path(vd_path))
            self.frame_count = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5)
            self.fps = self.video_cap.get(cv2.CAP_PROP_FPS)
            self.size = (int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.mask_size = (int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            self.frame_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.frame_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            # Đọc thông số không gian màu gốc để bảo toàn khi xuất tệp
            self.color_metadata = {}
            if getattr(config, 'preserveColorMetadata', None) and config.preserveColorMetadata.value:
                self.color_metadata = probe_video_color_metadata(get_readable_path(vd_path))
            # EN: Temporary file. delete=True causes "permission denied" on Windows
            # VI: Tệp tạm. Trên Windows, delete=True gây lỗi "permission denied"
            self.video_temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
            self.video_temp_file.close() # Đóng ngay để giải phóng lock trên Windows, cho phép FFmpeg ghi vào
            # EN: Video writer. FFmpeg libx264 gives better quality and smaller files than
            # mp4v
            # VI: Bộ ghi video. FFmpeg libx264 cho chất lượng tốt hơn và tệp nhỏ hơn mp4v
            try:
                self.video_writer = FFmpegVideoWriter(
                    get_readable_path(self.video_temp_file.name),
                    self.fps,
                    self.size,
                    color_metadata=self.color_metadata,
                )
            except Exception:
                self.video_writer = cv2.VideoWriter(get_readable_path(self.video_temp_file.name), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, self.size)
        self.vd_name = Path(self.video_path).stem
        self.video_out_path = os.path.abspath(os.path.join(os.path.dirname(self.video_path), f'{self.vd_name}_no_sub.mp4'))
        self.ext = os.path.splitext(vd_path)[-1]
        if self.is_picture:
            pic_dir = os.path.join(os.path.dirname(self.video_path), 'no_sub')
            if not os.path.exists(pic_dir):
                os.makedirs(pic_dir)
            self.video_out_path = os.path.join(pic_dir, f'{self.vd_name}{self.ext}')

        self.progress_total = 0
        self.progress_remover = 0
        self.isFinished = False
        # EN: True once the original audio is in the cleaned video
        # VI: True khi âm thanh gốc đã được ghép vào video đã xóa chữ
        self.is_successful_merged = False
        self.progress_listeners = []
        # Điều tiết tần suất cập nhật giao diện để tránh tràn hàng đợi và nghẽn luồng chính
        self._last_preview_emit_ts = 0.0
        self._preview_min_interval = 0.25
        self._preview_max_width = 480
        self._last_progress_emit_ts = 0.0
        self._last_progress_value = -1
        self._progress_min_interval = 0.25
        self.ab_sections = None
        self.cached_sub_list = cached_sub_list
        self.last_sub_list = None

    @staticmethod
    def _release_detect_cache():
        """Giải phóng bộ nhớ đệm OCR sau khi dò phụ đề xong trước khi nạp mô hình phục hồi nền."""
        gc.collect()
        try:
            # Cache cleanup must not initialize an unused OCR runtime.
            paddle = sys.modules.get('paddle')
            if hasattr(paddle, 'device') and hasattr(paddle.device, 'cuda'):
                paddle.device.cuda.empty_cache()
        except Exception:
            pass
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _strokes_only(self) -> bool:
        """Người dùng chỉ tô cọ, không khoanh vùng: chỉ xóa đúng phần đã tô, giống bản xem trước."""
        return not getattr(self, 'sub_areas', None) and self._has_positive_strokes()

    def _get_subtitle_map(self, sub_detector, use_disk_cache=None):
        if self._strokes_only():
            return {}
        cached = getattr(self, 'cached_sub_list', None)
        if cached is not None and len(cached) > 0:
            self.append_output("Sử dụng bản đồ phụ đề đã dò từ lần xử lý trước...")
            self.last_sub_list = cached
            return dict(cached) if isinstance(cached, dict) else cached

        if use_disk_cache is None:
            use_disk_cache = (
                os.environ.get("SAKAI_TESTING") != "1"
                and os.environ.get("SAKAI_DISABLE_SUB_CACHE") != "1"
            )

        cache_key = None
        if use_disk_cache and not getattr(self, 'is_picture', False):
            d_mode = getattr(getattr(config, 'subtitleDetectMode', None), 'value', 'default')
            d_mode = getattr(d_mode, 'value', d_mode)
            m_type = getattr(getattr(config, 'maskType', None), 'value', 'stroke')
            o_mode = getattr(getattr(config, 'ocrMode', None), 'value', 'auto')
            cache_key = build_subtitle_cache_key(
                getattr(self, 'video_path', ''),
                getattr(self, 'sub_areas', []),
                str(d_mode),
                str(m_type),
                str(o_mode),
                language=config.ocrLanguage.value,
                filtering=config.ocrFilter.value,
                ab_sections=getattr(self, 'ab_sections', None),
                tolerance=(
                    config.subtitleAreaPixelToleranceXPixel.value,
                    config.subtitleAreaPixelToleranceYPixel.value,
                ),
            )
            if cache_key:
                disk_cached = load_cached_subtitle_map(cache_key)
                if disk_cached:
                    self.append_output("[Bộ nhớ đệm] Đã nạp lại bản đồ phụ đề đã quét trước đó, bỏ qua bước quét lại.")
                    if hasattr(self, 'report_detect_progress'):
                        f_cnt = getattr(self, 'frame_count', 1) or 1
                        self.report_detect_progress(f_cnt, f_cnt)
                    self.last_sub_list = disk_cached
                    return disk_cached

        res = sub_detector.find_subtitle_frame_no(sub_remover=self)
        self.last_sub_list = res
        if use_disk_cache and cache_key and isinstance(res, dict) and len(res) > 0:
            save_cached_subtitle_map(cache_key, res)
        return res

    def _is_moving_tracking_enabled(self) -> bool:
        if getattr(self, 'tracked_sub_list', None):
            return True
        if getattr(self, 'moving_tracking', None) is not None:
            return bool(self.moving_tracking)
        return bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)

    def _has_positive_strokes(self) -> bool:
        strokes = getattr(self, 'strokes', None)
        if not strokes:
            return False
        return any(isinstance(s, dict) and not s.get('is_eraser', False) and s.get('points') for s in strokes)

    @staticmethod
    def _nearest_frame(sorted_frames, frame_no: int) -> int:
        pos = bisect_left(sorted_frames, frame_no)
        around = sorted_frames[max(0, pos - 1):pos + 1]
        return min(around, key=lambda f: abs(f - frame_no))

    def _max_segment_frames(self) -> int:
        """Số khung giữ cùng lúc trong RAM, tính cả mặt nạ và bản đã phục hồi."""
        width, height = getattr(self, 'size', None) or (1920, 1080)
        try:
            import psutil
            budget = psutil.virtual_memory().available * 0.2
        except Exception:
            budget = 800 * 1024 * 1024
        return int(max(40, min(300, budget // max(1, width * height * 10))))

    @staticmethod
    def _split_long_intervals(intervals, max_length: int):
        """Chia đều các đoạn quá dài. Logo hoặc nét cọ có thể phủ toàn bộ video."""
        out = []
        for start, end in intervals or []:
            start, end = int(start), int(end)
            length = end - start + 1
            parts = max(1, -(-length // max(1, int(max_length))))
            for i in range(parts):
                lo, hi = start + length * i // parts, start + length * (i + 1) // parts - 1
                if lo <= hi:
                    out.append((lo, hi))
        return out

    def _plan_segments(self, intervals, use_plates: bool = True):
        """Ghi nhận các đoạn có chữ, chuẩn bị nền sạch và trả về bản đồ đoạn xử lý vừa với RAM."""
        self.subtitle_intervals = [(max(0, int(s) - 1), max(0, int(e) - 1)) for s, e in intervals or []]
        if use_plates:
            self._open_clean_plates(intervals)
        return self._build_start_end_map(
            self._split_long_intervals(intervals, self._max_segment_frames()), self.frame_count
        )

    def _open_clean_plates(self, intervals):
        """Chuẩn bị nguồn nền thật lấy từ khung sạch trước và sau từng câu phụ đề."""
        self._close_clean_plates()
        if getattr(self, 'is_picture', False) or not intervals:
            return
        from src.ai_engines.inpaint.clean_plate import CleanPlateSource
        # Ngoài phân đoạn A-B chưa quét chữ nên không được coi là nền sạch.
        source = CleanPlateSource(
            self.video_path, intervals, self.frame_count,
            is_allowed=lambda f: is_frame_number_in_ab_sections(f - 1, getattr(self, 'ab_sections', None)),
        )
        self.clean_plates = source if source else None

    def _close_clean_plates(self):
        source = getattr(self, 'clean_plates', None)
        if source is not None:
            source.close()
        self.clean_plates = None

    @staticmethod
    def _build_start_end_map(intervals, max_frame_count: int):
        """Chuẩn hóa danh sách khoảng khung hình về dạng không chồng lấn, kẹp trong [1, max_frame_count]."""
        start_end_map = {}
        if not intervals or max_frame_count <= 0:
            return start_end_map
        prev_end = 0
        for start, end in sorted(intervals):
            clamped_start = max(1, prev_end + 1, int(start))
            clamped_end = min(int(max_frame_count), int(end))
            if clamped_start <= clamped_end:
                start_end_map[clamped_start] = clamped_end
                prev_end = clamped_end
        return start_end_map

    @staticmethod
    def is_current_frame_no_start(frame_no, continuous_frame_no_list):
        """
        EN: If the frame starts a section, return the last frame of that section, otherwise
        -1.
        VI: Nếu khung là đầu đoạn thì trả về khung cuối của đoạn, ngược lại trả về -1.
        """
        for start_no, end_no in continuous_frame_no_list:
            if start_no == frame_no:
                return True
        return False

    @staticmethod
    def find_frame_no_end(frame_no, continuous_frame_no_list):
        """
        EN: If the frame starts a section, return the last frame of that section, otherwise
        -1.
        VI: Nếu khung là đầu đoạn thì trả về khung cuối của đoạn, ngược lại trả về -1.
        """
        for start_no, end_no in continuous_frame_no_list:
            if start_no <= frame_no <= end_no:
                return end_no
        return -1

    def _should_emit_progress(self, force: bool = False) -> bool:
        """Kiểm tra điều tiết tần suất phát sự kiện tiến độ để tránh nghẽn hàng đợi liên tiến trình."""
        if force or self.isFinished or self.progress_total >= 100:
            self._last_progress_emit_ts = time.monotonic()
            self._last_progress_value = self.progress_total
            return True
        now = time.monotonic()
        last_ts = getattr(self, '_last_progress_emit_ts', 0.0)
        last_val = getattr(self, '_last_progress_value', -1)
        min_interval = getattr(self, '_progress_min_interval', 0.25)
        if self.progress_total != last_val and (now - last_ts) >= min_interval:
            self._last_progress_emit_ts = now
            self._last_progress_value = self.progress_total
            return True
        return False

    def report_detect_progress(self, current_frame_no: int, total_frames: float):
        """Báo cáo tiến độ pha dò phụ đề (0-40%) lên giao diện có điều tiết tần suất."""
        self.current_frame_no = current_frame_no
        if total_frames and total_frames > 0:
            self.progress_total = int((float(current_frame_no) / float(total_frames)) * 40)
        is_last = bool(total_frames and current_frame_no >= int(total_frames))
        if self._should_emit_progress(force=is_last):
            if hasattr(self, 'callback') and self.callback:
                self.callback.update_progress(self.progress_total, self.isFinished, self.current_frame_no)
            self.notify_progress_listeners()

    def update_progress(self, tbar, increment):
        tbar.update(increment)
        current_percentage = (tbar.n / tbar.total) * 100 if (tbar.total and tbar.total > 0) else 0.0
        self.progress_remover = int(current_percentage)
        self.progress_total = 40 + int(self.progress_remover * 0.6)
        self.current_frame_no = tbar.n
        is_last = bool(tbar.total and tbar.n >= tbar.total)
        if self._should_emit_progress(force=is_last):
            if hasattr(self, 'callback') and self.callback:
                self.callback.update_progress(self.progress_total, self.isFinished, self.current_frame_no)
            self.notify_progress_listeners()

    def append_output(self, *args):
        """Ghi nhận nhật ký xử lý, tránh in lặp đôi khi đã có callback chuyển về giao diện."""
        msg = " ".join(str(a) for a in args)
        if hasattr(self, 'callback') and self.callback and hasattr(self.callback, 'log_message'):
            try:
                self.callback.log_message(msg)
                return
            except Exception:
                pass
        print(msg)
    
    def add_progress_listener(self, listener):
        """
        EN: Add a listener called with (progress_total, isFinished).
        VI: Thêm hàm nhận tiến độ, được gọi với (progress_total, isFinished).
        """
        if listener not in self.progress_listeners:
            self.progress_listeners.append(listener)
    
    def remove_progress_listener(self, listener):
        """
        EN: Remove a progress listener.
        VI: Gỡ hàm nhận tiến độ.
        """
        if listener in self.progress_listeners:
            self.progress_listeners.remove(listener)
            
    def notify_progress_listeners(self):
        """
        EN: Send the current progress to every listener.
        VI: Gửi tiến độ hiện tại đến mọi hàm đã đăng ký.
        """
        frame_no = getattr(self, 'current_frame_no', 0)
        for listener in self.progress_listeners:
            try:
                listener(self.progress_total, self.isFinished, frame_no)
            except Exception:
                try:
                    listener(self.progress_total, self.isFinished)
                except Exception:
                    pass

    @staticmethod
    def _prepare_preview_frame(frame, max_width: int = 480):
        """Thu nhỏ khung hình xem trước để giảm dung lượng truyền giữa các tiến trình."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            new_h = max(1, int(round(h * scale)))
            return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def update_preview_with_comp(self, frame_ori, frame_comp, force: bool = False):
        """Cập nhật khung hình xem trước đã thu nhỏ và điều tiết tần suất gửi qua hàng đợi."""
        if not (hasattr(self, 'callback') and self.callback):
            return
        now = time.monotonic()
        last_ts = getattr(self, '_last_preview_emit_ts', 0.0)
        min_interval = getattr(self, '_preview_min_interval', 0.25)
        if not force and (now - last_ts) < min_interval:
            return
        target = frame_comp if frame_comp is not None else frame_ori
        small_comp = self._prepare_preview_frame(target, getattr(self, '_preview_max_width', 480))
        if small_comp is None:
            return
        self._last_preview_emit_ts = now
        self.callback.update_preview(None, small_comp)

    def _copy_source_video(self, tbar):
        """Ghi nguyên video gốc khi không có gì cần xóa."""
        reader = FramePrefetcher(self.video_cap)
        try:
            while True:
                ret, frame = reader.read()
                if not ret:
                    break
                self.video_writer.write(frame)
                self.update_progress(tbar, increment=1)
                self.update_preview_with_comp(None, frame)
        finally:
            reader.stop()

    # EN: Restores the background with ProPainter, which follows motion between frames
    # (optical flow).
    # VI: Phục hồi nền bằng ProPainter, mô hình dựa vào chuyển động giữa các khung hình (luồng
    # quang học).
    def propainter_mode(self, tbar):
        is_moving_tracking = self._is_moving_tracking_enabled()
        if is_moving_tracking:
            self.append_output("[Nhận Diện Chuyển Động] Tự động kích hoạt mô hình AI bám sát từng khung hình để xóa sạch logo di chuyển...")
            self.video_inpaint(tbar, self.lama_inpaint)
            return

        sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
        sub_list = self._get_subtitle_map(sub_detector)
        sub_list = self._ensure_stroke_frames_in_sub_list(sub_list)
        if len(sub_list) == 0:
            del sub_detector
            self._release_detect_cache()
            self.run_status = "no_target_found"
            self.append_output("Không tìm thấy phụ đề nào trong video. Tiến hành sao chép trực tiếp video gốc...")
            self._copy_source_video(tbar)
            return
        continuous_frame_no_list = sub_detector.find_continuous_ranges_with_same_mask(sub_list)
        continuous_frame_no_list = expand_frame_ranges(
            continuous_frame_no_list,
            config.subtitleTimelineBackwardFrameCount.value,
            config.subtitleTimelineForwardFrameCount.value,
        )
        continuous_frame_no_list = sub_detector.filter_and_merge_intervals(
            continuous_frame_no_list, config.sttnReferenceLength.value
        )
        continuous_frame_no_list = self._clamp_intervals_to_ab(
            continuous_frame_no_list, getattr(self, 'ab_sections', None), self.frame_count
        )
        scene_div_points = sub_detector.get_scene_div_frame_no(self.video_path)
        continuous_frame_no_list = sub_detector.split_range_by_scene(continuous_frame_no_list,
                                                                          scene_div_points)
        self.process_subtitle_translation(continuous_frame_no_list)
        del sub_detector
        self._release_detect_cache()
        propainter_inpaint = self.propainter_inpaint
        start_end_map = self._plan_segments(continuous_frame_no_list)
        self.append_output(tr['Main']['ProcessingStartRemovingSubtitles'])
        tbar.reset(total=int(self.frame_count))
        index = 0
        # Đọc trước khung hình bằng luồng nền để gối đầu I/O và suy luận AI
        reader = FramePrefetcher(self.video_cap)
        try:
            while True:
                ret, frame = reader.read()
                if not ret:
                    break
                index += 1
                # Nếu khung hình không nằm đầu khoảng cần xử lý thì ghi trực tiếp
                if index not in start_end_map:
                    self.video_writer.write(frame)
                    self.update_progress(tbar, increment=1)
                    self.update_preview_with_comp(None, frame)
                    continue

                start_frame_no = index
                end_frame_no = start_end_map[index]
                temp_frames = [frame]
                while index < end_frame_no:
                    ret, next_frame = reader.read()
                    if not ret:
                        break
                    index += 1
                    temp_frames.append(next_frame)

                if len(temp_frames) == 1 and getattr(self, 'clean_plates', None) is None:
                    single_frame = temp_frames[0]
                    single_mask = self.get_mask(single_frame, sub_list.get(start_frame_no, []))
                    if np.any(single_mask > 0):
                        if self._is_low_vram_6gb():
                            propainter_inpaint = None
                            ModelCacheManager.evict("propainter")
                        inpainted_frame = self._inpaint_single_with_lama(single_frame, single_mask)
                        inpainted_frame = self.apply_sharpening_to_inpainted_frame(single_frame, inpainted_frame, single_mask)
                        inpainted_frame = self._restore_protected_regions(single_frame, inpainted_frame)
                        propainter_inpaint = self.propainter_inpaint
                    else:
                        inpainted_frame = single_frame
                    self.video_writer.write(inpainted_frame)
                    self.update_preview_with_comp(None, inpainted_frame)
                    self.update_progress(tbar, increment=1)
                    continue

                seg_mask = self._build_segment_masks(temp_frames, start_frame_no, end_frame_no, sub_list)
                f_h, f_w = temp_frames[0].shape[:2]
                ref_mask = seg_mask[0] if isinstance(seg_mask, list) else seg_mask
                max_load = self.get_adaptive_propainter_max_load(frame_w=f_w, frame_h=f_h, mask=ref_mask)
                has_mask_pixels = any(np.any(m > 0) for m in seg_mask) if isinstance(seg_mask, list) else bool(np.any(seg_mask > 0))
                batch_offset = 0
                for batch in batch_generator(temp_frames, max_load):
                    b_len = len(batch)
                    batch_mask = seg_mask[batch_offset:batch_offset + b_len] if isinstance(seg_mask, list) else seg_mask
                    if has_mask_pixels:
                        work_batch, work_mask, all_clean = self._prepare_batch_with_temporal_restore(
                            batch, batch_mask, start_frame_no + batch_offset
                        )
                        if all_clean:
                            inpainted_frames = work_batch
                        elif b_len == 1:
                            m_0 = work_mask[0] if isinstance(work_mask, list) else work_mask
                            if self._is_low_vram_6gb():
                                propainter_inpaint = None
                                ModelCacheManager.evict("propainter")
                            single_inpainted = self._inpaint_single_with_lama(work_batch[0], m_0)
                            inpainted_frames = [single_inpainted]
                            propainter_inpaint = self.propainter_inpaint
                        else:
                            inpainted_frames = self._execute_propainter_with_oom_recovery(propainter_inpaint, work_batch, work_mask)
                            if len(inpainted_frames) > 1 and config.temporalSmoothing.value:
                                inpainted_frames = apply_temporal_smoothing(work_batch, inpainted_frames, work_mask, radius=config.temporalSmoothingRadius.value)
                        if not all_clean:
                            if self._is_low_vram_6gb():
                                propainter_inpaint = None
                            inpainted_frames = self.refine_until_clean(
                                work_batch,
                                inpainted_frames,
                                work_mask,
                                detector=None,
                                check_stride=3,
                                max_passes=2,
                            )
                            propainter_inpaint = self.propainter_inpaint
                        for i, inpainted_frame in enumerate(inpainted_frames):
                            inpainted_frame = self._finish_restored_frame(
                                batch, batch_mask, work_batch, work_mask, i, inpainted_frame, all_clean
                            )
                            self.video_writer.write(inpainted_frame)
                            self.update_preview_with_comp(None, inpainted_frame)
                    else:
                        for single_frame in batch:
                            self.video_writer.write(single_frame)
                            self.update_preview_with_comp(None, single_frame)
                    batch_offset += b_len
                    self.update_progress(tbar, increment=b_len)
        finally:
            reader.stop()

    def _is_expected_shape(self, box) -> bool:
        """Loại hộp cao hơn rộng vì thường là nhận nhầm, trừ khi người dùng đã khoanh một vùng dọc quanh nó."""
        xmin, xmax, ymin, ymax = [int(v) for v in box]
        if (ymax - ymin) - (xmax - xmin) <= config.subtitleYXAxisDifferencePixel.value:
            return True
        frame_w, frame_h = getattr(self, 'size', None) or (0, 0)
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        for y1, y2, x1, x2 in (a[:4] for a in getattr(self, 'sub_areas', None) or []):
            covers_frame = x2 - x1 >= frame_w and y2 - y1 >= frame_h
            if y2 - y1 > x2 - x1 and not covers_frame and x1 <= cx <= x2 and y1 <= cy <= y2:
                return True
        return False

    def _build_segment_masks(self, frames: List[np.ndarray], start_frame_no: int, end_frame_no: int, sub_list: dict):
        """Tạo mặt nạ bám từng khung hình khi chữ/nét thay đổi hoặc ở chế độ nét chữ, ngược lại dùng mặt nạ tĩnh để tối ưu tốc độ."""
        mask_type = getattr(config, 'maskType', None)
        mask_type_val = (mask_type.value if hasattr(mask_type, 'value') else str(mask_type or 'stroke')).lower()
        n_frames = len(frames)

        def _filtered_coords(f_no: int):
            raw = sub_list.get(f_no, []) if isinstance(sub_list, dict) else []
            out = []
            for area in raw:
                if area is None:
                    continue
                if isinstance(area, np.ndarray) or (len(area) and isinstance(area[0], (tuple, list, np.ndarray))):
                    pts = np.asarray(area, dtype=np.float32)
                    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
                        continue
                    box = (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max())
                elif len(area) >= 4:
                    box = area[:4]
                else:
                    continue
                if self._is_expected_shape(box):
                    out.append(area)
            return out

        per_frame_coords = [_filtered_coords(start_frame_no + idx) for idx in range(n_frames)]
        # Kế thừa tọa độ gần nhất cho các khung biên mở rộng để không bỏ sót chữ mờ và không đánh lừa temporal_bg_restore
        non_empty_indices = [idx for idx, c in enumerate(per_frame_coords) if c]
        if non_empty_indices:
            for idx in range(n_frames):
                if not per_frame_coords[idx]:
                    nearest = min(non_empty_indices, key=lambda ni: abs(ni - idx))
                    per_frame_coords[idx] = per_frame_coords[nearest]
        else:
            # Đoạn dài bị chia nhỏ có thể để phần biên mở rộng nằm riêng, không có tọa độ nào.
            reach = max(config.subtitleTimelineBackwardFrameCount.value, config.subtitleTimelineForwardFrameCount.value)
            for idx in range(n_frames):
                for step in range(1, reach + 1):
                    near = _filtered_coords(start_frame_no + idx - step) or _filtered_coords(start_frame_no + idx + step)
                    if near:
                        per_frame_coords[idx] = near
                        break
        first_coords = per_frame_coords[0] if per_frame_coords else []

        def _coords_key(coords):
            items = []
            for c in coords:
                if isinstance(c, np.ndarray):
                    items.append(tuple(c.reshape(-1).tolist()))
                else:
                    items.append(tuple(c[:4]))
            return tuple(items)

        first_key = _coords_key(first_coords)
        coords_vary = any(_coords_key(c) != first_key for c in per_frame_coords[1:])

        if mask_type_val != 'stroke' and not coords_vary:
            return self.get_mask(frames[0], first_coords)

        masks_out = []
        last_key = None
        last_mask = None
        for idx, frm in enumerate(frames):
            coords = per_frame_coords[idx]
            cur_key = _coords_key(coords)
            if mask_type_val != 'stroke' and last_mask is not None and cur_key == last_key:
                masks_out.append(last_mask)
            else:
                m = self.get_mask(frm, coords)
                masks_out.append(m)
                last_key = cur_key
                last_mask = m
        return masks_out

    # EN: Splits the video by scene and text, then chooses the most suitable model for each
    # segment.
    def smart_auto_mode(self, tbar):
        """Chế độ Tự động thông minh: phân tích từng phân đoạn cảnh để chọn mô hình sạch và tối ưu nhất trong giới hạn 6 GB VRAM."""
        from src.ai_engines.inpaint.smart_router import analyze_segment, select_optimal_inpaint_mode

        sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
        sub_list = self._get_subtitle_map(sub_detector)
        sub_list = self._ensure_stroke_frames_in_sub_list(sub_list)
        if len(sub_list) == 0:
            del sub_detector
            self._release_detect_cache()
            self.run_status = "no_target_found"
            self.append_output("Không tìm thấy phụ đề nào trong video. Tiến hành sao chép trực tiếp video gốc...")
            self._copy_source_video(tbar)
            return

        continuous_frame_no_list = sub_detector.find_continuous_ranges_with_same_mask(sub_list)
        continuous_frame_no_list = expand_frame_ranges(
            continuous_frame_no_list,
            config.subtitleTimelineBackwardFrameCount.value,
            config.subtitleTimelineForwardFrameCount.value,
        )
        continuous_frame_no_list = sub_detector.filter_and_merge_intervals(
            continuous_frame_no_list, config.sttnReferenceLength.value
        )
        continuous_frame_no_list = self._clamp_intervals_to_ab(
            continuous_frame_no_list, getattr(self, 'ab_sections', None), self.frame_count
        )
        scene_div_points = sub_detector.get_scene_div_frame_no(self.video_path)
        continuous_frame_no_list = sub_detector.split_range_by_scene(continuous_frame_no_list, scene_div_points)
        self.process_subtitle_translation(continuous_frame_no_list)
        del sub_detector
        self._release_detect_cache()

        start_end_map = self._plan_segments(continuous_frame_no_list)
        self.append_output(tr['Main']['ProcessingStartRemovingSubtitles'])
        tbar.reset(total=int(self.frame_count))

        vram_mb = self.hardware_accelerator.get_available_vram_mb()
        avail_vram_gb = (vram_mb / 1024.0) if vram_mb > 0 else 6.0
        active_heavy_key = None

        reader = FramePrefetcher(self.video_cap)
        index = 0
        try:
            while True:
                ret, frame = reader.read()
                if not ret:
                    break
                index += 1
                if index not in start_end_map:
                    self.video_writer.write(frame)
                    self.update_progress(tbar, increment=1)
                    self.update_preview_with_comp(None, frame)
                    continue

                start_frame_no = index
                end_frame_no = start_end_map[index]
                seg_frames = [frame]
                while index < end_frame_no:
                    ret, next_frame = reader.read()
                    if not ret:
                        break
                    index += 1
                    seg_frames.append(next_frame)

                seg_mask = self._build_segment_masks(seg_frames, start_frame_no, end_frame_no, sub_list)
                profile = analyze_segment(
                    seg_frames,
                    seg_mask,
                    available_vram_gb=avail_vram_gb,
                    is_moving_tracking=self._is_moving_tracking_enabled(),
                    is_picture=self.is_picture,
                )
                chosen_key, reason_vi = select_optimal_inpaint_mode(profile)
                self.append_output(f"[Tự động thông minh] Phân đoạn {start_frame_no}-{end_frame_no}: {reason_vi}")

                if active_heavy_key and active_heavy_key != chosen_key:
                    ModelCacheManager.clear()
                active_heavy_key = chosen_key

                if chosen_key == "propainter":
                    engine = self.propainter_inpaint
                    ref_m = seg_mask[0] if isinstance(seg_mask, list) else seg_mask
                    max_load = self.get_adaptive_propainter_max_load(
                        frame_w=seg_frames[0].shape[1],
                        frame_h=seg_frames[0].shape[0],
                        mask=ref_m,
                    )
                elif chosen_key == "sttn_det":
                    engine = self.sttn_det_inpaint
                    max_load = self.get_adaptive_sttn_max_load()
                else:
                    engine = self.lama_inpaint
                    max_load = self.get_adaptive_sttn_max_load()

                batch_offset = 0
                for batch in batch_generator(seg_frames, max_load):
                    b_len = len(batch)
                    batch_mask = seg_mask[batch_offset:batch_offset + b_len] if isinstance(seg_mask, list) else seg_mask
                    has_mask_px = any(np.any(m > 0) for m in batch_mask) if isinstance(batch_mask, list) else bool(np.any(batch_mask > 0))
                    if has_mask_px:
                        if engine is None:
                            if chosen_key == "propainter":
                                engine = self.propainter_inpaint
                            elif chosen_key == "sttn_det":
                                engine = self.sttn_det_inpaint
                            else:
                                engine = self.lama_inpaint
                        work_batch, work_mask, all_clean = self._prepare_batch_with_temporal_restore(
                            batch, batch_mask, start_frame_no + batch_offset
                        )
                        if all_clean:
                            inpainted_frames = work_batch
                        elif chosen_key == "propainter":
                            if b_len == 1:
                                m_0 = work_mask[0] if isinstance(work_mask, list) else work_mask
                                if self._is_low_vram_6gb():
                                    engine = None
                                    ModelCacheManager.evict("propainter")
                                inpainted_frames = [self._inpaint_single_with_lama(work_batch[0], m_0)]
                                engine = self.propainter_inpaint
                            else:
                                inpainted_frames = self._execute_propainter_with_oom_recovery(engine, work_batch, work_mask)
                        else:
                            inpainted_frames = engine(work_batch, work_mask)
                        if not all_clean:
                            if len(inpainted_frames) > 1 and config.temporalSmoothing.value:
                                inpainted_frames = apply_temporal_smoothing(
                                    work_batch, inpainted_frames, work_mask, radius=config.temporalSmoothingRadius.value
                                )
                            if self._is_low_vram_6gb() and chosen_key != "lama":
                                engine = None
                                ModelCacheManager.evict(chosen_key)
                            inpainted_frames = self.refine_until_clean(
                                work_batch,
                                inpainted_frames,
                                work_mask,
                                detector=None,
                                check_stride=3,
                                max_passes=2,
                            )
                        for i, inpainted_frame in enumerate(inpainted_frames):
                            inpainted_frame = self._finish_restored_frame(
                                batch, batch_mask, work_batch, work_mask, i, inpainted_frame, all_clean
                            )
                            self.video_writer.write(inpainted_frame)
                            self.update_preview_with_comp(None, inpainted_frame)
                    else:
                        for single_frame in batch:
                            self.video_writer.write(single_frame)
                            self.update_preview_with_comp(None, single_frame)
                    batch_offset += b_len
                    self.update_progress(tbar, increment=b_len)
        finally:
            reader.stop()

    def _finish_restored_frame(self, batch, batch_mask, work_batch, work_mask, index, output, all_clean):
        if not all_clean:
            remaining = work_mask[index] if isinstance(work_mask, list) else work_mask
            output = self.apply_sharpening_to_inpainted_frame(work_batch[index], output, remaining)
            if work_batch[index] is not batch[index]:
                from src.ai_engines.inpaint.temporal_bg_restore import preserve_recovered_pixels
                initial = batch_mask[index] if isinstance(batch_mask, (tuple, list)) else batch_mask
                preserve_recovered_pixels(output, work_batch[index], initial, remaining)
        return self._restore_protected_regions(batch[index], output)

    # EN: Copies the original pixels back into the areas that the user asked to keep.
    def _restore_protected_regions(self, orig_frame, inpainted_frame):
        """Khôi phục nguyên vẹn pixel gốc bên trong các vùng bảo vệ (protected_areas)."""
        prot_areas = getattr(self, 'protected_areas', None)
        if not prot_areas or orig_frame is None or inpainted_frame is None:
            return inpainted_frame
        h, w = inpainted_frame.shape[:2]
        out = inpainted_frame
        copied = False
        for pa in prot_areas:
            if len(pa) < 4:
                continue
            y1, y2, x1, x2 = max(0, int(pa[0])), min(h, int(pa[1])), max(0, int(pa[2])), min(w, int(pa[3]))
            if y1 < y2 and x1 < x2:
                if not copied:
                    out = inpainted_frame.copy()
                    copied = True
                out[y1:y2, x1:x2] = orig_frame[y1:y2, x1:x2]
        return out

    def get_mask(self, ref_frame, coords):
        dilation = config.maskDilation.value
        feather = config.maskFeather.value
        strokes = getattr(self, 'strokes', None)
        prot_areas = getattr(self, 'protected_areas', None)
        mask_type = getattr(config, 'maskType', None)
        mask_type_val = mask_type.value if hasattr(mask_type, 'value') else (str(mask_type) if mask_type else 'stroke')
        return create_combined_mask(
            self.mask_size,
            coords_list=coords,
            strokes_list=strokes,
            dilation=dilation,
            feather_pixels=feather,
            frame=ref_frame,
            mask_type=mask_type_val,
            protected_areas=prot_areas,
        )

    # EN: Uses the real background seen just before and after a caption. Real pixels are
    # better than pixels invented by a model.
    def _fill_from_clean_plates(self, batch, batch_mask, start_frame_no):
        """Điền nền thật từ khung sạch trước và sau câu chữ. Trả về đầu vào nếu không điền được điểm nào."""
        source = getattr(self, 'clean_plates', None)
        if source is None or start_frame_no is None or batch_mask is None:
            return batch, batch_mask
        frames, masks, changed = [], [], False
        for i, frame in enumerate(batch):
            mask = batch_mask[min(i, len(batch_mask) - 1)] if isinstance(batch_mask, (list, tuple)) else batch_mask
            out, rest = source.fill(frame, mask, start_frame_no + i)
            changed |= out is not frame
            if out is frame:
                # Đồng nhất với mặt nạ hai chiều của các khung đã điền.
                rest = mask[..., 0] if mask.ndim == 3 else mask
            frames.append(out)
            masks.append(rest)
        return (frames, masks) if changed else (batch, batch_mask)

    def _prepare_batch_with_temporal_restore(self, batch, batch_mask, start_frame_no=None):
        """Khôi phục nền thật từ khung sạch trước khi giao phần còn lại cho mô hình."""
        if batch_mask is None:
            return batch, batch_mask, False
        original = batch
        try:
            batch, batch_mask = self._fill_from_clean_plates(batch, batch_mask, start_frame_no)
            if batch is not original and not any(np.any(m > 0.05) for m in batch_mask):
                return batch, batch_mask, True
        except Exception as exc:
            logger.warning(f"Bỏ qua bước lấy nền sạch: {exc}")
        if len(batch) <= 1:
            return batch, batch_mask, False
        try:
            from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background
            restored_batch, residual_masks, restored_ratio = expose_true_background(batch, batch_mask)
            if restored_ratio <= 0.0:
                return batch, batch_mask, False
            all_clean = all(not np.any(m > 0.05) for m in residual_masks)
            return restored_batch, residual_masks, all_clean
        except Exception:
            return batch, batch_mask, False

    def _is_low_vram_6gb(self) -> bool:
        """Kiểm tra an toàn máy đang dùng bộ nhớ đồ họa từ 6 GB trở xuống."""
        hw = getattr(self, 'hardware_accelerator', None)
        if hw is None or not hasattr(hw, 'get_available_vram_mb'):
            return False
        try:
            return hw.get_available_vram_mb() <= 6656
        except Exception:
            return False

    def _inpaint_single_with_lama(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Gọi LaMa qua giao diện lô để đi qua cắt vùng ngữ cảnh và hòa trộn biên thay vì chạy toàn khung."""
        engine = getattr(self, '_lama_inpaint_override', None) or self.lama_inpaint
        if callable(engine):
            out = engine([frame], mask)
            if isinstance(out, list) and out:
                return out[0]
        return engine.inpaint(frame, mask)

    @staticmethod
    def _clamp_intervals_to_ab(intervals, ab_sections, frame_count: int):
        """Kẹp các khoảng khung 1-indexed sau mở rộng biên vào đúng các phân đoạn A-B (0-indexed)."""
        if not intervals or not ab_sections:
            return intervals
        max_f = max(1, int(frame_count)) if frame_count else None
        allowed_ranges = []
        for sec in ab_sections:
            if isinstance(sec, range):
                s_1 = int(sec.start) + 1
                e_1 = int(sec.stop)
            elif isinstance(sec, (tuple, list)) and len(sec) >= 2:
                s_1 = int(sec[0]) + 1
                e_1 = int(sec[1]) + 1
            else:
                continue
            if max_f is not None:
                e_1 = min(max_f, e_1)
            if s_1 <= e_1:
                allowed_ranges.append((max(1, s_1), e_1))
        if not allowed_ranges:
            return []
        clamped = []
        for s_i, e_i in intervals:
            for a_s, a_e in allowed_ranges:
                cs, ce = max(int(s_i), a_s), min(int(e_i), a_e)
                if cs <= ce:
                    clamped.append((cs, ce))
        clamped.sort(key=lambda x: (x[0], x[1]))
        merged = []
        for cs, ce in clamped:
            if merged and cs <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
            else:
                merged.append((cs, ce))
        return merged

    def _ensure_stroke_frames_in_sub_list(self, sub_list: dict) -> dict:
        """Đảm bảo mọi khung trong phân đoạn A-B (hoặc toàn video) đều có khóa khi có nét cọ dương."""
        if not self._has_positive_strokes():
            return sub_list
        out = dict(sub_list) if isinstance(sub_list, dict) else {}
        if getattr(self, 'ab_sections', None):
            for sec in self.ab_sections:
                for f_no in sec:
                    f_no_1 = int(f_no) + 1
                    if 1 <= f_no_1 <= max(1, int(self.frame_count)):
                        out.setdefault(f_no_1, [])
        else:
            for f_no in range(1, max(1, int(self.frame_count)) + 1):
                out.setdefault(f_no, [])
        return out

    # EN: Second pass: looks for text that is still visible and repairs those frames again.
    def refine_until_clean(
        self,
        orig_batch,
        inpainted_batch,
        batch_mask,
        detector=None,
        check_stride: int = 3,
        max_passes: int = 2,
    ):
        """Kiểm tra kết quả định kỳ mỗi check_stride khung và sửa lại khung lỗi cùng các khung lân cận."""
        n = len(inpainted_batch)
        if n == 0 or max_passes <= 0:
            return inpainted_batch

        try:
            from src.core.quality import residual_text_score
            from src.core.tools.inpaint_tools import blend_inpaint
        except Exception:
            return inpainted_batch

        refined = list(inpainted_batch)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4
        stride = max(1, int(check_stride))

        check_indices = list(range(0, n, stride))
        if (n - 1) not in check_indices:
            check_indices.append(n - 1)

        def _get_mask_2d(idx_f: int):
            cur_m = batch_mask[idx_f] if isinstance(batch_mask, list) else batch_mask
            if cur_m is None:
                return None
            return cur_m[:, :, 0] if cur_m.ndim == 3 else cur_m

        def _is_dirty(idx_f: int) -> bool:
            m_2d = _get_mask_2d(idx_f)
            if m_2d is None:
                return False
            ys, xs = np.where(m_2d > 0.05)
            if len(ys) < 64:
                return False
            inp_f = refined[idx_f]
            h, w = inp_f.shape[:2]
            y1, y2 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
            x1, x2 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)

            if detector is not None and hasattr(detector, 'detect_subtitle'):
                try:
                    found = detector.detect_subtitle(inp_f[y1:y2, x1:x2])
                    if found:
                        return True
                except Exception:
                    pass

            score_inp = residual_text_score(inp_f[y1:y2, x1:x2])
            score_orig = residual_text_score(orig_batch[idx_f][y1:y2, x1:x2])
            if score_inp is None or score_orig is None:
                return False
            return bool(score_inp > 0.045 and score_inp >= score_orig * 0.72)

        lama_engine = getattr(self, '_lama_inpaint_override', None)
        for pass_idx in range(int(max_passes)):
            dirty_targets = set()
            for idx_c in check_indices:
                if _is_dirty(idx_c):
                    dirty_targets.add(idx_c)
                    if idx_c - 1 >= 0:
                        dirty_targets.add(idx_c - 1)
                    if idx_c + 1 < n:
                        dirty_targets.add(idx_c + 1)
            if not dirty_targets:
                break

            # Chỉ nạp LaMa khi thực sự có khung bẩn cần sửa để không chiếm VRAM oan
            if lama_engine is None:
                try:
                    hw = getattr(self, 'hardware_accelerator', None)
                    if hw is not None and hw.get_available_vram_mb() <= 6656:
                        ModelCacheManager.evict("propainter")
                        ModelCacheManager.evict("sttn_det")
                    lama_engine = self.lama_inpaint
                except Exception:
                    return refined
            if lama_engine is None or not hasattr(lama_engine, 'inpaint'):
                return refined

            any_improved = False
            for idx_t in sorted(dirty_targets):
                m_2d = _get_mask_2d(idx_t)
                if m_2d is None or not np.any(m_2d > 0.05):
                    continue
                dilated_m = cv2.dilate((m_2d > 0.05).astype(np.uint8) * 255, kernel, iterations=pass_idx + 1)
                ys, xs = np.where(dilated_m > 0)
                if len(ys) == 0:
                    continue
                h, w = refined[idx_t].shape[:2]
                margin = max(24, int(feather_px) + 12)
                y1, y2 = max(0, int(ys.min()) - margin), min(h, int(ys.max()) + margin + 1)
                x1, x2 = max(0, int(xs.min()) - margin), min(w, int(xs.max()) + margin + 1)
                # Chạy LaMa trên vùng cắt ROI có lề đệm 96 px để tiết kiệm VRAM ở 1080p/4K
                ry1, ry2 = max(0, int(ys.min()) - 96), min(h, int(ys.max()) + 97)
                rx1, rx2 = max(0, int(xs.min()) - 96), min(w, int(xs.max()) + 97)
                try:
                    retry_roi = lama_engine.inpaint(orig_batch[idx_t][ry1:ry2, rx1:rx2], dilated_m[ry1:ry2, rx1:rx2])
                except Exception:
                    continue
                if retry_roi is None or retry_roi.shape[:2] != (ry2 - ry1, rx2 - rx1):
                    continue
                retry_sub = retry_roi[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)]
                blended_roi = blend_inpaint(
                    refined[idx_t][y1:y2, x1:x2],
                    retry_sub,
                    dilated_m[y1:y2, x1:x2].astype(np.float32) / 255.0,
                    method='feather',
                    feather_pixels=feather_px,
                )
                old_score = residual_text_score(refined[idx_t][y1:y2, x1:x2])
                new_score = residual_text_score(blended_roi)
                if old_score is None or new_score is None or new_score < old_score:
                    out_f = refined[idx_t].copy()
                    out_f[y1:y2, x1:x2] = blended_roi
                    refined[idx_t] = out_f
                    any_improved = True
            if not any_improved:
                break

        return refined

    def _run_adaptive_mask_tracker_fallback(self) -> dict:
        """Bám đuổi phụ đề thích ứng theo màu chữ và luồng quang học khi bộ theo dõi hộp truyền thống thiếu quỹ đạo."""
        if not getattr(self, 'sub_areas', None) or not getattr(self, 'video_path', None):
            return {}
        try:
            from src.core.tools.adaptive_mask_tracker import AdaptiveMaskTracker
        except Exception:
            return {}

        valid_boxes = []
        for area in self.sub_areas:
            if isinstance(area, (tuple, list)) and len(area) >= 4:
                ymin, ymax, xmin, xmax = int(area[0]), int(area[1]), int(area[2]), int(area[3])
                if ymax > ymin and xmax > xmin:
                    valid_boxes.append((xmin, xmax, ymin, ymax))
        if not valid_boxes:
            return {}

        result_map = {}
        sub_detector = None
        try:
            sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
            ocr_fn = lambda frm: sub_detector.detect_subtitle(frm)
            for vbox in valid_boxes:
                tracker = AdaptiveMaskTracker(ocr_detector=ocr_fn)
                for frame_no, mask_u8, _status in tracker.run(self.video_path, init_box=vbox):
                    if mask_u8 is None:
                        continue
                    h, w = mask_u8.shape[:2]
                    ys, xs = np.where(mask_u8 > 0)
                    if len(ys) == 0:
                        continue
                    result_map.setdefault(int(frame_no), []).append((
                        max(0, int(xs.min())),
                        min(w, int(xs.max()) + 1),
                        max(0, int(ys.min())),
                        min(h, int(ys.max()) + 1),
                    ))
        except Exception:
            return {}
        finally:
            if sub_detector is not None:
                del sub_detector
                self._release_detect_cache()
        return result_map

    def _refine_residual_frames(self, orig_batch, inpainted_batch, batch_mask):
        """Tự động phát hiện khung còn sót nét chữ qua residual_text_score và sửa lại cục bộ."""
        try:
            from src.core.quality import residual_text_score
            from src.core.tools.inpaint_tools import blend_inpaint
        except Exception:
            return inpainted_batch

        lama_engine = getattr(self, '_lama_inpaint_override', None)
        if lama_engine is None:
            try:
                lama_engine = self.lama_inpaint
            except Exception:
                return inpainted_batch
        if lama_engine is None or not hasattr(lama_engine, 'inpaint'):
            return inpainted_batch

        refined = list(inpainted_batch)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4

        for idx, inp_frame in enumerate(refined):
            cur_m = batch_mask[idx] if isinstance(batch_mask, list) else batch_mask
            if cur_m is None:
                continue
            m_2d = cur_m[:, :, 0] if cur_m.ndim == 3 else cur_m
            ys, xs = np.where(m_2d > 0.05)
            if len(ys) < 64:
                continue

            h, w = inp_frame.shape[:2]
            y1 = max(0, int(ys.min()) - 8)
            y2 = min(h, int(ys.max()) + 9)
            x1 = max(0, int(xs.min()) - 8)
            x2 = min(w, int(xs.max()) + 9)

            inp_roi = inp_frame[y1:y2, x1:x2]
            orig_roi = orig_batch[idx][y1:y2, x1:x2]
            score_inp = residual_text_score(inp_roi)
            score_orig = residual_text_score(orig_roi)
            if score_inp is None or score_orig is None:
                continue

            if score_inp > 0.045 and score_inp >= score_orig * 0.72:
                dilated_m = cv2.dilate((m_2d > 0.05).astype(np.uint8) * 255, kernel, iterations=1)
                try:
                    retry_full = lama_engine.inpaint(orig_batch[idx], dilated_m)
                except Exception:
                    continue
                if retry_full is None or retry_full.shape != inp_frame.shape:
                    continue
                retry_roi = retry_full[y1:y2, x1:x2]
                blended_roi = blend_inpaint(
                    orig_roi,
                    retry_roi,
                    dilated_m[y1:y2, x1:x2].astype(np.float32) / 255.0,
                    method='feather',
                    feather_pixels=feather_px,
                )
                score_new = residual_text_score(blended_roi)
                if score_new is not None and score_new < score_inp:
                    out_frame = inp_frame.copy()
                    out_frame[y1:y2, x1:x2] = blended_roi
                    refined[idx] = out_frame
        return refined

    def apply_sharpening_to_inpainted_frame(self, original_frame, inpainted_frame, mask):
        """Áp dụng bộ lọc làm nét và tái tạo hạt nền thích ứng theo vùng nền bao quanh mặt nạ."""
        if not (getattr(config, 'sharpenInpaintedArea', None) and config.sharpenInpaintedArea.value):
            return inpainted_frame

        raw_mask = np.asarray(mask, dtype=np.float32)
        if raw_mask.size == 0:
            return inpainted_frame
        if raw_mask.max() > 1.0:
            gray_mask = np.clip(raw_mask / 255.0, 0.0, 1.0)
        else:
            gray_mask = np.clip(raw_mask, 0.0, 1.0)
        if gray_mask.ndim == 3:
            gray_mask_2d = gray_mask[:, :, 0]
        else:
            gray_mask_2d = gray_mask

        ys, xs = np.where(gray_mask_2d > 0.02)
        if len(ys) == 0:
            return inpainted_frame

        h, w = inpainted_frame.shape[:2]
        pad = 24
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(h, int(ys.max()) + 1 + pad)
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(w, int(xs.max()) + 1 + pad)

        inp_roi = inpainted_frame[y1:y2, x1:x2]
        orig_roi = original_frame[y1:y2, x1:x2]
        mask_roi = gray_mask_2d[y1:y2, x1:x2]

        # Đo độ sắc nét và mật độ nhiễu trên vành nền sạch bao quanh vùng xóa
        core_u8 = (mask_roi > 0.05).astype(np.uint8)
        outer_ring = cv2.dilate(core_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        inner_ring = cv2.dilate(core_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        ring_mask = cv2.subtract(outer_ring, inner_ring) > 0
        if not np.any(ring_mask):
            ring_mask = mask_roi < 0.02

        orig_gray = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2GRAY) if orig_roi.ndim == 3 else orig_roi
        if np.any(ring_mask):
            lap_map = cv2.Laplacian(orig_gray, cv2.CV_32F)
            lap_var = float(np.var(lap_map[ring_mask]))
            bg_std = float(np.std(orig_gray[ring_mask]))
        else:
            lap_var = 60.0
            bg_std = 12.0

        # Nếu nền xung quanh mờ xóa phông (lap_var < 35), giữ hệ số làm nét rất thấp để tránh nét giả
        sharp_gain = float(np.clip((lap_var - 35.0) / 180.0, 0.15, 0.95))

        smoothed = cv2.bilateralFilter(inp_roi, d=5, sigmaColor=40, sigmaSpace=40)
        details = inp_roi.astype(np.float32) - smoothed.astype(np.float32)
        sharpened = np.clip(inp_roi.astype(np.float32) + details * sharp_gain, 0, 255).astype(np.float32)

        m3 = mask_roi[:, :, np.newaxis]
        blended_roi = np.clip(inp_roi.astype(np.float32) * (1.0 - m3) + sharpened * m3, 0, 255).astype(np.uint8)

        out_frame = inpainted_frame.copy()
        out_frame[y1:y2, x1:x2] = blended_roi
        return out_frame

    # EN: Restores the background with STTN, a transformer that borrows content from
    # neighbouring frames.
    # VI: Phục hồi nền bằng STTN, mô hình transformer lấy nội dung từ các khung hình lân cận.
    def sttn_auto_mode(self, tbar):
        """
        Sử dụng STTN để xóa phụ đề/logo. Hỗ trợ cả chế độ tĩnh và di chuyển.
        """
        self.append_output(tr['Main']['ProcessingStartRemovingSubtitles'])
        
        is_moving = self._is_moving_tracking_enabled()
        
        if not is_moving and self._has_positive_strokes():
            self.append_output("[Cọ vẽ] Dùng mô hình LaMa để xóa đúng vùng đã tô trên từng khung hình...")
            self.video_inpaint(tbar, self.lama_inpaint)
            return

        if is_moving:
            self.append_output("[Nhận Diện Chuyển Động] Tự động kích hoạt mô hình AI bám sát từng khung hình để xóa sạch logo di chuyển...")
            self.video_inpaint(tbar, self.lama_inpaint)
            return
        
        # 1. Phát hiện phụ đề để lấy mask chính xác, tránh việc xóa mờ toàn bộ vùng khoanh
        sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
        sub_list = self._get_subtitle_map(sub_detector)
        del sub_detector
        self._release_detect_cache()
        
        if len(sub_list) == 0:
            self.run_status = "no_target_found"
            self.append_output("Không tìm thấy phụ đề nào trong video. Tiến hành sao chép trực tiếp video gốc...")
            self._copy_source_video(tbar)
            return

        continuous_frame_no_list = SubtitleDetect.find_continuous_ranges(sub_list)
        continuous_frame_no_list = expand_frame_ranges(
            continuous_frame_no_list,
            config.subtitleTimelineBackwardFrameCount.value,
            config.subtitleTimelineForwardFrameCount.value,
        )
        continuous_frame_no_list = SubtitleDetect.filter_and_merge_intervals(
            continuous_frame_no_list,
            config.sttnReferenceLength.value,
        )
        max_f_no = max(1, int(self.frame_count))
        non_empty_f = sorted([f for f, coords in sub_list.items() if coords])
        if continuous_frame_no_list and non_empty_f:
            for s_f, e_f in continuous_frame_no_list:
                for f_no in range(max(1, int(s_f)), min(max_f_no, int(e_f)) + 1):
                    if getattr(self, 'ab_sections', None) and not is_frame_number_in_ab_sections(int(f_no) - 1, self.ab_sections):
                        continue
                    if not sub_list.get(f_no):
                        nearest = self._nearest_frame(non_empty_f, f_no)
                        sub_list[f_no] = list(sub_list[nearest])
        if getattr(self, 'ab_sections', None):
            sub_list = {
                f_no: coords for f_no, coords in sub_list.items()
                if is_frame_number_in_ab_sections(int(f_no) - 1, self.ab_sections)
            }

        self.subtitle_intervals = [(int(s) - 1, int(e) - 1) for s, e in continuous_frame_no_list]
        self._open_clean_plates(continuous_frame_no_list)

        # Giải phóng bộ nhớ các mô hình AI khác trước khi nạp STTN tự động trên GPU 6 GB
        if self._is_low_vram_6gb():
            ModelCacheManager.evict("propainter")
            ModelCacheManager.evict("lama")
            ModelCacheManager.evict("sttn_det")

        # 2. Truyền trực tiếp danh sách toạ độ vùng phụ đề cho STTNAutoInpaint
        # để tự động sinh mask nét chữ/mask động theo từng frame khi đọc video
        sttn_video_inpaint = STTNAutoInpaint(self.hardware_accelerator.device, self.model_config.STTN_AUTO_MODEL_PATH, self.video_path)
        tbar.reset(total=int(self.frame_count))  # Đặt lại bộ đếm thời gian để không bị sai lệch tốc độ (s/frame)
        sttn_video_inpaint(input_mask=sub_list, input_sub_remover=self, tbar=tbar)
        self.process_subtitle_translation(continuous_frame_no_list)

    def _moving_engine(self, active_mode):
        """Chữ chuyển động cần mô hình đọc nhiều khung. LaMa chỉ dùng khi máy không chạy được hoặc người dùng chọn."""
        if active_mode == InpaintMode.OPENCV:
            return OpenCVInpaint()
        if active_mode != InpaintMode.LAMA and self.hardware_accelerator.has_cuda():
            try:
                engine = self.propainter_inpaint
                if engine is not None:
                    self.append_output("Bám đuổi chuyển động: lấy nền thật từ các khung lân cận và phục hồi phần còn lại bằng ProPainter.")
                    return engine
            except Exception as exc:
                logger.warning(f"Không nạp được ProPainter, chuyển sang LaMa: {exc}")
        self.append_output("Bám đuổi chuyển động: lấy nền thật từ các khung lân cận và phục hồi phần còn lại bằng LaMa.")
        return self.lama_inpaint

    def _restore_moving_segment(self, frames, masks, model):
        """Trả lần lượt từng khung của đoạn đã xóa chữ chuyển động."""
        from src.core.tools.moving_background import FramePainter, MovingBackground, VideoPainter
        if PropainterInpaint is not None and isinstance(model, PropainterInpaint):
            painter = VideoPainter(model.inpaint)
        else:
            painter = FramePainter(lambda image, hole: model([image], [hole.astype(np.float32) / 255])[0])
        background = MovingBackground(painter)
        for frame, mask in zip(frames, masks):
            plane = mask[..., 0] if mask.ndim == 3 else mask
            limit = 0.05 * (255 if plane.size and plane.max() > 1 else 1)
            hole = np.where(plane > limit, 255, 0).astype(np.uint8)
            for original, output in background.push(frame, hole, payload=frame):
                yield self._restore_protected_regions(original, output)
        for original, output in background.flush():
            yield self._restore_protected_regions(original, output)

    # EN: General frame loop. The model is a parameter, so LaMa, STTN and OpenCV share the
    # same steps. Moving text is tracked frame by frame first.
    # VI: Vòng lặp xử lý khung hình tổng quát. Mô hình là tham số truyền vào, nên LaMa, STTN
    # và OpenCV dùng chung các bước. Chữ chuyển động được bám theo từng khung trước.
    def video_inpaint(self, tbar, model):
        is_moving_tracking = self._is_moving_tracking_enabled()
        if getattr(self, 'tracked_sub_list', None):
            sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
            sub_list = {int(k): v for k, v in self.tracked_sub_list.items()}
        elif getattr(self, 'watermark_tracking', None):
            sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
            sub_list = {int(k): v for k, v in self.watermark_tracking.items()}
        elif is_moving_tracking:
            from src.core.tools.object_tracker import ObjectTracker
            sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
            tracker = ObjectTracker(self.video_path, self.sub_areas)
            sub_list = tracker.find_subtitle_frame_no(sub_remover=self)
            self.tracking_report = getattr(tracker, 'last_tracking_report', None)
            if not sub_list or (self.frame_count > 0 and len(sub_list) < max(1, int(self.frame_count * 0.2))):
                adaptive_sub_list = self._run_adaptive_mask_tracker_fallback()
                if adaptive_sub_list and len(adaptive_sub_list) > len(sub_list or {}):
                    sub_list = adaptive_sub_list
            if not sub_list:
                sub_list = self._get_subtitle_map(sub_detector)
        else:
            sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
            sub_list = self._get_subtitle_map(sub_detector)

        if is_moving_tracking and len(sub_list) > 0:
            from src.core.tools.object_tracker import ObjectTracker
            sub_list, computed_report = ObjectTracker.interpolate_and_analyze_tracks(
                sub_list,
                total_frames=self.frame_count,
            )
            if not isinstance(getattr(self, 'tracking_report', None), dict):
                self.tracking_report = computed_report
            elif computed_report.get("needs_review"):
                self.tracking_report["needs_review"] = True
                self.tracking_report["status"] = "needs_review"
                if not self.tracking_report.get("warning_message"):
                    self.tracking_report["warning_message"] = computed_report.get("warning_message", "")
            if isinstance(self.tracking_report, dict) and self.tracking_report.get("needs_review"):
                self.run_status = "partial"
                warn_msg = self.tracking_report.get("warning_message") or "Độ phủ quỹ đạo thấp hoặc có khoảng trống dài, cần kiểm tra lại video."
                self.append_output(f"[Cảnh báo Theo Dõi] {warn_msg}")

        sub_list = self._ensure_stroke_frames_in_sub_list(sub_list)
        if len(sub_list) == 0:
            del sub_detector
            self._release_detect_cache()
            self.run_status = "no_target_found"
            self.append_output("Không tìm thấy phụ đề nào trong video. Tiến hành sao chép trực tiếp video gốc...")
            self._copy_source_video(tbar)
            return

        if is_moving_tracking:
            continuous_frame_no_list = sub_detector.find_continuous_ranges(sub_list)
        else:
            continuous_frame_no_list = sub_detector.find_continuous_ranges_with_same_mask(sub_list)
        tbar.write(f"Subtitle detected: {continuous_frame_no_list}")
        continuous_frame_no_list = expand_frame_ranges(continuous_frame_no_list, config.subtitleTimelineBackwardFrameCount.value, config.subtitleTimelineForwardFrameCount.value)
        tbar.write(f"Subtitle timeline expand ({config.subtitleTimelineBackwardFrameCount.value} <- -> {config.subtitleTimelineForwardFrameCount.value}): {continuous_frame_no_list}")
        continuous_frame_no_list = sub_detector.filter_and_merge_intervals(continuous_frame_no_list, config.sttnReferenceLength.value)
        continuous_frame_no_list = self._clamp_intervals_to_ab(
            continuous_frame_no_list, getattr(self, 'ab_sections', None), self.frame_count
        )
        tbar.write(f'Subtitle filter_and_merge_intervals: {continuous_frame_no_list}')
        self.process_subtitle_translation(continuous_frame_no_list)
        del sub_detector
        self._release_detect_cache()
        gc.collect()
        start_end_map = self._plan_segments(continuous_frame_no_list, use_plates=not is_moving_tracking)
        current_frame_index = 0
        self.append_output(tr['Main']['ProcessingStartRemovingSubtitles'])
        # Đặt lại bộ đếm thời gian tqdm để đo lường chính xác tốc độ xoá phụ đề
        tbar.reset(total=int(self.frame_count))
        # EN: Frames are read ahead, so reading and prediction overlap
        # VI: Đọc trước khung hình để việc đọc và dự đoán chạy gối nhau
        reader = FramePrefetcher(self.video_cap)
        sorted_sub_keys = sorted(sub_list.keys()) if is_moving_tracking and sub_list else []
        max_hold_pad = max(5, config.subtitleTimelineBackwardFrameCount.value, config.subtitleTimelineForwardFrameCount.value)
        try:
            while True:
                ret, frame = reader.read()
                if not ret:
                    break
                current_frame_index += 1
                # EN: Outside a subtitle section the frame is written unchanged
                # VI: Khung nằm ngoài đoạn có phụ đề được ghi nguyên vẹn
                if current_frame_index not in start_end_map.keys():
                    self.video_writer.write(frame)
                    self.update_progress(tbar, increment=1)
                    self.update_preview_with_comp(None, frame)
                else:
                    start_frame_index = current_frame_index
                    end_frame_index = start_end_map[current_frame_index]
                    tbar.write(f'processing frame {start_frame_index} to {end_frame_index}')
                    frames_need_inpaint = list()
                    frames_need_inpaint.append(frame)
                    inner_index = 0
                    # EN: Keep reading until the end of the section
                    # VI: Đọc tiếp đến hết đoạn
                    for j in range(end_frame_index - start_frame_index):
                        ret, frame = reader.read()
                        if not ret:
                            break
                        current_frame_index += 1
                        frames_need_inpaint.append(frame)
                    if is_moving_tracking:
                        frames_masks = []
                        for idx, m_idx in enumerate(range(start_frame_index, end_frame_index + 1)):
                            if idx < len(frames_need_inpaint):
                                area_coords = sub_list.get(m_idx, [])
                                if not area_coords and sorted_sub_keys:
                                    nearest_k = min(sorted_sub_keys, key=lambda k: abs(k - m_idx))
                                    if abs(nearest_k - m_idx) <= max_hold_pad:
                                        area_coords = sub_list.get(nearest_k, [])
                                m_frame = self.get_mask(frames_need_inpaint[idx], area_coords)
                                frames_masks.append(m_frame)
                        for inpainted_frame in self._restore_moving_segment(frames_need_inpaint, frames_masks, model):
                            self.video_writer.write(inpainted_frame)
                            self.update_preview_with_comp(None, inpainted_frame)
                            self.update_progress(tbar, increment=1)
                        continue
                    else:
                        mask = self._build_segment_masks(frames_need_inpaint, start_frame_index, end_frame_index, sub_list)

                    batch_offset = 0
                    eff_max_load = self.get_adaptive_sttn_max_load()
                    if getattr(model, '__class__', None).__name__ == 'LamaInpaint':
                        eff_max_load = min(eff_max_load, 20)
                    for batch in batch_generator(frames_need_inpaint, eff_max_load):
                        # 2. Gọi batch inpaint với mask tương ứng
                        batch_len = len(batch)
                        if batch_len >= 1:
                            if isinstance(mask, list):
                                batch_mask = mask[batch_offset:batch_offset + batch_len]
                            else:
                                batch_mask = mask
                            is_opencv_engine = isinstance(model, OpenCVInpaint)
                            work_batch, work_mask, all_clean = self._prepare_batch_with_temporal_restore(
                                batch, batch_mask, start_frame_index + batch_offset
                            )
                            if all_clean:
                                inpainted_frames = work_batch
                            else:
                                inpainted_frames = model(work_batch, work_mask)
                                if len(work_batch) > 1 and config.temporalSmoothing.value:
                                    inpainted_frames = apply_temporal_smoothing(work_batch, inpainted_frames, work_mask, radius=config.temporalSmoothingRadius.value)
                                if not is_opencv_engine:
                                    inpainted_frames = self.refine_until_clean(
                                        work_batch,
                                        inpainted_frames,
                                        work_mask,
                                        detector=None,
                                        check_stride=3,
                                        max_passes=2,
                                    )
                            for i, inpainted_frame in enumerate(inpainted_frames):
                                inpainted_frame = self._finish_restored_frame(
                                    batch, batch_mask, work_batch, work_mask, i, inpainted_frame, all_clean
                                )
                                self.video_writer.write(inpainted_frame)
                                inner_index += 1
                                self.update_preview_with_comp(None, inpainted_frame)
                            batch_offset += batch_len
                        self.update_progress(tbar, increment=batch_len)
        finally:
            reader.stop()

    def _detect_picture_regions(self, frame) -> list:
        """Tìm vùng cần xóa trên ảnh tĩnh theo cùng quy tắc với video."""
        if self._strokes_only():
            return []
        detect_mode = config.subtitleDetectMode.value
        if getattr(detect_mode, 'value', detect_mode) == SubtitleDetectMode.NONE.value:
            return [(x1, x2, y1, y2) for y1, y2, x1, x2 in (a[:4] for a in self.sub_areas)]
        sub_detector = SubtitleDetect(self.video_path, self.sub_areas)
        try:
            if getattr(config.maskType, 'value', 'stroke') == 'polygon':
                return sub_detector.detect_polygons(frame)
            return sub_detector.detect_subtitle(frame)
        finally:
            del sub_detector
            gc.collect()

    # EN: Main entry: images are processed directly, videos go to the selected mode. Then the
    # audio is merged and the result is verified.
    # VI: Hàm chính: ảnh được xử lý trực tiếp, video chuyển đến chế độ đã chọn. Sau đó ghép âm
    # thanh và kiểm tra kết quả.
    def run(self):
        # Kích hoạt Tensor Cores và tối ưu hóa toán tử CUDA nếu có GPU NVIDIA
        if self.hardware_accelerator.has_cuda():
            logger.info("Enabling PyTorch Tensor Cores optimizations (TF32, FP16 MatMul)...")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

        start_time = time.time()
        if len(self.sub_areas) == 0 and not self._has_positive_strokes():
            self.append_output(tr['Main']['FullScreenProcessingNote'])
            self.sub_areas.append((0, self.frame_height, 0, self.frame_width))
        self.append_output(tr['Main']['SubtitleArea'].format(self.sub_areas))
        self.append_output(tr['Main']['ABSection'].format(str(self.ab_sections).replace("range", "") if self.ab_sections is not None and len(self.ab_sections) > 0 else tr['Main']['ABSectionAll']))
        if self.hardware_accelerator.has_accelerator():
            accelerator_name = self.hardware_accelerator.accelerator_name
            if accelerator_name == 'DirectML' and config.inpaintMode.value not in [InpaintMode.STTN_AUTO, InpaintMode.STTN_DET]:
                self.append_output(tr['Main']['DirectMLWarning'])
        os.makedirs(os.path.dirname(self.video_out_path), exist_ok=True)
        self.progress_total = 0
        tbar = tqdm(total=int(self.frame_count), unit='frame', position=0, file=sys.__stdout__,
                    desc='Subtitle Removing')
        try:
            if self.is_picture:
                original_frame = read_image(self.video_path)
                if original_frame is None:
                    self.run_status = "failed"
                    self.append_output(tr['Main']['ReadImageFailed'].format(self.video_path))
                    raise RuntimeError(tr['Main']['ReadImageFailed'].format(self.video_path))
                sub_list = self._detect_picture_regions(original_frame)
                if len(sub_list) or self._has_positive_strokes():
                    mask = self.get_mask(original_frame, sub_list)
                    if np.any(mask > 0):
                        inpainted_frame = self._inpaint_single_with_lama(original_frame, mask)
                        inpainted_frame = self.apply_sharpening_to_inpainted_frame(original_frame, inpainted_frame, mask)
                        inpainted_frame = self._restore_protected_regions(original_frame, inpainted_frame)
                        if hasattr(self, 'callback') and self.callback:
                            vis_m = mask[:, :, np.newaxis] if mask.ndim == 2 else mask
                            vis_scale = 76.5 if vis_m.max() <= 1.0 else 0.3
                            self.callback.update_preview(np.clip(original_frame+vis_m*vis_scale,0,255).astype(np.uint8), inpainted_frame)
                    else:
                        self.run_status = "no_target_found"
                        inpainted_frame = original_frame
                        if hasattr(self, 'callback') and self.callback:
                            self.callback.update_preview(original_frame, inpainted_frame)
                else:
                    self.run_status = "no_target_found"
                    inpainted_frame = original_frame
                    if hasattr(self, 'callback') and self.callback:
                        self.callback.update_preview(original_frame, inpainted_frame)
                ok_enc, enc_buf = cv2.imencode(self.ext, inpainted_frame)
                if not ok_enc:
                    raise RuntimeError(f"Không thể mã hóa ảnh đầu ra với phần mở rộng {self.ext}")
                enc_buf.tofile(self.video_out_path)
                tbar.update(1)
                self.progress_total = 100
            else:
                # EN: Choose the processing function for the selected mode
                # VI: Chọn hàm xử lý theo chế độ đã chọn
                active_mode = getattr(self, 'inpaint_mode', None)
                if not isinstance(active_mode, InpaintMode):
                    active_mode = config.inpaintMode.value
                is_moving = self._is_moving_tracking_enabled()
                if is_moving:
                    inpaint_engine = self._moving_engine(active_mode)
                    self.video_inpaint(tbar, inpaint_engine)
                elif active_mode == InpaintMode.PROPAINTER:
                    self.propainter_mode(tbar)
                elif active_mode == InpaintMode.SMART_AUTO:
                    self.smart_auto_mode(tbar)
                elif active_mode == InpaintMode.STTN_AUTO:
                    self.sttn_auto_mode(tbar)
                elif active_mode == InpaintMode.STTN_DET:
                    self.video_inpaint(tbar, self.sttn_det_inpaint)
                elif active_mode == InpaintMode.LAMA:
                    self.video_inpaint(tbar, self.lama_inpaint)
                elif active_mode == InpaintMode.OPENCV:
                    self.video_inpaint(tbar, OpenCVInpaint())
                else:
                    raise Exception(f'inpaint mode: {active_mode} not implemented')
        finally:
            try:
                if getattr(self, 'video_cap', None) is not None:
                    self.video_cap.release()
            except Exception:
                pass
            self._close_clean_plates()
            try:
                if getattr(self, 'video_writer', None) is not None:
                    self.video_writer.release()
            except Exception:
                pass

        if not self.is_picture:
            # EN: Put the original audio into the new video
            # VI: Ghép âm thanh gốc vào video mới
            self.merge_audio_to_video()
            
            # Apply MMO effects only when bypass feature is explicitly enabled
            mmo_enabled = bool(getattr(config, 'mmoBypassEnabled', None) and config.mmoBypassEnabled.value)
            if mmo_enabled and getattr(config, 'mmoHorizontalFlip', None):
                if config.mmoHorizontalFlip.value or config.mmoSpeedMultiplier.value != 1.0 or config.mmoCropPercentage.value > 0:
                    from src.core.tools.mmo_fx import MMOFXEngine
                    self.append_output("[MMO FX] Đang áp dụng các bộ lọc lách bản quyền...")
                    out_base, out_ext = os.path.splitext(self.video_out_path)
                    mmo_out_path = f"{out_base}_mmo{out_ext or '.mp4'}"
                    success = MMOFXEngine.apply_copyright_bypass(
                        self.video_out_path, 
                        mmo_out_path,
                        horizontal_flip=config.mmoHorizontalFlip.value,
                        speed_multiplier=config.mmoSpeedMultiplier.value,
                        crop_percentage=config.mmoCropPercentage.value
                    )
                    if success and os.path.exists(mmo_out_path):
                        import shutil
                        shutil.move(mmo_out_path, self.video_out_path)
                        self.append_output("[MMO FX] Hoàn tất áp dụng bộ lọc MMO!")
                    else:
                        self.append_output("[MMO FX] Lỗi khi áp dụng bộ lọc MMO!")

        if self.video_temp_file is not None and os.path.exists(self.video_temp_file.name):
            try:
                os.remove(self.video_temp_file.name)
            except Exception:
                pass

        expected_frames = self.expected_output_frames()
        expected_fps = float(self.fps) if not self.is_picture else 0.0
        require_audio = bool(getattr(self, 'source_has_audio', False)) and not self.is_picture
        if getattr(self, 'audio_merge_failed', False) or not verify_media_output(
            self.video_out_path,
            is_picture=self.is_picture,
            expected_frames=expected_frames,
            expected_fps=expected_fps,
            require_audio=require_audio,
        ):
            self.run_status = "failed"
            self.is_successful_merged = False
            raise RuntimeError(f"Tệp kết quả đầu ra không hợp lệ, bị thiếu khung hình hoặc mất âm thanh: {self.video_out_path}")

        if self.run_status == "pending":
            self.run_status = "success"
        self.is_successful_merged = True
        self.append_output(tr['Main']['FinishedProcessing'].format(self.video_out_path))
        self.append_output(tr['Main']['ProcessingTime'].format(round(time.time() - start_time)))
        self.isFinished = True

    def log_model(self):
        inpaint_labels = list(tr['InpaintMode'].values())
        mode_idx = list(InpaintMode).index(config.inpaintMode.value)
        model_friendly_name = inpaint_labels[mode_idx] if mode_idx < len(inpaint_labels) else str(config.inpaintMode.value.value)
        model_device = 'CPU'
        if config.inpaintMode.value != InpaintMode.OPENCV and self.hardware_accelerator.has_accelerator():
            accelerator_name = self.hardware_accelerator.accelerator_name
            if accelerator_name == 'DirectML' and config.inpaintMode.value in [InpaintMode.STTN_AUTO, InpaintMode.STTN_DET]:
                model_device = 'DirectML'
            if self.hardware_accelerator.has_cuda() or self.hardware_accelerator.has_mps():
                model_device = accelerator_name
        self.append_output(tr['Main']['SubtitleRemoverModel'].format(f"{model_friendly_name} ({model_device})"))
        providers = ", ".join(self.hardware_accelerator.onnx_providers)
        providers_str = f" ({providers})" if providers else ""
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        detect_mode_index = [e.value for e in SubtitleDetectMode].index(mode_val)
        detect_mode_name = list(tr['SubtitleDetectMode'].values())[detect_mode_index]
        self.append_output(tr['Main']['SubtitleDetectionModel'].format(f"{detect_mode_name}{providers_str}"))

    @staticmethod
    def _run_ffmpeg_quiet(cmd, timeout=600):
        """Thực thi lệnh FFmpeg an toàn, không làm rò rỉ file handle và ẩn cửa sổ console trên Windows."""
        startupinfo = None
        creationflags = 0
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = 0x08000000
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            startupinfo=startupinfo,
            creationflags=creationflags,
        )

    def expected_output_frames(self) -> int:
        """Số khung hình phải có trong tệp kết quả, đã tính thay đổi tốc độ phát."""
        if self.is_picture:
            return 0
        frames = int(self.frame_count)
        if frames > 0 and getattr(config, 'mmoBypassEnabled', None) and config.mmoBypassEnabled.value:
            speed = float(getattr(getattr(config, 'mmoSpeedMultiplier', None), 'value', 1.0) or 1.0)
            if speed > 0 and abs(speed - 1.0) > 1e-3:
                frames = max(1, int(round(frames / speed)))
        return frames

    # EN: Adds the original audio to the cleaned video. Copying the stream is tried first
    # because it is fast and lossless.
    # VI: Ghép âm thanh gốc vào video đã xóa chữ. Ưu tiên sao chép nguyên luồng âm thanh vì
    # nhanh và không giảm chất lượng.
    def merge_audio_to_video(self):
        if not os.path.exists(self.video_temp_file.name):
            self.run_status = "failed"
            self.is_successful_merged = False
            self.append_output("[Lỗi] Không tìm thấy tệp video tạm sau khi xóa phụ đề.")
            return

        # Xác minh tệp video tạm đã đủ khung hình trước khi ghép âm thanh để báo đúng nguyên nhân nếu hỏng
        if not verify_media_output(
            self.video_temp_file.name,
            is_picture=False,
            expected_frames=self.frame_count,
            expected_fps=self.fps,
            require_audio=False,
        ):
            self.run_status = "failed"
            self.is_successful_merged = False
            self.append_output("[Lỗi] Tệp video tạm sau xóa phụ đề không hợp lệ hoặc bị thiếu khung hình.")
            return

        source_has_audio = getattr(self, 'source_has_audio', None)
        if source_has_audio is None:
            source_has_audio = has_audio_stream(self.video_path)
            self.source_has_audio = source_has_audio

        last_ffmpeg_err = ""

        # 1. Thử ghép trực tiếp và sao chép (copy) luồng âm thanh gốc
        if source_has_audio:
            audio_merge_command = [
                FFmpegCLI.instance().ffmpeg_path,
                "-y",
                "-i", self.video_temp_file.name,
                "-i", self.video_path,
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "copy",
                "-movflags", "+faststart",
                "-loglevel", "error",
                self.video_out_path
            ]
            try:
                res = self._run_ffmpeg_quiet(audio_merge_command, timeout=600)
                if res.returncode == 0 and verify_media_output(
                    self.video_out_path,
                    is_picture=False,
                    expected_frames=self.frame_count,
                    expected_fps=self.fps,
                    require_audio=source_has_audio,
                ):
                    self.is_successful_merged = True
                elif res.stderr:
                    last_ffmpeg_err = res.stderr.decode("utf-8", errors="ignore").strip()
            except Exception as exc:
                last_ffmpeg_err = str(exc)

            # 2. Thử ghép và encode lại âm thanh thành AAC (phòng khi định dạng âm thanh gốc không tương thích với MP4)
            if not self.is_successful_merged:
                audio_encode_command = [
                    FFmpegCLI.instance().ffmpeg_path,
                    "-y",
                    "-i", self.video_temp_file.name,
                    "-i", self.video_path,
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-movflags", "+faststart",
                    "-loglevel", "error",
                    self.video_out_path
                ]
                try:
                    res2 = self._run_ffmpeg_quiet(audio_encode_command, timeout=600)
                    if res2.returncode == 0 and verify_media_output(
                        self.video_out_path,
                        is_picture=False,
                        expected_frames=self.frame_count,
                        expected_fps=self.fps,
                        require_audio=source_has_audio,
                    ):
                        self.is_successful_merged = True
                    elif res2.stderr:
                        last_ffmpeg_err = res2.stderr.decode("utf-8", errors="ignore").strip()
                except Exception as exc:
                    last_ffmpeg_err = str(exc)

        # 3. Xử lý khi ghép âm thanh không thành công
        if not self.is_successful_merged:
            if source_has_audio:
                self.audio_merge_failed = True
                self.is_successful_merged = False
                self.run_status = "failed"
                detail_err = f" Chi tiết FFmpeg: {last_ffmpeg_err}" if last_ffmpeg_err else ""
                self.append_output(f"[Lỗi] Không thể ghép luồng âm thanh gốc vào video kết quả. Đã hủy xuất tệp bị mất tiếng.{detail_err}")
                if os.path.exists(self.video_out_path):
                    try:
                        os.remove(self.video_out_path)
                    except Exception:
                        pass
                return
            else:
                try:
                    shutil.copyfile(self.video_temp_file.name, self.video_out_path)
                    if verify_media_output(
                        self.video_out_path,
                        is_picture=False,
                        expected_frames=self.frame_count,
                        expected_fps=self.fps,
                        require_audio=False,
                    ):
                        self.is_successful_merged = True
                except Exception as e:
                    self.append_output(f"[Lỗi] Không thể sao chép tệp video đầu ra: {e}")
        if config.burnTranslatedSubtitles.value and hasattr(self, 'ass_file_path') and os.path.exists(self.ass_file_path):
            self.append_output("[Thông báo] Đang ghép phụ đề mới vào video kết quả...")
            base_no_ext = os.path.splitext(self.video_out_path)[0]
            temp_burned = f"{base_no_ext}_burned.mp4"
            ass_escaped = (
                self.ass_file_path
                .replace("\\", "/")
                .replace(":", "\\:")
                .replace("'", "\\'")
                .replace("[", "\\[")
                .replace("]", "\\]")
                .replace(",", "\\,")
            )
            
            encoders = [["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast"]]
            if "CUDAExecutionProvider" in self.hardware_accelerator.onnx_providers:
                encoders.insert(0, ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-preset", "p5"])
            color_args = build_color_metadata_ffmpeg_args(getattr(self, 'color_metadata', None))
            burned = False
            burn_error = ""
            for v_enc_args in encoders:
                burn_cmd = [
                    FFmpegCLI.instance().ffmpeg_path,
                    "-y",
                    "-i", self.video_out_path,
                    "-vf", f"subtitles='{ass_escaped}'",
                    *v_enc_args,
                    *color_args,
                    "-c:a", "copy",
                    "-movflags", "+faststart",
                    "-loglevel", "error",
                    temp_burned
                ]
                try:
                    # Video dài cần nhiều hơn 10 phút, tính tối thiểu 5 khung hình mỗi giây.
                    burn_res = self._run_ffmpeg_quiet(burn_cmd, timeout=max(600, int(self.frame_count) // 5))
                    if burn_res.returncode == 0 and verify_media_output(
                        temp_burned,
                        expected_frames=self.frame_count,
                        expected_fps=self.fps,
                        require_audio=bool(source_has_audio),
                    ):
                        shutil.move(temp_burned, self.video_out_path)
                        burned = True
                        break
                    burn_error = (burn_res.stderr or b"").decode("utf-8", errors="ignore").strip()
                except Exception as e:
                    burn_error = str(e)
            if burned:
                self.append_output("[Hoàn tất] Đã ghép phụ đề mới vào video thành công!")
            else:
                if self.run_status in ("pending", "success"):
                    self.run_status = "partial"
                self.append_output(f"[Lỗi] Lỗi ghép phụ đề mới: {burn_error}")
                if os.path.exists(temp_burned):
                    try:
                        os.remove(temp_burned)
                    except OSError:
                        pass

        # Giải phóng tệp tạm (đã được close ở trên)
        pass

    def process_subtitle_translation(self, continuous_frame_no_list):
        """
        Dịch thuật phụ đề và xuất file .srt / .ass
        """
        if not config.translateSubtitles.value and not config.burnTranslatedSubtitles.value:
            return

        self.append_output("[Hệ thống] Đang thực hiện dịch thuật phụ đề...")
        items = []
        for start_f, end_f in continuous_frame_no_list:
            items.append({
                'start_frame': start_f,
                'end_frame': end_f,
                'text': f"Phụ đề đoạn {start_f}-{end_f}"
            })

        if not items:
            return

        target_lang = config.targetLanguage.value
        translator = SubtitleTranslator()
        blocks = []
        for idx, it in enumerate(items, 1):
            blocks.append(SubtitleBlock(
                index=idx,
                start_time="00:00:00,000",
                end_time="00:00:01,000",
                text=it['text'],
            ))
        try:
            translated_blocks = translator.translator.translate_blocks(
                blocks, source_lang="auto", target_lang=target_lang
            )
            for it, blk in zip(items, translated_blocks):
                it['translated_text'] = blk.translated_text or blk.text
        except Exception:
            for it in items:
                it['translated_text'] = it['text']

        base_name = os.path.splitext(self.video_out_path)[0]
        srt_path = f"{base_name}_translated.srt"
        ass_path = f"{base_name}_translated.ass"

        SubtitleExporter.export_srt(srt_path, items, self.fps)
        SubtitleExporter.export_ass(ass_path, items, self.fps)
        self.ass_file_path = ass_path
        self.append_output(f"[Hoàn tất] Đã xuất file phụ đề dịch: {os.path.basename(srt_path)} và {os.path.basename(ass_path)}")

    def get_adaptive_propainter_max_load(self, frame_w: int = 1280, frame_h: int = 720, mask: Optional[np.ndarray] = None) -> int:
        """
        Trả về propainterMaxLoadNum theo công thức thực dụng:
        N_safe = floor((V_available * alpha) / M_frame(W, H, crop, dtype))
        - CHẾ ĐỘ THỦ CÔNG (autoHardwareTuning = False): Dùng giá trị thủ công do người dùng cấu hình.
        - CHẾ ĐỘ TỰ ĐỘNG (autoHardwareTuning = True): Tự động đo VRAM còn trống và kích thước khung hình / vùng crop để đặt tải tối ưu, chống tràn bộ nhớ.
        """
        user_fixed = config.propainterMaxLoadNum.value

        # 1. CHẾ ĐỘ THỦ CÔNG
        if not config.autoHardwareTuning.value:
            self.append_output(f"[Chế độ Thủ công] Tôn trọng cài đặt Advanced Settings: ProPainter Max Load = {user_fixed}")
            return user_fixed

        # 2. CHẾ ĐỘ TỰ ĐỘNG
        if torch is None or not torch.cuda.is_available():
            safe_load = 10
            self.append_output(f"[Chế độ Tự động - CPU] Đặt ProPainter Max Load = {safe_load}")
            return safe_load

        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            # Trên Windows, torch không thấy phần bộ nhớ của chương trình khác.
            card = card_free_mb()
            free_bytes = free_bytes if card is None else min(free_bytes, card * 1024 ** 2)
            free_vram_gb = free_bytes / (1024 ** 3)
            total_vram_gb = total_bytes / (1024 ** 3)

            # Tính diện tích xử lý: nếu có mask, tính vùng crop thực tế mà ProPainter sẽ cắt
            effective_w = max(320, int(frame_w))
            effective_h = max(240, int(frame_h))
            if mask is not None and np.any(mask > 0):
                split_h = int(effective_w * 3 / 16)
                effective_h = min(effective_h, max(split_h, 120))

            # Ước lượng bộ nhớ cho 1 frame ở float16:
            # Baseline cho 720p (1280x720 ~ 0.92M pixel) là ~0.08 GB/frame cho luồng quang học RAFT và lan truyền đặc trưng
            baseline_pixels = 1280 * 720
            cur_pixels = effective_w * effective_h
            m_frame_gb = max(0.035, 0.08 * (cur_pixels / baseline_pixels))

            # Hệ số an toàn alpha = 0.70 để dành VRAM cho trọng số mô hình và bộ đệm CUDA
            alpha = 0.70
            v_avail_gb = max(0.5, free_vram_gb - 0.8)
            n_calc = int(np.floor((v_avail_gb * alpha) / m_frame_gb))

            safe_load = min(75, max(6, n_calc))

            self.append_output(
                f"[Chế độ Tự động] VRAM trống: {free_vram_gb:.1f}GB/{total_vram_gb:.1f}GB | "
                f"Độ phân giải xử lý: {effective_w}x{effective_h} | "
                f"ProPainter Max Load = {safe_load} khung hình"
            )
            return safe_load
        except Exception:
            return min(user_fixed, 20)

    # EN: When the GPU runs out of memory, the batch is halved and retried. As a last resort
    # LaMa handles the frames one by one.
    def _execute_propainter_with_oom_recovery(self, propainter_model, batch, mask):
        """
        Thực thi ProPainter với cơ chế tự động thử lại khi tràn bộ nhớ đồ họa:
        1. Thử xử lý cả đợt khung hình.
        2. Nếu gặp OutOfMemoryError, dọn cache CUDA, chia đôi đợt khung hình và thử lại từng nửa.
        3. Nếu chia nhỏ đến mức tối thiểu (< 6 khung hình) mà vẫn tràn VRAM, tự động chuyển đổi sang
           mô hình LaMa từng khung hình để bảo toàn tiến trình xuất video, đồng thời đánh dấu cảnh báo
           vram_fallback_used = True để cổng kiểm soát chất lượng không tự động coi là đạt.
        """
        from src.ai_engines.text_reader import rest_all
        rest_all()
        try:
            return propainter_model(batch, mask)
        except Exception as exc:
            err_msg = str(exc).lower()
            is_oom = "out of memory" in err_msg or "cuda out of memory" in err_msg
            oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            if oom_cls is not None and isinstance(oom_cls, type) and isinstance(exc, oom_cls):
                is_oom = True
            if not is_oom:
                raise

            # 1. Giải phóng bộ nhớ đệm
            gc.collect()
            if torch and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            # 2. Thử lại với đợt khung hình chia đôi nếu kích thước > 4
            if len(batch) > 4:
                mid = len(batch) // 2
                b1, b2 = batch[:mid], batch[mid:]
                m1 = mask[:mid] if isinstance(mask, list) else mask
                m2 = mask[mid:] if isinstance(mask, list) else mask
                self.append_output(
                    f"[Cảnh báo VRAM] Tràn bộ nhớ đồ họa khi xử lý {len(batch)} khung hình. "
                    f"Tự động chia nhỏ đợt ({len(b1)} và {len(b2)} khung hình) để thử lại..."
                )
                res1 = self._execute_propainter_with_oom_recovery(propainter_model, b1, m1)
                if getattr(self, 'vram_fallback_used', False):
                    lama_engine = self.lama_inpaint
                    res2 = []
                    for idx_f, single_frame in enumerate(b2):
                        single_m = m2[idx_f] if isinstance(m2, list) else m2
                        res_f = lama_engine([single_frame], single_m)
                        res2.append(res_f[0] if isinstance(res_f, list) else res_f)
                else:
                    res2 = self._execute_propainter_with_oom_recovery(propainter_model, b2, m2)
                return res1 + res2

            # 3. Khi đã chia nhỏ mà vẫn tràn bộ nhớ: giải phóng ProPainter rồi chuyển sang LaMa từng khung hình
            self.vram_fallback_used = True
            self.append_output(
                "[Cảnh báo VRAM] Đã thử giảm đợt nhưng bộ nhớ đồ họa vẫn đầy. "
                "Tự động chuyển đổi sang mô hình LaMa từng khung hình để bảo toàn tệp video; "
                "kết quả sẽ được đánh dấu cảnh báo để kiểm tra lại chất lượng."
            )
            ModelCacheManager.evict("propainter")
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            lama_engine = self.lama_inpaint
            fallback_res = []
            for idx_f, single_frame in enumerate(batch):
                single_m = mask[idx_f] if isinstance(mask, list) else mask
                res_f = lama_engine([single_frame], single_m)
                fallback_res.append(res_f[0] if isinstance(res_f, list) else res_f)
            return fallback_res

    def get_adaptive_sttn_max_load(self) -> int:
        """
        Trả về sttnMaxLoadNum.
        - CHẾ ĐỘ THỦ CÔNG (autoHardwareTuning = False): Dùng 100% giá trị thủ công do người dùng fix trong Advanced Settings.
        - CHẾ ĐỘ TỰ ĐỘNG (autoHardwareTuning = True): Tự động đo VRAM còn trống để đặt tham số an toàn tối ưu.
        """
        user_fixed = config.sttnMaxLoadNum.value
        
        # 1. CHẾ ĐỘ THỦ CÔNG (MANUAL MODE)
        if not config.autoHardwareTuning.value:
            self.append_output(f"[Chế độ Thủ công] Tôn trọng cài đặt Advanced Settings: STTN Max Load = {user_fixed}")
            return user_fixed

        # 2. CHẾ ĐỘ TỰ ĐỘNG (AUTO MODE)
        if torch is None or not torch.cuda.is_available():
            safe_load = 20
            self.append_output(f"[Chế độ Tự động - CPU] Đặt STTN Max Load = {safe_load}")
            return safe_load

        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            # Trên Windows, torch không thấy phần bộ nhớ của chương trình khác.
            card = card_free_mb()
            free_bytes = free_bytes if card is None else min(free_bytes, card * 1024 ** 2)
            free_vram_gb = free_bytes / (1024 ** 3)
            total_vram_gb = total_bytes / (1024 ** 3)

            if free_vram_gb >= 10:
                safe_load = 100
            elif free_vram_gb >= 6:
                safe_load = 60
            elif free_vram_gb >= 3:
                safe_load = 30
            else:
                safe_load = 15

            self.append_output(f"[Chế độ Tự động] VRAM trống: {free_vram_gb:.1f}GB/{total_vram_gb:.1f}GB -> Tự động đặt AI Max Load = {safe_load} khung hình/lô")
            return safe_load
        except Exception:
            return min(user_fixed, 40)

    @property
    def lama_inpaint(self):
        if getattr(self, '_lama_inpaint_override', None) is not None:
            return self._lama_inpaint_override
        if LamaInpaint is None or config.inpaintMode.value == InpaintMode.OPENCV:
            return OpenCVInpaint()
        def load():
            model_path = os.path.join(self.model_config.LAMA_MODEL_DIR, 'big-lama.pt')
            device = self.hardware_accelerator.device if self.hardware_accelerator.has_cuda() or self.hardware_accelerator.has_mps() else (torch.device("cpu") if torch is not None else "cpu")
            return LamaInpaint(device, model_path)
        return ModelCacheManager.get_model("lama", load)

    @lama_inpaint.setter
    def lama_inpaint(self, value):
        self._lama_inpaint_override = value

    @property
    def sttn_det_inpaint(self):
        def load():
            return STTNDetInpaint(self.hardware_accelerator.device, self.model_config.STTN_DET_MODEL_PATH)
        return ModelCacheManager.get_model("sttn_det", load)

    @property
    def propainter_inpaint(self):
        max_load = self.get_adaptive_propainter_max_load(
            frame_w=getattr(self, 'frame_width', 1280) or 1280,
            frame_h=getattr(self, 'frame_height', 720) or 720,
        )
        has_cuda = self.hardware_accelerator.has_cuda()
        use_fp16 = bool(has_cuda)
        def load():
            device = self.hardware_accelerator.device if has_cuda or self.hardware_accelerator.has_mps() else (torch.device("cpu") if torch is not None else "cpu")
            return PropainterInpaint(device, self.model_config.PROPAINTER_MODEL_DIR, max_load, use_fp16=use_fp16)
        model = ModelCacheManager.get_model("propainter", load, param_key=(use_fp16,))
        if model is not None:
            model.sub_video_length = max_load
        return model


# Tên lớp tương thích ngược cho các mô-đun hoặc kiểm thử kế thừa
SubtitleRemover = GUISubtitleRemover

__all__ = [
    "GUISubtitleRemover",
    "SubtitleRemover",
    "ModelCacheManager",
    "verify_media_output",
]


if __name__ == '__main__':
    multiprocessing.set_start_method("spawn")
    from src.core.tools.args_handler import parse_args
    args = parse_args()
    # force english
    config.set(config.interface, 'en')
    TRANSLATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'interface', f"{config.interface.value}.ini")
    tr.read(TRANSLATION_FILE, encoding='utf-8')
    sr = GUISubtitleRemover(args.input)
    if not is_video_or_image(args.input):
        sr.append_output(f'Error: {args.input} is not supported or is corrupted.')
        exit(-1)
    sr.sub_areas = args.subtitle_area_coords
    sr.video_out_path = args.output
    config.inpaintMode.value = args.inpaint_mode
    sr.run()
        
