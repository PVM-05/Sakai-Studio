# EN: Region-based subtitle removal page. The heavy work runs in a separate process, and this
# page shows its progress and preview.
# VI: Trang xóa phụ đề theo vùng. Phần xử lý nặng chạy trong tiến trình riêng, trang này hiển
# thị tiến độ và ảnh xem trước.
import os
import cv2
import numpy as np
import json
from pathlib import Path
import threading
import multiprocessing
import time
import traceback
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QDialog, QSizePolicy, QSplitter, QStackedWidget
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtCore import Slot, QRect, Signal, Qt, QThread, QTimer
from PySide6 import QtWidgets, QtCore
from datetime import datetime
from qfluentwidgets import (BodyLabel, CaptionLabel, FluentIcon, InfoBar, InfoBarPosition, PrimaryPushButton,
                            ProgressBar, PushButton, ScrollArea, StrongBodyLabel, TextEdit, TransparentPushButton,
                            TransparentToggleToolButton)
from src.desktop.ui.setting_interface import SettingInterface
from src.desktop.ui.component.design import (PAGE_MARGINS, ActionBar, MoreButton, PageHeader,
                                             StudioPanel, set_tone, show_when_enabled)
from src.desktop.ui.component.timeline import Timeline
from src.desktop.ui.component.quick import QuickSurface
from src.desktop.ui.component.video_display_component import VideoDisplayComponent
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskStatus, TaskOptions
from src.desktop.ui.icon.my_fluent_icon import MyFluentIcon
from src.core.config import config, tr
from src.core.tools.constant import InpaintMode, SubtitleDetectMode
from src.core.tools.subtitle_remover_remote_call import SubtitleRemoverRemoteCall
from src.core.tools.process_manager import ProcessManager
from src.core.tools.common_tools import get_readable_path, is_image_file, read_image, is_video_file
from src.core.tools.subtitle_exporter import SubtitleExporter
from src.ai_engines.ocr_engine import VideoOcrEngine





from typing import List, Optional, Tuple, Dict, Any

# FastSrtExtractThread has been refactored and moved to ui/extractor_interface.py to prevent code duplication.


def _is_process_alive(pid: int) -> bool:
    """Kiểm tra tiến trình theo PID còn đang hoạt động hay đã kết thúc."""
    if not pid or int(pid) <= 0:
        return False
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes

            SYNCHRONIZE = 0x00100000
            WAIT_TIMEOUT = 0x00000102
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

            h_proc = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
            if not h_proc:
                return False
            try:
                return kernel32.WaitForSingleObject(h_proc, 0) == WAIT_TIMEOUT
            finally:
                kernel32.CloseHandle(h_proc)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


# EN: Runs inside the child process and ends it when the main application has closed, so no
# process is left behind.
# VI: Chạy trong tiến trình con và kết thúc nó khi ứng dụng chính đã đóng, tránh để lại tiến
# trình thừa.
def _start_parent_watchdog(parent_pid: int, temp_output_path: Optional[str] = None, interval: float = 2.0):
    """Khởi động luồng giám sát tiến trình cha để tự hủy tiến trình con nếu giao diện sập."""
    stop_event = threading.Event()

    def _watch():
        while not stop_event.wait(interval):
            if not _is_process_alive(parent_pid):
                if temp_output_path and os.path.exists(temp_output_path):
                    try:
                        os.remove(temp_output_path)
                    except Exception:
                        pass
                os._exit(1)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return stop_event


def _load_adjacent_video_frames(video_path: str, current_frame_idx: int, count: int = 5) -> List[np.ndarray]:
    """
    Tải danh sách các khung hình lân cận quanh vị trí hiện tại với việc kẹp biên an toàn.
    """
    if not video_path:
        return []
    target_path = get_readable_path(video_path) if 'get_readable_path' in globals() else video_path
    cap = cv2.VideoCapture(target_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    half = count // 2
    indices = [max(0, min(total - 1, current_frame_idx + offset)) for offset in range(-half, half + 1)]
    frame_cache = {}
    frames = []
    for idx in indices:
        if idx not in frame_cache:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                frame_cache[idx] = frame
            else:
                frame_cache[idx] = None
        cached = frame_cache.get(idx)
        if cached is not None:
            frames.append(cached.copy())

    cap.release()
    return frames


# EN: Quality gate after export: checks the result before the task is reported as finished.
# VI: Bước kiểm tra chất lượng sau khi xuất: xem xét kết quả trước khi báo hoàn thành.
def verify_media_quality(
    video_path: str,
    sub_areas: List[Tuple[int, int, int, int]],
    tracking_trajectory: Optional[Dict[int, Any]] = None,
    subtitle_intervals: Optional[List[Tuple[int, int]]] = None,
    fps: Optional[float] = None,
    fallback_used: bool = False,
    ab_sections: Optional[List[range]] = None,
) -> Dict[str, Any]:
    """
    Cổng kiểm soát chất lượng sau xuất:
    Lấy mẫu các khung hình trong tệp kết quả theo thời gian, thời điểm xuất hiện phụ đề
    và quỹ đạo bám đuổi để kiểm tra dấu vết chữ chưa sạch và độ nhấp nháy khung hình.
    Trả về từ điển gồm:
      - status: str ("PASS", "WARNING", "FAIL", "UNVERIFIED")
      - passed: bool (True nếu đạt hoặc cảnh báo nhẹ, False nếu phát hiện lỗi hoặc không thể xác minh)
      - residual_text_found: bool
      - flicker_score: float
      - message: str
      - diagnostics: Dict[str, Any]
    """
    default_res = {
        "status": "PASS",
        "passed": True,
        "residual_text_found": False,
        "flicker_score": 0.0,
        "message": "",
        "diagnostics": {
            "sampled_frame_indices": [],
            "total_frames": 0,
            "detector_errors": [],
            "text_detected_frames": [],
            "is_unverified": False,
        },
    }
    if not video_path or not sub_areas:
        return default_res

    target_path = get_readable_path(video_path) if 'get_readable_path' in globals() else video_path
    cap = cv2.VideoCapture(target_path)
    sampled_frames = []
    total_frames = 0
    frame_h, frame_w = 0, 0
    detector_errors: List[str] = []

    if cap.isOpened():
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        if video_fps <= 0 or np.isnan(video_fps):
            video_fps = 25.0

        if total_frames > 0:
            # Nếu tổng số khung hình nhỏ (<= 30), đọc tuần tự toàn bộ khung hình để tránh lỗi trôi vị trí tua khung hình
            if total_frames <= 30 and not ab_sections:
                curr_f = 0
                while curr_f < total_frames:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    if frame_h == 0 or frame_w == 0:
                        frame_h, frame_w = frame.shape[:2]
                    sampled_frames.append((curr_f, frame))
                    curr_f += 1
            else:
                candidate_set = set()
                # 1. Lấy mẫu đều theo thời gian (1.5s/khung hình)
                step = max(1, int(round(video_fps * 1.5)))
                for f_i in range(0, total_frames, step):
                    candidate_set.add(f_i)

                # 2. Lấy mẫu tại thời điểm bắt đầu và kết thúc từng track phụ đề
                if subtitle_intervals:
                    for interval in subtitle_intervals:
                        if isinstance(interval, (list, tuple)) and len(interval) >= 2:
                            s_f = int(round(interval[0]))
                            e_f = int(round(interval[1]))
                            candidate_set.add(max(0, min(total_frames - 1, s_f)))
                            candidate_set.add(max(0, min(total_frames - 1, e_f)))
                            candidate_set.add(max(0, min(total_frames - 1, (s_f + e_f) // 2)))

                # 3. Lấy mẫu tại các thời điểm tracker thay đổi vị trí
                if tracking_trajectory and isinstance(tracking_trajectory, dict):
                    prev_center = None
                    for t_frame, boxes in sorted(tracking_trajectory.items()):
                        if not (0 <= t_frame < total_frames) or not boxes:
                            continue
                        first_box = boxes[0] if isinstance(boxes, list) else boxes
                        if isinstance(first_box, (list, tuple)) and len(first_box) >= 4:
                            cy = (first_box[0] + first_box[1]) / 2.0
                            cx = (first_box[2] + first_box[3]) / 2.0
                            if prev_center is None:
                                prev_center = (cy, cx)
                                candidate_set.add(t_frame)
                            else:
                                dy = abs(cy - prev_center[0])
                                dx = abs(cx - prev_center[1])
                                if dy > 6.0 or dx > 6.0:
                                    candidate_set.add(t_frame)
                                    prev_center = (cy, cx)

                # Chữ ngoài phân đoạn A-B được giữ có chủ đích, không tính là chữ sót
                if ab_sections:
                    candidate_set = {f for f in candidate_set if any(f in sec for sec in ab_sections)}
                    if not candidate_set:
                        candidate_set = {
                            f for sec in ab_sections for f in (sec.start, (sec.start + sec.stop - 1) // 2, sec.stop - 1)
                            if 0 <= f < total_frames
                        }

                # 4. Kẹp giới hạn tối đa 30 khung hình, tối thiểu 5 khung hình
                sorted_candidates = sorted(list(candidate_set))
                if len(sorted_candidates) > 30:
                    picked_idxs = np.linspace(0, len(sorted_candidates) - 1, 30, dtype=int).tolist()
                    indices = sorted(list(dict.fromkeys([sorted_candidates[i] for i in picked_idxs])))
                elif len(sorted_candidates) < 5 and total_frames >= 5 and not ab_sections:
                    extra = np.linspace(0, total_frames - 1, 5, dtype=int).tolist()
                    indices = sorted(list(dict.fromkeys(sorted_candidates + extra)))
                else:
                    indices = sorted_candidates if sorted_candidates else list(range(min(total_frames, 5)))

                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        if frame_h == 0 or frame_w == 0:
                            frame_h, frame_w = frame.shape[:2]
                        sampled_frames.append((idx, frame))
        cap.release()
    else:
        cap.release()
        if 'is_image_file' in globals() and is_image_file(video_path):
            img = read_image(video_path) if 'read_image' in globals() else cv2.imread(video_path)
            if img is not None:
                frame_h, frame_w = img.shape[:2]
                sampled_frames = [(0, img)]
                total_frames = 1

    if not sampled_frames:
        return {
            "status": "UNVERIFIED",
            "passed": False,
            "residual_text_found": False,
            "flicker_score": 0.0,
            "message": "Không thể mở tệp video hoặc đọc khung hình để kiểm tra chất lượng.",
            "diagnostics": {
                "sampled_frame_indices": [],
                "total_frames": total_frames,
                "detector_errors": ["Không thể đọc khung hình video"],
                "text_detected_frames": [],
                "is_unverified": True,
            },
        }

    # Chuẩn hóa và kẹp biên an toàn cho tọa độ sub_areas tĩnh
    def _normalize_areas(areas_to_parse: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        res = []
        for area in areas_to_parse:
            y1, y2, x1, x2 = area[:4]
            if all(isinstance(v, (float, int)) and 0.0 <= v <= 1.0 for v in (y1, y2, x1, x2)) and max(y2, x2) <= 1.0 and (y2 > 0 or x2 > 0):
                y1 = int(round(y1 * frame_h))
                y2 = int(round(y2 * frame_h))
                x1 = int(round(x1 * frame_w))
                x2 = int(round(x2 * frame_w))
            else:
                y1, y2, x1, x2 = int(round(y1)), int(round(y2)), int(round(x1)), int(round(x2))
            y1 = max(0, min(frame_h, y1))
            y2 = max(0, min(frame_h, y2))
            x1 = max(0, min(frame_w, x1))
            x2 = max(0, min(frame_w, x2))
            if y2 > y1 and x2 > x1:
                res.append((y1, y2, x1, x2))
        return res

    static_parsed_areas = _normalize_areas(sub_areas)
    if not static_parsed_areas:
        return default_res

    # Tính độ nhấp nháy khung hình theo thời gian trên vùng phục hồi nền
    flicker_val = 0.0
    try:
        from src.core.quality import temporal_flicker_score
        roi_samples = []
        ymin_all = min(a[0] for a in static_parsed_areas)
        ymax_all = max(a[1] for a in static_parsed_areas)
        xmin_all = min(a[2] for a in static_parsed_areas)
        xmax_all = max(a[3] for a in static_parsed_areas)
        for idx, frame in sampled_frames:
            roi = frame[ymin_all:ymax_all, xmin_all:xmax_all]
            if roi.size > 0:
                roi_samples.append((idx, roi))
        if len(roi_samples) >= 2:
            score = temporal_flicker_score(roi_samples, max_frame_gap=max(1, total_frames))
            if score is not None:
                flicker_val = float(score)
    except Exception as fl_err:
        detector_errors.append(f"Không thể đo nhấp nháy khung hình: {fl_err}")

    # Khởi tạo lười bộ nhận diện chữ SubtitleDetect
    detector = None
    detector_initialized = False

    text_detected_frames: List[int] = []
    residual_texts: List[str] = []
    for idx, frame in sampled_frames:
        frame_has_text = False
        # Xác định vùng kiểm tra tại khung hình: ưu tiên tọa độ theo vết chuyển động nếu có
        cur_areas = static_parsed_areas
        if tracking_trajectory and isinstance(tracking_trajectory, dict):
            t_boxes = tracking_trajectory.get(idx) or tracking_trajectory.get(str(idx))
            if t_boxes:
                raw_boxes = t_boxes if isinstance(t_boxes, list) else [t_boxes]
                dynamic_areas = _normalize_areas(raw_boxes)
                if dynamic_areas:
                    cur_areas = dynamic_areas

        # 1. Kiểm tra nhanh bằng thuật toán mật độ cạnh kết hợp nhận diện chữ tồn dư
        try:
            from src.core.quality import residual_text_score, residual_ocr_verification
            for (y1, y2, x1, x2) in cur_areas:
                crop = frame[y1:y2, x1:x2]
                r_score = residual_text_score(crop)
                if r_score is not None and r_score > 0.18:
                    frame_has_text = True
                    break
                ocr_check = residual_ocr_verification(crop, threshold_chars=3)
                if ocr_check.get("has_residual", False):
                    frame_has_text = True
                    found_txt = ocr_check.get("text", "")
                    if found_txt:
                        residual_texts.append(f"Khung hình {idx}: {found_txt}")
                    break
        except Exception as r_err:
            detector_errors.append(f"Khung hình {idx} lỗi mật độ cạnh: {r_err}")

        # 2. Nếu kiểm tra nhanh chưa phát hiện thì mới dùng bộ nhận diện chữ OCR
        if not frame_has_text:
            if not detector_initialized:
                detector_initialized = True
                try:
                    from src.core.tools.subtitle_detect import SubtitleDetect
                    detector = SubtitleDetect(video_path, cur_areas)
                except Exception as det_init_err:
                    detector = None
                    detector_errors.append(f"Không thể khởi tạo bộ nhận diện phụ đề: {det_init_err}")
            if detector is not None:
                try:
                    boxes = detector.detect_subtitle(frame)
                    if boxes and len(boxes) > 0:
                        frame_has_text = True
                except Exception as det_run_err:
                    detector_errors.append(f"Khung hình {idx} lỗi quét phụ đề: {det_run_err}")

        if frame_has_text:
            text_detected_frames.append(idx)

    sampled_indices = [idx for idx, _ in sampled_frames]
    diagnostics = {
        "sampled_frame_indices": sampled_indices,
        "total_frames": total_frames,
        "detector_errors": detector_errors,
        "text_detected_frames": text_detected_frames,
        "residual_texts": residual_texts,
        "is_unverified": False,
    }

    threshold = 2 if len(sampled_frames) >= 2 else 1
    # 1. Phát hiện chữ còn sót -> FAIL
    if len(text_detected_frames) >= threshold:
        return {
            "status": "FAIL",
            "passed": False,
            "residual_text_found": True,
            "flicker_score": flicker_val,
            "message": "Phát hiện dấu vết chữ chưa sạch tại các khung hình đã xử lý. Khuyến nghị: tăng khoảng đệm mặt nạ hoặc chuyển đổi mô hình phục hồi nền.",
            "diagnostics": diagnostics,
        }

    # 2. Bộ nhận diện chữ bị lỗi toàn bộ -> UNVERIFIED (không được mặc định là sạch)
    if detector_errors and len(detector_errors) >= len(sampled_frames) and len(sampled_frames) > 0:
        diagnostics["is_unverified"] = True
        return {
            "status": "UNVERIFIED",
            "passed": False,
            "residual_text_found": False,
            "flicker_score": flicker_val,
            "message": "Bộ nhận diện chữ gặp sự cố trên toàn bộ khung hình lấy mẫu. Không thể xác nhận độ sạch của video.",
            "diagnostics": diagnostics,
        }

    # 3. Hiện tượng nhấp nháy khung hình vượt ngưỡng thử nghiệm (>= 0.35) -> WARNING
    if flicker_val >= 0.35:
        return {
            "status": "WARNING",
            "passed": True,
            "residual_text_found": False,
            "flicker_score": flicker_val,
            "message": f"Vùng phục hồi nền có hiện tượng nhấp nháy khung hình (chỉ số: {flicker_val:.2f} >= 0.35). Cần kiểm tra lại hoặc bật tính năng làm mượt thời gian.",
            "diagnostics": diagnostics,
        }

    # 4. Sử dụng mô hình dự phòng do thiếu bộ nhớ đồ họa -> WARNING
    if fallback_used:
        return {
            "status": "WARNING",
            "passed": True,
            "residual_text_found": False,
            "flicker_score": flicker_val,
            "message": "Video đã được xử lý qua mô hình dự phòng từng khung hình do thiếu bộ nhớ đồ họa; cần kiểm tra lại chất lượng thực tế.",
            "diagnostics": diagnostics,
        }

    # 5. Có một số lỗi nhận diện nhỏ nhưng không phải toàn bộ -> WARNING
    if detector_errors:
        return {
            "status": "WARNING",
            "passed": True,
            "residual_text_found": False,
            "flicker_score": flicker_val,
            "message": "Một số khung hình lấy mẫu không thể quét chữ do lỗi công cụ nhận diện; cần kiểm tra lại trước khi bàn giao.",
            "diagnostics": diagnostics,
        }

    # 6. Đạt toàn diện -> PASS
    return {
        "status": "PASS",
        "passed": True,
        "residual_text_found": False,
        "flicker_score": flicker_val,
        "message": "Đã kiểm tra chất lượng: Không phát hiện chữ còn sót và không có hiện tượng nhấp nháy bất thường.",
        "diagnostics": diagnostics,
    }

# EN: Connects the video display, the task queue and the removal process.
# VI: Kết nối khung video, hàng đợi và tiến trình xóa phụ đề.
class HomeInterface(QWidget):
    progress_signal = Signal(int, bool, int)
    append_log_signal = Signal(list)
    update_preview_with_comp_signal = Signal(list)
    task_error_signal = Signal(object)
    toggle_buttons_signal = Signal(bool)
    preview_focus_changed = Signal()
    task_status_signal = Signal(int, object)  # (task_index, TaskStatus)
    task_progress_signal = Signal(int, int)  # (task_index, progress)
    select_task_signal = Signal(int)  # task_index
    # Tín hiệu trả kết quả inpaint preview từ background thread về UI thread
    mask_preview_result_signal = Signal(object, object)  # (result_frame, error_info)
    # Tín hiệu trả khung hình tua bất đồng bộ (background thread -> UI thread)
    async_seek_signal = Signal(object, int)
    # Tín hiệu trả kết quả nhận diện chữ AI (background thread -> UI thread)
    auto_detect_result_signal = Signal(object)
    track_motion_finished_signal = Signal(object)
    srt_exported_signal = Signal(str)
    task_finished_notify_signal = Signal(str, str, str)
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("HomeInterface")
        self.video_path = None
        self.current_video_path = None
        self.current_frame = None
        self.current_frame_no = 0
        self.video_cap = None
        self.fps = None
        self.frame_count = None
        self.frame_width = None
        self.frame_height = None
        self.se = None

        self.xmin = None
        self.xmax = None
        self.ymin = None
        self.ymax = None

        self.auto_scroll = True
        # EN: Stop signal that is safe between threads
        # VI: Tín hiệu dừng an toàn giữa các luồng
        self._stop_event = threading.Event()
        self._worker_thread = None
        self.running_process = None
        # EN: Mode to restore after an image forced another one
        # VI: Chế độ cần khôi phục sau khi ảnh tĩnh buộc đổi chế độ
        self._saved_inpaint_mode = None
        # EN: Lock that protects video_cap
        # VI: Khóa bảo vệ video_cap giữa các luồng
        self._video_cap_lock = threading.Lock()
        self.is_queue_paused = False  # Trạng thái tạm dừng hàng đợi

        self.current_processing_task_index = -1
        self._last_selected_task_index = -1
        self._is_processing = False
        self._preview_request_id = 0
        self._auto_detect_request_id = 0
        self._clip_revision = 0
        self._track_target_task_index = -1
        self._cached_paddle_sig = None
        self.last_exported_srt_path = None
        self.last_output_path = None

        # Biến trạng thái tua mượt liên tục & RAM Frame Cache
        self._is_seeking_frame = False
        self._current_seeking_value = None
        self._cache_lock = threading.RLock()
        self._frame_cache = {}  # {frame_no: frame_ndarray}
        self._preload_thread = None
        self._preload_cancel = None
        self._cached_rapid_engine = None
        self._cached_paddle_engine = None

        self.__init_widgets()
        self._update_manual_tools_state()
        self.progress_signal.connect(self.update_progress)
        self.append_log_signal.connect(self.append_log)
        self.update_preview_with_comp_signal.connect(self.update_preview_with_comp)
        self.task_error_signal.connect(self.on_task_error)
        self.toggle_buttons_signal.connect(self._toggle_buttons)
        self.task_status_signal.connect(lambda idx, status: self.task_list_component.update_task_status(idx, status))
        self.task_progress_signal.connect(self.task_list_component.update_task_progress)
        self.select_task_signal.connect(self.task_list_component.select_task)
        # Kết nối signal trả kết quả xem trước (background thread → UI thread)
        self.mask_preview_result_signal.connect(self._on_mask_preview_result)
        self.async_seek_signal.connect(self._apply_seek_frame)
        self.auto_detect_result_signal.connect(self._apply_auto_detected_rects)
        self.track_motion_finished_signal.connect(self._on_track_motion_finished)
        self.srt_exported_signal.connect(self._on_srt_exported)
        self.task_finished_notify_signal.connect(self._on_task_finished_notify)

    def __init_widgets(self):
        """Đặt khung xem giữa hàng đợi, bảng thiết lập và timeline."""
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(7)
        left, top, right, bottom = PAGE_MARGINS
        main_layout.setContentsMargins(left, top - 2, right, bottom - 2)
        self.header = PageHeader("Trình biên tập", parent=self)
        main_layout.addWidget(self.header)
        self.header.heading.setTitle("Bàn dựng")

        self.main_splitter = QSplitter(Qt.Horizontal, self)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)

        left_container = QWidget(self)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(8)
        self.left_layout = left_layout

        # Trình phát video
        self.video_display_component = VideoDisplayComponent(self)
        self.video_display_component.set_player_mode("remover")
        self.video_display_component.control_container.show()
        self.video_display_component.ab_sections_changed.connect(self.ab_sections_changed)
        self.video_display_component.selections_changed.connect(self.selections_changed)
        self.video_display_component.protected_areas_changed.connect(self._on_protected_areas_changed)
        self.video_display_component.freehand_strokes_changed.connect(self._on_freehand_strokes_changed)
        self.video_display_component.auto_detect_clicked.connect(self._on_auto_detect_clicked)
        self.video_display_component.compare_mode_changed.connect(self._on_compare_mode_changed)
        self.video_display_component.set_empty_text("")
        self.video_display_component.enable_fit_to_space()
        self.video_display_component.setMinimumHeight(155)
        left_layout.addWidget(self.video_display_component, 1)

        self.video_display = self.video_display_component.video_display
        self.video_slider = self.video_display_component.video_slider
        self.video_slider.valueChanged.connect(self.slider_changed)

        # Thanh trạng thái gọn, tiến trình và vùng nhật ký thu gọn bên dưới trình phát video
        self.output_text = TextEdit(self)
        self.output_text.setMinimumHeight(140)
        self.output_text.setMaximumHeight(220)
        self.output_text.setReadOnly(True)
        self.output_text.document().setDocumentMargin(10)
        self.output_text.document().setMaximumBlockCount(1000)
        self.output_text.verticalScrollBar().valueChanged.connect(self.on_scroll_change)

        # Thanh tác vụ chung cho cả hai cột, nút Chạy luôn thấy dù cửa sổ nhỏ
        self.status_bar_card = ActionBar(self)
        self.status_card_layout = status_card_layout = self.status_bar_card.body
        self.summary_row = summary_row = self.status_bar_card.row

        self.status_summary_label = BodyLabel("Sẵn sàng xử lý video", self)
        # Một dòng, phần dài xem ở chú thích hoặc nhật ký để không đẩy lệch bố cục
        self.status_summary_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        summary_row.addWidget(self.status_summary_label, 1)

        self.btn_compare_preview = PushButton("So sánh", self)
        self.btn_compare_preview.setIcon(FluentIcon.VIEW)
        self.btn_compare_preview.setCheckable(True)
        self.btn_compare_preview.setEnabled(False)
        self.btn_compare_preview.setToolTip("Bật hoặc tắt màn kéo chia đôi so sánh trước và sau khi xem trước")
        self.btn_compare_preview.clicked.connect(self._toggle_compare_preview)
        show_when_enabled(self.btn_compare_preview)
        summary_row.addWidget(self.btn_compare_preview)

        self.btn_open_last_output = PushButton("Mở kết quả", self)
        self.btn_open_last_output.setIcon(FluentIcon.FOLDER)
        self.btn_open_last_output.setEnabled(False)
        self.btn_open_last_output.setToolTip("Mở thư mục chứa tệp vừa xuất")
        self.btn_open_last_output.clicked.connect(self._open_last_output_location)
        show_when_enabled(self.btn_open_last_output)
        summary_row.addWidget(self.btn_open_last_output)

        self.btn_toggle_log = PushButton("Xem nhật ký", self)
        self.btn_toggle_log.setIcon(FluentIcon.DOCUMENT)
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(False)
        self.btn_toggle_log.clicked.connect(self._toggle_log_panel)

        self.progress_detail_widget = QWidget(self)
        progress_detail_layout = QHBoxLayout(self.progress_detail_widget)
        progress_detail_layout.setContentsMargins(0, 0, 0, 0)
        progress_detail_layout.setSpacing(10)

        self.task_progress_bar = ProgressBar(self.progress_detail_widget)
        self.task_progress_bar.setRange(0, 100)
        self.task_progress_bar.setValue(0)
        progress_detail_layout.addWidget(self.task_progress_bar, 1)

        self.status_metrics_label = CaptionLabel("0%", self.progress_detail_widget)
        self.status_metrics_label.setMinimumWidth(140)
        self.status_metrics_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        progress_detail_layout.addWidget(self.status_metrics_label)

        self.progress_detail_widget.setVisible(False)
        status_card_layout.addWidget(self.progress_detail_widget)

        self.log_panel = QWidget(self)
        log_panel_layout = QVBoxLayout(self.log_panel)
        log_panel_layout.setContentsMargins(0, 0, 0, 0)
        log_panel_layout.setSpacing(6)

        log_toolbar = QHBoxLayout()
        log_toolbar.setContentsMargins(0, 0, 0, 0)
        log_toolbar.setSpacing(6)
        log_toolbar.addStretch(1)

        self.btn_copy_log = PushButton("Sao chép", self)
        self.btn_copy_log.setIcon(FluentIcon.COPY)
        self.btn_copy_log.clicked.connect(self._copy_log_to_clipboard)
        log_toolbar.addWidget(self.btn_copy_log)

        self.btn_clear_log = PushButton("Xóa nhật ký", self)
        self.btn_clear_log.setIcon(FluentIcon.DELETE)
        self.btn_clear_log.clicked.connect(self._clear_log_output)
        log_toolbar.addWidget(self.btn_clear_log)

        log_panel_layout.addLayout(log_toolbar)
        log_panel_layout.addWidget(self.output_text)
        self.log_panel.setVisible(False)
        status_card_layout.addWidget(self.log_panel)

        left_container.setMinimumWidth(460)
        self.main_splitter.addWidget(left_container)

        # Khung cài đặt và hàng đợi bên phải
        right_container = QWidget(self)
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(10)
        self.right_layout = right_layout

        self.settings_container = StudioPanel(self)
        self.setting_interface = SettingInterface(self.settings_container)
        self.settings_container.setLayout(self.setting_interface)
        self.setting_interface.tools_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        left_layout.insertWidget(0, self.setting_interface.tools_card)
        self.timeline = Timeline(self.video_display_component, self.setting_interface, self)
        self.timeline.show_region_tools(True)

        scroll_area = ScrollArea(self)
        scroll_area.setWidget(self.settings_container)
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumHeight(130)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.enableTransparentBackground()
        right_layout.addWidget(scroll_area, 2)
        self.settings_scroll = scroll_area
        
        # Kết nối các công cụ từ SettingInterface (bên phải) sang VideoDisplayComponent
        if hasattr(self.setting_interface, 'auto_detect_frame_btn'):
            self.setting_interface.auto_detect_frame_btn.clicked.connect(self._on_auto_detect_clicked)
        elif hasattr(self.setting_interface, 'auto_detect_card'):
            self.setting_interface.auto_detect_card.clicked.connect(self._on_auto_detect_clicked)
            
        if hasattr(self.setting_interface, 'moving_subtitle_card'):
            self.setting_interface.moving_subtitle_card.clicked.connect(self._on_track_motion_clicked)

        if hasattr(self.setting_interface, 'brush_mode_btn'):
            self.video_display_component.brush_mode_btn = self.setting_interface.brush_mode_btn
            self.setting_interface.brush_mode_btn.clicked.connect(self.video_display_component.toggle_draw_mode)
        if hasattr(self.setting_interface, 'protect_area_btn'):
            self.video_display_component.protect_area_btn = self.setting_interface.protect_area_btn
            self.setting_interface.protect_area_btn.clicked.connect(self.video_display_component.toggle_protect_mode)
        if hasattr(self.setting_interface, 'red_mask_btn'):
            self.video_display_component.red_mask_btn = self.setting_interface.red_mask_btn
            self.setting_interface.red_mask_btn.clicked.connect(self.video_display_component.toggle_red_mask)
        if hasattr(self.setting_interface, 'clear_brush_btn'):
            self.video_display_component.clear_brush_btn = self.setting_interface.clear_brush_btn
            self.setting_interface.clear_brush_btn.clicked.connect(self._handle_clear_brush_clicked)
        if hasattr(self.setting_interface, 'tool_mode_status_label'):
            self.video_display_component.tool_mode_status_label = self.setting_interface.tool_mode_status_label
        self.setting_interface.ab_start_btn.clicked.connect(self.video_display_component.mark_ab_start)
        self.setting_interface.ab_end_btn.clicked.connect(self.video_display_component.mark_ab_end)
        self.setting_interface.ab_clear_btn.clicked.connect(self.video_display_component.clear_ab_sections)
        self.video_display_component.ab_state_changed.connect(self._sync_ab_status)
        self.video_display_component.set_controls_enabled(False)
        self._sync_ab_status()
        
        # Kết nối sự kiện bật tắt công tắc bám vết chuyển động tự động
        if getattr(config, 'movingSubtitleTracking', None):
            config.movingSubtitleTracking.valueChanged.connect(self._update_manual_tools_state)
        
        self.media_panel = StudioPanel(self)
        self.media_panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        task_list_layout = QVBoxLayout(self.media_panel)
        task_list_layout.setContentsMargins(10, 9, 10, 4)
        task_list_layout.setSpacing(6)
        self.shelf = QuickSurface("EditorShelf.qml", self.media_panel)
        self.shelf.setFixedHeight(57)
        task_list_layout.addWidget(self.shelf)
        self.media_title = StrongBodyLabel("Tệp nguồn", self.media_panel)
        self.media_heading = QHBoxLayout()
        self.media_heading.addWidget(self.media_title, 1)
        task_list_layout.addLayout(self.media_heading)
        self.task_list_component = TaskListComponent(self, compact=True)
        self.task_list_component.task_selected.connect(self.on_task_selected)
        self.task_list_component.task_deleted.connect(self.on_task_deleted)
        self.task_list_component.task_moved.connect(self._on_task_moved)
        self.task_list_component.selection_applied.connect(self._on_selection_applied_to_queue)
        task_list_layout.addWidget(self.task_list_component, 1)
        self.inspector = right_container
        self.right_pane = QStackedWidget(self)
        self.right_pane.addWidget(self.inspector)
        self.right_pane.addWidget(self.media_panel)
        self._show_media_sidebar = False
        self.btn_media = PushButton(FluentIcon.DOCUMENT, "Tệp nguồn", self)
        self.btn_media.setCheckable(True)
        self.btn_media.toggled.connect(self._show_compact_media)
        self._preview_split_sizes = []
        self.btn_preview_focus = TransparentToggleToolButton(FluentIcon.FULL_SCREEN, self)
        self.btn_preview_focus.setAccessibleName("Mở rộng khung xem")
        self.btn_preview_focus.setToolTip("Mở rộng khung xem bằng cách ẩn hai bảng bên")
        self.btn_preview_focus.toggled.connect(self._set_preview_focus)
        self.btn_preview_focus.hide()
        self.exit_preview_focus = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.exit_preview_focus.setContext(Qt.WidgetWithChildrenShortcut)
        self.exit_preview_focus.setEnabled(False)
        self.exit_preview_focus.activated.connect(lambda: self.btn_preview_focus.setChecked(False))
        model = self.task_list_component.table
        model.rowsInserted.connect(self._refresh_media_panel)
        model.rowsRemoved.connect(self._refresh_media_panel)
        model.modelReset.connect(self._refresh_media_panel)
        
        self.file_button = PushButton(tr['SubtitleExtractorGUI'].get('AddMedia', tr['SubtitleExtractorGUI']['Open']), self)
        self.file_button.setIcon(FluentIcon.ADD)
        self.file_button.setToolTip("Thêm video hoặc ảnh (Ctrl+O)")
        self.file_button.clicked.connect(self.open_file)
        self.task_list_component.library.scene.browse.connect(self.file_button.click)
        self.details = QuickSurface("ProjectDetails.qml", self)
        self.right_pane.currentChanged.connect(self._sync_import_button)
        self.right_pane.addWidget(self.details)
        self.right_pane.setCurrentWidget(self.inspector)
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.open_shortcut.activated.connect(self.file_button.click)
        
        self.add_area_button = TransparentPushButton(tr['Setting']['AddArea'], self)
        self.add_area_button.setIcon(FluentIcon.ADD)
        self.add_area_button.setToolTip(tr['Setting']['AddAreaTooltip'])
        self.add_area_button.clicked.connect(self.add_area_button_clicked)
        tools = self.setting_interface.tools_flow
        tools.insertWidget(tools.count() - 1, self.add_area_button)
        
        self.mask_preview_button = PushButton(tr['Setting']['MaskPreview'], self)
        self.mask_preview_button.setIcon(FluentIcon.VIEW)
        self.mask_preview_button.setToolTip(tr['Setting']['MaskPreviewTooltip'])
        self.mask_preview_button.clicked.connect(self.mask_preview_button_clicked)
        summary_row.addWidget(self.mask_preview_button)
        
        self.run_button = PrimaryPushButton(tr['SubtitleExtractorGUI']['Run'], self)
        self.run_button.setIcon(FluentIcon.PLAY)
        self.run_button.clicked.connect(self.run_button_clicked)
        summary_row.addWidget(self.run_button)
        
        self.stop_button = PushButton(tr['SubtitleExtractorGUI']['Stop'], self)
        self.stop_button.setIcon(MyFluentIcon.Stop)
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self.stop_button_clicked)
        summary_row.addWidget(self.stop_button)
        
        self.pause_resume_button = PushButton(tr['Setting'].get('PauseQueue', "Tạm dừng hàng đợi"), self)
        self.pause_resume_button.setIcon(FluentIcon.PAUSE)
        self.pause_resume_button.setVisible(False)
        self.pause_resume_button.clicked.connect(self.pause_resume_button_clicked)
        
        self.btn_save_config = PushButton("Lưu cài đặt", self)
        self.btn_save_config.setIcon(FluentIcon.SAVE)
        self.btn_save_config.clicked.connect(self.save_remover_config)
        self.more_button = MoreButton("Tùy chọn", (self.btn_toggle_log, self.btn_save_config), self)
        self.header.add(self.btn_preview_focus, self.btn_media, self.more_button, self.pause_resume_button, self.file_button)
        self._refresh_media_panel()


        # Bảng cài đặt không có thanh cuộn ngang nên cột phải phải đủ rộng cho nội dung
        right_container.setMinimumWidth(max(330, self.settings_container.minimumSizeHint().width() + 8))
        self.main_splitter.addWidget(self.right_pane)
        self.main_splitter.setStretchFactor(0, 2)
        self.main_splitter.setStretchFactor(1, 1)
        main_layout.addWidget(self.main_splitter, 1)
        main_layout.addWidget(self.timeline)
        main_layout.addWidget(self.status_bar_card)
        self.status_bar_card.setVisible(not self._show_media_sidebar)

        self.setAcceptDrops(True)

    def _refresh_media_panel(self, *_):
        count = self.task_list_component.table.rowCount()
        label = f"Tệp nguồn ({count})" if count else "Tệp nguồn"
        self.media_title.setText(label)
        self.btn_media.setText(label)
        self._sync_import_button()

    def _sync_import_button(self):
        # The empty library already offers import. Keep Ctrl+O in either layout.
        in_sidebar = self._show_media_sidebar and not self.btn_preview_focus.isChecked()
        library_open = in_sidebar or self.right_pane.currentWidget() is self.media_panel
        target = self.media_heading if in_sidebar else self.header.actions
        if target.indexOf(self.file_button) == -1:
            target.addWidget(self.file_button, 0, Qt.AlignVCenter)
        has_files = self.task_list_component.table.rowCount() > 0
        self.file_button.setEnabled(not self._is_processing)
        self.file_button.setVisible(not self._is_processing and (has_files or not library_open))

    def _show_compact_media(self, checked):
        if not self._show_media_sidebar:
            self.right_pane.setCurrentWidget(self.media_panel if checked else self.inspector)

    def set_preview_available(self, available):
        self.status_bar_card.setVisible((available or not self._show_media_sidebar) and not self.btn_preview_focus.isChecked())
        if not available:
            self.btn_preview_focus.setChecked(False)
        self.btn_preview_focus.setVisible(available)
        if self._show_media_sidebar or not self.btn_media.isChecked():
            self.right_pane.setCurrentWidget(self.inspector if available or not self._show_media_sidebar else self.details)

    def _set_preview_focus(self, on):
        if on:
            self._preview_split_sizes = self.main_splitter.sizes()
        self.right_pane.setVisible(not on)
        self.status_bar_card.setVisible(not on)
        if self._show_media_sidebar:
            self.media_panel.setVisible(not on)
        self.btn_media.setVisible(not on and not self._show_media_sidebar)
        if not on and len(self._preview_split_sizes) == self.main_splitter.count():
            self.main_splitter.setSizes(self._preview_split_sizes)
        label = "Hiện lại tệp nguồn và bảng chỉnh (Esc)" if on else "Mở rộng khung xem bằng cách ẩn hai bảng bên"
        self.btn_preview_focus.setToolTip(label)
        self.exit_preview_focus.setEnabled(on)
        self._sync_import_button()
        self.preview_focus_changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Di chuyển cùng một bảng để giữ hàng đợi và tệp đang chọn.
        wide = event.size().width() >= 1210
        self.timeline.fit_editor(event.size().height())
        if wide == self._show_media_sidebar:
            return
        editing_video = self.right_pane.currentWidget() not in (self.inspector, self.media_panel, self.details)
        self._show_media_sidebar = wide
        focus = self.btn_preview_focus.isChecked()
        self.status_bar_card.setVisible(not editing_video and not focus and (not wide or self.current_frame is not None))
        self.btn_media.setVisible(not wide and not focus)
        if wide:
            self.header.heading.setTitle("Trình phát")
            self.left_layout.insertWidget(0,self.header)
            self.main_splitter.insertWidget(0, self.media_panel)
            self.media_panel.setVisible(not focus)
            if not editing_video:
                self.right_pane.setCurrentWidget(self.inspector if self.current_frame is not None else self.details)
            for index, weight in enumerate((0, 2, 1)):
                self.main_splitter.setStretchFactor(index, weight)
            width = event.size().width()
            self.main_splitter.setSizes([max(316,round(width*.25)),round(width*.48),round(width*.27)])
        else:
            self.header.heading.setTitle("Bàn dựng")
            self.layout().insertWidget(0,self.header)
            self.right_pane.addWidget(self.media_panel)
            if not editing_video:
                self._show_compact_media(self.btn_media.isChecked())
            self.main_splitter.setStretchFactor(0, 2)
            self.main_splitter.setStretchFactor(1, 1)
        self._sync_import_button()

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    event.acceptProposedAction()
                    return
        super().dragMoveEvent(event)

    def dropEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            files = [os.path.abspath(os.path.normpath(u.toLocalFile())) for u in mime.urls() if u.toLocalFile()]
            valid_files = [f for f in files if is_video_file(f) or is_image_file(f)]
            if valid_files:
                sequence = getattr(self.timeline, "sequence", None)
                if sequence and self.timeline.geometry().contains(event.position().toPoint()) and all(is_video_file(f) for f in valid_files):
                    sequence.add(valid_files)
                else:
                    self._add_and_select_media_files(valid_files)
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def _add_and_select_media_files(self, files: List[str]):
        """Nạp danh sách tệp vào hàng đợi một lần duy nhất, tránh mở trùng lặp."""
        added_indices = []
        failed_files = []
        for path in files:
            if not path or not os.path.exists(path):
                failed_files.append(path)
                continue
            idx = self.task_list_component.find_task_index_by_path(path)
            if idx < 0:
                self.task_list_component.add_task(path)
                idx = self.task_list_component.find_task_index_by_path(path)
            if idx >= 0:
                added_indices.append(idx)
                self.append_output(f"{tr['SubtitleExtractorGUI']['OpenVideoSuccess']}: {os.path.basename(path)}")
            else:
                failed_files.append(path)
                self.append_output(tr['SubtitleExtractorGUI']['OpenVideoFailed'].format(path))
        if added_indices:
            selected = added_indices[-1]
            if (selected != self.task_list_component.get_current_task_index()
                    or not self.current_video_path
                    or self.task_list_component.find_task_index_by_path(self.current_video_path) != selected):
                self.task_list_component.select_task(selected)
        elif failed_files:
            InfoBar.error(
                title="Không thể mở tệp",
                content=tr['SubtitleExtractorGUI']['OpenVideoFailed'].format(os.path.basename(failed_files[0])),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3500,
            )

    def save_remover_config(self):
        try:
            from src.core.config import config as main_cfg
            main_cfg.save()
            raw_mode = getattr(main_cfg.inpaintMode, 'value', 'sttn_auto')
            if hasattr(raw_mode, 'value'):
                raw_mode = raw_mode.value
            if hasattr(raw_mode, 'value'):
                raw_mode = raw_mode.value
            inpaint_str = str(raw_mode).lower().replace('-', '_')

            if 'lama' in inpaint_str:
                mode_code = 'lama'
            elif 'propainter' in inpaint_str:
                mode_code = 'propainter'
            elif 'opencv' in inpaint_str:
                mode_code = 'opencv'
            elif 'smart' in inpaint_str:
                mode_code = 'smart_auto'
            elif 'sttn_det' in inpaint_str:
                mode_code = 'sttn_det'
            else:
                mode_code = 'sttn_auto'

            cfg_file = Path(__file__).resolve().parent.parent / "config" / "auto_pipeline_config.json"
            cfg_file.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if cfg_file.exists():
                try:
                    data = json.loads(cfg_file.read_text(encoding="utf-8"))
                except Exception:
                    data = {}

            data["inpaint_mode"] = mode_code
            cfg_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

            display_names = {
                "sttn_auto": "STTN xóa thông minh",
                "sttn_det": "STTN nhận diện chữ",
                "smart_auto": "Tự động thông minh",
                "lama": "LaMa",
                "propainter": "ProPainter",
                "opencv": "OpenCV",
            }
            mode_label = display_names.get(mode_code, mode_code)

            InfoBar.success(
                "Đã lưu cài đặt xóa phụ đề",
                f"Mô hình xóa: {mode_label}. Thẻ Tự động đã được đồng bộ!",
                position=InfoBarPosition.TOP, parent=self,
                duration=3500
            )
        except Exception as e:
            InfoBar.error("Lỗi", f"Không thể lưu cài đặt xóa phụ đề: {e}", position=InfoBarPosition.TOP, parent=self, duration=3000)

    def on_scroll_change(self, value):
        """
        EN: Follow the scroll bar position.
        VI: Theo dõi vị trí thanh cuộn.
        """
        scrollbar = self.output_text.verticalScrollBar()
        if value == scrollbar.maximum():
            self.auto_scroll = True
        # EN: Stop following the log when the user scrolls up
        # VI: Ngừng tự cuộn khi người dùng kéo lên
        elif self.auto_scroll and value < scrollbar.maximum():
            self.auto_scroll = False

    
    def _toggle_compare_preview(self, checked: bool):
        if hasattr(self, 'video_display_component'):
            self.video_display_component.set_compare_mode(bool(checked))

    @Slot(bool)
    def _on_compare_mode_changed(self, enabled: bool):
        if hasattr(self, 'btn_compare_preview') and self.btn_compare_preview is not None:
            self.btn_compare_preview.blockSignals(True)
            self.btn_compare_preview.setChecked(bool(enabled))
            self.btn_compare_preview.blockSignals(False)

    def slider_changed(self, value):
        # Thoát chế độ so sánh và reset preview cũ khi người dùng tua video
        self._preview_request_id += 1
        self._preview_original_frame = None
        self._preview_inpainted_frame = None
        if hasattr(self, 'video_display_component'):
            self.video_display_component.clear_comparison_frames()
        if hasattr(self, 'btn_compare_preview'):
            self.btn_compare_preview.setEnabled(False)
            self.btn_compare_preview.setChecked(False)
        if hasattr(self, 'mask_preview_button') and self.mask_preview_button.text() != tr['Setting']['MaskPreview']:
            self.mask_preview_button.setText(tr['Setting']['MaskPreview'])
            self.mask_preview_button.setToolTip(tr['Setting']['MaskPreviewTooltip'])

        # Nếu video đang PLAY (đang phát), không giải mã bằng OpenCV CPU để tránh xung đột với QMediaPlayer
        if hasattr(self, 'video_display_component') and hasattr(self.video_display_component, 'media_player'):
            from PySide6.QtMultimedia import QMediaPlayer
            if getattr(self.video_display_component.media_player, 'playbackState', None):
                if self.video_display_component.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                    return

        # Lưu vị trí tua cần chuyển tới
        self._pending_seek_value = value
        self.current_frame_no = max(0, value - 1)

        # Cập nhật ngay giao diện đồng hồ thời gian và đồng bộ trình phát video phần cứng GPU
        if hasattr(self, 'video_display_component'):
            self.video_display_component.update_time_display()
            self.video_display_component.sync_audio_position(value)

        # KIỂM TRA BỘ NHỚ ĐỆM KHUNG HÌNH HỖ TRỢ TUA TỨC THÌ KHÔNG ĐỘ TRỄ
        exact_hit = False
        if hasattr(self, '_frame_cache') and self._frame_cache:
            with self._cache_lock:
                if value in self._frame_cache:
                    self._apply_seek_frame(self._frame_cache[value], value, is_exact=True)
                    exact_hit = True
                else:
                    # Hiển thị tạm frame gần nhất nếu khoảng cách ngắn (<= 25 frames) để UI luôn phản hồi 0ms
                    keys = self._frame_cache.keys()
                    nearest_k = min(keys, key=lambda k: abs(k - value))
                    if abs(nearest_k - value) <= 25:
                        self._apply_seek_frame(self._frame_cache[nearest_k], value, is_exact=False)

        # Nếu chưa có exact frame trong RAM cache -> Kích hoạt giải mã ngầm cho đúng frame 'value'!
        if not exact_hit:
            self._do_async_seek()

    def _do_async_seek(self):
        target_value = getattr(self, '_pending_seek_value', None)
        if target_value is None:
            return

        # Nếu frame đã có trong RAM cache -> Hiển thị 0ms tức thì và thoát
        if hasattr(self, '_frame_cache') and hasattr(self, '_cache_lock'):
            cached_f = None
            with self._cache_lock:
                cached_f = self._frame_cache.get(target_value)
            if cached_f is not None:
                self._apply_seek_frame(cached_f, target_value, is_exact=True)
                return

        if not hasattr(self, '_seek_state_lock'):
            self._seek_state_lock = threading.Lock()
        with self._seek_state_lock:
            if getattr(self, '_is_seeking_frame', False):
                return
            self._is_seeking_frame = True

        revision = getattr(self, '_clip_revision', 0)

        def publish(image, target):
            from shiboken6 import isValid
            if not isValid(self) or revision != getattr(self, "_clip_revision", 0):
                return
            try:
                self.async_seek_signal.emit((revision, image), target)
            except (RuntimeError, TypeError):
                if isValid(self):
                    raise

        def _bg_seek_worker():
            try:
                while True:
                    # Lấy vị trí target_value mới nhất mà con trỏ chuột đang chỉ tới
                    cur_target = getattr(self, '_pending_seek_value', None)
                    if cur_target is None:
                        break

                    # Nếu frame này đã sẵn sàng trong RAM cache -> Đưa ra UI ngay
                    if hasattr(self, '_frame_cache') and self._frame_cache:
                        with self._cache_lock:
                            cached_hit = self._frame_cache.get(cur_target)
                        if cached_hit is not None:
                            publish(cached_hit, cur_target)
                            if getattr(self, '_pending_seek_value', None) == cur_target:
                                break
                            continue

                    frame = None
                    try:
                        with self._video_cap_lock:
                            if revision != getattr(self, "_clip_revision", 0):
                                break
                            if self.video_cap is not None and self.video_cap.isOpened():
                                target_frame_idx = max(0, cur_target - 1)
                                try:
                                    current_pos = int(self.video_cap.get(cv2.CAP_PROP_POS_FRAMES))
                                except Exception:
                                    current_pos = -1

                                diff = target_frame_idx - current_pos
                                ret = False
                                # Tua ngắn (1-60 frames) dùng read() siêu tốc <4ms per batch
                                if 0 <= diff <= 60:
                                    for step in range(1, diff + 2):
                                        ret, read_frame = self.video_cap.read()
                                        if not ret:
                                            break
                                        # Lưu khung hình trung gian vào RAM cache (đúng chỉ số 1-based)
                                        frame_no = current_pos + step
                                        if hasattr(self, '_frame_cache') and len(self._frame_cache) < 60:
                                            with self._cache_lock:
                                                self._frame_cache[frame_no] = read_frame.copy()
                                        frame = read_frame
                                else:
                                    self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
                                    ret, frame = self.video_cap.read()
                                    if ret and hasattr(self, '_frame_cache'):
                                        with self._cache_lock:
                                            self._frame_cache[cur_target] = frame.copy()

                                if not ret:
                                    frame = None
                    except Exception:
                        pass

                    # Gửi frame giải mã về UI thread để hiển thị lập tức
                    publish(frame, cur_target)

                    # Nếu con trỏ chuột dừng kéo (vị trí target không đổi) -> Hoàn tất tua, thoát luồng
                    if getattr(self, '_pending_seek_value', None) == cur_target:
                        break
            finally:
                with self._seek_state_lock:
                    self._is_seeking_frame = False

        threading.Thread(target=_bg_seek_worker, daemon=True).start()

    @Slot(object, int)
    def _apply_seek_frame(self, frame, value, is_exact=True):
        if isinstance(frame, tuple):
            revision, frame = frame
            if revision != self._clip_revision or self.current_video_path is None:
                return
        if frame is not None and isinstance(frame, np.ndarray):
            # Chỉ lưu vào RAM Cache khi là frame chính xác vừa giải mã
            if is_exact and hasattr(self, '_frame_cache'):
                with self._cache_lock:
                    self._frame_cache[value] = frame.copy()
                    if len(self._frame_cache) > 60:
                        oldest_keys = list(self._frame_cache.keys())[:-40]
                        for k in oldest_keys:
                            self._frame_cache.pop(k, None)

            is_auto_tracking = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
            if not getattr(self, '_is_processing', False) and not is_auto_tracking:
                self.video_display_component.set_dragger_enabled(True)

            # Cập nhật ô khoanh vùng bám đuổi logo di chuyển theo thời gian thực khi rê timeline
            if hasattr(self, '_tracked_sub_list') and self._tracked_sub_list and value in self._tracked_sub_list:
                video_rects = self._tracked_sub_list[value]
                display_rects = [(r[2], r[3], r[0], r[1]) for r in video_rects]
                if hasattr(self.video_display_component, 'selection_rects'):
                    preview_rects = self.video_display_component.video_coordinates_to_preview_coordinates(display_rects)
                    self.video_display_component.selection_rects = preview_rects

            self.update_preview(frame)
            # Ép cập nhật lại màn hình hiển thị tức thì theo vị trí con trỏ chuột
            if hasattr(self.video_display_component, 'video_display') and self.video_display_component.video_display:
                self.video_display_component.video_display.repaint()

        if hasattr(self, 'video_display_component'):
            self.video_display_component.sync_audio_position(value)

    def _handle_clear_brush_clicked(self):
        """Xóa sạch nét cọ trên màn hình và lập tức đồng bộ danh sách rỗng vào tác vụ hiện tại"""
        if hasattr(self, 'video_display_component'):
            self.video_display_component.clear_freehand_strokes()
        cur_idx = self.task_list_component.get_current_task_index()
        if cur_idx >= 0:
            self.task_list_component.update_task_option(cur_idx, TaskOptions.FREEHAND_STROKES, [])

    def _on_track_motion_clicked(self):
        if getattr(self, '_is_tracked', False):
            # Hủy bám đuổi
            self._is_tracked = False
            self._tracked_sub_list = {}
            if hasattr(self.video_display_component, 'set_tracked_dict'):
                self.video_display_component.set_tracked_dict({})
            get_current_task_index = self.task_list_component.get_current_task_index()
            if get_current_task_index >= 0:
                self.task_list_component.update_task_option(get_current_task_index, TaskOptions.TRACKED_SUB_LIST, {})
                self.task_list_component.update_task_option(get_current_task_index, TaskOptions.MOVING_TRACKING, False)
                self.task_list_component.update_task_option(get_current_task_index, TaskOptions.TRACKING_REPORT, None)
            config.set(config.movingSubtitleTracking, False)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setText("Bám đuổi phụ đề di chuyển")

            if getattr(self, 'current_frame', None) is not None:
                self.update_preview(self.current_frame)

            InfoBar.success(
                title="Đã hủy bám đuổi",
                content="Đã xóa dữ liệu bám đuổi chuyển động cho video này.",
                position=InfoBarPosition.TOP, parent=self
            )
            return

        if not self.video_path or not os.path.exists(self.video_path):
            InfoBar.warning(
                title="Chưa mở video",
                content="Vui lòng mở một tệp video trước khi thực hiện nhận diện chuyển động!",
                position=InfoBarPosition.TOP, parent=self
            )
            return

        # Lấy vùng khoanh chọn từ video_display_component nếu sub_areas chưa đồng bộ
        if hasattr(self.video_display_component, 'selection_rects') and self.video_display_component.selection_rects:
            self.sub_areas = self.video_display_component.preview_coordinates_to_video_coordinates(self.video_display_component.selection_rects)

        is_invalid_area = False
        if not hasattr(self, 'sub_areas') or not self.sub_areas or len(self.sub_areas) == 0:
            is_invalid_area = True
        elif len(self.sub_areas) == 1 and hasattr(self, 'frame_width') and self.frame_width:
            ymin, ymax, xmin, xmax = self.sub_areas[0]
            if xmin == 0 and ymin == 0 and xmax >= self.frame_width - 1 and ymax >= self.frame_height - 1:
                is_invalid_area = True

        if is_invalid_area:
            InfoBar.warning(
                title="Bắt buộc chọn vùng di chuyển",
                content="Bạn phải dùng chuột khoanh vùng chữ hoặc biểu trưng di chuyển trên khung hình trước khi bấm nhận diện.",
                position=InfoBarPosition.TOP, parent=self,
                duration=5000
            )
            return

        if hasattr(self.setting_interface, 'moving_subtitle_card'):
            self.setting_interface.moving_subtitle_card.setEnabled(False)
            self.setting_interface.moving_subtitle_card.setText("Đang theo dõi...")

        InfoBar.info(
            title="Đang nhận diện chuyển động",
            content="Hệ thống đang tự động bám đuổi vị trí qua tất cả khung hình trong video...",
            duration=4000,
            position=InfoBarPosition.TOP, parent=self
        )

        current_frame = 1
        if hasattr(self.video_display_component, 'video_slider'):
            current_frame = self.video_display_component.video_slider.value()
        self._track_target_task_index = self.task_list_component.get_current_task_index()

        def _bg_track():
            try:
                from src.core.tools.object_tracker import ObjectTracker
                tracker = ObjectTracker(self.video_path, self.sub_areas, start_frame=current_frame)
                tracked_dict = tracker.find_subtitle_frame_no(sub_remover=self)
                self._last_tracking_report = getattr(tracker, 'last_tracking_report', None)
                self.track_motion_finished_signal.emit(tracked_dict)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Lỗi nhận diện chuyển động: {e}")
                self._last_tracking_report = None
                self.track_motion_finished_signal.emit({})

        threading.Thread(target=_bg_track, daemon=True).start()

    @Slot(object)
    def _on_track_motion_finished(self, tracked_dict):
        if tracked_dict and len(tracked_dict) > 0:
            self._is_tracked = True
            if hasattr(self.video_display_component, 'set_tracked_dict'):
                self.video_display_component.set_tracked_dict(tracked_dict)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setEnabled(True)
                self.setting_interface.moving_subtitle_card.setText("Hủy bám đuổi chuyển động")

            self._tracked_sub_list = tracked_dict
            config.set(config.movingSubtitleTracking, True)

            report = getattr(self, '_last_tracking_report', None)
            target_idx = getattr(self, '_track_target_task_index', -1)
            if target_idx < 0:
                target_idx = self.task_list_component.get_current_task_index()
            if target_idx >= 0:
                self.task_list_component.update_task_option(target_idx, TaskOptions.TRACKED_SUB_LIST, tracked_dict)
                self.task_list_component.update_task_option(target_idx, TaskOptions.MOVING_TRACKING, True)
                self.task_list_component.update_task_option(target_idx, TaskOptions.TRACKING_REPORT, report)

            if isinstance(report, dict) and report.get("needs_review"):
                warn_msg = report.get("warning_message") or (
                    f"Đã theo dõi {len(tracked_dict)} khung hình nhưng có khoảng trống quỹ đạo cần kiểm tra lại."
                )
                self.append_output(f"[Cảnh báo Theo Dõi] {warn_msg}")
                InfoBar.warning(
                    title="Cần kiểm tra lại quỹ đạo chuyển động",
                    content=warn_msg,
                    duration=7000,
                    position=InfoBarPosition.TOP, parent=self
                )
            else:
                InfoBar.success(
                    title="Nhận diện chuyển động hoàn tất",
                    content=f"Đã bám đuổi thành công trên {len(tracked_dict)} khung hình! Hãy bấm nút 'Chạy' để khởi chạy xóa toàn bộ video và xuất tệp.",
                    duration=6000,
                    position=InfoBarPosition.TOP, parent=self
                )
        else:
            self._is_tracked = False
            config.set(config.movingSubtitleTracking, False)
            target_idx = getattr(self, '_track_target_task_index', -1)
            if target_idx < 0:
                target_idx = self.task_list_component.get_current_task_index()
            if target_idx >= 0:
                self.task_list_component.update_task_option(target_idx, TaskOptions.MOVING_TRACKING, False)
                self.task_list_component.update_task_option(target_idx, TaskOptions.TRACKING_REPORT, None)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setEnabled(True)
                self.setting_interface.moving_subtitle_card.setText("Bám đuổi phụ đề di chuyển")
            
            InfoBar.error(
                title="Không nhận diện được chuyển động",
                content="Thuật toán không thể tự động bám đuổi vị trí. Vui lòng kiểm tra lại vùng khoanh chọn.",
                duration=5000,
                position=InfoBarPosition.TOP, parent=self
            )

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_session_checked', False):
            self._session_checked = True
            QtCore.QTimer.singleShot(300, self, self._check_session_recovery)

    def _check_session_recovery(self):
        if hasattr(self, 'task_list_component') and self.task_list_component.has_saved_session():
            from qfluentwidgets import MessageDialog
            dialog = MessageDialog(
                title="Khôi phục phiên làm việc",
                content="Phát hiện danh sách nhiệm vụ chưa hoàn thành từ lần làm việc trước. Bạn có muốn khôi phục không?",
                parent=self
            )
            dialog.yesButton.setText("Khôi phục")
            dialog.cancelButton.setText("Bỏ qua")
            if dialog.exec():
                if self.task_list_component.load_session():
                    InfoBar.success(
                        title="Khôi phục thành công",
                        content="Đã tải lại toàn bộ danh sách video và cấu hình trước đó.",
                        position=InfoBarPosition.TOP, parent=self,
                        duration=3000
                    )
            else:
                self.task_list_component.clear_session()

    def _update_manual_tools_state(self, _=None):
        """Khóa/Mở khóa các công cụ vẽ thủ công khi Bật/Tắt chế độ Tự động bám đuổi."""
        is_auto = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)

        # 1. Bật tắt các nút bấm trong bảng cài đặt (giữ bật moving_subtitle_card để người dùng luôn hủy được)
        if hasattr(self, 'setting_interface'):
            if hasattr(self.setting_interface, 'auto_detect_frame_btn'):
                detect_mode = config.subtitleDetectMode.value
                d_val = detect_mode.value if hasattr(detect_mode, 'value') else str(detect_mode)
                n_val = SubtitleDetectMode.NONE.value if hasattr(SubtitleDetectMode.NONE, 'value') else str(SubtitleDetectMode.NONE)
                self.setting_interface.auto_detect_frame_btn.setEnabled((not is_auto) and (d_val != n_val))
            if hasattr(self.setting_interface, 'brush_mode_btn'):
                self.setting_interface.brush_mode_btn.setEnabled(not is_auto)
            if hasattr(self.setting_interface, 'protect_area_btn'):
                self.setting_interface.protect_area_btn.setEnabled(not is_auto)
            if hasattr(self.setting_interface, 'clear_brush_btn'):
                self.setting_interface.clear_brush_btn.setEnabled(not is_auto)
            if hasattr(self.setting_interface, 'mask_type_combo'):
                self.setting_interface.mask_type_combo.setEnabled(not is_auto)
            if hasattr(self.setting_interface, 'auto_tighten_switch'):
                self.setting_interface.auto_tighten_switch.setEnabled(not is_auto)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setEnabled(True)
        if hasattr(self, 'add_area_button'):
            self.add_area_button.setEnabled(not is_auto)

        # 2. Bật/Tắt khả năng kéo vẽ trên trình phát video
        if hasattr(self, 'video_display_component'):
            if is_auto and getattr(self.video_display_component, 'draw_mode', 'box') != 'box':
                self.video_display_component.draw_mode = 'box'
                if hasattr(self.video_display_component, '_sync_tool_mode_ui'):
                    self.video_display_component._sync_tool_mode_ui()
            self.video_display_component.set_dragger_enabled(not is_auto and not getattr(self, '_is_processing', False))

        # 3. Hiển thị thông báo hướng dẫn cho người dùng (Chỉ khi có thay đổi từ user)
        if _ is not None and isinstance(_, bool):
            if is_auto:
                InfoBar.info(
                    title="Chế độ Tự động",
                    content="Tính năng tự động đang bật. Đã khóa các công cụ vẽ thủ công để tránh xung đột.",
                    position=InfoBarPosition.TOP, parent=self,
                    duration=3000
                )
            else:
                InfoBar.info(
                    title="Chế độ Thủ công",
                    content="Đã mở lại bộ công cụ cọ vẽ, khoanh vùng và nút quét trí tuệ nhân tạo một khung hình.",
                    position=InfoBarPosition.TOP, parent=self,
                    duration=3000
                )

    def _on_auto_detect_clicked(self):
        if not hasattr(self, 'current_frame') or self.current_frame is None:
            InfoBar.warning(
                title="Cảnh báo",
                content="Vui lòng tải một video trước khi thực hiện tự động nhận diện chữ.",
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return

        from src.core.tools.constant import SubtitleDetectMode
        detect_mode = config.subtitleDetectMode.value
        detect_mode_val = detect_mode.value if hasattr(detect_mode, 'value') else str(detect_mode)
        none_val = SubtitleDetectMode.NONE.value if hasattr(SubtitleDetectMode.NONE, 'value') else str(SubtitleDetectMode.NONE)
        if detect_mode_val == none_val:
            InfoBar.warning(
                title="Chưa bật nhận diện chữ",
                content="Bạn đang chọn chế độ không quét chữ. Vui lòng chuyển sang RapidOCR hoặc PaddleOCR để nhận diện khung chữ.",
                position=InfoBarPosition.TOP, parent=self,
                duration=3500
            )
            return

        selected_lang = getattr(config, 'ocrLanguage', None) and config.ocrLanguage.value
        from src.core.ocr_policy import LANGUAGES, Recognition
        lang_display = LANGUAGES.get(selected_lang, LANGUAGES["auto"])
        policy = Recognition.current()

        if hasattr(self.setting_interface, 'auto_detect_frame_btn'):
            self.setting_interface.auto_detect_frame_btn.setEnabled(False)

        self._auto_detect_request_id += 1
        req_id = self._auto_detect_request_id
        target_task_idx = self.task_list_component.get_current_task_index()

        verify_rows = policy.filtering == "strict" and bool(self.video_path) and not is_image_file(self.video_path)
        InfoBar.info(
            title="Đang quét nhận diện chữ",
            content=("Đang đối chiếu nhiều khung hình để tránh chọn biển hiệu…" if verify_rows else
                     f"Đang tìm vị trí phụ đề trên khung hình hiện tại (Ngôn ngữ: {lang_display})..."),
            position=InfoBarPosition.TOP, parent=self,
            duration=3000
        )

        current_frame_no = 1
        if hasattr(self.video_display_component, 'video_slider'):
            current_frame_no = self.video_display_component.video_slider.value()
        frame_snapshot = self.current_frame.copy()
        video_path_snapshot = self.video_path

        def _bg_detect():
            detected_rects = []
            try:
                frame = frame_snapshot
                if frame is None and video_path_snapshot:
                    cap = cv2.VideoCapture(video_path_snapshot)
                    try:
                        if current_frame_no > 1:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_no - 1)
                        ret, frame = cap.read()
                    finally:
                        cap.release()
                    if not ret or frame is None:
                        self.auto_detect_result_signal.emit((req_id, target_task_idx, []))
                        return

                h, w = frame.shape[:2]
                result = []
                try:
                    if detect_mode_val == SubtitleDetectMode.RAPID_OCR.value:
                        if self._cached_rapid_engine is None or getattr(self, "_rapid_policy", None) != policy:
                            from src.ai_engines.text_reader import ListReader
                            self._cached_rapid_engine = ListReader(language=selected_lang, threshold=0.35 if policy.filtering == "sensitive" else 0.5)
                            self._rapid_policy = policy
                        result_rapid, _ = self._cached_rapid_engine(frame)
                        if result_rapid:
                            for line in result_rapid:
                                box, text, score = line
                                result.append((box, text, score))
                    elif detect_mode_val in [SubtitleDetectMode.PADDLE_OCR.value, SubtitleDetectMode.PP_OCRv5_MOBILE.value, SubtitleDetectMode.PP_OCRv5_SERVER.value]:
                        paddle_sig = (detect_mode_val, selected_lang, bool(config.hardwareAcceleration.value))
                        if self._cached_paddle_engine is None or getattr(self, '_cached_paddle_sig', None) != paddle_sig:
                            from src.ai_engines.removal_ocr import paddle_options
                            from src.ai_engines.paddle_compat import build_paddleocr
                            self._cached_paddle_engine = build_paddleocr(**paddle_options(
                                SubtitleDetectMode(detect_mode_val), selected_lang, paddle_sig[2]))
                            self._cached_paddle_sig = paddle_sig
                        from src.ai_engines.paddle_compat import extract_paddle_text
                        result = extract_paddle_text(self._cached_paddle_engine, frame)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.auto_detect_result_signal.emit((req_id, target_task_idx, str(e)[:160] or "Lỗi OCR"))
                    return

                samples = {current_frame_no - 1: result}
                if result and not verify_rows:
                    detected_rects.extend(self._filter_detected_ocr_boxes(result, selected_lang, w, h, policy))

                # Strict mode needs evidence of changing text even if this frame contains a sign.
                if not detected_rects and video_path_snapshot:
                    cap_multi = cv2.VideoCapture(video_path_snapshot)
                    try:
                        total_frames = int(cap_multi.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        if total_frames > 10:
                            sample_ratios = (0.10, 0.25, 0.45, 0.65, 0.80)
                            for ratio in sample_ratios:
                                f_idx = max(0, min(total_frames - 1, int(total_frames * ratio)))
                                if f_idx in samples:
                                    continue
                                cap_multi.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                                ok_s, sample_f = cap_multi.read()
                                if not ok_s or sample_f is None:
                                    continue
                                sh, sw = sample_f.shape[:2]
                                sample_res = []
                                if detect_mode_val == SubtitleDetectMode.RAPID_OCR.value and self._cached_rapid_engine is not None:
                                    r_out, _ = self._cached_rapid_engine(sample_f)
                                    if r_out:
                                        for box, txt, sc in r_out:
                                            sample_res.append((box, txt, sc))
                                elif self._cached_paddle_engine is not None:
                                    from src.ai_engines.paddle_compat import extract_paddle_text
                                    sample_res = extract_paddle_text(self._cached_paddle_engine, sample_f)
                                if verify_rows and (sw, sh) == (w, h):
                                    samples[f_idx] = sample_res
                                elif sample_res and not verify_rows:
                                    detected_rects.extend(self._filter_detected_ocr_boxes(sample_res, selected_lang, sw, sh, policy))
                            if detected_rects:
                                detected_rects = self._merge_detected_rects(detected_rects)
                    finally:
                        cap_multi.release()
                if verify_rows:
                    detected_rects = self._confirmed_subtitle_regions(samples, w, h, policy)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[AutoDetectText] OCR Error: {e}")
                detected_rects = str(e)[:160] or "Lỗi OCR"

            if policy != Recognition.current() or detect_mode != config.subtitleDetectMode.value:
                detected_rects = "Cấu hình OCR đã thay đổi. Hãy quét lại."
            self.auto_detect_result_signal.emit((req_id, target_task_idx, detected_rects))

        threading.Thread(target=_bg_detect, daemon=True).start()

    @staticmethod
    def _confirmed_subtitle_regions(samples, width, height, policy):
        """Only suggest rows with a different sentence in a separate sampled frame."""
        from difflib import SequenceMatcher
        candidates = []
        for frame, readings in samples.items():
            for box, text, score in readings or ():
                if not policy.accepts(text or "", score, region=True):
                    continue
                q = np.asarray(box, dtype=np.float32)
                if q.shape != (4, 2) or not np.isfinite(q).all():
                    continue
                left, top = q.min(axis=0)
                right, bottom = q.max(axis=0)
                size = bottom - top
                dx, dy = q[1] - q[0]
                if (not 0 < size < height * .2 or dx < 1.2 * size or abs(dy) > dx * .07
                        or abs((right + left) / 2 - width / 2) > width * .085
                        or (bottom + top) / 2 < height * .7):
                    continue
                key = "".join(c for c in text.casefold() if c.isalnum())
                candidates.append((frame, key, (top+bottom)/2, size, (int(top), int(bottom), int(left), int(right))))
        boxes = []
        for frame, key, y, size, rect in candidates:
            if any(frame != other and abs(y-cy) < .32*min(size, ch) and .72 < size/ch < 1.4
                   and SequenceMatcher(None, key, word).ratio() < .8
                   for other, word, cy, ch, _ in candidates):
                # Padding must not include a neighbouring sign.
                top, bottom, left, right = rect
                boxes.append((max(0, top), min(height, bottom), max(0, left), min(width, right)))
        return HomeInterface._merge_detected_rects(boxes)

    @staticmethod
    def _filter_detected_ocr_boxes(result, selected_lang: str, img_w: int, img_h: int, policy=None) -> list:
        """Lọc kết quả OCR theo ngôn ngữ, điểm tin cậy và loại ký tự nhiễu."""
        from src.core.ocr_policy import Recognition
        policy = policy or Recognition(selected_lang, config.ocrFilter.value)
        rects = []
        for dt_box, text, score in result or ():
            if not policy.accepts(text or "", score, region=True):
                continue
            if np.shape(dt_box) != (4, 2) or not np.isfinite(dt_box).all():
                continue
            xs = [pt[0] for pt in dt_box]
            ys = [pt[1] for pt in dt_box]
            xmin, xmax = int(min(xs)), int(max(xs))
            ymin, ymax = int(min(ys)), int(max(ys))

            if xmax <= xmin or ymax <= ymin or xmin >= img_w or ymin >= img_h or xmax <= 0 or ymax <= 0:
                continue
            if policy.filtering == "strict" and (ymax - ymin > img_h * .22 or
                    xmax - xmin < ymax - ymin or not .18 * img_w < (xmin + xmax) / 2 < .82 * img_w):
                continue
            if not config.autoTighten.value:
                xmin = max(0, xmin - 40)
                xmax = min(img_w, xmax + 40)
                ymin = max(0, ymin - 20)
                ymax = min(img_h, ymax + 20)

            rects.append((ymin, ymax, xmin, xmax))
        return rects

    @staticmethod
    def _scale_normalized_areas_to_pixels(
        areas,
        width: int,
        height: int,
        border_left: float = 0.0,
        border_top: float = 0.0,
    ) -> list:
        """Quy đổi tọa độ tỷ lệ [0..1] sang tọa độ pixel thực tế theo kích thước từng video (có trừ viền đen nếu có)."""
        if not areas:
            return []
        if not width or not height:
            return list(areas)
        w_scale = 1.0 - 2.0 * float(border_left or 0.0)
        h_scale = 1.0 - 2.0 * float(border_top or 0.0)
        out = []
        for area in areas:
            if not isinstance(area, (tuple, list)) or len(area) < 4:
                continue
            ymin, ymax, xmin, xmax = [float(v) for v in area[:4]]
            if max(ymin, ymax, xmin, xmax) <= 1.05:
                ty1 = (ymin - border_top) / h_scale if h_scale > 0 else ymin
                ty2 = (ymax - border_top) / h_scale if h_scale > 0 else ymax
                tx1 = (xmin - border_left) / w_scale if w_scale > 0 else xmin
                tx2 = (xmax - border_left) / w_scale if w_scale > 0 else xmax
                py1 = max(0, min(int(height), int(round(ty1 * height))))
                py2 = max(0, min(int(height), int(round(ty2 * height))))
                px1 = max(0, min(int(width), int(round(tx1 * width))))
                px2 = max(0, min(int(width), int(round(tx2 * width))))
            else:
                py1, py2, px1, px2 = int(round(ymin)), int(round(ymax)), int(round(xmin)), int(round(xmax))
            if py2 > py1 and px2 > px1:
                out.append((py1, py2, px1, px2))
        return out

    def _on_protected_areas_changed(self, protected_rects: list):
        """Lưu danh sách vùng bảo vệ không xóa vào tùy chọn của tác vụ hiện tại."""
        if not hasattr(self, 'task_list_component'):
            return
        cur_idx = self.task_list_component.get_current_task_index()
        if cur_idx >= 0:
            self.task_list_component.update_task_option(
                cur_idx, TaskOptions.PROTECTED_AREAS, list(protected_rects) if protected_rects else []
            )

    def _on_selection_applied_to_queue(self, updated_indices: list):
        """Đồng bộ lại vùng chọn trên khung hiển thị nếu tác vụ đang xem vừa được cập nhật hàng loạt."""
        if not updated_indices or not hasattr(self, 'task_list_component'):
            return
        cur_idx = self.task_list_component.get_current_task_index()
        if cur_idx in updated_indices and hasattr(self, 'video_display_component'):
            sub_areas = self.task_list_component.get_task_option(cur_idx, TaskOptions.SUB_AREAS, [])
            protected_areas = self.task_list_component.get_task_option(cur_idx, TaskOptions.PROTECTED_AREAS, [])
            strokes = self.task_list_component.get_task_option(cur_idx, TaskOptions.FREEHAND_STROKES, [])
            norm_rects = self.video_display_component.video_coordinates_to_preview_coordinates(sub_areas) if sub_areas else []
            self.video_display_component.set_selection_rects(norm_rects)
            if hasattr(self.video_display_component, 'set_protected_rects'):
                self.video_display_component.set_protected_rects(protected_areas)
            if hasattr(self.video_display_component, 'set_freehand_strokes'):
                self.video_display_component.set_freehand_strokes(strokes)
            elif hasattr(self.video_display_component, 'freehand_strokes'):
                self.video_display_component.freehand_strokes = list(strokes)
            if hasattr(self.video_display_component, 'update_preview_with_rect'):
                self.video_display_component.update_preview_with_rect()

    @staticmethod
    def _merge_detected_rects(rects, iou_threshold: float = 0.25):
        """Gộp các hộp chữ nhật giao nhau hoặc trùng lặp từ nhiều khung hình lấy mẫu."""
        if not rects:
            return []
        merged = []
        for ymin, ymax, xmin, xmax in rects:
            placed = False
            for idx, (my1, my2, mx1, mx2) in enumerate(merged):
                iy1, iy2 = max(ymin, my1), min(ymax, my2)
                ix1, ix2 = max(xmin, mx1), min(xmax, mx2)
                if iy2 > iy1 and ix2 > ix1:
                    inter = float((iy2 - iy1) * (ix2 - ix1))
                    area_a = float(max(1, (ymax - ymin) * (xmax - xmin)))
                    area_b = float(max(1, (my2 - my1) * (mx2 - mx1)))
                    if inter / min(area_a, area_b) >= iou_threshold:
                        merged[idx] = (min(ymin, my1), max(ymax, my2), min(xmin, mx1), max(xmax, mx2))
                        placed = True
                        break
            if not placed:
                merged.append((ymin, ymax, xmin, xmax))
        return merged

    @staticmethod
    def _evaluate_preview_cleanliness(orig_frame, inpainted_frame, mask) -> dict:
        """Đánh giá độ sạch ước tính trên vùng vừa phục hồi và đưa ra gợi ý tinh chỉnh tức thì."""
        if orig_frame is None or inpainted_frame is None or mask is None:
            return {"clean_pct": None, "suggestion": ""}
        try:
            from src.core.quality import residual_text_score
        except Exception:
            return {"clean_pct": None, "suggestion": ""}

        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]
        ys, xs = np.where(mask_arr > 0)
        if len(ys) == 0:
            return {"clean_pct": None, "suggestion": ""}

        h, w = inpainted_frame.shape[:2]
        y1, y2 = max(0, int(ys.min()) - 6), min(h, int(ys.max()) + 7)
        x1, x2 = max(0, int(xs.min()) - 6), min(w, int(xs.max()) + 7)
        score_orig = residual_text_score(orig_frame[y1:y2, x1:x2])
        score_inp = residual_text_score(inpainted_frame[y1:y2, x1:x2])
        if score_orig is None or score_inp is None:
            return {"clean_pct": None, "suggestion": ""}

        if score_orig <= 1e-5:
            clean_pct = 99 if score_inp <= 0.04 else max(60, int((1.0 - min(1.0, score_inp * 5.0)) * 100))
        else:
            drop_ratio = max(0.0, min(1.0, (score_orig - score_inp) / score_orig))
            clean_pct = max(50, min(99, int(round(55.0 + drop_ratio * 44.0))))
            if score_inp <= 0.03:
                clean_pct = max(clean_pct, 95)

        if score_inp > 0.055 and score_inp >= score_orig * 0.65:
            suggestion = "Vẫn còn vệt chữ nhẹ, bạn có thể tăng độ giãn nở mặt nạ hoặc chuyển sang mô hình Tự động thông minh."
        else:
            suggestion = "Kéo thanh chia đôi để kiểm tra rồi bấm Chạy để xuất toàn bộ tệp."
        return {"clean_pct": clean_pct, "score_orig": float(score_orig), "score_inp": float(score_inp), "suggestion": suggestion}

    @Slot(object)
    def _apply_auto_detected_rects(self, payload):
        if hasattr(self.setting_interface, 'auto_detect_frame_btn'):
            is_auto = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
            self.setting_interface.auto_detect_frame_btn.setEnabled(
                config.subtitleDetectMode.value != SubtitleDetectMode.NONE and not is_auto and not self._is_processing)

        if isinstance(payload, tuple) and len(payload) == 3:
            req_id, target_task_idx, detected_rects = payload
            if req_id != getattr(self, '_auto_detect_request_id', req_id):
                return
            if target_task_idx >= 0 and target_task_idx != self.task_list_component.get_current_task_index():
                return
        else:
            detected_rects = payload

        if isinstance(detected_rects, str):
            InfoBar.error("Không thể quét chữ", detected_rects + " · Kiểm tra mô hình hoặc đổi bộ OCR.",
                          parent=self, duration=6000)
            return
        if not detected_rects:
            InfoBar.warning(
                title="Không tìm thấy phụ đề",
                content=("Chưa xác nhận được hàng phụ đề thay đổi. Khoanh vùng thủ công hoặc dùng Xóa chữ để duyệt."
                         if config.ocrFilter.value == "strict" else "Không phát hiện dòng chữ nào trên khung hình hiện tại."),
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return

        self.sub_areas = detected_rects

        widget_rects = self.video_display_component.video_coordinates_to_preview_coordinates(detected_rects)
        self.video_display_component.set_selection_rects(widget_rects)
        self.video_display_component.selected_indices = set(range(len(widget_rects)))

        if config.autoTighten.value:
            self._is_tightening = True
            try:
                self.tighten_area_button_clicked()
            finally:
                self._is_tightening = False
        else:
            self.video_display_component.update_preview_with_rect()
            current_idx = self.task_list_component.get_current_task_index()
            if current_idx >= 0:
                self.task_list_component.update_task_option(current_idx, TaskOptions.SUB_AREAS, widget_rects)
            InfoBar.success(
                title="Nhận diện thành công",
                content=f"Đã tự động khoanh vùng {len(detected_rects)} vị trí chữ trên khung hình!",
                position=InfoBarPosition.TOP, parent=self,
                duration=4000
            )

    def _sync_ab_status(self):
        """Cho biết phần video sẽ được xử lý và bật tắt các nút đặt đoạn."""
        view, panel = self.video_display_component, self.setting_interface
        ready = view.video_slider.isEnabled() and view.video_slider.maximum() > 1
        panel.ab_start_btn.setEnabled(ready)
        panel.ab_end_btn.setEnabled(ready)
        panel.ab_clear_btn.setEnabled(ready and bool(view.ab_sections or view.current_ab_start >= 0))
        if view.current_ab_start >= 0:
            text = f"Từ khung {view.current_ab_start + 1} • Tua rồi bấm Điểm cuối"
        elif view.ab_sections:
            parts = [f"{s.start + 1} đến {s.stop}" for s in view.ab_sections]
            text = "Chỉ xử lý khung " + ", ".join(parts[:3]) + (f" và {len(parts) - 3} đoạn khác" if len(parts) > 3 else "")
        else:
            text = "Xử lý toàn bộ video"
        panel.ab_status_label.setText(text)
        panel.ab_status_label.setToolTip(text)

    def ab_sections_changed(self, ab_sections):
        get_current_task_index = self.task_list_component.get_current_task_index()
        if get_current_task_index == -1:
            return
        self.task_list_component.update_task_option(get_current_task_index, TaskOptions.AB_SECTIONS, ab_sections)

    def selections_changed(self, selections):
        if getattr(self, '_is_loading_task', False):
            return
        get_current_task_index = self.task_list_component.get_current_task_index()
        if get_current_task_index == -1:
            return

        strokes = list(getattr(self.video_display_component, 'freehand_strokes', []))
        self.task_list_component.update_task_option(get_current_task_index, TaskOptions.FREEHAND_STROKES, strokes)

        # Tính năng Tự động ôm khít chữ
        if selections and config.autoTighten.value and not getattr(self, '_is_tightening', False):
            self._is_tightening = True
            try:
                self.tighten_area_button_clicked()
                # Sau khi tighten xong, set_selections sẽ phát lại selections_changed
                # Nên ta return để chu kỳ kế tiếp update với kích thước mới
                return
            finally:
                self._is_tightening = False

        self.task_list_component.update_task_option(get_current_task_index, TaskOptions.SUB_AREAS, selections)


    def _on_freehand_strokes_changed(self, strokes):
        """Đồng bộ ngay lập tức danh sách nét cọ (kể cả rỗng) vào tác vụ đang chọn."""
        cur_idx = self.task_list_component.get_current_task_index()
        if cur_idx >= 0:
            self.task_list_component.update_task_option(cur_idx, TaskOptions.FREEHAND_STROKES, list(strokes))

    def on_task_selected(self, index, file_path):
        """Xử lý khi một tác vụ được chọn trong danh sách."""
        prev_idx = getattr(self, '_last_selected_task_index', -1)
        if prev_idx >= 0 and prev_idx != index and prev_idx < len(self.task_list_component.tasks) and hasattr(self, 'video_display_component'):
            cur_strokes = list(getattr(self.video_display_component, 'freehand_strokes', []))
            self.task_list_component.update_task_option(prev_idx, TaskOptions.FREEHAND_STROKES, cur_strokes)
            cur_prot = list(getattr(self.video_display_component, 'protected_rects', []))
            self.task_list_component.update_task_option(prev_idx, TaskOptions.PROTECTED_AREAS, cur_prot)
        self._last_selected_task_index = index

        if not getattr(self, '_is_processing', False):
            if not self.load_video(file_path):
                self.current_frame = None
                self.video_display_component.clear_display()
                return

        if not self._is_processing:
            self.task_list_component.set_cover(file_path, self.video_display_component.current_pixmap)
        self._is_loading_task = True
        try:
            if hasattr(self.video_display_component, 'clear_selection_history'):
                self.video_display_component.clear_selection_history()
            freehand_strokes = self.task_list_component.get_task_option(index, TaskOptions.FREEHAND_STROKES, [])
            self.video_display_component.freehand_strokes = list(freehand_strokes) if freehand_strokes else []
            protected_areas = self.task_list_component.get_task_option(index, TaskOptions.PROTECTED_AREAS, [])
            if hasattr(self.video_display_component, 'set_protected_rects'):
                self.video_display_component.set_protected_rects(protected_areas)

            ab_sections = self.task_list_component.get_task_option(index, TaskOptions.AB_SECTIONS, [])
            self.video_display_component.set_ab_sections(ab_sections)
            selections = self.task_list_component.get_task_option(index, TaskOptions.SUB_AREAS, [])
            if len(selections) <= 0:
                self._is_tightening = True
                try:
                    if not self.video_display_component.load_selections_from_config():
                        self.video_display_component.selection_rects = []
                        self.video_display_component.selected_indices.clear()
                        self.video_display_component.active_selection_index = -1
                finally:
                    self._is_tightening = False
            else:
                norm_selections = self.video_display_component.video_coordinates_to_preview_coordinates(selections)
                self.video_display_component.set_selection_rects(norm_selections)
        finally:
            self._is_loading_task = False

        tracked_list = self.task_list_component.get_task_option(index, TaskOptions.TRACKED_SUB_LIST, {})
        moving_opt = self.task_list_component.get_task_option(index, TaskOptions.MOVING_TRACKING, None)
        if tracked_list and len(tracked_list) > 0 and moving_opt is not False:
            self._is_tracked = True
            self._tracked_sub_list = {int(k): v for k, v in tracked_list.items()}
            if hasattr(self.video_display_component, 'set_tracked_dict'):
                self.video_display_component.set_tracked_dict(self._tracked_sub_list)
            config.set(config.movingSubtitleTracking, True)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setText("Hủy bám đuổi chuyển động")
        else:
            self._is_tracked = False
            self._tracked_sub_list = {}
            if hasattr(self.video_display_component, 'set_tracked_dict'):
                self.video_display_component.set_tracked_dict({})
            config.set(config.movingSubtitleTracking, bool(moving_opt) if moving_opt is not None else False)
            if hasattr(self.setting_interface, 'moving_subtitle_card'):
                self.setting_interface.moving_subtitle_card.setText("Bám đuổi phụ đề di chuyển")

        # Đồng bộ nút mở thư mục kết quả theo tác vụ đang chọn
        self.last_output_path = self.completed_output(index)
        if hasattr(self, 'btn_open_last_output'):
            self.btn_open_last_output.setEnabled(bool(self.last_output_path))

        self.video_display_component.update_preview_with_rect()

    def completed_output(self, index):
        task = self.task_list_component.get_task(index) if index >= 0 else None
        if task and task.status in (TaskStatus.COMPLETED, TaskStatus.WARNING):
            if task.output_path and os.path.isfile(task.output_path):
                return task.output_path
        return None

    def _on_task_moved(self, source, target):
        self._auto_detect_request_id += 1
        for key in ("_last_selected_task_index", "_track_target_task_index", "current_processing_task_index"):
            row = getattr(self, key, -1)
            if row == source:
                setattr(self, key, target)
            elif source < row <= target:
                setattr(self, key, row - 1)
            elif target <= row < source:
                setattr(self, key, row + 1)

    def on_task_deleted(self, index):
        """Xử lý sự kiện xóa tác vụ và đồng bộ lại chỉ số hàng đợi cùng khung hiển thị."""
        if index == self.current_processing_task_index:
            self.current_processing_task_index = -1
        elif index < self.current_processing_task_index:
            self.current_processing_task_index -= 1

        if index == getattr(self, '_last_selected_task_index', -1):
            self._last_selected_task_index = -1
        elif index < getattr(self, '_last_selected_task_index', -1):
            self._last_selected_task_index -= 1

        if getattr(self, '_track_target_task_index', -1) == index:
            self._track_target_task_index = -1
        elif getattr(self, '_track_target_task_index', -1) > index:
            self._track_target_task_index -= 1

        remaining = self.task_list_component.get_all_tasks()
        if remaining:
            next_idx = min(index, len(remaining) - 1)
            self.task_list_component.select_task(next_idx)
        else:
            self._release_clip()
            self.video_path = None
            self.current_video_path = None
            self.current_frame = None
            self.last_output_path = None
            if hasattr(self, 'btn_open_last_output'):
                self.btn_open_last_output.setEnabled(False)
            if hasattr(self, 'btn_compare_preview'):
                self.btn_compare_preview.setEnabled(False)
                self.btn_compare_preview.setChecked(False)
            if hasattr(self, 'status_summary_label'):
                self.status_summary_label.setText("Sẵn sàng xử lý video")
                set_tone(self.status_summary_label)
            if hasattr(self, 'video_display_component'):
                self.video_display_component.clear_display()

    def update_preview(self, frame):
        if frame is not None and self.right_pane.currentWidget() is self.details:
            self.right_pane.setCurrentWidget(self.inspector)
        self.current_frame = frame
        # Thiết lập kích thước và tỷ lệ khung hình video trước khi resize để khung xem trước khớp ngay từ frame đầu tiên
        self.video_display_component.set_video_parameters(
            self.frame_width, self.frame_height,
            self.scaled_width if hasattr(self, 'scaled_width') else None,
            self.scaled_height if hasattr(self, 'scaled_height') else None,
            self.border_left if hasattr(self, 'border_left') else 0,
            self.border_top if hasattr(self, 'border_top') else 0,
            self.fps if self.fps is not None else 30,
        )
        # Co giãn khung hình theo kích thước preview vừa cập nhật
        resized_frame = self._img_resize(frame)
        # Đồng bộ lại thông số viền sau khi _img_resize tính toán xong
        self.video_display_component.border_left = getattr(self, 'border_left', 0)
        self.video_display_component.border_top = getattr(self, 'border_top', 0)
        self.video_display_component.scaled_width = getattr(self, 'scaled_width', None)
        self.video_display_component.scaled_height = getattr(self, 'scaled_height', None)
        
        self.video_display_component.update_video_display(resized_frame, source=frame)

    def _img_resize(self, image):
        height, width = image.shape[:2]
        
        video_preview_width = self.video_display_component.video_preview_width
        video_preview_height = self.video_display_component.video_preview_height
        target_ratio = video_preview_width / video_preview_height
        image_ratio = width / height
        
        if image_ratio > target_ratio:
            new_width = video_preview_width
            new_height = int(new_width / image_ratio)
            top_border = (video_preview_height - new_height) // 2
            bottom_border = video_preview_height - new_height - top_border
            left_border = 0
            right_border = 0
        else:
            new_height = video_preview_height
            new_width = int(new_height * image_ratio)
            left_border = (video_preview_width - new_width) // 2
            right_border = video_preview_width - new_width - left_border
            top_border = 0
            bottom_border = 0
        
        resized = cv2.resize(image, (new_width, new_height))
        
        # EN: Add black borders to fill the target size
        # VI: Thêm viền đen cho đủ kích thước
        padded = cv2.copyMakeBorder(
            resized, 
            top_border, bottom_border, 
            left_border, right_border, 
            cv2.BORDER_CONSTANT, 
            value=[0, 0, 0]
        )
        
        # EN: Keep the border size to convert mouse positions
        # VI: Lưu kích thước viền để quy đổi vị trí chuột
        self.border_left = left_border / video_preview_width
        self.border_right = right_border / video_preview_width
        self.border_top = top_border / video_preview_height
        self.border_bottom = bottom_border / video_preview_height
        self.original_width = width
        self.original_height = height
        self.is_vertical = width < height
        self.scaled_width = new_width / video_preview_width
        self.scaled_height = new_height / video_preview_height
        
        return padded

    def stop_button_clicked(self):
        try:
            self._stop_event.set()
            running_process = self.running_process
            if running_process:
                ProcessManager.instance().terminate_by_process(running_process)
            # Chỉ dọn dẹp tệp tạm đang xử lý dở tại đường dẫn tạm thời, tuyệt đối không xóa tệp đích hợp lệ đã có từ trước
            temp_out = getattr(self, '_current_temp_output_path', None)
            if temp_out and os.path.exists(temp_out):
                try:
                    os.remove(temp_out)
                except Exception:
                    pass
            self._current_temp_output_path = None
            if self.current_processing_task_index >= 0:
                self.task_list_component.update_task_status(self.current_processing_task_index, TaskStatus.PENDING)
                self.task_list_component.update_task_progress(self.current_processing_task_index, 0)
            self.current_processing_task_index = -1
        finally:
            self.running_process = None
            self._toggle_buttons(True)

    @Slot(bool)
    def _toggle_buttons(self, show_run):
        """Chuyển đổi trạng thái hiển thị và khóa/mở khóa các nút điều khiển."""
        self._is_processing = not show_run
        self.run_button.setVisible(show_run)
        self.stop_button.setVisible(not show_run)
        self._sync_import_button()
        if hasattr(self, 'add_area_button'):
            self.add_area_button.setEnabled(show_run)
        if hasattr(self, 'mask_preview_button'):
            self.mask_preview_button.setEnabled(show_run)
        if hasattr(self, 'btn_save_config'):
            self.btn_save_config.setEnabled(show_run)
        if hasattr(self, 'btn_compare_preview'):
            has_cmp = bool(getattr(self, '_preview_inpainted_frame', None) is not None)
            self.btn_compare_preview.setEnabled(show_run and has_cmp)
        if hasattr(self, 'task_list_component'):
            self.task_list_component.setEnabled(show_run)
        if hasattr(self, 'progress_detail_widget'):
            self.progress_detail_widget.setVisible(not show_run)
            if show_run:
                self.task_progress_bar.setValue(0)
                self.status_metrics_label.setText("0%")
        if hasattr(self, 'pause_resume_button'):
            self.pause_resume_button.setVisible(not show_run)
        if hasattr(self, 'video_display_component'):
            self.video_display_component.set_controls_enabled(show_run)
            if not show_run:
                self.video_display_component.set_dragger_enabled(False)
            else:
                is_auto = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
                self.video_display_component.set_dragger_enabled(not is_auto)

        if hasattr(self, 'settings_container'):
            self.settings_container.setEnabled(show_run)
        if show_run:
            self._update_manual_tools_state()

        if show_run:
            self.is_queue_paused = False
            if hasattr(self, 'pause_resume_button'):
                self.pause_resume_button.setText(tr['Setting'].get('PauseQueue', "Tạm dừng hàng đợi"))
                self.pause_resume_button.setIcon(FluentIcon.PAUSE)

    def _probe_media_metadata(self, path: str) -> bool:
        """Đọc siêu dữ liệu video/ảnh an toàn trong luồng nền mà không chạm giao diện Qt."""
        if not path or not os.path.exists(path):
            return False
        if is_image_file(path):
            frame = read_image(get_readable_path(path))
            if frame is None:
                return False
            self.video_path = path
            self.current_video_path = path
            self.frame_count = 1
            self.frame_height = frame.shape[0]
            self.frame_width = frame.shape[1]
            self.fps = 1
            return True
        cap = cv2.VideoCapture(get_readable_path(path))
        if not cap.isOpened():
            return False
        try:
            self.video_path = path
            self.current_video_path = path
            self.frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            return True
        finally:
            cap.release()

    def run_button_clicked(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            InfoBar.warning(
                title="Đang dừng tiến trình cũ",
                content="Vui lòng đợi tiến trình trước hoàn tất giải phóng tài nguyên rồi thử lại.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3000,
            )
            return
        if not self.task_list_component.get_pending_tasks():
            self.append_output(tr['SubtitleExtractorGUI']['OpenVideoFirst'])
            InfoBar.warning(
                title="Chưa có video",
                content=tr['SubtitleExtractorGUI']['OpenVideoFirst'],
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3000,
            )
            return

        try:
            pending_tasks = self.task_list_component.get_pending_tasks()
            if not pending_tasks:
                return

            # Đồng bộ nét cọ vẽ tự do và cấu hình vùng chọn trên luồng giao diện trước khi mở luồng nền
            selected_idx = self.task_list_component.get_current_task_index()
            if selected_idx >= 0 and hasattr(self, 'video_display_component'):
                cur_strokes = list(getattr(self.video_display_component, 'freehand_strokes', []))
                self.task_list_component.update_task_option(selected_idx, TaskOptions.FREEHAND_STROKES, cur_strokes)
                cur_prot = list(getattr(self.video_display_component, 'protected_rects', []))
                self.task_list_component.update_task_option(selected_idx, TaskOptions.PROTECTED_AREAS, cur_prot)
                self.video_display_component.save_selections_to_config()

            self._stop_event.clear()
            self.toggle_buttons_signal.emit(False)
            # EN: Process the videos in a background thread
            # VI: Xử lý video trong luồng nền
            def task():
                try:
                    # Giải phóng VRAM tiến trình chính trước khi chạy hàng đợi
                    try:
                        from src.core.main import ModelCacheManager
                        ModelCacheManager.clear()
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

                    while not self._stop_event.is_set():
                        try:
                            # Nếu hàng đợi bị tạm dừng, chờ cho đến khi được tiếp tục hoặc dừng hẳn
                            while self.is_queue_paused and not self._stop_event.is_set():
                                time.sleep(0.5)

                            if self._stop_event.is_set():
                                break

                            pending_tasks = self.task_list_component.get_pending_tasks()
                            if not pending_tasks:
                                break
                            pending_task = pending_tasks[0]
                            # Cập nhật chỉ số tác vụ đang xử lý
                            self.current_processing_task_index, task_item = pending_task
                            if not self._probe_media_metadata(task_item.path):
                                self.append_log_signal.emit([tr['SubtitleExtractorGUI']['OpenVideoFailed'].format(task_item.path)])
                                self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.FAILED)
                                continue

                            self.append_log_signal.emit(["[Chế độ Xóa Phụ Đề] Đã bắt đầu xử lý xóa phụ đề."])

                            # Cô lập cấu hình bám đuổi chuyển động theo từng tác vụ
                            subtitle_areas = self.task_list_component.get_task_option(self.current_processing_task_index, TaskOptions.SUB_AREAS, [])
                            tracked_list = self.task_list_component.get_task_option(self.current_processing_task_index, TaskOptions.TRACKED_SUB_LIST, {})
                            task_moving_opt = self.task_list_component.get_task_option(self.current_processing_task_index, TaskOptions.MOVING_TRACKING, None)
                            if task_moving_opt is not None:
                                is_moving_sub = bool(task_moving_opt)
                            elif tracked_list:
                                is_moving_sub = True
                            elif len(self.task_list_component.get_all_tasks()) == 1:
                                is_moving_sub = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
                            else:
                                is_moving_sub = False
                            
                            if is_moving_sub:
                                pixel_check_areas = self._scale_normalized_areas_to_pixels(subtitle_areas, self.frame_width, self.frame_height)
                                is_full_screen = False
                                if pixel_check_areas and len(pixel_check_areas) == 1 and hasattr(self, 'frame_width') and self.frame_width:
                                    ymin, ymax, xmin, xmax = pixel_check_areas[0]
                                    if xmin == 0 and ymin == 0 and xmax >= self.frame_width - 1 and ymax >= self.frame_height - 1:
                                        is_full_screen = True

                                if not pixel_check_areas or len(pixel_check_areas) == 0 or is_full_screen or not tracked_list:
                                    self.append_log_signal.emit(["[Cảnh báo] Chưa xác định vùng di chuyển. Vui lòng khoanh vùng và bấm nhận diện trước khi chạy."])
                                    self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.FAILED)
                                    continue
                                else:
                                    self.append_log_signal.emit(["[Chế độ Xóa phụ đề di chuyển] Hệ thống đang bám đuổi và tự động cập nhật vị trí trên từng khung hình."])
                            else:
                                task_strokes = task_item.options.get(TaskOptions.FREEHAND_STROKES.value, [])
                                has_pos_strokes = any(
                                    isinstance(s, dict) and not s.get('is_eraser', False) and s.get('points')
                                    for s in (task_strokes or [])
                                )
                                if (not subtitle_areas or len(subtitle_areas) <= 0) and not has_pos_strokes:
                                    subtitle_areas = [(0.0, 1.0, 0.0, 1.0)]

                            self.task_progress_signal.emit(self.current_processing_task_index, 1)
                            self.select_task_signal.emit(self.current_processing_task_index)

                            with self._video_cap_lock:
                                if self.video_cap:
                                    self.video_cap.release()
                                    self.video_cap = None

                            self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.PROCESSING)
                            self.start_time = time.time()
                            options = {}
                            b_left = 0.0
                            b_top = 0.0
                            if hasattr(self, 'video_display_component') and getattr(self.video_display_component, 'frame_width', None) == self.frame_width and getattr(self.video_display_component, 'frame_height', None) == self.frame_height:
                                b_left = float(getattr(self.video_display_component, 'border_left', 0.0) or 0.0)
                                b_top = float(getattr(self.video_display_component, 'border_top', 0.0) or 0.0)
                            for key in task_item.options:
                                value = task_item.options[key]
                                if key == TaskOptions.SUB_AREAS.value:
                                    value = self._scale_normalized_areas_to_pixels(value, self.frame_width, self.frame_height, border_left=b_left, border_top=b_top)
                                elif key == TaskOptions.PROTECTED_AREAS.value:
                                    value = self._scale_normalized_areas_to_pixels(value, self.frame_width, self.frame_height, border_left=b_left, border_top=b_top)
                                options[key] = value
                            if not options.get(TaskOptions.SUB_AREAS.value) and subtitle_areas:
                                options[TaskOptions.SUB_AREAS.value] = self._scale_normalized_areas_to_pixels(
                                    subtitle_areas, self.frame_width, self.frame_height, border_left=b_left, border_top=b_top
                                )
                            options['moving_tracking'] = is_moving_sub
                            if is_moving_sub and tracked_list:
                                options['tracked_sub_list'] = tracked_list
                                tracking_report = self.task_list_component.get_task_option(
                                    self.current_processing_task_index, TaskOptions.TRACKING_REPORT, None
                                )
                                if tracking_report:
                                    options['tracking_report'] = tracking_report
                            else:
                                options['tracked_sub_list'] = {}
                                options['tracking_report'] = None
                            options['strokes'] = list(task_item.options.get(TaskOptions.FREEHAND_STROKES.value, []) or [])

                            # Xác định output path trước để UI có thể track được
                            if not task_item.output_path:
                                import pathlib
                                vd_name = pathlib.Path(task_item.path).stem
                                ext = os.path.splitext(task_item.path)[-1]
                                if is_image_file(task_item.path):
                                    pic_dir = os.path.join(os.path.dirname(task_item.path), 'no_sub')
                                    out_path = os.path.join(pic_dir, f'{vd_name}{ext}')
                                else:
                                    out_path = os.path.abspath(os.path.join(os.path.dirname(task_item.path), f'{vd_name}_no_sub.mp4'))
                                task_item.output_path = out_path
                            output_path = task_item.output_path
                            self._last_process_result_status = None
                            self._last_process_result_detail = ""
                            process = self.run_subtitle_remover_process(task_item.path, output_path, options)

                            # EN: Check whether the user stopped the job
                            # VI: Kiểm tra người dùng đã dừng công việc chưa
                            if self._stop_event.is_set():
                                break

                            # Xác minh đầu ra hợp lệ trước khi đánh dấu COMPLETED / WARNING
                            from src.core.main import verify_media_output
                            task_obj = self.task_list_component.get_task(self.current_processing_task_index)
                            output_valid = verify_media_output(output_path, is_picture=is_image_file(task_item.path))
                            result_status = getattr(self, '_last_process_result_status', 'success')
                            if (
                                process.exitcode == 0
                                and output_valid
                                and result_status != 'failed'
                                and task_obj
                                and task_obj.status == TaskStatus.PROCESSING
                            ):
                                if result_status == 'no_target_found':
                                    self.append_log_signal.emit([
                                        "[Thông báo] Không phát hiện phụ đề hoặc đối tượng cần xóa trong vùng chọn; đã giữ nguyên hình ảnh gốc."
                                    ])
                                self.progress_signal.emit(100, False, 0)
                                task_obj.output_path = output_path
                                self.append_log_signal.emit(["[Kiểm tra đầu ra] Tệp đầu ra hợp lệ."])

                                # Tiến trình con (remover_process) đã kiểm định chất lượng và gửi kết quả qua hàng đợi;
                                # chỉ chạy kiểm định dự phòng ở tiến trình chính khi chưa có báo cáo từ tiến trình con.
                                reported_detail = getattr(self, '_last_process_result_detail', "") or ""
                                if getattr(self, '_last_process_result_status', None) is None:
                                    quality_res = verify_media_quality(
                                        output_path,
                                        sub_areas=subtitle_areas,
                                        tracking_trajectory=getattr(task_obj, 'tracking_trajectory', None) or getattr(self, 'tracking_trajectory', None),
                                        subtitle_intervals=getattr(task_obj, 'subtitle_intervals', None) or getattr(self, 'subtitle_intervals', None),
                                        fps=getattr(task_obj, 'fps', None) or getattr(self, 'fps', None),
                                        fallback_used=bool(getattr(task_obj, 'vram_fallback_used', False) or getattr(self, 'vram_fallback_used', False)),
                                    )
                                    q_status = quality_res.get("status", "PASS")
                                    q_msg = quality_res.get("message", "")
                                    if q_status in ("FAIL", "WARNING", "UNVERIFIED"):
                                        self.append_log_signal.emit([f"[Đánh giá xóa phụ đề] {q_msg}"])
                                        self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.WARNING)
                                        self.task_finished_notify_signal.emit("warning", output_path, q_msg)
                                    else:
                                        self.append_log_signal.emit(["[Đánh giá xóa phụ đề] Đã kiểm tra: Không phát hiện phụ đề sót lại trong vùng xử lý."])
                                        self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.COMPLETED)
                                        self.task_finished_notify_signal.emit("success", output_path, "Đã hoàn tất xóa phụ đề và lưu tệp kết quả.")
                                elif result_status == 'partial':
                                    self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.WARNING)
                                    self.task_finished_notify_signal.emit("warning", output_path, reported_detail or "Đã hoàn tất nhưng cần kiểm tra lại chất lượng.")
                                else:
                                    self.append_log_signal.emit(["[Đánh giá xóa phụ đề] Đã kiểm tra: Không phát hiện phụ đề sót lại trong vùng xử lý."])
                                    self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.COMPLETED)
                                    self.task_finished_notify_signal.emit("success", output_path, "Đã hoàn tất xóa phụ đề và lưu tệp kết quả.")

                                self.progress_signal.emit(100, True, 0)
                                
                                # Kiểm tra xem file SRT có được tạo ra không
                                custom_dir = getattr(config, 'srtSaveDirectory', None)
                                save_dir = custom_dir.value if (custom_dir and custom_dir.value and os.path.isdir(custom_dir.value)) else None
                                if save_dir:
                                    import pathlib
                                    expected_srt = os.path.join(save_dir, pathlib.Path(output_path).with_suffix('.srt').name)
                                else:
                                    import pathlib
                                    expected_srt = str(pathlib.Path(output_path).with_suffix('.srt'))
                                
                                if os.path.exists(expected_srt):
                                    self.last_exported_srt_path = expected_srt
                                    self.srt_exported_signal.emit(expected_srt)
                            else:
                                self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.FAILED)

                        except Exception as e:
                            print(e)
                            self.append_log_signal.emit([f"Lỗi: {e}"])
                            if self.current_processing_task_index >= 0:
                                self.task_status_signal.emit(self.current_processing_task_index, TaskStatus.FAILED)
                            continue
                        finally:
                            with self._video_cap_lock:
                                if self.video_cap:
                                    self.video_cap.release()
                                    self.video_cap = None
                            time.sleep(1)
                finally:
                    self.toggle_buttons_signal.emit(True)
                    # Giải phóng VRAM tiến trình chính sau khi hoàn thành hàng đợi
                    try:
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

            self._worker_thread = threading.Thread(target=task, daemon=True)
            self._worker_thread.start()
        except Exception as e:
            print(traceback.format_exc())
            self.append_log_signal.emit([f"Error: {e}"])
            self.toggle_buttons_signal.emit(True)

    def _on_process_result(self, status, output_path="", detail=""):
        self._last_process_result_status = status
        self._last_process_result_detail = detail
        if detail and status == "failed":
            self.append_log_signal.emit([f"[Lỗi xử lý] {detail}"])
        elif detail and status == "partial":
            self.append_log_signal.emit([f"[Cảnh báo kiểm tra] {detail}"])

    @staticmethod
    def remover_process(queue, video_path, output_path, options, temp_output_path=None, parent_pid=None):
        """
        Thực thi xóa phụ đề trong tiến trình con với tệp tạm biệt lập, xác minh đầu ra trước khi ghi đè nguyên tử.
        """
        import sys
        sr = None
        exit_code = 0
        base_no_ext, ext = os.path.splitext(output_path)
        if not temp_output_path:
            temp_output_path = f"{base_no_ext}.tmp_{os.getpid()}{ext or '.mp4'}"
        watchdog_stop = None
        if parent_pid and int(parent_pid) != os.getpid():
            watchdog_stop = _start_parent_watchdog(int(parent_pid), temp_output_path=temp_output_path)
        try:
            from src.core.main import GUISubtitleRemover, verify_media_output
            from src.core.interface.worker_interface import ProcessCallback

            class RemoteCallback(ProcessCallback):
                def log_message(self, *args):
                    SubtitleRemoverRemoteCall.remote_call_append_log(queue, list(args))
                def update_progress(self, progress: int, is_finished: bool, frame_no: int = 0):
                    SubtitleRemoverRemoteCall.remote_call_update_progress(queue, progress, is_finished, frame_no)
                def on_error(self, err: Exception):
                    SubtitleRemoverRemoteCall.remote_call_catch_error(queue, err)
                def manage_process(self, pid: int):
                    SubtitleRemoverRemoteCall.remote_call_manage_process(queue, pid)
                def update_preview(self, *args):
                    SubtitleRemoverRemoteCall.remote_call_update_preview_with_comp(queue, list(args))

            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            from src.core.config import config
            orig_dilation = getattr(config.maskDilation, 'value', 8)
            orig_feather = getattr(config.maskFeather, 'value', 4)
            orig_mode = getattr(config.inpaintMode, 'value', None)

            max_retries = 0
            active_options = dict(options)
            try:
                for attempt in range(max_retries + 1):
                    if attempt > 0:
                        cur_temp_path = f"{base_no_ext}.tmp_{os.getpid()}_{attempt}{ext or '.mp4'}"
                    else:
                        cur_temp_path = temp_output_path

                    sr = GUISubtitleRemover(video_path, True, callback=RemoteCallback())
                    sr.video_out_path = cur_temp_path
                    for key, val in active_options.items():
                        setattr(sr, key, val)
                    if 'freehand_strokes' in active_options and not getattr(sr, 'strokes', None):
                        sr.strokes = active_options['freehand_strokes']

                    sr.run()

                    expected_frames = sr.expected_output_frames()
                    expected_fps = float(sr.fps) if not sr.is_picture else 0.0
                    require_audio = bool(getattr(sr, 'source_has_audio', False)) and not sr.is_picture
                    if not verify_media_output(
                        cur_temp_path,
                        is_picture=sr.is_picture,
                        expected_frames=expected_frames,
                        expected_fps=expected_fps,
                        require_audio=require_audio,
                    ):
                        raise RuntimeError(f"Tệp kết quả tạm không hợp lệ: {cur_temp_path}")

                    # Cổng kiểm soát chất lượng sau xuất: kiểm tra vết chữ còn sót
                    quality_res = verify_media_quality(
                        cur_temp_path,
                        getattr(sr, 'sub_areas', []),
                        tracking_trajectory=getattr(sr, 'tracking_trajectory', None),
                        subtitle_intervals=getattr(sr, 'subtitle_intervals', None),
                        fps=getattr(sr, 'fps', None),
                        fallback_used=bool(getattr(sr, 'vram_fallback_used', False)),
                        ab_sections=getattr(sr, 'ab_sections', None),
                    )
                    q_status = quality_res.get("status", "PASS")

                    # Nếu phát hiện chữ còn sót và vẫn còn lượt thử lại trong thang nâng cấp
                    if q_status == "FAIL" and attempt < max_retries:
                        from src.core.quality_gate import (
                            retry_config_patch_for_gate,
                            STATUS_REVIEW,
                            LADDER_INCREASE_DILATION,
                            LADDER_ALTERNATE_INPAINTER,
                        )
                        ladder_step = LADDER_INCREASE_DILATION if attempt == 0 else LADDER_ALTERNATE_INPAINTER
                        gate_eval = {
                            "status": STATUS_REVIEW,
                            "ladderStep": ladder_step,
                            "reasons": [{"metric": "residual_text", "ladder": ladder_step}],
                        }
                        patch = retry_config_patch_for_gate(gate_eval, config)
                        if "mask_dilate_px" in patch:
                            config.maskDilation.value = patch["mask_dilate_px"]
                            active_options["mask_dilate_px"] = patch["mask_dilate_px"]
                        if "mask_feather_px" in patch:
                            config.maskFeather.value = patch["mask_feather_px"]
                            active_options["mask_feather_px"] = patch["mask_feather_px"]
                        if "mode" in patch:
                            from src.core.config import InpaintMode
                            mode_val = str(patch["mode"]).lower()
                            if mode_val == "lama":
                                config.inpaintMode.value = InpaintMode.LAMA
                                active_options["inpaint_mode"] = InpaintMode.LAMA

                        # Tối ưu hóa thử lại: tái sử dụng bản đồ phụ đề đã dò từ lần trước để inpaint toàn diện, nhanh gấp 3 lần
                        cached_sub = getattr(sr, 'last_sub_list', None)
                        if cached_sub:
                            active_options["cached_sub_list"] = cached_sub

                        SubtitleRemoverRemoteCall.remote_call_append_log(
                            queue,
                            [f"[Tự động thử lại] Phát hiện chữ còn sót, đang áp dụng thang nâng cấp chất lượng để xử lý lại (lần thử {attempt + 1}/{max_retries})..."]
                        )
                        if os.path.exists(cur_temp_path):
                            try:
                                os.remove(cur_temp_path)
                            except Exception:
                                pass
                        continue

                    # Hoàn tất xử lý hoặc đã đạt số lần thử tối đa
                    os.replace(cur_temp_path, output_path)
                    run_status = getattr(sr, 'run_status', 'success')
                    detail = ""
                    if run_status == "partial" and isinstance(getattr(sr, 'tracking_report', None), dict):
                        detail = sr.tracking_report.get("warning_message", "")

                    if q_status in ("FAIL", "WARNING", "UNVERIFIED") or not quality_res.get("passed", True):
                        run_status = "partial"
                        msg = quality_res.get("message", "")
                        detail = f"{detail}. {msg}".strip(". ") if detail else msg

                    SubtitleRemoverRemoteCall.remote_call_report_result(queue, run_status, output_path, detail)
                    break
            finally:
                if hasattr(config, 'maskDilation'):
                    config.maskDilation.value = orig_dilation
                if hasattr(config, 'maskFeather'):
                    config.maskFeather.value = orig_feather
                if hasattr(config, 'inpaintMode') and orig_mode is not None:
                    config.inpaintMode.value = orig_mode
        except Exception as e:
            exit_code = 1
            traceback.print_exc()
            if temp_output_path and os.path.exists(temp_output_path):
                try:
                    os.remove(temp_output_path)
                except Exception:
                    pass
            SubtitleRemoverRemoteCall.remote_call_report_result(queue, "failed", "", str(e))
            SubtitleRemoverRemoteCall.remote_call_catch_error(queue, e)
        finally:
            if watchdog_stop is not None:
                watchdog_stop.set()
            if sr:
                sr.isFinished = True
                sr.vsf_running = False
            SubtitleRemoverRemoteCall.remote_call_finish(queue)
        if exit_code != 0:
            sys.exit(exit_code)
            

    def run_subtitle_remover_process(self, video_path, output_path, options):
        """
        Sử dụng đa tiến trình để xóa phụ đề với tệp đầu ra tạm biệt lập.
        """
        import gc
        if hasattr(self, '_frame_cache') and hasattr(self, '_cache_lock'):
            with self._cache_lock:
                self._frame_cache.clear()
        self._preview_original_frame = None
        self._preview_inpainted_frame = None
        # Giải phóng bộ máy OCR đệm trên tiến trình giao diện trước khi khởi chạy tiến trình xử lý AI riêng
        self._cached_rapid_engine = None
        self._cached_paddle_engine = None
        self._cached_paddle_sig = None
        gc.collect()

        base_no_ext, ext = os.path.splitext(output_path)
        temp_output_path = f"{base_no_ext}.tmp_{os.getpid()}_{int(time.time() * 1000)}{ext or '.mp4'}"
        self._current_temp_output_path = temp_output_path

        subtitle_remover_remote_caller = SubtitleRemoverRemoteCall()
        subtitle_remover_remote_caller.register_update_progress_callback(self.progress_signal.emit)
        subtitle_remover_remote_caller.register_log_callback(self.append_log_signal.emit)
        subtitle_remover_remote_caller.register_update_preview_with_comp_callback(self.update_preview_with_comp_signal.emit)
        subtitle_remover_remote_caller.register_error_callback(self.task_error_signal.emit)
        if hasattr(subtitle_remover_remote_caller, 'register_result_callback'):
            subtitle_remover_remote_caller.register_result_callback(self._on_process_result)
        process = multiprocessing.Process(
            target=HomeInterface.remover_process,
            args=(subtitle_remover_remote_caller.queue, video_path, output_path, options, temp_output_path, os.getpid())
        )
        try:
            if self._stop_event.is_set():
                return process
            process.start()
            ProcessManager.instance().add_process(process)
            self.running_process = process
            process.join()
            print(f"Process exited with code {process.exitcode}")
        finally:
            if temp_output_path and os.path.exists(temp_output_path):
                try:
                    os.remove(temp_output_path)
                except Exception:
                    pass
            self._current_temp_output_path = None
            subtitle_remover_remote_caller.stop()
        return process

    @Slot()
    def processing_finished(self):
        pending_tasks = self.task_list_component.get_pending_tasks()
        if pending_tasks:
            return
        self.se = None
        self._toggle_buttons(True)
        self.video_slider.setValue(1)
        self.current_processing_task_index = -1

    def update_progress(self, progress_total, isFinished, frame_no=0):
        try:
            total_frames = int(self.frame_count) if getattr(self, 'frame_count', None) else 0
            if frame_no > 0 and total_frames > 0:
                pos = min(total_frames, max(1, frame_no))
                if pos != self.video_slider.value():
                    self.video_slider.blockSignals(True)
                    self.video_slider.setValue(pos)
                    self.video_slider.blockSignals(False)
                    self.video_display_component.update_time_display()

            fps_val = 0.0
            eta_str = ""
            if hasattr(self, 'start_time') and self.start_time > 0 and total_frames > 0:
                elapsed = time.time() - self.start_time
                current_frame = int(progress_total / 100 * total_frames)
                if elapsed > 1.0 and current_frame > 0:
                    fps_val = current_frame / elapsed
                    remaining_frames = max(0, total_frames - current_frame)
                    if fps_val > 0:
                        eta_seconds = int(remaining_frames / fps_val)
                        m, s = divmod(eta_seconds, 60)
                        h, m = divmod(m, 60)
                        eta_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

            if hasattr(self, 'task_progress_bar'):
                self.task_progress_bar.setValue(max(0, min(100, int(progress_total))))
            if hasattr(self, 'status_metrics_label'):
                metrics_text = f"{progress_total}%"
                if fps_val > 0 and eta_str:
                    metrics_text = f"{progress_total}% · {fps_val:.1f} khung/giây · Còn lại {eta_str}"
                self.status_metrics_label.setText(metrics_text)

            if self.current_processing_task_index >= 0:
                progress_item = self.task_list_component.table.item(self.current_processing_task_index, 1)
                if progress_item:
                    progress_item.setText(f"{progress_total}%")
                if self.current_processing_task_index < len(self.task_list_component.tasks):
                    self.task_list_component.tasks[self.current_processing_task_index].progress = progress_total

            if isFinished:
                self.processing_finished()
        except Exception as e:
            print(f"Lỗi khi cập nhật tiến độ: {str(e)}")

    @Slot(list)
    def append_log(self, log):
        self.append_output(*log)

    def append_output(self, *args):
        """Thêm văn bản vào vùng hiển thị đầu ra và tự động cuộn theo tiến trình
        Args:
            *args: Nội dung cần hiển thị, các tham số sẽ được nối bằng dấu cách
        """
        text = ' '.join(str(arg) for arg in args).rstrip()
        timestamp = datetime.now().strftime('%H:%M:%S')
        escaped = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        if any(k in text for k in ['Lỗi', 'Thất bại', 'lỗi', 'thất bại', 'Error', 'Failed', 'error', 'failed', '错误', '失败']):
            color = '#e74c3c'
        elif any(k in text for k in ['Thành công', 'Hoàn thành', 'thành công', 'hoàn thành', 'Success', 'Finished', 'success', 'finished', '成功', '完成']):
            color = '#27ae60'
        elif any(k in text for k in ['Cảnh báo', 'cảnh báo', 'Lưu ý', 'Warning', 'warning', '警告']):
            color = '#f39c12'
        else:
            color = '#2980b9'
        html = f'<span style="color:#888;">[{timestamp}]</span> <span style="color:{color};">{escaped}</span>'
        self.output_text.append(html)
        if hasattr(self, 'status_summary_label') and self.status_summary_label:
            summary_text = text if len(text) <= 160 else f"{text[:157]}..."
            self.status_summary_label.setText(summary_text)
            self.status_summary_label.setToolTip(text)
            set_tone(self.status_summary_label,
                     {'#e74c3c': "error", '#27ae60': "success", '#f39c12': "warning"}.get(color, "normal"))
        try:
            print(*args)
        except Exception:
            pass
        if self.auto_scroll:
            scrollbar = self.output_text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _toggle_log_panel(self, checked: bool):
        """Mở rộng hoặc thu gọn vùng nhật ký chi tiết."""
        is_open = bool(checked)
        if hasattr(self, 'log_panel') and self.log_panel:
            self.log_panel.setVisible(is_open)
        if hasattr(self, 'btn_toggle_log') and self.btn_toggle_log:
            self.btn_toggle_log.setText("Thu gọn nhật ký" if is_open else "Xem nhật ký")

    def _copy_log_to_clipboard(self):
        """Sao chép toàn bộ nội dung nhật ký vào bộ nhớ tạm."""
        content = self.output_text.toPlainText().strip() if hasattr(self, 'output_text') else ""
        if not content:
            InfoBar.warning(
                title="Nhật ký trống",
                content="Hiện chưa có nội dung nhật ký nào để sao chép.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=2500,
            )
            return
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(content)
        InfoBar.success(
            title="Đã sao chép",
            content="Đã sao chép toàn bộ nhật ký hoạt động vào bộ nhớ tạm.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=2500,
        )

    def _clear_log_output(self):
        """Xóa sạch nội dung nhật ký hiện tại."""
        if hasattr(self, 'output_text') and self.output_text:
            self.output_text.clear()
        if hasattr(self, 'status_summary_label') and self.status_summary_label:
            self.status_summary_label.setText("Đã xóa nhật ký hoạt động")
            set_tone(self.status_summary_label)

    def _open_last_output_location(self):
        """Mở thư mục chứa tệp kết quả vừa xử lý xong."""
        target = getattr(self, 'last_output_path', None)
        if target and os.path.exists(target) and hasattr(self, 'task_list_component'):
            self.task_list_component.open_file_location(target)
        else:
            InfoBar.warning(
                title="Chưa có tệp kết quả",
                content="Tệp video kết quả không tồn tại hoặc chưa được tạo.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3000,
            )

    @Slot(str, str, str)
    def _on_task_finished_notify(self, level: str, output_path: str, detail: str):
        """Cập nhật nút mở tệp kết quả và hiển thị thông báo nổi an toàn trên luồng giao diện chính."""
        if output_path:
            self.last_output_path = output_path
        has_valid_out = bool(output_path and os.path.exists(output_path))
        if hasattr(self, 'btn_open_last_output') and self.btn_open_last_output:
            self.btn_open_last_output.setEnabled(has_valid_out)

        if level == "warning":
            InfoBar.warning(
                title="Hoàn thành kèm cảnh báo",
                content=detail or "Đã xuất video nhưng cần kiểm tra lại chất lượng xóa phụ đề.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )
        else:
            InfoBar.success(
                title="Hoàn thành xóa phụ đề",
                content=detail or "Đã hoàn tất xử lý và lưu video kết quả.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=4000,
            )

    @Slot(list)
    def update_preview_with_comp(self, args):
        """Cập nhật khung hình xem trước kết quả trong khi xử lý video."""
        if not args or len(args) < 2 or args[1] is None:
            return
        frame_comp = args[1]
        if len(args) >= 3 and args[2] > 0 and hasattr(self, 'frame_count') and self.frame_count:
            current_frame = min(self.frame_count, max(1, args[2]))
            self.video_slider.blockSignals(True)
            self.video_slider.setValue(current_frame)
            self.video_slider.blockSignals(False)

        # Hiển thị trực tiếp frame kết quả đã xóa sub (giữ nguyên tỷ lệ video gốc)
        resized_frame = self._img_resize(frame_comp)
        self.video_display_component.update_video_display(resized_frame, draw_selection=False)
        self.video_display_component.set_dragger_enabled(False)
        self.video_display_component.update_time_display()

    def _on_mask_preview_pressed(self):
        """Giữ nút preview để xem ảnh Gốc"""
        if hasattr(self, '_preview_original_frame') and self._preview_original_frame is not None:
            resized_orig = self._img_resize(self._preview_original_frame)
            self.video_display_component.update_video_display(resized_orig, draw_selection=True)

    def _on_mask_preview_released(self):
        """Nhả nút preview để xem ảnh Đã Xóa AI"""
        if hasattr(self, '_preview_inpainted_frame') and self._preview_inpainted_frame is not None:
            resized_inpaint = self._img_resize(self._preview_inpainted_frame)
            self.video_display_component.update_video_display(resized_inpaint, draw_selection=False)

    @Slot(str)
    def _on_srt_exported(self, expected_srt: str):
        if hasattr(self, 'setting_interface') and hasattr(self.setting_interface, 'jump_to_translate_card'):
            self.setting_interface.jump_to_translate_card.button.setEnabled(True)

    @Slot(object)
    def on_task_error(self, e):
        self.append_output(tr['SubtitleExtractorGUI']['ErrorDuringProcessing'].format(str(e)))
        if self.current_processing_task_index >= 0:
            self.task_list_component.update_task_status(self.current_processing_task_index, TaskStatus.FAILED)
        InfoBar.error(
            title="Lỗi xử lý video",
            content=str(e),
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )

    def _release_clip(self):
        if getattr(self, "_preload_cancel", None) is not None:
            self._preload_cancel.set()
        self._clip_revision += 1
        self._auto_detect_request_id += 1
        self._pending_seek_value = None
        with self._video_cap_lock:
            if self.video_cap is not None:
                self.video_cap.release()
                self.video_cap = None
        with self._cache_lock:
            self._frame_cache.clear()

    def load_video(self, video_path):
        self._release_clip()
        self.video_path = video_path
        self.current_video_path = video_path
        self.current_frame_no = 0
        self._preview_original_frame = None
        self._preview_inpainted_frame = None
        # EN: Images use a separate loading path
        # VI: Ảnh tĩnh dùng cách nạp riêng
        if is_image_file(video_path):
            return self.load_as_picture(video_path)
        with self._video_cap_lock:
            self.video_cap = cv2.VideoCapture(get_readable_path(self.video_path))
            if not self.video_cap.isOpened():
                self.video_cap = None
                return self.load_as_picture(video_path)
            ret, frame = self.video_cap.read()
            if not ret:
                self.video_cap.release()
                self.video_cap = None
                return self.load_as_picture(video_path)
            self.frame_count = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.frame_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.fps = self.video_cap.get(cv2.CAP_PROP_FPS)

        if hasattr(self, '_frame_cache'):
            with self._cache_lock:
                self._frame_cache.clear()
                if frame is not None:
                    self._frame_cache[1] = frame.copy()

        self.update_preview(frame)
        self.video_slider.setMaximum(self.frame_count)
        self.video_slider.setValue(1)
        self.video_display_component.fps = self.fps
        self.video_display_component.set_video_path(video_path)
        self.video_display_component.update_time_display()
        is_proc = getattr(self, '_is_processing', False)
        is_auto = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
        self.video_display_component.set_controls_enabled(not is_proc)
        self.video_display_component.set_dragger_enabled(not is_proc and not is_auto)
        if not is_proc:
            self._unlock_inpaint_mode()

        if not is_proc:
            self._start_bg_frame_preload(video_path)
        return True

    def _start_bg_frame_preload(self, video_path):
        if getattr(self, '_preload_cancel', None) is not None:
            self._preload_cancel.set()

        self._preload_cancel = threading.Event()
        cancel_evt = self._preload_cancel

        def _worker():
            cap = None
            try:
                cap = cv2.VideoCapture(get_readable_path(video_path))
                if not cap.isOpened():
                    return
                fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                step = max(5, fc // 150) if fc > 750 else 5
                curr = 1
                while not cancel_evt.is_set() and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if curr % step == 0 or curr == 1:
                        if hasattr(self, '_frame_cache'):
                            with self._cache_lock:
                                if cancel_evt.is_set() or len(self._frame_cache) >= 180:
                                    break
                                if curr not in self._frame_cache:
                                    self._frame_cache[curr] = frame
                    curr += 1
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()

        t = threading.Thread(target=_worker, daemon=True)
        self._preload_thread = t
        t.start()

    def load_as_picture(self, path):
        if not is_image_file(path):
            return False
        if getattr(self, '_preload_cancel', None) is not None:
            self._preload_cancel.set()
        if hasattr(self, '_frame_cache'):
            with self._cache_lock:
                self._frame_cache.clear()
        self.video_path = path
        self.current_video_path = path
        self.video_cap = None
        frame = read_image(get_readable_path(path))
        if frame is None:
            return False
        self.frame_count = 1
        self.frame_height = frame.shape[0]
        self.frame_width = frame.shape[1]
        self.fps = 1
        self.video_display_component.set_video_path(None)
        self.update_preview(frame)
        self.video_slider.setMaximum(self.frame_count)
        self.video_slider.setValue(1)
        self.video_display_component.update_time_display()
        is_proc = getattr(self, '_is_processing', False)
        self.video_display_component.set_controls_enabled(not is_proc)
        self.video_display_component.set_dragger_enabled(not is_proc)
        self._lock_inpaint_mode_to_lama()
        self._update_manual_tools_state()
        return True

    def _lock_inpaint_mode_to_lama(self):
        """Chế độ ảnh: khóa inpaint mode về LAMA"""
        if self._saved_inpaint_mode is None:
            self._saved_inpaint_mode = config.inpaintMode.value
        config.set(config.inpaintMode, InpaintMode.LAMA)
        self.setting_interface.set_inpaint_mode_enabled(False)

    def _unlock_inpaint_mode(self):
        """Chế độ video: khôi phục inpaint mode ban đầu của người dùng"""
        if self._saved_inpaint_mode is not None:
            config.set(config.inpaintMode, self._saved_inpaint_mode)
            self._saved_inpaint_mode = None
        self.setting_interface.set_inpaint_mode_enabled(True)
        is_proc = getattr(self, '_is_processing', False)
        is_auto = bool(getattr(config, 'movingSubtitleTracking', None) and config.movingSubtitleTracking.value)
        self.video_display_component.set_dragger_enabled(not is_proc and not is_auto)
        return True

    def add_area_button_clicked(self):
        get_current_task_index = self.task_list_component.get_current_task_index()
        if get_current_task_index == -1:
            InfoBar.warning(
                title=tr['TaskList']['Warning'],
                content=tr['SubtitleExtractorGUI']['PleaseSelectTask'],
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return
        
        # Thêm một vùng chọn mặc định
        self.video_display_component.add_default_selection()
        # Lưu các vùng chọn mới nhất vào nhiệm vụ
        selections = self.video_display_component.selection_rects
        self.task_list_component.update_task_option(get_current_task_index, TaskOptions.SUB_AREAS, selections)

    def open_adv_setting_clicked(self):
        """Chuyển trực tiếp sang tab Cài Đặt Nâng Cao"""
        parent_window = self.window()
        if hasattr(parent_window, 'advancedSettingInterface'):
            parent_window.switchTo(parent_window.advancedSettingInterface)

    def tighten_area_button_clicked(self):
        """Tự động phân tích đường viền chữ bên trong khung chọn và co hẹp ôm khít nét chữ"""
        if not hasattr(self, 'current_frame') or self.current_frame is None:
            InfoBar.warning(
                title=tr['TaskList']['Warning'],
                content=tr['SubtitleExtractorGUI']['OpenVideoFirst'],
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return

        # Lấy tọa độ điểm ảnh gốc trên video từ tọa độ xem trước
        video_selections = self.video_display_component.preview_coordinates_to_video_coordinates(
            self.video_display_component.selection_rects
        )
        if not video_selections:
            InfoBar.warning(
                title=tr['TaskList']['Warning'],
                content=tr['SubtitleExtractorGUI']['PleaseSelectSubtitleArea'],
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return

        frame_h, frame_w = self.current_frame.shape[:2]
        tightened_video_selections = []

        for rect in video_selections:
            y1, y2, x1, x2 = rect

            if y2 - y1 < 5 or x2 - x1 < 5:
                tightened_video_selections.append(rect)
                continue

            crop = self.current_frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            
            # Sử dụng Canny edge detection để bắt cạnh chữ
            edges = cv2.Canny(gray, 50, 150)
            
            # Khử nhiễu biên (tránh việc background bị cắt ở viền tạo thành cạnh)
            edges[0:2, :] = 0
            edges[-2:, :] = 0
            edges[:, 0:2] = 0
            edges[:, -2:] = 0

            # Sử dụng hình thái học để nối liền các nét đứt của chữ
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

            pts = np.argwhere(closed > 0)
            if len(pts) > 10:
                y_min_c, x_min_c = pts.min(axis=0)
                y_max_c, x_max_c = pts.max(axis=0)

                pad = 1 # Chỉnh pad = 1 để ôm khít tuyệt đối
                ny1 = max(0, y1 + y_min_c - pad)
                ny2 = min(frame_h, y1 + y_max_c + pad)
                nx1 = max(0, x1 + x_min_c - pad)
                nx2 = min(frame_w, x1 + x_max_c + pad)

                tightened_video_selections.append((ny1, ny2, nx1, nx2))
            else:
                tightened_video_selections.append(rect)

        # Chuyển tọa độ absolute pixels vừa tighten về lại tỷ lệ widget preview (0..1) để vẽ
        new_widget_selections = self.video_display_component.video_coordinates_to_preview_coordinates(tightened_video_selections)
        
        self.video_display_component.set_selection_rects(new_widget_selections)
        self.video_display_component.update_preview_with_rect()
        
        self.sub_areas = tightened_video_selections

        # Lưu thống nhất theo chuẩn tỷ lệ preview (0..1) vào TaskOptions.SUB_AREAS
        get_current_task_index = self.task_list_component.get_current_task_index()
        if get_current_task_index >= 0:
            self.task_list_component.update_task_option(get_current_task_index, TaskOptions.SUB_AREAS, new_widget_selections)

        InfoBar.success(
            title="Thành công",
            content="Đã tự động co hẹp và ôm khít 100% nét chữ!",
            position=InfoBarPosition.TOP, parent=self,
            duration=3000
        )

    def mask_preview_button_clicked(self):
        """Xử lý sự kiện xem trước kết quả xóa bằng thuật toán đã chọn"""
        if not hasattr(self, 'current_frame') or self.current_frame is None:
            InfoBar.warning(
                title="Chưa mở video",
                content="Vui lòng tải tệp video hoặc hình ảnh trước khi thực hiện xem trước.",
                position=InfoBarPosition.TOP, parent=self,
                duration=3000
            )
            return

        # 1. Lấy tọa độ khoanh vùng hình chữ nhật và nét vẽ tự do
        selections = self.video_display_component.preview_coordinates_to_video_coordinates(
            self.video_display_component.selection_rects
        )
        strokes = getattr(self.video_display_component, 'freehand_strokes', [])
        
        if (not selections or len(selections) == 0) and (not strokes or len(strokes) == 0):
            InfoBar.warning(
                title="Chưa khoanh vùng xóa",
                content="Vui lòng khoanh vùng chữ cần xóa hoặc dùng cọ vẽ trước khi bấm Xem Trước.",
                position=InfoBarPosition.TOP, parent=self,
                duration=3500
            )
            return

        if not hasattr(self, 'current_video_path') or not self.current_video_path:
            self.current_video_path = getattr(self, 'video_path', None)
        if not hasattr(self, 'current_frame_no') or self.current_frame_no is None:
            self.current_frame_no = (self.video_display_component.video_slider.value() - 1) if hasattr(self, 'video_display_component') and hasattr(self.video_display_component, 'video_slider') else 0

        # Sao chép khung hình hiện tại trước khi xử lý và lưu bản gốc để giữ chuột so sánh
        preview_frame = self.current_frame.copy()
        self._preview_original_frame = preview_frame.copy()

        # Chuyển đổi từ format UI (ymin, ymax, xmin, xmax) sang format mask (xmin, xmax, ymin, ymax)
        mask_coords = [(xmin, xmax, ymin, ymax) for (ymin, ymax, xmin, xmax) in selections]

        detect_mode = config.subtitleDetectMode.value
        detect_mode_val = detect_mode.value if hasattr(detect_mode, 'value') else str(detect_mode)
        none_val = SubtitleDetectMode.NONE.value if hasattr(SubtitleDetectMode.NONE, 'value') else str(SubtitleDetectMode.NONE)

        mask_type = getattr(config, 'maskType', None)
        mask_type_val = mask_type.value if hasattr(mask_type, 'value') else (str(mask_type) if mask_type else 'stroke')
        dilation = config.maskDilation.value
        feather = config.maskFeather.value
        protected_areas = []
        if hasattr(self, 'video_display_component') and hasattr(self.video_display_component, 'get_protected_rects'):
            raw_prot = self.video_display_component.get_protected_rects()
            if raw_prot:
                protected_areas = self.video_display_component.preview_coordinates_to_video_coordinates(raw_prot)
        mask_size = (self.frame_height, self.frame_width)
        inpaint_mode = config.inpaintMode.value
        sharpen_enabled = config.sharpenInpaintedArea.value
        video_src = self.current_video_path or getattr(self, 'video_path', None) or ""

        self._preview_request_id += 1
        req_id = self._preview_request_id

        mode_label_map = {
            "STTN_AUTO": "STTN xóa thông minh",
            "STTN_DET": "STTN nhận diện chữ",
            "SMART_AUTO": "Tự động thông minh",
            "LAMA": "LaMa",
            "PROPAINTER": "ProPainter",
            "OPENCV": "OpenCV",
        }
        mode_disp = mode_label_map.get(getattr(inpaint_mode, 'name', ''), str(inpaint_mode.name))
        self.append_output(f"Đang xem trước kết quả xóa bằng mô hình {mode_disp}...")
        self.mask_preview_button.setEnabled(False)
        self.mask_preview_button.setText("Đang xử lý...")

        def _run_inpaint():
            import time as _time
            _t0 = _time.time()
            inpainted_frame = None
            combined_mask = None
            try:
                eff_coords = list(mask_coords)
                if detect_mode_val != none_val and selections:
                    from src.core.tools.subtitle_detect import SubtitleDetect
                    sub_detector = SubtitleDetect(video_src, sub_areas=selections)
                    if mask_type_val == 'polygon':
                        detected_boxes = sub_detector.detect_polygons(preview_frame)
                    else:
                        detected_boxes = sub_detector.detect_subtitle(preview_frame)
                    if detected_boxes:
                        eff_coords = detected_boxes
                    elif not strokes or len(strokes) == 0:
                        self._preview_result_frame = None
                        self._preview_error_info = ("NO_SUBTITLE_DETECTED", None)
                        self.mask_preview_result_signal.emit(False, req_id)
                        return
                    else:
                        eff_coords = []

                from src.core.tools.inpaint_tools import create_combined_mask
                combined_mask = create_combined_mask(
                    mask_size,
                    coords_list=eff_coords,
                    strokes_list=strokes,
                    dilation=dilation,
                    feather_pixels=feather,
                    frame=preview_frame,
                    mask_type=mask_type_val,
                    protected_areas=protected_areas,
                )

                import torch
                from src.ai_engines.inpaint.lama_inpaint import LamaInpaint
                from src.ai_engines.inpaint.opencv_inpaint import OpenCVInpaint
                from src.core.tools.model_config import ModelConfig
                from src.core.main import ModelCacheManager
                from src.core.tools.hardware_accelerator import HardwareAccelerator
                
                model_config = ModelConfig()
                device = HardwareAccelerator.instance().device
                self.append_log_signal.emit([f"Thiết bị xử lý: {device} ({_time.time()-_t0:.1f}s)"])

                # --- Tự động thu nhỏ và chuẩn hóa kích thước frame (bội số của 16) để tiết kiệm VRAM và tránh lỗi mô hình AI ---
                MAX_PREVIEW_DIM = 1080  # Giới hạn chiều lớn nhất cho preview
                work_frame = preview_frame
                work_mask = combined_mask
                orig_h, orig_w = preview_frame.shape[:2]
                
                # Xác định kích thước mục tiêu
                if max(orig_h, orig_w) > MAX_PREVIEW_DIM:
                    scale_factor = MAX_PREVIEW_DIM / max(orig_h, orig_w)
                    new_w = int(orig_w * scale_factor)
                    new_h = int(orig_h * scale_factor)
                else:
                    new_w = orig_w
                    new_h = orig_h
                
                # Ép buộc kích thước chiều dài và rộng phải chia hết cho 16
                new_w = max(16, (new_w // 16) * 16)
                new_h = max(16, (new_h // 16) * 16)
                
                if new_w != orig_w or new_h != orig_h:
                    work_frame = cv2.resize(preview_frame, (new_w, new_h))
                    if work_mask.ndim == 3:
                        work_mask = cv2.resize(combined_mask, (new_w, new_h))
                    else:
                        work_mask = cv2.resize(combined_mask, (new_w, new_h))
                    self.append_log_signal.emit([f"Chuẩn hóa kích thước khung hình từ {orig_w}×{orig_h} → {new_w}×{new_h} để tương thích mô hình trí tuệ nhân tạo"])

                def _get_temporal_frames():
                    video_src = getattr(self, 'current_video_path', getattr(self, 'video_path', None))
                    current_idx = getattr(self, 'current_frame_no', 0)
                    if video_src:
                        raw_frames = _load_adjacent_video_frames(video_src, current_idx, count=5)
                        if len(raw_frames) == 5:
                            if new_w != orig_w or new_h != orig_h:
                                return [cv2.resize(f, (new_w, new_h)) for f in raw_frames]
                            return raw_frames
                    return [work_frame.copy() for _ in range(5)]

                def _do_inpaint(dev):
                    """Thực hiện inpaint trên thiết bị chỉ định, trả về frame đã xử lý"""
                    # Removed unused nonlocal
                    result = None
                    
                    if inpaint_mode == InpaintMode.OPENCV:
                        # OpenCV inpaint yêu cầu mặt nạ nhị phân 8-bit đơn kênh (uint8)
                        mask_uint8 = work_mask
                        if mask_uint8.dtype != np.uint8:
                            mask_uint8 = (mask_uint8 * 255).astype(np.uint8) if mask_uint8.max() <= 1.0 else mask_uint8.astype(np.uint8)
                        if mask_uint8.ndim == 3:
                            mask_uint8 = mask_uint8[:, :, 0]
                        inpainter = OpenCVInpaint()
                        result = inpainter.inpaint(work_frame, mask_uint8)
                    elif inpaint_mode == InpaintMode.LAMA:
                        self.append_log_signal.emit([f"Đang nạp mô hình LAMA trên {dev}..."])
                        def load_lama():
                            model_path = os.path.join(model_config.LAMA_MODEL_DIR, 'big-lama.pt')
                            return LamaInpaint(dev, model_path)
                        lama_model = ModelCacheManager.get_model(f"lama_{dev}", load_lama)
                        self.append_log_signal.emit([f"Mô hình LAMA sẵn sàng ({_time.time()-_t0:.1f}s). Đang xóa phụ đề..."])
                        result = lama_model.inpaint(work_frame, work_mask)
                    elif inpaint_mode == InpaintMode.STTN_DET:
                        from src.ai_engines.inpaint.sttn_det_inpaint import STTNDetInpaint
                        self.append_log_signal.emit([f"Đang nạp mô hình STTN_DET trên {dev}..."])
                        def load_sttn_det():
                            return STTNDetInpaint(dev, model_config.STTN_DET_MODEL_PATH)
                        sttn_model = ModelCacheManager.get_model(f"sttn_det_{dev}", load_sttn_det)
                        self.append_log_signal.emit([f"Mô hình STTN_DET sẵn sàng ({_time.time()-_t0:.1f}s). Đang xóa phụ đề trên 5 khung hình..."])
                        frames = _get_temporal_frames()
                        results = sttn_model(frames, work_mask)
                        result = results[2]
                    elif inpaint_mode == InpaintMode.STTN_AUTO:
                        from src.ai_engines.inpaint.sttn_auto_inpaint import STTNInpaint
                        self.append_log_signal.emit([f"Đang nạp mô hình STTN_AUTO trên {dev}..."])
                        def load_sttn_auto():
                            return STTNInpaint(dev, model_config.STTN_AUTO_MODEL_PATH)
                        sttn_model = ModelCacheManager.get_model(f"sttn_auto_{dev}", load_sttn_auto)
                        self.append_log_signal.emit([f"Mô hình STTN_AUTO sẵn sàng ({_time.time()-_t0:.1f}s). Đang xóa phụ đề trên 5 khung hình..."])
                        frames = _get_temporal_frames()
                        results = sttn_model(work_mask, input_frames=frames)
                        result = results[2]
                    elif inpaint_mode == InpaintMode.PROPAINTER:
                        from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint
                        self.append_log_signal.emit([f"Đang nạp mô hình ProPainter trên {dev}..."])
                        use_fp16 = dev != torch.device("cpu") if (hasattr(torch, "device") and hasattr(torch, "cuda") and torch.cuda.is_available()) else False
                        def load_propainter():
                            return PropainterInpaint(dev, model_config.PROPAINTER_MODEL_DIR, use_fp16=use_fp16)
                        propainter_model = ModelCacheManager.get_model(f"propainter_{dev}", load_propainter)
                        self.append_log_signal.emit([f"Mô hình ProPainter sẵn sàng ({_time.time()-_t0:.1f}s). Đang xóa phụ đề trên 5 khung hình..."])
                        frames = _get_temporal_frames()
                        results = propainter_model.inpaint(frames, work_mask)
                        result = results[2]
                    elif inpaint_mode == InpaintMode.SMART_AUTO:
                        from src.ai_engines.inpaint.smart_router import analyze_segment, select_optimal_inpaint_mode
                        frames = _get_temporal_frames()
                        profile = analyze_segment(frames, work_mask, is_picture=(len(frames) <= 1))
                        chosen_key, reason_vi = select_optimal_inpaint_mode(profile)
                        self.append_log_signal.emit([f"[Tự động thông minh] {reason_vi}"])
                        if chosen_key == "propainter":
                            from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint
                            use_fp16 = dev != torch.device("cpu") if (hasattr(torch, "device") and hasattr(torch, "cuda") and torch.cuda.is_available()) else False
                            propainter_model = ModelCacheManager.get_model(
                                f"propainter_{dev}",
                                lambda: PropainterInpaint(dev, model_config.PROPAINTER_MODEL_DIR, use_fp16=use_fp16),
                            )
                            result = propainter_model.inpaint(frames, work_mask)[2]
                        elif chosen_key == "sttn_det":
                            from src.ai_engines.inpaint.sttn_det_inpaint import STTNDetInpaint
                            sttn_model = ModelCacheManager.get_model(
                                f"sttn_det_{dev}",
                                lambda: STTNDetInpaint(dev, model_config.STTN_DET_MODEL_PATH),
                            )
                            result = sttn_model(frames, work_mask)[2]
                        else:
                            model_path = os.path.join(model_config.LAMA_MODEL_DIR, 'big-lama.pt')
                            lama_model = ModelCacheManager.get_model(f"lama_{dev}", lambda: LamaInpaint(dev, model_path))
                            result = lama_model.inpaint(work_frame, work_mask)
                    else:
                        self.append_log_signal.emit(["Mô hình không xác định, dùng LAMA làm mặc định..."])
                        def load_lama_fb():
                            model_path = os.path.join(model_config.LAMA_MODEL_DIR, 'big-lama.pt')
                            return LamaInpaint(dev, model_path)
                        lama_model = ModelCacheManager.get_model(f"lama_{dev}", load_lama_fb)
                        result = lama_model.inpaint(work_frame, work_mask)
                    return result

                # Thử GPU trước, nếu OOM thì fallback sang CPU
                try:
                    inpainted_frame = _do_inpaint(device)
                except torch.cuda.OutOfMemoryError:
                    self.append_log_signal.emit(["GPU hết VRAM! Đang giải phóng bộ nhớ và chuyển sang CPU..."])
                    torch.cuda.empty_cache()
                    cpu_device = torch.device("cpu")
                    inpainted_frame = _do_inpaint(cpu_device)

                # --- Phóng to kết quả về kích thước gốc nếu kích thước đã thay đổi ---
                if inpainted_frame is not None and (inpainted_frame.shape[1] != orig_w or inpainted_frame.shape[0] != orig_h):
                    inpainted_frame = cv2.resize(inpainted_frame, (orig_w, orig_h))
                    
                # Áp dụng bộ lọc tái tạo vân bề mặt thích ứng cục bộ đồng nhất với tiến trình xuất video
                if sharpen_enabled and inpainted_frame is not None:
                    from src.core.main import GUISubtitleRemover
                    inpainted_frame = GUISubtitleRemover.apply_sharpening_to_inpainted_frame(
                        None, preview_frame, inpainted_frame, combined_mask
                    )

                if protected_areas and inpainted_frame is not None:
                    h_pf, w_pf = inpainted_frame.shape[:2]
                    for pa in protected_areas:
                        py1, py2, px1, px2 = max(0, int(pa[0])), min(h_pf, int(pa[1])), max(0, int(pa[2])), min(w_pf, int(pa[3]))
                        if py1 < py2 and px1 < px2:
                            inpainted_frame[py1:py2, px1:px2] = preview_frame[py1:py2, px1:px2]

                clean_rep = self._evaluate_preview_cleanliness(
                    preview_frame, inpainted_frame, combined_mask
                )
                self._preview_clean_report = clean_rep
                self.append_log_signal.emit([f"Xem trước hoàn tất trong {_time.time()-_t0:.1f} giây!"])
                if not hasattr(self, '_preview_results') or not isinstance(self._preview_results, dict):
                    self._preview_results = {}
                self._preview_results[req_id] = (inpainted_frame, None, clean_rep)
                if len(self._preview_results) > 4:
                    oldest_k = sorted(self._preview_results.keys())[0]
                    self._preview_results.pop(oldest_k, None)
                self._preview_result_frame = inpainted_frame
                self._preview_error_info = None
                self.mask_preview_result_signal.emit(True, req_id)

            except Exception as e:
                traceback.print_exc()
                self.append_log_signal.emit([f"Lỗi khi xem trước: {e}"])
                if not hasattr(self, '_preview_results') or not isinstance(self._preview_results, dict):
                    self._preview_results = {}
                self._preview_results[req_id] = (preview_frame, (e, combined_mask), None)
                self._preview_result_frame = preview_frame
                self._preview_error_info = (e, combined_mask)
                self.mask_preview_result_signal.emit(False, req_id)

        threading.Thread(target=_run_inpaint, daemon=True).start()

    @Slot(object, object)
    def _on_mask_preview_result(self, success, req_id):
        """Nhận kết quả xem trước từ luồng nền và cập nhật trình phát kèm chế độ so sánh chia đôi."""
        try:
            self.mask_preview_button.setEnabled(not getattr(self, '_is_processing', False))
            self.mask_preview_button.setText(tr['Setting'].get('MaskPreview', 'Xem trước kết quả'))

            if isinstance(req_id, int) and req_id != getattr(self, '_preview_request_id', req_id):
                return

            res_map = getattr(self, '_preview_results', None)
            if isinstance(res_map, dict) and req_id in res_map:
                result_frame, error_info, clean_rep = res_map.pop(req_id)
                if clean_rep is not None:
                    self._preview_clean_report = clean_rep
            else:
                result_frame = getattr(self, '_preview_result_frame', None)
                error_info = getattr(self, '_preview_error_info', None)

            if error_info and error_info[0] == "NO_SUBTITLE_DETECTED":
                InfoBar.warning(
                    title="Không phát hiện chữ phụ đề",
                    content="Không tìm thấy chữ phụ đề trong vùng khoanh tại khung hình này. Bạn có thể điều chỉnh vùng chọn hoặc chuyển sang chế độ không quét chữ.",
                    position=InfoBarPosition.TOP,
                    parent=self,
                    duration=4000
                )
                return

            if result_frame is None:
                self.append_output(tr['SubtitleExtractorGUI']['PreviewResultError'])
                return

            self.append_output(tr['SubtitleExtractorGUI']['UpdatingDisplayLog'].format(result_frame.shape))

            if error_info is None:
                inpainted_draw = result_frame.copy()
                self._preview_inpainted_frame = inpainted_draw.copy()

                resized_preview = self._img_resize(inpainted_draw)
                if getattr(self, '_preview_original_frame', None) is not None:
                    resized_orig = self._img_resize(self._preview_original_frame)
                    self.video_display_component.set_comparison_frames(resized_orig, resized_preview)
                    if hasattr(self, 'btn_compare_preview'):
                        self.btn_compare_preview.setEnabled(True)
                        self.btn_compare_preview.setChecked(True)
                else:
                    self.video_display_component.update_video_display(resized_preview, draw_selection=False)

                self.video_display_component.video_display.repaint()
                self.append_output(tr['SubtitleExtractorGUI']['PreviewSuccessLog'])

                clean_report = getattr(self, '_preview_clean_report', None)
                info_msg = "Kéo thanh chia đôi trên khung hình để so sánh Trước và Sau. Bấm nút 'Chạy' để xuất toàn bộ tệp kết quả."
                if isinstance(clean_report, dict):
                    clean_pct = clean_report.get("clean_pct")
                    suggestion = clean_report.get("suggestion", "")
                    if clean_pct is not None:
                        info_msg = f"Độ sạch ước tính đạt {clean_pct}%. {suggestion}"

                InfoBar.success(
                    title="Xem trước kết quả hoàn tất",
                    content=info_msg,
                    duration=6000,
                    position=InfoBarPosition.TOP, parent=self
                )
            else:
                e, combined_mask = error_info
                self.append_output(tr['SubtitleExtractorGUI']['PreviewFailedLog'].format(e))
                fallback_frame = result_frame.copy()
                if combined_mask is not None:
                    red_overlay = np.zeros_like(result_frame)
                    red_overlay[:, :] = [0, 0, 255]
                    mask_bool = combined_mask > 0
                    if np.any(mask_bool):
                        fallback_frame[mask_bool] = cv2.addWeighted(result_frame, 0.4, red_overlay, 0.6, 0)[mask_bool]
                resized_preview = self._img_resize(fallback_frame)
                self.video_display_component.update_video_display(resized_preview, draw_selection=False)
                self.video_display_component.video_display.repaint()
                InfoBar.warning(
                    title=tr['Setting']['MaskPreview'],
                    content=tr['SubtitleExtractorGUI']['PreviewFallbackContent'],
                    duration=3500,
                    position=InfoBarPosition.TOP, parent=self
                )
        except Exception as ex:
            traceback.print_exc()
            self.append_output(tr['SubtitleExtractorGUI']['PreviewError'].format(ex))
            self.mask_preview_button.setEnabled(True)
            self.mask_preview_button.setText(tr['Setting'].get('MaskPreview', 'Xem trước kết quả'))

    def pause_resume_button_clicked(self):
        # Đổi trạng thái tạm dừng hàng đợi
        self.is_queue_paused = not self.is_queue_paused
        
        # Cập nhật nhãn và icon của nút tương ứng
        if self.is_queue_paused:
            self.pause_resume_button.setText(tr['Setting'].get('ResumeQueue', "Tiếp tục hàng đợi"))
            self.pause_resume_button.setIcon(FluentIcon.PLAY)
            self.append_output(tr['SubtitleExtractorGUI']['QueuePausedLog'])
            InfoBar.warning(
                title=tr['SubtitleExtractorGUI']['PauseQueueTitle'],
                content=tr['SubtitleExtractorGUI']['PauseQueueContent'],
                duration=3500,
                position=InfoBarPosition.TOP, parent=self
            )
        else:
            self.pause_resume_button.setText(tr['Setting'].get('PauseQueue', "Tạm dừng hàng đợi"))
            self.pause_resume_button.setIcon(FluentIcon.PAUSE)
            self.append_output(tr['SubtitleExtractorGUI']['QueueResumedLog'])
            InfoBar.success(
                title=tr['SubtitleExtractorGUI']['ResumeQueueTitle'],
                content=tr['SubtitleExtractorGUI']['ResumeQueueContent'],
                duration=3000,
                position=InfoBarPosition.TOP, parent=self
            )

    def open_file(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            tr['SubtitleExtractorGUI']['Open'],
            "",
            "Tệp video và hình ảnh (*.mp4 *.flv *.wmv *.avi *.mkv *.mov *.jpg *.jpeg *.png *.bmp *.webp *.tiff);;Tệp video (*.mp4 *.flv *.wmv *.avi *.mkv *.mov);;Tệp hình ảnh (*.jpg *.jpeg *.png *.bmp *.webp *.tiff);;Tất cả tệp (*.*)"
        )
        if files:
            valid_files = [f for f in files if is_video_file(f) or is_image_file(f)]
            if valid_files:
                self._add_and_select_media_files(valid_files)
            else:
                InfoBar.error(
                    title="Định dạng không hỗ trợ",
                    content=tr['SubtitleExtractorGUI']['OpenVideoFailed'].format(os.path.basename(files[0])),
                    position=InfoBarPosition.TOP,
                    parent=self,
                    duration=3500,
                )

    def closeEvent(self, event):
        """Giải phóng luồng nền, tín hiệu và cấu hình khi đóng cửa sổ."""
        try:
            self._stop_event.set()
            if getattr(self, '_preload_cancel', None) is not None:
                self._preload_cancel.set()
            if self._saved_inpaint_mode is not None:
                config.set(config.inpaintMode, self._saved_inpaint_mode)
                self._saved_inpaint_mode = None
            ProcessManager.instance().terminate_all()
            if self._worker_thread and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=5)
            for sig, slot in (
                (self.progress_signal, self.update_progress),
                (self.append_log_signal, self.append_log),
                (self.update_preview_with_comp_signal, self.update_preview_with_comp),
                (self.task_error_signal, self.on_task_error),
                (self.toggle_buttons_signal, self._toggle_buttons),
                (self.task_progress_signal, self.task_list_component.update_task_progress),
                (self.task_finished_notify_signal, self._on_task_finished_notify),
                (self.mask_preview_result_signal, self._on_mask_preview_result),
                (self.async_seek_signal, self._apply_seek_frame),
                (self.auto_detect_result_signal, self._apply_auto_detected_rects),
                (self.track_motion_finished_signal, self._on_track_motion_finished),
                (self.video_display_component.video_slider.valueChanged, self.slider_changed),
                (self.video_display_component.ab_sections_changed, self.ab_sections_changed),
                (self.video_display_component.selections_changed, self.selections_changed),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            with self._video_cap_lock:
                if self.video_cap:
                    self.video_cap.release()
                    self.video_cap = None
        except Exception as e:
            print(f"Lỗi khi đóng cửa sổ: {e}")
        super().closeEvent(event)

    def retranslateUi(self):
        """Cập nhật giao diện của HomeInterface khi đổi ngôn ngữ nóng."""
        self.file_button.setText(tr['SubtitleExtractorGUI'].get('AddMedia', tr['SubtitleExtractorGUI']['Open']))
        self.add_area_button.setText(tr['Setting']['AddArea'])
        self.add_area_button.setToolTip(tr['Setting']['AddAreaTooltip'])
        self.mask_preview_button.setText(tr['Setting']['MaskPreview'])
        self.mask_preview_button.setToolTip(tr['Setting']['MaskPreviewTooltip'])
        self.run_button.setText(tr['SubtitleExtractorGUI']['Run'])
        self.stop_button.setText(tr['SubtitleExtractorGUI']['Stop'])
        if self.is_queue_paused:
            self.pause_resume_button.setText(tr['Setting'].get('ResumeQueue', "Tiếp tục hàng đợi"))
        else:
            self.pause_resume_button.setText(tr['Setting'].get('PauseQueue', "Tạm dừng hàng đợi"))
        if hasattr(self, 'btn_toggle_log'):
            self.btn_toggle_log.setText("Thu gọn nhật ký" if self.btn_toggle_log.isChecked() else "Xem nhật ký")
        if hasattr(self, 'btn_open_last_output'):
            self.btn_open_last_output.setText("Mở kết quả")
        if hasattr(self, 'btn_compare_preview'):
            self.btn_compare_preview.setText("So sánh")
        if hasattr(self, 'btn_save_config'):
            self.btn_save_config.setText("Lưu cài đặt")
        self.setting_interface.retranslateUi()
        self.task_list_component.retranslateUi()
        self.video_display_component.retranslateUi()

    def open_downloaded_video(self, filepath):
        self._session_checked = True
        if filepath and os.path.exists(filepath):
            self._add_and_select_media_files([filepath])
