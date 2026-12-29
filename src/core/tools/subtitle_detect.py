# EN: Finds where and when text appears in a video.
# VI: Tìm vị trí và thời điểm chữ xuất hiện trong video.
import importlib.util
import sys
import logging
logging.getLogger("RapidOCR").setLevel(logging.ERROR)
from functools import cached_property

import cv2
import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from .model_config import ModelConfig
from .hardware_accelerator import HardwareAccelerator
from .common_tools import get_readable_path
from .ocr import get_coordinates
from src.core.config import config, tr
from src.video_ops.scenedetect import scene_detect
from src.video_ops.scenedetect.detectors import ContentDetector
from src.core.tools.inpaint_tools import is_frame_number_in_ab_sections
from src.core.tools.constant import SubtitleDetectMode


def expand_search_roi(area, frame_w, frame_h, scale_w=0.35, scale_h=0.60, min_pad_x=24, min_pad_y=16):
    """Mở rộng vùng tìm kiếm chữ có lề đệm và kẹp biên an toàn trong khung hình."""
    ymin, ymax, xmin, xmax = map(int, area)
    roi_w = max(1, xmax - xmin)
    roi_h = max(1, ymax - ymin)
    pad_x = max(int(min_pad_x), int(round(roi_w * scale_w)))
    pad_y = max(int(min_pad_y), int(round(roi_h * scale_h)))
    return (
        max(0, ymin - pad_y),
        min(int(frame_h), ymax + pad_y),
        max(0, xmin - pad_x),
        min(int(frame_w), xmax + pad_x),
    )


def overlaps_selected_region(box, roi, min_ratio=0.15):
    """Kiểm tra hộp chữ có tâm nằm trong vùng chọn hoặc tỷ lệ diện tích giao nhau lớn hơn hoặc bằng min_ratio."""
    x1, x2, y1, y2 = box[:4]
    ry1, ry2, rx1, rx2 = roi[:4]
    inter_w = max(0, min(x2, rx2) - max(x1, rx1))
    inter_h = max(0, min(y2, ry2) - max(y1, ry1))
    box_area = max(1, (x2 - x1) * (y2 - y1))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    center_inside = (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)
    overlap_ratio = (inter_w * inter_h) / float(box_area)
    return center_inside or (overlap_ratio >= min_ratio)


class _RecognizedPolygons:
    """Use recognition scores and script filtering only when requested."""

    def __init__(self):
        from src.core.dynamic_text import read_ocr
        self.read = read_ocr()

    def predict(self, frame):
        return [{"dt_polys": quad.tolist()} for _, quad in self.read(frame)]


class _RapidPolygons:
    """Dùng RapidOCR với cùng kiểu kết quả của PaddleX khi máy không có PaddleOCR."""

    def __init__(self):
        from src.ai_engines.text_reader import ListReader
        self.engine = ListReader(recognize=False)

    def predict(self, frame):
        lines, _ = self.engine(frame)
        return [{"dt_polys": line[0]} for line in lines or []]


# EN: Produces a map from frame number to text boxes, then groups neighbouring frames that
# share the same text.
# VI: Tạo bảng ánh xạ từ số khung hình đến các hộp chữ, rồi gộp các khung liền nhau có cùng
# dòng chữ.
class SubtitleDetect:
    """
    EN: Detects text boxes in video frames.
    VI: Tìm các hộp chữ trong khung hình video.
    """

    # EN: Frames between two OCR readings, set from the frame rate in _init_sample_step
    # VI: Khoảng cách giữa hai lần OCR, tính theo tốc độ khung hình trong _init_sample_step
    SAMPLE_STEP = 3

    def __init__(self, video_path, sub_areas=None):
        self.video_path = video_path
        self.sub_areas = [] if sub_areas is None else sub_areas
        self._init_sample_step()

    def _init_sample_step(self):
        """Thiết lập bước nhảy lấy mẫu OCR dựa theo chế độ config.ocrMode và FPS của video."""
        cap = cv2.VideoCapture(get_readable_path(self.video_path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        finally:
            cap.release()
        ocr_mode = getattr(config, 'ocrMode', None)
        mode_val = ocr_mode.value if hasattr(ocr_mode, 'value') else (str(ocr_mode) if ocr_mode else "auto")
        if mode_val == "precise":
            self.SAMPLE_STEP = 1
        elif mode_val == "fast":
            if fps >= 60:
                self.SAMPLE_STEP = 8
            elif fps >= 30:
                self.SAMPLE_STEP = 6
            else:
                self.SAMPLE_STEP = 4
        else:
            # Mặc định chế độ cân bằng ("auto") để không bỏ sót phụ đề ngắn
            if fps >= 60:
                self.SAMPLE_STEP = 4
            elif fps >= 30:
                self.SAMPLE_STEP = 3
            else:
                self.SAMPLE_STEP = 2

    @cached_property
    def text_detector(self):
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        
        if mode_val != SubtitleDetectMode.NONE.value and (
                config.ocrLanguage.value != "auto" or config.ocrFilter.value != "balanced"):
            return _RecognizedPolygons()
        if mode_val == SubtitleDetectMode.RAPID_OCR.value:
            return _RapidPolygons()
        elif importlib.util.find_spec("paddleocr") is None:
            # Bản cài đặt không kèm PaddleOCR để giảm dung lượng.
            return _RapidPolygons()
        elif mode_val == SubtitleDetectMode.PADDLE_OCR.value:
            # PaddleOCR cổ điển: dùng build_paddleocr không truyền model dir
            from src.ai_engines.paddle_compat import build_paddleocr
            paddle_engine = build_paddleocr(
                lang="ch",
                device="gpu" if config.hardwareAcceleration.value else "cpu",
            )
            
            class PaddleOCRWrapper:
                def __init__(self, engine):
                    self.engine = engine
                def predict(self, frame):
                    """Chạy PaddleOCR cổ điển và trả về danh sách {'dt_polys': box}"""
                    from src.ai_engines.paddle_compat import extract_paddle_boxes
                    boxes = extract_paddle_boxes(self.engine, frame, threshold=0.3)
                    result = []
                    for (x1, y1, x2, y2) in boxes:
                        poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        result.append({'dt_polys': poly})
                    return result

            return PaddleOCRWrapper(paddle_engine)
        else:
            # PaddleX (PP-OCRv5 Mobile hoặc Server) - chỉ nạp bộ phát hiện vùng chữ để tiết kiệm RAM/VRAM
            from src.ai_engines.paddle_compat import (
                build_paddle_text_detector,
                extract_paddle_det_polygons,
                extract_paddle_det_polygons_batch,
            )
            model_config = ModelConfig()

            paddle_engine = build_paddle_text_detector(
                device="gpu" if config.hardwareAcceleration.value else "cpu",
                model_dir=model_config.DET_MODEL_DIR,
                model_name=getattr(model_config, 'DET_MODEL_NAME', None) or None,
            )

            class PaddleXWrapper:
                def __init__(self, engine):
                    self.engine = engine
                def predict(self, frame):
                    """Chạy bộ phát hiện chữ và trả về danh sách {'dt_polys': poly}"""
                    polys = extract_paddle_det_polygons(self.engine, frame, threshold=0.3)
                    return [{'dt_polys': poly.tolist()} for poly in polys]
                def predict_batch(self, frames):
                    """Chạy phát hiện chữ theo lô khung hình."""
                    batch_polys = extract_paddle_det_polygons_batch(self.engine, frames, threshold=0.3, batch_size=16)
                    return [[{'dt_polys': poly.tolist()} for poly in polys] for polys in batch_polys]

            return PaddleXWrapper(paddle_engine)

    @staticmethod
    def _release_ocr_memory():
        """Thu gom rác và giải phóng bộ nhớ đệm GPU khi phát hiện thiếu bộ nhớ."""
        import gc
        gc.collect()
        try:
            # Cache cleanup must not initialize an unused OCR runtime.
            paddle = sys.modules.get('paddle')
            if hasattr(paddle, 'device') and hasattr(paddle.device, 'cuda'):
                paddle.device.cuda.empty_cache()
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _get_polygons_from_ocr(self, img):
        """Trích xuất danh sách đa giác nguyên bản (N, 2) từ RapidOCR hoặc PaddleOCR."""
        polygons = []
        try:
            results = self.text_detector.predict(img)
            for res in results:
                dt_polys = res.get('dt_polys') if isinstance(res, dict) else getattr(res, 'dt_polys', None)
                if dt_polys is None or len(dt_polys) == 0:
                    continue
                poly_list = dt_polys.tolist() if hasattr(dt_polys, 'tolist') else dt_polys
                if poly_list and isinstance(poly_list[0][0], (int, float)):
                    poly_list = [poly_list]
                for p in poly_list:
                    pts = np.asarray(p, dtype=np.int32)
                    if pts.ndim == 2 and pts.shape[0] >= 3:
                        polygons.append(pts)
        except Exception as e:
            if config.ocrLanguage.value != "auto" or config.ocrFilter.value != "balanced":
                # Never bypass an explicit language or confidence filter on a failed scan.
                raise
            err_lower = str(e).lower()
            if isinstance(e, MemoryError) or "unable to allocate" in err_lower or "out of memory" in err_lower:
                self._release_ocr_memory()
                if not isinstance(self.text_detector, _RapidPolygons):
                    # Bộ đọc dự phòng tự chọn GPU hoặc CPU, nên không bỏ sót chữ của khung này.
                    from src.ai_engines.text_reader import ListReader
                    if getattr(self, "_spare_reader", None) is None:
                        self._spare_reader = ListReader(recognize=False)
                    lines, _ = self._spare_reader(img)
                    return [np.asarray(line[0], dtype=np.int32) for line in lines or []]
            print(f"[Phát hiện chữ] Lỗi trích xuất đa giác: {e}")
        return polygons

    @staticmethod
    def _plan_ocr_rois(sub_areas, frame_w: int, frame_h: int):
        """Lập kế hoạch vùng cắt OCR: tách riêng các vùng xa nhau để tránh phóng đại khung cắt và mất chi tiết chữ nhỏ."""
        if not sub_areas:
            return [((0, frame_h, 0, frame_w), (0, frame_h, 0, frame_w))]
        if len(sub_areas) == 1:
            a = sub_areas[0]
            return [(expand_search_roi(a, frame_w=frame_w, frame_h=frame_h), a)]

        expanded_pairs = [
            (expand_search_roi(a, frame_w=frame_w, frame_h=frame_h), a)
            for a in sub_areas
        ]
        merged = list(expanded_pairs)
        changed = True
        while changed and len(merged) > 1:
            changed = False
            next_merged = []
            used = [False] * len(merged)
            for i in range(len(merged)):
                if used[i]:
                    continue
                ey1, ey2, ex1, ex2 = merged[i][0]
                oy1, oy2, ox1, ox2 = merged[i][1]
                for j in range(i + 1, len(merged)):
                    if used[j]:
                        continue
                    jy1, jy2, jx1, jx2 = merged[j][0]
                    joy1, joy2, jox1, jox2 = merged[j][1]
                    if not (ex2 <= jx1 or jx2 <= ex1 or ey2 <= jy1 or jy2 <= ey1):
                        ey1, ey2 = min(ey1, jy1), max(ey2, jy2)
                        ex1, ex2 = min(ex1, jx1), max(ex2, jx2)
                        oy1, oy2 = min(oy1, joy1), max(oy2, joy2)
                        ox1, ox2 = min(ox1, jox1), max(ox2, jox2)
                        used[j] = True
                        changed = True
                used[i] = True
                next_merged.append(((ey1, ey2, ex1, ex2), (oy1, oy2, ox1, ox2)))
            merged = next_merged

        union_orig = (
            min(a[0] for a in sub_areas),
            max(a[1] for a in sub_areas),
            min(a[2] for a in sub_areas),
            max(a[3] for a in sub_areas),
        )
        union_exp = expand_search_roi(union_orig, frame_w=frame_w, frame_h=frame_h)
        union_area = max(1, (union_exp[1] - union_exp[0]) * (union_exp[3] - union_exp[2]))
        sum_roi_areas = sum(max(0, (e[1] - e[0]) * (e[3] - e[2])) for e, _ in merged)
        if len(merged) > 1 and sum_roi_areas < 0.55 * union_area:
            return merged
        return [(union_exp, union_orig)]

    def detect_polygons(self, img):
        """Nhận diện và trả về danh sách các đa giác (polygon) thực tế bám sát nét chữ."""
        sub_areas = self.sub_areas
        has_areas = sub_areas is not None and len(sub_areas) > 0
        h, w = img.shape[:2]

        shifted_polys = []
        if has_areas:
            roi_plan = self._plan_ocr_rois(sub_areas, frame_w=w, frame_h=h)
            for (ymin_crop, ymax_crop, xmin_crop, xmax_crop), _ in roi_plan:
                cropped_img = img[ymin_crop:ymax_crop, xmin_crop:xmax_crop]
                if cropped_img.size == 0:
                    continue
                try:
                    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY) if cropped_img.ndim == 3 else cropped_img
                    if gray.std() < 3.0:
                        continue
                except Exception:
                    pass
                raw_polygons = self._get_polygons_from_ocr(cropped_img)
                for poly in raw_polygons:
                    shifted = poly.copy()
                    shifted[:, 0] = np.clip(shifted[:, 0] + xmin_crop, 0, max(0, w - 1))
                    shifted[:, 1] = np.clip(shifted[:, 1] + ymin_crop, 0, max(0, h - 1))
                    shifted_polys.append(shifted)
        else:
            try:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                if gray.std() < 3.0:
                    return []
            except Exception:
                pass
            for poly in self._get_polygons_from_ocr(img):
                shifted = poly.copy()
                shifted[:, 0] = np.clip(shifted[:, 0], 0, max(0, w - 1))
                shifted[:, 1] = np.clip(shifted[:, 1], 0, max(0, h - 1))
                shifted_polys.append(shifted)

        if not has_areas:
            return shifted_polys

        filtered = []
        for poly in shifted_polys:
            bx1, by1 = int(np.min(poly[:, 0])), int(np.min(poly[:, 1]))
            bx2, by2 = int(np.max(poly[:, 0])), int(np.max(poly[:, 1]))
            box = (bx1, bx2, by1, by2)
            for area in sub_areas:
                if overlaps_selected_region(box, area, min_ratio=0.15):
                    filtered.append(poly)
                    break
        return filtered

    def _get_coordinates_from_paddle(self, img):
        """Run PaddleOCR/RapidOCR and return coordinates in (xmin,xmax,ymin,ymax) format."""
        
        # Every wrapper returns a list of {'dt_polys': box}
        results = self.text_detector.predict(img)
        coordinate_list = []
        for res in results:
            dt_polys = res.get('dt_polys') if isinstance(res, dict) else getattr(res, 'dt_polys', None)
            if dt_polys is None or len(dt_polys) == 0:
                continue
            poly_list = dt_polys.tolist() if hasattr(dt_polys, 'tolist') else dt_polys
            # Handle both single polygon (list of points) and list of polygons
            if poly_list and isinstance(poly_list[0][0], (int, float)):
                poly_list = [poly_list]
            coordinate_list.extend(get_coordinates(poly_list))
        return coordinate_list

    def _merge_close_boxes(self, boxes, x_thresh=50, y_thresh=15):
        """
        Gộp các bounding box nằm gần nhau (lặp đến hội tụ để không phụ thuộc thứ tự sắp xếp).
        boxes: danh sách (xmin, xmax, ymin, ymax)
        """
        if not boxes:
            return []

        cur = sorted(boxes, key=lambda b: (b[2], b[0]))
        changed = True
        while changed:
            changed = False
            merged = []
            for box in cur:
                xmin, xmax, ymin, ymax = box
                merged_with_existing = False
                for i, mbox in enumerate(merged):
                    m_xmin, m_xmax, m_ymin, m_ymax = mbox
                    y_overlap = max(0, min(ymax, m_ymax) - max(ymin, m_ymin))
                    min_h = max(1, min(ymax - ymin, m_ymax - m_ymin))
                    is_same_line = (y_overlap >= 0.4 * min_h) or (abs(ymin - m_ymin) <= y_thresh and abs(ymax - m_ymax) <= y_thresh)
                    if xmax < m_xmin:
                        x_distance = m_xmin - xmax
                    elif xmin > m_xmax:
                        x_distance = xmin - m_xmax
                    else:
                        x_distance = 0

                    line_h = max(12, min_h)
                    eff_x_thresh = min(x_thresh, max(16, int(round(line_h * 1.15))))
                    if is_same_line and x_distance <= eff_x_thresh:
                        merged[i] = (
                            min(xmin, m_xmin),
                            max(xmax, m_xmax),
                            min(ymin, m_ymin),
                            max(ymax, m_ymax),
                        )
                        merged_with_existing = True
                        changed = True
                        break
                if not merged_with_existing:
                    merged.append(box)
            cur = sorted(merged, key=lambda b: (b[2], b[0]))
        return cur

    def _detect_single_roi_boxes(self, img, target_area, crop_rect, h: int, w: int, has_areas: bool):
        ymin_crop, ymax_crop, xmin_crop, xmax_crop = crop_rect
        cropped_img = img[ymin_crop:ymax_crop, xmin_crop:xmax_crop] if has_areas else img
        if cropped_img.size == 0:
            return []
        try:
            if cropped_img.ndim == 3:
                gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = cropped_img
            if gray.std() < 3.0:
                return []
        except Exception:
            pass

        try:
            coordinate_list = self._get_coordinates_from_paddle(cropped_img)
        except Exception as e:
            if config.ocrLanguage.value != "auto" or config.ocrFilter.value != "balanced":
                # Never bypass an explicit language or confidence filter on a failed scan.
                raise
            err_lower = str(e).lower()
            if isinstance(e, MemoryError) or "unable to allocate" in err_lower or "out of memory" in err_lower:
                self._release_ocr_memory()
            print(f"[Phát hiện chữ] Bộ nhận diện chữ gặp lỗi: {e}")
            return []

        if has_areas and coordinate_list:
            crop_h, crop_w = cropped_img.shape[:2]
            touches_boundary = False
            for box in coordinate_list:
                xmin, xmax, ymin, ymax = box[:4]
                if xmax <= crop_w and ymax <= crop_h:
                    if (
                        (xmin <= 3 and xmin_crop > 0)
                        or (ymin <= 3 and ymin_crop > 0)
                        or (xmax >= crop_w - 3 and xmax_crop < w)
                        or (ymax >= crop_h - 3 and ymax_crop < h)
                    ):
                        touches_boundary = True
                        break
            if touches_boundary:
                ymin_retry, ymax_retry, xmin_retry, xmax_retry = expand_search_roi(
                    target_area,
                    frame_w=w,
                    frame_h=h,
                    scale_w=0.35 * 1.5,
                    scale_h=0.60 * 1.5,
                    min_pad_x=36,
                    min_pad_y=24,
                )
                if (ymin_retry, ymax_retry, xmin_retry, xmax_retry) != (ymin_crop, ymax_crop, xmin_crop, xmax_crop):
                    retry_crop = img[ymin_retry:ymax_retry, xmin_retry:xmax_retry]
                    if retry_crop.size > 0:
                        try:
                            retry_coords = self._get_coordinates_from_paddle(retry_crop)
                            if retry_coords:
                                coordinate_list = retry_coords
                                cropped_img = retry_crop
                                ymin_crop, ymax_crop, xmin_crop, xmax_crop = ymin_retry, ymax_retry, xmin_retry, xmax_retry
                        except Exception:
                            pass

        if has_areas and len(coordinate_list) > 0:
            crop_h, crop_w = cropped_img.shape[:2]
            shifted_list = []
            for box in coordinate_list:
                xmin, xmax, ymin, ymax = box[:4]
                c_xmin = max(0, min(crop_w, int(xmin)))
                c_xmax = max(0, min(crop_w, int(xmax)))
                c_ymin = max(0, min(crop_h, int(ymin)))
                c_ymax = max(0, min(crop_h, int(ymax)))
                if c_xmax > c_xmin and c_ymax > c_ymin:
                    shifted_list.append((c_xmin + xmin_crop, c_xmax + xmin_crop, c_ymin + ymin_crop, c_ymax + ymin_crop))
            coordinate_list = shifted_list
        return coordinate_list

    def detect_subtitle(self, img, return_polygons: bool = False):
        if return_polygons:
            return self.detect_polygons(img)
        sub_areas = self.sub_areas
        has_areas = sub_areas is not None and len(sub_areas) > 0
        h, w = img.shape[:2]

        if has_areas:
            roi_plan = self._plan_ocr_rois(sub_areas, frame_w=w, frame_h=h)
            coordinate_list = []
            for crop_rect, target_area in roi_plan:
                coordinate_list.extend(self._detect_single_roi_boxes(img, target_area, crop_rect, h, w, has_areas=True))
        else:
            coordinate_list = self._detect_single_roi_boxes(img, (0, h, 0, w), (0, h, 0, w), h, w, has_areas=False)

        if not coordinate_list:
            return []

        coordinate_list = self._merge_close_boxes(coordinate_list)
        temp_list = []
        if not has_areas:
            temp_list.extend(coordinate_list)
        elif len(sub_areas) == 1:
            target_roi = sub_areas[0]
            for box in coordinate_list:
                if overlaps_selected_region(box, target_roi, min_ratio=0.15):
                    temp_list.append(box)
        else:
            for box in coordinate_list:
                for area in sub_areas:
                    if overlaps_selected_region(box, area, min_ratio=0.15):
                        temp_list.append(box)
                        break
        return temp_list

    def detect_subtitle_batch(self, frames: list) -> list:
        """Phát hiện phụ đề theo lô khung hình để tận dụng GPU khi dùng PaddleX."""
        if not frames:
            return []
        if len(frames) == 1 or not hasattr(self.text_detector, 'predict_batch'):
            return [self.detect_subtitle(f) for f in frames]

        sub_areas = self.sub_areas
        has_areas = sub_areas is not None and len(sub_areas) > 0
        h, w = frames[0].shape[:2]
        if has_areas:
            roi_plan = self._plan_ocr_rois(sub_areas, frame_w=w, frame_h=h)
            if len(roi_plan) > 1:
                return [self.detect_subtitle(f) for f in frames]
            (ymin_crop, ymax_crop, xmin_crop, xmax_crop), _ = roi_plan[0]
            crops = [f[ymin_crop:ymax_crop, xmin_crop:xmax_crop] for f in frames]
            if not crops or crops[0].size == 0:
                return [[] for _ in frames]
            crop_h, crop_w = crops[0].shape[:2]
        else:
            ymin_crop, xmin_crop = 0, 0
            ymax_crop, xmax_crop = h, w
            crop_h, crop_w = h, w
            crops = frames

        try:
            raw_batch = self.text_detector.predict_batch(crops)
        except Exception:
            return [self.detect_subtitle(f) for f in frames]

        out_batch = []
        for idx, results in enumerate(raw_batch):
            coordinate_list = []
            for res in (results or []):
                dt_polys = res.get('dt_polys') if isinstance(res, dict) else getattr(res, 'dt_polys', None)
                if dt_polys is None or len(dt_polys) == 0:
                    continue
                poly_list = dt_polys.tolist() if hasattr(dt_polys, 'tolist') else dt_polys
                if poly_list and isinstance(poly_list[0][0], (int, float)):
                    poly_list = [poly_list]
                coordinate_list.extend(get_coordinates(poly_list))

            if has_areas and coordinate_list:
                touches_boundary = any(
                    xmax <= crop_w and ymax <= crop_h and (
                        (xmin <= 3 and xmin_crop > 0)
                        or (ymin <= 3 and ymin_crop > 0)
                        or (xmax >= crop_w - 3 and xmax_crop < w)
                        or (ymax >= crop_h - 3 and ymax_crop < h)
                    )
                    for (xmin, xmax, ymin, ymax) in coordinate_list
                )
                if touches_boundary:
                    out_batch.append(self.detect_subtitle(frames[idx]))
                    continue

            if has_areas and coordinate_list:
                shifted_list = []
                for xmin, xmax, ymin, ymax in coordinate_list:
                    c_xmin = max(0, min(crop_w, int(xmin)))
                    c_xmax = max(0, min(crop_w, int(xmax)))
                    c_ymin = max(0, min(crop_h, int(ymin)))
                    c_ymax = max(0, min(crop_h, int(ymax)))
                    if c_xmax > c_xmin and c_ymax > c_ymin:
                        shifted_list.append((c_xmin + xmin_crop, c_xmax + xmin_crop, c_ymin + ymin_crop, c_ymax + ymin_crop))
                coordinate_list = shifted_list

            coordinate_list = self._merge_close_boxes(coordinate_list)
            temp_list = []
            if not has_areas:
                temp_list.extend(coordinate_list)
            elif len(sub_areas) == 1:
                target_roi = sub_areas[0]
                for box in coordinate_list:
                    if overlaps_selected_region(box, target_roi, min_ratio=0.15):
                        temp_list.append(box)
            else:
                for box in coordinate_list:
                    for area in sub_areas:
                        if overlaps_selected_region(box, area, min_ratio=0.15):
                            temp_list.append(box)
                            break
            out_batch.append(temp_list)
        return out_batch

    def _extract_dedup_roi(self, frame: np.ndarray) -> np.ndarray:
        """Trích vùng ảnh xám thu nhỏ quanh khu vực chọn để so sánh trùng lặp nhanh."""
        h, w = frame.shape[:2]
        if self.sub_areas:
            roi_plan = self._plan_ocr_rois(self.sub_areas, frame_w=w, frame_h=h)
            if len(roi_plan) == 1:
                y1, y2, x1, x2 = roi_plan[0][1]
                y1, y2 = max(0, int(y1)), min(h, int(y2))
                x1, x2 = max(0, int(x1)), min(w, int(x2))
                crop = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else frame
            else:
                strips = []
                for _, (ay1, ay2, ax1, ax2) in roi_plan:
                    sy1, sy2 = max(0, int(ay1)), min(h, int(ay2))
                    sx1, sx2 = max(0, int(ax1)), min(w, int(ax2))
                    if sy2 > sy1 and sx2 > sx1:
                        part = frame[sy1:sy2, sx1:sx2]
                        g = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY) if part.ndim == 3 else part
                        if g.shape[1] != 320:
                            nh = max(1, int(round(g.shape[0] * (320.0 / float(g.shape[1])))))
                            g = cv2.resize(g, (320, nh), interpolation=cv2.INTER_AREA)
                        strips.append(g)
                if strips:
                    return np.vstack(strips)
                crop = frame
        else:
            crop = frame
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gh, gw = gray.shape[:2]
        if gw > 320:
            scale = 320.0 / float(gw)
            nh = max(1, int(round(gh * scale)))
            gray = cv2.resize(gray, (320, nh), interpolation=cv2.INTER_AREA)
        return gray

    def find_subtitle_frame_no(self, sub_remover=None):
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        if mode_val == SubtitleDetectMode.NONE.value:
            video_cap = cv2.VideoCapture(get_readable_path(self.video_path))
            frame_count = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_cap.release()
            
            coords = []
            for area in self.sub_areas:
                ymin, ymax, xmin, xmax = area
                coords.append((xmin, xmax, ymin, ymax))
                
            subtitle_frame_no_box_dict = {}
            for i in range(1, frame_count + 1):
                if not is_frame_number_in_ab_sections(i - 1, sub_remover.ab_sections if sub_remover else None):
                    continue
                subtitle_frame_no_box_dict[i] = coords
                
            if sub_remover:
                sub_remover.progress_total = 40
                sub_remover.notify_progress_listeners()
            return subtitle_frame_no_box_dict

        # Nạp bộ nhận diện trước khi mở video để lỗi nạp không giữ khóa tệp nguồn
        is_poly = getattr(config.maskType, 'value', '') == 'polygon'
        use_batch_ocr = (
            not is_poly
            and 'detect_subtitle' not in self.__dict__
            and type(self).detect_subtitle is SubtitleDetect.detect_subtitle
            and hasattr(self.text_detector, 'predict_batch')
        )
        video_cap = cv2.VideoCapture(get_readable_path(self.video_path))
        frame_count = video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
        tbar = tqdm(total=int(frame_count), unit='frame', position=0, file=sys.__stdout__, desc='Subtitle Finding')
        current_frame_no = 0
        # EN: Stage 1: OCR every sample_step frames, with a ring buffer to find the exact
        # boundaries
        # VI: Giai đoạn 1: chỉ OCR cách mỗi sample_step khung, kết hợp bộ đệm vòng để chốt
        # biên chính xác
        sampled_results = {}  # frame_no -> temp_list
        ocr_calls = 0
        last_reported_pct = -1
        ring_buffer = []  # Lưu tối đa SAMPLE_STEP khung gần nhất để chốt biên khi chuyển trạng thái
        last_sample_had_text = False
        last_sample_frame_no = None
        last_dedup_roi = None
        last_dedup_boxes = None
        consecutive_reuses = 0
        max_consecutive_reuses = 10

        def _detect_frame(frm):
            return self.detect_polygons(frm) if is_poly else self.detect_subtitle(frm)

        sampled_empty = set()
        last_sample_boxes = None
        pending_batch = []  # [(frame_no, frame, cur_roi, ring_snapshot)]
        batch_size = 12

        def _process_sampled_result(s_no, temp_list, s_ring, is_reused):
            nonlocal last_sample_had_text, last_sample_boxes, last_sample_frame_no, ocr_calls
            has_text_now = len(temp_list) > 0
            if has_text_now:
                sampled_results[s_no] = temp_list
            else:
                sampled_empty.add(s_no)

            if self.SAMPLE_STEP > 1 and s_ring:
                boxes_changed = (
                    has_text_now
                    and last_sample_had_text
                    and last_sample_boxes is not None
                    and (
                        len(temp_list) != len(last_sample_boxes)
                        or not all(
                            self.are_similar(b1, b2)
                            for b1, b2 in zip(temp_list, last_sample_boxes)
                        )
                    )
                )
                if has_text_now and not last_sample_had_text:
                    for buf_no, buf_frame in reversed(s_ring):
                        if last_sample_frame_no is not None and buf_no <= last_sample_frame_no:
                            break
                        buf_boxes = _detect_frame(buf_frame)
                        ocr_calls += 1
                        if buf_boxes:
                            sampled_results[buf_no] = buf_boxes
                        else:
                            sampled_empty.add(buf_no)
                            break
                elif (not has_text_now) and last_sample_had_text:
                    for buf_no, buf_frame in s_ring:
                        if last_sample_frame_no is not None and buf_no <= last_sample_frame_no:
                            continue
                        buf_boxes = _detect_frame(buf_frame)
                        ocr_calls += 1
                        if buf_boxes:
                            sampled_results[buf_no] = buf_boxes
                        else:
                            sampled_empty.add(buf_no)
                            break
                elif boxes_changed:
                    for buf_no, buf_frame in s_ring:
                        if last_sample_frame_no is not None and buf_no <= last_sample_frame_no:
                            continue
                        buf_boxes = _detect_frame(buf_frame)
                        ocr_calls += 1
                        if buf_boxes:
                            sampled_results[buf_no] = buf_boxes
                        else:
                            sampled_empty.add(buf_no)

            last_sample_had_text = has_text_now
            last_sample_boxes = list(temp_list) if has_text_now else None
            last_sample_frame_no = s_no
            if (not is_reused) and ocr_calls > 0 and ocr_calls % 500 == 0:
                self._release_ocr_memory()

        pending_reuses = 0

        def _flush_pending_batch():
            nonlocal ocr_calls, last_dedup_roi, last_dedup_boxes, consecutive_reuses, pending_reuses
            if not pending_batch:
                return
            gpu_frames = [item[1] for item in pending_batch if not item[4]]
            batch_results = self.detect_subtitle_batch(gpu_frames) if gpu_frames else []
            ocr_calls += len(gpu_frames)
            res_iter = iter(batch_results)
            for (b_no, _, b_roi, b_ring, b_is_dup) in pending_batch:
                if b_is_dup and last_dedup_boxes is not None:
                    b_res = list(last_dedup_boxes)
                    consecutive_reuses += 1
                    _process_sampled_result(b_no, b_res, b_ring, is_reused=True)
                else:
                    b_res = next(res_iter, [])
                    last_dedup_roi = b_roi
                    last_dedup_boxes = list(b_res)
                    consecutive_reuses = 0
                    _process_sampled_result(b_no, b_res, b_ring, is_reused=False)
            pending_batch.clear()
            pending_reuses = 0

        if sub_remover:
            sub_remover.append_output(tr['Main']['ProcessingStartFindingSubtitles'])
        while video_cap.isOpened():
            ret, frame = video_cap.read()
            if not ret:
                break
            current_frame_no += 1
            ab_sections = getattr(sub_remover, 'ab_sections', None) if sub_remover is not None else None
            if not is_frame_number_in_ab_sections(current_frame_no - 1, ab_sections):
                tbar.update(1)
                continue
            # EN: Run OCR on sampled frames only
            # VI: Chỉ chạy OCR trên các khung được lấy mẫu
            if (current_frame_no - 1) % self.SAMPLE_STEP == 0 or self.SAMPLE_STEP <= 1:
                cur_roi = self._extract_dedup_roi(frame)
                ref_roi = pending_batch[-1][2] if pending_batch else last_dedup_roi
                cur_reuse_cnt = pending_reuses if pending_batch else consecutive_reuses
                can_reuse_prev = (
                    ref_roi is not None
                    and (pending_batch or last_dedup_boxes is not None)
                    and cur_roi.shape == ref_roi.shape
                    and cur_reuse_cnt < max_consecutive_reuses
                )
                is_dup = False
                if can_reuse_prev:
                    diff = np.abs(cur_roi.astype(np.int16) - ref_roi.astype(np.int16))
                    if float(diff.mean()) < 1.2 and float((diff > 15).mean()) < 0.0015:
                        is_dup = True

                if use_batch_ocr:
                    if is_dup and not pending_batch:
                        temp_list = list(last_dedup_boxes)
                        consecutive_reuses += 1
                        _process_sampled_result(current_frame_no, temp_list, list(ring_buffer), is_reused=True)
                        ring_buffer.clear()
                    elif is_dup:
                        pending_reuses += 1
                        pending_batch.append((current_frame_no, None, cur_roi, list(ring_buffer), True))
                        ring_buffer.clear()
                    else:
                        pending_reuses = 0
                        pending_batch.append((current_frame_no, frame, cur_roi, list(ring_buffer), False))
                        ring_buffer.clear()
                        gpu_count = sum(1 for item in pending_batch if not item[4])
                        if gpu_count >= batch_size or len(pending_batch) >= batch_size * 2:
                            _flush_pending_batch()
                elif is_dup:
                    temp_list = list(last_dedup_boxes)
                    consecutive_reuses += 1
                    _process_sampled_result(current_frame_no, temp_list, list(ring_buffer), is_reused=True)
                    ring_buffer.clear()
                else:
                    temp_list = _detect_frame(frame)
                    ocr_calls += 1
                    last_dedup_roi = cur_roi
                    last_dedup_boxes = list(temp_list)
                    consecutive_reuses = 0
                    _process_sampled_result(current_frame_no, temp_list, list(ring_buffer), is_reused=False)
                    ring_buffer.clear()
            else:
                ring_buffer.append((current_frame_no, frame))
                if len(ring_buffer) > max(1, self.SAMPLE_STEP - 1):
                    ring_buffer.pop(0)
            tbar.update(1)
            if sub_remover:
                if hasattr(sub_remover, 'report_detect_progress'):
                    sub_remover.report_detect_progress(current_frame_no, frame_count)
                else:
                    sub_remover.current_frame_no = current_frame_no
                    pct = int((float(current_frame_no) / float(frame_count)) * 40) if (frame_count and frame_count > 0) else 0
                    if pct != last_reported_pct or (frame_count and current_frame_no >= int(frame_count)):
                        last_reported_pct = pct
                        sub_remover.progress_total = pct
                        sub_remover.notify_progress_listeners()
        _flush_pending_batch()
        if self.SAMPLE_STEP > 1 and ring_buffer:
            for tail_no, tail_frame in ring_buffer:
                tail_coords = _detect_frame(tail_frame)
                if tail_coords:
                    sampled_results[tail_no] = tail_coords
                else:
                    sampled_empty.add(tail_no)
        ring_buffer.clear()
        video_cap.release()
        sampled_results = self.filter_transient_noise(sampled_results, max_gap=max(4, self.SAMPLE_STEP * 2))
        subtitle_frame_no_box_dict = self._interpolate_sampled_results(
            sampled_results, sampled_empty, max_gap=self.SAMPLE_STEP * 2
        )
        subtitle_frame_no_box_dict = self.unify_regions(subtitle_frame_no_box_dict)
        subtitle_frame_no_box_dict = self._stabilize_box_sequences(subtitle_frame_no_box_dict)
        if sub_remover:
            sub_remover.append_output(tr['Main']['FinishedFindingSubtitles'])
        new_subtitle_frame_no_box_dict = dict()
        for key in subtitle_frame_no_box_dict.keys():
            if len(subtitle_frame_no_box_dict[key]) > 0:
                new_subtitle_frame_no_box_dict[key] = subtitle_frame_no_box_dict[key]
        return new_subtitle_frame_no_box_dict

    @staticmethod
    def split_range_by_scene(intervals, points):
        points.sort()
        result_intervals = []
        for start, end in intervals:
            current_points = [p for p in points if start <= p <= end]

            for p in current_points:
                if start < p:
                    result_intervals.append((start, p - 1))
                start = p
            result_intervals.append((start, end))
        return result_intervals

    @staticmethod
    def get_scene_div_frame_no(v_path):
        """
        EN: Return the frames where the scene changes.
        VI: Trả về các khung hình có chuyển cảnh.
        """
        scene_div_frame_no_list = []
        scene_list = scene_detect(v_path, ContentDetector())
        for scene in scene_list:
            start, end = scene
            if start.frame_num == 0:
                pass
            else:
                scene_div_frame_no_list.append(start.frame_num + 1)
        return scene_div_frame_no_list

    @staticmethod
    def _box_of(region):
        if isinstance(region, np.ndarray) and region.ndim == 2:
            return (int(np.min(region[:, 0])), int(np.max(region[:, 0])), int(np.min(region[:, 1])), int(np.max(region[:, 1])))
        if isinstance(region, (tuple, list)) and len(region) >= 4:
            return (int(region[0]), int(region[1]), int(region[2]), int(region[3]))
        return (0, 0, 0, 0)

    @classmethod
    def are_similar(cls, region1, region2):
        """Phán đoán hai vùng phụ đề (hộp hoặc đa giác) có tương đồng vị trí hay không."""
        b1 = cls._box_of(region1)
        b2 = cls._box_of(region2)
        tol_x = config.subtitleAreaPixelToleranceXPixel.value
        tol_y = config.subtitleAreaPixelToleranceYPixel.value
        return (
            abs(b1[0] - b2[0]) <= tol_x
            and abs(b1[1] - b2[1]) <= tol_x
            and abs(b1[2] - b2[2]) <= tol_y
            and abs(b1[3] - b2[3]) <= tol_y
        )

    @classmethod
    def _is_moving_neighbor(cls, region1, region2) -> bool:
        """Nhận diện phụ đề di chuyển/cuộn giữa hai khung lấy mẫu liên tiếp."""
        if cls.are_similar(region1, region2):
            return True
        b1 = cls._box_of(region1)
        b2 = cls._box_of(region2)
        w1 = max(1, b1[1] - b1[0])
        h1 = max(1, b1[3] - b1[2])
        w2 = max(1, b2[1] - b2[0])
        h2 = max(1, b2[3] - b2[2])
        inter_x = max(0, min(b1[1], b2[1]) - max(b1[0], b2[0]))
        inter_y = max(0, min(b1[3], b2[3]) - max(b1[2], b2[2]))
        inter = inter_x * inter_y
        union = w1 * h1 + w2 * h2 - inter
        if union > 0 and (inter / float(union)) > 0.10:
            return True
        max_h = max(h1, h2)
        min_h = min(h1, h2)
        if min_h < 0.6 * max_h:
            return False
        cx1 = 0.5 * (b1[0] + b1[1])
        cy1 = 0.5 * (b1[2] + b1[3])
        cx2 = 0.5 * (b2[0] + b2[1])
        cy2 = 0.5 * (b2[2] + b2[3])
        max_w = max(w1, w2)
        return (
            abs(cx1 - cx2) <= max(80.0, 0.6 * max_w)
            and abs(cy1 - cy2) <= max(45.0, 1.5 * max_h)
        )

    @classmethod
    def filter_transient_noise(cls, sampled_results: dict, max_gap: int = 4) -> dict:
        """Loại bỏ các khung nhiễu chữ nền giả xuất hiện đơn lẻ cô lập 1 khung hình."""
        if not sampled_results or len(sampled_results) < 6:
            return sampled_results
        keys = sorted(sampled_results.keys())
        cleaned = {}
        for idx, k in enumerate(keys):
            regions = sampled_results[k]
            if not regions:
                continue
            has_neighbor = False
            for j in range(idx - 1, -1, -1):
                nk = keys[j]
                if k - nk > max_gap:
                    break
                if any(cls._is_moving_neighbor(r, nr) for r in regions for nr in sampled_results[nk]):
                    has_neighbor = True
                    break
            if not has_neighbor:
                for j in range(idx + 1, len(keys)):
                    nk = keys[j]
                    if nk - k > max_gap:
                        break
                    if any(cls._is_moving_neighbor(r, nr) for r in regions for nr in sampled_results[nk]):
                        has_neighbor = True
                        break
            if has_neighbor:
                cleaned[k] = regions
        return cleaned

    @classmethod
    def _interpolate_sampled_results(cls, sampled_results: dict, sampled_empty: set, max_gap: int) -> dict:
        """Nội suy các khung chưa lấy mẫu; tự vá lỗi rớt 1 khung mẫu trống đơn lẻ kẹp giữa 2 khung giống hệt nhau."""
        subtitle_frame_no_box_dict = {}
        detected_nos = sorted(sampled_results.keys())
        for f, next_f in zip(detected_nos, detected_nos[1:]):
            subtitle_frame_no_box_dict[f] = sampled_results[f]
            boxes_start = sampled_results[f]
            boxes_end = sampled_results[next_f]
            empty_between = [ef for ef in range(f + 1, next_f) if ef in sampled_empty]
            boxes_similar = (
                len(boxes_start) == len(boxes_end)
                and len(boxes_start) > 0
                and all(cls.are_similar(b1, b2) for b1, b2 in zip(boxes_start, boxes_end))
            )
            can_bridge = (next_f - f <= max_gap) and (
                len(empty_between) == 0 or (len(empty_between) == 1 and boxes_similar)
            )
            if can_bridge:
                gap = next_f - f
                for fill_f in range(f + 1, next_f):
                    t = (fill_f - f) / gap
                    if len(boxes_start) == len(boxes_end):
                        interpolated = []
                        for bs, be in zip(boxes_start, boxes_end):
                            if isinstance(bs, np.ndarray) and isinstance(be, np.ndarray) and bs.shape == be.shape:
                                interp_poly = (bs.astype(np.float32) * (1.0 - t) + be.astype(np.float32) * t).round().astype(np.int32)
                                interpolated.append(interp_poly)
                            elif isinstance(bs, (tuple, list)) and isinstance(be, (tuple, list)) and len(bs) >= 4 and len(be) >= 4:
                                interp_box = tuple(int(round(bs[i] * (1 - t) + be[i] * t)) for i in range(4))
                                interpolated.append(interp_box)
                            else:
                                interpolated.append(bs if t < 0.5 else be)
                        subtitle_frame_no_box_dict[fill_f] = interpolated
                    else:
                        subtitle_frame_no_box_dict[fill_f] = list(boxes_start) if t < 0.5 else list(boxes_end)
        if detected_nos:
            subtitle_frame_no_box_dict[detected_nos[-1]] = sampled_results[detected_nos[-1]]
        return subtitle_frame_no_box_dict

    @classmethod
    def _stabilize_box_sequences(cls, frame_box_dict: dict, iou_thresh: float = 0.75) -> dict:
        """Làm phẳng biên hộp phụ đề theo cửa sổ 3 khung để chống co giật 5-10px làm lộ chớp mép chữ."""
        if not frame_box_dict or len(frame_box_dict) < 2:
            return frame_box_dict

        def _box_iou(b1, b2) -> float:
            ix1, ix2 = max(b1[0], b2[0]), min(b1[1], b2[1])
            iy1, iy2 = max(b1[2], b2[2]), min(b1[3], b2[3])
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = float((ix2 - ix1) * (iy2 - iy1))
            a1 = float(max(1, (b1[1] - b1[0]) * (b1[3] - b1[2])))
            a2 = float(max(1, (b2[1] - b2[0]) * (b2[3] - b2[2])))
            return inter / max(1.0, a1 + a2 - inter)

        out = {}
        keys = sorted(frame_box_dict.keys())
        for f_no in keys:
            regs = frame_box_dict[f_no]
            if not regs:
                out[f_no] = regs
                continue
            new_regs = []
            for r_idx, reg in enumerate(regs):
                if not (isinstance(reg, (tuple, list)) and len(reg) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in reg[:4])):
                    new_regs.append(reg)
                    continue
                x1, x2, y1, y2 = int(reg[0]), int(reg[1]), int(reg[2]), int(reg[3])
                for nb_no in (f_no - 1, f_no + 1):
                    nb_regs = frame_box_dict.get(nb_no)
                    if not nb_regs or len(nb_regs) != len(regs):
                        continue
                    nb_reg = nb_regs[r_idx]
                    if isinstance(nb_reg, (tuple, list)) and len(nb_reg) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in nb_reg[:4]):
                        nb_box = (int(nb_reg[0]), int(nb_reg[1]), int(nb_reg[2]), int(nb_reg[3]))
                        if _box_iou((x1, x2, y1, y2), nb_box) >= iou_thresh:
                            x1 = min(x1, nb_box[0])
                            x2 = max(x2, nb_box[1])
                            y1 = min(y1, nb_box[2])
                            y2 = max(y2, nb_box[3])
                new_regs.append((x1, x2, y1, y2) if len(reg) == 4 else (x1, x2, y1, y2, *reg[4:]))
            out[f_no] = new_regs
        return out

    def unify_regions(self, raw_regions):
        """Gom các hộp tương đồng liên tiếp thành hộp bao hợp nhất lớn nhất để không bị hụt đầu cuối câu chữ."""
        if not raw_regions:
            return raw_regions

        keys = sorted(raw_regions.keys())
        max_cluster_gap = max(getattr(self, 'SAMPLE_STEP', 3) * 2, 4)

        # Theo dõi từng cụm vùng tương đồng: danh sách dict {'keys': [...], 'regions': [...]}
        clusters = []
        active_clusters = []  # Các cụm còn mở ở khung gần nhất

        for key in keys:
            current_regions = raw_regions[key]
            # Đóng các cụm đã quá khoảng cách khung
            still_active = []
            for cl in active_clusters:
                if key - cl['last_key'] <= max_cluster_gap:
                    still_active.append(cl)
            active_clusters = still_active

            new_active = []
            new_active_ids = set()
            for r_idx, region in enumerate(current_regions):
                matched_cl = None
                for cl in active_clusters:
                    if self.are_similar(region, cl['rep']):
                        matched_cl = cl
                        break
                if matched_cl is None:
                    matched_cl = {'rep': region, 'last_key': key, 'items': []}
                    clusters.append(matched_cl)
                    new_active.append(matched_cl)
                    new_active_ids.add(id(matched_cl))
                else:
                    matched_cl['last_key'] = key
                    if id(matched_cl) not in new_active_ids:
                        new_active.append(matched_cl)
                        new_active_ids.add(id(matched_cl))
                matched_cl['items'].append((key, r_idx, region))

            for cl in active_clusters:
                if id(cl) not in new_active_ids:
                    new_active.append(cl)
                    new_active_ids.add(id(cl))
            active_clusters = new_active

        # Tính hộp bao hợp nhất (hoặc đa giác lớn nhất) cho từng cụm
        unified_map = {k: list(raw_regions[k]) for k in keys}
        for cl in clusters:
            items = cl['items']
            if len(items) <= 1:
                continue
            regs = [it[2] for it in items]
            if all(isinstance(r, (tuple, list)) and len(r) >= 4 for r in regs):
                ux1 = min(int(r[0]) for r in regs)
                ux2 = max(int(r[1]) for r in regs)
                uy1 = min(int(r[2]) for r in regs)
                uy2 = max(int(r[3]) for r in regs)
                merged_reg = (ux1, ux2, uy1, uy2)
            elif any(isinstance(r, np.ndarray) for r in regs):
                pts_chunks = []
                for rg in regs:
                    if isinstance(rg, np.ndarray) and rg.ndim == 2 and rg.shape[0] >= 3:
                        pts_chunks.append(rg.astype(np.int32))
                    else:
                        bx1, bx2, by1, by2 = self._box_of(rg)
                        pts_chunks.append(np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.int32))
                all_pts = np.vstack(pts_chunks)
                merged_reg = cv2.convexHull(all_pts).reshape(-1, 2).astype(np.int32)
            else:
                merged_reg = regs[0]

            for k, r_idx, _ in items:
                if r_idx < len(unified_map[k]):
                    unified_map[k][r_idx] = merged_reg

        return unified_map

    @staticmethod
    def find_continuous_ranges(subtitle_frame_no_box_dict):
        """
        EN: Return the first and last frame of each subtitle section.
        VI: Trả về khung đầu và khung cuối của từng đoạn có phụ đề.
        """
        if not subtitle_frame_no_box_dict:
            return []
        numbers = sorted(list(subtitle_frame_no_box_dict.keys()))
        if not numbers:
            return []
        ranges = []
        start = numbers[0]

        for i in range(1, len(numbers)):
            # EN: A gap larger than 1 ends the current section
            # VI: Khoảng cách lớn hơn 1 thì kết thúc đoạn hiện tại
            if numbers[i] - numbers[i - 1] != 1:
                end = numbers[i - 1]
                ranges.append((start, end))
                start = numbers[i]
        ranges.append((start, numbers[-1]))
        return ranges

    @staticmethod
    def _regions_equal(regions1, regions2) -> bool:
        """So sánh hai danh sách vùng (hộp hoặc mảng đa giác NumPy) an toàn không gây lỗi ValueError."""
        if len(regions1) != len(regions2):
            return False
        for r1, r2 in zip(regions1, regions2):
            if isinstance(r1, np.ndarray) or isinstance(r2, np.ndarray):
                if not (isinstance(r1, np.ndarray) and isinstance(r2, np.ndarray) and np.array_equal(r1, r2)):
                    return False
            elif r1 != r2:
                return False
        return True

    @staticmethod
    def find_continuous_ranges_with_same_mask(subtitle_frame_no_box_dict):
        if not subtitle_frame_no_box_dict:
            return []
        numbers = sorted(list(subtitle_frame_no_box_dict.keys()))
        if not numbers:
            return []
        ranges = []
        start = numbers[0]
        for i in range(1, len(numbers)):
            # EN: A gap larger than 1 ends the current section
            # VI: Khoảng cách lớn hơn 1 thì kết thúc đoạn hiện tại
            if numbers[i] - numbers[i - 1] != 1:
                end = numbers[i - 1]
                ranges.append((start, end))
                start = numbers[i]
            # EN: The frames are adjacent but the text boxes differ, so a new section starts
            # VI: Khung liền nhau nhưng hộp chữ khác nhau thì bắt đầu đoạn mới
            if numbers[i] - numbers[i - 1] == 1:
                if not SubtitleDetect._regions_equal(
                    subtitle_frame_no_box_dict[numbers[i]],
                    subtitle_frame_no_box_dict[numbers[i - 1]],
                ):
                    end = numbers[i - 1]
                    ranges.append((start, end))
                    start = numbers[i]
        ranges.append((start, numbers[-1]))
        return ranges

    @staticmethod
    def filter_and_merge_intervals(intervals, target_length):
        """
        EN: Merge short sections so each has at least STTN_REFERENCE_LENGTH frames.
        Complexity: O(n log n).
        VI: Gộp các đoạn ngắn để mỗi đoạn có ít nhất STTN_REFERENCE_LENGTH khung. Độ phức tạp:
        O(n log n).
        """
        if not intervals:
            return []
        intervals = sorted(intervals, key=lambda x: x[0])
        # EN: First pass: extend sections of a single frame, O(n)
        # VI: Lượt 1: mở rộng các đoạn chỉ có một khung, O(n)
        expanded = []
        for i, (start, end) in enumerate(intervals):
            if start == end:
                prev_end = expanded[-1][1] if expanded else float('-inf')
                next_start = intervals[i + 1][0] if i + 1 < len(intervals) else float('inf')
                half = (target_length - 1) // 2
                new_start = max(start - half, prev_end + 1)
                new_end = min(start + half, next_start - 1)
                if new_end < new_start:
                    new_start, new_end = start, start
                expanded.append((new_start, new_end))
            else:
                expanded.append((start, end))
        # EN: Second pass: merge short sections that touch or overlap, O(n)
        # VI: Lượt 2: gộp các đoạn ngắn chạm hoặc chồng nhau, O(n)
        merged = [expanded[0]]
        for start, end in expanded[1:]:
            last_start, last_end = merged[-1]
            last_len = last_end - last_start + 1
            cur_len = end - start + 1
            if start <= last_end:
                merged[-1] = (last_start, max(last_end, end))
            elif start == last_end + 1 and (cur_len < target_length or last_len < target_length):
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged
