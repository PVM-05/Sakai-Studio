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


class SubtitleDetect:
    """
    文本框检测类，用于检测视频帧中是否存在文本框
    """

    # 采样间隔，根据视频帧率在 _init_sample_step 中自适应设置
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
        
        if mode_val == SubtitleDetectMode.RAPID_OCR.value:
            from rapidocr_onnxruntime import RapidOCR
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if config.hardwareAcceleration.value else ['CPUExecutionProvider']
            return RapidOCR(providers=providers)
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
            from src.ai_engines.paddle_compat import build_paddle_text_detector, extract_paddle_det_polygons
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

            return PaddleXWrapper(paddle_engine)

    @staticmethod
    def _release_ocr_memory():
        """Thu gom rác và giải phóng bộ nhớ đệm GPU khi phát hiện thiếu bộ nhớ."""
        import gc
        gc.collect()
        try:
            import paddle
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
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        polygons = []
        try:
            if mode_val == SubtitleDetectMode.RAPID_OCR.value:
                result_rapid, _ = self.text_detector(img)
                if result_rapid:
                    for line in result_rapid:
                        if isinstance(line, (list, tuple)) and len(line) >= 1:
                            box = line[0]
                            pts = np.asarray(box, dtype=np.int32)
                            if pts.ndim == 2 and pts.shape[0] >= 3:
                                polygons.append(pts)
            else:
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
            err_lower = str(e).lower()
            if isinstance(e, MemoryError) or "unable to allocate" in err_lower or "out of memory" in err_lower:
                self._release_ocr_memory()
            print(f"[Phát hiện chữ] Lỗi trích xuất đa giác: {e}")
        return polygons

    def detect_polygons(self, img):
        """Nhận diện và trả về danh sách các đa giác (polygon) thực tế bám sát nét chữ."""
        sub_areas = self.sub_areas
        has_areas = sub_areas is not None and len(sub_areas) > 0
        h, w = img.shape[:2]

        if has_areas:
            if len(sub_areas) == 1:
                target_area = sub_areas[0]
            else:
                target_area = (
                    min(area[0] for area in sub_areas),
                    max(area[1] for area in sub_areas),
                    min(area[2] for area in sub_areas),
                    max(area[3] for area in sub_areas),
                )
            ymin_crop, ymax_crop, xmin_crop, xmax_crop = expand_search_roi(target_area, frame_w=w, frame_h=h)
            cropped_img = img[ymin_crop:ymax_crop, xmin_crop:xmax_crop]
            if cropped_img.size == 0:
                return []
        else:
            cropped_img = img
            ymin_crop, xmin_crop = 0, 0

        try:
            gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY) if cropped_img.ndim == 3 else cropped_img
            if gray.std() < 3.0:
                return []
        except Exception:
            pass

        raw_polygons = self._get_polygons_from_ocr(cropped_img)

        shifted_polys = []
        for poly in raw_polygons:
            shifted = poly.copy()
            shifted[:, 0] += xmin_crop
            shifted[:, 1] += ymin_crop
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
        
        mode = config.subtitleDetectMode.value
        mode_val = mode.value if hasattr(mode, 'value') else str(mode)
        
        if mode_val == SubtitleDetectMode.RAPID_OCR.value:
            # RapidOCR returns a tuple (result, _)
            # result is a list of [box, text, score]
            result_rapid, _ = self.text_detector(img)
            coordinate_list = []
            if result_rapid:
                for line in result_rapid:
                    box, text, score = line
                    coordinate_list.extend(get_coordinates([box]))
            return coordinate_list
        else:
            # PaddleOCR wrapper returns a list of {'dt_polys': box}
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
        Gộp các bounding box nằm gần nhau (đặc biệt là trên cùng một dòng ngang).
        Giải quyết triệt để lỗi các ký tự đặc biệt như 'npc._.arc' bị xé lẻ thành nhiều hộp.
        boxes: danh sách (xmin, xmax, ymin, ymax)
        """
        if not boxes:
            return []
            
        # Sắp xếp các box theo trục Y trước, sau đó trục X
        boxes = sorted(boxes, key=lambda b: (b[2], b[0]))
        
        merged = []
        for box in boxes:
            xmin, xmax, ymin, ymax = box
            merged_with_existing = False
            
            for i, mbox in enumerate(merged):
                m_xmin, m_xmax, m_ymin, m_ymax = mbox
                
                # Kiểm tra xem có cùng trên một dòng không (Y overlap hoặc khoảng cách Y nhỏ)
                y_overlap = max(0, min(ymax, m_ymax) - max(ymin, m_ymin))
                is_same_line = y_overlap > 0 or abs(ymin - m_ymin) <= y_thresh
                
                # Khoảng cách giữa 2 hộp theo trục X
                x_distance = max(0, max(xmin, m_xmin) - min(xmax, m_xmax)) 
                if xmax < m_xmin:
                    x_distance = m_xmin - xmax
                elif xmin > m_xmax:
                    x_distance = xmin - m_xmax
                else:
                    x_distance = 0
                    
                if is_same_line and x_distance <= x_thresh:
                    # Gộp box
                    new_xmin = min(xmin, m_xmin)
                    new_xmax = max(xmax, m_xmax)
                    new_ymin = min(ymin, m_ymin)
                    new_ymax = max(ymax, m_ymax)
                    merged[i] = (new_xmin, new_xmax, new_ymin, new_ymax)
                    merged_with_existing = True
                    break
                    
            if not merged_with_existing:
                merged.append(box)
                
        return merged

    def detect_subtitle(self, img, return_polygons: bool = False):
        if return_polygons:
            return self.detect_polygons(img)
        sub_areas = self.sub_areas
        has_areas = sub_areas is not None and len(sub_areas) > 0
        h, w = img.shape[:2]

        if has_areas:
            if len(sub_areas) == 1:
                target_area = sub_areas[0]
            else:
                target_area = (
                    min(area[0] for area in sub_areas),
                    max(area[1] for area in sub_areas),
                    min(area[2] for area in sub_areas),
                    max(area[3] for area in sub_areas),
                )
            ymin_crop, ymax_crop, xmin_crop, xmax_crop = expand_search_roi(target_area, frame_w=w, frame_h=h)
            cropped_img = img[ymin_crop:ymax_crop, xmin_crop:xmax_crop]
            if cropped_img.size == 0:
                return []
        else:
            cropped_img = img
            ymin_crop, xmin_crop = 0, 0

        # Kiểm tra nhanh: Nếu vùng chọn phẳng (như dải đen hoặc nền trơn), bỏ qua OCR để tăng hiệu suất
        try:
            if cropped_img.ndim == 3:
                gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = cropped_img
            if gray.std() < 3.0:
                return []
        except Exception:
            pass

        # Thực thi nhận diện chữ
        try:
            coordinate_list = self._get_coordinates_from_paddle(cropped_img)
        except Exception as e:
            err_lower = str(e).lower()
            if isinstance(e, MemoryError) or "unable to allocate" in err_lower or "out of memory" in err_lower:
                self._release_ocr_memory()
            print(f"[Phát hiện chữ] Bộ nhận diện chữ gặp lỗi: {e}")
            return []

        # Kiểm tra nếu có hộp chữ chạm sát mép ảnh cắt thì tự động mở rộng và thử lại 1 lần
        if has_areas and coordinate_list:
            crop_h, crop_w = cropped_img.shape[:2]
            touches_boundary = False
            for box in coordinate_list:
                xmin, xmax, ymin, ymax = box[:4]
                if xmax <= crop_w and ymax <= crop_h:
                    if xmin <= 3 or ymin <= 3 or xmax >= crop_w - 3 or ymax >= crop_h - 3:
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

        # Dịch chuyển tọa độ phát hiện được về tọa độ gốc của khung hình
        if has_areas and len(coordinate_list) > 0:
            crop_h, crop_w = cropped_img.shape[:2]
            shifted_list = []
            for box in coordinate_list:
                xmin, xmax, ymin, ymax = box[:4]
                if ymax > crop_h + 4 or xmax > crop_w + 4:
                    # Tọa độ đã ở hệ quy chiếu toàn khung hình
                    shifted_list.append((xmin, xmax, ymin, ymax))
                else:
                    c_xmin = max(0, min(crop_w, int(xmin)))
                    c_xmax = max(0, min(crop_w, int(xmax)))
                    c_ymin = max(0, min(crop_h, int(ymin)))
                    c_ymax = max(0, min(crop_h, int(ymax)))
                    if c_xmax > c_xmin and c_ymax > c_ymin:
                        shifted_list.append((c_xmin + xmin_crop, c_xmax + xmin_crop, c_ymin + ymin_crop, c_ymax + ymin_crop))
            coordinate_list = shifted_list

        # Gộp các mảnh vỡ OCR lại thành một khối liền mạch
        coordinate_list = self._merge_close_boxes(coordinate_list)

        # Lọc theo vùng phụ đề đã chọn với tiêu chí giao thoa linh hoạt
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

    def _extract_dedup_roi(self, frame: np.ndarray) -> np.ndarray:
        """Trích vùng ảnh xám thu nhỏ quanh khu vực chọn để so sánh trùng lặp nhanh."""
        h, w = frame.shape[:2]
        if self.sub_areas:
            y1 = max(0, min(int(a[0]) for a in self.sub_areas))
            y2 = min(h, max(int(a[1]) for a in self.sub_areas))
            x1 = max(0, min(int(a[2]) for a in self.sub_areas))
            x2 = min(w, max(int(a[3]) for a in self.sub_areas))
            crop = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else frame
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

        video_cap = cv2.VideoCapture(get_readable_path(self.video_path))
        frame_count = video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
        tbar = tqdm(total=int(frame_count), unit='frame', position=0, file=sys.__stdout__, desc='Subtitle Finding')
        current_frame_no = 0
        # 阶段1：采样检测，仅对每隔 sample_step 帧执行 OCR, kết hợp bộ đệm vòng chốt biên chính xác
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
        is_poly = getattr(config.maskType, 'value', '') == 'polygon'

        def _detect_frame(frm):
            return self.detect_polygons(frm) if is_poly else self.detect_subtitle(frm)

        if sub_remover:
            sub_remover.append_output(tr['Main']['ProcessingStartFindingSubtitles'])
        while video_cap.isOpened():
            ret, frame = video_cap.read()
            # 如果读取视频帧失败（视频读到最后一帧）
            if not ret:
                break
            # 读取视频帧成功
            current_frame_no += 1
            ab_sections = getattr(sub_remover, 'ab_sections', None) if sub_remover is not None else None
            if not is_frame_number_in_ab_sections(current_frame_no - 1, ab_sections):
                tbar.update(1)
                continue
            # 仅对采样帧执行 OCR 推理
            if (current_frame_no - 1) % self.SAMPLE_STEP == 0 or self.SAMPLE_STEP <= 1:
                cur_roi = self._extract_dedup_roi(frame)
                reused = False
                if (
                    last_dedup_roi is not None
                    and last_dedup_boxes is not None
                    and cur_roi.shape == last_dedup_roi.shape
                    and consecutive_reuses < max_consecutive_reuses
                ):
                    diff = np.abs(cur_roi.astype(np.int16) - last_dedup_roi.astype(np.int16))
                    if float(diff.mean()) < 1.2 and float((diff > 15).mean()) < 0.0015:
                        temp_list = list(last_dedup_boxes)
                        consecutive_reuses += 1
                        reused = True
                if not reused:
                    temp_list = _detect_frame(frame)
                    ocr_calls += 1
                    last_dedup_roi = cur_roi
                    last_dedup_boxes = list(temp_list)
                    consecutive_reuses = 0
                has_text_now = len(temp_list) > 0
                if has_text_now:
                    sampled_results[current_frame_no] = temp_list

                # Chốt biên chính xác từng khung khi có chuyển trạng thái giữa hai điểm lấy mẫu
                if self.SAMPLE_STEP > 1 and ring_buffer:
                    if has_text_now and not last_sample_had_text:
                        for buf_no, buf_frame in reversed(ring_buffer):
                            if last_sample_frame_no is not None and buf_no <= last_sample_frame_no:
                                break
                            buf_boxes = _detect_frame(buf_frame)
                            ocr_calls += 1
                            if buf_boxes:
                                sampled_results[buf_no] = buf_boxes
                            else:
                                break
                    elif (not has_text_now) and last_sample_had_text:
                        for buf_no, buf_frame in ring_buffer:
                            if last_sample_frame_no is not None and buf_no <= last_sample_frame_no:
                                continue
                            buf_boxes = _detect_frame(buf_frame)
                            ocr_calls += 1
                            if buf_boxes:
                                sampled_results[buf_no] = buf_boxes
                            else:
                                break

                last_sample_had_text = has_text_now
                last_sample_frame_no = current_frame_no
                ring_buffer.clear()
                if ocr_calls % 100 == 0:
                    self._release_ocr_memory()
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
        if self.SAMPLE_STEP > 1 and ring_buffer:
            tail_no, tail_frame = ring_buffer[-1]
            tail_coords = _detect_frame(tail_frame)
            if tail_coords:
                sampled_results[tail_no] = tail_coords
        ring_buffer.clear()
        video_cap.release()
        sampled_results = self.filter_transient_noise(sampled_results, max_gap=max(4, self.SAMPLE_STEP * 2))
        # 阶段2：插值填充 — 两个采样帧之间都有字幕时，中间帧使用线性插值的坐标
        subtitle_frame_no_box_dict = {}
        detected_nos = sorted(sampled_results.keys())
        max_gap = self.SAMPLE_STEP * 2
        for f, next_f in zip(detected_nos, detected_nos[1:]):
            subtitle_frame_no_box_dict[f] = sampled_results[f]
            if next_f - f <= max_gap:
                boxes_start = sampled_results[f]
                boxes_end = sampled_results[next_f]
                gap = next_f - f
                for fill_f in range(f + 1, next_f):
                    t = (fill_f - f) / gap  # Tỷ lệ nội suy 0.0 -> 1.0
                    if len(boxes_start) == len(boxes_end):
                        interpolated = []
                        for bs, be in zip(boxes_start, boxes_end):
                            # Nội suy đa giác (N, 2)
                            if isinstance(bs, np.ndarray) and isinstance(be, np.ndarray) and bs.shape == be.shape:
                                interp_poly = (bs.astype(np.float32) * (1.0 - t) + be.astype(np.float32) * t).round().astype(np.int32)
                                interpolated.append(interp_poly)
                            elif isinstance(bs, (tuple, list)) and isinstance(be, (tuple, list)) and len(bs) >= 4 and len(be) >= 4:
                                interp_box = tuple(
                                    int(round(bs[i] * (1 - t) + be[i] * t))
                                    for i in range(4)
                                )
                                interpolated.append(interp_box)
                            else:
                                interpolated.append(bs if t < 0.5 else be)
                        subtitle_frame_no_box_dict[fill_f] = interpolated
                    else:
                        # Số lượng khác nhau: giữ nguyên theo nửa khoảng thời gian
                        subtitle_frame_no_box_dict[fill_f] = list(boxes_start) if t < 0.5 else list(boxes_end)
        # 添加最后一个检测帧
        if detected_nos:
            subtitle_frame_no_box_dict[detected_nos[-1]] = sampled_results[detected_nos[-1]]
        subtitle_frame_no_box_dict = self.unify_regions(subtitle_frame_no_box_dict)
        if sub_remover:
            sub_remover.append_output(tr['Main']['FinishedFindingSubtitles'])
        new_subtitle_frame_no_box_dict = dict()
        for key in subtitle_frame_no_box_dict.keys():
            if len(subtitle_frame_no_box_dict[key]) > 0:
                new_subtitle_frame_no_box_dict[key] = subtitle_frame_no_box_dict[key]
        return new_subtitle_frame_no_box_dict

    @staticmethod
    def split_range_by_scene(intervals, points):
        # 确保离散值列表是有序的
        points.sort()
        # 用于存储结果区间的列表
        result_intervals = []
        # 遍历区间
        for start, end in intervals:
            # 在当前区间内的点
            current_points = [p for p in points if start <= p <= end]

            # 遍历当前区间内的离散点
            for p in current_points:
                # 如果当前离散点不是区间的起始点，添加从区间开始到离散点前一个数字的区间
                if start < p:
                    result_intervals.append((start, p - 1))
                # 更新区间开始为当前离散点
                start = p
            # 添加从最后一个离散点或区间开始到区间结束的区间
            result_intervals.append((start, end))
        # 输出结果
        return result_intervals

    @staticmethod
    def get_scene_div_frame_no(v_path):
        """
        获取发生场景切换的帧号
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
                if any(cls.are_similar(r, nr) for r in regions for nr in sampled_results[nk]):
                    has_neighbor = True
                    break
            if not has_neighbor:
                for j in range(idx + 1, len(keys)):
                    nk = keys[j]
                    if nk - k > max_gap:
                        break
                    if any(cls.are_similar(r, nr) for r in regions for nr in sampled_results[nk]):
                        has_neighbor = True
                        break
            if has_neighbor:
                cleaned[k] = regions
        return cleaned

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
                def _area(rg):
                    bx1, bx2, by1, by2 = self._box_of(rg)
                    return max(0, bx2 - bx1) * max(0, by2 - by1)
                merged_reg = max(regs, key=_area)
            else:
                merged_reg = regs[0]

            for k, r_idx, _ in items:
                if r_idx < len(unified_map[k]):
                    unified_map[k][r_idx] = merged_reg

        return unified_map

    @staticmethod
    def find_continuous_ranges(subtitle_frame_no_box_dict):
        """
        获取字幕出现的起始帧号与结束帧号
        """
        if not subtitle_frame_no_box_dict:
            return []
        numbers = sorted(list(subtitle_frame_no_box_dict.keys()))
        if not numbers:
            return []
        ranges = []
        start = numbers[0]  # 初始区间开始值

        for i in range(1, len(numbers)):
            # 如果当前数字与前一个数字间隔超过1，
            # 则上一个区间结束，记录当前区间的开始与结束
            if numbers[i] - numbers[i - 1] != 1:
                end = numbers[i - 1]  # 则该数字是当前连续区间的终点
                ranges.append((start, end))
                start = numbers[i]  # 开始下一个连续区间
        # 添加最后一个区间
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
        start = numbers[0]  # 初始区间开始值
        for i in range(1, len(numbers)):
            # 如果当前帧号与前一个帧号间隔超过1，
            # 则上一个区间结束，记录当前区间的开始与结束
            if numbers[i] - numbers[i - 1] != 1:
                end = numbers[i - 1]  # 则该数字是当前连续区间的终点
                ranges.append((start, end))
                start = numbers[i]  # 开始下一个连续区间
            # 如果当前帧号与前一个帧号间隔为1，且当前帧号对应的坐标点与上一帧号对应的坐标点不一致
            # 记录当前区间的开始与结束
            if numbers[i] - numbers[i - 1] == 1:
                if not SubtitleDetect._regions_equal(
                    subtitle_frame_no_box_dict[numbers[i]],
                    subtitle_frame_no_box_dict[numbers[i - 1]],
                ):
                    end = numbers[i - 1]  # 则该数字是当前连续区间的终点
                    ranges.append((start, end))
                    start = numbers[i]  # 开始下一个连续区间
        # 添加最后一个区间
        ranges.append((start, numbers[-1]))
        return ranges

    @staticmethod
    def filter_and_merge_intervals(intervals, target_length):
        """
        合并传入的字幕起始区间，确保区间大小最低为STTN_REFERENCE_LENGTH
        复杂度 O(n log n)
        """
        if not intervals:
            return []
        intervals = sorted(intervals, key=lambda x: x[0])
        # 一次遍历：扩展单点区间，利用排序后的相邻关系 O(n)
        expanded = []
        for i, (start, end) in enumerate(intervals):
            if start == end:  # 单点区间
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
        # 一次遍历：合并重叠或相邻的短区间 O(n)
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
