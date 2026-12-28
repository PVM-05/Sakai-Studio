# EN: Fallback tracker based on text colour and motion, used when tracking by boxes finds too
# little.
# VI: Bộ bám dự phòng dựa trên màu chữ và chuyển động, dùng khi cách bám theo hộp tìm được quá
# ít.
from __future__ import annotations

from typing import Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np


class StyleSegmenter:
    """Học bảng màu lõi và viền chữ trên không gian CIE LAB để tự co giãn mặt nạ theo câu chữ."""

    def __init__(self):
        self.fg_colors: List[np.ndarray] = []

    def fit(self, frame: np.ndarray, box: Tuple[int, int, int, int]) -> bool:
        """Học màu chữ đặc trưng từ vùng chọn (xmin, xmax, ymin, ymax)."""
        h, w = frame.shape[:2]
        xmin, xmax, ymin, ymax = [int(v) for v in box[:4]]
        x1 = max(0, xmin)
        x2 = min(w, xmax)
        y1 = max(0, ymin)
        y2 = min(h, ymax)
        if x2 <= x1 or y2 <= y1:
            return False

        crop = frame[y1:y2, x1:x2]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Lấy nền mẫu từ vành viền ngoài (loại trừ phần hộp bên trong)
        pad = 12
        oy1, oy2 = max(0, y1 - pad), min(h, y2 + pad)
        ox1, ox2 = max(0, x1 - pad), min(w, x2 + pad)
        outer = frame[oy1:oy2, ox1:ox2]
        outer_lab = cv2.cvtColor(outer, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        ring_mask[(y1 - oy1):(y2 - oy1), (x1 - ox1):(x2 - ox1)] = False
        ring_pixels = outer_lab[ring_mask]
        if ring_pixels.size == 0:
            ring_pixels = outer_lab.reshape(-1, 3)
        bg_med = np.median(ring_pixels, axis=0)

        dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
        u8_dist = np.clip(dist, 0, 255).astype(np.uint8)
        _, fg_bin = cv2.threshold(u8_dist, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        fg_pixels = lab[fg_bin > 0]
        if len(fg_pixels) < 8:
            fg_pixels = lab[dist > float(np.percentile(dist, 75))]
        if len(fg_pixels) < 4:
            return False

        self.fg_colors = [np.median(fg_pixels, axis=0).astype(np.float32)]
        # Nếu có phân tách sáng/tối rõ rệt (lõi sáng + viền tối), lưu cả hai cụm
        l_vals = fg_pixels[:, 0]
        if float(np.std(l_vals)) > 18.0:
            high_mask = l_vals >= float(np.median(l_vals))
            low_mask = ~high_mask
            if np.any(high_mask) and np.any(low_mask):
                self.fg_colors = [
                    np.median(fg_pixels[high_mask], axis=0).astype(np.float32),
                    np.median(fg_pixels[low_mask], axis=0).astype(np.float32),
                ]
        return True

    def segment(
        self,
        frame: np.ndarray,
        search_box: Tuple[int, int, int, int],
        color_thresh: float = 28.0,
    ) -> np.ndarray:
        """Tách mặt nạ nhị phân uint8 (0/255) bám theo các pixel cùng màu đã học."""
        h, w = frame.shape[:2]
        out_mask = np.zeros((h, w), dtype=np.uint8)
        if not self.fg_colors:
            return out_mask

        xmin, xmax, ymin, ymax = [int(v) for v in search_box[:4]]
        bw = max(8, xmax - xmin)
        bh = max(8, ymax - ymin)
        pad_x = max(16, int(round(bw * 0.35)))
        pad_y = max(8, int(round(bh * 0.25)))
        x1 = max(0, xmin - pad_x)
        x2 = min(w, xmax + pad_x)
        y1 = max(0, ymin - pad_y)
        y2 = min(h, ymax + pad_y)
        if x2 <= x1 or y2 <= y1:
            return out_mask

        crop = frame[y1:y2, x1:x2]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

        min_dist = np.full(lab.shape[:2], 1e6, dtype=np.float32)
        for col in self.fg_colors:
            d = np.linalg.norm(lab - col[None, None, :], axis=2)
            min_dist = np.minimum(min_dist, d)

        fg_bin = (min_dist <= float(color_thresh)).astype(np.uint8) * 255
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k_open)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_close)
        out_mask[y1:y2, x1:x2] = fg_bin
        return out_mask


class MaskPropagator:
    """Truyền mặt nạ giữa hai khung hình bằng dòng quang học Lucas-Kanade và biến đổi đồng dạng RANSAC."""

    def propagate(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        prev_mask: np.ndarray,
        min_inliers: int = 6,
    ) -> Tuple[Optional[np.ndarray], float]:
        if prev_gray is None or cur_gray is None or prev_mask is None or not np.any(prev_mask > 0):
            return None, 0.0

        h, w = prev_gray.shape[:2]
        roi_mask = cv2.dilate((prev_mask > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=120,
            qualityLevel=0.01,
            minDistance=4,
            mask=roi_mask,
        )
        if pts is None or len(pts) < min_inliers:
            return None, 0.0

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            cur_gray,
            pts,
            None,
            winSize=(15, 15),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            return None, 0.0

        valid = status.reshape(-1) == 1
        src_pts = pts.reshape(-1, 2)[valid]
        dst_pts = next_pts.reshape(-1, 2)[valid]
        if len(src_pts) < min_inliers:
            return None, 0.0

        mat, inliers = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if mat is None or inliers is None:
            return None, 0.0

        inlier_count = int(np.sum(inliers))
        inlier_ratio = float(inlier_count) / float(max(1, len(src_pts)))
        if inlier_count < min_inliers or inlier_ratio < 0.35:
            return None, inlier_ratio

        warped = cv2.warpAffine(
            (prev_mask > 0).astype(np.uint8) * 255,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if not np.any(warped > 0):
            return None, 0.0
        return warped, inlier_ratio


class AdaptiveMaskTracker:
    """
    Bộ bám mặt nạ tự thích ứng 3 lớp:
    1. MaskPropagator (Lucas-Kanade + RANSAC similarity) bám tịnh tiến, co giãn, xoay.
    2. StyleSegmenter tách lại pixel cùng màu chữ để tự co giãn độ dài hộp chữ.
    3. Tái neo bằng OCR định kỳ mỗi N khung hoặc khi mất dấu.
    """

    def __init__(
        self,
        ocr_detector: Optional[Callable[[np.ndarray], list]] = None,
        reanchor_interval: int = 12,
        dilation: int = 4,
    ):
        self.ocr_detector = ocr_detector
        self.reanchor_interval = max(1, int(reanchor_interval))
        self.dilation = max(0, int(dilation))
        self.propagator = MaskPropagator()
        self.segmenter = StyleSegmenter()

    @staticmethod
    def _box_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            return None
        return (int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1)

    @staticmethod
    def _box_to_mask(shape_hw: Tuple[int, int], box: Tuple[int, int, int, int]) -> np.ndarray:
        h, w = shape_hw
        m = np.zeros((h, w), dtype=np.uint8)
        x1, x2, y1, y2 = [int(v) for v in box[:4]]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = 255
        return m

    @staticmethod
    def _iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
        ix1 = max(b1[0], b2[0])
        ix2 = min(b1[1], b2[1])
        iy1 = max(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        a1 = max(1, (b1[1] - b1[0]) * (b1[3] - b1[2]))
        a2 = max(1, (b2[1] - b2[0]) * (b2[3] - b2[2]))
        return float(inter) / float(a1 + a2 - inter)

    def _pick_ocr_box(self, frame: np.ndarray, ref_box: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int, int]]:
        if self.ocr_detector is None:
            return None
        try:
            boxes = self.ocr_detector(frame)
        except Exception:
            return None
        if not boxes:
            return None
        best_box = None
        best_score = -1.0
        rcx = 0.5 * (ref_box[0] + ref_box[1])
        rcy = 0.5 * (ref_box[2] + ref_box[3])
        for b in boxes:
            if not isinstance(b, (tuple, list)) or len(b) < 4:
                continue
            cand = tuple(int(v) for v in b[:4])
            iou = self._iou(cand, ref_box)
            cx = 0.5 * (cand[0] + cand[1])
            cy = 0.5 * (cand[2] + cand[3])
            dist = ((cx - rcx) ** 2 + (cy - rcy) ** 2) ** 0.5
            score = iou * 2.0 - dist * 0.001
            if (iou > 0.05 or dist < max(120.0, (ref_box[1] - ref_box[0]) * 1.2)) and score > best_score:
                best_score = score
                best_box = cand
        return best_box

    def _apply_dilation(self, mask: np.ndarray) -> np.ndarray:
        if self.dilation <= 0 or not np.any(mask > 0):
            return mask
        k = self.dilation * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(mask, kernel, iterations=1)

    def run(
        self,
        video_source: Union[str, Iterable[np.ndarray]],
        init_box: Tuple[int, int, int, int],
        start_frame: int = 0,
        max_frames: Optional[int] = None,
    ) -> Generator[Tuple[int, np.ndarray, str], None, None]:
        """Sinh tuần tự (frame_no_1indexed, mask_uint8, status) để tiết kiệm tối đa bộ nhớ RAM."""
        cap = None
        if isinstance(video_source, str):
            try:
                from src.core.tools.common_tools import get_readable_path
                src_path = get_readable_path(video_source)
            except Exception:
                src_path = video_source
            cap = cv2.VideoCapture(src_path)
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))

            def _frame_iter():
                while cap.isOpened():
                    ret, frm = cap.read()
                    if not ret:
                        break
                    yield frm
        else:
            def _frame_iter():
                for idx_f, frm in enumerate(video_source):
                    if idx_f < start_frame:
                        continue
                    yield frm

        try:
            prev_gray = None
            prev_mask = None
            cur_box = tuple(int(v) for v in init_box[:4])
            anchor_w = max(8, cur_box[1] - cur_box[0])
            anchor_h = max(8, cur_box[3] - cur_box[2])
            processed = 0

            for offset, frame in enumerate(_frame_iter()):
                if max_frames is not None and processed >= max_frames:
                    break
                frame_no = int(start_frame) + offset + 1
                processed += 1
                h, w = frame.shape[:2]
                cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if offset == 0:
                    self.segmenter.fit(frame, cur_box)
                    seg_m = self.segmenter.segment(frame, cur_box)
                    if not np.any(seg_m > 0):
                        seg_m = self._box_to_mask((h, w), cur_box)
                    prev_gray = cur_gray
                    prev_mask = seg_m
                    yield frame_no, self._apply_dilation(seg_m), "anchored"
                    continue

                need_reanchor = (offset % self.reanchor_interval == 0)
                warped_mask, ratio = self.propagator.propagate(prev_gray, cur_gray, prev_mask) if prev_mask is not None else (None, 0.0)

                if need_reanchor or warped_mask is None:
                    ocr_box = self._pick_ocr_box(frame, cur_box)
                    if ocr_box is not None:
                        cur_box = ocr_box
                        anchor_w = max(1, cur_box[1] - cur_box[0])
                        anchor_h = max(1, cur_box[3] - cur_box[2])
                        self.segmenter.fit(frame, cur_box)
                        seg_m = self.segmenter.segment(frame, cur_box)
                        if not np.any(seg_m > 0):
                            seg_m = self._box_to_mask((h, w), cur_box)
                        prev_gray = cur_gray
                        prev_mask = seg_m
                        yield frame_no, self._apply_dilation(seg_m), "anchored"
                        continue

                if warped_mask is not None:
                    w_box = self._box_from_mask(warped_mask) or cur_box
                    cur_box = w_box
                    # Kết hợp StyleSegmenter quanh hộp đã dịch chuyển và giới hạn phình tối đa 1.8 lần hộp neo
                    seg_m = self.segmenter.segment(frame, cur_box)
                    if np.any(seg_m > 0):
                        combined = cv2.bitwise_or(warped_mask, seg_m)
                        cand_box = self._box_from_mask(combined)
                        if cand_box is not None and (cand_box[1] - cand_box[0]) <= int(anchor_w * 1.8) and (cand_box[3] - cand_box[2]) <= int(anchor_h * 1.8):
                            cur_box = cand_box
                        else:
                            combined = warped_mask
                    else:
                        combined = warped_mask
                    prev_gray = cur_gray
                    prev_mask = combined
                    yield frame_no, self._apply_dilation(combined), "tracked"
                    continue

                # Dự phòng bằng StyleSegmenter khi Lucas-Kanade mất dấu
                seg_m = self.segmenter.segment(frame, cur_box)
                if np.any(seg_m > 0):
                    cur_box = self._box_from_mask(seg_m) or cur_box
                    prev_gray = cur_gray
                    prev_mask = seg_m
                    yield frame_no, self._apply_dilation(seg_m), "style_fallback"
                else:
                    prev_gray = cur_gray
                    prev_mask = None
                    empty_m = np.zeros((h, w), dtype=np.uint8)
                    yield frame_no, empty_m, "lost"
        finally:
            if cap is not None:
                cap.release()


def collect_mask_batches(
    tracker_gen: Iterable[Tuple[int, np.ndarray, str]],
    batch_size: int = 100,
) -> Generator[Dict[int, np.ndarray], None, None]:
    """Gom mặt nạ từ generator theo từng lô <= batch_size khung để đưa trực tiếp vào bộ xóa nền."""
    batch: Dict[int, np.ndarray] = {}
    limit = max(1, int(batch_size))
    for frame_no, mask_u8, _status in tracker_gen:
        batch[int(frame_no)] = mask_u8
        if len(batch) >= limit:
            yield batch
            batch = {}
    if batch:
        yield batch
