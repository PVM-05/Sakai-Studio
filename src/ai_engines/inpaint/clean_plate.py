# EN: Recovers the real background from clean frames just before and after a caption.
"""Lấy lại nền thật cho cả câu phụ đề từ khung hình sạch ngay trước và ngay sau câu đó."""
from __future__ import annotations

from bisect import bisect_right
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Câu dài hơn mức này thường đi qua nhiều thay đổi của cảnh, nền hai đầu không còn đại diện.
MAX_RUN_FRAMES = 600
# Cách biên câu chữ vài khung để tránh hiệu ứng mờ dần mà bộ nhận diện chữ bỏ sót.
SAMPLE_OFFSETS = (3, 6)


def _max_channel_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cv2.absdiff(a, b).max(axis=2)


# EN: Pixels are used only when the frames before and after agree. The rest is left to the AI
# model.
class CleanPlateSource:
    """
    Cung cấp nền sạch theo số khung hình bắt đầu từ 1, đọc tuần tự bằng bộ giải mã riêng.

    Chỉ điền điểm ảnh khi nền trước và sau câu chữ giống nhau, đồng thời vùng không có chữ
    ở xung quanh trong khung đang xử lý cũng khớp với nền đó. Phần còn lại giữ cho mô hình.
    """

    def __init__(self, video_path: str, intervals: Sequence[Tuple[int, int]], frame_count: int, is_allowed=None):
        self.video_path = video_path
        self.runs: List[dict] = []
        self._frames: Dict[int, np.ndarray] = {}
        self._cap = None
        self._position = 0
        self._plate_run = None
        self._plate = None

        merged: List[List[int]] = []
        reach = max(SAMPLE_OFFSETS)
        for start, end in sorted((int(s), int(e)) for s, e in intervals):
            # Khoảng hở quá ngắn không đủ chỗ lấy mẫu cho cả hai phía.
            if merged and start - merged[-1][1] <= reach:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        for idx, (start, end) in enumerate(merged):
            low = merged[idx - 1][1] if idx else 0
            high = merged[idx + 1][0] if idx + 1 < len(merged) else int(frame_count) + 1
            before = [start - o for o in SAMPLE_OFFSETS if start - o > low]
            after = [end + o for o in SAMPLE_OFFSETS if end + o < high]
            usable = (
                len(before) == len(after) == len(SAMPLE_OFFSETS)
                and end - start < MAX_RUN_FRAMES
                and (is_allowed is None or all(is_allowed(f) for f in before + after))
            )
            self.runs.append({"start": start, "end": end, "before": before, "after": after, "usable": usable})
        self._starts = [r["start"] for r in self.runs]
        self._needed = {f for r in self.runs if r["usable"] for f in r["before"] + r["after"]}

    def __bool__(self) -> bool:
        return bool(self._needed)

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._frames.clear()
        self._plate = self._plate_run = None

    def _read_until(self, frame_no: int) -> bool:
        if self._cap is None:
            if self._position:
                return False
            from src.core.tools.common_tools import get_readable_path
            self._cap = cv2.VideoCapture(get_readable_path(self.video_path))
        while self._position < frame_no:
            if not self._cap.grab():
                self._cap.release()
                self._cap = None
                return False
            self._position += 1
            if self._position in self._needed:
                ok, frame = self._cap.retrieve()
                if ok:
                    self._frames[self._position] = frame
        return True

    def _plate_for(self, frame_no: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        idx = bisect_right(self._starts, frame_no) - 1
        if idx < 0:
            return None
        run = self.runs[idx]
        if not run["usable"] or frame_no > run["end"]:
            return None
        if self._plate_run == idx:
            return self._plate
        self._plate_run, self._plate = idx, None
        self._frames = {f: v for f, v in self._frames.items() if f >= run["before"][-1]}
        if not self._read_until(run["after"][-1]):
            return None
        samples = [self._frames.get(f) for f in run["before"] + run["after"]]
        if any(s is None for s in samples):
            return None
        near_b, far_b, near_a, far_a = [cv2.blur(s, (3, 3)) for s in samples]
        # Hai mẫu cùng phía lệch nhau là dấu hiệu chữ đang mờ dần hoặc vật đang chuyển động.
        stable = _max_channel_diff(near_b, far_b) <= 8
        stable &= _max_channel_diff(near_a, far_a) <= 8
        stable &= _max_channel_diff(near_b, near_a) <= 12
        if not stable.any():
            return None
        plate = np.mean(np.stack(samples), axis=0, dtype=np.float32)
        self._plate = (plate, stable)
        return self._plate

    def fill(self, frame: np.ndarray, mask: np.ndarray, frame_no: int) -> Tuple[np.ndarray, np.ndarray]:
        """Trả về khung đã điền nền thật và mặt nạ còn lại. Không điền được thì trả lại đúng đối tượng đầu vào."""
        plane = mask[..., 0] if mask.ndim == 3 else mask
        scale = 255.0 if plane.size and plane.max() > 1 else 1.0
        hidden = plane > 0.05 * scale
        if not hidden.any():
            return frame, mask
        found = self._plate_for(int(frame_no))
        if found is None or found[0].shape != frame.shape:
            return frame, mask

        x, y, w, h = cv2.boundingRect(hidden.astype(np.uint8))
        pad = 48
        fh, fw = hidden.shape
        roi = np.s_[max(0, y - pad):min(fh, y + h + pad), max(0, x - pad):min(fw, x + w + pad)]
        target = frame[roi].astype(np.float32)
        plate = found[0][roi]
        inside = hidden[roi]
        clean = (plane[roi] <= 0).astype(np.float32)

        # Cửa sổ vừa đủ để điểm giữa dòng chữ nhìn thấy nền phía trên và phía dưới.
        k = min(161, max(33, int(h * 1.4) | 1))
        share = cv2.blur(clean, (k, k))
        safe_share = np.maximum(share, 1e-3)
        diff = (target - plate) * clean[..., None]
        shift = cv2.blur(diff, (k, k)) / safe_share[..., None]
        error = np.abs(diff - shift * clean[..., None]).max(axis=2)
        mean_error = cv2.blur(error, (k, k)) / safe_share
        outliers = cv2.blur((error > 16).astype(np.float32), (k, k)) / safe_share
        trusted = (
            found[1][roi]
            & (share >= 0.08)
            & (np.abs(shift).max(axis=2) <= 10)
            & (mean_error <= 5)
            & (outliers <= 0.04)
        )
        trusted = cv2.morphologyEx(trusted.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        trusted &= inside
        if not trusted.any():
            return frame, mask

        out = frame.copy()
        out[roi][trusted] = np.rint(np.clip(plate + shift, 0, 255))[trusted].astype(np.uint8)
        rest = plane.astype(np.float32) / scale
        rest[rest <= 0.05] = 0
        rest[roi][trusted] = 0
        return out, rest
