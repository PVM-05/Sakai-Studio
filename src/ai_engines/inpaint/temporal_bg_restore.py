# EN: Copies background pixels that become visible in other frames of the same scene.
# VI: Lấy điểm ảnh nền lộ ra ở các khung hình khác trong cùng cảnh.
from __future__ import annotations

from typing import List, Tuple, Union

import cv2
import numpy as np


def _normalize_mask_list(
    masks: Union[np.ndarray, List[np.ndarray], Tuple[np.ndarray, ...]],
    frame_count: int,
) -> Tuple[List[np.ndarray], bool]:
    """Chuẩn hóa danh sách mặt nạ sang float32 [0.0, 1.0] và kiểm tra mặt nạ có thay đổi giữa các khung hay không."""
    if isinstance(masks, (list, tuple)) and masks and all(m is masks[0] for m in masks):
        masks = masks[0]
    if not isinstance(masks, (list, tuple)):
        m = np.asarray(masks, dtype=np.float32)
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.size > 0 and m.max() > 1.0:
            m = m / 255.0
        m = np.clip(m, 0.0, 1.0)
        return [m for _ in range(frame_count)], False

    out: List[np.ndarray] = []
    for idx in range(frame_count):
        raw = masks[min(idx, len(masks) - 1)]
        m = np.asarray(raw, dtype=np.float32)
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.size > 0 and m.max() > 1.0:
            m = m / 255.0
        out.append(np.clip(m, 0.0, 1.0))

    if len(out) <= 1:
        return out, False
    first_bin = out[0] > 0.05
    varies = any(not np.array_equal(m > 0.05, first_bin) for m in out[1:])
    return out, varies


_HANNING_CACHE: dict = {}


def _estimate_global_shift(
    ref_gray: np.ndarray,
    cand_gray: np.ndarray,
    max_shift_px: float = 12.0,
) -> Tuple[float, float, float]:
    """Ước lượng độ dịch chuyển nền toàn cục giữa hai khung bằng tương quan pha."""
    h, w = ref_gray.shape[:2]
    if h < 16 or w < 16:
        return 0.0, 0.0, 0.0
    try:
        win = _HANNING_CACHE.get((w, h))
        if win is None:
            win = cv2.createHanningWindow((w, h), cv2.CV_32F)
            if len(_HANNING_CACHE) > 8:
                _HANNING_CACHE.clear()
            _HANNING_CACHE[(w, h)] = win
        (dx, dy), response = cv2.phaseCorrelate(ref_gray.copy(), cand_gray.copy(), win)
    except Exception:
        return 0.0, 0.0, 0.0
    if not np.isfinite([dx, dy, response]).all() or response < 0.08:
        return 0.0, 0.0, 0.0
    if abs(dx) > max_shift_px + 0.25 or abs(dy) > max_shift_px + 0.25:
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(response)


def preserve_recovered_pixels(output, background, initial_mask, residual_mask):
    """Giữ nền thật sau bước làm mượt, làm nét và sửa chữ sót. Mặt nạ dư đã chuẩn hóa."""
    plane = initial_mask[..., 0] if initial_mask.ndim == 3 else initial_mask
    cutoff = 0.05 * (255 if plane.max() > 1 else 1)
    filled = (plane > cutoff) & (residual_mask <= 0.05)
    output[filled] = background[filled]


def expose_true_background(
    frames: List[np.ndarray],
    masks: Union[np.ndarray, List[np.ndarray], Tuple[np.ndarray, ...]],
    max_motion_err: float = 6.0,
    min_clean_samples: int = 2,
    enable_motion_align: bool = True,
    max_shift_px: float = 12.0,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """
    Khôi phục trực tiếp các điểm ảnh nền thật từ những khung hình sạch lân cận trong cùng phân đoạn
    trước khi gọi mô hình AI, hỗ trợ căn chỉnh chuyển động máy quay mượt.
    """
    n = len(frames)
    if n <= 1 or masks is None:
        norm_list, _ = _normalize_mask_list(masks, n) if masks is not None else ([], False)
        return list(frames), norm_list, 0.0

    norm_masks, varies = _normalize_mask_list(masks, n)
    if not varies and (not enable_motion_align or n <= min_clean_samples):
        return list(frames), norm_masks, 0.0

    h, w = frames[0].shape[:2]
    union_bin = np.zeros((h, w), dtype=bool)
    for m in (norm_masks if varies else norm_masks[:1]):
        union_bin |= (m > 0.05)

    ys, xs = np.where(union_bin)
    if len(ys) == 0:
        return list(frames), norm_masks, 0.0

    pad = 24
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)

    crops = [f[y1:y2, x1:x2] for f in frames]
    crop_masks = [m[y1:y2, x1:x2] for m in norm_masks]
    crop_bins = ([cm > 0.05 for cm in crop_masks] if varies else [crop_masks[0] > 0.05] * n)
    crop_h, crop_w = crops[0].shape[:2]

    # Không để chữ đứng yên kéo ước lượng chuyển động về 0.
    aw = min(w, 640)
    ah = max(1, int(round(h * aw / w)))
    sx, sy = aw / w, ah / h
    motion_cache = {}
    shifts = {}

    def motion_gray(idx):
        if idx not in motion_cache:
            small = cv2.resize(frames[idx], (aw, ah), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray -= gray.mean()
            hidden = cv2.resize(norm_masks[idx], (aw, ah), interpolation=cv2.INTER_AREA)
            gray[hidden > 0.01] = 0
            motion_cache[idx] = gray
        return motion_cache[idx]

    # Vành nền luôn sạch trong toàn phân đoạn dùng để đo độ ổn định chuyển động
    clean_ring = ~union_bin[y1:y2, x1:x2]
    ring_u8 = clean_ring.astype(np.uint8)
    ring_count = cv2.countNonZero(ring_u8)

    if not ring_count:
        return list(frames), norm_masks, 0.0
    restored_frames = list(frames)
    residual_masks = list(norm_masks)
    total_masked_px = 0
    total_restored_px = 0

    for t in range(n):
        motion_cache.pop(t - 13, None)
        target_bin = crop_bins[t]
        target_count = int(np.count_nonzero(target_bin))
        if target_count == 0:
            continue
        total_masked_px += target_count

        cand_crops_list: List[np.ndarray] = []
        cand_clean_list: List[np.ndarray] = []
        cand_mads_list: List[float] = []
        target_crop = crops[t]

        # Chỉ khảo sát cửa sổ lân cận |j - t| <= 12 để tránh bùng nổ chi phí O(N^2) trên lô dài
        win_start = max(0, t - 12)
        win_end = min(n, t + 13)
        for j in sorted(range(win_start, win_end), key=lambda k: abs(k - t)):
            if j == t:
                continue
            mad = sum(cv2.mean(cv2.absdiff(target_crop, crops[j]), mask=ring_u8)[:3]) / 3
            if mad <= max_motion_err:
                if varies and np.any(target_bin & ~crop_bins[j]):
                    cand_crops_list.append(crops[j])
                    cand_clean_list.append(~crop_bins[j])
                    cand_mads_list.append(mad)
                continue

            if not enable_motion_align:
                continue
            if (j, t) in shifts:
                dx_s, dy_s, resp = shifts.pop((j, t))
                dx_s, dy_s = -dx_s, -dy_s
            else:
                dx_s, dy_s, resp = _estimate_global_shift(
                    motion_gray(t), motion_gray(j), max_shift_px=max_shift_px * max(sx, sy))
                if j > t and crop_bins[j].any():
                    shifts[t, j] = dx_s, dy_s, resp
            dx, dy = dx_s / sx, dy_s / sy
            if resp < 0.08 or dx * dx + dy * dy < 0.0625:
                continue
            # Tránh làm nhòe chi tiết khi máy quay dịch chuyển gần đúng số nguyên pixel.
            dx = round(dx) if abs(dx - round(dx)) < 0.2 else dx
            dy = round(dy) if abs(dy - round(dy)) < 0.2 else dy
            mat = np.float32([[1, 0, -dx], [0, 1, -dy]])
            # Cùng phép nội suy với ảnh màu. Cả bốn điểm nguồn phải sạch và nằm trong khung.
            warped_clean = cv2.warpAffine(
                (~crop_bins[j]).astype(np.uint8) * 255, mat, (crop_w, crop_h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ) == 255
            if not np.any(target_bin & warped_clean):
                continue
            eval_ring = clean_ring & warped_clean
            if np.count_nonzero(eval_ring) < 0.5 * ring_count:
                continue
            warped_crop = cv2.warpAffine(crops[j], mat, (crop_w, crop_h))
            aligned_diff = cv2.absdiff(target_crop, warped_crop)
            aligned_mad = sum(cv2.mean(aligned_diff, mask=eval_ring.astype(np.uint8))[:3]) / 3
            if aligned_mad <= max(max_motion_err, 10.0) and aligned_mad < mad * 0.4:
                cand_crops_list.append(warped_crop)
                cand_clean_list.append(warped_clean)
                cand_mads_list.append(aligned_mad)

        if not cand_crops_list:
            continue

        # Giữ tối đa 9 ứng viên có sai số chuyển động thấp nhất để tiết kiệm RAM trung vị
        if len(cand_mads_list) > 9:
            top_idx = np.argsort(cand_mads_list)[:9]
            cand_crops_list = [cand_crops_list[idx_k] for idx_k in top_idx]
            cand_clean_list = [cand_clean_list[idx_k] for idx_k in top_idx]
            cand_mads_list = [cand_mads_list[idx_k] for idx_k in top_idx]

        # Chỉ lấy mẫu bên trong chữ, chia nhỏ để giới hạn RAM ở độ phân giải 4K.
        ys, xs = np.where(target_bin)
        required = max(1, int(min_clean_samples))
        for start in range(0, len(ys), 32768):
            yy, xx = ys[start:start + 32768], xs[start:start + 32768]
            valid = np.stack([c[yy, xx] for c in cand_clean_list])
            counts = valid.sum(axis=0)
            eligible = counts >= required
            if not eligible.any():
                continue
            yy, xx = yy[eligible], xx[eligible]
            samples = np.stack([c[yy, xx] for c in cand_crops_list]).astype(np.float32)
            samples[~valid[:, eligible]] = np.nan
            median = np.nanmedian(samples, axis=0)
            # Mẫu lệch màu do vật di chuyển hoặc đổi cảnh không được dùng để kết luận đã sạch.
            support = (np.max(np.abs(samples - median), axis=2) <= 12).sum(axis=0)
            trusted = (support >= required) & (support * 2 > counts[eligible])
            if not trusted.any():
                continue
            if restored_frames[t] is frames[t]:
                restored_frames[t] = frames[t].copy()
                residual_masks[t] = norm_masks[t].copy()
                residual_masks[t][residual_masks[t] <= 0.05] = 0
            fy, fx = yy[trusted] + y1, xx[trusted] + x1
            restored_frames[t][fy, fx] = np.rint(median[trusted]).astype(np.uint8)
            residual_masks[t][fy, fx] = 0
            total_restored_px += len(fy)

    restored_ratio = (float(total_restored_px) / float(total_masked_px)) if total_masked_px > 0 else 0.0
    return restored_frames, residual_masks, restored_ratio
