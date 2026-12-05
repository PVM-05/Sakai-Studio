from __future__ import annotations

from typing import List, Tuple, Union

import cv2
import numpy as np


def _normalize_mask_list(
    masks: Union[np.ndarray, List[np.ndarray], Tuple[np.ndarray, ...]],
    frame_count: int,
) -> Tuple[List[np.ndarray], bool]:
    """Chuẩn hóa danh sách mặt nạ sang float32 [0.0, 1.0] và kiểm tra mặt nạ có thay đổi giữa các khung hay không."""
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
        (dx, dy), response = cv2.phaseCorrelate(ref_gray, cand_gray, win)
    except Exception:
        return 0.0, 0.0, 0.0
    if abs(dx) > max_shift_px or abs(dy) > max_shift_px or response < 0.08:
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(response)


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
    if not varies:
        return list(frames), norm_masks, 0.0

    h, w = frames[0].shape[:2]
    union_bin = np.zeros((h, w), dtype=bool)
    for m in norm_masks:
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
    grays = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) for c in crops]
    crop_masks = [m[y1:y2, x1:x2] for m in norm_masks]
    crop_bins = [cm > 0.05 for cm in crop_masks]
    crop_h, crop_w = crops[0].shape[:2]

    # Chuẩn bị ảnh xám toàn khung thu nhỏ để ước lượng chính xác chuyển động lia máy
    align_scale = 1.0
    full_grays = None
    if enable_motion_align:
        if w > 640:
            align_scale = 640.0 / float(w)
            aw, ah = 640, max(16, int(round(h * align_scale)))
            full_grays = [
                cv2.cvtColor(cv2.resize(f, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
                for f in frames
            ]
        else:
            full_grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]

    # Vành nền luôn sạch trong toàn phân đoạn dùng để đo độ ổn định chuyển động
    clean_ring = ~union_bin[y1:y2, x1:x2]
    has_clean_ring = bool(np.any(clean_ring))

    restored_frames = [f.copy() for f in frames]
    residual_masks = [m.copy() for m in norm_masks]
    total_masked_px = 0
    total_restored_px = 0

    for t in range(n):
        target_bin = crop_bins[t]
        target_count = int(np.count_nonzero(target_bin))
        if target_count == 0:
            continue
        total_masked_px += target_count

        cand_crops_list: List[np.ndarray] = []
        cand_clean_list: List[np.ndarray] = []
        cand_mads_list: List[float] = []
        g_t = grays[t]

        # Chỉ khảo sát cửa sổ lân cận |j - t| <= 12 để tránh bùng nổ chi phí O(N^2) trên lô dài
        win_start = max(0, t - 12)
        win_end = min(n, t + 13)
        for j in range(win_start, win_end):
            if j == t:
                continue
            if has_clean_ring:
                mad = float(np.mean(np.abs(g_t[clean_ring] - grays[j][clean_ring])))
            else:
                mad = float(np.mean(np.abs(g_t - grays[j])))

            if mad <= max_motion_err:
                cand_crops_list.append(crops[j])
                cand_clean_list.append(~crop_bins[j])
                cand_mads_list.append(mad)
                continue

            if enable_motion_align and full_grays is not None:
                dx_s, dy_s, resp = _estimate_global_shift(
                    full_grays[t],
                    full_grays[j],
                    max_shift_px=max_shift_px * align_scale,
                )
                dx = dx_s / align_scale
                dy = dy_s / align_scale
                if resp >= 0.08 and (dx * dx + dy * dy) >= 0.0625:
                    mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
                    warped_crop = cv2.warpAffine(
                        crops[j], mat, (crop_w, crop_h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
                    )
                    warped_gray = cv2.warpAffine(
                        grays[j], mat, (crop_w, crop_h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                    )
                    valid_fov = cv2.warpAffine(
                        np.ones((crop_h, crop_w), dtype=np.uint8) * 255,
                        mat, (crop_w, crop_h),
                        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                    ) > 127
                    warped_clean = (
                        cv2.warpAffine(
                            (~crop_bins[j]).astype(np.uint8) * 255,
                            mat, (crop_w, crop_h),
                            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                        ) > 127
                    ) & valid_fov

                    eval_ring = (clean_ring & valid_fov) if has_clean_ring else valid_fov
                    if np.any(eval_ring):
                        aligned_mad = float(np.mean(np.abs(g_t[eval_ring] - warped_gray[eval_ring])))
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

        cand_crops = np.stack(cand_crops_list, axis=0)
        cand_clean = np.stack(cand_clean_list, axis=0)

        clean_counts = np.sum(cand_clean, axis=0)
        fillable = target_bin & (clean_counts >= max(1, int(min_clean_samples)))

        if not np.any(fillable):
            continue

        f_ys, f_xs = np.where(fillable)
        out_crop = restored_frames[t][y1:y2, x1:x2]
        out_mask_crop = residual_masks[t][y1:y2, x1:x2]

        # Vector hóa tính trung vị theo trục thời gian, tránh vòng lặp Python từng điểm ảnh
        valid_vals = cand_clean[:, f_ys, f_xs]  # (K, M)
        pix_vals = cand_crops[:, f_ys, f_xs, :].astype(np.float32)  # (K, M, 3)
        pix_vals[~valid_vals] = np.nan
        med_vals = np.nanmedian(pix_vals, axis=0)
        med_vals = np.nan_to_num(med_vals, nan=0.0)
        # Hòa trộn nhẹ biên vùng lấp đầy để tránh ranh giới ghép gắt
        alpha_map = cv2.GaussianBlur(fillable.astype(np.float32), (5, 5), 0)
        alpha_vals = np.clip(alpha_map[f_ys, f_xs], 0.5, 1.0)[:, None]
        orig_vals = out_crop[f_ys, f_xs, :].astype(np.float32)
        blended_vals = med_vals * alpha_vals + orig_vals * (1.0 - alpha_vals)
        out_crop[f_ys, f_xs, :] = np.clip(blended_vals, 0, 255).astype(np.uint8)
        out_mask_crop[f_ys, f_xs] = 0.0
        # Dọn sạch điểm ảnh biên mờ <= 0.05 để không bị bộ AI nhị phân hóa thành quầng nhiễu
        out_mask_crop[out_mask_crop <= 0.05] = 0.0

        total_restored_px += int(len(f_ys))

    restored_ratio = (float(total_restored_px) / float(total_masked_px)) if total_masked_px > 0 else 0.0
    return restored_frames, residual_masks, restored_ratio
