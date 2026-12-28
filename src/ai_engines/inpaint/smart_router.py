# EN: Chooses the restoration model for a segment.
# VI: Chọn mô hình phục hồi nền cho một phân đoạn.
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Union

import cv2
import numpy as np


@dataclass
class SegmentProfile:
    """Thông số phân tích đặc trưng của một phân đoạn video hoặc khung hình."""
    motion_score: float
    mask_area_ratio: float
    mask_variation: float
    frame_count: int
    crop_width: int
    crop_height: int
    available_vram_gb: float = 6.0
    is_moving_tracking: bool = False
    is_picture: bool = False


# EN: Measures background motion, mask size and mask change.
# VI: Đo chuyển động của nền, kích thước mặt nạ và mức thay đổi của mặt nạ.
def analyze_segment(
    frames: List[np.ndarray],
    masks: Union[np.ndarray, List[np.ndarray], Tuple[np.ndarray, ...], None],
    available_vram_gb: float = 6.0,
    is_moving_tracking: bool = False,
    is_picture: bool = False,
) -> SegmentProfile:
    """Đo độ chuyển động nền, tỷ lệ diện tích mặt nạ và mức độ biến thiên mặt nạ trong phân đoạn."""
    frame_count = len(frames) if frames else 0
    if frame_count == 0:
        return SegmentProfile(
            motion_score=0.0,
            mask_area_ratio=0.0,
            mask_variation=0.0,
            frame_count=0,
            crop_width=0,
            crop_height=0,
            available_vram_gb=float(available_vram_gb),
            is_moving_tracking=bool(is_moving_tracking),
            is_picture=bool(is_picture),
        )

    h, w = frames[0].shape[:2]

    # Chuẩn hóa mặt nạ đầu vào để đo tỷ lệ diện tích và biến thiên theo thời gian
    mask_list: List[np.ndarray] = []
    if masks is None:
        pass
    elif isinstance(masks, (list, tuple)):
        for m in masks:
            if m is not None:
                m_2d = m[:, :, 0] if m.ndim == 3 else m
                mask_list.append(m_2d)
    elif isinstance(masks, np.ndarray):
        m_2d = masks[:, :, 0] if masks.ndim == 3 else masks
        mask_list.append(m_2d)

    mask_area_ratio = 0.0
    mask_variation = 0.0
    ref_bin = None
    if mask_list:
        areas = [float(np.count_nonzero(m > 0.1)) / float(max(1, m.shape[0] * m.shape[1])) for m in mask_list]
        mask_area_ratio = float(np.mean(areas))
        union_m = mask_list[0].copy()
        for m_item in mask_list[1:]:
            union_m = np.maximum(union_m, m_item)
        ref_bin = (union_m > 0.1).astype(np.uint8)
        if len(mask_list) > 1:
            diffs = []
            for prev_m, cur_m in zip(mask_list, mask_list[1:]):
                b1 = prev_m > 0.1
                b2 = cur_m > 0.1
                union_px = int(np.count_nonzero(b1 | b2))
                if union_px > 0:
                    xor_px = int(np.count_nonzero(b1 ^ b2))
                    diffs.append(xor_px / float(union_px))
                else:
                    diffs.append(0.0)
            mask_variation = float(np.mean(diffs)) if diffs else 0.0

    # Đo độ chuyển động nền (loại trừ vùng mặt nạ để không bị chữ nhấp nháy làm nhiễu)
    motion_score = 0.0
    if frame_count > 1 and not is_picture:
        sample_step = max(1, frame_count // 12)
        sampled = frames[::sample_step]
        if len(sampled) > 1:
            target_w = min(320, max(32, w))
            target_h = min(180, max(32, h))
            grays = []
            for f in sampled:
                small = cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
                grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32))
            bg_mask_small = None
            if ref_bin is not None:
                m_small = cv2.resize(ref_bin, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                inv = m_small == 0
                if np.any(inv):
                    bg_mask_small = inv
            mad_vals = []
            for g1, g2 in zip(grays, grays[1:]):
                diff = np.abs(g1 - g2)
                if bg_mask_small is not None:
                    mad_vals.append(float(np.mean(diff[bg_mask_small])))
                else:
                    mad_vals.append(float(np.mean(diff)))
            motion_score = float(np.mean(mad_vals)) if mad_vals else 0.0

    # Ước lượng kích thước vùng cần phục hồi từ mặt nạ hoặc khung hình
    crop_width, crop_height = w, h
    if ref_bin is not None and np.any(ref_bin > 0):
        ys, xs = np.where(ref_bin > 0)
        crop_width = int(xs.max() - xs.min() + 1)
        crop_height = int(ys.max() - ys.min() + 1)

    return SegmentProfile(
        motion_score=motion_score,
        mask_area_ratio=mask_area_ratio,
        mask_variation=mask_variation,
        frame_count=frame_count,
        crop_width=crop_width,
        crop_height=crop_height,
        available_vram_gb=float(available_vram_gb),
        is_moving_tracking=bool(is_moving_tracking),
        is_picture=bool(is_picture),
    )


# EN: Rules in order: single image or changing mask uses LaMa; strong motion with enough GPU
# memory uses ProPainter; light motion with a small mask uses STTN; everything else uses LaMa.
# VI: Quy tắc theo thứ tự: ảnh đơn hoặc mặt nạ thay đổi dùng LaMa; chuyển động mạnh và đủ bộ
# nhớ đồ họa dùng ProPainter; chuyển động nhẹ với mặt nạ nhỏ dùng STTN; còn lại dùng LaMa.
def select_optimal_inpaint_mode(profile: SegmentProfile) -> Tuple[str, str]:
    """
    Chọn mô hình phục hồi nền tối ưu nhất cho phân đoạn hiện tại dựa trên độ chuyển động,
    biến thiên mặt nạ và giới hạn 6 GB bộ nhớ đồ họa.
    """
    if profile.is_picture or profile.frame_count <= 1:
        return "lama", "Ảnh tĩnh hoặc đoạn đơn khung hình: chọn LaMa để tái tạo chi tiết sắc nét."

    if profile.is_moving_tracking or profile.mask_variation >= 0.25:
        return "lama", "Vùng xóa bám đuổi chuyển động hoặc mặt nạ thay đổi liên tục: chọn LaMa theo từng khung hình."

    safe_crop_area = (profile.crop_width * profile.crop_height) <= (1280 * 480)
    if (
        profile.motion_score >= 4.0
        and profile.frame_count >= 4
        and profile.available_vram_gb >= 3.5
        and safe_crop_area
    ):
        return "propainter", "Cảnh chuyển động rõ và đủ bộ nhớ đồ họa: chọn ProPainter để khôi phục theo luồng quang học."

    if (
        profile.motion_score >= 1.5
        and profile.frame_count >= 6
        and profile.mask_area_ratio <= 0.18
    ):
        return "sttn_det", "Cảnh chuyển động nhẹ đến vừa và vùng phụ đề gọn: chọn STTN để đồng bộ mượt theo thời gian."

    return "lama", "Nền tĩnh hoặc vùng chữ rộng: chọn LaMa kết hợp lọc mượt thời gian để giữ độ nét tối đa."
