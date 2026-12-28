# EN: Mask functions: which pixels to erase, how much margin to add, and how to blend the
# repaired area smoothly.
# VI: Các hàm mặt nạ: điểm ảnh nào cần xóa, chừa lề bao nhiêu và hòa vùng đã sửa vào ảnh sao
# cho mượt.
import multiprocessing
import cv2
import numpy as np
from typing import List, Tuple, Any, Optional, Dict

from src.core.config import config
from src.core.tools.temporal_stability import changed_edges

def batch_generator(data, max_batch_size):
    """
    EN: Split the data into nearly equal batches of at most max_batch_size.
    VI: Chia dữ liệu thành các lô gần bằng nhau, mỗi lô tối đa max_batch_size.
    """
    n_samples = len(data)
    # EN: Look for a batch size that makes all batches nearly equal
    # VI: Tìm cỡ lô sao cho các lô gần bằng nhau
    batch_size = max_batch_size
    num_batches = n_samples // batch_size

    # EN: The last batch may be smaller
    # VI: Lô cuối có thể nhỏ hơn
    # Số khung chia hết thì giữ nguyên để không cắt vụn ngữ cảnh thời gian
    while 0 < n_samples % batch_size < batch_size / 2.0 and batch_size > 1:
        batch_size -= 1
        num_batches = n_samples // batch_size

    for i in range(num_batches):
        yield data[i * batch_size:(i + 1) * batch_size]

    last_batch_start = num_batches * batch_size
    if last_batch_start < n_samples:
        yield data[last_batch_start:]

def sub_area_to_box_coords(area: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Chuyển đổi vùng phụ đề (ymin, ymax, xmin, xmax) sang hộp tọa độ mặt nạ (xmin, xmax, ymin, ymax)."""
    ymin, ymax, xmin, xmax = area[:4]
    return (int(xmin), int(xmax), int(ymin), int(ymax))


def box_coords_to_sub_area(coords: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Chuyển đổi hộp tọa độ mặt nạ (xmin, xmax, ymin, ymax) sang vùng phụ đề (ymin, ymax, xmin, xmax)."""
    xmin, xmax, ymin, ymax = coords[:4]
    return (int(ymin), int(ymax), int(xmin), int(xmax))


def calc_adaptive_padding(text_height: int, k: float = 0.15, p_min: int = 3, p_max: int = 20) -> int:
    """Tính toán khoảng đệm thích ứng theo chiều cao chữ để bao trọn viền và bóng đổ."""
    h = max(1, int(text_height))
    pad = int(round(h * k))
    return max(int(p_min), min(int(p_max), pad))


def _unpack_sam2_mask(sam2_data, target_h: int, target_w: int) -> np.ndarray:
    """Giải nén an toàn mặt nạ nhị phân SAM2 cho mọi kích thước khung hình (kể cả khi H*W không chia hết cho 8)."""
    packed_mask, mask_shape = sam2_data
    total_bits = int(mask_shape[0]) * int(mask_shape[1])
    binary_mask = np.unpackbits(packed_mask)[:total_bits].reshape(mask_shape)
    return binary_mask[:target_h, :target_w]


def _is_stroke_dict_list(items) -> bool:
    """Kiểm tra danh sách đầu vào có phải là danh sách nét cọ tự do (dict chứa 'points') hay không."""
    if not items or not isinstance(items, (list, tuple)):
        return False
    for item in items:
        if item is not None:
            return isinstance(item, dict) and "points" in item
    return False


def _build_box_uint8_mask(size: Tuple[int, int], coords_list, dilation: int = 8, frame: np.ndarray = None) -> np.ndarray:
    """Tạo mặt nạ nhị phân uint8 (0 hoặc 255) từ danh sách hộp tọa độ 4 phần tử hoặc 5 phần tử SAM2."""
    h, w = int(size[0]), int(size[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    if not coords_list:
        return mask

    auto_dil = True
    try:
        if getattr(config, 'autoMaskDilation', None) is not None:
            auto_dil = bool(config.autoMaskDilation.value)
    except Exception:
        auto_dil = True

    def _box_pad(bh: int) -> int:
        if not auto_dil:
            return max(0, int(dilation))
        return max(int(dilation), calc_adaptive_padding(bh))

    for coords in coords_list:
        if coords is None or isinstance(coords, dict):
            continue
        if isinstance(coords, np.ndarray) and coords.ndim == 2 and coords.shape[0] >= 3:
            xmin = int(np.min(coords[:, 0]))
            xmax = int(np.max(coords[:, 0]))
            ymin = int(np.min(coords[:, 1]))
            ymax = int(np.max(coords[:, 1]))
            box_height = abs(ymax - ymin)
            pad = _box_pad(box_height)
            x1 = max(0, xmin - pad)
            y1 = max(0, ymin - pad)
            x2 = min(w, xmax + pad)
            y2 = min(h, ymax + pad)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255
            continue
        if isinstance(coords, (tuple, list)) and len(coords) == 5 and coords[4] is not None:
            xmin, xmax, ymin, ymax, sam2_data = coords
            binary_mask = _unpack_sam2_mask(sam2_data, h, w)
            box_height = abs(ymax - ymin)
            pad = _box_pad(box_height)

            if pad > 0:
                kernel = np.ones((pad * 2 + 1, pad * 2 + 1), np.uint8)
                binary_mask_uint8 = (binary_mask > 0).astype(np.uint8) * 255
                dilated_mask = cv2.dilate(binary_mask_uint8, kernel, iterations=1)
                mask[dilated_mask > 0] = 255
            else:
                mask[binary_mask > 0] = 255
        elif len(coords) >= 4:
            xmin, xmax, ymin, ymax = [int(v) for v in coords[:4]]
            box_height = abs(ymax - ymin)
            pad = _box_pad(box_height)

            x1 = max(0, xmin - pad)
            y1 = max(0, ymin - pad)
            x2 = min(w, xmax + pad)
            y2 = min(h, ymax + pad)
            if x2 <= x1 or y2 <= y1:
                continue

            if frame is not None and getattr(config, 'mmoSmartTextMask', None) and config.mmoSmartTextMask.value:
                try:
                    roi = frame[y1:y2, x1:x2]
                    if roi.size > 0:
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        grad_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
                        grad_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
                        grad = cv2.magnitude(grad_x, grad_y)
                        grad = np.uint8(np.clip(grad, 0, 255))
                        _, text_mask = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
                        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)
                        if pad > 0:
                            d_kernel = np.ones((pad, pad), np.uint8)
                            text_mask = cv2.dilate(text_mask, d_kernel, iterations=1)
                        if np.any(text_mask > 0):
                            mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], text_mask)
                        else:
                            mask[y1:y2, x1:x2] = 255
                    else:
                        mask[y1:y2, x1:x2] = 255
                except Exception as e:
                    print(f"Smart Text Mask error: {e}")
                    mask[y1:y2, x1:x2] = 255
            else:
                mask[y1:y2, x1:x2] = 255

    has_sam2_mask_already = any(
        c is not None and not isinstance(c, dict) and not isinstance(c, np.ndarray) and len(c) == 5
        for c in coords_list
    )
    is_smart_mask_on = getattr(config, 'mmoSmartTextMask', None) and config.mmoSmartTextMask.value
    if frame is not None and not has_sam2_mask_already and not is_smart_mask_on and getattr(config, 'sam2Refine', None) and config.sam2Refine.value:
        try:
            from src.ai_engines.segmentation import refine_mask_with_sam2
            valid_boxes = []
            for c in coords_list:
                if c is None or isinstance(c, dict):
                    continue
                if isinstance(c, np.ndarray) and c.ndim == 2 and c.shape[0] >= 3:
                    valid_boxes.append((int(np.min(c[:, 0])), int(np.max(c[:, 0])), int(np.min(c[:, 1])), int(np.max(c[:, 1]))))
                elif isinstance(c, (tuple, list)) and len(c) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in c[:4]):
                    valid_boxes.append(tuple(int(v) for v in c[:4]))
            if valid_boxes:
                boxes = [[max(0, c[0] - _box_pad(abs(c[3] - c[2]))),
                          max(0, c[2] - _box_pad(abs(c[3] - c[2]))),
                          min(w, c[1] + _box_pad(abs(c[3] - c[2]))),
                          min(h, c[3] + _box_pad(abs(c[3] - c[2])))] for c in valid_boxes]
                mask = refine_mask_with_sam2(
                    frame,
                    boxes,
                    mask,
                    "cuda" if getattr(config, 'hardwareAcceleration', None) and config.hardwareAcceleration.value else "cpu",
                )
        except Exception as exc:
            print(f"SAM 2 refinement skipped: {exc}")

    return mask


def _expand_translucent_bar_mask(crop: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
    """Phát hiện dải nền bán trong suốt đồng nhất bao quanh phụ đề và mở rộng mặt nạ để xóa sạch cả thanh mờ."""
    if crop is None or crop_mask is None or crop.size == 0 or crop_mask.size == 0:
        return crop_mask
    h, w = crop_mask.shape[:2]
    if h < 12 or w < 16 or not np.any(crop_mask > 0):
        return crop_mask

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray_f = gray.astype(np.float32)

    # Dùng 2 hàng biên trên/dưới (nếu không chứa chữ) làm tham chiếu nền tự nhiên bên ngoài
    text_dilated = cv2.dilate((crop_mask > 0).astype(np.uint8), np.ones((3, 5), np.uint8), iterations=1)
    top_clean = gray_f[:2, :][text_dilated[:2, :] == 0]
    bot_clean = gray_f[-2:, :][text_dilated[-2:, :] == 0]
    if top_clean.size < max(4, w // 4) or bot_clean.size < max(4, w // 4):
        return crop_mask
    top_luma = float(np.median(top_clean))
    bot_luma = float(np.median(bot_clean))
    # Nếu cảnh có đường chân trời (trên sáng dưới tối lệch rõ rệt), không mở rộng thành thanh nền
    if abs(top_luma - bot_luma) > 22.0:
        return crop_mask
    clean_border = np.concatenate([top_clean, bot_clean])
    outer_luma = 0.5 * (top_luma + bot_luma)

    # Nếu biên ngoài tự nó đã có độ nhiễu quá lớn (cảnh phức tạp), không mở rộng thành thanh nền
    if float(np.std(clean_border)) > 26.0:
        return crop_mask

    row_is_bar = np.zeros(h, dtype=bool)
    for r in range(h):
        bg_pixels = gray_f[r, text_dilated[r] == 0]
        if bg_pixels.size < max(8, int(w * 0.35)):
            continue
        row_med = float(np.median(bg_pixels))
        row_std = float(np.std(bg_pixels))
        if abs(row_med - outer_luma) >= 12.0 and row_std <= 24.0:
            row_is_bar[r] = True

    # Chỉ chấp nhận dải liên tiếp đủ dày (>= 6 hàng) và có giao với vùng chữ
    text_rows = np.any(crop_mask > 0, axis=1)
    bar_rows = np.zeros(h, dtype=bool)
    start_r = None
    for r in range(h + 1):
        active = (r < h and row_is_bar[r])
        if active and start_r is None:
            start_r = r
        elif not active and start_r is not None:
            if (r - start_r) >= 6 and np.any(text_rows[start_r:r]):
                bar_rows[start_r:r] = True
            start_r = None

    if not np.any(bar_rows):
        return crop_mask

    out_mask = crop_mask.copy()
    bar_bg_mask = bar_rows[:, np.newaxis] & (text_dilated == 0)
    bar_bg_vals = gray_f[bar_bg_mask]
    bar_luma = float(np.median(bar_bg_vals)) if bar_bg_vals.size > 0 else float(np.median(gray_f[bar_rows]))
    # Đánh dấu các điểm ảnh trên những hàng thuộc thanh nền có độ sáng khớp dải nền mờ
    tol = max(18.0, abs(bar_luma - outer_luma) * 0.65)
    for r in np.where(bar_rows)[0]:
        match_cols = np.abs(gray_f[r] - bar_luma) <= tol
        if np.count_nonzero(match_cols) >= int(w * 0.6):
            out_mask[r, match_cols] = 255
    return out_mask


def _resolve_effective_dilation(box_h: int, crop: np.ndarray, base_dilation: int) -> int:
    """Xác định độ giãn nở hiệu dụng: tôn trọng giá trị thủ công khi tắt Tự động giãn nở, tự co giãn theo cỡ chữ khi bật."""
    auto_dil = True
    try:
        if getattr(config, 'autoMaskDilation', None) is not None:
            auto_dil = bool(config.autoMaskDilation.value)
    except Exception:
        auto_dil = True

    if not auto_dil:
        return max(0, int(base_dilation))

    h = max(8, int(box_h))
    sw = 0.0
    try:
        from src.ai_engines.detection import measure_text_stroke_width
        sw = float(measure_text_stroke_width(crop))
    except Exception:
        sw = 0.0
    raw = max(sw * 0.75, h * 0.10) if sw > 0.0 else (h * 0.12)
    max_cap = max(4, min(10, int(round(h * 0.18))))
    return int(np.clip(int(round(raw)), 2, max_cap))


def _edge_aware_dilate(crop_mask: np.ndarray, crop_gray: np.ndarray, eff_dilation: int) -> np.ndarray:
    """Giãn nở mặt nạ từng bước nhưng dừng lại trước cạnh sắc nét của ảnh đại diện bên cạnh."""
    if eff_dilation <= 0 or not np.any(crop_mask > 0):
        return crop_mask
    if crop_gray is None or crop_gray.size == 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (eff_dilation * 2 + 1, eff_dilation * 2 + 1))
        return cv2.dilate(crop_mask, k)

    gx = cv2.Sobel(crop_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop_gray, cv2.CV_32F, 0, 1, ksize=3)
    # Chuẩn hóa biên độ Sobel 3x3 về thang 0..255 để không chặn nhầm viền chữ và dấu mũ
    gmag = cv2.magnitude(gx, gy) / 4.0
    seed_r = max(3, min(int(eff_dilation), 5))
    seed_pad = cv2.dilate((crop_mask > 0).astype(np.uint8), np.ones((seed_r * 2 + 1, seed_r * 2 + 1), np.uint8), iterations=1)
    # Chỉ dựng rào chắn tại các cạnh ngoại lai rất gắt nằm ngoài vùng viền/dấu của chữ
    barrier = (gmag > 58.0) & (seed_pad == 0)
    if not np.any(barrier):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (eff_dilation * 2 + 1, eff_dilation * 2 + 1))
        return cv2.dilate(crop_mask, k)

    cur = crop_mask.copy()
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for _ in range(int(eff_dilation)):
        nxt = cv2.dilate(cur, k3, iterations=1)
        nxt[barrier] = 0
        cur = nxt
    return cur


def _build_text_stroke_uint8_mask(frame: np.ndarray, size: Tuple[int, int], coords_list, dilation: int = 8) -> np.ndarray:
    """Tạo mặt nạ nhị phân uint8 bám sát nét chữ (Canny + Otsu), chỉ tách nét bên trong hộp chữ và tự loại khối ảnh đặc."""
    h_frame, w_frame = (frame.shape[:2] if frame is not None else (int(size[0]), int(size[1])))
    mask = np.zeros((h_frame, w_frame), dtype=np.uint8)
    if not coords_list:
        return mask
    if frame is None:
        return _build_box_uint8_mask((h_frame, w_frame), coords_list, dilation=dilation, frame=None)

    for coords in coords_list:
        if coords is None or isinstance(coords, dict):
            continue
        if isinstance(coords, np.ndarray) and coords.ndim == 2 and coords.shape[0] >= 3:
            xmin = int(np.min(coords[:, 0]))
            xmax = int(np.max(coords[:, 0]))
            ymin = int(np.min(coords[:, 1]))
            ymax = int(np.max(coords[:, 1]))
        elif isinstance(coords, (tuple, list)) and len(coords) == 5 and coords[4] is not None:
            xmin, xmax, ymin, ymax, sam2_data = coords
            binary_mask = _unpack_sam2_mask(sam2_data, h_frame, w_frame)
            sx1, sx2 = max(0, min(w_frame, int(xmin))), max(0, min(w_frame, int(xmax)))
            sy1, sy2 = max(0, min(h_frame, int(ymin))), max(0, min(h_frame, int(ymax)))
            sam_crop = frame[sy1:sy2, sx1:sx2] if (sx2 > sx1 and sy2 > sy1) else frame
            eff_pad = _resolve_effective_dilation(abs(ymax - ymin), sam_crop, dilation)
            if eff_pad > 0:
                kernel = np.ones((eff_pad * 2 + 1, eff_pad * 2 + 1), np.uint8)
                dilated = cv2.dilate((binary_mask > 0).astype(np.uint8) * 255, kernel, iterations=1)
                mask[dilated > 0] = 255
            else:
                mask[binary_mask > 0] = 255
            continue
        elif isinstance(coords, (tuple, list)) and len(coords) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in coords[:4]):
            xmin, xmax, ymin, ymax = [int(v) for v in coords[:4]]
        else:
            continue

        xmin_c = max(0, min(w_frame, xmin))
        xmax_c = max(0, min(w_frame, xmax))
        ymin_c = max(0, min(h_frame, ymin))
        ymax_c = max(0, min(h_frame, ymax))
        if xmax_c <= xmin_c or ymax_c <= ymin_c:
            continue

        box_h = ymax_c - ymin_c
        box_w = xmax_c - xmin_c
        inner_crop = frame[ymin_c:ymax_c, xmin_c:xmax_c]
        if inner_crop.size == 0:
            continue

        eff_dilation = _resolve_effective_dilation(box_h, inner_crop, dilation)
        outline_r = max(3, min(7, int(round(box_h * 0.14))))
        pad = max(eff_dilation, outline_r)
        x1 = max(0, xmin_c - pad)
        y1 = max(0, ymin_c - pad)
        x2 = min(w_frame, xmax_c + pad)
        y2 = min(h_frame, ymax_c + pad)
        crop = frame[y1:y2, x1:x2]
        gray_full = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        crop_mask = np.zeros_like(gray_full)

        # Chỉ chạy phân tách nét chữ bên trong đúng hộp chữ [xmin_c:xmax_c, ymin_c:ymax_c] để không hút ảnh bên ngoài
        bx1 = xmin_c - x1
        by1 = ymin_c - y1
        bx2 = bx1 + box_w
        by2 = by1 + box_h
        gray_in = gray_full[by1:by2, bx1:bx2]
        inner_mask = np.zeros_like(gray_in)

        # Lấy vòng nền ngoài quanh hộp chữ để xác định đúng cực chữ/nền ngay cả khi chữ đậm chiếm >50% diện tích
        ring_mask = np.ones(gray_full.shape, dtype=bool)
        ring_mask[by1:by2, bx1:bx2] = False
        has_outer_ring = int(np.count_nonzero(ring_mask)) >= 16
        if has_outer_ring:
            bg_gray_med = float(np.median(gray_full[ring_mask]))
        elif box_h >= 6 and box_w >= 6:
            border_vals = np.concatenate([
                gray_in[:2, :].ravel(), gray_in[-2:, :].ravel(),
                gray_in[:, :2].ravel(), gray_in[:, -2:].ravel(),
            ])
            bg_gray_med = float(np.median(border_vals))
        else:
            bg_gray_med = float(np.median(gray_in))

        lab_otsu = None
        if inner_crop.ndim == 3 and inner_crop.shape[2] >= 3:
            try:
                lab = cv2.cvtColor(inner_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                if has_outer_ring and crop.ndim == 3 and crop.shape[2] >= 3:
                    lab_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                    ring_lab = lab_crop[ring_mask]
                    med_l = float(np.median(ring_lab[:, 0]))
                    med_a = float(np.median(ring_lab[:, 1]))
                    med_b = float(np.median(ring_lab[:, 2]))
                else:
                    med_l = float(np.median(lab[:, :, 0]))
                    med_a = float(np.median(lab[:, :, 1]))
                    med_b = float(np.median(lab[:, :, 2]))
                lab_dist = np.sqrt(
                    (lab[:, :, 0] - med_l) ** 2
                    + 1.5 * (lab[:, :, 1] - med_a) ** 2
                    + 1.5 * (lab[:, :, 2] - med_b) ** 2
                )
                if float(lab_dist.std()) >= 6.0:
                    lab_u8 = np.clip(lab_dist, 0, 255).astype(np.uint8)
                    _, candidate_lab = cv2.threshold(lab_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                    fill_ratio = float(np.count_nonzero(candidate_lab)) / float(max(1, candidate_lab.size))
                    if 0.005 <= fill_ratio <= 0.85:
                        lab_otsu = candidate_lab
            except Exception:
                lab_otsu = None

        if float(gray_in.std()) >= 2.0 or lab_otsu is not None:
            blurred = cv2.GaussianBlur(gray_in, (3, 3), 0)
            edges = cv2.Canny(blurred, 30, 120)
            _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg_vals = blurred[otsu == 255]
            bg_vals = blurred[otsu == 0]
            if fg_vals.size > 0 and bg_vals.size > 0:
                dist_white = abs(float(np.mean(fg_vals)) - bg_gray_med)
                dist_black = abs(float(np.mean(bg_vals)) - bg_gray_med)
                if dist_black > dist_white + 5.0:
                    otsu = cv2.bitwise_not(otsu)
                elif dist_white <= dist_black + 5.0 and np.mean(otsu) > 127:
                    otsu = cv2.bitwise_not(otsu)
            elif np.mean(otsu) > 127:
                otsu = cv2.bitwise_not(otsu)
            combined = cv2.bitwise_or(edges, otsu)
            if lab_otsu is not None:
                combined = cv2.bitwise_or(combined, lab_otsu)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            small_text_cnts = sum(
                1 for c in contours
                if 3 <= cv2.contourArea(c) < max(60.0, float(box_h * box_h) * 0.45)
            )
            for cnt in contours:
                area = cv2.contourArea(cnt)
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                fg_px = int(np.count_nonzero(closed[cy:cy + ch, cx:cx + cw]))
                if area < 3 and fg_px < 2:
                    continue
                # Lọc bỏ khối ảnh đại diện / biểu tượng vuông đặc ruột ít nét cạnh bên trong (giữ nguyên chữ Hán vuông nhiều nét)
                aspect_c = float(cw) / float(max(1, ch))
                actual_fill = float(fg_px) / float(max(1, cw * ch))
                is_large_square_graphic = False
                if (
                    (small_text_cnts >= 3 or box_w > box_h * 2.5)
                    and cw >= max(24, int(box_h * 0.72))
                    and ch >= max(24, int(box_h * 0.72))
                    and actual_fill >= 0.76
                    and 0.55 <= aspect_c <= 1.85
                ):
                    if cw > 10 and ch > 10:
                        inner_edges = edges[cy + 3:cy + ch - 3, cx + 3:cx + cw - 3]
                        inner_edge_density = float(np.count_nonzero(inner_edges)) / float(max(1, inner_edges.size))
                        if inner_edge_density < 0.14:
                            is_large_square_graphic = True
                    else:
                        is_large_square_graphic = True
                if is_large_square_graphic:
                    continue
                cv2.drawContours(inner_mask, [cnt], -1, 255, thickness=-1)

        if not np.any(inner_mask > 0):
            inner_mask[:, :] = 255

        crop_mask[by1:by2, bx1:bx2] = inner_mask

        # Bắt trọn viền đen / viền sáng / bóng đổ gắn liền trực tiếp vào nét chữ
        if np.any(crop_mask > 0) and gray_full.size > 0:
            core_bin = (crop_mask > 0).astype(np.uint8)
            outer_excl = cv2.dilate(core_bin, np.ones((13, 13), np.uint8), iterations=1)
            bg_vals = gray_full[outer_excl == 0]
            if bg_vals.size < 16:
                bg_vals = gray_full[core_bin == 0]
            if bg_vals.size > 0:
                bg_luma = float(np.median(bg_vals))
                core_luma = float(np.mean(gray_full[core_bin > 0]))
                halo_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outline_r * 2 + 1, outline_r * 2 + 1))
                halo_ring = (cv2.dilate(core_bin, halo_k, iterations=1) > 0) & (core_bin == 0)
                if core_luma > bg_luma + 16.0:
                    cand_outline = halo_ring & ((gray_full < bg_luma - 18.0) | ((bg_luma > 50.0) & (gray_full < 44.0)))
                elif core_luma < bg_luma - 16.0:
                    cand_outline = halo_ring & (gray_full > bg_luma + 18.0)
                else:
                    cand_outline = np.zeros_like(halo_ring, dtype=bool)
                if np.any(cand_outline):
                    seed_touch = cv2.dilate(core_bin, np.ones((3, 3), np.uint8), iterations=1) > 0
                    num_c, labels_c = cv2.connectedComponents(cand_outline.astype(np.uint8), connectivity=8)
                    if num_c > 1:
                        touch_labels = set(np.unique(labels_c[seed_touch & cand_outline]).tolist())
                        touch_labels.discard(0)
                        if touch_labels:
                            valid_outline = np.isin(labels_c, list(touch_labels))
                            crop_mask[valid_outline] = 255
                            if eff_dilation == 0:
                                k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                                crop_mask = cv2.dilate(crop_mask, k_cross, iterations=1)

        # Ôm trọn bóng đổ bất đối xứng nhẹ chỉ khi có giãn nở (> 0)
        if eff_dilation > 0 and np.any(crop_mask > 0) and crop_mask.shape[0] > 4 and crop_mask.shape[1] > 4:
            shadow_shift = np.zeros_like(crop_mask)
            shadow_shift[2:, 2:] = crop_mask[:-2, :-2]
            crop_mask = cv2.bitwise_or(crop_mask, shadow_shift)

        # Mở rộng ôm trọn thanh nền bán trong suốt nếu có giãn nở và chữ nằm trên dải mờ đồng nhất
        if eff_dilation > 0:
            crop_mask = _expand_translucent_bar_mask(crop, crop_mask)
            crop_mask = _edge_aware_dilate(crop_mask, gray_full, eff_dilation)

        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], crop_mask)

    return mask


def _apply_freehand_strokes_uint8(mask: np.ndarray, strokes_list, dilation: int = 8) -> np.ndarray:
    """Áp dụng tuần tự các nét cọ (cộng 255) và nét tẩy (trừ về 0) lên mặt nạ uint8."""
    if not strokes_list:
        return mask
    h, w = mask.shape[:2]
    for stroke in strokes_list:
        if stroke is None:
            continue
        if isinstance(stroke, dict):
            pts = stroke.get('points', [])
            r_val = stroke.get('radius', 0.02)
            is_eraser = bool(stroke.get('is_eraser', False))
        else:
            pts = stroke
            r_val = 0.02
            is_eraser = False

        if not pts:
            continue

        if isinstance(r_val, (int, float)) and 0 < r_val <= 1.0:
            base_thick = max(4, int(r_val * w * 2))
        else:
            base_thick = max(4, int(r_val))

        thickness = base_thick if is_eraser else (base_thick + max(0, int(dilation)))
        stroke_layer = np.zeros((h, w), dtype=np.uint8)

        is_norm_pts = all(
            isinstance(p[0], (float, np.floating)) and isinstance(p[1], (float, np.floating))
            and 0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0
            for p in pts
        )
        if len(pts) == 1:
            px = int(pts[0][0] * w) if is_norm_pts else int(pts[0][0])
            py = int(pts[0][1] * h) if is_norm_pts else int(pts[0][1])
            cv2.circle(stroke_layer, (px, py), max(1, thickness // 2), 255, thickness=-1)
        else:
            int_pts = []
            for p in pts:
                px = int(p[0] * w) if is_norm_pts else int(p[0])
                py = int(p[1] * h) if is_norm_pts else int(p[1])
                int_pts.append([px, py])
            int_pts_arr = np.array(int_pts, dtype=np.int32)
            cv2.polylines(stroke_layer, [int_pts_arr], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
            for pt in int_pts_arr:
                cv2.circle(stroke_layer, (int(pt[0]), int(pt[1])), max(1, thickness // 2), 255, thickness=-1)

        if is_eraser:
            mask[stroke_layer > 0] = 0
        else:
            mask[stroke_layer > 0] = 255

    return mask


def _compute_net_erased_mask(h: int, w: int, strokes_list) -> np.ndarray:
    """Tính vùng tẩy ròng theo đúng thứ tự thời gian (nét cọ vẽ sau ghi đè xóa trạng thái tẩy trước đó)."""
    erased = np.zeros((h, w), dtype=np.uint8)
    for stroke in strokes_list:
        if not isinstance(stroke, dict):
            continue
        pts = stroke.get('points', [])
        if not pts:
            continue
        is_eraser = bool(stroke.get('is_eraser', False))
        r_val = stroke.get('radius', 20)
        if isinstance(r_val, (int, float)) and 0 < r_val <= 1.0:
            thickness = max(4, int(r_val * w * 2))
        else:
            thickness = max(4, int(r_val))
        layer = np.zeros((h, w), dtype=np.uint8)
        is_norm = all(
            isinstance(p[0], (float, np.floating)) and isinstance(p[1], (float, np.floating))
            and 0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0
            for p in pts
        )
        if len(pts) == 1:
            px = int(pts[0][0] * w) if is_norm else int(pts[0][0])
            py = int(pts[0][1] * h) if is_norm else int(pts[0][1])
            cv2.circle(layer, (px, py), max(1, thickness // 2), 255, thickness=-1)
        else:
            arr = np.array(
                [[int(p[0] * w) if is_norm else int(p[0]), int(p[1] * h) if is_norm else int(p[1])] for p in pts],
                dtype=np.int32,
            )
            cv2.polylines(layer, [arr], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
            for pt in arr:
                cv2.circle(layer, (int(pt[0]), int(pt[1])), max(1, thickness // 2), 255, thickness=-1)
        if is_eraser:
            erased[layer > 0] = 255
        else:
            erased[layer > 0] = 0
    return erased


def _finalize_float_mask(mask: np.ndarray, feather_pixels: int = 8) -> np.ndarray:
    """Làm mềm biên mượt liên tục ra phía ngoài bằng hàm khoảng cách, giữ nguyên lõi chữ bằng 1.0."""
    core = (mask > 0)
    if feather_pixels > 0 and np.any(core) and not np.all(core):
        inv = (~core).astype(np.uint8)
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
        t = np.clip(1.0 - dist / float(max(1, int(feather_pixels))), 0.0, 1.0)
        alpha = t * t * (3.0 - 2.0 * t)
        alpha[core] = 1.0
        return alpha.astype(np.float32)
    return core.astype(np.float32)


def create_mask(size, coords_list, dilation=8, feather_pixels=8, frame=None):
    """Tạo mặt nạ hộp vùng chọn (hoặc SAM2 5-tuple) trả về float32 [0.0, 1.0]."""
    if _is_stroke_dict_list(coords_list):
        return create_freehand_stroke_mask(size, coords_list, dilation=dilation, feather_pixels=feather_pixels)
    mask = _build_box_uint8_mask(size, coords_list, dilation=dilation, frame=frame)
    return _finalize_float_mask(mask, feather_pixels=feather_pixels)


def create_freehand_stroke_mask(size, strokes_list, dilation=8, feather_pixels=8):
    """Tạo mặt nạ từ danh sách nét cọ và cục tẩy tự do [{'radius': r, 'points': [...], 'is_eraser': bool}]."""
    h, w = int(size[0]), int(size[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    mask = _apply_freehand_strokes_uint8(mask, strokes_list, dilation=dilation)
    return _finalize_float_mask(mask, feather_pixels=feather_pixels)


def create_text_stroke_mask(frame: np.ndarray, size: Tuple[int, int], coords_list, dilation: int = 8, feather_pixels: int = 8) -> np.ndarray:
    """Tạo mặt nạ cấp độ nét chữ (Canny + Otsu) từ danh sách hộp tọa độ, có fallback an toàn."""
    if _is_stroke_dict_list(coords_list):
        return create_freehand_stroke_mask(size, coords_list, dilation=dilation, feather_pixels=feather_pixels)
    mask = _build_text_stroke_uint8_mask(frame, size, coords_list, dilation=dilation)
    return _finalize_float_mask(mask, feather_pixels=feather_pixels)


def create_stroke_mask(frame, size, coords_or_strokes, dilation=8, feather_pixels=8):
    """Bộ điều phối tương thích ngược: tự động phân biệt danh sách nét cọ tự do (dict) và danh sách hộp tọa độ (tuple/list)."""
    if _is_stroke_dict_list(coords_or_strokes):
        return create_freehand_stroke_mask(size, coords_or_strokes, dilation=dilation, feather_pixels=feather_pixels)
    return create_text_stroke_mask(frame, size, coords_or_strokes, dilation=dilation, feather_pixels=feather_pixels)


def create_combined_mask(
    size,
    coords_list=None,
    strokes_list=None,
    dilation=8,
    feather_pixels=8,
    frame=None,
    mask_type=None,
    protected_areas=None,
):
    """
    Tạo mặt nạ tổng hợp thống nhất cho cả Xem Trước và Xuất Video:
    1. Tạo lớp nền từ coords_list theo mask_type ('stroke', 'box' hoặc 'polygon')
    2. Áp dụng tuần tự strokes_list (nét cọ cộng vào mặt nạ, cục tẩy xóa khỏi mặt nạ)
    3. Làm mềm biên Gaussian, sau đó khóa tuyệt đối về 0.0 cho vùng đã tẩy và vùng bảo vệ
    """
    h, w = int(size[0]), int(size[1])
    if mask_type is None:
        mask_type = getattr(config, 'maskType', None).value if getattr(config, 'maskType', None) else "box"

    if coords_list:
        if _is_stroke_dict_list(coords_list) and not strokes_list:
            strokes_list = coords_list
            mask = np.zeros((h, w), dtype=np.uint8)
        elif str(mask_type).lower() == "polygon":
            auto_dil = bool(getattr(getattr(config, 'autoMaskDilation', None), 'value', False))
            if auto_dil:
                mask = np.zeros((h, w), dtype=np.uint8)
                for item in coords_list:
                    poly_float = create_polygon_mask((h, w), [item], dilation=0, feather_pixels=0)
                    poly_u8 = (poly_float * 255).astype(np.uint8)
                    ys, xs = np.nonzero(poly_u8)
                    if ys.size > 0:
                        py1, py2 = int(ys.min()), int(ys.max()) + 1
                        px1, px2 = int(xs.min()), int(xs.max()) + 1
                        poly_crop = frame[py1:py2, px1:px2] if frame is not None else None
                        eff_d = _resolve_effective_dilation(py2 - py1, poly_crop, dilation)
                        if eff_d > 0:
                            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eff_d * 2 + 1, eff_d * 2 + 1))
                            poly_u8 = cv2.dilate(poly_u8, k, iterations=1)
                    mask = cv2.bitwise_or(mask, poly_u8)
            else:
                poly_float = create_polygon_mask((h, w), coords_list, dilation=dilation, feather_pixels=0)
                mask = (poly_float * 255).astype(np.uint8)
        elif str(mask_type).lower() == "stroke" and frame is not None:
            mask = _build_text_stroke_uint8_mask(frame, (h, w), coords_list, dilation=dilation)
        else:
            mask = _build_box_uint8_mask((h, w), coords_list, dilation=dilation, frame=frame)
    else:
        mask = np.zeros((h, w), dtype=np.uint8)

    if strokes_list:
        mask = _apply_freehand_strokes_uint8(mask, strokes_list, dilation=dilation)

    float_mask = _finalize_float_mask(mask, feather_pixels=feather_pixels)

    # Khóa cứng vùng nét tẩy ròng sau bước làm mềm biên (tôn trọng nét cọ vẽ đè sau khi tẩy)
    if strokes_list and any(isinstance(s, dict) and s.get('is_eraser', False) for s in strokes_list):
        net_erased = _compute_net_erased_mask(h, w, strokes_list)
        float_mask[net_erased > 0] = 0.0

    # Khóa cứng toàn bộ vùng bảo vệ (xanh lá) về 0.0 tuyệt đối
    if protected_areas:
        for p_area in protected_areas:
            if not isinstance(p_area, (tuple, list)) or len(p_area) < 4:
                continue
            py1, py2, px1, px2 = [int(v) for v in p_area[:4]]
            py1, py2 = max(0, min(h, py1)), max(0, min(h, py2))
            px1, px2 = max(0, min(w, px1)), max(0, min(w, px2))
            if py2 > py1 and px2 > px1:
                float_mask[py1:py2, px1:px2] = 0.0

    return float_mask

def get_inpaint_area_by_mask(W, H, h, mask, multiple=1, padding=32):
    """
    EN: Find the regions to repair from the mask. W, H: image size; h: region height;
    multiple: sizes are rounded to this multiple; padding: context margin. Returns [(ymin,
    ymax, xmin, xmax), ...].
    VI: Tìm các vùng cần sửa từ mặt nạ. W, H: kích thước ảnh; h: chiều cao vùng; multiple: bội
    số của kích thước; padding: lề ngữ cảnh. Trả về [(ymin, ymax, xmin, xmax), ...].
    """
    inpaint_area = []
    
    # EN: Empty mask: nothing to repair
    # VI: Mặt nạ trống: không có gì để sửa
    if np.all(mask == 0):
        return inpaint_area
    
    # EN: Connected components separate the mask into islands
    # VI: Phân tích thành phần liên thông để tách mặt nạ thành từng cụm
    if mask.ndim == 3:
        binary_mask = (np.any(mask > 0, axis=2)).astype(np.uint8) * 255
    else:
        binary_mask = (mask > 0).astype(np.uint8) * 255
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    
    island_info = []
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # EN: Very small islands are probably noise
        # VI: Cụm quá nhỏ thường là nhiễu
        if area < 10:
            continue
        
        # EN: Island: top, bottom, centre, area, label
        # VI: Thông tin cụm: cạnh trên, cạnh dưới, tâm, diện tích, nhãn
        center_y = int(centroids[i][1])
        island_info.append((y, y + height, center_y, area, i, x, x + w))
    
    if not island_info:
        return inpaint_area
    
    island_info.sort(key=lambda x: x[2])
    
    # EN: Merge islands that belong to the same subtitle
    # VI: Gộp các cụm thuộc cùng một phụ đề
    merged_islands = []
    current_group = [island_info[0]]
    
    for i in range(1, len(island_info)):
        min_y = min([island[0] for island in current_group])
        max_y = max([island[1] for island in current_group])
        
        top_y, bottom_y, center_y, _, _, _, _ = island_info[i]
        
        new_min_y = min(min_y, top_y)
        new_max_y = max(max_y, bottom_y)
        
        # EN: Join when mask pixels connect them, or when stacked lines are close enough
        # VI: Gộp khi có điểm mặt nạ nối liền hoặc khoảng cách dòng phụ đề xếp chồng đủ gần
        has_connection = False
        if max_y < top_y:
            middle_region = binary_mask[max_y:top_y, :]
            if np.any(middle_region > 0):
                has_connection = True
            elif (top_y - max_y) <= max(24, int(h * 0.25)):
                has_connection = True
        else:
            has_connection = True
        
        # EN: The merged group must still fit the height h
        # VI: Cụm sau khi gộp vẫn phải vừa chiều cao h
        if new_max_y - new_min_y <= h and has_connection:
            current_group.append(island_info[i])
        else:
            merged_islands.append(current_group)
            current_group = [island_info[i]]
    
    merged_islands.append(current_group)
    
    # EN: Create one region for each group
    # VI: Tạo một vùng cho mỗi cụm đã gộp
    for group in merged_islands:
        min_y = min([island[0] for island in group])
        max_y = max([island[1] for island in group])
        
        center_y = sum([island[2] for island in group]) // len(group)
        
        half_h = h // 2
        
        # EN: Extend from the centre until the height is h
        # VI: Mở rộng từ tâm cho đến khi đủ chiều cao h
        ymin = max(0, center_y - half_h)
        ymax = ymin + h
        
        # EN: Shift up when the region passes the bottom of the image
        # VI: Dời lên nếu vùng vượt quá cạnh dưới của ảnh
        if ymax > H:
            ymax = H
            ymin = max(0, H - h)
        
        if ymin > min_y or ymax < max_y:
            # EN: Move the region so it covers every island, keeping the height h
            # VI: Dời vùng để chứa đủ các cụm mà vẫn giữ chiều cao h
            if max_y - min_y <= h:
                ymin = min_y
                ymax = ymin + h
                if ymax > H:
                    ymax = H
                    ymin = max(0, H - h)
            else:
                # EN: The islands are taller than h, so keep the centre
                # VI: Các cụm cao hơn h nên ưu tiên phần giữa
                island_center = (min_y + max_y) // 2
                ymin = max(0, island_center - half_h)
                ymax = ymin + h
                if ymax > H:
                    ymax = H
                    ymin = max(0, H - h)
        
        # Tối ưu: Lấy Bounding Box nhỏ nhất bao quanh các phụ đề theo chiều ngang và đảm bảo chiều cao phủ hết phụ đề nhiều dòng (kể cả video dọc)
        min_x = min([island[5] for island in group])
        max_x = max([island[6] for island in group])
        pad = max(0, int(padding))

        eff_h = max(h, min(H, (max_y - min_y) + 2 * pad))
        if eff_h > h:
            ymin = max(0, min_y - pad)
            ymax = min(H, max_y + pad)
            if (ymax - ymin) < eff_h:
                ymin = max(0, ymax - eff_h)
                ymax = min(H, ymin + eff_h)
        elif min_y - pad >= 0 and max_y + pad <= H and (max_y - min_y + 2 * pad) <= eff_h:
            ymin = max(0, min_y - pad)
            ymax = min(H, ymin + eff_h)
            if ymax - ymin < eff_h:
                ymin = max(0, H - eff_h)
        else:
            ymin = max(0, min(ymin, min_y - pad))
            ymax = min(H, max(ymax, max_y + pad))

        xmin = max(0, min_x - pad)
        xmax = min(W, max_x + pad)
        
        # EN: Round the size to the required multiple
        # VI: Làm tròn kích thước theo bội số yêu cầu
        if multiple > 1:
            # --- Height Adjustment ---
            height = ymax - ymin
            remainder = height % multiple
            if remainder != 0:
                adjust_pixels = multiple - remainder
                target_height = height + adjust_pixels
                
                # EN: Extend both sides equally when possible
                # VI: Ưu tiên mở rộng đều hai phía
                center_y = (ymin + ymax) / 2
                ymin = int(center_y - target_height / 2)
                ymax = ymin + target_height
                
                # Boundary checks (shift if out of bounds)
                if ymin < 0:
                    ymax += (0 - ymin)
                    ymin = 0
                if ymax > H:
                    ymin -= (ymax - H)
                    ymax = H
                    # Ensure it doesn't go below 0 again. If it does, we can't satisfy the multiple constraint within the image bounds.
                    if ymin < 0:
                        ymin = 0

            # --- Width Adjustment ---
            width = xmax - xmin
            remainder_w = width % multiple
            if remainder_w != 0:
                adjust_pixels_w = multiple - remainder_w
                target_width = width + adjust_pixels_w  # Expand width instead of shrinking to be safe
                
                center_x = (xmin + xmax) / 2
                xmin = int(center_x - target_width / 2)
                xmax = xmin + target_width
                
                # Boundary checks (shift if out of bounds)
                if xmin < 0:
                    xmax += (0 - xmin)
                    xmin = 0
                if xmax > W:
                    xmin -= (xmax - W)
                    xmax = W
                    if xmin < 0:
                        xmin = 0
        
        # EN: Region format: (ymin, ymax, xmin, xmax)
        # VI: Định dạng vùng: (ymin, ymax, xmin, xmax)
        area = (int(ymin), int(ymax), int(xmin), int(xmax))
        if area not in inpaint_area:
            inpaint_area.append(area)

    if len(inpaint_area) > 1:
        inpaint_area.sort(key=lambda a: (a[0], a[2]))
        consolidated = [inpaint_area[0]]
        for cur in inpaint_area[1:]:
            prev = consolidated[-1]
            u_ymin = min(prev[0], cur[0])
            u_ymax = max(prev[1], cur[1])
            overlaps_y = cur[0] < prev[1]
            if overlaps_y and (u_ymax - u_ymin) <= max(h, prev[1] - prev[0], cur[1] - cur[0]):
                consolidated[-1] = (u_ymin, u_ymax, min(prev[2], cur[2]), max(prev[3], cur[3]))
            else:
                consolidated.append(cur)
        inpaint_area = consolidated

    return inpaint_area
    
def expand_frame_ranges(frame_ranges, backward_frame_count, forward_frame_count):
    """
    EN: Extend each (start, end) section backwards and forwards by the given number of frames
    without overlapping its neighbours.
    VI: Mở rộng mỗi đoạn (đầu, cuối) về trước và sau theo số khung cho trước mà không chồng
    lên đoạn bên cạnh.
    """
    if not frame_ranges:
        return []
    
    sorted_ranges = sorted(frame_ranges)
    expanded_ranges = []
    
    for i, (start, end) in enumerate(sorted_ranges):
        # EN: Extend backwards, but not before frame 1
        # VI: Mở rộng về trước nhưng không quá khung 1
        new_start = max(1, start - backward_frame_count)
        
        new_end = end + forward_frame_count
        
        # EN: Avoid overlapping the next section
        # VI: Tránh chồng lên đoạn kế tiếp
        if i < len(sorted_ranges) - 1:
            next_start = sorted_ranges[i + 1][0]
            
            if new_end >= next_start:
                mid_point = (end + next_start) // 2
                
                # EN: Adjacent sections share the gap equally
                # VI: Hai đoạn liền nhau chia đôi phần chồng
                if next_start - end == 1:
                    new_end = end
                else:
                    max_expand = next_start - 1
                    new_end = min(new_end, max_expand)
        
        if expanded_ranges:
            prev_end = expanded_ranges[-1][1]
            if new_start <= prev_end:
                new_start = prev_end + 1
        
        if new_start <= new_end:
            expanded_ranges.append((new_start, new_end))
        else:
            # EN: Keep the original section when the adjusted one is invalid
            # VI: Giữ đoạn gốc nếu đoạn sau điều chỉnh không hợp lệ
            expanded_ranges.append((start, end))
    
    return expanded_ranges

def is_frame_number_in_ab_sections(frame_no, ab_sections):
    """
    EN: True when the frame is inside one of the A-B sections.
    VI: Trả về True nếu khung nằm trong một đoạn A-B.
    """
    if ab_sections is None:
        return True
    if len(ab_sections) <= 0:
        return True
    for section in ab_sections:
        if frame_no in section:
            return True
    return False

def detect_scene_cuts_in_frames(
    frames: List[np.ndarray],
    hist_threshold: float = 0.45,
    luma_threshold: float = 28.0,
) -> List[Tuple[int, int]]:
    """Phát hiện ranh giới chuyển cảnh trong danh sách khung hình để tránh bóng ma giữa các cảnh."""
    n = len(frames)
    if n <= 0:
        return []
    if n == 1:
        return [(0, 1)]

    def _frame_signature(img: np.ndarray):
        small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        luma = float(np.mean(hsv[:, :, 2]))
        return small.astype(np.float32), hist, luma

    segments: List[Tuple[int, int]] = []
    seg_start = 0
    prev_small, prev_hist, prev_luma = _frame_signature(frames[0])

    for i in range(1, n):
        cur_small, cur_hist, cur_luma = _frame_signature(frames[i])
        correl = cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_CORREL)
        hist_dist = 1.0 - float(correl)
        luma_diff = abs(cur_luma - prev_luma)
        mad = float(np.mean(np.abs(cur_small - prev_small)))
        if (hist_dist > hist_threshold and mad > 12.0) or (luma_diff > luma_threshold and hist_dist > 0.25):
            segments.append((seg_start, i))
            seg_start = i
        prev_small, prev_hist, prev_luma = cur_small, cur_hist, cur_luma

    segments.append((seg_start, n))
    return segments


def _local_color_match(
    original_crop: np.ndarray,
    inpainted_crop: np.ndarray,
    core_mask_u8: np.ndarray,
) -> np.ndarray:
    """Cân bằng sáng và màu cục bộ theo vành nền sạch quanh mặt nạ, tránh lệch màu dải ngang."""
    h, w = core_mask_u8.shape[:2]
    if h < 4 or w < 4 or not np.any(core_mask_u8 > 0):
        return inpainted_crop

    inner_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    outer_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (33, 33))
    inner_ring = cv2.dilate(core_mask_u8, inner_kernel)
    outer_ring = cv2.dilate(core_mask_u8, outer_kernel)
    border_mask = cv2.subtract(outer_ring, inner_ring)

    if not np.any(border_mask > 0):
        fallback_dilate = cv2.dilate(core_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        border_mask = cv2.subtract(fallback_dilate, core_mask_u8)
    if not np.any(border_mask > 0):
        return inpainted_crop

    orig_f = original_crop.astype(np.float32)
    inp_f = inpainted_crop.astype(np.float32)
    border_f = (border_mask > 0).astype(np.float32)

    scale_w = max(8, w // 4)
    scale_h = max(8, h // 4)
    diff_map = (orig_f - inp_f) * border_f[:, :, np.newaxis]

    diff_small = cv2.resize(diff_map, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    weight_small = cv2.resize(border_f, (scale_w, scale_h), interpolation=cv2.INTER_AREA)

    blur_k = max(15, min(61, ((max(scale_w, scale_h) // 2) * 2 + 1)))
    diff_blur = cv2.GaussianBlur(diff_small, (blur_k, blur_k), 0)
    weight_blur = cv2.GaussianBlur(weight_small, (blur_k, blur_k), 0)

    local_shift_small = diff_blur / (weight_blur[:, :, np.newaxis] + 1e-4)
    local_shift = cv2.resize(local_shift_small, (w, h), interpolation=cv2.INTER_LINEAR)
    local_shift = np.clip(local_shift, -18.0, 18.0)

    return np.clip(inp_f + local_shift, 0, 255).astype(np.uint8)


def blend_inpaint(original_crop: np.ndarray, inpainted_crop: np.ndarray, mask_crop: np.ndarray, 
                 method: str = 'feather', feather_pixels: int = 8) -> np.ndarray:
    """
    Hòa trộn vùng ảnh đã xóa phụ đề vào khung hình gốc, khử làm mềm kép và cân bằng màu cục bộ.
    """
    if mask_crop.ndim == 3:
        if mask_crop.shape[2] == 1:
            mask_crop = mask_crop[:, :, 0]
        else:
            mask_crop = cv2.cvtColor(mask_crop, cv2.COLOR_BGR2GRAY)

    if mask_crop.max() == 0:
        return original_crop.copy()

    mask_float = mask_crop.astype(np.float32)
    if mask_float.max() > 1.0:
        mask_float /= 255.0
    mask_float = np.clip(mask_float, 0.0, 1.0)

    core_mask = (mask_float >= 0.5).astype(np.uint8)
    if not np.any(core_mask > 0):
        core_mask = (mask_float > 0).astype(np.uint8)

    if method != 'poisson':
        inpainted_crop = _local_color_match(original_crop, inpainted_crop, core_mask)

    if method == 'poisson':
        bin_mask = core_mask * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        bin_mask = cv2.dilate(bin_mask, kernel)
        x, y, w_mask, h_mask = cv2.boundingRect(bin_mask)
        if w_mask == 0 or h_mask == 0:
            return original_crop.copy()

        # Chỉ dùng seamlessClone khi mặt nạ là khối liền lớn và biên không dính viền chữ sáng/tối
        use_seamless = True
        # Đo trước khi giãn: các chữ sát nhau có thể dính thành một khối giả.
        num_labels, _ = cv2.connectedComponents(core_mask)
        _, _, core_w, core_h = cv2.boundingRect(core_mask)
        fill_ratio = cv2.countNonZero(core_mask) / max(1, core_w * core_h)
        if num_labels > 2 or fill_ratio < 0.75 or min(core_w, core_h) < 8:
            use_seamless = False
        else:
            orig_gray = cv2.cvtColor(original_crop, cv2.COLOR_BGR2GRAY).astype(np.float32) if original_crop.ndim == 3 else original_crop.astype(np.float32)
            edge_ring = cv2.subtract(cv2.dilate(bin_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))), bin_mask) > 0
            clean_ring = cv2.subtract(
                cv2.dilate(bin_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))),
                cv2.dilate(bin_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))),
            ) > 0
            if np.any(edge_ring) and np.any(clean_ring):
                e_vals = orig_gray[edge_ring]
                c_vals = orig_gray[clean_ring]
                if abs(float(np.mean(e_vals)) - float(np.mean(c_vals))) > 12.0 or float(np.std(e_vals)) > float(np.std(c_vals)) * 1.4 + 10.0:
                    use_seamless = False

        if use_seamless:
            center = (x + w_mask // 2, y + h_mask // 2)
            try:
                cloned = cv2.seamlessClone(
                    inpainted_crop, original_crop, bin_mask, center, cv2.NORMAL_CLONE
                )
                # Không để phép ghép tạo lại nét chữ hoặc ghi đè nền thật vừa phục hồi.
                delta = cv2.absdiff(cloned, inpainted_crop)
                if max(cv2.mean(delta, mask=core_mask)[:3]) <= 10:
                    cloned[mask_float == 0] = original_crop[mask_float == 0]
                    return cloned
            except cv2.error:
                pass
        inpainted_crop = _local_color_match(original_crop, inpainted_crop, core_mask)

    already_feathered = bool(np.any((mask_float > 0.05) & (mask_float < 0.95)))
    if already_feathered:
        # Mặt nạ đã được làm mềm từ bước tạo mặt nạ: dùng trực tiếp tránh bước nhảy 0.5 -> 1.0 gây viền giả
        soft = mask_float
    elif feather_pixels > 0:
        k = int(feather_pixels) * 2 + 1
        dilate_k = max(3, int(feather_pixels) // 2 * 2 + 1)
        kernel = np.ones((dilate_k, dilate_k), np.uint8)
        soft = cv2.dilate(mask_float, kernel)
        soft = cv2.GaussianBlur(soft, (k, k), 0)
        soft = np.maximum(soft, core_mask.astype(np.float32))
    else:
        soft = mask_float

    soft = np.maximum(soft, mask_float)
    if soft.ndim == 2:
        soft = soft[..., np.newaxis]

    # Làm tròn trước khi đổi kiểu để nền đều không sinh đường viền giả.
    out = original_crop.astype(np.float32)
    out += (inpainted_crop.astype(np.float32) - out) * soft
    np.clip(out, 0, 255, out=out)
    return np.rint(out, out=out).astype(np.uint8)

def apply_temporal_smoothing(original_frames: List[np.ndarray], inpainted_frames: List[np.ndarray],
                             mask: np.ndarray | list | tuple, radius: int = 2,
                             motion_threshold: float = 8.0) -> List[np.ndarray]:
    """Giảm nhấp nháy ở vùng vừa phục hồi, giữ nguyên khung sạch và chi tiết chuyển động."""
    n = len(inpainted_frames)
    if n <= 1 or radius <= 0 or mask is None:
        return inpainted_frames
    masks = mask if isinstance(mask, (tuple, list)) else [mask]
    if not len(masks):
        return inpainted_frames

    planes = [m[..., 0] if m.ndim == 3 else m for m in masks]
    union = np.zeros(planes[0].shape, np.uint8)
    for plane in planes:
        union |= (plane > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(union)
    if not w or not h:
        return inpainted_frames
    roi = np.s_[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
    ring = 1 - union[roi]
    if not cv2.countNonZero(ring):
        return inpainted_frames

    output = list(inpainted_frames)
    for t, frame in enumerate(inpainted_frames):
        alpha = planes[min(t, len(planes)-1)][roi].astype(np.float32)
        if not alpha.any():
            continue
        if alpha.max() > 1:
            alpha /= 255.0
        current = frame[roi]
        weights = np.ones(alpha.shape, np.float32)
        total = current.astype(np.float32)
        for j in range(max(0, t-radius), min(n, t+radius+1)):
            if t == j:
                continue
            diff = cv2.absdiff(original_frames[t][roi], original_frames[j][roi])
            motion = sum(cv2.mean(diff, mask=ring)[:3]) / 3
            if motion >= motion_threshold:
                continue
            neighbor = inpainted_frames[j][roi]
            # Loại vật chuyển động bên trong vùng chữ ngay cả khi nền bao quanh đứng yên.
            delta = cv2.absdiff(current, neighbor).max(axis=2)
            confidence = np.clip((48.0 - delta.astype(np.float32)) / 24.0, 0, 1)
            confidence[changed_edges(current, neighbor)] = 0
            confidence *= np.exp(-motion**2 / 32.0 - (j-t)**2 / (2.0 * radius**2))
            total += neighbor * confidence[..., None]
            weights += confidence
        if not np.any(weights > 1):
            continue
        averaged = total / weights[..., None]
        blended = current + (averaged - current) * np.clip(alpha, 0, 1)[..., None]
        output[t] = frame.copy()
        output[t][roi] = np.rint(blended).clip(0, 255).astype(np.uint8)
    return output


def apply_temporal_mask_padding(masks: List[np.ndarray], pad_frames: int) -> List[np.ndarray]:
    """
    Áp dụng bù trừ vùng mờ dần bằng cách mở rộng mặt nạ 
    theo trục thời gian (lùi về trước và kéo về sau) N frames.
    Đặc biệt hữu ích để xử lý các phụ đề có hiệu ứng fade-in / fade-out mà OCR thường bỏ sót.
    """
    if pad_frames <= 0 or len(masks) <= 1:
        return masks
        
    padded_masks = []
    # Thu thập trước các mask hợp lệ thành danh sách để xử lý numpy
    valid_mask_indices = [i for i, m in enumerate(masks) if m is not None and isinstance(m, np.ndarray)]
    if not valid_mask_indices:
        return masks
        
    # Stack các mask để tính toán np.max theo trục thời gian (trục 0) nhanh hơn
    # Tuy nhiên, nếu kích thước quá lớn, ta có thể làm tuần tự
    for t in range(len(masks)):
        if masks[t] is None:
            padded_masks.append(None)
            continue
            
        start = max(0, t - pad_frames)
        end = min(len(masks), t + pad_frames + 1)
        
        window_masks = [masks[i] for i in range(start, end) if masks[i] is not None]
        if window_masks:
            # Lấy giá trị pixel lớn nhất trong cửa sổ thời gian
            max_mask = np.max(window_masks, axis=0)
            
            # (Tùy chọn tương lai) Giảm opacity/alpha (mờ dần) ở phần rìa padding nếu cần
            # Ở đây chúng ta giữ nguyên 100% mask để xóa sạch
            
            padded_masks.append(max_mask)
        else:
            padded_masks.append(masks[t])
            
    return padded_masks

if __name__ == '__main__':
    multiprocessing.set_start_method("spawn")


def create_polygon_mask(
    size: Tuple[int, int],
    polygons_list: List[Any],
    dilation: int = 4,
    feather_pixels: int = 4,
) -> np.ndarray:
    """
    Tạo mặt nạ từ danh sách các đa giác (polygons) bám sát nét chữ phụ đề.
    Mỗi đa giác là mảng điểm (N, 2) hoặc danh sách [(x, y), ...].
    """
    h, w = int(size[0]), int(size[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    if not polygons_list:
        return _finalize_float_mask(mask, feather_pixels=feather_pixels)

    for item in polygons_list:
        if item is None:
            continue
        poly_pts = None
        if isinstance(item, dict) and "polygon" in item:
            poly_pts = item["polygon"]
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (np.ndarray, list)):
            poly_pts = item[0]
        elif isinstance(item, (tuple, list)) and len(item) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in item[:4]):
            xmin, xmax, ymin, ymax = [int(v) for v in item[:4]]
            poly_pts = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.int32)
        elif isinstance(item, (np.ndarray, list)):
            poly_pts = item

        if poly_pts is None:
            continue

        try:
            pts_arr = np.asarray(poly_pts, dtype=np.int32)
            if pts_arr.ndim == 2 and pts_arr.shape[0] >= 3:
                cv2.fillPoly(mask, [pts_arr], 255)
        except Exception:
            pass

    if dilation > 0 and np.any(mask > 0):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation * 2 + 1, dilation * 2 + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return _finalize_float_mask(mask, feather_pixels=feather_pixels)
