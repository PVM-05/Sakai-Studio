# EN: Wrapper of the STTN model. Large areas are split into tiles so the text keeps enough
# detail.
# VI: Lớp bọc mô hình STTN. Vùng lớn được chia thành nhiều ô để giữ đủ chi tiết.
import os
import time
import sys
import gc
from typing import List

import cv2
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.core.config import config
from src.core.tools.core_weights import ensure_weight
from src.ai_engines.inpaint.sttn.auto_sttn import InpaintGenerator
from src.ai_engines.inpaint.utils.sttn_utils import Stack, ToTorchFormatTensor
from src.core.tools.inpaint_tools import (
    get_inpaint_area_by_mask,
    is_frame_number_in_ab_sections,
    blend_inpaint,
    detect_scene_cuts_in_frames,
    apply_temporal_smoothing,
)
from src.core.tools.video_io import FramePrefetcher
from src.ai_engines.inpaint.clean_plate import CleanPlateSource
from src.core.tools.hardware_accelerator import HardwareAccelerator

# EN: Preparation of images for the network
# VI: Bước chuẩn bị ảnh cho mạng nơ-ron
_to_tensors = transforms.Compose([
    Stack(),
    ToTorchFormatTensor()
])

def plan_tiles(
    mask: np.ndarray,
    tile_w: int = 640,
    tile_h: int = 120,
    overlap_x: int = 96,
    overlap_y: int = 32,
) -> List[tuple]:
    """
    Chia vùng có mặt nạ thành lưới ô 640x120 ở độ phân giải gốc có chồng lấn,
    chỉ giữ lại các ô thực sự chứa điểm ảnh mặt nạ. Trả về [(ymin, ymax, xmin, xmax), ...].
    """
    m2d = mask[:, :, 0] if mask.ndim == 3 else mask
    h, w = m2d.shape[:2]
    ys, xs = np.where(m2d > 0)
    if len(ys) == 0:
        return []

    pad = 48
    by1 = max(0, int(ys.min()) - pad)
    by2 = min(h, int(ys.max()) + 1 + pad)
    bx1 = max(0, int(xs.min()) - pad)
    bx2 = min(w, int(xs.max()) + 1 + pad)

    box_h = by2 - by1
    box_w = bx2 - bx1
    if box_h <= tile_h and box_w <= tile_w:
        return [(by1, by2, bx1, bx2)]

    stride_x = max(64, int(tile_w) - int(overlap_x))
    stride_y = max(24, int(tile_h) - int(overlap_y))

    y_ranges = []
    if box_h <= tile_h:
        y_ranges.append((by1, by2))
    else:
        y = by1
        while y < by2:
            ey = min(by2, y + tile_h)
            sy = max(by1, ey - tile_h)
            if not y_ranges or y_ranges[-1] != (sy, ey):
                y_ranges.append((sy, ey))
            if ey >= by2:
                break
            y += stride_y

    x_ranges = []
    if box_w <= tile_w:
        x_ranges.append((bx1, bx2))
    else:
        x = bx1
        while x < bx2:
            ex = min(bx2, x + tile_w)
            sx = max(bx1, ex - tile_w)
            if not x_ranges or x_ranges[-1] != (sx, ex):
                x_ranges.append((sx, ex))
            if ex >= bx2:
                break
            x += stride_x

    tiles = []
    for sy, ey in y_ranges:
        for sx, ex in x_ranges:
            if np.any(m2d[sy:ey, sx:ex] > 0):
                tiles.append((int(sy), int(ey), int(sx), int(ex)))
    return tiles


def _stitch_2d_tiles(
    tiles_per_frame,
    tile_rects,
    area_y1: int,
    area_x1: int,
    actual_h: int,
    actual_w: int,
    orig_frames=None,
):
    """Ghép mượt lưới ô 2D chồng lấn bằng trọng số tuyến tính tránh đường nối."""
    if not tile_rects:
        if orig_frames is not None:
            return [f[area_y1:area_y1 + actual_h, area_x1:area_x1 + actual_w, :].copy() for f in orig_frames]
        return []
    if len(tile_rects) == 1 and (tile_rects[0][0] - area_y1 == 0) and (tile_rects[0][2] - area_x1 == 0):
        th = tile_rects[0][1] - tile_rects[0][0]
        tw = tile_rects[0][3] - tile_rects[0][2]
        if th == actual_h and tw == actual_w:
            return [t[:actual_h, :actual_w] for t in tiles_per_frame[0]]

    n_frames = len(tiles_per_frame[0])
    stitched = []
    for f_idx in range(n_frames):
        canvas = np.zeros((actual_h, actual_w, 3), dtype=np.float32)
        weights = np.zeros((actual_h, actual_w, 1), dtype=np.float32)
        for t_idx, (ty1, ty2, tx1, tx2) in enumerate(tile_rects):
            ry1, ry2 = ty1 - area_y1, ty2 - area_y1
            rx1, rx2 = tx1 - area_x1, tx2 - area_x1
            th, tw = ry2 - ry1, rx2 - rx1
            patch = tiles_per_frame[t_idx][f_idx][:th, :tw].astype(np.float32)

            wy = np.ones((th,), dtype=np.float32)
            wx = np.ones((tw,), dtype=np.float32)
            ramp_y = min(16, max(1, th // 4))
            ramp_x = min(32, max(1, tw // 4))
            if ry1 > 0:
                wy[:ramp_y] = np.linspace(0.1, 1.0, ramp_y, dtype=np.float32)
            if ry2 < actual_h:
                wy[-ramp_y:] = np.linspace(1.0, 0.1, ramp_y, dtype=np.float32)
            if rx1 > 0:
                wx[:ramp_x] = np.linspace(0.1, 1.0, ramp_x, dtype=np.float32)
            if rx2 < actual_w:
                wx[-ramp_x:] = np.linspace(1.0, 0.1, ramp_x, dtype=np.float32)

            w_2d = (wy[:, np.newaxis] * wx[np.newaxis, :])[:, :, np.newaxis]
            canvas[ry1:ry2, rx1:rx2, :] += patch * w_2d
            weights[ry1:ry2, rx1:rx2, :] += w_2d
        out_f = canvas / np.maximum(weights, 1e-5)
        if orig_frames is not None and f_idx < len(orig_frames):
            orig_crop = orig_frames[f_idx][area_y1:area_y1 + actual_h, area_x1:area_x1 + actual_w, :].astype(np.float32)
            uncovered = (weights[:, :, 0] <= 1e-5)
            if np.any(uncovered):
                out_f[uncovered] = orig_crop[uncovered]
        stitched.append(np.clip(out_f, 0, 255).astype(np.uint8))
    return stitched


def _run_sttn_region_adaptive(
    inpaint_fn,
    seg_hr: List[np.ndarray],
    area_mask: np.ndarray,
    y1_a: int,
    y2_a: int,
    x1_a: int,
    x2_a: int,
) -> List[np.ndarray]:
    """Chuẩn hóa chiều cao dải phụ đề về <= 120px đúng miền huấn luyện STTN, chia lát ngang 640x120 khi rộng."""
    actual_h = y2_a - y1_a
    actual_w = x2_a - x1_a
    if not seg_hr or actual_h <= 0 or actual_w <= 0:
        return []

    if actual_h > 120:
        scaled_w = max(16, int(round(actual_w * 120.0 / float(actual_h))))
        scaled_crops = [
            cv2.resize(img[y1_a:y2_a, x1_a:x2_a, :], (scaled_w, 120), interpolation=cv2.INTER_AREA)
            for img in seg_hr
        ]
        if scaled_w <= 640:
            pad_w = max(0, 640 - scaled_w)
            in_batch = [
                cv2.copyMakeBorder(c, 0, 0, 0, pad_w, cv2.BORDER_REFLECT_101) if pad_w > 0 else c
                for c in scaled_crops
            ]
            raw_out = inpaint_fn(in_batch)
            return [
                cv2.resize(c[:120, :scaled_w], (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
                for c in raw_out
            ]

        m2d = area_mask[:, :, 0] if area_mask.ndim == 3 else area_mask
        scaled_mask = cv2.resize((m2d > 0).astype(np.uint8) * 255, (scaled_w, 120), interpolation=cv2.INTER_NEAREST)
        local_tiles = plan_tiles(scaled_mask, tile_w=640, tile_h=120, overlap_x=96, overlap_y=0)
        if not local_tiles:
            return [img[y1_a:y2_a, x1_a:x2_a, :].copy() for img in seg_hr]
        tiles_out = []
        for ty1, ty2, tx1, tx2 in local_tiles:
            tile_frames = []
            for sc in scaled_crops:
                crop_tile = sc[ty1:ty2, tx1:tx2, :]
                th, tw = crop_tile.shape[:2]
                pad_h = max(0, 120 - th)
                pad_w = max(0, 640 - tw)
                if pad_h > 0 or pad_w > 0:
                    crop_tile = cv2.copyMakeBorder(crop_tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                tile_frames.append(crop_tile)
            tiles_out.append(inpaint_fn(tile_frames))
        stitched_120 = _stitch_2d_tiles(tiles_out, local_tiles, 0, 0, 120, scaled_w, orig_frames=scaled_crops)
        return [
            cv2.resize(c, (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
            for c in stitched_120
        ]

    if actual_w > 640:
        local_tiles = plan_tiles(area_mask, tile_w=640, tile_h=120, overlap_x=96, overlap_y=32)
        if not local_tiles:
            return [img[y1_a:y2_a, x1_a:x2_a, :].copy() for img in seg_hr]
        abs_tiles = [(y1_a + sy, y1_a + ey, x1_a + sx, x1_a + ex) for sy, ey, sx, ex in local_tiles]
        tiles_out = []
        for ty1, ty2, tx1, tx2 in abs_tiles:
            tile_frames = []
            for img in seg_hr:
                crop_tile = img[ty1:ty2, tx1:tx2, :]
                th, tw = crop_tile.shape[:2]
                pad_h = max(0, 120 - th)
                pad_w = max(0, 640 - tw)
                if pad_h > 0 or pad_w > 0:
                    crop_tile = cv2.copyMakeBorder(crop_tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                tile_frames.append(crop_tile)
            tiles_out.append(inpaint_fn(tile_frames))
        return _stitch_2d_tiles(tiles_out, abs_tiles, y1_a, x1_a, actual_h, actual_w, orig_frames=seg_hr)

    seg_input = []
    pad_h = max(0, 120 - actual_h)
    pad_w = max(0, 640 - actual_w)
    for img in seg_hr:
        image_crop = img[y1_a:y2_a, x1_a:x2_a, :]
        if pad_h > 0 or pad_w > 0:
            image_crop = cv2.copyMakeBorder(image_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        seg_input.append(image_crop)
    raw_seg = inpaint_fn(seg_input)
    return [c[:actual_h, :actual_w] for c in raw_seg]


def _build_horizontal_tiles(actual_w: int, tile_w: int = 640, overlap: int = 96):
    """Chia vùng phụ đề rộng theo chiều ngang thành các lát chồng lấn giữ độ nét 1:1."""
    if actual_w <= tile_w:
        return [(0, actual_w)]
    stride = max(64, tile_w - overlap)
    tiles = []
    x = 0
    while x < actual_w:
        end_x = min(actual_w, x + tile_w)
        start_x = max(0, end_x - tile_w)
        if not tiles or tiles[-1] != (start_x, end_x):
            tiles.append((start_x, end_x))
        if end_x >= actual_w:
            break
        x += stride
    return tiles


def _stitch_horizontal_tiles(tiles_per_frame, tile_ranges, actual_h: int, actual_w: int):
    """Ghép mượt các lát ngang chồng lấn bằng trọng số tuyến tính tránh đường nối."""
    if len(tile_ranges) == 1:
        x1, x2 = tile_ranges[0]
        return [t[:actual_h, : (x2 - x1)] for t in tiles_per_frame[0]]

    n_frames = len(tiles_per_frame[0])
    stitched = []
    for f_idx in range(n_frames):
        canvas = np.zeros((actual_h, actual_w, 3), dtype=np.float32)
        weights = np.zeros((actual_h, actual_w, 1), dtype=np.float32)
        for t_idx, (x1, x2) in enumerate(tile_ranges):
            tw = x2 - x1
            patch = tiles_per_frame[t_idx][f_idx][:actual_h, :tw].astype(np.float32)
            w_1d = np.ones((tw,), dtype=np.float32)
            if t_idx > 0:
                prev_end = tile_ranges[t_idx - 1][1]
                ov_left = max(1, prev_end - x1)
                w_1d[:ov_left] *= np.linspace(0.0, 1.0, ov_left, endpoint=True, dtype=np.float32)
            if t_idx < len(tile_ranges) - 1:
                next_start = tile_ranges[t_idx + 1][0]
                ov_right = max(1, x2 - next_start)
                w_1d[-ov_right:] *= np.linspace(1.0, 0.0, ov_right, endpoint=True, dtype=np.float32)
            w_2d = w_1d[np.newaxis, :, np.newaxis]
            canvas[:, x1:x2, :] += patch * w_2d
            weights[:, x1:x2, :] += w_2d
        stitched.append(np.clip(canvas / np.maximum(weights, 1e-5), 0, 255).astype(np.uint8))
    return stitched
def _split_h_for_mask(mask, gap_threshold=240):
    """split_h theo cụm mask theo chiều dọc: tách khi khoảng trống > gap_threshold,
    lấy chiều cao cụm lớn nhất + 32px viền, tối thiểu 112 (bội số của 16 <= 120 để giữ độ nét 1:1)."""
    ys = np.where(mask > 0)[0]
    if len(ys) == 0:
        return 112
    clusters = []
    start = prev = int(ys[0])
    for y in ys[1:]:
        y = int(y)
        if y - prev > gap_threshold:
            clusters.append((start, prev))
            start = y
        prev = y
    clusters.append((start, prev))
    h = max(end - start for start, end in clusters)
    split_h = max(112, int(h + 32))
    return int(-(-split_h // 16) * 16)


class STTNInpaint:
    def __init__(self, device, model_path):
        self.device = device
        # EN: Create the network, load its trained weights and switch to prediction mode
        # VI: Tạo mạng, nạp trọng số đã huấn luyện và chuyển sang chế độ dự đoán
        model = InpaintGenerator().to(self.device)
        model.load_state_dict(torch.load(ensure_weight(model_path), map_location='cpu')['netG'])
        model.eval()
        
        # Gỡ bỏ torch.compile trên Windows để tránh bị treo/biên dịch quá lâu lúc khởi động
        self.model = model

        # Không còn hardcode size (xóa resize 640x120)
        
        # EN: How many neighbouring and reference frames are used
        # VI: Số khung lân cận và khung tham chiếu được dùng
        self.neighbor_stride = config.sttnNeighborStride.value
        self.ref_length = config.sttnReferenceLength.value

    def __call__(self, input_mask, input_frames: List[np.ndarray] = None, input_sub_remover=None, tbar=None):
        # input_mask có thể là float32 numpy array hoặc list chứa mask của từng frame
        is_mask_list = isinstance(input_mask, (list, tuple))
        if is_mask_list:
            if not input_mask:
                return [f.copy() for f in input_frames]
            first_m = input_mask[0]
            ref_mask = first_m[:, :, None] if first_m.ndim == 2 else first_m
            union_mask = np.zeros_like(ref_mask)
            for m in input_mask:
                m_3d = m[:, :, None] if m.ndim == 2 else m
                union_mask = np.maximum(union_mask, m_3d)
            calc_mask = union_mask
        else:
            calc_mask = input_mask[:, :, None] if input_mask.ndim == 2 else input_mask

        H_ori, W_ori = calc_mask.shape[:2]
        H_ori = int(H_ori + 0.5)
        W_ori = int(W_ori + 0.5)
        # EN: Height of the strip that contains the subtitle
        # VI: Chiều cao của dải chứa phụ đề
        split_h = _split_h_for_mask(calc_mask)
        inpaint_area = get_inpaint_area_by_mask(W_ori, H_ori, split_h, calc_mask, multiple=16, padding=48)
        frames_hr = [f.copy() for f in input_frames]
        comps = {}
        inpainted_frames = []

        for k in range(len(inpaint_area)):
            y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
            area_mask = calc_mask[y1_a:y2_a, x1_a:x2_a]
            comps[k] = _run_sttn_region_adaptive(self.inpaint, frames_hr, area_mask, y1_a, y2_a, x1_a, x2_a)

        if inpaint_area:
            feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4
            for j in range(len(frames_hr)):
                frame = frames_hr[j]
                if is_mask_list:
                    m_j = input_mask[min(j, len(input_mask) - 1)]
                    cur_mask = m_j[:, :, None] if m_j.ndim == 2 else m_j
                else:
                    cur_mask = calc_mask

                for k in range(len(inpaint_area)):
                    comp = comps[k][j].astype(np.uint8)
                    mask_area = cur_mask[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3]]
                    
                    use_poisson = False
                    if hasattr(config, 'poissonBlending'):
                        use_poisson = config.poissonBlending.value
                    method = 'poisson' if use_poisson else 'feather'
                    
                    original_crop = frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=feather_px)
                    frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :] = blended
                inpainted_frames.append(frame)
        else:
            inpainted_frames = frames_hr
        return inpainted_frames

    @staticmethod
    def read_mask(path):
        img = cv2.imread(path, 0)
        ret, img = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
        img = img[:, :, None]
        return img

    def get_ref_index(self, neighbor_ids, length):
        """
        EN: Choose reference frames spread over the whole video.
        VI: Chọn các khung tham chiếu trải đều trên video.
        """
        ref_index = []
        for i in range(0, length, self.ref_length):
            # EN: Skip frames that are already used as neighbours
            # VI: Bỏ qua khung đã được dùng làm khung lân cận
            if i not in neighbor_ids:
                ref_index.append(i)
        return ref_index

    def inpaint(self, frames: List[np.ndarray]):
        """
        EN: Fill the masked area with STTN.
        VI: Dùng STTN để lấp vùng bị che bởi mặt nạ.
        """
        frame_length = len(frames)
        # EN: Convert the frames to tensors and scale them to [-1, 1]
        # VI: Đổi khung hình thành tensor và đưa về khoảng [-1, 1]
        feats = _to_tensors(frames).unsqueeze(0) * 2 - 1
        feats = feats.to(self.device)
        # Tích lũy trung bình có trọng số chuẩn hóa để tránh lệch trọng số ở đầu/cuối cửa sổ trượt
        accum_frames = [None] * frame_length
        accum_weights = [0.0] * frame_length
        # EN: No gradients are needed for prediction. Half precision is 2 to 3 times faster on
        # CUDA CC >= 7.0
        # VI: Khi dự đoán không cần tính gradient. Trên CUDA CC >= 7.0 bật bán chính xác để
        # tăng tốc 2-3 lần
        is_cuda = (getattr(self.device, 'type', '') == 'cuda') or ('cuda' in str(self.device).lower())
        amp_dtype = None
        if is_cuda and torch.cuda.is_available():
            try:
                dev_idx = self.device.index if getattr(self.device, 'index', None) is not None else torch.cuda.current_device()
                cc_major, _ = torch.cuda.get_device_capability(dev_idx)
                if cc_major >= 8 and torch.cuda.is_bf16_supported():
                    amp_dtype = torch.bfloat16
                elif cc_major >= 7:
                    amp_dtype = torch.float16
            except Exception:
                amp_dtype = None
        ctx_amp = torch.amp.autocast('cuda', dtype=amp_dtype) if amp_dtype is not None else torch.inference_mode()
        with torch.no_grad(), ctx_amp:
            b, t, c, h, w = feats.size()
            # EN: The encoder turns frames into features
            # VI: Bộ mã hóa chuyển khung hình thành đặc trưng
            feats = self.model.encoder(feats.view(t, c, h, w))
            _, c_feat, feat_h, feat_w = feats.size()
            feats = feats.view(1, t, c_feat, feat_h, feat_w)
            # EN: Move through the video in steps of neighbor_stride
            # VI: Duyệt video theo bước neighbor_stride
            for f in range(0, frame_length, self.neighbor_stride):
                neighbor_ids = [i for i in range(max(0, f - self.neighbor_stride), min(frame_length, f + self.neighbor_stride + 1))]
                ref_ids = self.get_ref_index(neighbor_ids, frame_length)
                # EN: The transformer fills the features, then the decoder turns them back
                # into images
                # VI: Transformer điền đặc trưng còn thiếu, sau đó bộ giải mã chuyển lại thành
                # ảnh
                pred_feat = self.model.infer(feats[0, neighbor_ids + ref_ids, :, :, :])
                pred_img = torch.tanh(self.model.decoder(pred_feat[:len(neighbor_ids), :, :, :]))
                # EN: Back to pixel values from 0 to 255
                # VI: Đưa về giá trị điểm ảnh từ 0 đến 255
                pred_img = (pred_img + 1) / 2
                pred_img = pred_img.float().cpu().permute(0, 2, 3, 1).numpy() * 255
                # Cộng dồn theo trọng số tam giác theo khoảng cách tới tâm f
                stride_denom = max(1, self.neighbor_stride)
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    w = max(0.25, 1.0 - 0.5 * abs(idx - f) / float(stride_denom))
                    safe_pred = np.clip(np.nan_to_num(pred_img[i], nan=0.0, posinf=255.0, neginf=0.0), 0, 255).astype(np.uint8)
                    img = cv2.cvtColor(safe_pred, cv2.COLOR_RGB2BGR).astype(np.float32)
                    if accum_frames[idx] is None:
                        accum_frames[idx] = img * w
                    else:
                        accum_frames[idx] += img * w
                    accum_weights[idx] += w
        comp_frames = [
            np.clip(accum_frames[i] / max(accum_weights[i], 1e-5), 0, 255).astype(np.uint8)
            if accum_frames[i] is not None else None
            for i in range(frame_length)
        ]
        return comp_frames


class STTNAutoInpaint:

    def _inpaint_region_with_oom_recovery(self, frame_list):
        """Thực thi phục hồi vùng khung hình và tự động chia đôi lô nếu gặp tràn bộ nhớ."""
        try:
            return self.sttn_inpaint.inpaint(frame_list)
        except Exception as exc:
            err_lower = str(exc).lower()
            is_oom = isinstance(exc, MemoryError) or "out of memory" in err_lower or "unable to allocate" in err_lower
            if not is_oom:
                raise
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if len(frame_list) > 2:
                mid = len(frame_list) // 2
                left = self._inpaint_region_with_oom_recovery(frame_list[:mid])
                right = self._inpaint_region_with_oom_recovery(frame_list[mid:])
                return list(left) + list(right)
            raise

    @staticmethod
    def _refine_sttn_chunk_residual(
        orig_crops_by_k,
        frames_hr,
        frame_masks,
        inpaint_area,
        input_sub_remover,
        feather_px: int = 4,
        active_frame_flags=None,
    ):
        """Hậu kiểm định kỳ trên đúng vùng mặt nạ sau STTN; chỉ sửa cục bộ khi thực sự còn sót nét chữ."""
        if input_sub_remover is None:
            return
        try:
            from src.core.quality import residual_text_score
        except Exception:
            return

        lama_engine = getattr(input_sub_remover, '_lama_inpaint_override', None)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        prot_areas = getattr(input_sub_remover, 'protected_areas', None)
        for k, (y1_a, y2_a, x1_a, x2_a) in enumerate(inpaint_area):
            orig_list = orig_crops_by_k.get(k, [])
            total_j = min(len(frames_hr), len(orig_list), len(frame_masks))
            if total_j == 0:
                continue

            # Kiểm tra mỗi 4 khung (và khung cuối) chỉ trên các khung thuộc đoạn hoạt động
            sample_indices = [
                j_i for j_i in range(0, total_j, 4)
                if active_frame_flags is None or active_frame_flags[j_i]
            ]
            if (total_j - 1) not in sample_indices and (active_frame_flags is None or active_frame_flags[total_j - 1]):
                sample_indices.append(total_j - 1)

            dirty_indices = set()
            ring_k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            ring_k19 = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))

            def _measure_ghost_luma(img_crop: np.ndarray, m_2d: np.ndarray, by1: int, by2: int, bx1: int, bx2: int):
                sub_m = (m_2d[by1:by2, bx1:bx2] > 0.5).astype(np.uint8)
                if not np.any(sub_m > 0):
                    return 0.0, 0.0, 0.0
                ring = cv2.subtract(cv2.dilate(sub_m, ring_k19), cv2.dilate(sub_m, ring_k7)) > 0
                if not np.any(ring):
                    return 0.0, 0.0, 0.0
                sub_img = img_crop[by1:by2, bx1:bx2]
                g_sub = cv2.cvtColor(sub_img, cv2.COLOR_BGR2GRAY).astype(np.float32) if sub_img.ndim == 3 else sub_img.astype(np.float32)
                in_vals = g_sub[sub_m > 0]
                ring_vals = g_sub[ring]
                ghost_diff = abs(float(np.mean(in_vals)) - float(np.mean(ring_vals)))
                return ghost_diff, float(np.std(in_vals)), float(np.std(ring_vals))

            def _check_dirty(j_idx: int):
                if active_frame_flags is not None and not active_frame_flags[j_idx]:
                    return None
                cur_m = frame_masks[j_idx][y1_a:y2_a, x1_a:x2_a]
                m_2d = cur_m[:, :, 0] if cur_m.ndim == 3 else cur_m
                ys, xs = np.where(m_2d > 0.1)
                if len(ys) < 64:
                    return None
                ch, cw = m_2d.shape[:2]
                by1, by2 = max(0, int(ys.min()) - 4), min(ch, int(ys.max()) + 5)
                bx1, bx2 = max(0, int(xs.min()) - 4), min(cw, int(xs.max()) + 5)
                inp_box = frames_hr[j_idx][y1_a + by1:y1_a + by2, x1_a + bx1:x1_a + bx2, :]
                orig_box = orig_list[j_idx][by1:by2, bx1:bx2, :]
                score_inp = residual_text_score(inp_box)
                score_orig = residual_text_score(orig_box)
                ghost_diff, std_in, std_ring = _measure_ghost_luma(
                    frames_hr[j_idx][y1_a:y2_a, x1_a:x2_a, :], m_2d, by1, by2, bx1, bx2
                )
                edge_dirty = (score_inp is not None and score_orig is not None and score_inp > 0.045 and score_inp >= score_orig * 0.45)
                luma_dirty = (ghost_diff > 20.0) or (std_in > max(18.0, std_ring * 1.75) and ghost_diff > 10.0)
                if edge_dirty or luma_dirty:
                    return (by1, by2, bx1, bx2, float(score_inp or 0.0), float(ghost_diff), m_2d)
                return None

            cached_dirty = {}
            for j_s in sample_indices:
                info_d = _check_dirty(j_s)
                if info_d is not None:
                    dirty_indices.add(j_s)
                    cached_dirty[j_s] = info_d
                    for nb in (j_s - 2, j_s - 1, j_s + 1, j_s + 2):
                        if 0 <= nb < total_j and nb not in dirty_indices:
                            nb_info = _check_dirty(nb)
                            if nb_info is not None:
                                dirty_indices.add(nb)
                                cached_dirty[nb] = nb_info

            for j in sorted(dirty_indices):
                by1, by2, bx1, bx2, score_inp, ghost_old, m_2d = cached_dirty[j]
                if lama_engine is None:
                    try:
                        lama_engine = getattr(input_sub_remover, 'lama_inpaint', None)
                    except Exception:
                        return
                if lama_engine is None or not hasattr(lama_engine, 'inpaint'):
                    return
                ch, cw = m_2d.shape[:2]
                ry1, ry2 = max(0, by1 - 48), min(ch, by2 + 48)
                rx1, rx2 = max(0, bx1 - 48), min(cw, bx2 + 48)
                dilated_roi = cv2.dilate((m_2d[ry1:ry2, rx1:rx2] > 0.1).astype(np.uint8) * 255, kernel, iterations=1)
                if prot_areas:
                    for pa in prot_areas:
                        if len(pa) < 4:
                            continue
                        py1, py2, px1, px2 = int(pa[0]) - (y1_a + ry1), int(pa[1]) - (y1_a + ry1), int(pa[2]) - (x1_a + rx1), int(pa[3]) - (x1_a + rx1)
                        iy1, iy2 = max(0, py1), min(ry2 - ry1, py2)
                        ix1, ix2 = max(0, px1), min(rx2 - rx1, px2)
                        if iy1 < iy2 and ix1 < ix2:
                            dilated_roi[iy1:iy2, ix1:ix2] = 0
                if not np.any(dilated_roi > 0):
                    continue
                orig_roi = orig_list[j][ry1:ry2, rx1:rx2, :]
                try:
                    retry_roi = lama_engine.inpaint(orig_roi, dilated_roi)
                except Exception:
                    continue
                if retry_roi is None or retry_roi.shape != orig_roi.shape:
                    continue
                blended_roi = blend_inpaint(
                    frames_hr[j][y1_a + ry1:y1_a + ry2, x1_a + rx1:x1_a + rx2, :],
                    retry_roi,
                    dilated_roi.astype(np.float32) / 255.0,
                    method='feather',
                    feather_pixels=feather_px,
                )
                sub_new = blended_roi[(by1 - ry1):(by2 - ry1), (bx1 - rx1):(bx2 - rx1), :]
                score_new = residual_text_score(sub_new)
                ghost_new, _, _ = _measure_ghost_luma(
                    blended_roi, m_2d[ry1:ry2, rx1:rx2], by1 - ry1, by2 - ry1, bx1 - rx1, bx2 - rx1
                )
                improved_edge = (score_new is not None and score_inp > 0.0 and score_new < score_inp * 0.90)
                improved_luma = (ghost_old > 0.0 and ghost_new < ghost_old * 0.80)
                if improved_edge or improved_luma:
                    frames_hr[j][y1_a + ry1:y1_a + ry2, x1_a + rx1:x1_a + rx2, :] = blended_roi

    def read_frame_info_from_video(self):
        # Sử dụng hàm đọc luồng thuần phần mềm để tránh lỗi bộ đệm HWAccel
        from src.core.tools.common_tools import open_capture_no_hwaccel
        reader = open_capture_no_hwaccel(self.video_path)
        frame_info = {
            'W_ori': int(reader.get(cv2.CAP_PROP_FRAME_WIDTH) + 0.5),
            'H_ori': int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT) + 0.5),
            'fps': reader.get(cv2.CAP_PROP_FPS),
            'len': int(reader.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5)
        }
        return reader, frame_info

    def __init__(self, device, model_path, video_path, mask_path=None, clip_gap=None):
        self.sttn_inpaint = STTNInpaint(device, model_path)
        self.video_path = video_path
        self.mask_path = mask_path
        self.video_out_path = os.path.join(
            os.path.dirname(os.path.abspath(self.video_path)),
            f"{os.path.basename(self.video_path).rsplit('.', 1)[0]}_no_sub.mp4"
        )
        # EN: Maximum number of frames loaded at once
        # VI: Số khung hình tối đa nạp trong một lần
        if clip_gap is None:
            self.clip_gap = config.getSttnMaxLoadNum()
        else:
            self.clip_gap = clip_gap

    def __call__(self, input_mask=None, input_sub_remover=None, tbar=None):
        reader = None
        prefetcher = None
        writer = None
        try:
            reader, frame_info = self.read_frame_info_from_video()
            # EN: Frames are read ahead, so reading and prediction overlap
            # VI: Đọc trước khung hình để việc đọc và dự đoán chạy gối nhau
            prefetcher = FramePrefetcher(reader)
            if input_sub_remover is not None:
                ab_sections = input_sub_remover.ab_sections
                
                writer = input_sub_remover.video_writer
            else:
                ab_sections = None
                writer = cv2.VideoWriter(self.video_out_path, cv2.VideoWriter_fourcc(*"mp4v"), frame_info['fps'], (frame_info['W_ori'], frame_info['H_ori']))
            

            # ===== Xử lý mask: Hỗ trợ cả mask tĩnh (ndarray), mask động per-frame (dict np.ndarray), và toạ độ động (dict list) =====
            is_per_frame_mask = isinstance(input_mask, dict)
            is_coord_dict = is_per_frame_mask and len(input_mask) > 0 and isinstance(next(iter(input_mask.values())), list)
            
            if is_coord_dict:
                if not input_mask:
                    # Dict rỗng: không có đối tượng nào, ghi video gốc không thay đổi
                    while True:
                        success, image = prefetcher.read()
                        if not success:
                            break
                        writer.write(image)
                        if input_sub_remover is not None and tbar is not None:
                            input_sub_remover.update_progress(tbar, increment=1)
                    prefetcher.release()
                    return
                # Tạo union mask (chỉ để lấy inpaint_area chung cho STTN crop frames)
                union_mask = np.zeros((frame_info['H_ori'], frame_info['W_ori'], 1), dtype=np.float32)
                for fno, coords in input_mask.items():
                    for area in coords:
                        if area is None:
                            continue
                        if isinstance(area, np.ndarray) and area.ndim == 2 and area.shape[0] >= 3:
                            xmin = int(np.min(area[:, 0]))
                            xmax = int(np.max(area[:, 0]))
                            ymin = int(np.min(area[:, 1]))
                            ymax = int(np.max(area[:, 1]))
                        elif isinstance(area, (tuple, list)) and len(area) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in area[:4]):
                            xmin, xmax, ymin, ymax = [int(v) for v in area[:4]]
                        elif isinstance(area, (tuple, list)) and len(area) >= 3 and all(isinstance(pt, (tuple, list, np.ndarray)) and len(pt) >= 2 for pt in area):
                            pts = np.asarray(area, dtype=np.float32)
                            xmin = int(np.min(pts[:, 0]))
                            xmax = int(np.max(pts[:, 0]))
                            ymin = int(np.min(pts[:, 1]))
                            ymax = int(np.max(pts[:, 1]))
                        else:
                            continue

                        # Padding an toàn cho union mask
                        padding = 32
                        if hasattr(config, 'maskDilation'):
                            padding += config.maskDilation.value
                        y1 = max(0, int(ymin) - padding)
                        y2 = min(frame_info['H_ori'], int(ymax) + padding)
                        x1 = max(0, int(xmin) - padding)
                        x2 = min(frame_info['W_ori'], int(xmax) + padding)
                        union_mask[y1:y2, x1:x2] = 255.0
                mask = union_mask
                zero_mask = np.zeros_like(mask)
            elif is_per_frame_mask:
                if not input_mask:
                    # Dict rỗng: không có đối tượng nào, ghi video gốc không thay đổi
                    while True:
                        success, image = prefetcher.read()
                        if not success:
                            break
                        writer.write(image)
                        if input_sub_remover is not None and tbar is not None:
                            input_sub_remover.update_progress(tbar, increment=1)
                    prefetcher.release()
                    return
                # Tạo union mask từ tất cả per-frame masks để tính inpaint_area chung
                union_mask = None
                for fno, fmask in input_mask.items():
                    m = fmask
                    if m.ndim == 2:
                        m = m[:, :, None]
                    if union_mask is None:
                        union_mask = m.copy().astype(np.float32)
                    else:
                        union_mask = np.maximum(union_mask, m.astype(np.float32))
                mask = union_mask
                # Tạo zero mask để dùng cho các frame không có tracked object
                zero_mask = np.zeros_like(mask)
            elif input_mask is None:
                mask = self.sttn_inpaint.read_mask(self.mask_path)
            else:
                mask = input_mask
                if mask.ndim == 2:
                    mask = mask[:, :, None]

            # Tính toán chiều cao vùng crop tối ưu dựa trên kích thước thật của mặt nạ phụ đề
            # Tránh việc cắt vùng quá lớn (cố định 360px) gây quá tải VRAM và làm chậm STTN Transformer
            split_h = _split_h_for_mask(mask)

            # EN: Regions to repair. STTN needs sizes divisible by 16, with a 48 px margin for
            # context
            # VI: Các vùng cần sửa. STTN yêu cầu kích thước là bội số của 16, mở rộng lề ngữ
            # cảnh 48px
            inpaint_area = get_inpaint_area_by_mask(frame_info['W_ori'], frame_info['H_ori'], split_h, mask, multiple=16, padding=48)
            # Điều chỉnh clip_gap theo VRAM GPU và RAM hệ thống để tránh tràn bộ nhớ
            effective_clip_gap = self.clip_gap
            vram_mb = HardwareAccelerator.instance().get_available_vram_mb()
            if vram_mb > 0:
                bytes_per_frame = frame_info['W_ori'] * frame_info['H_ori'] * 12
                max_frames_by_vram = int(vram_mb * 1024 * 1024 / bytes_per_frame)
                max_frames_by_vram = max(max_frames_by_vram, 10)
                effective_clip_gap = min(effective_clip_gap, max_frames_by_vram)
                if effective_clip_gap < self.clip_gap:
                    tqdm.write(f'GPU VRAM: {vram_mb:.0f}MB, adjusting clip_gap: {self.clip_gap} -> {effective_clip_gap}')
            try:
                import psutil
                avail_ram = int(psutil.virtual_memory().available)
                frame_bgr_bytes = max(1, int(frame_info['W_ori']) * int(frame_info['H_ori']) * 3)
                # Giới hạn lô khung hình trong RAM tối đa khoảng 15% lượng RAM còn trống
                max_frames_by_ram = max(10, int((avail_ram * 0.15) / frame_bgr_bytes))
                if max_frames_by_ram < effective_clip_gap:
                    tqdm.write(f'RAM trống: {avail_ram / (1024 ** 2):.0f}MB, điều chỉnh kích thước lô: {effective_clip_gap} -> {max_frames_by_ram}')
                    effective_clip_gap = max_frames_by_ram
            except Exception:
                pass
            # EN: Number of batches needed for the whole video
            # VI: Số lượt cần để xử lý hết video
            rec_time = frame_info['len'] // effective_clip_gap if frame_info['len'] % effective_clip_gap == 0 else frame_info['len'] // effective_clip_gap + 1
            for i in range(rec_time):
                start_f = i * effective_clip_gap
                end_f = min((i + 1) * effective_clip_gap, frame_info['len'])
                tqdm.write(f'Processing: {start_f + 1} - {end_f} / Total: {frame_info["len"]}')
                
                frames_hr = []
                comps = {}
                frame_indices = []  # Lưu lại chỉ số frame thực tế bắt đầu từ 1 cho mỗi frame đọc được

                valid_frames_count = 0
                for j in range(start_f, end_f):
                    success, image = prefetcher.read()
                    if not success:
                        print(f"Warning: Failed to read frame {j}.")
                        break
                    frames_hr.append(image)
                    frame_indices.append(j + 1)  # ObjectTracker dùng 1-indexed
                    valid_frames_count += 1

                if valid_frames_count == 0:
                    print(f"Warning: No valid frames found in range {start_f+1}-{end_f}. Skipping this segment.")
                    continue

                # Kiểm tra nhanh xem lô hiện tại có ít nhất 1 khung thực sự chứa chữ cần xóa không
                active_indices = [
                    idx for idx in range(valid_frames_count)
                    if is_frame_number_in_ab_sections(start_f + idx, ab_sections)
                ]
                if is_coord_dict or is_per_frame_mask:
                    if is_coord_dict:
                        chunk_has_target = any(
                            bool(input_mask.get(frame_indices[idx])) for idx in active_indices
                            if idx < len(frame_indices)
                        )
                    else:
                        chunk_has_target = any(
                            (input_mask.get(frame_indices[idx]) is not None and bool(np.any(input_mask.get(frame_indices[idx]) > 0.05)))
                            for idx in active_indices
                            if idx < len(frame_indices)
                        )
                    if not chunk_has_target:
                        for frame in frames_hr:
                            writer.write(frame)
                            if input_sub_remover is not None:
                                if tbar is not None:
                                    input_sub_remover.update_progress(tbar, increment=1)
                                if input_sub_remover.gui_mode:
                                    input_sub_remover.update_preview_with_comp(None, frame)
                        del frames_hr
                        continue

                # Tính lát cắt tối ưu riêng theo đúng mặt nạ của lô hiện tại (giảm số lát dư thừa)
                chunk_inpaint_area = inpaint_area
                chunk_mask_u = mask
                if is_coord_dict:
                    c_union = np.zeros((frame_info['H_ori'], frame_info['W_ori'], 1), dtype=np.float32)
                    c_pad = 16 + (config.maskDilation.value if hasattr(config, 'maskDilation') else 8) + (config.maskFeather.value if hasattr(config, 'maskFeather') else 4)
                    for idx in active_indices:
                        if idx >= len(frame_indices):
                            continue
                        for area in (input_mask.get(frame_indices[idx]) or []):
                            if area is None:
                                continue
                            if isinstance(area, np.ndarray) and area.ndim == 2 and area.shape[0] >= 3:
                                ax1, ax2 = int(np.min(area[:, 0])), int(np.max(area[:, 0]))
                                ay1, ay2 = int(np.min(area[:, 1])), int(np.max(area[:, 1]))
                            elif isinstance(area, (tuple, list)) and len(area) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in area[:4]):
                                ax1, ax2, ay1, ay2 = [int(v) for v in area[:4]]
                            elif isinstance(area, (tuple, list)) and len(area) >= 3 and all(isinstance(pt, (tuple, list, np.ndarray)) and len(pt) >= 2 for pt in area):
                                pts = np.asarray(area, dtype=np.float32)
                                ax1, ax2 = int(np.min(pts[:, 0])), int(np.max(pts[:, 0]))
                                ay1, ay2 = int(np.min(pts[:, 1])), int(np.max(pts[:, 1]))
                            else:
                                continue
                            c_union[
                                max(0, ay1 - c_pad):min(frame_info['H_ori'], ay2 + c_pad),
                                max(0, ax1 - c_pad):min(frame_info['W_ori'], ax2 + c_pad),
                            ] = 255.0
                    if np.any(c_union > 0):
                        chunk_mask_u = c_union
                        c_split_h = _split_h_for_mask(c_union)
                        cand_areas = get_inpaint_area_by_mask(frame_info['W_ori'], frame_info['H_ori'], c_split_h, c_union, multiple=16, padding=32)
                        if cand_areas:
                            chunk_inpaint_area = cand_areas

                active_frames_hr = [frames_hr[idx] for idx in active_indices]
                scene_segments = detect_scene_cuts_in_frames(active_frames_hr) if active_frames_hr else []

                if chunk_inpaint_area and valid_frames_count > 0:
                    processed_frames_map = {}
                    processed_idx = 0
                    for j in range(start_f, end_f):
                        if j - start_f < valid_frames_count and is_frame_number_in_ab_sections(j, ab_sections):
                            processed_frames_map[j - start_f] = processed_idx
                            processed_idx += 1

                    feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4
                    use_temporal_smooth = bool(getattr(config, 'temporalSmoothing', None) and config.temporalSmoothing.value and valid_frames_count > 1)
                    smooth_radius = getattr(config.temporalSmoothingRadius, 'value', 2) if hasattr(config, 'temporalSmoothingRadius') else 2
                    orig_crops_by_k = {k: [] for k in range(len(chunk_inpaint_area))}
                    frame_masks = []
                    has_active_mask_px = []

                    # 1. Thu thập mặt nạ và ảnh gốc trước khi đắp nền thật hoặc gọi STTN
                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        if is_coord_dict:
                            cur_frame_no = frame_indices[j] if j < len(frame_indices) else -1
                            coords = input_mask.get(cur_frame_no, [])
                            if len(coords) > 0:
                                if input_sub_remover is not None:
                                    cur_mask = input_sub_remover.get_mask(frame, coords)
                                else:
                                    from src.core.tools.inpaint_tools import create_mask
                                    cur_mask = create_mask((frame_info['H_ori'], frame_info['W_ori']), coords)
                            else:
                                cur_mask = zero_mask
                            if cur_mask.ndim == 2:
                                cur_mask = cur_mask[:, :, None]
                        elif is_per_frame_mask:
                            cur_frame_no = frame_indices[j] if j < len(frame_indices) else -1
                            cur_mask = input_mask.get(cur_frame_no, zero_mask)
                            if cur_mask.ndim == 2:
                                cur_mask = cur_mask[:, :, None]
                        else:
                            cur_mask = mask

                        frame_masks.append(cur_mask)
                        has_px = (j in processed_frames_map) and (cur_mask is not zero_mask) and bool(np.any(cur_mask > 0.05))
                        has_active_mask_px.append(has_px)
                        for k in range(len(chunk_inpaint_area)):
                            orig_crops_by_k[k].append(
                                frame[chunk_inpaint_area[k][0]:chunk_inpaint_area[k][1], chunk_inpaint_area[k][2]:chunk_inpaint_area[k][3], :].copy()
                            )

                    # 2. Ổn định mặt nạ giữa các khung liên tiếp cùng câu phụ đề (IoU >= 0.65)
                    if is_coord_dict and valid_frames_count > 1:
                        def _coords_bbox(c_list):
                            xs1, ys1, xs2, ys2 = [], [], [], []
                            for a in (c_list or []):
                                if isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[0] >= 3:
                                    xs1.append(int(np.min(a[:, 0]))); xs2.append(int(np.max(a[:, 0])))
                                    ys1.append(int(np.min(a[:, 1]))); ys2.append(int(np.max(a[:, 1])))
                                elif isinstance(a, (tuple, list)) and len(a) >= 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in a[:4]):
                                    xs1.append(int(a[0])); xs2.append(int(a[1])); ys1.append(int(a[2])); ys2.append(int(a[3]))
                            if not xs1:
                                return None
                            return (min(xs1), min(ys1), max(xs2), max(ys2))

                        def _box_iou(b1, b2):
                            if b1 is None or b2 is None:
                                return 0.0
                            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                            if ix2 <= ix1 or iy2 <= iy1:
                                return 0.0
                            inter = float((ix2 - ix1) * (iy2 - iy1))
                            a1 = float(max(1, (b1[2] - b1[0]) * (b1[3] - b1[1])))
                            a2 = float(max(1, (b2[2] - b2[0]) * (b2[3] - b2[1])))
                            return inter / max(1.0, a1 + a2 - inter)

                        frame_bboxes = [
                            _coords_bbox(input_mask.get(frame_indices[j] if j < len(frame_indices) else -1, []))
                            for j in range(valid_frames_count)
                        ]
                        stab_masks = list(frame_masks)
                        for seg_s, seg_e in scene_segments:
                            for p_idx in range(seg_s, seg_e):
                                if p_idx >= len(active_indices):
                                    break
                                j = active_indices[p_idx]
                                if not has_active_mask_px[j]:
                                    continue
                                merged_m = frame_masks[j].copy()
                                for nb_p in (p_idx - 1, p_idx + 1):
                                    if seg_s <= nb_p < seg_e and nb_p < len(active_indices):
                                        nb_j = active_indices[nb_p]
                                        if has_active_mask_px[nb_j] and _box_iou(frame_bboxes[j], frame_bboxes[nb_j]) >= 0.65:
                                            merged_m = np.maximum(merged_m, frame_masks[nb_j] * 0.98)
                                stab_masks[j] = merged_m
                        frame_masks = stab_masks

                    # 3. Đắp nền thật từ khung sạch kề cạnh trước khi quyết định có cần chạy STTN không
                    residual_by_k = {}
                    recovered_by_k = {}
                    plates = getattr(input_sub_remover, 'clean_plates', None)
                    if isinstance(plates, CleanPlateSource) and any(has_active_mask_px):
                        plate_masks = list(frame_masks)
                        for j in range(valid_frames_count):
                            if has_active_mask_px[j]:
                                filled_frame, plate_masks[j] = plates.fill(frames_hr[j], frame_masks[j], frame_indices[j])
                                if filled_frame is not frames_hr[j]:
                                    # Ghi tại chỗ vì danh sách khung hoạt động đang dùng chung mảng này.
                                    frames_hr[j][:] = filled_frame
                        if any(a is not b for a, b in zip(plate_masks, frame_masks)):
                            for k, (y1_a, y2_a, x1_a, x2_a) in enumerate(chunk_inpaint_area):
                                recovered_by_k[k] = [f[y1_a:y2_a, x1_a:x2_a].copy() for f in frames_hr]
                                residual_by_k[k] = [
                                    (m[..., 0] if m.ndim == 3 else m)[y1_a:y2_a, x1_a:x2_a] for m in plate_masks
                                ]
                    if valid_frames_count >= 3 and any(has_active_mask_px):
                        try:
                            from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background
                            for k in range(len(chunk_inpaint_area)):
                                y1_a, y2_a, x1_a, x2_a = chunk_inpaint_area[k]
                                k_masks = residual_by_k.get(k) or [
                                    (frame_masks[j][y1_a:y2_a, x1_a:x2_a, 0] if frame_masks[j].ndim == 3 else frame_masks[j][y1_a:y2_a, x1_a:x2_a])
                                    for j in range(valid_frames_count)
                                ]
                                restored_k, res_masks_k, restored_ratio = expose_true_background(recovered_by_k.get(k, orig_crops_by_k[k]), k_masks)
                                if restored_ratio > 0.0:
                                    residual_by_k[k] = res_masks_k
                                    recovered_by_k[k] = restored_k
                                    for j in range(valid_frames_count):
                                        if has_active_mask_px[j] and j in processed_frames_map:
                                            filled = (k_masks[j] > 0.05) & (res_masks_k[j] <= 0.05)
                                            if np.any(filled):
                                                frames_hr[j][y1_a:y2_a, x1_a:x2_a, :][filled] = restored_k[j][filled]
                        except Exception as exc:
                            tqdm.write(f'Bỏ qua bước lấy nền từ khung lân cận: {exc}')

                    # 4. Chỉ chạy STTN GPU cho các vùng vẫn còn phần mặt nạ chưa lấp sạch từ nền thật
                    for k in range(len(chunk_inpaint_area)):
                        if not active_frames_hr:
                            comps[k] = []
                            continue
                        if k in residual_by_k:
                            need_sttn_k = any(
                                np.any(residual_by_k[k][j_a] > 0.05)
                                for j_a in active_indices
                                if has_active_mask_px[j_a]
                            )
                            if not need_sttn_k:
                                comps[k] = []
                                continue
                        y1_a, y2_a, x1_a, x2_a = chunk_inpaint_area[k]
                        seg_results = []
                        for seg_s, seg_e in scene_segments:
                            seg_hr = active_frames_hr[seg_s:seg_e]
                            area_mask = chunk_mask_u[y1_a:y2_a, x1_a:x2_a]
                            seg_results.extend(
                                _run_sttn_region_adaptive(
                                    self._inpaint_region_with_oom_recovery,
                                    seg_hr,
                                    area_mask,
                                    y1_a,
                                    y2_a,
                                    x1_a,
                                    x2_a,
                                )
                            )
                        comps[k] = seg_results

                    use_poisson = bool(hasattr(config, 'poissonBlending') and config.poissonBlending.value)
                    blend_method = 'poisson' if use_poisson else 'feather'
                    for j in range(valid_frames_count):
                        if has_active_mask_px[j] and j in processed_frames_map:
                            frame = frames_hr[j]
                            cur_mask = frame_masks[j]
                            comp_idx = processed_frames_map[j]
                            for k in range(len(chunk_inpaint_area)):
                                if comps.get(k) and comp_idx < len(comps[k]):
                                    comp = comps[k][comp_idx]
                                    if k in residual_by_k:
                                        mask_area = residual_by_k[k][j]
                                    else:
                                        mask_area = cur_mask[chunk_inpaint_area[k][0]:chunk_inpaint_area[k][1], chunk_inpaint_area[k][2]:chunk_inpaint_area[k][3]]
                                    if not np.any(mask_area > 0.05):
                                        continue
                                    original_crop = frame[chunk_inpaint_area[k][0]:chunk_inpaint_area[k][1], chunk_inpaint_area[k][2]:chunk_inpaint_area[k][3], :]
                                    blended = blend_inpaint(original_crop, comp, mask_area, method=blend_method, feather_pixels=feather_px)
                                    frame[chunk_inpaint_area[k][0]:chunk_inpaint_area[k][1], chunk_inpaint_area[k][2]:chunk_inpaint_area[k][3], :] = blended

                    if use_temporal_smooth and orig_crops_by_k and active_indices and any(has_active_mask_px):
                        # Chỉ làm mịn trên từng đoạn liên tiếp nằm trong A-B và chỉ ghi đè trong mặt nạ của từng khung
                        runs = []
                        run_start = active_indices[0]
                        prev_i = active_indices[0]
                        for idx_a in active_indices[1:]:
                            if idx_a == prev_i + 1:
                                prev_i = idx_a
                            else:
                                runs.append((run_start, prev_i + 1))
                                run_start = prev_i = idx_a
                        runs.append((run_start, prev_i + 1))
                        for r_s, r_e in runs:
                            if (r_e - r_s) <= 1:
                                continue
                            for k in range(len(chunk_inpaint_area)):
                                y1_a, y2_a, x1_a, x2_a = chunk_inpaint_area[k]
                                orig_run = orig_crops_by_k[k][r_s:r_e]
                                inp_run = [frames_hr[j][y1_a:y2_a, x1_a:x2_a, :] for j in range(r_s, r_e)]
                                if k in residual_by_k:
                                    run_masks = residual_by_k[k][r_s:r_e]
                                else:
                                    run_masks = [frame_masks[j][y1_a:y2_a, x1_a:x2_a] for j in range(r_s, r_e)]
                                smoothed_run = apply_temporal_smoothing(orig_run, inp_run, run_masks, radius=smooth_radius)
                                for offset_j, j in enumerate(range(r_s, r_e)):
                                    if has_active_mask_px[j]:
                                        fm_k = frame_masks[j][y1_a:y2_a, x1_a:x2_a]
                                        fm_2d = fm_k[:, :, 0] if fm_k.ndim == 3 else fm_k
                                        px_active = (fm_2d > 0.05)
                                        if np.any(px_active):
                                            frames_hr[j][y1_a:y2_a, x1_a:x2_a, :][px_active] = smoothed_run[offset_j][px_active]

                    self._refine_sttn_chunk_residual(
                        orig_crops_by_k, frames_hr, frame_masks, chunk_inpaint_area, input_sub_remover,
                        feather_px=feather_px, active_frame_flags=has_active_mask_px
                    )

                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        if has_active_mask_px[j]:
                            if input_sub_remover is not None and hasattr(input_sub_remover, 'apply_sharpening_to_inpainted_frame'):
                                for k_s, (y1_a, y2_a, x1_a, x2_a) in enumerate(chunk_inpaint_area):
                                    orig_k = orig_crops_by_k[k_s][j]
                                    inp_k = frame[y1_a:y2_a, x1_a:x2_a, :]
                                    mask_k = residual_by_k[k_s][j] if k_s in residual_by_k else frame_masks[j][y1_a:y2_a, x1_a:x2_a]
                                    if np.any(mask_k > 0.05):
                                        frame[y1_a:y2_a, x1_a:x2_a, :] = input_sub_remover.apply_sharpening_to_inpainted_frame(orig_k, inp_k, mask_k)
                            for k, backgrounds in recovered_by_k.items():
                                if backgrounds[j] is orig_crops_by_k[k][j]:
                                    continue
                                from src.ai_engines.inpaint.temporal_bg_restore import preserve_recovered_pixels
                                y1_a, y2_a, x1_a, x2_a = chunk_inpaint_area[k]
                                roi = np.s_[y1_a:y2_a, x1_a:x2_a]
                                preserve_recovered_pixels(
                                    frame[roi], backgrounds[j], frame_masks[j][roi], residual_by_k[k][j]
                                )
                            prot_areas = getattr(input_sub_remover, 'protected_areas', None) if input_sub_remover is not None else None
                            if prot_areas:
                                h_f, w_f = frame.shape[:2]
                                for pa in prot_areas:
                                    if len(pa) < 4:
                                        continue
                                    py1, py2, px1, px2 = max(0, int(pa[0])), min(h_f, int(pa[1])), max(0, int(pa[2])), min(w_f, int(pa[3]))
                                    for k_p, (y1_a, y2_a, x1_a, x2_a) in enumerate(chunk_inpaint_area):
                                        iy1, iy2 = max(py1, y1_a), min(py2, y2_a)
                                        ix1, ix2 = max(px1, x1_a), min(px2, x2_a)
                                        if iy1 < iy2 and ix1 < ix2:
                                            frame[iy1:iy2, ix1:ix2] = orig_crops_by_k[k_p][j][iy1 - y1_a:iy2 - y1_a, ix1 - x1_a:ix2 - x1_a]
                        writer.write(frame)
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(None, frame)
                    del orig_crops_by_k, frame_masks
                elif valid_frames_count > 0:
                    # EN: No region to repair: write the original frame
                    # VI: Không có vùng cần sửa: ghi thẳng khung gốc
                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        writer.write(frame)
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(None, frame)
                # Chỉ dọn rác định kỳ mỗi 10 lô để tránh đồng bộ khựng GPU liên tục
                del frames_hr, comps
                if (i + 1) % 10 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Lỗi STTN] Quá trình phục hồi nền video gặp sự cố: {e}")
            raise
        finally:
            if prefetcher is not None:
                prefetcher.release()
            elif reader is not None:
                reader.release()
            if writer and input_sub_remover is None:
                writer.release()


if __name__ == '__main__':
    mask_path = '../../test/test.png'
    video_path = '../../test/test.mp4'
    start = time.time()
    sttn_video_inpaint = STTNAutoInpaint(video_path, mask_path, clip_gap=config.getSttnMaxLoadNum())
    sttn_video_inpaint()
    print(f'video generated at {sttn_video_inpaint.video_out_path}')
    print(f'time cost: {time.time() - start}')
