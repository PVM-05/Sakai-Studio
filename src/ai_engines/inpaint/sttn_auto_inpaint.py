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
from src.core.tools.hardware_accelerator import HardwareAccelerator

# 定义图像预处理方式
_to_tensors = transforms.Compose([
    Stack(),  # 将图像堆叠为序列
    ToTorchFormatTensor()  # 将堆叠的图像转化为PyTorch张量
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
):
    """Ghép mượt lưới ô 2D chồng lấn bằng trọng số tuyến tính tránh đường nối."""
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
        stitched.append(np.clip(canvas / np.maximum(weights, 1e-5), 0, 255).astype(np.uint8))
    return stitched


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
        # 1. 创建InpaintGenerator模型实例并装载到选择的设备上
        model = InpaintGenerator().to(self.device)
        # 2. 载入预训练模型的权重，转载模型的状态字典
        model.load_state_dict(torch.load(model_path, map_location='cpu')['netG'])
        # 3. # 将模型设置为评估模式
        model.eval()
        
        # Gỡ bỏ torch.compile trên Windows để tránh bị treo/biên dịch quá lâu lúc khởi động
        self.model = model

        # Không còn hardcode size (xóa resize 640x120)
        
        # 2. 设置相连帧数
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
        # 确定去字幕的垂直高度部分
        split_h = _split_h_for_mask(calc_mask)
        inpaint_area = get_inpaint_area_by_mask(W_ori, H_ori, split_h, calc_mask, multiple=16, padding=48)
        # 初始化帧存储变量
        frames_hr = [f.copy() for f in input_frames]
        comps = {}  # 存放补全后帧的字典
        inpainted_frames = []

        for k in range(len(inpaint_area)):
            y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
            actual_h = y2_a - y1_a
            actual_w = x2_a - x1_a
            area_mask = calc_mask[y1_a:y2_a, x1_a:x2_a]
            if actual_w > 640 or actual_h > 120:
                local_tiles = plan_tiles(area_mask, tile_w=640, tile_h=120, overlap_x=96, overlap_y=32)
                if not local_tiles:
                    local_tiles = [(0, actual_h, 0, actual_w)]
                abs_tiles = [(y1_a + sy, y1_a + ey, x1_a + sx, x1_a + ex) for sy, ey, sx, ex in local_tiles]
                tiles_out = []
                for ty1, ty2, tx1, tx2 in abs_tiles:
                    tile_frames = []
                    for image in frames_hr:
                        crop_tile = image[ty1:ty2, tx1:tx2, :]
                        th, tw = crop_tile.shape[:2]
                        pad_h = max(0, 120 - th)
                        pad_w = max(0, 640 - tw)
                        if pad_h > 0 or pad_w > 0:
                            crop_tile = cv2.copyMakeBorder(crop_tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                        # Truyền thẳng BGR để Stack trong _to_tensors đổi sang RGB đúng 1 lần
                        tile_frames.append(crop_tile)
                    tiles_out.append(self.inpaint(tile_frames))
                comps[k] = _stitch_2d_tiles(tiles_out, abs_tiles, y1_a, x1_a, actual_h, actual_w)
            else:
                frames_scaled = []
                for image in frames_hr:
                    image_crop = image[y1_a:y2_a, x1_a:x2_a, :]
                    pad_w = max(0, 640 - actual_w)
                    pad_h = max(0, 120 - actual_h)
                    if pad_h > 0 or pad_w > 0:
                        image_crop = cv2.copyMakeBorder(image_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                    frames_scaled.append(image_crop)
                raw_comp = self.inpaint(frames_scaled)
                comps[k] = [c[:actual_h, :actual_w] for c in raw_comp]

        # 如果存在去除部分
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
        # 转为binary mask
        ret, img = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
        img = img[:, :, None]
        return img

    def get_ref_index(self, neighbor_ids, length):
        """
        采样整个视频的参考帧
        """
        # 初始化参考帧的索引列表
        ref_index = []
        # 在视频长度范围内根据ref_length逐步迭代
        for i in range(0, length, self.ref_length):
            # 如果当前帧不在近邻帧中
            if i not in neighbor_ids:
                # 将它添加到参考帧列表
                ref_index.append(i)
        # 返回参考帧索引列表
        return ref_index

    def inpaint(self, frames: List[np.ndarray]):
        """
        使用STTN完成空洞填充（空洞即被遮罩的区域）
        """
        frame_length = len(frames)
        # 对帧进行预处理转换为张量，并进行归一化
        feats = _to_tensors(frames).unsqueeze(0) * 2 - 1
        # 把特征张量转移到指定的设备（CPU或GPU）
        feats = feats.to(self.device)
        # Tích lũy trung bình có trọng số chuẩn hóa để tránh lệch trọng số ở đầu/cuối cửa sổ trượt
        accum_frames = [None] * frame_length
        accum_weights = [0.0] * frame_length
        # 统一关闭梯度计算，用于推理阶段节省内存并加速
        with torch.no_grad():
            # 获取特征的形状
            b, t, c, h, w = feats.size()
            # 将处理好的帧通过编码器，产生特征表示
            feats = self.model.encoder(feats.view(t, c, h, w))
            # 获取特征维度信息
            _, c_feat, feat_h, feat_w = feats.size()
            # 调整特征形状以匹配模型的期望输入
            feats = feats.view(1, t, c_feat, feat_h, feat_w)
            # 在设定的邻居帧步幅内循环处理视频
            for f in range(0, frame_length, self.neighbor_stride):
                # 计算邻近帧的ID
                neighbor_ids = [i for i in range(max(0, f - self.neighbor_stride), min(frame_length, f + self.neighbor_stride + 1))]
                # 获取参考帧 the index
                ref_ids = self.get_ref_index(neighbor_ids, frame_length)
                # 通过模型推断特征并传递给解码器以生成完成的帧
                pred_feat = self.model.infer(feats[0, neighbor_ids + ref_ids, :, :, :])
                # 将预测的特征通过解码器生成图片，并应用激活函数tanh
                pred_img = torch.tanh(self.model.decoder(pred_feat[:len(neighbor_ids), :, :, :]))
                # 将结果张量重新缩放到0到255的范围内
                pred_img = (pred_img + 1) / 2
                # 将张量移动回CPU并转为NumPy数组
                pred_img = pred_img.cpu().permute(0, 2, 3, 1).numpy() * 255
                # Cộng dồn theo trọng số tam giác theo khoảng cách tới tâm f
                stride_denom = max(1, self.neighbor_stride)
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    w = max(0.25, 1.0 - 0.5 * abs(idx - f) / float(stride_denom))
                    img = cv2.cvtColor(pred_img[i].astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32)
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
    ):
        """Hậu kiểm vùng cắt vừa xóa bằng STTN; nếu còn sót nét chữ thì tự sửa cục bộ bằng LaMa."""
        if input_sub_remover is None:
            return
        try:
            from src.core.quality import residual_text_score
        except Exception:
            return

        lama_engine = getattr(input_sub_remover, '_lama_inpaint_override', None)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        for k, (y1_a, y2_a, x1_a, x2_a) in enumerate(inpaint_area):
            orig_list = orig_crops_by_k.get(k, [])
            for j in range(min(len(frames_hr), len(orig_list), len(frame_masks))):
                cur_m = frame_masks[j][y1_a:y2_a, x1_a:x2_a]
                m_2d = cur_m[:, :, 0] if cur_m.ndim == 3 else cur_m
                if np.count_nonzero(m_2d > 0.05) < 64:
                    continue
                inp_crop = frames_hr[j][y1_a:y2_a, x1_a:x2_a, :]
                orig_crop = orig_list[j]
                score_inp = residual_text_score(inp_crop)
                score_orig = residual_text_score(orig_crop)
                if score_inp is None or score_orig is None:
                    continue
                if score_inp > 0.045 and score_inp >= score_orig * 0.72:
                    if lama_engine is None:
                        try:
                            lama_engine = getattr(input_sub_remover, 'lama_inpaint', None)
                        except Exception:
                            return
                    if lama_engine is None or not hasattr(lama_engine, 'inpaint'):
                        return
                    dilated_m = cv2.dilate((m_2d > 0.05).astype(np.uint8) * 255, kernel, iterations=1)
                    try:
                        retry_crop = lama_engine.inpaint(orig_crop, dilated_m)
                    except Exception:
                        continue
                    if retry_crop is None or retry_crop.shape != orig_crop.shape:
                        continue
                    blended = blend_inpaint(
                        orig_crop,
                        retry_crop,
                        dilated_m.astype(np.float32) / 255.0,
                        method='feather',
                        feather_pixels=feather_px,
                    )
                    score_new = residual_text_score(blended)
                    if score_new is not None and score_new < score_inp:
                        frames_hr[j][y1_a:y2_a, x1_a:x2_a, :] = blended

    def read_frame_info_from_video(self):
        # Sử dụng hàm đọc luồng thuần phần mềm để tránh lỗi bộ đệm HWAccel
        from src.core.tools.common_tools import open_capture_no_hwaccel
        reader = open_capture_no_hwaccel(self.video_path)
        # 获取视频的宽度, 高度, 帧率和帧数信息并存储在frame_info字典中
        frame_info = {
            'W_ori': int(reader.get(cv2.CAP_PROP_FRAME_WIDTH) + 0.5),  # 视频的原始宽度
            'H_ori': int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT) + 0.5),  # 视频的原始高度
            'fps': reader.get(cv2.CAP_PROP_FPS),  # 视频的帧率
            'len': int(reader.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5)  # 视频的总帧数
        }
        # 返回视频读取对象、帧信息和视频写入对象
        return reader, frame_info

    def __init__(self, device, model_path, video_path, mask_path=None, clip_gap=None):
        # STTNInpaint视频修复实例初始化
        self.sttn_inpaint = STTNInpaint(device, model_path)
        # 视频和掩码路径
        self.video_path = video_path
        self.mask_path = mask_path
        # 设置输出视频文件的路径
        self.video_out_path = os.path.join(
            os.path.dirname(os.path.abspath(self.video_path)),
            f"{os.path.basename(self.video_path).rsplit('.', 1)[0]}_no_sub.mp4"
        )
        # 配置可在一次处理中加载的最大帧数
        if clip_gap is None:
            self.clip_gap = config.getSttnMaxLoadNum()
        else:
            self.clip_gap = clip_gap

    def __call__(self, input_mask=None, input_sub_remover=None, tbar=None):
        reader = None
        prefetcher = None
        writer = None
        try:
            # 读取视频帧信息
            reader, frame_info = self.read_frame_info_from_video()
            # 使用帧预读取，I/O 与推理重叠
            prefetcher = FramePrefetcher(reader)
            if input_sub_remover is not None:
                ab_sections = input_sub_remover.ab_sections
                
                writer = input_sub_remover.video_writer
            else:
                ab_sections = None
                # 创建视频写入对象，用于输出修复后的视频
                writer = cv2.VideoWriter(self.video_out_path, cv2.VideoWriter_fourcc(*"mp4v"), frame_info['fps'], (frame_info['W_ori'], frame_info['H_ori']))
            
            # 分割高度将在后面根据掩码动态计算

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
                # 读取掩码
                mask = self.sttn_inpaint.read_mask(self.mask_path)
            else:
                mask = input_mask
                if mask.ndim == 2:
                    mask = mask[:, :, None]

            # Tính toán chiều cao vùng crop tối ưu dựa trên kích thước thật của mặt nạ phụ đề
            # Tránh việc cắt vùng quá lớn (cố định 360px) gây quá tải VRAM và làm chậm STTN Transformer
            split_h = _split_h_for_mask(mask)

            # 得到修复区域位置 (Yêu cầu STTN: khung bao là bội số của 16, mở rộng lề ngữ cảnh 48px)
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
            # 计算需要迭代修复视频的次数
            rec_time = frame_info['len'] // effective_clip_gap if frame_info['len'] % effective_clip_gap == 0 else frame_info['len'] // effective_clip_gap + 1
            # 遍历每一次的迭代次数
            for i in range(rec_time):
                start_f = i * effective_clip_gap  # 起始帧位置
                end_f = min((i + 1) * effective_clip_gap, frame_info['len'])  # 结束帧位置
                tqdm.write(f'Processing: {start_f + 1} - {end_f} / Total: {frame_info["len"]}')
                
                frames_hr = []  # 高分辨率帧列表
                comps = {}  # 组合字典，用于存储修复后的图像
                frame_indices = []  # Lưu lại chỉ số frame thực tế bắt đầu từ 1 cho mỗi frame đọc được

                # 读取高分辨率帧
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

                # Thu thập chỉ số các khung cần phục hồi và tách ranh giới chuyển cảnh để tránh bóng ma
                active_indices = [
                    idx for idx in range(valid_frames_count)
                    if is_frame_number_in_ab_sections(start_f + idx, ab_sections)
                ]
                active_frames_hr = [frames_hr[idx] for idx in active_indices]
                scene_segments = detect_scene_cuts_in_frames(active_frames_hr) if active_frames_hr else []

                for k in range(len(inpaint_area)):
                    if not active_frames_hr:
                        comps[k] = []
                        continue
                    y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                    actual_h = y2_a - y1_a
                    actual_w = x2_a - x1_a
                    seg_results = []
                    for seg_s, seg_e in scene_segments:
                        seg_hr = active_frames_hr[seg_s:seg_e]
                        area_mask = mask[y1_a:y2_a, x1_a:x2_a]
                        if actual_w > 640 or actual_h > 120:
                            local_tiles = plan_tiles(area_mask, tile_w=640, tile_h=120, overlap_x=96, overlap_y=32)
                            if not local_tiles:
                                local_tiles = [(0, actual_h, 0, actual_w)]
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
                                    # Truyền thẳng BGR để Stack trong _to_tensors đổi sang RGB đúng 1 lần
                                    tile_frames.append(crop_tile)
                                tiles_out.append(self._inpaint_region_with_oom_recovery(tile_frames))
                            seg_results.extend(_stitch_2d_tiles(tiles_out, abs_tiles, y1_a, x1_a, actual_h, actual_w))
                        else:
                            seg_input = []
                            for img in seg_hr:
                                image_crop = img[y1_a:y2_a, x1_a:x2_a, :]
                                pad_h = max(0, 120 - actual_h)
                                pad_w = max(0, 640 - actual_w)
                                if pad_h > 0 or pad_w > 0:
                                    image_crop = cv2.copyMakeBorder(image_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                                seg_input.append(image_crop)
                            raw_seg = self._inpaint_region_with_oom_recovery(seg_input)
                            seg_results.extend([c[:actual_h, :actual_w] for c in raw_seg])
                    comps[k] = seg_results
                
                # 如果有要修复的区域
                if inpaint_area and valid_frames_count > 0:
                    # 创建一个映射，记录哪些帧被处理了以及它们在frames[k]中的索引
                    processed_frames_map = {}
                    processed_idx = 0
                    
                    # 构建映射关系
                    for j in range(start_f, end_f):
                        if j - start_f < valid_frames_count and is_frame_number_in_ab_sections(j, ab_sections):
                            processed_frames_map[j - start_f] = processed_idx
                            processed_idx += 1
                    
                    feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4
                    use_temporal_smooth = bool(getattr(config, 'temporalSmoothing', None) and config.temporalSmoothing.value and valid_frames_count > 1)
                    smooth_radius = getattr(config.temporalSmoothingRadius, 'value', 2) if hasattr(config, 'temporalSmoothingRadius') else 2
                    orig_crops_by_k = {k: [] for k in range(len(inpaint_area))}
                    frame_masks = []

                    # Áp dụng kết quả phục hồi lên từng khung hình (chỉ giữ bản sao vùng crop nhỏ)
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
                        for k in range(len(inpaint_area)):
                            orig_crops_by_k[k].append(
                                frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :].copy()
                            )

                        if j in processed_frames_map:
                            comp_idx = processed_frames_map[j]
                            for k in range(len(inpaint_area)):
                                if comp_idx < len(comps[k]):
                                    comp = comps[k][comp_idx]
                                    mask_area = cur_mask[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3]]
                                    use_poisson = bool(hasattr(config, 'poissonBlending') and config.poissonBlending.value)
                                    method = 'poisson' if use_poisson else 'feather'
                                    original_crop = frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=feather_px)
                                    frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :] = blended

                    if use_temporal_smooth and orig_crops_by_k and active_indices:
                        # Chỉ làm mịn trên từng đoạn liên tiếp nằm trong A-B để không làm biến đổi khung ngoài A-B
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
                            for k in range(len(inpaint_area)):
                                y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                                orig_run = orig_crops_by_k[k][r_s:r_e]
                                inp_run = [frames_hr[j][y1_a:y2_a, x1_a:x2_a, :] for j in range(r_s, r_e)]
                                mask_crop_u = mask[y1_a:y2_a, x1_a:x2_a]
                                smoothed_run = apply_temporal_smoothing(orig_run, inp_run, mask_crop_u, radius=smooth_radius)
                                for offset_j, j in enumerate(range(r_s, r_e)):
                                    frames_hr[j][y1_a:y2_a, x1_a:x2_a, :] = smoothed_run[offset_j]

                    self._refine_sttn_chunk_residual(
                        orig_crops_by_k, frames_hr, frame_masks, inpaint_area, input_sub_remover, feather_px=feather_px
                    )

                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        if input_sub_remover is not None and hasattr(input_sub_remover, 'apply_sharpening_to_inpainted_frame'):
                            frame = input_sub_remover.apply_sharpening_to_inpainted_frame(frame, frame, frame_masks[j])
                        writer.write(frame)
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(None, frame)
                    del orig_crops_by_k, frame_masks
                elif valid_frames_count > 0:
                    # 如果没有要修复的区域，直接写入原帧并更新进度
                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        writer.write(frame)
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(None, frame)
                # 每个chunk处理完后清理GPU缓存
                del frames_hr, comps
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
            if writer:
                writer.release()


if __name__ == '__main__':
    mask_path = '../../test/test.png'
    video_path = '../../test/test.mp4'
    # 记录开始时间
    start = time.time()
    sttn_video_inpaint = STTNAutoInpaint(video_path, mask_path, clip_gap=config.getSttnMaxLoadNum())
    sttn_video_inpaint()
    print(f'video generated at {sttn_video_inpaint.video_out_path}')
    print(f'time cost: {time.time() - start}')
