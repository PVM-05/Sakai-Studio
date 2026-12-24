import gc
import time

import cv2
import numpy as np
import torch
from torchvision import transforms
from typing import List
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.core.config import config
from src.core.tools.core_weights import ensure_weight
from src.ai_engines.inpaint.sttn.network_sttn import InpaintGenerator
from src.ai_engines.inpaint.utils.sttn_utils import Stack, ToTorchFormatTensor
from src.core.tools.inpaint_tools import get_inpaint_area_by_mask, blend_inpaint, detect_scene_cuts_in_frames

# 定义图像预处理方式
_to_tensors = transforms.Compose([
    Stack(),  # 将图像堆叠为序列
    ToTorchFormatTensor()  # 将堆叠的图像转化为PyTorch张量
])

class STTNDetInpaint:
    def __init__(self, device, model_path):
        self.device = device
        # 1. 创建InpaintGenerator模型实例并装载到选择的设备上
        self.model = InpaintGenerator().to(self.device)
        # 2. 载入预训练模型的权重，转载模型的状态字典
        self.model.load_state_dict(torch.load(ensure_weight(model_path), map_location='cpu')['netG'])
        # 3. # 将模型设置为评估模式
        self.model.eval()
        # 模型输入用的宽和高
        self.model_input_width, self.model_input_height = 432, 240
        # 2. 设置相连帧数
        self.neighbor_stride = config.sttnNeighborStride.value
        self.ref_length = config.sttnReferenceLength.value

    def _inpaint_with_scene_and_oom(self, frames: List[np.ndarray], masks: List[np.ndarray]):
        """Tách ranh giới chuyển cảnh và tự chia đôi lô nếu gặp tràn bộ nhớ."""
        if not frames:
            return []
        scene_segments = detect_scene_cuts_in_frames(frames) if len(frames) > 1 else [(0, len(frames))]
        results = []
        for s_idx, e_idx in scene_segments:
            seg_frames = frames[s_idx:e_idx]
            seg_masks = masks[s_idx:e_idx]
            results.extend(self._inpaint_oom_recursive(seg_frames, seg_masks))
        return results

    def _inpaint_oom_recursive(self, frames: List[np.ndarray], masks: List[np.ndarray]):
        try:
            return self.inpaint(frames, masks)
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
            if len(frames) > 2:
                mid = len(frames) // 2
                return self._inpaint_oom_recursive(frames[:mid], masks[:mid]) + self._inpaint_oom_recursive(frames[mid:], masks[mid:])
            raise

    def __call__(self, input_frames: List[np.ndarray], input_mask):
        """
        :param input_frames: 原视频帧
        :param input_mask: 字幕区域mask (numpy array hoặc list các mask per-frame)
        """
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
            ref_mask = input_mask[:, :, None] if input_mask.ndim == 2 else input_mask
            calc_mask = ref_mask

        H_ori, W_ori = calc_mask.shape[:2]
        H_ori = int(H_ori + 0.5)
        W_ori = int(W_ori + 0.5)
        if H_ori > W_ori:
            split_h = int(H_ori * 5 / 9)
        else:
            split_h = int(W_ori * 5 / 18)
        inpaint_area = get_inpaint_area_by_mask(W_ori, H_ori, split_h, calc_mask, multiple=16, padding=48)

        frames_hr = [f.copy() for f in input_frames]
        frames_scaled = {}
        masks_scaled = {}
        comps = {}
        inpainted_frames = []
        for k in range(len(inpaint_area)):
            frames_scaled[k] = []
            masks_scaled[k] = []

        # Cắt đúng theo cả chiều dọc và chiều ngang [ymin:ymax, xmin:xmax] và chuyển BGR -> RGB
        for j in range(len(frames_hr)):
            image = frames_hr[j]
            if is_mask_list:
                m_j = input_mask[min(j, len(input_mask) - 1)]
                cur_mask = m_j[:, :, None] if m_j.ndim == 2 else m_j
            else:
                cur_mask = calc_mask

            for k in range(len(inpaint_area)):
                y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                image_crop = image[y1_a:y2_a, x1_a:x2_a, :]
                mask_crop = cur_mask[y1_a:y2_a, x1_a:x2_a, :]
                image_resize = cv2.resize(image_crop, (self.model_input_width, self.model_input_height), interpolation=cv2.INTER_AREA)
                mask_resize = cv2.resize(mask_crop, (self.model_input_width, self.model_input_height), interpolation=cv2.INTER_NEAREST)
                mask_resize = (mask_resize > 0.1).astype(np.float32)
                frames_scaled[k].append(image_resize)
                masks_scaled[k].append(mask_resize)

        for k in range(len(inpaint_area)):
            has_k_mask = any(np.any(m > 0.05) for m in masks_scaled[k])
            if not has_k_mask:
                comps[k] = [f.copy() for f in frames_scaled[k]]
            else:
                comps[k] = self._inpaint_with_scene_and_oom(frames_scaled[k], masks_scaled[k])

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
                    y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                    actual_h = y2_a - y1_a
                    actual_w = x2_a - x1_a
                    comp = cv2.resize(comps[k][j], (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
                    mask_area = cur_mask[y1_a:y2_a, x1_a:x2_a]
                    use_poisson = bool(hasattr(config, 'poissonBlending') and config.poissonBlending.value)
                    method = 'poisson' if use_poisson else 'feather'
                    original_crop = frame[y1_a:y2_a, x1_a:x2_a, :]
                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=feather_px)
                    frame[y1_a:y2_a, x1_a:x2_a, :] = blended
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

    def inpaint(self, frames: List[np.ndarray], masks: List[np.ndarray]):
        """
        使用STTN完成空洞填充（空洞即被遮罩的区域）
        """
        frame_length = len(frames)
        # 对帧进行预处理转换为张量，并进行归一化
        feats = _to_tensors(frames).unsqueeze(0) * 2 - 1

        # Convert mask to float tensor in range [0.0, 1.0] manually to prevent 255 division bug in ToTorchFormatTensor
        soft_masks = [np.expand_dims(np.array(m).astype(np.float32), 2) for m in masks]
        masks_tensor = torch.from_numpy(np.stack(soft_masks, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).contiguous()

        # 把特征张量转移到指定的设备（CPU或GPU）
        feats, masks_tensor = feats.to(self.device), masks_tensor.to(self.device)
        # Tích lũy trung bình trọng số chuẩn hóa theo khoảng cách tới tâm cửa sổ
        accum_frames = [None] * frame_length
        accum_weights = [0.0] * frame_length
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
        # 统一关闭梯度计算，用于推理阶段节省内存并加速
        with torch.no_grad(), ctx_amp:
            # 将处理好的帧通过编码器，产生特征表示
            feats = self.model.encoder((feats*(1-masks_tensor).float()).view(frame_length, 3, self.model_input_height, self.model_input_width))
            # 获取特征维度信息
            _, c, feat_h, feat_w = feats.size()
            # 调整特征形状以匹配模型的期望输入
            feats = feats.view(1, frame_length, c, feat_h, feat_w)
            # 在设定的邻居帧步幅内循环处理视频
            stride_denom = max(1, self.neighbor_stride)
            for f in range(0, frame_length, self.neighbor_stride):
                # 计算邻近帧 the ID
                neighbor_ids = [i for i in range(max(0, f - self.neighbor_stride), min(frame_length, f + self.neighbor_stride + 1))]
                # 获取参考帧 the index
                ref_ids = self.get_ref_index(neighbor_ids, frame_length)
                # 通过模型推断特征并传递给解码器以生成完成的帧
                pred_feat = self.model.infer(
                    feats[0, neighbor_ids + ref_ids, :, :, :], masks_tensor[0, neighbor_ids + ref_ids, :, :, :])

                # 将预测的特征通过解码器生成图片，并应用激活函数tanh
                pred_img = torch.tanh(self.model.decoder(pred_feat[:len(neighbor_ids), :, :, :]))
                # 将结果张量重新缩放到0到255的范围内（图像像素值）
                pred_img = (pred_img + 1) / 2
                # 将张量移动回CPU并转为NumPy数组
                pred_img = pred_img.float().cpu().permute(0, 2, 3, 1).numpy() * 255
                # Cộng dồn theo trọng số tam giác theo khoảng cách tới tâm f
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    w = max(0.25, 1.0 - 0.5 * abs(idx - f) / float(stride_denom))
                    safe_pred = np.clip(np.nan_to_num(pred_img[i], nan=0.0, posinf=255.0, neginf=0.0), 0, 255).astype(np.uint8)
                    pred_bgr = cv2.cvtColor(safe_pred, cv2.COLOR_RGB2BGR).astype(np.float32)
                    if accum_frames[idx] is None:
                        accum_frames[idx] = pred_bgr * w
                    else:
                        accum_frames[idx] += pred_bgr * w
                    accum_weights[idx] += w
        comp_frames = [
            np.clip(accum_frames[i] / max(accum_weights[i], 1e-5), 0, 255).astype(np.uint8)
            if accum_frames[i] is not None else None
            for i in range(frame_length)
        ]
        return comp_frames
