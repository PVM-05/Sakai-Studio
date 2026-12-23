# -*- coding: utf-8 -*-
import os
import gc
import cv2
import numpy as np
import scipy.ndimage
try:
    from PIL import Image
except ImportError:
    Image = None
from typing import List

try:
    import torch
    import torchvision
    from src.ai_engines.inpaint.video.model.modules.flow_comp_raft import RAFT_bi
    from src.ai_engines.inpaint.video.model.recurrent_flow_completion import RecurrentFlowCompleteNet
    from src.ai_engines.inpaint.video.model.propainter import InpaintGenerator
    from src.ai_engines.inpaint.video.core.utils import to_tensors
    from src.ai_engines.inpaint.video.model.misc import get_device
except ImportError:
    torch = None
    torchvision = None
    RAFT_bi = None
    RecurrentFlowCompleteNet = None
    InpaintGenerator = None
    to_tensors = None
    get_device = None

from src.core.config import config
from src.core.tools.core_weights import ensure_propainter
from src.core.tools.inpaint_tools import get_inpaint_area_by_mask, blend_inpaint, detect_scene_cuts_in_frames
from src.core.tools.model_config import ModelConfig

import warnings

warnings.filterwarnings("ignore")

def binary_mask(mask, th=0.1):
    mask[mask > th] = 1
    mask[mask <= th] = 0
    return mask


def _to_uint8_gray_mask(arr: np.ndarray) -> np.ndarray:
    m = np.asarray(arr)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m.squeeze(2)
    elif m.ndim == 3 and m.shape[2] == 3:
        if m.dtype != np.uint8:
            m = np.clip(m * (255.0 if m.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    if m.dtype != np.uint8 or (m.size > 0 and m.max() <= 1.0):
        m = ((m > 0.1) * 255).astype(np.uint8)
    return m


# read frame-wise masks
def read_mask(mpath, length, size, flow_mask_dilates=8, mask_dilates=5):
    masks_img = []
    masks_dilated = []
    flow_masks = []
    # 如果传入的直接为numpy array
    if isinstance(mpath, np.ndarray):
        masks_img = [Image.fromarray(_to_uint8_gray_mask(mpath))]
    elif isinstance(mpath, (list, tuple)):
        masks_img = [Image.fromarray(_to_uint8_gray_mask(m)) for m in mpath]
    # input single img path
    else:
        if isinstance(mpath, str):
            if mpath.endswith(('jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG')):
                masks_img = [Image.open(mpath)]
        else:
            mnames = sorted(os.listdir(mpath))
            for mp in mnames:
                masks_img.append(Image.open(os.path.join(mpath, mp)))

    for mask_img in masks_img:
        mask_img = np.array(mask_img.convert('L'))

        # Giãn nở nhanh bằng cv2.dilate thay vì scipy.ndimage.binary_dilation
        bin_u8 = binary_mask(mask_img).astype(np.uint8)
        if flow_mask_dilates > 0:
            k_f = np.ones((flow_mask_dilates * 2 + 1, flow_mask_dilates * 2 + 1), np.uint8)
            flow_mask_img = (cv2.dilate(bin_u8, k_f, iterations=1) > 0).astype(np.uint8)
        else:
            flow_mask_img = bin_u8
        flow_masks.append(Image.fromarray(flow_mask_img * 255))

        if mask_dilates > 0:
            k_m = np.ones((mask_dilates * 2 + 1, mask_dilates * 2 + 1), np.uint8)
            mask_img = (cv2.dilate(bin_u8, k_m, iterations=1) > 0).astype(np.uint8)
        else:
            mask_img = bin_u8
        masks_dilated.append(Image.fromarray(mask_img * 255))

    if len(masks_img) == 1 and length > 1:
        flow_masks = flow_masks * length
        masks_dilated = masks_dilated * length
    elif 0 < len(flow_masks) < length:
        flow_masks = flow_masks + [flow_masks[-1]] * (length - len(flow_masks))
        masks_dilated = masks_dilated + [masks_dilated[-1]] * (length - len(masks_dilated))

    return flow_masks, masks_dilated


def extrapolation(video_ori, scale):
    """Prepares the data for video outpainting.
    """
    nFrame = len(video_ori)
    imgW, imgH = video_ori[0].size

    # Defines new FOV.
    imgH_extr = int(scale[0] * imgH)
    imgW_extr = int(scale[1] * imgW)
    imgH_extr = imgH_extr - imgH_extr % 8
    imgW_extr = imgW_extr - imgW_extr % 8
    H_start = int((imgH_extr - imgH) / 2)
    W_start = int((imgW_extr - imgW) / 2)

    # Extrapolates the FOV for video.
    frames = []
    for v in video_ori:
        frame = np.zeros((imgH_extr, imgW_extr, 3), dtype=np.uint8)
        frame[H_start: H_start + imgH, W_start: W_start + imgW, :] = v
        frames.append(Image.fromarray(frame))

    # Generates the mask for missing region.
    masks_dilated = []
    flow_masks = []

    dilate_h = 4 if H_start > 10 else 0
    dilate_w = 4 if W_start > 10 else 0
    mask = np.ones(((imgH_extr, imgW_extr)), dtype=np.uint8)

    mask[H_start + dilate_h: H_start + imgH - dilate_h,
    W_start + dilate_w: W_start + imgW - dilate_w] = 0
    flow_masks.append(Image.fromarray(mask * 255))

    mask[H_start: H_start + imgH, W_start: W_start + imgW] = 0
    masks_dilated.append(Image.fromarray(mask * 255))

    flow_masks = flow_masks * nFrame
    masks_dilated = masks_dilated * nFrame

    return frames, flow_masks, masks_dilated, (imgW_extr, imgH_extr)


def get_ref_index(mid_neighbor_id, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


class PropainterInpaint:
    def __init__(self, device, model_dir, sub_video_length=80, use_fp16=False):
        self.device = device
        self.model_dir = ensure_propainter(model_dir)
        self.use_fp16 = use_fp16
        self.use_half = True if self.use_fp16 else False
        if self.device == torch.device('cpu'):
            self.use_half = False
        # Length of sub-video for long video inference.
        self.sub_video_length = sub_video_length
        # Length of local neighboring frames.'
        self.neighbor_length = 10
        # Mặt nạ truyền vào đã nở sẵn từ get_mask, chỉ nở tối thiểu cho biến hình ảnh và vừa đủ cho RAFT
        self.flow_mask_dilation = 4
        self.mask_dilation = 1
        # Stride of global reference frames
        self.ref_stride = 10
        # Iterations for RAFT inference
        self.raft_iter = 20
        # 设置raft模型
        self.fix_raft = self.init_raft_model()
        # 设置fix_flow模型
        self.fix_flow_complete = self.init_fix_flow_model()
        # 设置inpaint模型
        self.model = self.init_inpaint_model()

    def init_raft_model(self):
        # set up RAFT and flow competition model
        return RAFT_bi(os.path.join(self.model_dir, 'raft-things.pth'), self.device)

    def init_fix_flow_model(self):
        fix_flow_complete_model = RecurrentFlowCompleteNet(
            os.path.join(self.model_dir, 'recurrent_flow_completion.pth'))
        for p in fix_flow_complete_model.parameters():
            p.requires_grad = False
            
        if self.use_half:
            fix_flow_complete_model = fix_flow_complete_model.half()
        fix_flow_complete_model.to(self.device)
        fix_flow_complete_model.eval()
        return fix_flow_complete_model

    def init_inpaint_model(self):
        # set up ProPainter model
        model = InpaintGenerator(model_path=os.path.join(self.model_dir, 'ProPainter.pth'))
        if self.use_half:
            model = model.half()
        model = model.to(self.device).eval()
        return model

    def inpaint(self, frames, mask):
        if not frames:
            return []
        if isinstance(frames[0], np.ndarray):
            if len(frames) >= 4:
                scene_segments = detect_scene_cuts_in_frames(frames)
                if len(scene_segments) > 1:
                    out_frames = []
                    is_mask_seq = isinstance(mask, (list, tuple))
                    for seg_s, seg_e in scene_segments:
                        seg_m = list(mask[seg_s:seg_e]) if is_mask_seq else mask
                        out_frames.extend(self._inpaint_single_scene(frames[seg_s:seg_e], seg_m))
                    return out_frames
        return self._inpaint_single_scene(frames, mask)

    def _inpaint_single_scene(self, frames, mask):
        if not frames:
            return []
        if len(frames) == 1:
            f0 = frames[0]
            if not isinstance(f0, np.ndarray):
                f0 = cv2.cvtColor(np.asarray(f0), cv2.COLOR_RGB2BGR)
            m0 = mask[0] if isinstance(mask, (list, tuple)) and mask else mask
            if m0 is None:
                return [f0.copy()]
            m0_u8 = (m0[:, :, 0] if m0.ndim == 3 else m0)
            m0_u8 = ((m0_u8 > 0.05) if m0_u8.dtype != np.uint8 else (m0_u8 > 0)).astype(np.uint8) * 255
            if not np.any(m0_u8 > 0):
                return [f0.copy()]
            return [cv2.inpaint(f0, m0_u8, 3, cv2.INPAINT_TELEA)]
        if isinstance(frames[0], np.ndarray):
            frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
        size = frames[0].size
        frames_len = len(frames)
        flow_dil = getattr(self, 'flow_mask_dilation', 4)
        flow_masks, masks_dilated = read_mask(mask, frames_len, size,
                                              flow_mask_dilates=flow_dil,
                                              mask_dilates=self.mask_dilation)
        if len(flow_masks) > frames_len:
            flow_masks = flow_masks[:frames_len]
        if len(masks_dilated) > frames_len:
            masks_dilated = masks_dilated[:frames_len]
        w, h = size
        if w <= 720:
            raft_iters = self.raft_iter
        elif w <= 1280:
            raft_iters = min(self.raft_iter, 16)
        else:
            raft_iters = min(self.raft_iter, 12)

        frames_inp = [np.array(f).astype(np.uint8) for f in frames]
        frames = to_tensors()(frames).unsqueeze(0) * 2 - 1
        flow_masks = to_tensors()(flow_masks).unsqueeze(0)
        masks_dilated = to_tensors()(masks_dilated).unsqueeze(0)
        # Đảm bảo kích thước không gian chia hết cho 8 để tránh lỗi lệch kích thước trong RecurrentFlowCompleteNet
        orig_h_p, orig_w_p = frames.shape[-2], frames.shape[-1]
        pad_h_8 = (8 - (orig_h_p % 8)) % 8
        pad_w_8 = (8 - (orig_w_p % 8)) % 8
        if pad_h_8 > 0 or pad_w_8 > 0:
            frames = torch.nn.functional.pad(frames, (0, pad_w_8, 0, pad_h_8), mode='reflect')
            flow_masks = torch.nn.functional.pad(flow_masks, (0, pad_w_8, 0, pad_h_8), mode='constant', value=0.0)
            masks_dilated = torch.nn.functional.pad(masks_dilated, (0, pad_w_8, 0, pad_h_8), mode='constant', value=0.0)
            h = orig_h_p + pad_h_8
            w = orig_w_p + pad_w_8
        frames, flow_masks, masks_dilated = frames.to(self.device), flow_masks.to(self.device), masks_dilated.to(
            self.device)
        video_length = frames.size(1)
        gt_flows_bi = None
        pred_flows_bi = None
        updated_frames = None
        updated_masks = None
        try:
            with torch.no_grad():
                # ---- compute flow ----
                if frames.size(-1) <= 640:
                    short_clip_len = 12
                elif frames.size(-1) <= 720:
                    short_clip_len = 8
                elif frames.size(-1) <= 1280:
                    short_clip_len = 4
                else:
                    short_clip_len = 2

                # use fp32 for RAFT
                if frames.size(1) > short_clip_len:
                    gt_flows_f_list, gt_flows_b_list = [], []
                    for f in range(0, video_length, short_clip_len):
                        end_f = min(video_length, f + short_clip_len)
                        if f == 0:
                            flows_f, flows_b = self.fix_raft(frames[:, f:end_f], iters=raft_iters)
                        else:
                            flows_f, flows_b = self.fix_raft(frames[:, f - 1:end_f], iters=raft_iters)
                        gt_flows_f_list.append(flows_f)
                        gt_flows_b_list.append(flows_b)
                    gt_flows_f = torch.cat(gt_flows_f_list, dim=1)
                    gt_flows_b = torch.cat(gt_flows_b_list, dim=1)
                    gt_flows_bi = (gt_flows_f, gt_flows_b)
                else:
                    gt_flows_bi = self.fix_raft(frames, iters=raft_iters)

                if self.use_half:
                    frames, flow_masks, masks_dilated = frames.half(), flow_masks.half(), masks_dilated.half()
                    gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

                # ---- complete flow ----
                flow_length = gt_flows_bi[0].size(1)
                if flow_length > self.sub_video_length:
                    pred_flows_f, pred_flows_b = [], []
                    pad_len = 5
                    for f in range(0, flow_length, self.sub_video_length):
                        s_f = max(0, f - pad_len)
                        e_f = min(flow_length, f + self.sub_video_length + pad_len)
                        pad_len_s = max(0, f) - s_f
                        pad_len_e = e_f - min(flow_length, f + self.sub_video_length)
                        pred_flows_bi_sub, _ = self.fix_flow_complete.forward_bidirect_flow(
                            (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                            flow_masks[:, s_f:e_f + 1])
                        pred_flows_bi_sub = self.fix_flow_complete.combine_flow(
                            (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                            pred_flows_bi_sub,
                            flow_masks[:, s_f:e_f + 1])

                        pred_flows_f.append(pred_flows_bi_sub[0][:, pad_len_s:e_f - s_f - pad_len_e])
                        pred_flows_b.append(pred_flows_bi_sub[1][:, pad_len_s:e_f - s_f - pad_len_e])

                    pred_flows_f = torch.cat(pred_flows_f, dim=1)
                    pred_flows_b = torch.cat(pred_flows_b, dim=1)
                    pred_flows_bi = (pred_flows_f, pred_flows_b)
                else:
                    pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks)
                    pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
                gt_flows_bi = None
                flow_masks = None

                # ---- image propagation ----
                masked_frames = frames * (1 - masks_dilated)
                # ensure a minimum of 100 frames for image propagation
                subvideo_length_img_prop = min(100, self.sub_video_length)
                if video_length > subvideo_length_img_prop:
                    updated_frames, updated_masks = [], []
                    pad_len = 10
                    for f in range(0, video_length, subvideo_length_img_prop):
                        s_f = max(0, f - pad_len)
                        e_f = min(video_length, f + subvideo_length_img_prop + pad_len)
                        pad_len_s = max(0, f) - s_f
                        pad_len_e = e_f - min(video_length, f + subvideo_length_img_prop)

                        b, t, _, _, _ = masks_dilated[:, s_f:e_f].size()
                        pred_flows_bi_sub = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                        prop_imgs_sub, updated_local_masks_sub = self.model.img_propagation(masked_frames[:, s_f:e_f],
                                                                                            pred_flows_bi_sub,
                                                                                            masks_dilated[:, s_f:e_f],
                                                                                            'nearest')
                        updated_frames_sub = frames[:, s_f:e_f] * (1 - masks_dilated[:, s_f:e_f]) + prop_imgs_sub.view(b, t, 3, h, w) * masks_dilated[:, s_f:e_f]
                        updated_masks_sub = updated_local_masks_sub.view(b, t, 1, h, w)
                        updated_frames.append(updated_frames_sub[:, pad_len_s:e_f - s_f - pad_len_e])
                        updated_masks.append(updated_masks_sub[:, pad_len_s:e_f - s_f - pad_len_e])

                    updated_frames = torch.cat(updated_frames, dim=1)
                    updated_masks = torch.cat(updated_masks, dim=1)
                else:
                    b, t, _, _, _ = masks_dilated.size()
                    prop_imgs, updated_local_masks = self.model.img_propagation(masked_frames, pred_flows_bi, masks_dilated,
                                                                           'nearest')
                    updated_frames = frames * (1 - masks_dilated) + prop_imgs.view(b, t, 3, h, w) * masks_dilated
                    updated_masks = updated_local_masks.view(b, t, 1, h, w)
                del masked_frames

            accum_frames = [None] * video_length
            accum_weights = [0.0] * video_length

            neighbor_stride = max(1, self.neighbor_length // 2)
            if video_length > self.sub_video_length:
                ref_num = self.sub_video_length // self.ref_stride
            else:
                ref_num = -1

            # ---- feature propagation + transformer ----
            for f in range(0, video_length, neighbor_stride):
                neighbor_ids = [
                    i for i in range(max(0, f - neighbor_stride),
                                     min(video_length, f + neighbor_stride + 1))
                ]
                ref_ids = get_ref_index(f, neighbor_ids, video_length, self.ref_stride, ref_num)
                selected_imgs = updated_frames[:, neighbor_ids + ref_ids, :, :, :]
                selected_masks = masks_dilated[:, neighbor_ids + ref_ids, :, :, :]
                selected_update_masks = updated_masks[:, neighbor_ids + ref_ids, :, :, :]
                selected_pred_flows_bi = (
                    pred_flows_bi[0][:, neighbor_ids[:-1], :, :, :], pred_flows_bi[1][:, neighbor_ids[:-1], :, :, :])

                with torch.no_grad():
                    l_t = len(neighbor_ids)
                    pred_img = self.model(selected_imgs, selected_pred_flows_bi, selected_masks, selected_update_masks, l_t)
                    pred_img = pred_img.view(-1, 3, h, w)
                    pred_img = (pred_img + 1) / 2
                    pred_img = pred_img.cpu().permute(0, 2, 3, 1).numpy() * 255
                    for i in range(len(neighbor_ids)):
                        idx = neighbor_ids[i]
                        w_i = max(0.25, 1.0 - 0.5 * abs(idx - f) / float(neighbor_stride))
                        img = np.asarray(pred_img[i][:orig_h_p, :orig_w_p], dtype=np.float32)
                        if accum_frames[idx] is None:
                            accum_frames[idx] = img * w_i
                        else:
                            accum_frames[idx] += img * w_i
                        accum_weights[idx] += w_i
        finally:
            frames = flow_masks = masks_dilated = gt_flows_bi = pred_flows_bi = updated_frames = updated_masks = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        comp_frames = [
            cv2.cvtColor(np.clip(accum_frames[i] / max(accum_weights[i], 1e-5), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if accum_frames[i] is not None else cv2.cvtColor(frames_inp[i], cv2.COLOR_RGB2BGR)
            for i in range(video_length)
        ]
        return comp_frames

    def __call__(self, input_frames: List[np.ndarray], input_mask):
        """
        :param input_frames: 原视频帧
        :param input_mask: Mặt nạ đơn hoặc danh sách mặt nạ theo từng khung hình
        """
        is_mask_list = isinstance(input_mask, (list, tuple))
        if is_mask_list:
            if not input_mask:
                return [f.copy() for f in input_frames]
            first_m = input_mask[0]
            ref_mask = first_m[:, :, None] if first_m.ndim == 2 else first_m
            union_mask = np.zeros_like(ref_mask, dtype=np.float32)
            for m in input_mask:
                m_3d = (m[:, :, None] if m.ndim == 2 else m).astype(np.float32)
                union_mask = np.maximum(union_mask, m_3d)
            mask = union_mask
        else:
            mask = input_mask[:, :, None] if input_mask.ndim == 2 else input_mask

        H_ori, W_ori = mask.shape[:2]
        H_ori = int(H_ori + 0.5)
        W_ori = int(W_ori + 0.5)
        split_h = int(W_ori * 3 / 16)
        inpaint_area = get_inpaint_area_by_mask(W_ori, H_ori, split_h, mask, multiple=16, padding=64)

        frames_hr = [f.copy() for f in input_frames]
        frames_scaled = {}
        masks_scaled = {}
        comps = {}
        inpainted_frames = []
        for k in range(len(inpaint_area)):
            frames_scaled[k] = []
            masks_scaled[k] = []

        for j in range(len(frames_hr)):
            image = frames_hr[j]
            if is_mask_list:
                m_j = input_mask[min(j, len(input_mask) - 1)]
                cur_mask = m_j[:, :, None] if m_j.ndim == 2 else m_j
            else:
                cur_mask = mask
            for k in range(len(inpaint_area)):
                y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                frames_scaled[k].append(image[y1_a:y2_a, x1_a:x2_a, :])
                masks_scaled[k].append(cur_mask[y1_a:y2_a, x1_a:x2_a, :])

        for k in range(len(inpaint_area)):
            has_k_mask = any(np.any(m > 0.05) for m in masks_scaled[k])
            if not has_k_mask:
                comps[k] = [f.copy() for f in frames_scaled[k]]
            else:
                mask_arg = masks_scaled[k] if is_mask_list else masks_scaled[k][0]
                comps[k] = self.inpaint(frames_scaled[k], mask_arg)
            del frames_scaled[k], masks_scaled[k]
            gc.collect()

        if inpaint_area:
            feather_px = getattr(config.maskFeather, 'value', 4) if hasattr(config, 'maskFeather') else 4
            for j in range(len(frames_hr)):
                frame = frames_hr[j]
                if is_mask_list:
                    m_j = input_mask[min(j, len(input_mask) - 1)]
                    cur_mask = m_j[:, :, None] if m_j.ndim == 2 else m_j
                else:
                    cur_mask = mask
                for k in range(len(inpaint_area)):
                    y1_a, y2_a, x1_a, x2_a = inpaint_area[k]
                    comp = comps[k][j]
                    original_crop = frame[y1_a:y2_a, x1_a:x2_a, :]
                    mask_area = cur_mask[y1_a:y2_a, x1_a:x2_a, :]
                    use_poisson = bool(hasattr(config, 'poissonBlending') and config.poissonBlending.value)
                    method = 'poisson' if use_poisson else 'feather'
                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=feather_px)
                    frame[y1_a:y2_a, x1_a:x2_a, :] = blended
                inpainted_frames.append(frame)
        else:
            inpainted_frames = frames_hr
        return inpainted_frames


def read_frames(v_path):
    video_cap = cv2.VideoCapture(v_path)
    video_frames = []
    while True:
        ret, frame = video_cap.read()
        if not ret:
            break
        video_frames.append(frame)
    video_frames = [Image.fromarray(f) for f in video_frames]
    return video_frames


if __name__ == '__main__':
    # PropainterInpaint
    propainter_inpaint = PropainterInpaint(get_device(), ModelConfig().PROPAINTER_MODEL_DIR, sub_video_length=80)
    frames = read_frames('/home/yao/Documents/Project/video-subtitle-remover/local_test/test1.mp4')
    mask = cv2.imread('/home/yao/Documents/Project/video-subtitle-remover/local_test/test1_mask.png')
    inpainted_frames = propainter_inpaint.inpaint(frames, mask)
    save_root = '/home/yao/Documents/Project/video-subtitle-remover/local_test/'
    video_out_path = os.path.join(save_root, 'inpaint_out.mp4')
    print("size: ", inpainted_frames[0].shape)
    video_writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'mp4v'), 24, (640, 360))
    for comp_frame in inpainted_frames:
        video_writer.write(comp_frame)
    video_writer.release()
    print(f'\nAll results are saved in {save_root}')

