# EN: STTN variant that works on the text boxes found by the detector.
# VI: Biến thể STTN làm việc trên các hộp chữ do bộ tìm chữ cung cấp.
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

# EN: Preparation of images for the network
# VI: Bước chuẩn bị ảnh cho mạng nơ-ron
_to_tensors = transforms.Compose([
    Stack(),
    ToTorchFormatTensor()
])

class STTNDetInpaint:
    def __init__(self, device, model_path):
        self.device = device
        # EN: Create the network, load its trained weights and switch to prediction mode
        # VI: Tạo mạng, nạp trọng số đã huấn luyện và chuyển sang chế độ dự đoán
        self.model = InpaintGenerator().to(self.device)
        self.model.load_state_dict(torch.load(ensure_weight(model_path), map_location='cpu')['netG'])
        self.model.eval()
        # EN: Input size expected by the network
        # VI: Kích thước đầu vào mà mạng yêu cầu
        self.model_input_width, self.model_input_height = 432, 240
        # EN: How many neighbouring and reference frames are used
        # VI: Số khung lân cận và khung tham chiếu được dùng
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
        :param input_frames: input video frames / các khung hình đầu vào
        :param input_mask: subtitle mask / mặt nạ vùng phụ đề (numpy array hoặc list các mask per-frame)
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

    def inpaint(self, frames: List[np.ndarray], masks: List[np.ndarray]):
        """
        EN: Fill the masked area with STTN.
        VI: Dùng STTN để lấp vùng bị che bởi mặt nạ.
        """
        frame_length = len(frames)
        # EN: Convert the frames to tensors and scale them to [-1, 1]
        # VI: Đổi khung hình thành tensor và đưa về khoảng [-1, 1]
        feats = _to_tensors(frames).unsqueeze(0) * 2 - 1

        # Convert mask to float tensor in range [0.0, 1.0] manually to prevent 255 division bug in ToTorchFormatTensor
        soft_masks = [np.expand_dims(np.array(m).astype(np.float32), 2) for m in masks]
        masks_tensor = torch.from_numpy(np.stack(soft_masks, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).contiguous()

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
        # EN: No gradients during prediction, which saves memory and time
        # VI: Không tính gradient khi dự đoán để tiết kiệm bộ nhớ và thời gian
        with torch.no_grad(), ctx_amp:
            # EN: The encoder turns frames into features
            # VI: Bộ mã hóa chuyển khung hình thành đặc trưng
            feats = self.model.encoder((feats*(1-masks_tensor).float()).view(frame_length, 3, self.model_input_height, self.model_input_width))
            _, c, feat_h, feat_w = feats.size()
            feats = feats.view(1, frame_length, c, feat_h, feat_w)
            # EN: Move through the video in steps of neighbor_stride
            # VI: Duyệt video theo bước neighbor_stride
            stride_denom = max(1, self.neighbor_stride)
            for f in range(0, frame_length, self.neighbor_stride):
                neighbor_ids = [i for i in range(max(0, f - self.neighbor_stride), min(frame_length, f + self.neighbor_stride + 1))]
                ref_ids = self.get_ref_index(neighbor_ids, frame_length)
                # EN: The transformer fills the features, then the decoder turns them back
                # into images
                # VI: Transformer điền đặc trưng còn thiếu, sau đó bộ giải mã chuyển lại thành
                # ảnh
                pred_feat = self.model.infer(
                    feats[0, neighbor_ids + ref_ids, :, :, :], masks_tensor[0, neighbor_ids + ref_ids, :, :, :])

                pred_img = torch.tanh(self.model.decoder(pred_feat[:len(neighbor_ids), :, :, :]))
                # EN: Back to pixel values from 0 to 255
                # VI: Đưa về giá trị điểm ảnh từ 0 đến 255
                pred_img = (pred_img + 1) / 2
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
