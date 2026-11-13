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
from src.core.tools.inpaint_tools import get_inpaint_area_by_mask, is_frame_number_in_ab_sections, blend_inpaint
from src.core.tools.video_io import FramePrefetcher
from src.core.tools.hardware_accelerator import HardwareAccelerator

# 定义图像预处理方式
_to_tensors = transforms.Compose([
    Stack(),  # 将图像堆叠为序列
    ToTorchFormatTensor()  # 将堆叠的图像转化为PyTorch张量
])

def _split_h_for_mask(mask, gap_threshold=240):
    """split_h theo cụm mask theo chiều dọc: tách khi khoảng trống > gap_threshold,
    lấy chiều cao cụm lớn nhất + 32px viền, tối thiểu 120, làm tròn lên bội số 16."""
    ys = np.where(mask > 0)[0]
    if len(ys) == 0:
        return 120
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
    split_h = max(120, int(h + 32))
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
        inpaint_area = get_inpaint_area_by_mask(W_ori, H_ori, split_h, calc_mask, multiple=16)
        # 初始化帧存储变量
        # 高分辨率帧存储列表（浅拷贝 + 逐帧 copy，避免 deepcopy 开销）
        frames_hr = [f.copy() for f in input_frames]
        frames_scaled = {}  # 存放缩放后帧的字典
        comps = {}  # 存放补全后帧的字典
        # 存储最终的视频帧
        inpainted_frames = []
        for k in range(len(inpaint_area)):
            frames_scaled[k] = []  # 为每个去除部分初始化一个列表

        # 读取并缩放帧
        for j in range(len(frames_hr)):
            image = frames_hr[j]
            for k in range(len(inpaint_area)):
                import math
                image_crop = image[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                
                # STTN_AUTO STRICTLY demands exactly 640x120. Anything else (even multiples) causes attention explosion (rainbow noise).
                h, w = image_crop.shape[:2]
                
                if w <= 640 and h <= 120:
                    # Pad if smaller (preserves 100% sharpness)
                    pad_w = 640 - w
                    pad_h = 120 - h
                    if pad_h > 0 or pad_w > 0:
                        image_crop = cv2.copyMakeBorder(image_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                else:
                    # Resize if larger (will cause slight blur but prevents crash/rainbow noise)
                    image_crop = cv2.resize(image_crop, (640, 120), interpolation=cv2.INTER_AREA)
                
                frames_scaled[k].append(image_crop)

        # 处理每一个去除部分
        for k in range(len(inpaint_area)):
            # 调用inpaint函数进行处理
            comps[k] = self.inpaint(frames_scaled[k])

        # 如果存在去除部分
        if inpaint_area:
            for j in range(len(frames_hr)):
                frame = frames_hr[j]  # 取出原始帧
                if is_mask_list:
                    m_j = input_mask[j]
                    cur_mask = m_j[:, :, None] if m_j.ndim == 2 else m_j
                else:
                    cur_mask = calc_mask

                for k in range(len(inpaint_area)):
                    actual_h = inpaint_area[k][1] - inpaint_area[k][0]
                    actual_w = inpaint_area[k][3] - inpaint_area[k][2]
                    comp = comps[k][j]
                    comp = comp.astype(np.uint8)
                    
                    if actual_w <= 640 and actual_h <= 120:
                        # Unpad back to actual bounding box size
                        comp = comp[:actual_h, :actual_w]
                    else:
                        # Resize back up to actual bounding box size
                        comp = cv2.resize(comp, (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
                    # 获取遮罩区域并进行图像合成 (Feather Blending)
                    mask_area = cur_mask[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3]]
                    
                    use_poisson = False
                    if hasattr(config, 'poissonBlending'):
                        use_poisson = config.poissonBlending.value
                    method = 'poisson' if use_poisson else 'feather'
                    
                    original_crop = frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=8)
                    frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :] = blended
                # 将最终帧添加到列表
                inpainted_frames.append(frame)
                # print(f'processing frame, {len(frames_hr) - j} left')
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
        # 初始化一个与视频长度相同的列表，用于存储处理完成的帧
        comp_frames = [None] * frame_length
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
                # 遍历邻近帧
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    # Chuyển kết quả STTN (RGB) về BGR để khớp với khung hình OpenCV (tránh lỗi nền xanh)
                    img = cv2.cvtColor(pred_img[i].astype(np.uint8), cv2.COLOR_RGB2BGR)
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img.astype(np.float32)
                    else:
                        comp_frames[idx] = comp_frames[idx] * 0.5 + img.astype(np.float32) * 0.5
        comp_frames = [f.astype(np.uint8) if f is not None else None for f in comp_frames]
        return comp_frames


class STTNAutoInpaint:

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

            # 得到修复区域位置 (Yêu cầu STTN: khung bao là bội số của 16)
            inpaint_area = get_inpaint_area_by_mask(frame_info['W_ori'], frame_info['H_ori'], split_h, mask, multiple=16)
            # 根据可用显存动态调整 clip_gap，避免 OOM
            effective_clip_gap = self.clip_gap
            vram_mb = HardwareAccelerator.instance().get_available_vram_mb()
            if vram_mb > 0:
                # 估算每帧约需 (W * H * 3 * 4) bytes，clip_gap帧约需 clip_gap * W * H * 12 bytes（含中间张量）
                bytes_per_frame = frame_info['W_ori'] * frame_info['H_ori'] * 12
                max_frames_by_vram = int(vram_mb * 1024 * 1024 / bytes_per_frame)
                max_frames_by_vram = max(max_frames_by_vram, 10)  # 至少10帧
                effective_clip_gap = min(self.clip_gap, max_frames_by_vram)
                if effective_clip_gap < self.clip_gap:
                    tqdm.write(f'GPU VRAM: {vram_mb:.0f}MB, adjusting clip_gap: {self.clip_gap} -> {effective_clip_gap}')
            # 计算需要迭代修复视频的次数
            rec_time = frame_info['len'] // effective_clip_gap if frame_info['len'] % effective_clip_gap == 0 else frame_info['len'] // effective_clip_gap + 1
            # 遍历每一次的迭代次数
            for i in range(rec_time):
                start_f = i * effective_clip_gap  # 起始帧位置
                end_f = min((i + 1) * effective_clip_gap, frame_info['len'])  # 结束帧位置
                tqdm.write(f'Processing: {start_f + 1} - {end_f} / Total: {frame_info["len"]}')
                
                frames_hr = []  # 高分辨率帧列表
                frames = {}  # 帧字典，用于存储裁剪后的图像
                comps = {}  # 组合字典，用于存储修复后的图像
                frame_indices = []  # Lưu lại chỉ số frame thực tế bắt đầu từ 1 cho mỗi frame đọc được
                
                # 初始化帧字典
                for k in range(len(inpaint_area)):
                    frames[k] = []
                    
                # 读取和修复高分辨率帧
                valid_frames_count = 0
                for j in range(start_f, end_f):
                    success, image = prefetcher.read()
                    if not success:
                        print(f"Warning: Failed to read frame {j}.")
                        break
                    
                    frames_hr.append(image)
                    frame_indices.append(j + 1)  # ObjectTracker dùng 1-indexed
                    valid_frames_count += 1
                    
                    if is_frame_number_in_ab_sections(j, ab_sections):
                        for k in range(len(inpaint_area)):
                            image_crop = image[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                            h_c, w_c = image_crop.shape[:2]
                            
                            # Kẹp chặt kích thước crop về đúng (640, 120) theo giới hạn của STTN để tránh lỗi rainbow noise
                            if w_c <= 640 and h_c <= 120:
                                pad_h = 120 - h_c
                                pad_w = 640 - w_c
                                image_resize = cv2.copyMakeBorder(image_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                            else:
                                image_resize = cv2.resize(image_crop, (640, 120), interpolation=cv2.INTER_AREA)
                                
                            image_resize_rgb = cv2.cvtColor(image_resize, cv2.COLOR_BGR2RGB)
                            frames[k].append(image_resize_rgb)
                
                # 如果没有读取到有效帧，则跳过当前迭代
                if valid_frames_count == 0:
                    print(f"Warning: No valid frames found in range {start_f+1}-{end_f}. Skipping this segment.")
                    continue
                    
                # 对每个修复区域运行修复
                for k in range(len(inpaint_area)):
                    if len(frames[k]) > 0:  # 确保有帧可以处理
                        comps[k] = self.sttn_inpaint.inpaint(frames[k])
                    else:
                        comps[k] = []
                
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
                    
                    # 应用修复结果
                    for j in range(valid_frames_count):
                        if input_sub_remover is not None and input_sub_remover.gui_mode:
                            original_frame = frames_hr[j].copy()
                        else:
                            original_frame = None
                            
                        frame = frames_hr[j]
                        
                        # Chọn mask phù hợp cho frame hiện tại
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
                        
                        # 只有被处理过的帧才应用修复结果
                        if j in processed_frames_map:
                            comp_idx = processed_frames_map[j]
                            for k in range(len(inpaint_area)):
                                if comp_idx < len(comps[k]):  # 确保索引有效
                                    actual_h = inpaint_area[k][1] - inpaint_area[k][0]
                                    actual_w = inpaint_area[k][3] - inpaint_area[k][2]
                                    comp = comps[k][comp_idx]
                                    
                                    # Lấy chính xác vùng ảnh (bỏ phần padding dư thừa)
                                    # Nếu crop ban đầu đã vượt 640x120, model đã resize, nên phải resize-ngược lại
                                    if actual_w <= 640 and actual_h <= 120:
                                        comp = comp[:actual_h, :actual_w]
                                    else:
                                        comp = cv2.resize(comp, (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
                                        
                                    mask_area = cur_mask[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3]]
                                    
                                    use_poisson = False
                                    if hasattr(config, 'poissonBlending'):
                                        use_poisson = config.poissonBlending.value
                                    method = 'poisson' if use_poisson else 'feather'
                                    
                                    original_crop = frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :]
                                    blended = blend_inpaint(original_crop, comp, mask_area, method=method, feather_pixels=8)
                                    frame[inpaint_area[k][0]:inpaint_area[k][1], inpaint_area[k][2]:inpaint_area[k][3], :] = blended
                        
                        writer.write(frame)
                        
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if original_frame is not None and input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(original_frame, frame)
                elif valid_frames_count > 0:
                    # 如果没有要修复的区域，直接写入原帧并更新进度
                    for j in range(valid_frames_count):
                        frame = frames_hr[j]
                        writer.write(frame)
                        if input_sub_remover is not None:
                            if tbar is not None:
                                input_sub_remover.update_progress(tbar, increment=1)
                            if input_sub_remover.gui_mode:
                                input_sub_remover.update_preview_with_comp(frame, frame)
                # 每个chunk处理完后清理GPU缓存
                del frames_hr, frames, comps
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error during video processing: {str(e)}")
            # 不抛出异常，允许程序继续执行
        finally:
            if reader:
                prefetcher.release()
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
