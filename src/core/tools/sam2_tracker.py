# EN: Uses SAM 2 to follow an outlined object through several frames.
# VI: Dùng SAM 2 để bám theo vật đã tách viền qua nhiều khung hình.
import os
import cv2
import numpy as np


def _resolve_sam2_checkpoint(explicit_path=None):
    """Tìm tệp trọng số SAM 2 từ cấu hình, biến môi trường hoặc thư mục mô hình nội bộ."""
    candidates = []
    if explicit_path:
        candidates.append(str(explicit_path))
    env_ckpt = os.environ.get("VSR_SAM2_CHECKPOINT", "").strip()
    if env_ckpt:
        candidates.append(env_ckpt)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    models_dir = os.path.join(repo_root, "src", "ai_engines", "models")
    for name in (
        "sam2_hiera_small.pt",
        "sam2_hiera_tiny.pt",
        "sam2_hiera_base_plus.pt",
        "sam2_hiera_large.pt",
    ):
        candidates.append(os.path.join(models_dir, name))
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return explicit_path


class SAM2VideoTracker:
    def __init__(self, video_path):
        from src.core.config import config
        self.video_path = video_path
        self.video_width = 0
        self.video_height = 0
        raw_weights = getattr(config, 'sam2WeightsPath', None)
        if hasattr(raw_weights, 'value'):
            raw_weights = raw_weights.value
        self.weights_path = _resolve_sam2_checkpoint(raw_weights)
            
        try:
            from sam2.build_sam import build_sam2_video_predictor
            # Suy luận model_cfg từ tên file checkpoint (sửa lỗi mismatch shape khi load weights)
            weights_name = os.path.basename(self.weights_path).lower() if self.weights_path else ""
            if "tiny" in weights_name or "_t" in weights_name:
                model_cfg = "sam2_hiera_t.yaml"
            elif "small" in weights_name or "_s" in weights_name:
                model_cfg = "sam2_hiera_s.yaml"
            elif "base" in weights_name or "_b" in weights_name:
                model_cfg = "sam2_hiera_b+.yaml"
            elif "large" in weights_name or "_l" in weights_name:
                model_cfg = "sam2_hiera_l.yaml"
            else:
                model_cfg = "sam2_hiera_s.yaml"
                
            if not self.weights_path or not os.path.exists(self.weights_path):
                print(f"[SAM2Tracker] Warning: SAM 2 weights not found at {self.weights_path}. Please configure it in settings.")
                self.predictor = None
            else:
                import torch
                # Bật TF32 để tăng tốc trên card RTX 30/40 series
                device = "cuda" if torch.cuda.is_available() else "cpu"
                if device == "cuda" and torch.cuda.get_device_properties(0).major >= 8:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    
                if device == "cpu":
                    print("[SAM2Tracker] Warning: No CUDA GPU detected, falling back to CPU (will be slow).")
                    
                self.predictor = build_sam2_video_predictor(model_cfg, self.weights_path, device=device)
        except ImportError:
            print("[SAM2Tracker] Error: SAM 2 library is not installed.")
            self.predictor = None
        except Exception as e:
            print(f"[SAM2Tracker] Failed to initialize SAM 2 Video Predictor: {e}")
            self.predictor = None

    def release(self):
        """Giải phóng mô hình SAM 2 khỏi VRAM và RAM."""
        self.predictor = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def track_chunk(self, target_boxes, start_frame_no, end_frame_no, padding=10, prompt_frame_offset=0):
        """
        Track một đoạn ngắn (chunk) để chống tràn ổ cứng và cho phép chèn OCR định kỳ.
        """
        if self.predictor is None:
            raise RuntimeError("SAM 2 Video Predictor is not initialized properly. Check logs.")

        import shutil
        import tempfile

        temp_frame_dir = tempfile.mkdtemp(prefix="sakai_sam2_")
        inference_state = None
        subtitle_frame_no_box_dict = {}

        def _write_jpg(path: str, img: np.ndarray):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok and buf is not None:
                with open(path, "wb") as f_out:
                    f_out.write(buf.tobytes())

        try:
            from src.core.tools.common_tools import open_capture_no_hwaccel
            cap = open_capture_no_hwaccel(self.video_path)
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.video_width = frame_w
            self.video_height = frame_h

            # OpenCV start from 0-indexed, so frame 1 is 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_no - 1)
            frame_count = 0

            try:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = []
                    for i in range(end_frame_no - start_frame_no + 1):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        filepath = os.path.join(temp_frame_dir, f"{i:05d}.jpg")
                        futures.append(executor.submit(_write_jpg, filepath, frame))
                        frame_count += 1
                    for future in futures:
                        future.result()
            finally:
                cap.release()

            if frame_count == 0:
                return {}

            import torch
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
            if device_type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

            prompt_frame_idx = max(0, min(int(prompt_frame_offset), frame_count - 1))

            with torch.inference_mode(), torch.autocast(device_type=device_type, dtype=dtype):
                inference_state = self.predictor.init_state(
                    video_path=temp_frame_dir,
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=True,
                    async_loading_frames=(os.name != 'nt'),
                )

                frame_path = os.path.join(temp_frame_dir, f"{prompt_frame_idx:05d}.jpg")
                frame_img = None
                if os.path.exists(frame_path):
                    raw_bytes = np.fromfile(frame_path, dtype=np.uint8)
                    frame_img = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)

                for idx, (x, y, w, h) in enumerate(target_boxes):
                    obj_id = idx + 1
                    box = np.array([x, y, x + w, y + h], dtype=np.float32)

                    points_np = None
                    labels_np = None
                    if frame_img is not None:
                        ih, iw = frame_img.shape[:2]
                        cx1, cy1 = max(0, int(x)), max(0, int(y))
                        cx2, cy2 = min(iw, int(x + w)), min(ih, int(y + h))
                        crop = frame_img[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else None
                        corners = cv2.goodFeaturesToTrack(crop, maxCorners=15, qualityLevel=0.05, minDistance=3) if (crop is not None and crop.size > 0) else None
                        if corners is not None:
                            corners = corners.reshape(-1, 2)
                            corners[:, 0] += cx1
                            corners[:, 1] += cy1
                            points_np = np.array(corners, dtype=np.float32)
                            labels_np = np.ones((len(points_np),), dtype=np.int32)

                    self.predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=prompt_frame_idx,
                        obj_id=obj_id,
                        points=points_np,
                        labels=labels_np,
                        box=box
                    )

            def process_masks(out_frame_idx, out_obj_ids, out_mask_logits):
                frame_no = start_frame_no + out_frame_idx
                frame_entries = []
                for i, _out_obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    if not mask.any():
                        continue
                    mask_u8 = mask.astype(np.uint8)
                    if mask_u8.shape[0] != frame_h or mask_u8.shape[1] != frame_w:
                        mask_u8 = cv2.resize(mask_u8, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
                    binary_mask = (mask_u8 > 0)
                    if not binary_mask.any():
                        continue
                    # Đóng gói mặt nạ gốc chưa giãn nở để inpaint_tools không bị giãn nở kép
                    packed_mask = np.packbits(binary_mask)
                    mask_shape = binary_mask.shape

                    x, y, w_box, h_box = cv2.boundingRect(binary_mask.astype(np.uint8) * 255)
                    pad = max(0, int(padding))
                    xmin = max(0, x - pad)
                    ymin = max(0, y - pad)
                    xmax = min(frame_w, x + w_box + pad)
                    ymax = min(frame_h, y + h_box + pad)
                    if xmax > xmin and ymax > ymin:
                        frame_entries.append((xmin, xmax, ymin, ymax, (packed_mask, mask_shape)))

                if frame_entries:
                    subtitle_frame_no_box_dict[frame_no] = frame_entries

            with torch.inference_mode(), torch.autocast(device_type=device_type, dtype=dtype):
                for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(inference_state):
                    process_masks(out_frame_idx, out_obj_ids, out_mask_logits)

                if prompt_frame_idx > 0:
                    for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(inference_state, reverse=True):
                        process_masks(out_frame_idx, out_obj_ids, out_mask_logits)

            return subtitle_frame_no_box_dict
        finally:
            if inference_state is not None and self.predictor is not None:
                try:
                    self.predictor.reset_state(inference_state)
                except Exception:
                    pass
            shutil.rmtree(temp_frame_dir, ignore_errors=True)
