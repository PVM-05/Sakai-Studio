# EN: Optional sharpening of each frame with the Real-ESRGAN model.
"""Mục Làm nét bằng AI: dựng lại từng khung bằng mô hình Real-ESRGAN cho video hoạt hình."""
from __future__ import annotations

import gc
import hashlib
import logging
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

SHA256 = "d44316423819b8802297f9ffd6b6ecf64e82542f2868e948e57d9a6ccb912364"
WIDTH,LAYERS,ENLARGE = 64,16,4
# Mỗi điểm ảnh chỉ phụ thuộc vùng cách nó tối đa bằng số lớp, nên chia dải không để lại đường nối.
REACH = LAYERS+2
# Từ cỡ này, video nén nhiều không còn chi tiết ở mức điểm ảnh. Thu nhỏ một nửa trước giúp nét sạch và nhanh hơn.
LARGE = 1000


def model_path():
    from src.core.tools.model_config import ModelConfig
    return Path(ModelConfig().PROPAINTER_MODEL_DIR).parent/"real-esrgan"/"lam-net.safetensors"


def digest(path):
    with open(path,"rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def problem():
    """Why the option cannot run on this computer, or an empty string."""
    import torch
    if not torch.cuda.is_available():
        return "Làm nét bằng AI cần GPU NVIDIA."
    if not model_path().is_file():
        return f"Làm nét bằng AI cần tệp mô hình {model_path().name} trong thư mục {model_path().parent}."
    return ""


def network():
    """Real-ESRGAN animevideov3 without its final enlargement, as a plain stack of layers."""
    from torch import nn
    layers = [nn.Conv2d(3,WIDTH,3,padding=1),nn.PReLU(WIDTH)]
    for _ in range(LAYERS):
        layers += [nn.Conv2d(WIDTH,WIDTH,3,padding=1),nn.PReLU(WIDTH)]
    return nn.Sequential(*layers,nn.Conv2d(WIDTH,3*ENLARGE**2,3,padding=1))


def keep_colours(image, source):
    """Undo the slow colour drift of the network. Only differences much wider than an edge are corrected."""
    h,w = source.shape[:2]
    small = (max(1,w//16),max(1,h//16))
    drift = cv2.resize(source.astype(np.float32),small,interpolation=cv2.INTER_AREA)
    drift -= cv2.resize(image,small,interpolation=cv2.INTER_AREA)
    drift = cv2.resize(cv2.GaussianBlur(drift,(0,0),1),(w,h),interpolation=cv2.INTER_LINEAR)
    return np.rint(np.clip(image+drift,0,255)).astype(np.uint8)


class Sharpener:
    """Redraw a BGR frame at its own size with cleaner edges."""

    def __init__(self, net, device):
        self.net,self.device,self.strips = net,device,1

    def __call__(self, frame):
        h,w = frame.shape[:2]
        image = cv2.resize(frame,((w+1)//2,(h+1)//2),interpolation=cv2.INTER_AREA) if min(h,w) >= LARGE else frame
        while True:
            try:
                return keep_colours(self._draw(image,(h,w)),frame)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or self.device == "cpu":
                    raise
                import torch
                torch.cuda.empty_cache()
                if self.strips < 16:
                    self.strips *= 2
                else:
                    logging.warning("Hết bộ nhớ đồ họa khi làm nét, chuyển sang CPU cho phần còn lại.")
                    self.net,self.device,self.strips = self.net.float().to("cpu"),"cpu",1

    def _draw(self, image, size):
        import torch
        from torch.nn import functional as F
        from src.ai_engines.text_reader import within_free_memory
        rows = image.shape[0]
        cuts = np.linspace(0,rows,min(self.strips,rows)+1).astype(int)
        parts = []
        with torch.inference_mode(),within_free_memory():
            for a,b in zip(cuts,cuts[1:]):
                top,bottom = max(0,a-REACH),min(rows,b+REACH)
                x = torch.from_numpy(cv2.cvtColor(image[top:bottom],cv2.COLOR_BGR2RGB)).to(self.device)
                x = x.permute(2,0,1)[None]/255
                x = x.half() if self.device != "cpu" else x
                drawn = F.pixel_shuffle(self.net(x),ENLARGE)+F.interpolate(x,scale_factor=ENLARGE,mode="nearest")
                parts.append(drawn[...,(a-top)*ENLARGE:(b-top)*ENLARGE,:].cpu())
                del x,drawn
        drawn = (torch.cat(parts,2)[0].permute(1,2,0).float().numpy()*255).clip(0,255)
        drawn = cv2.resize(drawn,(size[1],size[0]),interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(drawn,cv2.COLOR_RGB2BGR)


@contextmanager
def sharpener(wanted):
    """The sharpening model for the time of one job, or None when the option is off."""
    if not wanted:
        yield None
        return
    reason = problem()
    if reason:
        raise RuntimeError(reason)
    if digest(model_path()) != SHA256:
        raise RuntimeError(f"Tệp mô hình {model_path().name} bị hỏng hoặc không đúng bản. Hãy tạo lại tệp này.")
    import torch
    from safetensors.torch import load_file
    with torch.device("meta"):
        net = network()
    net.load_state_dict(load_file(str(model_path())),assign=True)
    job = Sharpener(net.eval().requires_grad_(False).to("cuda",torch.float16),"cuda")
    del net
    try:
        yield job
    finally:
        del job.net
        gc.collect()
        torch.cuda.empty_cache()
