"""Chuyển mô hình Real-ESRGAN cho video hoạt hình thành tệp mà mục Làm nét bằng AI dùng.

Tải tệp gốc:
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip

Cách dùng:
  python -m scripts.tao_mo_hinh_lam_net duong_dan_tep_zip
"""
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from src.ai_engines import sharpen

MEMBER = "models/realesr-animevideov3-x2.bin"
SOURCE = "548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d"
HALF = 0x01306B47


def read_weights(raw):
    """The ncnn file holds each layer in order: a tag before convolution weights, then plain numbers."""
    state,at = {},0
    for name,wanted in sharpen.network().state_dict().items():
        count,kind = wanted.numel(),"<f4"
        if wanted.ndim == 4:
            tag = int.from_bytes(raw[at:at+4],"little")
            at += 4
            if tag not in (0,HALF):
                raise ValueError("Tệp mô hình dùng kiểu số chưa hỗ trợ.")
            kind = "<f2" if tag == HALF else "<f4"
        values = np.frombuffer(raw,kind,count,at)
        at += (values.nbytes+3)//4*4
        state[name] = torch.from_numpy(values.astype(np.float16)).reshape(wanted.shape).contiguous()
    if at != len(raw):
        raise ValueError("Tệp mô hình không khớp cấu trúc.")
    return state


def build(archive, target):
    with zipfile.ZipFile(archive) as file:
        raw = file.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Tệp tải về không đúng bản gốc.")
    Path(target).parent.mkdir(parents=True,exist_ok=True)
    save_file(read_weights(raw),str(target))
    return sharpen.digest(target)


if __name__ == "__main__":
    print(build(sys.argv[1],sharpen.model_path()))
