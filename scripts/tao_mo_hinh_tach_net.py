"""Ghép hai tệp gốc của Hi-SAM thành một tệp nhỏ mà ứng dụng dùng cho mục Giữ chi tiết kỹ.

Tải hai tệp gốc về cùng một thư mục:
  sam_vit_b_01ec64.pth      https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
  sam_tss_b_hiertext.pth    https://huggingface.co/GoGiants1/Hi-SAM

Cách dùng:
  python -m scripts.tao_mo_hinh_tach_net thu_muc_chua_hai_tep
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.ai_engines import text_strokes
from src.ai_engines.text_strokes_net import StrokeNet

SOURCES = {
    "sam_vit_b_01ec64.pth": "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    "sam_tss_b_hiertext.pth": "8df1bcb312a162a0fb065556d87c4dbefedc78add7b84306cab526347f13eac9",
}
GAUSSIAN = "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"


def build(folder, target):
    merged = {}
    for name,digest in SOURCES.items():
        path = Path(folder)/name
        if text_strokes.digest(path) != digest:
            raise ValueError(f"Tệp {name} không đúng bản gốc.")
        state = torch.load(path,map_location="cpu",weights_only=True)
        merged.update(state.get("model",state))
    merged["gaussian"] = merged[GAUSSIAN]
    with torch.device("meta"):
        wanted = StrokeNet().state_dict()
    Path(target).parent.mkdir(parents=True,exist_ok=True)
    save_file({k:merged[k].half().contiguous().clone() for k in wanted},str(target))
    return text_strokes.digest(target)


if __name__ == "__main__":
    print(build(sys.argv[1],text_strokes.model_path()))
