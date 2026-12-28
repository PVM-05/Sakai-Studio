# EN: Downloads missing model weights and verifies their size and checksum.
"""Tự tải trọng số xóa chữ khi máy chưa có, kèm kiểm tra kích thước và mã băm."""
from __future__ import annotations

import os
import threading
import urllib.request
from pathlib import Path
from typing import NamedTuple

from src.ai_engines.model_hashes import hash_file
from src.core.utils.logger import get_logger

logger = get_logger("CoreWeights")

_PROPAINTER = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/"
_STTN = ("https://raw.githubusercontent.com/YaoFANGUK/video-subtitle-remover/"
         "66241f64c1be5ea6673bb33d10862324258e97ad/backend/models/")


class Weight(NamedTuple):
    url: str
    size: int
    sha256: str


# Khóa là thư mục cha và tên tệp trong src/ai_engines/models.
WEIGHTS = {
    "big-lama/big-lama.pt": Weight(
        "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
        205803670, "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"),
    "propainter/ProPainter.pth": Weight(
        _PROPAINTER+"ProPainter.pth",
        157780510, "12c070c4b48f374c91d8a2a17851140b85c159621080989f9e191bbc18bd6591"),
    "propainter/raft-things.pth": Weight(
        _PROPAINTER+"raft-things.pth",
        21108000, "fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1"),
    "propainter/recurrent_flow_completion.pth": Weight(
        _PROPAINTER+"recurrent_flow_completion.pth",
        20348681, "22939a1a7900da878dbe1ccd011d646b1bfb30b8290039d8ff0e0c2fefbfd283"),
    "sttn-auto/infer_model.pth": Weight(
        _STTN+"sttn-auto/infer_model.pth",
        66271967, "c8408c9dd1300bd7000ea3a81b8236db89d9c0f185837781e38283c1e464675b"),
    "sttn-det/sttn.pth": Weight(
        _STTN+"sttn-det/sttn.pth",
        66252587, "25b0c2c30042d82efd1893bd42ec726764262d94115393a1718f8d65d2a7817b"),
}
_LOCK = threading.Lock()


def ensure_weight(path):
    """Trả về đường dẫn đã có trọng số. Tệp có sẵn hoặc tên lạ được giữ nguyên, không tải lại."""
    target = Path(path)
    weight = WEIGHTS.get(f"{target.parent.name}/{target.name}")
    # Kiểm thử không được tự tải tệp lớn từ mạng.
    if weight is None or target.is_file() or os.environ.get("SAKAI_TESTING") == "1":
        return str(path)
    with _LOCK:
        if not target.is_file():
            _download(weight, target)
    return str(path)


def ensure_propainter(model_dir):
    for key in WEIGHTS:
        folder, name = key.split("/")
        if folder == "propainter":
            ensure_weight(Path(model_dir)/name)
    return model_dir


def _download(weight, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name+".part")
    logger.info("Đang tải %s từ %s", target.name, weight.url)
    try:
        request = urllib.request.Request(weight.url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
            done, reported = 0, 0
            total = int(response.headers.get("Content-Length") or weight.size or 0)
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total and done*10//total > reported:
                    reported = done*10//total
                    logger.info("Đã tải %d%% của %s", reported*10, target.name)
        if hash_file(partial) != weight.sha256:
            raise RuntimeError("Tệp tải về không khớp mã băm.")
        os.replace(partial, target)
    except Exception as error:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Không tải được mô hình {target.name}. Hãy kiểm tra kết nối mạng rồi thử lại. "
            f"Có thể tải tay từ {weight.url} và đặt vào {target.parent}. Chi tiết: {error}"
        ) from error
