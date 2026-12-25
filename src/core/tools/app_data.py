"""Thư mục dữ liệu của ứng dụng: nơi duy nhất lưu thiết lập, phiên làm việc và bản sao các tệp người dùng nạp vào.

Không phụ thuộc thư mục đang đứng hay vị trí của mô-đun gọi tới.
"""
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

_SRC = Path(__file__).resolve().parents[2]
APP_ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else _SRC.parent
VOICE_SAMPLE_LIMIT = 300 * 1024 * 1024
KEEP_VOICE_SAMPLES = 20


def data_dir() -> Path:
    # Kiểm thử đặt SAKAI_CONFIG_DIR để không đụng tới dữ liệu thật
    return Path(os.environ.get("SAKAI_CONFIG_DIR") or APP_ROOT / "config")


def data_file(name: str) -> Path:
    """Đường dẫn tệp dữ liệu. Tệp do bản cũ lưu rải rác trong mã nguồn được chép về đây một lần."""
    target = data_dir() / name
    if not target.exists() and not os.environ.get("SAKAI_CONFIG_DIR"):
        for old in (_SRC / "desktop" / "config" / name, _SRC / "config" / name, _SRC.parent / "config" / name):
            if old != target and old.is_file():
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old, target)
                except OSError as exc:
                    logger.warning("Không chuyển được %s về thư mục dữ liệu: %s", old, exc)
                    return old
                break
    return target


def write_text(path, text: str):
    """Ghi trọn tệp mới rồi mới thay tệp cũ, để tắt máy giữa chừng không làm hỏng dữ liệu."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temp, path)
    except BaseException:
        try:
            os.remove(temp)
        except OSError:
            pass
        raise


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_json(path) -> dict:
    """Đọc tệp thiết lập. Tệp hỏng được giữ lại với đuôi .hong thay vì bị ghi đè mất."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        reason = "không đúng định dạng"
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.warning("Không đọc được %s: %s", path, exc)
        return {}
    except ValueError as exc:
        reason = str(exc)
    logger.warning("Tệp thiết lập %s bị hỏng (%s), dùng lại mặc định.", path, reason)
    try:
        os.replace(path, path.with_name(f"{path.name}.hong"))
    except OSError:
        pass
    return {}


def reachable_dir(path, fallback) -> str:
    """Trả về path nếu ổ đĩa của nó còn đó, ngược lại trả về fallback. Thư mục bị xóa sẽ được tạo lại khi ghi."""
    if path and Path(path).is_absolute() and Path(Path(path).anchor).exists():
        return str(path)
    return str(fallback)


def prune_voice_samples():
    """Bỏ các bản sao giọng mẫu cũ, trừ giọng còn được thiết lập hoặc phân vai đã lưu dùng tới."""
    folder = data_dir() / "giong_mau"
    if not folder.is_dir():
        return
    samples = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    if len(samples) <= KEEP_VOICE_SAMPLES:
        return
    in_use = "".join(p.read_text(encoding="utf-8", errors="ignore")
                     for p in (*data_dir().glob("*.json"), *(data_dir() / "phan_vai").glob("*.json")))
    for old in samples[KEEP_VOICE_SAMPLES:]:
        if old.name not in in_use:
            shutil.rmtree(old, ignore_errors=True)


def keep_voice_sample(path: str, prune: bool = True) -> str:
    """Chép giọng mẫu vào thư mục dữ liệu và trả về bản sao, để xóa tệp gốc không làm mất giọng."""
    folder = data_dir() / "giong_mau"
    try:
        source = Path(path).resolve() if path else None
        if source is None or not source.is_file() or folder.resolve() in source.parents:
            return path
        if source.stat().st_size > VOICE_SAMPLE_LIMIT:
            return path
        with open(source, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
        target = folder / digest / source.name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f"{target.name}.tmp")
            shutil.copyfile(source, temp)
            os.replace(temp, target)
        os.utime(target.parent)
        if prune:
            prune_voice_samples()
        return str(target)
    except OSError as exc:
        logger.warning("Không chép được giọng mẫu %s: %s", path, exc)
        return path
