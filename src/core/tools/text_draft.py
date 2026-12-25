"""Danh sách chữ đang sửa dở ở màn Xóa phụ đề, để đóng ứng dụng không phải quét và chỉnh lại từ đầu."""
import hashlib
import json
import logging

from src.core import dynamic_text_video as jobs
from src.core.tools import app_data

logger = logging.getLogger(__name__)

KEEP = 30


def _paths(source):
    """Tệp của danh sách đang sửa và của danh sách đã xuất xong. Video đổi nội dung thì không khớp nữa."""
    key = hashlib.sha256(json.dumps(jobs._identity(source)).encode()).hexdigest()[:20]
    folder = app_data.data_dir() / "ban_nhap_chu"
    return folder / f"{key}.json", folder / f"{key}.xong.json"


def save(source, tracks, mode=None, *, finished=False):
    try:
        editing, done = _paths(source)
        target, other = (done, editing) if finished else (editing, done)
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs.save_draft(target, source, tracks, mode=mode)
        other.unlink(missing_ok=True)
        for old in sorted(target.parent.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP:]:
            old.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        logger.warning("Không lưu được danh sách chữ đang sửa: %s", exc)


def restore(source, total):
    """Trả về danh sách chữ, cách phục hồi nền và việc danh sách đó còn chưa xuất hay không."""
    try:
        for path, unfinished in zip(_paths(source), (True, False)):
            if path.is_file():
                tracks, mode = jobs.load_draft(path, source, total, with_mode=True)
                return tracks, mode, unfinished
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("Không mở lại được danh sách chữ: %s", exc)
    return [], None, False


def discard(source):
    try:
        for path in _paths(source):
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Không xóa được danh sách chữ cũ: %s", exc)
