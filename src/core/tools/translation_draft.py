"""Bản nháp dịch chưa lưu ra tệp, để tắt máy hay lỗi giữa chừng không phải dịch và trả tiền lại từ đầu."""
import logging

from src.core.tools import app_data
from src.core.tools.casting_store import key_of

logger = logging.getLogger(__name__)

KEEP = 30


def _path(blocks):
    key = key_of(blocks)
    return app_data.data_dir() / "ban_nhap_dich" / f"{key}.json" if key else None


def save(blocks):
    path = _path(blocks)
    texts = [b.translated_text or "" for b in blocks]
    if path is None or not any(texts):
        return
    try:
        app_data.write_json(path, {"translations": texts})
        for old in sorted(path.parent.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP:]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Không lưu được bản nháp dịch: %s", exc)


def restore(blocks) -> int:
    """Điền các câu đã dịch lần trước, trả về số câu có bản dịch."""
    path = _path(blocks)
    texts = app_data.read_json(path).get("translations") if path else None
    if not isinstance(texts, list) or len(texts) != len(blocks) or not all(isinstance(t, str) for t in texts):
        return 0
    for block, text in zip(blocks, texts):
        if text:
            block.translated_text = text
    return sum(bool(t.strip()) for t in texts)


def discard(blocks):
    path = _path(blocks)
    try:
        if path:
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Không xóa được bản nháp dịch: %s", exc)
