"""Kho cookies đăng nhập: nạp từ cookies.txt, mã hóa trong thư mục dữ liệu, chỉ giải mã trong bộ nhớ khi tải video."""
import io
import os
import re
import threading
from contextlib import contextmanager

from src.core.tools import secret_store
from src.core.tools.app_data import data_file, write_text

HEADER = "# Netscape HTTP Cookie File\n"
SIZE_LIMIT = 10 * 1024 * 1024
_HTTP_ONLY = "#HttpOnly_"
_lock = threading.RLock()


class CookieError(Exception):
    """Lỗi có thông báo hiển thị thẳng cho người dùng."""


def _store():
    return data_file("cookies.dat")


def _entries(text):
    """Các dòng cookie hợp lệ kèm tên miền, bỏ ghi chú và dòng hỏng."""
    result = []
    for line in text.splitlines():
        body = line[len(_HTTP_ONLY):] if line.startswith(_HTTP_ONLY) else line
        fields = body.split("\t")
        if body.startswith("#") or len(fields) != 7 or not re.fullmatch(r"(\d+(\.\d+)?)?", fields[4]):
            continue
        domain = fields[0].lstrip(".").lower()
        if domain and (fields[5] or fields[6]):
            result.append((domain, line))
    return result


def _same_site(first, second):
    return first == second or first.endswith("." + second) or second.endswith("." + first)


def _write(text):
    try:
        write_text(_store(), secret_store.protect(text, require_encryption=True))
        if os.name != "nt":
            os.chmod(_store(), 0o600)
    except OSError as exc:
        raise CookieError(f"Không lưu được cookies: {exc}") from exc


def load():
    """Nội dung cookies.txt đã lưu, chuỗi rỗng nếu chưa có."""
    with _lock:
        try:
            stored = _store().read_text(encoding="ascii")
        except FileNotFoundError:
            return ""
        except (OSError, ValueError) as exc:
            raise CookieError("Không đọc được cookies đã lưu. Hãy chọn lại tệp cookies.txt.") from exc
        text = secret_store.unprotect(stored)
        if text is None:
            raise CookieError("Cookies đã lưu không mở được trên tài khoản Windows này. Hãy chọn lại tệp cookies.txt.")
        return text


def import_file(path):
    """Nạp thêm một tệp cookies.txt. Trang có trong tệp mới được thay, trang khác giữ nguyên. Trả về các trang vừa nạp."""
    try:
        if os.path.getsize(path) > SIZE_LIMIT:
            raise CookieError("Tệp quá lớn, không phải tệp cookies.txt.")
        with open(path, "rb") as stream:
            raw = stream.read()
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except OSError as exc:
        raise CookieError(f"Không đọc được tệp: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise CookieError("Tệp không phải văn bản cookies.txt.") from exc
    new = _entries(text)
    if not new:
        raise CookieError("Tệp không có cookies hợp lệ. Hãy xuất lại từ trình duyệt theo định dạng Netscape.")
    sites = {domain for domain, _ in new}
    with _lock:
        try:
            kept = [line for domain, line in _entries(load()) if not any(_same_site(domain, s) for s in sites)]
        except CookieError:
            kept = []  # Kho cũ không còn mở được nên thay bằng tệp mới
        _write(HEADER + "\n".join([*kept, *(line for _, line in new)]) + "\n")
    return _main_sites(sites)


def _main_sites(domains):
    """Gộp www.youtube.com vào youtube.com khi cả hai cùng có mặt."""
    return sorted(d for d in domains if not any(d != other and d.endswith("." + other) for other in domains))


def sites():
    return _main_sites({domain for domain, _ in _entries(load())})


def clear():
    with _lock:
        try:
            _store().unlink(missing_ok=True)
        except OSError as exc:
            raise CookieError(f"Không xóa được cookies: {exc.strerror or exc}") from exc


class _MemoryFile(io.StringIO):
    """yt-dlp đọc rồi ghi đè cùng một luồng mà không tự quay về đầu."""

    def __iter__(self):
        self.seek(0)
        return super().__iter__()

    def truncate(self, size=None):
        if size is not None:
            self.seek(size)
        return super().truncate(size)


@contextmanager
def session():
    """Luồng cookies trong bộ nhớ cho yt-dlp, hoặc None nếu chưa lưu cookies.

    Chạy xong không lỗi thì lưu lại cookies đã được trang web gia hạn, trừ khi kho vừa bị đổi hoặc xóa ở nơi khác.
    """
    original = load()
    if not original:
        yield None
        return
    stream = _MemoryFile(original)
    yield stream
    updated = stream.getvalue()
    if updated == original or not _entries(updated):
        return
    with _lock:
        try:
            if load() == original:
                _write(updated)
        except CookieError:
            pass  # Tải đã xong, cookies cũ vẫn còn trong kho
