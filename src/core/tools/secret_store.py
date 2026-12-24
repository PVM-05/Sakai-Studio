"""Mã hóa dữ liệu nhạy cảm bằng kho bảo mật của Windows (DPAPI).

Dữ liệu chỉ mở được bằng đúng tài khoản Windows đã lưu. Hệ điều hành khác chỉ có dạng che dự phòng, không phải mã hóa mạnh.
"""
import base64
import os

_OBF_SECRET = b"SakaiStudio_LocalKeyProtection_v1"


def _dpapi(raw: bytes, function: str) -> bytes | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        import ctypes.wintypes

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", ctypes.wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        source = Blob(len(raw), ctypes.create_string_buffer(raw, len(raw)))
        result = Blob()
        # 0x1: không hiện hộp thoại của Windows
        if not getattr(ctypes.windll.crypt32, function)(
                ctypes.byref(source), None, None, None, None, 0x1, ctypes.byref(result)):
            return None
        try:
            return ctypes.string_at(result.pbData, result.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(result.pbData)
    except Exception:
        return None


def _mask(raw: bytes) -> bytes:
    return bytes(b ^ _OBF_SECRET[i % len(_OBF_SECRET)] for i, b in enumerate(raw))


def protect(text: str, require_encryption: bool = False) -> str:
    """Trả về chuỗi có tiền tố cho biết cách mã hóa. require_encryption: báo lỗi nếu Windows không mã hóa được."""
    raw = text.encode("utf-8")
    protected = _dpapi(raw, "CryptProtectData")
    if protected is not None:
        return "dpapi:" + base64.urlsafe_b64encode(protected).decode("ascii")
    if require_encryption and os.name == "nt":
        raise OSError("Windows không mã hóa được dữ liệu.")
    return "obf:" + base64.urlsafe_b64encode(_mask(raw)).decode("ascii")


def unprotect(stored: str) -> str | None:
    """Trả về None khi không mở được, chẳng hạn dữ liệu chép từ máy khác."""
    kind, separator, payload = stored.strip().partition(":")
    if not separator or kind not in ("dpapi", "obf", "enc"):
        return None
    try:
        raw = base64.urlsafe_b64decode(payload.encode("ascii"))
        plain = _dpapi(raw, "CryptUnprotectData") if kind == "dpapi" else _mask(raw)
        return None if plain is None else plain.decode("utf-8")
    except ValueError:
        return None
