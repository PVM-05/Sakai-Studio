"""Điểm khởi động của bản cài. Thêm --tu-kiem-tra <tệp.json> để chạy thử mà không mở cửa sổ."""
import multiprocessing
import os
import runpy
import sys


def _prepare():
    # Bản không có cửa sổ dòng lệnh để trống luồng xuất, khiến print và thanh tiến độ báo lỗi.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if getattr(sys, "frozen", False):
        # Thiết lập dùng đường dẫn tương đối nên phải mở từ thư mục cài đặt.
        os.chdir(os.path.dirname(sys.executable))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _prepare()
    if len(sys.argv) == 3 and sys.argv[1] == "--tu-kiem-tra":
        from tu_kiem_tra import main
        sys.exit(main(sys.argv[2]))
    try:
        import torch  # noqa: F401  Phải nạp trước PySide6 để tránh xung đột thư viện động.
    except Exception:
        pass
    runpy.run_module("src.desktop.main", run_name="__main__", alter_sys=True)
