"""Chụp các màn hình của Sakai Studio ở chế độ ẩn để rà giao diện."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCREENS = ("tudong", "tai", "trich", "dich", "xoa", "longtieng", "mmo", "caidat")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Thư mục lưu ảnh")
    parser.add_argument("--theme", default="light,dark")
    parser.add_argument("--size", default="1180x780,960x600")
    parser.add_argument("--only", default=",".join(SCREENS))
    parser.add_argument("--video", type=Path, help="Video mẫu để nạp vào các màn hình")
    args = parser.parse_args()
    unknown = set(args.only.split(",")) - set(SCREENS)
    if unknown:
        parser.error(f"Không có màn hình: {', '.join(sorted(unknown))}")
    if args.video and not args.video.is_file():
        parser.error(f"Không tìm thấy video: {args.video}")
    return args


def main():
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    video = str(args.video.resolve()) if args.video else None

    # Phải đặt trước khi nạp ứng dụng để không ghi vào cấu hình thật
    os.environ["SAKAI_TESTING"] = "1"
    os.environ["SAKAI_CONFIG_DIR"] = tempfile.mkdtemp(prefix="sakai_chup_")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT), str(ROOT / "src" / "ai_engines")]

    import torch  # noqa: F401  Nạp trước PySide6 để tránh chậm và xung đột thư viện
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from qfluentwidgets import Theme, setTheme

    app = QApplication([])
    from src.desktop.main import MainWindow
    from src.desktop.ui.home_interface import HomeInterface

    HomeInterface._check_session_recovery = lambda self: None  # Hộp hỏi khôi phục sẽ chặn lệnh chụp
    window = MainWindow()
    window.showNormal()

    if video:
        window.homeInterface._add_and_select_media_files([video])
        window.extractorInterface._add_videos([video])
        window.autoPipelineInterface._set_video_queue([video])

    open_screen = {
        "tudong": lambda: window.switchTo(window.autoPipelineInterface),
        "tai": lambda: window.open_tool(0),
        "trich": lambda: window.open_tool(1),
        "dich": lambda: window.open_tool(2),
        "xoa": lambda: window.open_tool(3),
        "longtieng": lambda: window.switchTo(window.omnivoiceInterface),
        "mmo": lambda: window.switchTo(window.mmoSettingInterface),
        "caidat": lambda: window.switchTo(window.advancedSettingInterface),
    }
    for theme in args.theme.split(","):
        setTheme(Theme.DARK if theme == "dark" else Theme.LIGHT)
        for size in args.size.split(","):
            window.resize(*map(int, size.split("x")))
            for name in args.only.split(","):
                open_screen[name]()
                QTest.qWait(600)
                target = output / f"{name}_{theme}_{size}.png"
                if not window.grab().save(str(target)):
                    raise RuntimeError(f"Không lưu được ảnh: {target}")
                print(target, flush=True)
    app.processEvents()
    os._exit(0)  # Bỏ qua bước đóng các mô hình và luồng nền


if __name__ == "__main__":
    main()
