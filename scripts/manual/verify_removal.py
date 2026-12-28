"""Exercise a real RapidOCR scan, subtitle removal and FFmpeg decode without user media."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def verify(folder):
    import torch  # noqa: F401  Load before Qt on Windows.
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from src.desktop.ui.home_interface import HomeInterface
    from src.desktop.ui.removal_workspace import RemovalWorkspace
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    from src.core.config import config
    from src.core.tools.constant import SubtitleDetectMode

    app = QApplication.instance() or QApplication([])
    config.hardwareAcceleration.value = False
    HomeInterface._check_session_recovery = lambda self: None
    workspace = RemovalWorkspace()
    editor = workspace.editor
    workspace.resize(1280, 760)
    workspace.show()
    QTest.qWait(200)

    def wait_for_task():
        deadline = time.monotonic() + 150
        while editor.stop is not None:
            app.processEvents()
            if time.monotonic() > deadline:
                editor.stop.set()
                raise TimeoutError(editor.status.text())
            time.sleep(.025)

    src, video, result = (folder / name for name in ("input.avi", "sample.mp4", "result.mp4"))
    out = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 12, (640, 360))
    try:
        assert out.isOpened()
        for i in range(24):
            image = np.full((360, 640, 3), 42, np.uint8)
            cv2.putText(image, "LOGO", (8, 28), 0, .72, (255, 255, 255), 2, cv2.LINE_AA)
            # A stationary sign centred *inside* the usual subtitle band.
            cv2.putText(image, "CAFE OPEN", (244, 283), 0, .82, (255, 255, 255), 2, cv2.LINE_AA)
            text = "HELLO SAKAI" if i < 12 else "WELCOME BACK"
            width = cv2.getTextSize(text, 0, 1.05, 2)[0][0]
            cv2.putText(image, text, ((640 - width)//2, 316), 0, 1.05, (255, 255, 255), 2, cv2.LINE_AA)
            out.write(image)
    finally:
        out.release()
    ff = FFmpegCLI.instance().ffmpeg_path
    subprocess.run([ff, "-loglevel", "error", "-i", str(src), "-f", "lavfi", "-i",
                    "sine=frequency=500:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(video)], check=True)
    try:
        workspace.home._add_and_select_media_files([str(video)])
        goal = workspace.goal
        QTest.mouseClick(goal, Qt.LeftButton, pos=QPoint(goal.width()//2, 15))
        QTest.mouseClick(goal, Qt.LeftButton, pos=QPoint(185, 52))
        QTest.keyClick(goal, Qt.Key_Home)
        QTest.keyClick(goal, Qt.Key_Return)
        QTest.qWait(120)
        assert config.subtitleDetectMode.value == SubtitleDetectMode.RAPID_OCR
        goal.scene.pick.emit("language", 2)
        goal.scene.pick.emit("filter", 1)
        assert config.ocrLanguage.value == "en" and config.ocrFilter.value == "strict"
        goal.setCurrentIndex(0)
        suggestions = []
        workspace.home.auto_detect_result_signal.connect(suggestions.append)
        workspace.home._on_auto_detect_clicked()
        deadline = time.monotonic() + 150
        while not suggestions:
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError("No region suggestions")
            time.sleep(.025)
        boxes = suggestions[0][2]
        print("Verified caption regions:", boxes)
        assert isinstance(boxes, list) and boxes and all(top > 283 for top, *_ in boxes), boxes
        goal.setCurrentIndex(1)
        editor.mode.setCurrentIndex(0)
        editor.speed.setCurrentIndex(0)
        editor.careful.setChecked(False)
        editor.sharp.setChecked(False)
        editor.scan_btn.click()
        wait_for_task()
        print([(t.text, t.start, t.end, t.action) for t in editor.tracks])
        assert any(t.action == "erase" for t in editor.tracks), editor.status.text()
        assert not any(t.action == "erase" and t.quad(t.start)[:, 1].mean() < 150 for t in editor.tracks)
        signs = [t for t in editor.tracks if "CAFE" in t.text.upper()]
        assert signs and all(t.action == "keep" for t in signs)
        assert any(t.review_reason for t in signs)
        table = editor.table
        QTest.qWait(160)
        assert editor.tracks[0].action == "keep"
        for choice, expected in [(3, "protect"), (0, "keep")]:
            QTest.mouseClick(table, Qt.LeftButton, pos=QPoint(table.width() - 42, 20))
            QTest.qWait(100)
            popup = next(w for w in app.allWindows() if w.isVisible() and w.type() == Qt.Popup)
            QTest.mouseClick(popup, Qt.LeftButton, pos=QPoint(44, 20 + 32 * choice))
            QTest.qWait(100)
            assert editor.tracks[0].action == expected, editor.tracks[0].action
        editor.start(str(result))
        wait_for_task()
        assert result.exists(), editor.status.text()
        subprocess.run([ff, "-loglevel", "error", "-xerror", "-i", str(result), "-map", "0:a:0",
                        "-map", "0:v:0", "-f", "null", "-"], check=True)
        cap = cv2.VideoCapture(str(result))
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                assert np.sum(frame[:40] > 180) > 100, f"Missing logo in frame {count}"
                assert np.sum(frame[258:287] > 180) > 900, f"Missing sign in frame {count}"
                assert np.sum(frame[290:] > 180) < 300, f"Residual text in frame {count}"
                count += 1
        finally:
            cap.release()
        assert count == 24
    finally:
        workspace.home.task_list_component.delete_task(0, force=True)
        workspace.close()
        QTest.qWait(250)
    video.unlink()
    print("OK: 24 frames, retained logo and lower sign, subtitle band cleared, audio decoded, source released")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="sakai-ocr-") as temp:
        os.environ.update(SAKAI_TESTING="1", QT_QPA_PLATFORM="offscreen", SAKAI_CONFIG_DIR=str(Path(temp)/"config"))
        if sys.platform == "win32":
            os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["WINDIR"])/"Fonts"))
        verify(Path(temp))
