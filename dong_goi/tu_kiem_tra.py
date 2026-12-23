"""Kiểm tra bản cài: nạp thư viện, mở giao diện và xóa chữ trọn một video ngắn."""
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

MODULES = (
    "torch", "torchvision", "torchaudio", "onnxruntime", "cv2", "rapidocr", "rapidocr_onnxruntime",
    "transformers", "llama_cpp", "faster_whisper", "sam2.build_sam", "edge_tts", "yt_dlp", "librosa",
    "omnivoice.models.omnivoice", "src.ai_engines.tts_engine", "src.ai_engines.translator",
    "src.ai_engines.inpaint.propainter_inpaint", "src.ai_engines.inpaint.sttn_auto_inpaint",
)


def _libraries():
    failed = {}
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as error:
            failed[name] = f"{type(error).__name__}: {error}"
    # Mô-đun này nuốt lỗi thiếu thư viện rồi để trống torch, nên phải hỏi thẳng.
    from src.ai_engines.inpaint import propainter_inpaint
    if propainter_inpaint.torch is None:
        failed["propainter"] = "Thiếu thư viện phụ thuộc"
    if failed:
        raise RuntimeError(json.dumps(failed, ensure_ascii=False))
    import torch
    return {"torch": torch.__version__, "cuda_build": torch.version.cuda, "gpu": torch.cuda.is_available()}


def _video(path, text):
    import cv2
    import numpy as np
    rng = np.random.default_rng(1)
    base = cv2.resize(rng.integers(60, 190, (12, 20, 3), np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for _ in range(30):
        frame = base.copy()
        if text:
            cv2.putText(frame, "HELLO SUBTITLE", (130, 310), 0, 1.4, (0, 0, 0), 9)
            cv2.putText(frame, "HELLO SUBTITLE", (130, 310), 0, 1.4, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    return base


def _erase():
    """Tải trọng số LaMa, quét chữ, phục hồi nền và xuất MP4 bằng FFmpeg đi kèm."""
    import cv2
    import numpy as np
    from src.core import dynamic_text_auto
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder)/"goc.mp4", Path(folder)/"xoa.mp4"
        base = _video(source, True)
        dynamic_text_auto.run(source, target, [], threading.Event(), lambda *_: None, quality="compact", scope="all")
        cap = cv2.VideoCapture(str(target))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 15)
        ok, frame = cap.read()
        cap.release()
        area = np.s_[260:325, 120:520]
        error = float(np.abs(frame[area].astype(int)-base[area]).mean()) if ok else 999.
    if count != 30 or error > 25:
        raise RuntimeError(f"Kết quả sai: {count} khung, sai số nền {error:.1f}")
    return {"khung": count, "sai_so_nen": round(error, 1), "ffmpeg": FFmpegCLI.instance().ffmpeg_path}


def _window():
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from src.desktop.main import SubtitleExtractorGUI
    app = QApplication.instance() or QApplication(sys.argv)
    window = SubtitleExtractorGUI()
    window.show()
    result = {"tieu_de": window.windowTitle(), "bieu_tuong": not window.windowIcon().isNull()}
    QTimer.singleShot(3000, window.close)
    QTimer.singleShot(4000, app.quit)
    app.exec()
    if not result["bieu_tuong"]:
        raise RuntimeError("Thiếu biểu tượng cửa sổ.")
    return result


def main(report):
    steps, good = {}, True
    for name, step in (("thu_vien", _libraries), ("xoa_chu", _erase), ("giao_dien", _window)):
        start = time.time()
        try:
            steps[name] = {"dat": True, **step()}
        except BaseException:
            good = False
            steps[name] = {"dat": False, "loi": traceback.format_exc()[-6000:]}
        steps[name]["giay"] = round(time.time()-start, 1)
        # Ghi sau từng bước để còn dấu vết khi tiến trình bị đóng đột ngột.
        Path(report).write_text(json.dumps(steps, ensure_ascii=False, indent=2), encoding="utf-8")
    os._exit(0 if good else 1)
