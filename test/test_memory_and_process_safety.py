import os
import sys
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SAKAI_TESTING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401 - Nap torch truoc PySide6 tren Windows
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.ai_engines.paddle_compat import build_paddle_text_detector, extract_paddle_det_polygons
from src.core.tools.subtitle_remover_remote_call import SubtitleRemoverRemoteCall
from src.core.tools.process_manager import ProcessManager


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_build_paddle_text_detector_prefers_det_only():
    """build_paddle_text_detector ưu tiên dùng TextDetection thay vì nạp cả mô hình nhận diện ký tự."""
    fake_instance = MagicMock()
    mock_td = MagicMock(return_value=fake_instance)
    with patch.dict("sys.modules", {"paddleocr": MagicMock(TextDetection=mock_td)}):
        det = build_paddle_text_detector("gpu", model_dir="E:/fake_det", model_name="PP-OCRv5_server_det")
    assert det is fake_instance
    mock_td.assert_called_once()


def test_extract_paddle_det_polygons_filters_by_score():
    """extract_paddle_det_polygons lọc đúng đa giác theo ngưỡng điểm dt_scores."""
    fake_model = MagicMock()
    fake_model.predict.return_value = [
        {
            "res": {
                "dt_polys": [
                    [[10, 10], [100, 10], [100, 40], [10, 40]],
                    [[10, 50], [100, 50], [100, 80], [10, 80]],
                ],
                "dt_scores": [0.92, 0.15],
            }
        }
    ]
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    polys = extract_paddle_det_polygons(fake_model, frame, threshold=0.3)
    assert len(polys) == 1
    assert polys[0].dtype == np.int32
    assert polys[0].shape == (4, 2)


def test_gui_subtitle_remover_append_output_no_duplicate_print(capsys):
    """append_output không in lặp ra console khi đã có callback.log_message."""
    from src.core.main import GUISubtitleRemover

    dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
    dummy.callback = MagicMock()
    dummy.callback.log_message = MagicMock()

    GUISubtitleRemover.append_output(dummy, "Thử nghiệm log duy nhất")
    captured = capsys.readouterr()
    assert captured.out == ""
    dummy.callback.log_message.assert_called_once_with("Thử nghiệm log duy nhất")

    dummy.callback = None
    GUISubtitleRemover.append_output(dummy, "Log khi không có callback")
    captured2 = capsys.readouterr()
    assert "Log khi không có callback" in captured2.out


def test_gui_subtitle_remover_preview_downscaled_and_throttled():
    """update_preview_with_comp thu nhỏ khung hình 1080p xuống <=480px, truyền frame_ori=None và điều tiết tần suất."""
    from src.core.main import GUISubtitleRemover

    dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
    dummy.callback = MagicMock()
    dummy.callback.update_preview = MagicMock()
    dummy._last_preview_emit_ts = 0.0
    dummy._preview_min_interval = 0.25
    dummy._preview_max_width = 480

    frame_hd = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(20):
        GUISubtitleRemover.update_preview_with_comp(dummy, frame_hd, frame_hd)

    assert dummy.callback.update_preview.call_count == 1
    sent_ori, sent_comp = dummy.callback.update_preview.call_args[0]
    assert sent_ori is None
    assert sent_comp.shape[1] == 480
    assert sent_comp.shape[0] == 270


def test_gui_subtitle_remover_report_detect_progress_throttled():
    """report_detect_progress điều tiết tần suất báo tiến độ 0-40% trong pha dò phụ đề."""
    from src.core.main import GUISubtitleRemover

    dummy = GUISubtitleRemover.__new__(GUISubtitleRemover)
    dummy.callback = MagicMock()
    dummy.callback.update_progress = MagicMock()
    dummy.progress_listeners = []
    dummy.isFinished = False
    dummy.progress_total = 0
    dummy.current_frame_no = 0
    dummy._last_progress_emit_ts = 0.0
    dummy._last_progress_value = -1
    dummy._progress_min_interval = 0.25

    for i in range(1, 1001):
        GUISubtitleRemover.report_detect_progress(dummy, i, 1000)

    assert dummy.callback.update_progress.call_count <= 5
    last_call = dummy.callback.update_progress.call_args[0]
    assert last_call[0] == 40
    assert last_call[2] == 1000


def test_remote_call_queue_bounded_and_nonblocking():
    """SubtitleRemoverRemoteCall giới hạn maxsize, không treo hay phình RAM khi đẩy 500 khung preview."""
    rc = SubtitleRemoverRemoteCall(maxsize=8)
    rc.running = False  # Ngừng tiêu thụ để giả lập bên nhận bận
    small = np.zeros((10, 10, 3), dtype=np.uint8)
    for _ in range(500):
        SubtitleRemoverRemoteCall.remote_call_update_preview_with_comp(rc.queue, None, small)
    assert rc.queue.qsize() <= 8
    rc.stop()


def test_sttn_auto_inpaint_oom_recovery_and_raise_unrecoverable():
    """STTNAutoInpaint chia đôi lô khi gặp MemoryError và không nuốt ngoại lệ không phục hồi được."""
    from src.ai_engines.inpaint.sttn_auto_inpaint import STTNAutoInpaint

    obj = STTNAutoInpaint.__new__(STTNAutoInpaint)
    mock_sttn = MagicMock()

    def fake_inpaint(frames):
        if len(frames) > 2:
            raise MemoryError("Unable to allocate 9.67 MiB")
        return [np.zeros_like(f) for f in frames]

    mock_sttn.inpaint.side_effect = fake_inpaint
    obj.sttn_inpaint = mock_sttn

    batch = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(6)]
    out = STTNAutoInpaint._inpaint_region_with_oom_recovery(obj, batch)
    assert len(out) == 6

    mock_sttn.inpaint.side_effect = RuntimeError("Lỗi phần cứng không phục hồi")
    with pytest.raises(RuntimeError):
        STTNAutoInpaint._inpaint_region_with_oom_recovery(obj, batch[:2])


def test_process_manager_job_and_is_process_alive():
    """ProcessManager khởi tạo Job Object hợp lệ và _is_process_alive nhận diện đúng PID sống/chết."""
    from src.desktop.ui.home_interface import _is_process_alive

    assert _is_process_alive(os.getpid()) is True
    assert _is_process_alive(99999999) is False

    pm = ProcessManager()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        pm.add_process(proc, name="test_child")
        if os.name == "nt":
            assert pm._job_handle is not None
    finally:
        pm.terminate_all()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_home_interface_frame_cache_limit_and_none_ori_preview():
    """HomeInterface xử lý an toàn frame_ori=None và giới hạn _frame_cache tối đa 60 khung."""
    _get_app()
    from src.desktop.ui.home_interface import HomeInterface

    dummy = MagicMock()
    dummy.frame_count = 100
    dummy._frame_cache = {}
    import threading
    dummy._cache_lock = threading.Lock()
    dummy.video_slider = MagicMock()
    dummy.video_display_component = MagicMock()
    dummy._img_resize = lambda f: f

    small = np.zeros((90, 160, 3), dtype=np.uint8)
    HomeInterface.update_preview_with_comp(dummy, [None, small])
    dummy.video_display_component.update_video_display.assert_called_once()

    for idx in range(1, 85):
        HomeInterface._apply_seek_frame(dummy, small, idx, is_exact=True)
    assert len(dummy._frame_cache) <= 60
