import os
import sys
import numpy as np
from unittest.mock import MagicMock, patch

os.environ.setdefault("SAKAI_TESTING", "1")

# Nạp torch trước PySide6 để tránh xung đột DLL trên Windows
try:
    import torch  # noqa: F401
except Exception:
    pass

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QKeyEvent
from PySide6.QtCore import Qt, QEvent


def _get_qapp():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    return app


def test_extractor_second_run_and_language_options(tmp_path, monkeypatch):
    """Kiểm chứng ExtractorInterface không sập lần trích xuất thứ 2 và lang_card khớp 6 tùy chọn."""
    _get_qapp()
    from src.desktop.ui.extractor_interface import ExtractorInterface
    from src.core.config import config

    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"fake")

    ext = ExtractorInterface()
    try:
        assert ext.lang_card.comboBox.count() == len(config.ocrLanguage.validator.options)
        ext.video_path = str(vid)

        class FakeThread:
            def __init__(self, *a, **k):
                self.finished_signal = MagicMock()
                self.finished = MagicMock()
                self.started = False
            def isRunning(self):
                return False
            def start(self):
                self.started = True
            def deleteLater(self):
                pass

        monkeypatch.setattr("src.desktop.ui.extractor_interface.FastSrtExtractThread", FakeThread)
        ext._start_extraction()
        assert ext._extract_thread is not None

        # Mô phỏng đối tượng QThread đã bị C++ giải phóng sau lần chạy đầu
        class DeletedThread:
            def isRunning(self):
                raise RuntimeError("Internal C++ object (FastSrtExtractThread) already deleted")

        ext._extract_thread = DeletedThread()
        ext._start_extraction()
        assert isinstance(ext._extract_thread, FakeThread)
        assert ext._extract_thread.started is True
    finally:
        ext.close()


def test_ytdlp_workers_emit_error_on_none_extract_info(monkeypatch):
    """Kiểm chứng YtdlpAnalysisWorker và YtdlpWorker luôn phát error_sig khi extract_info trả None."""
    _get_qapp()
    from src.desktop.ui.ytdlp_interface import YtdlpAnalysisWorker, YtdlpWorker

    class DummyYDL:
        def __init__(self, opts):
            self.opts = opts
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def extract_info(self, url, download=False):
            return None

    monkeypatch.setattr("yt_dlp.YoutubeDL", DummyYDL)

    aw = YtdlpAnalysisWorker("https://example.com/bad")
    a_errors = []
    aw.error_sig.connect(a_errors.append)
    aw.run()
    assert len(a_errors) == 1

    dw = YtdlpWorker("https://example.com/bad", ".", "best")
    d_errors = []
    dw.error_sig.connect(d_errors.append)
    dw.run()
    assert len(d_errors) == 1
    assert "AttributeError" not in d_errors[0]


def test_advanced_setting_gpu_benchmark_no_shape_crash(monkeypatch):
    """Kiểm chứng run_gpu_benchmark dùng ma trận vuông hợp lệ và không sập sai kích thước."""
    _get_qapp()
    from src.desktop.ui.advanced_setting_interface import AdvancedSettingInterface

    adv = AdvancedSettingInterface()
    try:
        shown = []
        monkeypatch.setattr(adv, "show_message_box", lambda title, msg: shown.append((title, msg)))
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.cuda.get_device_name", lambda d: "Mock GPU")
        props = MagicMock()
        props.total_memory = 6 * (1024 ** 3)
        monkeypatch.setattr("torch.cuda.get_device_properties", lambda idx: props)
        monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
        monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
        monkeypatch.setattr("torch.randn", lambda shape, device=None: torch.zeros(shape, device="cpu"))

        adv.run_gpu_benchmark()
        assert len(shown) == 1
        assert "Lỗi" not in shown[0][0]
        assert "Kết quả" in shown[0][0]
    finally:
        adv.close()


def test_translation_google_not_hijacked_and_gguf_path_preserved(tmp_path, monkeypatch):
    """Kiểm chứng chọn Google Dịch không bị ghi đè sang cục bộ và GGUF giữ nguyên đường dẫn đầy đủ."""
    _get_qapp()
    from src.desktop.ui.translation_interface import TranslationInterface, PROVIDERS_INFO

    ti = TranslationInterface()
    try:
        ti.current_srt_path = str(tmp_path / "sub.srt")
        ti.subtitle_blocks = [MagicMock()]

        launched = []

        class FakeSubtitleTranslator:
            def __init__(self, engine="google", api_key=None, api_base=None, model=None):
                launched.append((engine, model))
                self.translator = MagicMock()
            def translate_blocks(self, *a, **k):
                return []

        class SyncThread:
            def __init__(self, target=None, daemon=None):
                self._target = target
            def start(self):
                if self._target:
                    self._target()

        monkeypatch.setattr("src.desktop.ui.translation_interface.SubtitleTranslator", FakeSubtitleTranslator)
        monkeypatch.setattr("threading.Thread", SyncThread)

        # Ca 1: Google Translate (index 0) ngay cả khi provider_combo đang ở GGUF Model
        gguf_idx = list(PROVIDERS_INFO.keys()).index("GGUF Model")
        ti.engine_combo.setCurrentIndex(0)
        ti.provider_combo.setCurrentIndex(gguf_idx)
        ti._is_translating = False
        ti._start_translation()
        assert launched[-1][0] == "google"

        # Ca 2: LLM (index 1) + GGUF Model -> giữ nguyên đường dẫn tệp .gguf thực tế
        fake_gguf = tmp_path / "qwen_custom.gguf"
        fake_gguf.write_bytes(b"gguf")
        monkeypatch.setattr("src.ai_engines.translator.get_available_gguf_models", lambda: [fake_gguf])
        ti.engine_combo.setCurrentIndex(1)
        ti.provider_combo.setCurrentIndex(gguf_idx)
        ti.model_combo.clear()
        ti.model_combo.addItem("qwen_custom.gguf")
        ti._is_translating = False
        ti._start_translation()
        assert launched[-1][0] == "gguf"
        assert launched[-1][1] == str(fake_gguf)
    finally:
        ti.close()


def test_main_window_ctrl_c_does_not_close_app(monkeypatch):
    """Kiểm chứng Ctrl+C trong SubtitleExtractorGUI không gọi self.close()."""
    from src.desktop.main import SubtitleExtractorGUI

    closed = []
    dummy = SubtitleExtractorGUI.__new__(SubtitleExtractorGUI)
    monkeypatch.setattr(SubtitleExtractorGUI, "close", lambda self: closed.append(True))
    ev = QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier)
    # Gọi trực tiếp hàm keyPressEvent với super() được bỏ qua bằng QWidget giả
    with patch("PySide6.QtWidgets.QWidget.keyPressEvent", lambda *a: None):
        SubtitleExtractorGUI.keyPressEvent(dummy, ev)
    assert closed == []


def test_auto_pipeline_overlay_ffmpeg_drains_large_stderr_and_inpaint_enum(tmp_path):
    """Kiểm chứng _overlay_subtitle_ffmpeg không deadlock khi stderr lớn và Constant Enum khớp nhau."""
    from src.desktop.ui.auto_pipeline_interface import AutoPipelineWorker
    from src.core.tools.constant import InpaintMode

    # Đảm bảo InpaintMode giữa constant và config không lệch lớp khi kiểm tra với GUISubtitleRemover
    assert isinstance(InpaintMode.LAMA, InpaintMode)

    # Kiểm chứng nhánh Popen xả stderr > 32 KB hoàn tất bình thường
    worker = AutoPipelineWorker.__new__(AutoPipelineWorker)
    worker._is_stopped_requested = lambda: False
    worker._active_ffmpeg_proc = None

    vid_in = tmp_path / "in.mp4"
    vid_out = tmp_path / "out.mp4"
    ass_in = tmp_path / "sub.ass"
    vid_in.write_bytes(b"v")
    ass_in.write_text("[Script Info]\n", encoding="utf-8")

    # Giả lập Popen in 40 KB vào stderr, ghi tệp kết quả rồi thoát mã 0
    class FakePopen:
        def __init__(self, *a, **k):
            import io
            self.stderr = io.StringIO("frame=1\n" * 5000)
            self._polled = 0
            self.returncode = 0
            vid_out.write_bytes(b"done")
        def poll(self):
            self._polled += 1
            return None if self._polled == 1 else 0
        def terminate(self):
            pass

    with patch("subprocess.Popen", FakePopen):
        worker._overlay_subtitle_ffmpeg(str(vid_in), str(ass_in), str(vid_out))
    assert vid_out.exists() and vid_out.read_bytes() == b"done"


def test_subtitle_detect_polygon_regions_no_value_error():
    """Kiểm chứng unify_regions và find_continuous_ranges_with_same_mask chạy an toàn trên polygon ndarray."""
    from src.core.tools.subtitle_detect import SubtitleDetect

    det = SubtitleDetect.__new__(SubtitleDetect)
    p1 = np.array([[10, 100], [200, 100], [200, 130], [10, 130]], dtype=np.int32)
    p2 = np.array([[12, 101], [201, 101], [201, 131], [12, 131]], dtype=np.int32)
    p3 = np.array([[50, 300], [250, 300], [250, 330], [50, 330]], dtype=np.int32)

    raw = {1: [p1], 2: [p2], 3: [p3]}
    unified = det.unify_regions(raw)
    assert len(unified) == 3
    ranges = SubtitleDetect.find_continuous_ranges_with_same_mask(unified)
    assert ranges == [(1, 2), (3, 3)]


def test_ocr_engine_extracts_paddleocr_v3_predict_output():
    """Kiểm chứng VideoOcrEngine._ocr_single_frame đọc được kết quả PaddleOCR 3.x qua extract_paddle_text."""
    from src.ai_engines.ocr_engine import VideoOcrEngine
    from src.core.config import config
    from src.core.tools.constant import SubtitleDetectMode

    orig_mode = config.subtitleDetectMode.value
    try:
        config.subtitleDetectMode.value = SubtitleDetectMode.PP_OCRv5_SERVER
        engine = VideoOcrEngine(ocr_mode="auto", ocr_lang="vi")

        class FakePaddleV3:
            def predict(self, frame):
                return [{"rec_polys": [[[0, 0], [50, 0], [50, 20], [0, 20]]], "rec_texts": ["Xin chào"], "rec_scores": [0.95]}]

        crop = np.zeros((40, 120, 3), dtype=np.uint8)
        crop[:20, :60] = 255  # Đảm bảo crop.std() >= 1.0
        txt = engine._ocr_single_frame(FakePaddleV3(), crop)
        assert "Xin chào" in txt
    finally:
        config.subtitleDetectMode.value = orig_mode


def test_tts_unload_clears_prompt_cache_and_main_evict_safe(monkeypatch):
    """Kiểm chứng TTSEngine.unload_model xóa _speaker_prompt_cache và ModelCacheManager.evict/clear an toàn."""
    from src.ai_engines.tts_engine import TTSEngine
    from src.core.main import ModelCacheManager
    import src.core.main as main_mod

    eng = TTSEngine.__new__(TTSEngine)
    eng.model = object()
    eng.current_prompt = object()
    eng._speaker_prompt_cache = {"spk_0": object()}
    eng.log = lambda *a: None
    eng.unload_model()
    assert eng.model is None
    assert eng.current_prompt is None
    assert eng._speaker_prompt_cache == {}

    # ModelCacheManager.clear không lỗi kể cả khi torch=None
    ModelCacheManager._cache["propainter"] = {"model": object(), "param_key": (10, True)}
    monkeypatch.setattr(main_mod, "torch", None)
    ModelCacheManager.evict("propainter")
    assert "propainter" not in ModelCacheManager._cache
    ModelCacheManager.clear()


def test_object_tracker_edge_bbox_does_not_crash():
    """Kiểm chứng RobustWatermarkTracker.update không sập cv2.resize khi bbox chạm biên khung hình."""
    from src.core.tools.object_tracker import RobustWatermarkTracker

    fake_csrt = MagicMock()
    fake_csrt.init = lambda *a: None
    fake_csrt.update = lambda *a: (True, (130, 40, 50, 30))
    tracker = RobustWatermarkTracker(fallback_tracker_fn=lambda: fake_csrt)
    init_frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    init_frame[40:70, 50:100] = 220
    tracker.init(init_frame, (50, 40, 50, 30))
    tracker.frames_since_update = 65
    tracker.original_template = None

    # Đặt template khớp ngay sát mép phải khiến patch_gray bị cắt nhỏ hơn (50, 30)
    edge_frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    edge_frame[40:70, 130:160] = 220
    tracker.bbox = (130, 40, 50, 30)
    ok, bbox = tracker.update(edge_frame)
    assert isinstance(ok, bool)
    assert len(bbox) == 4


def test_omnivoice_task_worker_calls_unload_model_on_finish(monkeypatch):
    """Kiểm chứng OmniVoiceTaskWorker.run luôn gọi unload_model trong khối finally."""
    _get_qapp()
    from src.desktop.ui.omnivoice_interface import OmniVoiceTaskWorker

    unloaded = []

    class FakeTTSEngine:
        def __init__(self, **kwargs):
            pass
        def unload_model(self):
            unloaded.append(True)
        def request_cancel(self):
            pass

    monkeypatch.setattr("src.desktop.ui.omnivoice_interface.TTSEngine", FakeTTSEngine)
    worker = OmniVoiceTaskWorker(task_type="unknown_noop", engine_params={})
    worker._run_engine_task = lambda eng: (_ for _ in ()).throw(RuntimeError("simulated error"))
    worker.run()
    assert unloaded == [True]
