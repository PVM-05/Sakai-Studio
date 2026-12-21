import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import numpy as np

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestSAM2AndVideoOcrThread(unittest.TestCase):
    def test_sam2_tracker_no_cv2_unbound_and_fail_fast(self):
        from src.core.tools.sam2_tracker import SAM2VideoTracker

        # Xác nhận cv2 không còn là biến cục bộ/cellvar gây UnboundLocalError
        self.assertNotIn("cv2", SAM2VideoTracker.track_chunk.__code__.co_cellvars)
        self.assertNotIn("cv2", SAM2VideoTracker.track_chunk.__code__.co_freevars)
        self.assertNotIn("cv2", SAM2VideoTracker.track_chunk.__code__.co_varnames)

        tracker = SAM2VideoTracker.__new__(SAM2VideoTracker)
        tracker.video_path = "nonexistent.mp4"
        tracker.predictor = None

        with patch("tempfile.mkdtemp") as mock_mkdtemp:
            with self.assertRaises(RuntimeError):
                tracker.track_chunk([(0, 0, 10, 10)], 1, 5)
            mock_mkdtemp.assert_not_called()

        tracker.release()
        self.assertIsNone(tracker.predictor)

    def test_sam2_tracker_cleanup_on_exception_and_no_none_sentinel(self):
        from src.core.tools.sam2_tracker import SAM2VideoTracker

        tracker = SAM2VideoTracker.__new__(SAM2VideoTracker)
        tracker.video_path = "dummy.mp4"
        fake_pred = MagicMock()
        fake_pred.init_state.return_value = {"state": 1}
        fake_pred.propagate_in_video.side_effect = RuntimeError("CUDA OOM")
        tracker.predictor = fake_pred

        fake_cap = MagicMock()
        fake_cap.get.side_effect = lambda p: 64.0
        fake_cap.read.return_value = (True, np.zeros((64, 64, 3), dtype=np.uint8))

        created_dirs = []
        orig_mkdtemp = tempfile.mkdtemp

        def spy_mkdtemp(**kw):
            d = orig_mkdtemp(**kw)
            created_dirs.append(d)
            return d

        with patch("tempfile.mkdtemp", side_effect=spy_mkdtemp), \
             patch("src.core.tools.common_tools.open_capture_no_hwaccel", return_value=fake_cap):
            with self.assertRaises(RuntimeError):
                tracker.track_chunk([(5, 5, 20, 20)], 1, 2, prompt_frame_offset=99)

        fake_pred.reset_state.assert_called_once_with({"state": 1})
        self.assertTrue(created_dirs and not os.path.exists(created_dirs[0]))
        self.assertEqual(tracker.video_width, 64)
        self.assertEqual(tracker.video_height, 64)

    def test_sam2_segmentor_cpu_fallback_and_release(self):
        from src.core.tools.sam2_helper import SAM2Segmentor

        with patch("torch.cuda.is_available", return_value=False):
            seg = SAM2Segmentor(device="cuda")
        self.assertEqual(seg.device, "cpu")
        seg.release()
        self.assertIsNone(seg.predictor)

    def test_video_ocr_thread_uses_readable_path_and_forwards_stop(self):
        from src.core.workers.video_ocr_thread import VideoOcrThread

        _ensure_qapp()
        t = VideoOcrThread("C:\\test\\tiếng_việt.mp4", [])
        fake_eng = MagicMock()
        t._engine = fake_eng
        t.stop()
        fake_eng.stop.assert_called_once()
        src = inspect.getsource(VideoOcrThread.run)
        self.assertIn("get_readable_path", src)


class TestWhisperFallback(unittest.TestCase):
    def test_whisper_filter_windows_path_escaping(self):
        from src.ai_engines.whisper_fallback import _build_ffmpeg_whisper_filter

        expr = _build_ffmpeg_whisper_filter(r"C:\models\ggml-tiny.bin", r"C:\temp\out.srt", language="vi")
        self.assertIn(r"model='C\:/models/ggml-tiny.bin'", expr)
        self.assertIn(r"destination='C\:/temp/out.srt'", expr)

    def test_extract_audio_to_temp_catches_filenotfound(self):
        from src.ai_engines.whisper_fallback import extract_audio_to_temp

        with tempfile.TemporaryDirectory() as td, \
             patch("src.ai_engines.whisper_fallback._find_ffmpeg_executable", return_value="missing_ffmpeg_bin"), \
             patch("src.ai_engines.whisper_fallback.subprocess.run", side_effect=FileNotFoundError("no bin")):
            res = extract_audio_to_temp("video.mp4", td)
        self.assertIsNone(res)

    def test_run_whisper_segments_falls_back_to_cpu(self):
        import types
        from src.ai_engines.whisper_fallback import run_whisper_segments

        calls = []

        class FakeModel:
            def __init__(self, size, device="auto", compute_type="int8"):
                calls.append((device, compute_type))
                if device == "auto":
                    raise RuntimeError("cublas64_12.dll missing")

            def transcribe(self, path, language=None):
                seg = MagicMock(start=0.5, end=2.0, text="Xin chào")
                return iter([seg]), None

        fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_p = tf.name
        try:
            with patch("src.ai_engines.whisper_fallback._module_can_import", return_value=True), \
                 patch.dict("sys.modules", {"faster_whisper": fake_fw}):
                segs = run_whisper_segments(wav_p)
            self.assertEqual(calls, [("auto", "int8"), ("cpu", "int8")])
            self.assertEqual(segs, [(0.5, 2.0, "Xin chào")])
        finally:
            if os.path.exists(wav_p):
                os.remove(wav_p)


class TestDiarizationAndVoiceSeparator(unittest.TestCase):
    def test_external_diarization_ndarray_centroid_and_no_double_count(self):
        import types
        from src.ai_engines.speaker_diarization import (
            CharacterVoiceProfile,
            ExternalDiarizationVerifier,
        )
        from src.ai_engines.translator import SubtitleBlock

        prof = CharacterVoiceProfile(
            speaker_id="Người nói 1",
            display_name="Người nói 1",
            utterance_count=5,
        )
        prof.embedding = np.ones(192, dtype=np.float32)
        blks = [SubtitleBlock(1, "00:00:00,000", "00:00:02,000", "Alo", speaker="Người nói 1")]
        fake_pipe = MagicMock()
        fake_turn = MagicMock(start=0.0, end=2.0)
        fake_pipe.return_value = MagicMock(itertracks=MagicMock(return_value=[(fake_turn, None, "SPEAKER_00")]))
        fake_pyannote = types.SimpleNamespace(Pipeline=MagicMock(from_pretrained=MagicMock(return_value=fake_pipe)))

        from src.core.config import app_config
        orig_deep = getattr(getattr(app_config, "mmoTTSDeepDiarization", None), "value", False)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_p = tf.name
        try:
            if getattr(app_config, "mmoTTSDeepDiarization", None) is not None:
                app_config.mmoTTSDeepDiarization.value = True
            with patch.dict("sys.modules", {"pyannote": types.SimpleNamespace(audio=fake_pyannote), "pyannote.audio": fake_pyannote}), \
                 patch.object(ExternalDiarizationVerifier, "is_available", return_value=True), \
                 patch("src.ai_engines.diarization_matching.evaluate_binary_quality_gate", return_value=True):
                res = ExternalDiarizationVerifier.verify_or_fallback(
                    wav_p,
                    {"Người nói 1": prof},
                    subtitle_blocks=blks,
                )
            self.assertEqual(res["Người nói 1"].utterance_count, 1)
        finally:
            if getattr(app_config, "mmoTTSDeepDiarization", None) is not None:
                app_config.mmoTTSDeepDiarization.value = orig_deep
            if os.path.exists(wav_p):
                os.remove(wav_p)

    def test_campp_session_closed_before_external_verifier(self):
        import soundfile as sf
        from src.ai_engines.speaker_diarization import SpeakerDiarizationCoordinator
        from src.ai_engines.translator import SubtitleBlock

        coord = SpeakerDiarizationCoordinator(allow_mock=True)
        events = []

        def fake_close(sess):
            events.append("close_session")

        def fake_verify(*a, **kw):
            events.append("verify")
            return a[1]

        blks = [SubtitleBlock(1, "00:00:00,500", "00:00:02,500", "Xin chào")]
        wave = np.sin(np.linspace(0, 200, 48000)).astype(np.float32) * 0.3
        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, "audio.wav")
            sf.write(wav_p, wave, 16000)
            with patch("src.ai_engines.speaker_diarization.create_speaker_session", return_value=(object(), "Mock")), \
                 patch("src.ai_engines.speaker_diarization.batch_extract_speaker_embeddings", return_value=np.ones((1, 192), dtype=np.float32)), \
                 patch("src.ai_engines.speaker_diarization.close_speaker_session", side_effect=fake_close), \
                 patch("src.ai_engines.speaker_diarization.ExternalDiarizationVerifier.verify_or_fallback", side_effect=fake_verify):
                coord.process_video_subtitles(wav_p, blks, temp_dir=td)
            self.assertGreaterEqual(len(events), 2)
            self.assertEqual(events[0], "close_session")
            self.assertEqual(events[1], "verify")

    def test_voice_separator_no_eager_onnx_session(self):
        from src.ai_engines.voice_separator import AIVoiceSeparator

        sep = AIVoiceSeparator(model_path="nonexistent.onnx")
        self.assertIsNone(sep._onnx_session)


class TestOmniVoiceEngineAndInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_qapp()

    def test_tts_marker_matched_resets_per_block(self):
        from src.ai_engines.tts_engine import TTSEngine
        from src.ai_engines.translator import SubtitleBlock

        eng = TTSEngine.__new__(TTSEngine)
        eng.speaker_profiles = {}
        eng._speaker_instruct_cache = {}
        eng.log = lambda *a, **kw: None
        blks = [
            SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "[Nữ] Xin chào"),
            SubtitleBlock(2, "00:00:03,000", "00:00:04,000", "- Chào bạn"),
        ]
        profiles = eng.detect_speakers_from_srt_text(blks)
        self.assertEqual(blks[0].text, "Xin chào")
        spk2 = blks[1].speaker
        self.assertEqual(profiles[spk2]["status"], "review_needed")
        self.assertAlmostEqual(profiles[spk2]["gender_confidence"], 0.40)

    def test_tts_set_reference_voice_transcribes_before_load_and_writes_cache(self):
        from src.ai_engines.tts_engine import TTSEngine
        import soundfile as sf

        with tempfile.TemporaryDirectory() as user_dir, tempfile.TemporaryDirectory() as cache_dir:
            ref_wav = os.path.join(user_dir, "my_voice.wav")
            sf.write(ref_wav, np.sin(np.linspace(0, 100, 24000)).astype(np.float32) * 0.2, 24000)

            eng = TTSEngine.__new__(TTSEngine)
            eng.ref_text = ""
            eng.preprocess_prompt = False
            eng.voice_prompt_cache_dir = cache_dir
            eng.log = lambda *a, **kw: None
            eng.model = MagicMock()
            eng.model._asr_pipe = None
            eng.model.create_voice_clone_prompt.return_value = "PROMPT_OK"
            order = []
            eng._transcribe_ref_audio_fallback = lambda *a, **kw: (order.append("transcribe"), "xin chao")[1]
            eng.load_model = lambda: order.append("load_model")

            ok = eng.set_reference_voice(ref_wav, force=True)
            self.assertTrue(ok)
            self.assertEqual(order, ["transcribe", "load_model"])
            # Không xả tệp _norm24k.wav vào thư mục người dùng
            self.assertFalse(os.path.exists(os.path.join(user_dir, "my_voice_norm24k.wav")))

            # reset_speaker_locked_prompt phải giữ nguyên active ref_audio_path
            active_ref = os.path.join(cache_dir, "ref_voice_active.wav")
            Path(active_ref).write_bytes(b"keep")
            eng.ref_audio_path = active_ref
            eng._speaker_prompt_cache = {}
            eng._speaker_instruct_cache = {}
            eng.reset_speaker_locked_prompt()
            self.assertTrue(os.path.exists(active_ref))

    def test_omnivoice_interface_single_clone_and_srt_sync(self):
        from src.desktop.ui.omnivoice_interface import OmniVoiceInterface
        from src.ai_engines.translator import SubtitleBlock

        ui = OmniVoiceInterface()
        try:
            ui.current_ref_audio_path = "C:\\dummy\\ref.wav"
            ui.combo_mode.setCurrentIndex(0)  # Nhân bản giọng nói (0: clone, 1: design, 2: auto)
            captured_params = []

            class FakeWorker:
                def __init__(self, **kwargs):
                    captured_params.append(kwargs.get("engine_params", {}))
                    self.progressSignal = MagicMock()
                    self.logSignal = MagicMock()
                    self.speakersDetectedSignal = MagicMock()
                    self.finishedSignal = MagicMock()
                    self.finished = MagicMock()
                def isRunning(self):
                    return False
                def start(self):
                    pass
                def deleteLater(self):
                    pass

            with patch("src.desktop.ui.omnivoice_interface.OmniVoiceTaskWorker", FakeWorker), \
                 patch("os.path.exists", return_value=True):
                ui._launch_worker("transcribe_ref")
                ui._launch_worker("single_synth", text="Xin chào", output_path="out.wav")
            self.assertEqual(len(captured_params), 2)
            for ep in captured_params:
                self.assertEqual(ep["mode"], "clone")
                self.assertEqual(ep["ref_audio_path"], "C:\\dummy\\ref.wav")

            # Đồng bộ text đã tách tiền tố từ worker về UI
            ui.subtitle_blocks = [SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "Nam: Xin chào", translated_text="Nam: Xin chào")]
            worker_blk = SubtitleBlock(1, "00:00:01,000", "00:00:02,000", "Xin chào", translated_text="Xin chào", speaker="Người nói 1")
            ui._worker = MagicMock(subtitle_blocks=[worker_blk])
            with patch("src.ai_engines.tts_engine.GlobalVoiceAllocator.allocate_distinct_voices"):
                ui._on_speakers_detected({"Người nói 1": {"speaker_id": "Người nói 1", "display_name": "Người nói 1", "method": "preset"}})
            self.assertEqual(ui.subtitle_blocks[0].text, "Xin chào")
            self.assertEqual(ui.subtitle_blocks[0].translated_text, "Xin chào")
        finally:
            ui.close()


if __name__ == "__main__":
    unittest.main()
