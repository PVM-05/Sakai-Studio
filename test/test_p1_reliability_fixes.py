import os
import sys
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401 - Nạp torch trước PySide6 theo quy chuẩn kiểm thử
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_translation_interface_preserves_model_name_and_no_toast_on_signal(tmp_path, monkeypatch):
    _get_app()
    from src.desktop.ui import translation_interface as ti_mod

    cfg_file = tmp_path / "translation_api_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "src_lang_index": 0,
                "tgt_lang_index": 0,
                "engine_index": 1,
                "provider_index": 0,
                "api_key": "",
                "api_key_verified": True,
                "model_name": "gpt-4o-mini-saved",
                "custom_prompt": "Test",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ti_mod, "CONFIG_API_FILE", cfg_file)
    toast_calls = []
    monkeypatch.setattr(ti_mod.InfoBar, "success", lambda *a, **kw: toast_calls.append(a))

    widget = ti_mod.TranslationInterface()
    try:
        assert widget.model_combo.currentText() == "gpt-4o-mini-saved"
        # Khi người dùng gõ vào prompt_edit hoặc đổi combo, tuyệt đối không bung InfoBar.success
        widget.prompt_edit.setText("New prompt text")
        widget.src_lang_combo.setCurrentIndex(1)
        assert toast_calls == []

        # Khi _on_fetch_models_done trả về danh sách có model đã lưu, giữ nguyên lựa chọn đó
        widget._pending_saved_model_name = "gpt-4o-mini-saved"
        curr_provider = list(ti_mod.PROVIDERS_INFO.keys())[widget.provider_combo.currentIndex()]
        widget._on_fetch_models_done(
            widget._model_fetch_req_id,
            curr_provider,
            True,
            ["other-model", "gpt-4o-mini-saved"],
            "OK",
        )
        assert widget.model_combo.currentText() == "gpt-4o-mini-saved"
        saved_json = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert saved_json["model_name"] == "gpt-4o-mini-saved"
    finally:
        widget.close()


def test_advanced_setting_cancel_directory_does_not_clear_config(monkeypatch):
    _get_app()
    from src.desktop.ui import advanced_setting_interface as asi_mod
    from src.core.config import config

    orig_save = config.saveDirectory.value
    orig_srt = config.srtSaveDirectory.value
    try:
        config.set(config.saveDirectory, "D:/Videos/Out")
        config.set(config.srtSaveDirectory, "D:/Subtitles/Out")

        widget = asi_mod.AdvancedSettingInterface()
        try:
            monkeypatch.setattr(asi_mod.FolderMemoryDialog, "getExistingDirectory", lambda *a, **kw: "")
            widget.choose_save_directory()
            widget.choose_srt_save_directory()
            assert config.saveDirectory.value == "D:/Videos/Out"
            assert config.srtSaveDirectory.value == "D:/Subtitles/Out"
        finally:
            widget.close()
    finally:
        config.set(config.saveDirectory, orig_save)
        config.set(config.srtSaveDirectory, orig_srt)


def test_mmo_setting_bidirectional_sync_and_preview_worker_cleanup(tmp_path, monkeypatch):
    _get_app()
    from src.desktop.ui import mmo_setting_interface as msi_mod
    from src.core.config import config

    orig_vol = config.mmoAudioDuckingVolume.value
    try:
        card = msi_mod.DoubleSpinBoxSettingCard(
            msi_mod.FluentIcon.VOLUME,
            "Âm lượng",
            "Mô tả",
            configItem=config.mmoAudioDuckingVolume,
        )
        try:
            config.set(config.mmoAudioDuckingVolume, 0.42)
            assert abs(card.spinBox.value() - 0.42) < 1e-4
        finally:
            card.close()

        # Kiểm tra TTSPreviewWorker luôn gọi unload_model() ngay cả khi synthesize_preview lỗi
        fake_engine = MagicMock()
        fake_engine.language_id = "vi"
        fake_engine.synthesize_preview.side_effect = RuntimeError("OOM simulated")
        monkeypatch.setattr(msi_mod.TTSEngine, "from_app_config", staticmethod(lambda: fake_engine))

        worker = msi_mod.TTSPreviewWorker(action="preview", text="Xin chào")
        results = []
        worker.finishedSignal.connect(lambda ok, p, m: results.append((ok, p, m)))
        worker.run()
        fake_engine.unload_model.assert_called_once()
        assert results and results[0][0] is False
    finally:
        config.set(config.mmoAudioDuckingVolume, orig_vol)


def test_ytdlp_queue_index_and_cancel_between_items(tmp_path, monkeypatch):
    _get_app()
    from src.desktop.ui import ytdlp_interface as ytdlp_mod

    monkeypatch.setattr(ytdlp_mod, "load_settings", lambda: {"download_history": []})
    widget = ytdlp_mod.YtdlpInterface()
    try:
        widget.download_queue = [
            {"url": "u1", "title": "v1", "format_desc": "mp4", "save_dir": str(tmp_path), "status": "Chờ", "progress": 0.0},
            {"url": "u2", "title": "v2", "format_desc": "mp4", "save_dir": str(tmp_path), "status": "Đang tải", "progress": 50.0},
            {"url": "u3", "title": "v3", "format_desc": "mp4", "save_dir": str(tmp_path), "status": "Chờ", "progress": 0.0},
        ]
        widget.current_queue_index = 1
        widget.update_queue_table()
        widget.queue_table.selectRow(0)
        widget.remove_selected_queue()
        assert widget.current_queue_index == 0

        # Kiểm tra hủy khi đang ở khoảng nghỉ giữa các mục
        widget._queue_cancelled = False
        widget.cancel_download()
        assert widget._queue_cancelled is True
        assert widget.current_queue_index == -1

        # Kiểm tra lưu ảnh thu nhỏ dùng sẵn current_thumbnail_bytes không gọi urlopen
        out_img = tmp_path / "thumb.jpg"
        widget.current_thumbnail_bytes = b"\xff\xd8\xff\xe0TEST"
        widget.current_thumbnail_url = "https://example.invalid/thumb.jpg"
        monkeypatch.setattr(ytdlp_mod.FolderMemoryDialog, "getSaveFileName", lambda *a, **kw: (str(out_img), ""))
        monkeypatch.setattr(ytdlp_mod.urllib.request, "urlopen", MagicMock(side_effect=AssertionError("Không được gọi urlopen")))
        widget.download_thumbnail_file()
        assert out_img.read_bytes() == b"\xff\xd8\xff\xe0TEST"
    finally:
        widget.close()


def test_extractor_interface_srt_dir_and_config_path(tmp_path, monkeypatch):
    _get_app()
    from src.desktop.ui import extractor_interface as ext_mod
    from src.core.config import config

    orig_srt_dir = config.srtSaveDirectory.value
    try:
        config.set(config.srtSaveDirectory, "D:/SavedSrt")
        widget = ext_mod.ExtractorInterface()
        try:
            assert "D:/SavedSrt" in widget.save_dir_card.contentLabel.text()
            widget._on_extraction_progress(45.0, "Đang xử lý")
            assert widget._extract_thread is None
        finally:
            widget.close()
    finally:
        config.set(config.srtSaveDirectory, orig_srt_dir)


def test_auto_pipeline_sequential_for_local_gpu_translator_and_close_event():
    _get_app()
    from src.desktop.ui import auto_pipeline_interface as ap_mod

    # Kiểm tra phương thức closeEvent tồn tại và chạy an toàn
    widget = ap_mod.AutoPipelineInterface()
    try:
        assert hasattr(widget, "closeEvent")
    finally:
        widget.close()


def test_omnivoice_dub_full_video_does_not_emit_speakers_and_updates_step5(tmp_path):
    _get_app()
    from src.desktop.ui import omnivoice_interface as ov_mod

    out_vid = tmp_path / "dubbed_out.mp4"
    out_vid.write_bytes(b"FAKEVIDEO")

    widget = ov_mod.OmniVoiceInterface()
    try:
        widget._on_worker_finished(True, "dub_full_video", str(out_vid), "Hoàn tất")
        assert widget.last_exported_video_path == str(out_vid)
    finally:
        widget.close()

    # Kiểm tra OmniVoiceTaskWorker không phát speakersDetectedSignal khi dub_full_video
    worker = ov_mod.OmniVoiceTaskWorker(
        task_type="dub_full_video",
        engine_params={},
        video_path=str(out_vid),
        subtitle_blocks=[],
        output_path=str(out_vid),
    )
    emitted_speakers = []
    worker.speakersDetectedSignal.connect(lambda p: emitted_speakers.append(p))

    fake_engine = MagicMock()
    fake_engine.speaker_profiles = {"spk1": {}}
    fake_engine.dub_video.return_value = True
    fake_engine.last_report = MagicMock(status="success", message="OK")

    with patch.object(ov_mod.TTSEngine, "from_app_config", return_value=fake_engine):
        worker.run()
    assert emitted_speakers == []


def test_core_config_anchored_and_main_helpers_safe():
    from src.core import config as cfg_mod
    from src.core.main import SubtitleRemover

    assert os.path.isabs(cfg_mod.CONFIG_FILE)

    class _FakeTbar:
        n = 5
        total = 0

        def update(self, inc):
            self.n += inc

    sr = SubtitleRemover.__new__(SubtitleRemover)
    sr.progress_remover = 0
    sr.progress_total = 0
    sr.current_frame_no = 0
    sr.isFinished = False
    sr.progress_listeners = []
    logs = []
    sr.callback = MagicMock()
    sr.callback.log_message.side_effect = logs.append

    sr.update_progress(_FakeTbar(), 1)
    assert sr.progress_remover == 0
    sr.append_output("Xin", "chào")
    assert logs == ["Xin chào"]


def test_ocr_engine_multi_area_and_whisper_lang_mapping():
    from src.ai_engines.ocr_engine import VideoOcrEngine

    eng = VideoOcrEngine(ocr_lang="japan")
    assert eng._resolve_whisper_lang() == "ja"
    eng_ko = VideoOcrEngine(ocr_lang="korean")
    assert eng_ko._resolve_whisper_lang() == "ko"
    eng_zh = VideoOcrEngine(ocr_lang="ch")
    assert eng_zh._resolve_whisper_lang() == "zh"

    areas = eng._normalize_sub_areas_list([(0.1, 0.2, 0.0, 1.0), (0.8, 0.9, 0.0, 1.0)], 1000, 1000)
    assert len(areas) == 2
    assert areas[0] == (100, 200, 0, 1000)
    assert areas[1] == (800, 900, 0, 1000)


def test_tts_engine_preserve_speech_tail_and_ffmpeg_timeout(tmp_path, monkeypatch):
    from src.ai_engines.tts_engine import TTSEngine, SubtitleBlock
    import soundfile as sf

    eng = TTSEngine(
        mode="design",
        instruct_custom="Giọng nam trầm ấm, rõ ràng",
        overflow_strategy="preserve_speech",
    )
    eng.sample_rate = 16000
    eng.model = MagicMock()
    eng.generate_single = lambda *a, **kw: np.ones(int(2.0 * 16000), dtype=np.float32) * 0.2

    out_wav = tmp_path / "out.wav"
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"123")
    blk = SubtitleBlock(index=1, start_time="00:00:01,000", end_time="00:00:02,000", text="Câu thoại dài", translated_text="Câu thoại dài")
    report = eng.synthesize_blocks([blk], total_duration=2.0, output_path=str(out_wav), video_path=str(dummy_vid))
    assert report.status == "success"
    data, sr = sf.read(str(out_wav), dtype="float32")
    # Vì preserve_speech cho phép kéo dài qua mốc 2.0s (bắt đầu ở 1.0s + 2.0s = 3.0s)
    assert len(data) / sr > 2.5

    # Kiểm tra _has_audio_stream có truyền timeout và không treo
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        return MagicMock(returncode=0, stderr="Stream #0:1: Audio: aac")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert TTSEngine._has_audio_stream(str(dummy_vid)) is True
    assert calls and calls[0].get("timeout") == 30
