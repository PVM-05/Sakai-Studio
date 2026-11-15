"""Kiểm thử tích hợp luồng phân đoạn âm thanh với kiểm chứng thị giác Giai đoạn 2."""

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.ai_engines.speaker_diarization import SpeakerDiarizationCoordinator
from src.ai_engines.visual_speaker_verifier import VisualVerificationResult, VisualVerificationStatus
from src.core.config import app_config


@dataclass
class DummyBlock:
    index: int
    start_time: str
    end_time: str
    text: str
    speaker: str = ""
    voice_ref_path: str = ""
    voice_instruct: str = ""
    confidence_level: str = "high"
    is_speaker_locked: bool = False
    visual_status: str = ""
    visual_reason: str = ""
    review_needed: bool = False
    coverage_ratio: float = 1.0


def _write_test_wav(path: str, duration_s: float = 4.0, sr: int = 16000):
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    sf.write(path, sig, sr)


def test_coordinator_skips_visual_when_disabled_or_no_video(tmp_path):
    """Khi tắt kiểm chứng thị giác hoặc thiếu tệp video gốc, luồng âm thanh chạy bình thường."""
    wav_path = str(tmp_path / "audio.wav")
    _write_test_wav(wav_path)
    blocks = [
        DummyBlock(1, "00:00:00,000", "00:00:01,800", "Câu một"),
        DummyBlock(2, "00:00:02,000", "00:00:03,800", "Câu hai"),
    ]
    coord = SpeakerDiarizationCoordinator(prefer_cuda=False, allow_mock=True)

    orig_flag = app_config.mmoTTSVisualVerification.value
    try:
        app_config.mmoTTSVisualVerification.value = False
        with patch(
            "src.ai_engines.visual_speaker_verifier.VisualSpeakerVerifier.verify_video_speakers"
        ) as mock_vis:
            profiles = coord.process_video_subtitles(wav_path, blocks, temp_dir=str(tmp_path))
            assert len(profiles) >= 1
            mock_vis.assert_not_called()

        app_config.mmoTTSVisualVerification.value = True
        with patch(
            "src.ai_engines.visual_speaker_verifier.VisualSpeakerVerifier.verify_video_speakers"
        ) as mock_vis:
            profiles = coord.process_video_subtitles(wav_path, blocks, temp_dir=str(tmp_path))
            assert len(profiles) >= 1
            mock_vis.assert_not_called()
    finally:
        app_config.mmoTTSVisualVerification.value = orig_flag


def test_coordinator_invokes_visual_with_source_video_path(tmp_path):
    """Khi bật kiểm chứng thị giác và có source_video_path, hệ thống truyền đúng tệp video gốc."""
    wav_path = str(tmp_path / "audio.wav")
    vid_path = str(tmp_path / "sample.mp4")
    _write_test_wav(wav_path)
    with open(vid_path, "wb") as f:
        f.write(b"\x00\x00\x00\x20ftypisom")

    blocks = [
        DummyBlock(1, "00:00:00,000", "00:00:01,800", "Câu một"),
        DummyBlock(2, "00:00:02,000", "00:00:03,800", "Câu hai"),
    ]
    coord = SpeakerDiarizationCoordinator(prefer_cuda=False, allow_mock=True)

    orig_flag = app_config.mmoTTSVisualVerification.value
    orig_mode = app_config.mmoTTSVisualMode.value
    try:
        app_config.mmoTTSVisualVerification.value = True
        app_config.mmoTTSVisualMode.value = "cartoon"

        with patch(
            "src.ai_engines.visual_speaker_verifier.VisualSpeakerVerifier.verify_video_speakers",
            return_value={
                0: VisualVerificationResult(1, VisualVerificationStatus.CONFIRMED, "Người nói 1", 0.9, 0, "Khớp"),
            },
        ) as mock_vis:
            profiles = coord.process_video_subtitles(
                wav_path,
                blocks,
                temp_dir=str(tmp_path),
                source_video_path=vid_path,
            )
            assert len(profiles) >= 1
            mock_vis.assert_called_once()
            call_args = mock_vis.call_args
            actual_vid = (call_args.args[0] if call_args.args else call_args.kwargs.get("video_path"))
            assert actual_vid == vid_path
    finally:
        app_config.mmoTTSVisualVerification.value = orig_flag
        app_config.mmoTTSVisualMode.value = orig_mode
