# EN: Transcribes speech with time marks and prepares the waveform shown on the timeline.
# VI: Chuyển giọng nói thành chữ kèm mốc thời gian và chuẩn bị dạng sóng cho thanh thời gian.
"""Timed transcription and a bounded envelope of the source audio for the editor."""
import tempfile
import wave
from pathlib import Path

import numpy as np

from src.ai_engines import whisper_fallback as whisper


def envelope(wav):
    with wave.open(str(wav), "rb") as reader:
        step = max(320, (reader.getnframes()+16383)//16384)
        values = []
        while data := reader.readframes(step):
            values.append(float(np.abs(np.frombuffer(data, "<i2").astype(np.int32)).max()))
    scale = max(1, max(values, default=0))
    return [(v / scale)**.5 for v in values]


def _local_segments(path, folder, language, stopped, progress):
    import torch
    from transformers import pipeline
    gpu = torch.cuda.is_available()
    recognizer = pipeline("automatic-speech-recognition", model=str(folder),
                          device=0 if gpu else -1, dtype=torch.float16 if gpu else torch.float32)
    options = {"task": "transcribe"}
    if language:
        options["language"] = language
    with wave.open(str(path), "rb") as reader:
        rate = reader.getframerate()
        while not stopped():
            offset = reader.tell() / rate
            data = reader.readframes(rate * 28)
            if not data:
                break
            samples = np.frombuffer(data, "<i2").astype(np.float32) / 32768
            result = recognizer(samples, return_timestamps=True, generate_kwargs=options)
            for chunk in result["chunks"]:
                start, end = chunk["timestamp"]
                end = min(end or len(samples)/rate, len(samples)/rate)
                if start is not None and end > start and chunk["text"].strip():
                    yield offset + start, offset + end, chunk["text"].strip()
            progress(95 * reader.tell()/max(1, reader.getnframes()), "Đang nhận diện giọng nói…")


def transcribe(video, language, stopped, progress):
    with tempfile.TemporaryDirectory(prefix="sakai_voice_") as folder:
        progress(1, "Đang đọc âm thanh…")
        wav = whisper.extract_audio_to_temp(video, folder)
        if not wav:
            raise ValueError("Không đọc được âm thanh. Kiểm tra video và FFmpeg.")
        peaks = envelope(wav)
        if stopped():
            return [], []
        progress(3, "Đang nạp Whisper…")
        cached = Path.home()/".cache/huggingface/hub/models--openai--whisper-large-v3-turbo/snapshots"
        local = next((p.parent for p in cached.glob("*/model.safetensors") if p.is_file()), None)
        if local:
            segments = list(_local_segments(wav, local, language, stopped, progress))
        elif whisper.is_available():
            segments = whisper.run_whisper_segments(wav, language=language) or []
        else:
            raise ValueError("Cần cài faster-whisper hoặc tải Whisper large-v3-turbo để nhận diện giọng nói.")
        return segments, peaks
