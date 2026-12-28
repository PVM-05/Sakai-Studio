"""Lớp thay thế tối thiểu khi máy chưa cài đủ thư viện của OmniVoice."""
from dataclasses import dataclass
from typing import Any, Optional

OmniVoice = None
OmniVoiceConfig = None

@dataclass
class OmniVoiceGenerationConfig:
    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 5.0
    class_temperature: float = 0.0
    denoise: bool = True
    preprocess_prompt: bool = True
    postprocess_output: bool = True
    audio_chunk_duration: float = 8.0
    audio_chunk_threshold: float = 12.0
    pad_duration: float = 0.08
    fade_duration: float = 0.03

class VoiceClonePrompt:
    def __init__(self, **kwargs: Any):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def save(self, path: str) -> None:
        pass

    @classmethod
    def load(cls, path: str) -> "VoiceClonePrompt":
        return cls(path=path)
