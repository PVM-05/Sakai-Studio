# EN: Third-party code: the OmniVoice speech model. The project calls it from
# ai_engines/tts_engine.py.
# VI: Mã của bên thứ ba: mô hình giọng nói OmniVoice. Dự án gọi mô hình này từ
# ai_engines/tts_engine.py.
import warnings
from importlib.metadata import PackageNotFoundError, version

warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message="invalid escape sequence",
    module="pydub.utils",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.distributed.algorithms.ddp_comm_hooks",
)

try:
    __version__ = version("omnivoice")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "OmniVoice",
    "OmniVoiceConfig",
    "OmniVoiceGenerationConfig",
    "VoiceClonePrompt",
]


def __getattr__(name):
    """Chỉ nạp transformers và torchaudio khi thật sự dùng mô hình, để ứng dụng mở nhanh."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from omnivoice.models import omnivoice as source
    except ImportError:
        from omnivoice import _fallback as source
    globals().update({key: getattr(source, key) for key in __all__})
    return globals()[name]
