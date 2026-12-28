# EN: Names of the restoration models and text detectors that the user can choose.
# VI: Tên các mô hình phục hồi nền và bộ tìm chữ mà người dùng có thể chọn.
from enum import Enum, unique

@unique
class InpaintMode(Enum):
    """
    EN: Background restoration models.
    VI: Các mô hình phục hồi nền.
    """
    STTN_AUTO = "sttn-auto"
    STTN_DET = "sttn-det"
    LAMA = "lama"
    PROPAINTER = "propainter"
    OPENCV = "opencv"
    SMART_AUTO = "smart-auto"

@unique
class SubtitleDetectMode(Enum):
    """
    EN: Text detection engines.
    VI: Các bộ tìm chữ.
    """
    RAPID_OCR = "RAPID_OCR"
    PP_OCRv5_MOBILE = "PP_OCRv5_MOBILE"
    PP_OCRv5_SERVER = "PP_OCRv5_SERVER"
    PADDLE_OCR = "PADDLE_OCR"
    NONE = "NONE"