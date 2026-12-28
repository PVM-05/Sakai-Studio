# EN: Shared text reader. It loads the OCR model once and gives the GPU memory back when a
# video model needs it.
# VI: Bộ đọc chữ dùng chung. Mô hình OCR chỉ nạp một lần và nhường bộ nhớ đồ họa khi mô hình
# video cần.
"""Bộ đọc chữ PP-OCRv6 dùng chung. Luôn chạy bằng GPU, chỉ dùng CPU khi hết bộ nhớ đồ họa."""

import gc
import logging
import os
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

logger = logging.getLogger(__name__)
MODELS = Path(__file__).parent/"models"/"pp-ocrv6"
# Một bộ đọc giữ khoảng 1,2 GB, gồm cả phần cố định của CUDA.
NEEDED_MB = 1500
RETRY_SECONDS = 20
_alive = weakref.WeakSet()


def out_of_memory(exc):
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or any(part in text for part in (
        "out of memory", "failed to allocate", "unable to allocate", "bad allocation", "resourceexhausted",
        "available memory of"))


def card_free_mb():
    """What the driver counts as free. On Windows torch does not see the memory other programs hold."""
    import ctypes

    class Memory(ctypes.Structure):
        _fields_ = [(name,ctypes.c_ulonglong) for name in ("total","free","used")]

    try:
        nvml = ctypes.CDLL("nvml.dll" if os.name=="nt" else "libnvidia-ml.so.1")
        card,memory = ctypes.c_void_p(),Memory()
        if nvml.nvmlInit_v2():
            return None
        try:
            if nvml.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(card)) or \
                    nvml.nvmlDeviceGetMemoryInfo(card,ctypes.byref(memory)):
                return None
            return memory.free/2**20
        finally:
            nvml.nvmlShutdown()
    except (OSError,AttributeError):
        return None


def free_mb():
    """Free graphics memory. Zero when the graphics card is off or missing.

    Windows moves what does not fit to system memory instead of failing, so ask before loading.
    """
    try:
        import torch
        from src.core.config import config
        if not config.hardwareAcceleration.value or not torch.cuda.is_available():
            return 0
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]/2**20
        card = card_free_mb() if torch.cuda.device_count()==1 else None
        return free if card is None else min(free,card)
    except (ImportError, AttributeError, RuntimeError):
        return 0


@contextmanager
def within_free_memory():
    """Let torch use only what other programs leave free, so it reports a full card instead of spilling.

    Work spilled to system memory is many times slower, and slows the other programs down as well.
    """
    free = free_mb()
    if not free:
        yield
        return
    import torch
    room = torch.cuda.memory_reserved()+free*2**20
    torch.cuda.set_per_process_memory_fraction(min(1.,max(.02,room/torch.cuda.mem_get_info()[1])))
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.)


def rest_all():
    """Leave the graphics memory to a video model. Every reader comes back by itself on its next call."""
    for reader in list(_alive):
        reader.rest()


class TextReader:
    """Call it with a BGR frame to get the RapidOCR result."""

    def __init__(self, *, recognize=True, limit=None, language="auto", threshold=0.5):
        self.language, self.threshold = language, threshold
        self.recognize, self.limit = recognize, limit
        self.engine, self.on_gpu, self.retry_at = None, False, 0.
        self.lock = RLock()
        _alive.add(self)

    def _build(self, gpu):
        from rapidocr import RapidOCR
        # The direction check sometimes turns an upright subtitle over and reads nonsense.
        params = {"EngineConfig.onnxruntime.intra_op_num_threads": 4,
                  "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                  "Global.use_cls": False, "Global.use_rec": self.recognize}
        if self.threshold != 0.5:
            params["Global.text_score"] = self.threshold
        specific = self.recognize and self.language not in ("auto", "ch", "japan", "en")
        if specific:
            from rapidocr import LangRec, ModelType, OCRVersion
            script = {"korean": "korean", "ru": "cyrillic", "ar": "arabic", "th": "th"}.get(self.language, "latin")
            params.update({"Rec.lang_type": LangRec(script), "Rec.model_type": ModelType.MOBILE,
                           "Rec.ocr_version": OCRVersion.PPOCRV5})
        if self.limit:
            params["Det.limit_side_len"] = self.limit
        if gpu:
            import onnxruntime
            from src.ai_engines.onnxruntime_cuda import preload_onnxruntime_cuda_dlls_if_needed
            preload_onnxruntime_cuda_dlls_if_needed(onnxruntime, ["CUDAExecutionProvider"])
            cuda = "EngineConfig.onnxruntime.cuda_ep_cfg."
            # An exhaustive search repeats for every new text size and takes many seconds.
            params.update({"EngineConfig.onnxruntime.use_cuda": True, cuda+"cudnn_conv_algo_search": "HEURISTIC",
                           cuda+"arena_extend_strategy": "kSameAsRequested"})
            # The larger model is too slow for the processor.
            files = {"Det.model_path": MODELS/"det_medium.onnx", "Rec.model_path": MODELS/"rec_medium.onnx"}
            if all(path.is_file() for path in files.values()):
                if specific:
                    del files["Rec.model_path"]
                if self.limit:
                    # The small detector finds more of the tilted signs and huge letters.
                    del files["Det.model_path"]
                params.update({key: str(path) for key,path in files.items()})
        engine = RapidOCR(params=params)
        if gpu and "CUDAExecutionProvider" not in engine.text_det.session.session.get_providers():
            raise RuntimeError("ONNX Runtime không mở được GPU.")
        return engine

    def _ready(self):
        if self.engine is not None and (self.on_gpu or time.monotonic() < self.retry_at):
            return
        if free_mb() >= NEEDED_MB:
            self.rest()
            try:
                self.engine, self.on_gpu = self._build(True), True
                return
            except Exception as exc:
                self.rest()
                logger.warning("Không đọc chữ bằng GPU được, tạm dùng CPU: %s", exc)
        self.retry_at = time.monotonic()+RETRY_SECONDS
        if self.engine is None:
            self.engine, self.on_gpu = self._build(False), False

    def rest(self):
        with self.lock:
            if self.engine is not None and self.on_gpu:
                self.engine, self.on_gpu = None, False
                gc.collect()

    def __call__(self, frame):
        with self.lock:
            self._ready()
            try:
                return self.engine(frame)
            except Exception as exc:
                if not self.on_gpu or not out_of_memory(exc):
                    raise
                logger.warning("Hết bộ nhớ đồ họa khi đọc chữ, tạm dùng CPU.")
            self.rest()
            self.engine, self.retry_at = self._build(False), time.monotonic()+RETRY_SECONDS
            return self.engine(frame)


class ListReader(TextReader):
    """The same reader with the older result: a list of box, text and score, and the time taken."""

    def __call__(self, frame):
        found = super().__call__(frame)
        if found.boxes is None:
            return None, None
        boxes = [box.tolist() for box in found.boxes]
        if not self.recognize:
            return [[box] for box in boxes], None
        return [[box,text,float(score)] for box,text,score in zip(boxes,found.txts,found.scores)], None
