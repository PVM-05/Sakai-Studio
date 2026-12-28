# EN: Detects the available graphics hardware (CUDA, DirectML, MPS) and chooses where models
# run.
# VI: Nhận biết phần cứng đồ họa đang có (CUDA, DirectML, MPS) và chọn nơi chạy mô hình.
import sys


def _safe_print(msg: str):
    try:
        print(msg)
    except Exception:
        try:
            encoding = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
            print(msg.encode(encoding, errors="replace").decode(encoding))
        except Exception:
            pass

import traceback
import importlib.util

try:
    import torch
except ImportError:
    torch = None

from src.core.config import tr

class HardwareAccelerator:

    _instance = None

    @classmethod
    def instance(cls):
        """
        EN: Return the single shared instance (Singleton pattern).
        VI: Trả về đối tượng dùng chung duy nhất (mẫu Singleton).
        """
        if cls._instance is None:
            cls._instance = HardwareAccelerator()
            cls._instance.initialize()
        return cls._instance

    def __init__(self):
        self.__cuda = False
        self.__dml = False
        self.__mps = False
        self.__onnx_providers = []
        self.__enabled = True
        self.__device = None

    def initialize(self):
        self.check_directml_available()
        self.check_cuda_available()
        self.check_mps_available()
        self.load_onnx_providers()

    def check_directml_available(self):
        try:
            self.__dml = importlib.util.find_spec("torch_directml") is not None
        except (ImportError, ValueError):
            self.__dml = False

    def check_cuda_available(self):
        self.__cuda = bool(torch is not None and torch.cuda.is_available())

    def check_mps_available(self):
        self.__mps = bool(torch is not None and hasattr(torch, "backends") and torch.backends.mps.is_available() and torch.backends.mps.is_built())

    def load_onnx_providers(self):
        try:
            import onnxruntime as ort
            available_providers = ort.get_available_providers()
            for provider in available_providers:
                if provider in [
                    "CPUExecutionProvider"
                ]:
                    continue
                if provider not in [
                    # EN: DirectML: any graphics card on Windows
                    # VI: DirectML: mọi loại card đồ họa trên Windows
                    "DmlExecutionProvider",
                    "ROCMExecutionProvider",        # AMD ROCm
                    "MIGraphXExecutionProvider",    # AMD MIGraphX
                    # EN: AMD VitisAI: Ryzen AI on Windows, about as fast as DirectML in our
                    # tests
                    # VI: AMD VitisAI: Ryzen AI trên Windows, tốc độ đo được gần bằng DirectML
                    "VitisAIExecutionProvider",
                    "OpenVINOExecutionProvider",    # Intel GPU
                    "MetalExecutionProvider",       # Apple macOS
                    "CoreMLExecutionProvider",      # Apple macOS
                    "CUDAExecutionProvider",        # Nvidia GPU
                ]:
                    _safe_print(tr['Main']['OnnxExectionProviderNotSupportedSkipped'].format(provider))
                    continue
                _safe_print(tr['Main']['OnnxExecutionProviderDetected'].format(provider))
                self.__onnx_providers.append(provider)
        except ModuleNotFoundError as e:
            _safe_print(tr['Main']['OnnxRuntimeNotInstall'])

    def has_accelerator(self):
        if not self.__enabled:
            return False
        return self.__cuda or self.__dml or self.__mps or len(self.__onnx_providers) > 0

    @property
    def accelerator_name(self):
        if not self.__enabled:
            return "CPU"
        if self.__dml:
            return "DirectML"
        if self.__cuda:
            return "GPU"
        if self.__mps:
            return "MPS"
        elif len(self.__onnx_providers) > 0:
            return ", ".join(self.__onnx_providers)
        else:
            return "CPU"

    @property
    def onnx_providers(self):
        if not self.__enabled:
            return ["CPUExecutionProvider"]
        return self.__onnx_providers

    def has_cuda(self):
        if not self.__enabled:
            return False
        return self.__cuda
    
    def has_mps(self):
        if not self.__enabled:
            return False
        return self.__mps

    def set_enabled(self, enable):
        self.__enabled = enable

    def get_available_vram_mb(self):
        """
        EN: Free GPU memory in MB, or 0 without a GPU.
        VI: Bộ nhớ đồ họa còn trống tính bằng MB, bằng 0 nếu không có GPU.
        """
        if not self.__enabled:
            return 0
        if self.__cuda:
            try:
                from src.ai_engines.text_reader import free_mb
                return free_mb()
            except Exception:
                return 0
        if self.__mps:
            try:
                # EN: MPS cannot report its memory, so system memory is used as a guide
                # VI: MPS không cho biết bộ nhớ, nên dùng bộ nhớ hệ thống để ước lượng
                import subprocess
                result = subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True)
                total_mem = int(result.stdout.strip()) / (1024 * 1024)
                # EN: Assume half of it is available
                # VI: Ước lượng an toàn là dùng được một nửa
                return total_mem * 0.5
            except Exception:
                return 0
        return 0

    @property
    def device(self):
        """
        EN: onnxruntime-directml and torch-directml conflict when both start together, so this
        one is initialised late. Version 1.20.1 is used because 1.21.1 does not run on Windows
        10.
        VI: onnxruntime-directml và torch-directml xung đột khi cùng khởi tạo, nên phần này
        được khởi tạo muộn. Dùng bản 1.20.1 vì bản 1.21.1 không chạy trên Windows 10.
        """
        if self.__enabled:
            if self.__dml:
                try:
                    import torch_directml
                    self.__dml = True
                    return torch_directml.device(torch_directml.default_device())
                except:
                    traceback.print_exc()
                    self.__dml = False
            if self.__cuda and torch is not None:
                return torch.device("cuda:0")
            if self.__mps and torch is not None:
                return torch.device("mps")
        return torch.device("cpu") if torch is not None else "cpu"