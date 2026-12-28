# EN: Reads frames ahead in a thread and writes video through FFmpeg, keeping the colours of
# the source.
# VI: Đọc trước khung hình bằng luồng riêng và ghi video qua FFmpeg, giữ đúng màu của video
# gốc.
from collections import deque
import os
import queue
import re
import shutil
import subprocess
import threading
from typing import Dict, List, Optional

import cv2
import numpy as np

from .ffmpeg_cli import FFmpegCLI


_ALLOWED_COLOR_SPACES = {
    "bt709", "bt470bg", "smpte170m", "smpte240m", "bt2020nc", "bt2020c", "fcc", "ycgco",
}
_ALLOWED_COLOR_PRIMARIES = {
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film", "bt2020", "smpte428", "smpte431", "smpte432",
}
_ALLOWED_COLOR_TRANSFERS = {
    "bt709", "gamma22", "gamma28", "smpte170m", "smpte240m", "linear", "log100", "log316",
    "iec61966-2-4", "bt1361e", "iec61966-2-1", "bt2020-10", "bt2020-12", "smpte2084", "arib-std-b67",
}
_ALLOWED_COLOR_RANGES = {"tv", "pc", "mpeg", "jpeg"}


def _resolve_ffprobe_path() -> Optional[str]:
    """Tìm đường dẫn ffprobe cùng thư mục với ffmpeg hoặc trong PATH."""
    ffmpeg_path = FFmpegCLI.instance().ffmpeg_path
    if ffmpeg_path and os.path.isabs(ffmpeg_path):
        ff_dir = os.path.dirname(ffmpeg_path)
        for name in ("ffprobe.exe", "ffprobe"):
            cand = os.path.join(ff_dir, name)
            if os.path.isfile(cand):
                return cand
    return shutil.which("ffprobe")


def probe_video_color_metadata(video_path: str) -> Dict[str, str]:
    """Đọc thông số không gian màu gốc (dải màu, chuẩn màu) của video đầu vào."""
    if not video_path:
        return {}
    startupinfo = None
    creationflags = 0
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        creationflags = 0x08000000

    meta: Dict[str, str] = {}
    ffprobe_path = _resolve_ffprobe_path()
    if ffprobe_path:
        try:
            res = subprocess.run(
                [
                    ffprobe_path,
                    '-v', 'error',
                    '-select_streams', 'v:0',
                    '-show_entries', 'stream=color_space,color_transfer,color_primaries,color_range',
                    '-of', 'default=noprint_wrappers=1',
                    video_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                startupinfo=startupinfo,
                creationflags=creationflags,
                timeout=8,
            )
            if res.returncode == 0 and res.stdout:
                for line in res.stdout.decode('utf-8', errors='ignore').splitlines():
                    if '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    k = k.strip()
                    v = v.strip().lower()
                    if v and v != 'unknown':
                        meta[k] = v
                if meta:
                    return meta
        except Exception:
            pass

    # Dự phòng: đọc từ ffmpeg -hide_banner -i
    try:
        ffmpeg_path = FFmpegCLI.instance().ffmpeg_path
        res = subprocess.run(
            [ffmpeg_path, '-hide_banner', '-i', video_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            startupinfo=startupinfo,
            creationflags=creationflags,
            timeout=8,
        )
        stderr_txt = (res.stderr or b'').decode('utf-8', errors='ignore').lower()
        m = re.search(r'yuv\w+\(([^)]+)\)', stderr_txt)
        if m:
            tokens = [t.strip() for t in m.group(1).split(',')]
            for tok in tokens:
                if '/' in tok:
                    parts = [p.strip() for p in tok.split('/')]
                    if len(parts) >= 3:
                        if parts[0] in _ALLOWED_COLOR_SPACES and 'color_space' not in meta:
                            meta['color_space'] = parts[0]
                        if parts[1] in _ALLOWED_COLOR_PRIMARIES and 'color_primaries' not in meta:
                            meta['color_primaries'] = parts[1]
                        if parts[2] in _ALLOWED_COLOR_TRANSFERS and 'color_transfer' not in meta:
                            meta['color_transfer'] = parts[2]
                    elif len(parts) == 2:
                        if parts[0] in _ALLOWED_COLOR_SPACES and 'color_space' not in meta:
                            meta['color_space'] = parts[0]
                        if parts[1] in _ALLOWED_COLOR_PRIMARIES and 'color_primaries' not in meta:
                            meta['color_primaries'] = parts[1]
                else:
                    if tok in _ALLOWED_COLOR_RANGES:
                        meta['color_range'] = tok
                    if tok in _ALLOWED_COLOR_SPACES:
                        meta.setdefault('color_space', tok)
                    if tok in _ALLOWED_COLOR_PRIMARIES:
                        meta.setdefault('color_primaries', tok)
                    if tok in _ALLOWED_COLOR_TRANSFERS:
                        meta.setdefault('color_transfer', tok)
    except Exception:
        pass
    return meta


def build_color_metadata_ffmpeg_args(color_meta: Optional[Dict[str, str]]) -> List[str]:
    """Chuyển thông số màu hợp lệ sang tham số FFmpeg để giữ nguyên màu gốc khi xuất."""
    if not color_meta or not isinstance(color_meta, dict):
        return []
    args: List[str] = []
    cs = str(color_meta.get('color_space', '')).strip().lower()
    if cs in _ALLOWED_COLOR_SPACES:
        args.extend(['-colorspace', cs])
    cp = str(color_meta.get('color_primaries', '')).strip().lower()
    if cp in _ALLOWED_COLOR_PRIMARIES:
        args.extend(['-color_primaries', cp])
    ct = str(color_meta.get('color_transfer', '')).strip().lower()
    if ct in _ALLOWED_COLOR_TRANSFERS:
        args.extend(['-color_trc', ct])
    cr = str(color_meta.get('color_range', '')).strip().lower()
    if cr in _ALLOWED_COLOR_RANGES:
        args.extend(['-color_range', cr])
    return args


class FramePrefetcher:
    """
    EN: Decodes frames in a background thread. It has the same read and release methods as
    cv2.VideoCapture.
    VI: Giải mã khung hình trong luồng nền. Có các hàm read và release giống cv2.VideoCapture.
    """

    def __init__(self, video_cap, buffer_size=10):
        self.cap = video_cap
        self._buffer = queue.Queue(maxsize=buffer_size)
        self._stopped = False
        self._ended = False
        self._release_on_exit = False
        self._cap_released = False
        self._cap_lock = threading.Lock()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _safe_release_cap(self):
        with self._cap_lock:
            if not self._cap_released and self.cap is not None:
                self._cap_released = True
                self.cap.release()

    def _read_loop(self):
        try:
            while not self._stopped:
                ret, frame = self.cap.read()
                self._buffer.put((ret, frame))
                if not ret:
                    break
        except Exception:
            try:
                self._buffer.put((False, None), timeout=0.5)
            except Exception:
                pass
        finally:
            if self._release_on_exit:
                self._safe_release_cap()

    def read(self):
        """
        EN: Read the next frame, like cv2.VideoCapture.read().
        VI: Đọc khung tiếp theo, giống cv2.VideoCapture.read().
        """
        # Luồng nền chỉ báo hết video một lần. Đọc tiếp mà không ghi nhớ sẽ chờ mãi mãi.
        if self._ended:
            return False, None
        ret, frame = self._buffer.get()
        if not ret:
            self._ended = True
        return ret, frame

    def get(self, propId):
        return self.cap.get(propId)

    def stop(self):
        """
        EN: Stop reading ahead without closing video_cap.
        VI: Dừng đọc trước mà không đóng video_cap.
        """
        self._stopped = True
        try:
            while not self._buffer.empty():
                self._buffer.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=5)

    def release(self):
        self._release_on_exit = True
        self.stop()
        if not self._thread.is_alive():
            self._safe_release_cap()


class FFmpegVideoWriter:
    """
    Thông qua FFmpeg để ghi các khung hình, hỗ trợ GPU Hardware Encoding và fallback CPU libx264.
    """

    _cached_gpu_encoder = {}

    @classmethod
    def detect_gpu_encoder(cls):
        ffmpeg_path = FFmpegCLI.instance().ffmpeg_path
        if ffmpeg_path in cls._cached_gpu_encoder:
            return cls._cached_gpu_encoder[ffmpeg_path]

        detected = 'libx264'
        try:
            # Chạy lệnh kiểm tra các encoder hỗ trợ của FFmpeg không hiển thị cửa sổ console
            startupinfo = None
            creationflags = 0
            if os.name == 'nt':
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                creationflags = 0x08000000  # CREATE_NO_WINDOW

            res = subprocess.check_output(
                [ffmpeg_path, '-hide_banner', '-encoders'],
                stderr=subprocess.STDOUT,
                startupinfo=startupinfo,
                creationflags=creationflags,
                timeout=10,
            ).decode('utf-8', errors='ignore')

            for candidate in ('h264_nvenc', 'h264_amf', 'h264_qsv'):
                if candidate not in res:
                    continue
                # Kiểm tra thực tế phần cứng GPU có khởi tạo được bộ mã hóa hay không
                probe = subprocess.run(
                    [
                        ffmpeg_path,
                        '-hide_banner',
                        '-loglevel', 'error',
                        '-f', 'lavfi',
                        '-i', 'nullsrc=s=256x256:d=0.04',
                        '-frames:v', '1',
                        '-pix_fmt', 'yuv420p',
                        '-c:v', candidate,
                        '-f', 'null',
                        '-',
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    startupinfo=startupinfo,
                    creationflags=creationflags,
                    timeout=5,
                )
                if probe.returncode == 0:
                    detected = candidate
                    break
        except Exception:
            detected = 'libx264'

        cls._cached_gpu_encoder[ffmpeg_path] = detected
        return detected

    def _sdr_color_metadata(self) -> Dict[str, str]:
        """Lọc bỏ thẻ HDR vì luồng xuất luôn dùng yuv420p 8-bit."""
        raw = getattr(self, 'color_metadata', None)
        if not raw or not isinstance(raw, dict):
            return {}
        hdr_values = {"smpte2084", "arib-std-b67", "bt2020", "bt2020nc", "bt2020c", "bt2020-10", "bt2020-12"}
        filtered: Dict[str, str] = {}
        for k in ("color_space", "color_primaries", "color_transfer", "color_range"):
            v = str(raw.get(k, "")).strip().lower()
            if v and v not in hdr_values:
                filtered[k] = v
        return filtered

    def _build_vf_args(self, w: int, h: int) -> List[str]:
        need_even = (w % 2 != 0 or h % 2 != 0)
        sdr_meta = self._sdr_color_metadata()
        scale_opts: List[str] = []
        cs = sdr_meta.get("color_space")
        if cs in {"bt709", "bt470bg", "smpte170m"}:
            scale_opts.append(f"out_color_matrix={cs}")
        cr = sdr_meta.get("color_range")
        if cr in {"tv", "pc", "mpeg", "jpeg"}:
            scale_opts.append(f"out_range={'pc' if cr in {'pc', 'jpeg'} else 'tv'}")
        if not need_even and not scale_opts:
            return []
        dims = "trunc(iw/2)*2:trunc(ih/2)*2" if need_even else "iw:ih"
        if scale_opts:
            return ['-vf', f"scale={dims}:{':'.join(scale_opts)}"]
        return ['-vf', f"scale={dims}"]

    def _start_stderr_drain(self, proc):
        chunks = deque(maxlen=32)
        def _drain():
            try:
                if proc is None or proc.stderr is None:
                    return
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except Exception:
                pass
        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        self._stderr_chunks = chunks
        self._stderr_thread = t

    def _stop_and_get_stderr(self, proc) -> bytes:
        t = getattr(self, '_stderr_thread', None)
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        if proc is not None and getattr(proc, 'stderr', None) is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
        chunks = getattr(self, '_stderr_chunks', None)
        self._stderr_chunks = None
        self._stderr_thread = None
        return b"".join(chunks) if chunks else b""

    def _build_extra_args(self, codec):
        gop_size = str(max(1, int(self.fps)))
        color_args = build_color_metadata_ffmpeg_args(self._sdr_color_metadata())
        if codec == 'h264_nvenc':
            return [
                '-c:v', 'h264_nvenc',
                '-pix_fmt', 'yuv420p',
                '-g', gop_size,
                '-rc', 'vbr',
                '-cq', '18',
                '-b:v', '0',
                '-preset', 'p5',
                '-spatial-aq', '1',
                '-temporal-aq', '1',
                *color_args,
            ]
        if codec == 'h264_amf':
            return [
                '-c:v', 'h264_amf',
                '-pix_fmt', 'yuv420p',
                '-g', gop_size,
                '-rc', 'cqp',
                '-qp_i', '19',
                '-qp_p', '19',
                *color_args,
            ]
        if codec == 'h264_qsv':
            return [
                '-c:v', 'h264_qsv',
                '-pix_fmt', 'yuv420p',
                '-g', gop_size,
                '-global_quality', '19',
                *color_args,
            ]
        return [
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-g', gop_size,
            '-crf', '17',
            '-preset', 'fast',
            *color_args,
        ]

    def _start_process(self, codec):
        w, h = self.size
        self._codec = codec
        extra_args = self._build_extra_args(codec)
        vf_args = self._build_vf_args(w, h)
        cmd = [
            FFmpegCLI.instance().ffmpeg_path,
            '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-s', f'{w}x{h}',
            '-pix_fmt', 'bgr24',
            '-r', str(self.fps),
            '-i', '-',
            *vf_args,
            *extra_args,
            '-loglevel', 'error',
            self.output_path,
        ]
        startupinfo = None
        creationflags = 0
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = 0x08000000  # CREATE_NO_WINDOW

        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            startupinfo=startupinfo,
            creationflags=creationflags,
        )
        self._start_stderr_drain(self._process)

    def __init__(self, output_path, fps, size, color_metadata=None):
        self.output_path = output_path
        self.fps = fps
        self.size = size
        self.color_metadata = color_metadata or {}
        self._fallback_buffer = []
        self._frames_written = 0
        self._can_fallback_cpu = True
        self._released = False
        self._write_error = None
        self._stderr_chunks = None
        self._stderr_thread = None
        w, h = size

        # Mặc định sử dụng CPU encoding libx264; chỉ bật GPU khi khung hình đủ lớn (>=256x256)
        codec = 'libx264'
        use_gpu_enc = True
        try:
            from src.core.config import config
            if getattr(config, 'gpuVideoEncoding', None) is not None:
                use_gpu_enc = config.gpuVideoEncoding.value
        except Exception:
            pass

        if use_gpu_enc and w >= 256 and h >= 256:
            detected_codec = self.detect_gpu_encoder()
            if detected_codec != 'libx264':
                codec = detected_codec

        self._start_process(codec)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False

    def _terminate_proc(self, proc):
        if proc is None:
            return
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass

    def _fallback_to_cpu(self):
        old_proc = self._process
        try:
            if old_proc and old_proc.stdin:
                old_proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        self._terminate_proc(old_proc)
        self._stop_and_get_stderr(old_proc)
        self._start_process('libx264')
        for raw_frame in self._fallback_buffer:
            try:
                self._process.stdin.write(raw_frame)
            except (BrokenPipeError, OSError) as exc:
                self._write_error = exc
                break
        self._fallback_buffer.clear()

    def write(self, frame):
        """Ghi một khung hình BGR vào luồng mã hóa FFmpeg."""
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Khung hình đầu vào không hợp lệ.")
        w, h = self.size
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[1] != w or frame.shape[0] != h:
            raise ValueError(f"Kích thước khung hình {frame.shape} không khớp kích thước mục tiêu ({h}, {w}, 3).")
        if self._write_error is not None:
            # Dừng ngay thay vì chạy tiếp mô hình hàng giờ cho một tệp không thể ghi.
            raise RuntimeError(f"Không thể ghi video, hãy kiểm tra dung lượng ổ đĩa: {self._write_error}")
        if self._process is None or self._process.stdin is None:
            return
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        raw = frame.tobytes()
        in_buffer = False
        if self._codec != 'libx264' and self._can_fallback_cpu:
            if len(self._fallback_buffer) < 16:
                self._fallback_buffer.append(raw)
                in_buffer = True
            else:
                # Bộ mã hóa GPU đã chạy ổn định qua 16 khung đầu -> giải phóng RAM đệm
                self._fallback_buffer.clear()
                self._can_fallback_cpu = False
        try:
            if self._process.poll() is not None and self._codec != 'libx264' and self._can_fallback_cpu:
                self._fallback_to_cpu()
                self._can_fallback_cpu = False
                if not in_buffer and self._process and self._process.stdin and self._write_error is None:
                    self._process.stdin.write(raw)
                self._frames_written += 1
                return
            self._process.stdin.write(raw)
            self._frames_written += 1
        except (BrokenPipeError, OSError) as exc:
            if self._codec != 'libx264' and self._can_fallback_cpu:
                self._fallback_to_cpu()
                self._can_fallback_cpu = False
                if not in_buffer and self._process and self._process.stdin and self._write_error is None:
                    try:
                        self._process.stdin.write(raw)
                        self._frames_written += 1
                    except (BrokenPipeError, OSError) as exc2:
                        self._write_error = exc2
            else:
                self._write_error = exc
                try:
                    self._process.stdin.close()
                except Exception:
                    pass
                err_bytes = self._stop_and_get_stderr(self._process)
                err_txt = err_bytes.decode('utf-8', errors='ignore').strip()
                if err_txt:
                    print(f"[FFmpegVideoWriter] Lỗi ghi luồng ({self._codec}): {err_txt}")

    def release(self):
        """Đóng ống dẫn và chờ tiến trình mã hóa FFmpeg kết thúc."""
        if getattr(self, '_released', False):
            return
        self._released = True
        if self._process is None:
            self._fallback_buffer.clear()
            return
        try:
            if self._process.stdin:
                self._process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self._process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                try:
                    self._process.wait(timeout=5)
                except Exception:
                    pass
        stderr_msg = self._stop_and_get_stderr(self._process)
        if self._process.returncode != 0 and self._codec != 'libx264' and self._can_fallback_cpu and self._fallback_buffer:
            self._fallback_to_cpu()
            try:
                if self._process.stdin:
                    self._process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                self._process.wait(timeout=600)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    try:
                        self._process.wait(timeout=5)
                    except Exception:
                        pass
            stderr_msg = self._stop_and_get_stderr(self._process)
        if self._process.returncode != 0 and stderr_msg:
            print(f"[FFmpegVideoWriter] Lỗi mã hóa ({self._codec}): {stderr_msg.decode('utf-8', errors='ignore').strip()}")
        self._fallback_buffer.clear()
