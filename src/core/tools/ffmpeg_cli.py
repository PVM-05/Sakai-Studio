# EN: Locates the FFmpeg and FFprobe programs.
# VI: Xác định vị trí chương trình FFmpeg và FFprobe.
import os
import shutil
import stat
import sys

import platform
from .common_tools import merge_big_file_if_not_exists
from src.core.config import BASE_DIR

class FFmpegCLI:
    
    """
    EN: Finds the FFmpeg programs.
    VI: Tìm các chương trình FFmpeg.
    """
    _instance = None
    
    @classmethod
    def instance(cls):
        """
        EN: Return the single shared instance (Singleton pattern).
        VI: Trả về đối tượng dùng chung duy nhất (mẫu Singleton).
        """
        if cls._instance is None:
            cls._instance = FFmpegCLI()
        return cls._instance
    
    def __init__(self):
        ffmpeg_exe = self.ffmpeg_path
        if os.path.exists(ffmpeg_exe):
            try:
                os.chmod(ffmpeg_exe, stat.S_IRWXU + stat.S_IRWXG + stat.S_IRWXO)
            except Exception:
                pass
        
    @property
    def ffmpeg_path(self):
        system = platform.system()
        if system == "Windows":
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg', 'win_x64')
            ffmpeg_exe = 'ffmpeg.exe'
        elif system == "Linux":
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg',  'linux_x64')
            ffmpeg_exe = 'ffmpeg'
        else:
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg', 'macos')
            ffmpeg_exe = 'ffmpeg'
            
        if os.path.exists(ffmpeg_dir):
            try:
                merge_big_file_if_not_exists(ffmpeg_dir, ffmpeg_exe)
                candidate = os.path.join(ffmpeg_dir, ffmpeg_exe)
                if os.path.exists(candidate):
                    return candidate
            except Exception:
                pass

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        extra_dirs = [
            os.path.join(repo_root, "backend", "ffmpeg", os.path.basename(ffmpeg_dir)),
            os.path.join(repo_root, "backend", "ffmpeg"),
        ]
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            extra_dirs.extend([
                os.path.join(meipass, "backend", "ffmpeg", os.path.basename(ffmpeg_dir)),
                os.path.join(meipass, "ffmpeg", os.path.basename(ffmpeg_dir)),
            ])
        for d in extra_dirs:
            cand = os.path.join(d, ffmpeg_exe)
            if os.path.isfile(cand):
                return cand

        which_ffmpeg = shutil.which("ffmpeg")
        if which_ffmpeg:
            return which_ffmpeg

        try:
            import imageio_ffmpeg
            exe_path = imageio_ffmpeg.get_ffmpeg_exe()
            if exe_path and os.path.exists(exe_path):
                return exe_path
        except Exception:
            pass
        
        return "ffmpeg"

    @property
    def ffprobe_path(self):
        system = platform.system()
        if system == "Windows":
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg', 'win_x64')
            ffprobe_exe = 'ffprobe.exe'
        elif system == "Linux":
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg', 'linux_x64')
            ffprobe_exe = 'ffprobe'
        else:
            ffmpeg_dir = os.path.join(BASE_DIR, 'ffmpeg', 'macos')
            ffprobe_exe = 'ffprobe'

        if os.path.exists(ffmpeg_dir):
            candidate = os.path.join(ffmpeg_dir, ffprobe_exe)
            if os.path.exists(candidate):
                return candidate

        which_ffprobe = shutil.which("ffprobe")
        if which_ffprobe:
            return which_ffprobe

        return None