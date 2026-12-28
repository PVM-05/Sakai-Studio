# EN: Optional video effects: horizontal flip, speed change and cropping.
# VI: Hiệu ứng video tùy chọn: lật ngang, đổi tốc độ và cắt viền.
import os
import subprocess
from pathlib import Path
from src.core.tools.common_tools import get_readable_path

class MMOFXEngine:
    """
    Bộ xử lý hiệu ứng chuyển đổi tránh trùng khớp bản quyền video tự động.
    Sử dụng FFmpeg để can thiệp sâu vào cấu trúc video.
    """
    
    @staticmethod
    def apply_copyright_bypass(video_path: str, output_path: str, 
                               horizontal_flip: bool = False,
                               speed_multiplier: float = 1.0,
                               crop_percentage: int = 0,
                               pitch_shift: float = 1.0) -> bool:
        """
        Áp dụng các bộ lọc lách gậy bản quyền.
        - horizontal_flip: Lật ngang video
        - speed_multiplier: Đổi tốc độ (vd: 1.05)
        - crop_percentage: Zoom nhẹ cắt viền (vd: 2%)
        """
        video_path = get_readable_path(video_path)
        output_path = get_readable_path(output_path)

        # Kẹp an toàn tốc độ và cao độ để tránh chia cho 0 hoặc lặp vô hạn
        speed_multiplier = max(0.25, min(4.0, float(speed_multiplier or 1.0)))
        pitch_shift = max(0.5, min(2.0, float(pitch_shift or 1.0)))
        crop_percentage = max(0, min(40, int(crop_percentage or 0)))

        # Xây dựng chuỗi Video Filter (vf)
        vf_filters = []
        if horizontal_flip:
            vf_filters.append("hflip")

        if crop_percentage > 0:
            p = crop_percentage / 100.0
            vf_filters.append(f"crop=w=trunc(iw*(1-{2*p})/2)*2:h=trunc(ih*(1-{2*p})/2)*2")

        if abs(speed_multiplier - 1.0) > 1e-4:
            vf_filters.append(f"setpts={1/speed_multiplier:.4f}*PTS")

        # Xây dựng chuỗi Audio Filter (af)
        af_filters = []
        pitch_speed_compensation = 1.0
        if abs(pitch_shift - 1.0) > 1e-4:
            # Chuẩn hóa về 44100 Hz trước khi đổi cao độ để tránh sai tốc độ với nguồn 48000 Hz
            af_filters.append("aresample=44100")
            af_filters.append(f"asetrate=44100*{pitch_shift}")
            af_filters.append("aresample=44100")
            pitch_speed_compensation = 1.0 / pitch_shift

        total_audio_speed = speed_multiplier * pitch_speed_compensation
        if abs(total_audio_speed - 1.0) > 1e-4:
            while total_audio_speed < 0.5:
                af_filters.append("atempo=0.5")
                total_audio_speed /= 0.5
            while total_audio_speed > 2.0:
                af_filters.append("atempo=2.0")
                total_audio_speed /= 2.0
            if abs(total_audio_speed - 1.0) > 1e-4:
                af_filters.append(f"atempo={total_audio_speed:.4f}")

        from src.core.tools.ffmpeg_cli import FFmpegCLI
        ffmpeg_bin = FFmpegCLI.instance().ffmpeg_path
        cmd = [ffmpeg_bin, '-y', '-i', video_path]

        if vf_filters:
            cmd.extend(['-vf', ','.join(vf_filters)])

        if af_filters:
            cmd.extend(['-af', ','.join(af_filters)])

        cmd.extend(['-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-c:a', 'aac', '-b:a', '192k'])
        cmd.append(output_path)

        startupinfo = None
        creationflags = 0
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = 0x08000000  # CREATE_NO_WINDOW

        try:
            print(f"[MMO FX] Running command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                startupinfo=startupinfo,
                creationflags=creationflags,
            )
            if result.returncode != 0:
                print(f"[MMO FX] Error: {result.stderr}")
                return False
            return True
        except Exception as e:
            print(f"[MMO FX] Exception: {e}")
            return False
