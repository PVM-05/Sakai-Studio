import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def check_voice_separator():
    print("[1] Kiểm tra VoiceSeparator Backend...")
    try:
        from src.ai_engines.voice_separator import VoiceSeparator
        sep = VoiceSeparator("ffmpeg")
        print(" => VoiceSeparator (ffmpeg): Khởi tạo thành công")
    except Exception as e:
        print(f" => VoiceSeparator (ffmpeg): FAILED - {e}")

def check_subtitle_exporter():
    print("[2] Kiểm tra SubtitleExporter với styles mới...")
    try:
        from src.core.tools.subtitle_exporter import SubtitleExporter
        with TemporaryDirectory() as folder:
            output = Path(folder) / "test.ass"
            SubtitleExporter.export_ass(str(output), [{"start_frame":0, "end_frame":30, "text":"Hello"}], 30.0, "tiktok_yellow")
            content = output.read_text(encoding="utf-8")
        if "0000FFFF" in content:
            print(" => TikTok Yellow (Màu Hex 0000FFFF): Thành công")
        else:
            print(" => TikTok Yellow: LỖI không tìm thấy mã màu")
    except Exception as e:
        print(f" => SubtitleExporter: LỖI - {e}")

if __name__ == "__main__":
    check_voice_separator()
    check_subtitle_exporter()
