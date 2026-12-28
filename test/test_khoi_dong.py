"""Ứng dụng phải mở được và không nạp mô hình AI khi chưa cần."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code, timeout=60):
    env = {**os.environ, "SAKAI_TESTING": "1", "QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, timeout=timeout,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


def test_nap_qml_khong_treo_khi_da_cai_ban_dich():
    """Bộ dịch viết bằng Python làm luồng nạp QML và luồng chính chờ nhau mãi."""
    out = _run("""
import os
from PySide6.QtWidgets import QApplication
from src.desktop.ui.component.design import install_vietnamese
from src.desktop.ui.component.quick import QuickSurface
app = QApplication([])
install_vietnamese()
QuickSurface("player/Transport.qml", None)
print("DA NAP", flush=True)
os._exit(0)
""", timeout=30)
    assert "DA NAP" in out


def test_ban_dich_giu_du_chu_cua_thu_vien():
    out = _run("""
import os
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication
from qfluentwidgets import SwitchButton
from src.desktop.ui.component.design import install_vietnamese
app = QApplication([])
install_vietnamese()
expected = {
    "SwitchButton": {"On": "Bật", "Off": "Tắt"},
    "SwitchSettingCard": {"On": "Bật", "Off": "Tắt"},
    "MessageBoxBase": {"OK": "Đồng ý", "Cancel": "Hủy"},
    "Ui_MessageBox": {"OK": "Đồng ý", "Cancel": "Hủy"},
    "QPlatformTheme": {"Cancel": "Hủy"},
    "EditMenu": {"Cut": "Cắt", "Copy": "Sao chép", "Paste": "Dán", "Select all": "Chọn tất cả"},
    "NavigationPanel": {"Back": "Quay lại", "Open Navigation": "Mở thanh bên"},
}
for context, words in expected.items():
    for source, text in words.items():
        assert QCoreApplication.translate(context, source) == text, (context, source)
assert SwitchButton().text == "Tắt"
assert QCoreApplication.translate("X", "Unknown") == "Unknown"
print("DU CHU", flush=True)
os._exit(0)
""")
    assert "DU CHU" in out


def test_mo_ung_dung_khong_nap_mo_hinh_giong_noi():
    out = _run("""
import sys, os
import src.ai_engines.tts_engine as tts
heavy = [name for name in ("transformers", "torchaudio", "omnivoice.models.omnivoice") if name in sys.modules]
assert not heavy, heavy
assert tts.TTSEngine().build_generation_config().num_step > 0
assert tts.VoiceClonePrompt.__name__ == "VoiceClonePrompt"
print("NHE", flush=True)
os._exit(0)
""", timeout=120)
    assert "NHE" in out
