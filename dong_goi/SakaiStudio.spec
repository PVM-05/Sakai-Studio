# -*- mode: python ; coding: utf-8 -*-
# Chạy từ thư mục gốc: pyinstaller dong_goi/SakaiStudio.spec --noconfirm
import os

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = os.path.dirname(SPECPATH)


def root(*parts):
    return os.path.join(ROOT, *parts)


# Không kèm trọng số AI và thư mục config. Ứng dụng tự tải trọng số, còn config chứa khóa riêng của máy dựng.
datas = [
    (root('src', 'desktop', 'ui', 'qml'), 'src/desktop/ui/qml'),
    (root('src', 'core', 'interface'), 'src/core/interface'),
    (root('src', 'desktop', 'ui', 'icon'), 'src/desktop/ui/icon'),
    (root('design', 'vsr.ico'), 'design'),
    (root('LICENSE'), '.'),
]
binaries = []
hiddenimports = ['src.desktop.main', 'src.core.dynamic_text_auto', 'PySide6.QtMultimedia',
                 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets']
for name in ('rapidocr', 'rapidocr_onnxruntime', 'qfluentwidgets', 'sam2', 'llama_cpp', 'imageio_ffmpeg', 'kernels'):
    d, b, h = collect_all(name)
    datas += d
    binaries += b
    hiddenimports += h
for name in ('imageio_ffmpeg', 'transformers', 'huggingface_hub', 'onnxruntime-gpu', 'opencv-python'):
    datas += copy_metadata(name)

a = Analysis(
    [root('dong_goi', 'khoi_dong.py')],
    # Mã gọi thẳng gói omnivoice đi kèm nên cần thêm thư mục chứa nó.
    pathex=[ROOT, root('src', 'ai_engines')],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=['tkinter', 'matplotlib.tests', 'pytest', 'tensorboard', 'gradio', 'paddle', 'paddleocr', 'paddlex'],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SakaiStudio',
    upx=False,
    console=False,
    icon=root('design', 'vsr.ico'),
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name='SakaiStudio')
