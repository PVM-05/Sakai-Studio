import os
os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch
import pytest
from PySide6.QtWidgets import QApplication
from qfluentwidgets import Theme, qconfig, setTheme
from src.core.tools.theme_listener import SystemThemeListener


@pytest.mark.parametrize("mode", [Theme.LIGHT, Theme.AUTO])
def test_system_theme_change_preserves_mode(mode):
    app = QApplication.instance() or QApplication([])
    original = qconfig.themeMode.value
    listener = SystemThemeListener()
    changes = []
    listener.systemThemeChanged.connect(lambda: changes.append(qconfig.theme))
    try:
        setTheme(mode, save=False)
        qconfig.theme = Theme.LIGHT
        listener._applyThemeOnMainThread("Dark")
        listener._applyThemeOnMainThread("Dark")
        assert qconfig.themeMode.value == mode
        assert qconfig.theme == (Theme.DARK if mode == Theme.AUTO else Theme.LIGHT)
        assert changes == ([Theme.DARK] if mode == Theme.AUTO else [])
    finally:
        setTheme(original, save=False)
        qconfig.theme = original
