# EN: Follows the light or dark theme of Windows.
# VI: Theo dõi giao diện sáng hoặc tối của Windows.
"""Đồng bộ giao diện bằng tín hiệu Qt, không giữ luồng nền sau khi đóng cửa sổ."""
from PySide6 import QtCore, QtGui
from qfluentwidgets import setTheme, qconfig, Theme


class SystemThemeListener(QtCore.QObject):
    systemThemeChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._connection = None

    def start(self):
        if self._connection is None:
            hints = QtGui.QGuiApplication.styleHints()
            self._connection = hints.colorSchemeChanged.connect(self._onColorSchemeChanged)

    def stop(self):
        if self._connection is not None:
            self.disconnect(self._connection)
            self._connection = None

    @QtCore.Slot(QtCore.Qt.ColorScheme)
    def _onColorSchemeChanged(self, scheme):
        if scheme in (QtCore.Qt.ColorScheme.Dark, QtCore.Qt.ColorScheme.Light):
            self._applyThemeOnMainThread(scheme.name)

    @QtCore.Slot(str)
    def _applyThemeOnMainThread(self, theme_str: str):
        if qconfig.themeMode.value != Theme.AUTO:
            return
        theme = Theme.DARK if theme_str.lower() == "dark" else Theme.LIGHT
        if theme == qconfig.theme:
            return
        qconfig.theme = theme
        qconfig._cfg.themeChanged.emit(Theme.AUTO)
        setTheme(Theme.AUTO, save=False)
        self.systemThemeChanged.emit()
