# -*- coding: utf-8 -*-
# EN: Entry point of the desktop application. It builds the main window, the toolbar and all
# pages, and passes files from one tool to the next.
# VI: Điểm khởi đầu của ứng dụng máy tính. Tệp này dựng cửa sổ chính, thanh công cụ, các trang
# và chuyển tệp từ công cụ này sang công cụ khác.
"""
EN: Main window of the application.
VI: Cửa sổ chính của ứng dụng.
"""
import sys
import os

if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='.*onnxruntime.*')
warnings.filterwarnings('ignore', message='.*Unsupported Windows version.*')
import cv2
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'hwaccel;auto'
import multiprocessing
from PySide6.QtCore import Qt
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtWidgets import QApplication
from qfluentwidgets import (Action, CheckableMenu, FluentIcon, FluentTitleBar, InfoBar,
                            MenuIndicatorType, RoundMenu, Theme, TransparentDropDownPushButton, TransparentToolButton,
                            TransparentTogglePushButton, qconfig, setCustomStyleSheet, setTheme, setThemeColor)
from qfluentwidgets.window.fluent_window import FluentWindowBase

from src.core.config import config, tr, PROJECT_ROOT, VERSION
from src.core.tools.theme_listener import SystemThemeListener
from src.core.tools.process_manager import ProcessManager
from src.desktop.ui.auto_pipeline_interface import AutoPipelineInterface
from src.desktop.ui.advanced_setting_interface import AdvancedSettingInterface
from src.desktop.ui.tools_interface import TOOLS, ToolsInterface
from src.desktop.ui.component.command_palette import CommandPalette
from src.desktop.ui.component.quick import QuickSurface
from src.desktop.ui.component.design import ACCENT, CHROME, DIVIDER, WORKSPACE, install_vietnamese
from src.desktop.ui.mmo_setting_interface import MMOSettingInterface
from src.desktop.ui.omnivoice_interface import OmniVoiceInterface


# EN: The main window. It holds one instance of each page, so switching pages keeps the user's
# work.
# VI: Cửa sổ chính. Mỗi trang chỉ có một đối tượng được giữ lại, nên chuyển trang không mất dữ
# liệu đang làm.
class SubtitleExtractorGUI(FluentWindowBase):
    def __init__(self):
        install_vietnamese()  # Trước khi tạo thành phần để chữ có sẵn cũng là tiếng Việt
        super().__init__()
        self.setTitleBar(FluentTitleBar(self))
        self.hBoxLayout.setContentsMargins(0, self.titleBar.height(), 0, 0)
        self.hBoxLayout.addWidget(self.stackedWidget)
        self.titleBar.hBoxLayout.setContentsMargins(14, 0, 0, 0)
        self.setMicaEffectEnabled(False)
        setTheme(qconfig.themeMode.value)
        setThemeColor(ACCENT)
        self.setCustomBackgroundColor(*CHROME)
        self.stackedWidget.setObjectName("studioWorkspace")
        stack_rules = (f"#studioWorkspace {{ background: {fill}; border-top: 1px solid {line}; }}"
                       for fill, line in zip(WORKSPACE, DIVIDER))
        setCustomStyleSheet(self.stackedWidget, *stack_rules)

        # Khởi tạo hệ thống theme listener để đồng bộ nếu cần
        self.themeListener = SystemThemeListener(self)
        self.themeListener.start()
 
        self.setWindowIcon(QtGui.QIcon(os.path.join(PROJECT_ROOT, "design", "vsr.ico")))
        self.setWindowTitle("Sakai Studio v" + VERSION)
        self.titleBar.titleLabel.setText("Sakai Studio")
        self.titleBar.titleLabel.setToolTip(self.windowTitle())
        
        # Đặt kích thước tối thiểu an toàn hợp lệ
        self.setMinimumSize(960, 600)
        
        # Đảm bảo TitleBar hiển thị chuẩn, nằm trên cùng và di chuyển được cửa sổ
        if hasattr(self, 'titleBar'):
            self.titleBar.raise_()
            self.titleBar.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)

        self._create_layout()
        self._add_settings_menu()
        self._connectSignalToSlot()
        self._lazy_check_update()
        
        # Tự động mở toàn màn hình
        self.showMaximized()

    def _add_settings_menu(self):
        button = TransparentDropDownPushButton("Cài đặt", self.titleBar)
        menu = RoundMenu(parent=button)
        self.advanced_settings_action = Action(FluentIcon.SETTING, tr['Setting']['AdvancedSetting'], menu)
        self.advanced_settings_action.triggered.connect(lambda: self.switchTo(self.advancedSettingInterface))
        menu.addAction(self.advanced_settings_action)
        mmo_action = Action(FluentIcon.MARKET, "Cấu hình MMO", menu)
        mmo_action.triggered.connect(lambda: self.switchTo(self.mmoSettingInterface))
        menu.addAction(mmo_action)
        menu.addSeparator()
        appearance = CheckableMenu("Giao diện", menu, MenuIndicatorType.RADIO)
        group = QtGui.QActionGroup(appearance)
        self.theme_actions = {}
        for mode, text in ((Theme.DARK, "Tối"), (Theme.LIGHT, "Sáng"), (Theme.AUTO, "Theo hệ thống")):
            action = Action(text, appearance, checkable=True)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, mode=mode: setTheme(mode, save=True))
            appearance.addAction(action)
            self.theme_actions[mode] = action
        self._sync_appearance(qconfig.themeMode.value)
        qconfig.themeChanged.connect(self._sync_appearance)
        menu.addMenu(appearance)
        button.setMenu(menu)
        layout = self.titleBar.hBoxLayout
        self.command_button = TransparentToolButton(FluentIcon.SEARCH, self.titleBar)
        self.command_button.setAccessibleName("Tìm lệnh")
        self.command_button.setToolTip("Tìm lệnh (Ctrl+K)")
        self.command_button.setFixedSize(30, 30)
        self.command_button.clicked.connect(self._open_commands)
        shortcut = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+K"), self)
        shortcut.activated.connect(self._open_commands)
        layout.insertWidget(layout.count() - 1, self.command_button, 0, Qt.AlignVCenter)
        layout.insertWidget(layout.count() - 1, button, 0, Qt.AlignVCenter)

    def _open_commands(self):
        commands = []
        def add(button, label=None, tags=""):
            if button.isEnabled() and button.isVisible():
                commands.append((label or button.text(), tags, button.click))

        home, sub = self.homeInterface, self.translationInterface
        auto, voice = self.autoPipelineInterface, self.omnivoiceInterface
        for player in self._players():
            if player.video_slider.isEnabled() and player.transport.isVisible() and player.transport.scene.property("canSeek"):
                commands.append(("Đi đến khung hình    Ctrl+G", "tua frame", player.go_to_frame))
        if home.isVisible() and home.file_button.isEnabled():
            commands.append(("Thêm video hoặc ảnh    Ctrl+O", "nhap tep", home.file_button.click))
        add(home.btn_preview_focus, home.btn_preview_focus.toolTip(), "toan man hinh")
        add(home.timeline.zoom_in, "Phóng to timeline", "thuoc thoi gian")
        add(home.timeline.zoom_fit, "Hiện toàn bộ clip", "timeline")
        if home.isVisible():
            self._sync_source_actions()
            for action in (self.send_extract, self.send_auto):
                if action.isEnabled():
                    commands.append((action.text(), "nguon", action.click))
        add(self.extractorInterface.btn_open, "Chọn video để trích phụ đề    Ctrl+O")
        add(self.extractorInterface.btn_jump_translate, "Dịch SRT vừa trích xuất")
        add(self.ytdlpInterface.paste_btn, "Dán liên kết video", "url")
        add(sub.file_button, "Mở phụ đề    Ctrl+O", "srt ass vtt")
        add(sub.restore_draft)
        add(sub.review_btn, "Câu cần xem lại tiếp theo    F4")
        add(sub.export_srt_button, "Lưu bản dịch    Ctrl+S", "xuat srt")
        if sub.isVisible() and sub.subtitle_blocks:
            commands.append(("Tìm trong phụ đề    Ctrl+F", "cau dich", sub._focus_search))
            if sub.send_to_tts_button.isEnabled():
                commands.append(("Chuyển bản dịch sang lồng tiếng", "giong doc", sub.send_to_tts_button.click))
        add(voice.btn_load_srt, "Nạp phụ đề lồng tiếng    Ctrl+O")
        add(voice.btn_load_video, "Chọn video nguồn lồng tiếng")
        add(auto.btn_select_video, "Chọn video xử lý tự động    Ctrl+O")
        add(auto.btn_view_queue, "Xem hàng đợi tự động")
        add(auto.btn_side)
        if self.back_shortcut.isEnabled():
            commands.append(("Quay lại công cụ trước    Alt+←", "", self._return_to_workspace))
        for index, (key, (label, name, callback)) in enumerate(self.workspace_routes.items(), 1):
            if self.workspace_bar.scene.property("activeRoute") != key:
                commands.append((f"{name}    Ctrl+{index}", label, callback))
        for name, page in (("Cài đặt nâng cao", self.advancedSettingInterface),
                           ("Cấu hình MMO", self.mmoSettingInterface)):
            if not page.isVisible():
                commands.append((name, "thiet lap", lambda target=page: self.switchTo(target)))
        for mode, action in self.theme_actions.items():
            if not action.isChecked():
                commands.append(("Giao diện " + action.text().lower(), "theme", action.trigger))
        self.command_palette = CommandPalette(self, commands)
        self.command_palette.open()

    def _sync_appearance(self, mode):
        self.theme_actions[mode].setChecked(True)

    def _lazy_check_update(self):
        """Trì hoãn kiểm tra cập nhật phiên bản mới."""
        if os.environ.get("SAKAI_TESTING") == "1" or not config.checkUpdateOnStartup.value:
            return
        self.check_update_timer = QtCore.QTimer(self)
        self.check_update_timer.setSingleShot(True)
        self.check_update_timer.timeout.connect(lambda: self.advancedSettingInterface.check_update(ignore=True))
        self.check_update_timer.start(2000)

    def _connectSignalToSlot(self):
        config.appRestartSig.connect(self._showRestartTooltip)
        config.interface.valueChanged.connect(self.change_language)

    def change_language(self, language):
        """Thay đổi ngôn ngữ nóng tức thì không cần khởi động lại ứng dụng"""
        try:
            # 1. Nạp lại file dịch thuật tương ứng từ src/core/interface/
            core_translation = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'core',
                'interface',
                f"{language}.ini"
            )
            if os.path.exists(core_translation):
                tr.read(core_translation, encoding='utf-8-sig')
            else:
                fallback = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend', 'interface', f"{language}.ini")
                if os.path.exists(fallback):
                    tr.read(fallback, encoding='utf-8-sig')
            
            # Cập nhật tên hành động trong menu cài đặt.
            self.advanced_settings_action.setText(tr['Setting']['AdvancedSetting'])
            
            # 4. Gọi cập nhật giao diện nóng cho toàn bộ các thẻ thành phần
            for sub_view in [
                getattr(self, "autoPipelineInterface", None),
                getattr(self, "toolsInterface", None),
                getattr(self, "homeInterface", None),
                getattr(self, "extractorInterface", None),
                getattr(self, "translationInterface", None),
                getattr(self, "ytdlpInterface", None),
                getattr(self, "omnivoiceInterface", None),
                getattr(self, "mmoSettingInterface", None),
                getattr(self, "advancedSettingInterface", None),
            ]:
                if sub_view is not None and hasattr(sub_view, "retranslateUi"):
                    try:
                        sub_view.retranslateUi()
                    except Exception:
                        pass
            
            # 5. Hiển thị thông báo góc màn hình đổi thành công
            InfoBar.success(
                title=tr['SubtitleExtractorGUI']['Title'],
                content="Thay đổi ngôn ngữ thành công!",
                duration=3000,
                parent=self
            )
        except Exception as e:
            print(f"Lỗi khi chuyển đổi ngôn ngữ nóng: {str(e)}")

    def _showRestartTooltip(self):
        """ show restart tooltip """
        InfoBar.success(
            'Cập nhật thành công',
            'Cấu hình sẽ có hiệu lực sau khi khởi động lại',
            duration=5000,
            parent=self
        )

    def _create_layout(self):
        # 1. Tab Trang Chủ - Luồng Tự Động Tất-Cả-Trong-Một (MMO Auto-Pipeline)
        self.autoPipelineInterface = AutoPipelineInterface(self)
        self.autoPipelineInterface.setObjectName("AutoPipelineInterface")
        
        # 2. Tab Công Cụ Chuyên Sâu (Hub gộp 4 sub-tools: Tải video, Trích xuất, Dịch sub, Xóa sub)
        self.toolsInterface = ToolsInterface(self)
        self.toolsInterface.setObjectName("ToolsInterface")
        
        # Shortcuts / Properties tương thích ngược
        self.homeInterface = self.toolsInterface.homeInterface
        self.extractorInterface = self.toolsInterface.extractorInterface
        self.translationInterface = self.toolsInterface.translationInterface
        self.ytdlpInterface = self.toolsInterface.ytdlpInterface

        # 3. Tab Lồng Tiếng Trí Tuệ Nhân Tạo (OmniVoice)
        self.omnivoiceInterface = OmniVoiceInterface(self)
        self.omnivoiceInterface.setObjectName("OmniVoiceInterface")

        # 4. Tab Cấu Hình Nâng Cao (Hệ thống)
        self.advancedSettingInterface = AdvancedSettingInterface(self)
        self.advancedSettingInterface.setObjectName("AdvancedSettingInterface")
        
        # 5. Tab Cấu Hình MMO
        self.mmoSettingInterface = MMOSettingInterface(self)
        self.mmoSettingInterface.setObjectName("MMOSettingInterface")
        
        for page in (self.toolsInterface, self.omnivoiceInterface, self.autoPipelineInterface,
                     self.mmoSettingInterface, self.advancedSettingInterface):
            self.stackedWidget.addWidget(page)
        self._add_workspace_toolbar()
        self._connect_workspace_actions()
        self.toolsInterface.toolChanged.connect(self._sync_navigation)
        self.stackedWidget.currentChanged.connect(self._sync_navigation)
        self.open_tool(3)
        self._sync_navigation()

    def _players(self):
        return (self.homeInterface.video_display_component, self.extractorInterface.video_display_component,
                self.autoPipelineInterface.video_display)

    def _go_to_frame(self):
        for player in self._players():
            if player.isVisible() and player.video_slider.isEnabled():
                player.go_to_frame()
                break

    def _connect_workspace_actions(self):
        self._last_workspace = "HomeSubInterface"
        go = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+G"), self)
        go.activated.connect(self._go_to_frame)
        for header in (self.advancedSettingInterface.header, self.mmoSettingInterface.title):
            back = TransparentTogglePushButton(FluentIcon.LEFT_ARROW, "Quay lại", header)
            back.setCheckable(False)
            back.setToolTip("Quay lại công cụ vừa dùng (Alt+←)")
            back.clicked.connect(self._return_to_workspace)
            header.add(back)
        self.back_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Alt+Left"), self)
        self.back_shortcut.activated.connect(self._return_to_workspace)

        for page, button in ((self.extractorInterface, self.extractorInterface.btn_open),
                             (self.translationInterface, self.translationInterface.file_button),
                             (self.autoPipelineInterface, self.autoPipelineInterface.btn_select_video),
                             (self.omnivoiceInterface, self.omnivoiceInterface.btn_load_srt)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Open, page)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)
            button.setToolTip(f"{button.toolTip() or button.text()} (Ctrl+O)")

        home = self.homeInterface
        self.send_extract = QtWidgets.QPushButton("Trích phụ đề từ video này", home)
        self.send_auto = QtWidgets.QPushButton("Thêm video vào hàng đợi Tự động", home)
        for action in (self.send_extract, self.send_auto):
            action.setProperty("hideWhenUnavailable", True)
        self.send_extract.clicked.connect(lambda: self._send_source(False))
        self.send_auto.clicked.connect(lambda: self._send_source(True))
        home.more_button.set_sources((self.send_extract, self.send_auto, *home.more_button.sources))
        shortcuts = QtWidgets.QHBoxLayout()
        shortcuts.setSpacing(4)
        for icon, label, callback in (
            (FluentIcon.DOWNLOAD, "Tải video", lambda: self.open_tool(0)),
            (FluentIcon.MICROPHONE, "Lồng tiếng", lambda: self.switchTo(self.omnivoiceInterface)),
            (FluentIcon.PLAY, "Tự động", lambda: self.switchTo(self.autoPipelineInterface)),
        ):
            button = TransparentTogglePushButton(icon, label, home.media_panel)
            button.setCheckable(False)
            button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            button.clicked.connect(lambda checked=False, fn=callback: fn())
            shortcuts.addWidget(button, 1)
        home.media_panel.layout().addLayout(shortcuts)
        home.video_display_component.ab_state_changed.connect(self._sync_source_actions)

    def _return_to_workspace(self):
        route = self.workspace_bar.scene.property("activeRoute")
        self._activate_workspace("HomeSubInterface" if route in self.workspace_routes else self._last_workspace)

    def _sync_source_actions(self):
        home = self.homeInterface
        path = home.current_video_path
        ready = bool(path and home.video_slider.maximum() > 1 and home.video_slider.isEnabled())
        self.send_extract.setEnabled(ready and self.extractorInterface.btn_open.isEnabled())
        self.send_auto.setEnabled(ready and self.autoPipelineInterface.btn_select_video.isEnabled())

    def _send_source(self, automatic):
        path = self.homeInterface.current_video_path
        self._sync_source_actions()
        action = self.send_auto if automatic else self.send_extract
        if not action.isEnabled() or not path or not os.path.isfile(path):
            InfoBar.warning("Chưa thể chuyển video", "Kiểm tra tệp nguồn và tác vụ đang chạy.", parent=self)
            return
        if automatic:
            page = self.autoPipelineInterface
            page.append_videos([path])
            self.switchTo(page)
        else:
            page = self.extractorInterface
            index = page.task_list_component.find_task_index_by_path(path)
            if index < 0:
                page._add_videos([path])
            elif page.video_path != path:
                page.task_list_component.select_task(index)
            self.open_tool(1)

    def _add_workspace_toolbar(self):
        toolbar = self.workspace_bar = QuickSurface("WorkspaceBar.qml", self.titleBar)
        toolbar.setAccessibleName("Công cụ dựng video")
        toolbar.setFocusPolicy(Qt.StrongFocus)
        self.workspace_routes = {}
        self.tool_button = TransparentDropDownPushButton("Công cụ", self.titleBar)
        menu = self.tool_menu = RoundMenu(parent=self.tool_button)
        self.tool_button.setMenu(menu)
        self.tool_actions = {}
        workspace = self.toolsInterface.removal
        self.scan_timeline_action = Action(FluentIcon.SEARCH, "Quét phụ đề trên video", menu)
        self.scan_timeline_action.triggered.connect(self._scan_timeline_text)
        menu.addAction(self.scan_timeline_action)
        routes = []
        for index, label in ((3, "Dựng video"), (0, "Tải video"), (1, "Trích xuất"), (2, "Dịch phụ đề")):
            key, name, icon = TOOLS[index]
            routes.append((key, label, name, icon, lambda i=index: self.open_tool(i)))
        routes.extend((
            (self.omnivoiceInterface.objectName(), "Lồng tiếng", "Lồng tiếng", FluentIcon.MICROPHONE,
             lambda: self.switchTo(self.omnivoiceInterface)),
            (self.autoPipelineInterface.objectName(), "Tự động", "Xử lý tự động", FluentIcon.PLAY,
             lambda: self.switchTo(self.autoPipelineInterface)),
        ))
        for number, (key, label, name, icon, open_page) in enumerate(routes, 1):
            self.workspace_routes[key] = (label, name, open_page)
            if number > 1:
                action = Action(icon, name, menu)
                action.setShortcut(QtGui.QKeySequence(f"Ctrl+{number}"))
                action.triggered.connect(lambda checked=False, fn=open_page: fn())
                self.tool_actions[key] = action
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{number}"), self)
            shortcut.activated.connect(open_page)
        self.editor_actions = []
        for icon, name, button in (
            (FluentIcon.FONT, "Chỉnh văn bản trên video", workspace.type_button),
            (FluentIcon.MICROPHONE, "Tách thoại và nền trên timeline", workspace.project.separate),
            (FluentIcon.DOCUMENT, "Xuất phụ đề từ timeline", workspace.project.srt),
            (FluentIcon.FOLDER, "Mở dự án Sakai", workspace.project.open),
        ):
            action = Action(icon, name, menu)
            action.triggered.connect(lambda _checked=False, target=button: target.click())
            menu.addAction(action)
            self.editor_actions.append((action,button))
        self.import_srt_action = Action(FluentIcon.DOCUMENT, "Nhập SRT vào timeline", menu)
        self.import_srt_action.triggered.connect(self._import_timeline_srt)
        menu.addAction(self.import_srt_action)
        advanced = RoundMenu("Tác vụ chuyên sâu", menu)
        advanced.addActions(list(self.tool_actions.values()))
        menu.addSeparator()
        menu.addMenu(advanced)
        self.tool_button.pressed.connect(self._sync_editor_menu)
        menu.aboutToShow.connect(self._sync_editor_menu)
        toolbar.scene.activate.connect(self._activate_workspace)
        toolbar.scene.implicitWidthChanged.connect(self._size_workspace_bar)
        title_layout = self.titleBar.hBoxLayout
        title_layout.insertSpacing(2, 18)
        title_layout.insertWidget(3, toolbar, 0, Qt.AlignVCenter)
        title_layout.insertWidget(4, self.tool_button, 0, Qt.AlignVCenter)
        self._fit_workspace_toolbar()

    def _sync_editor_menu(self):
        editing = self.workspace_bar.scene.property("editing")
        for action,button in self.editor_actions:
            action.setEnabled(editing and button.isEnabled() and button.isVisible())
        home = self.homeInterface
        ready = bool(editing and home.current_video_path and home.video_slider.maximum() > 1
                     and home.video_slider.isEnabled())
        self.import_srt_action.setEnabled(ready)
        self.scan_timeline_action.setEnabled(ready)

    def _scan_timeline_text(self):
        workspace = self.toolsInterface.removal
        if not workspace.text_goal:
            from src.desktop.ui.removal_workspace import ERASE
            workspace.goal.setCurrentIndex(ERASE)
        workspace.editor.scan_btn.click()

    def _import_timeline_srt(self):
        workspace = self.toolsInterface.removal
        if not workspace.text_goal:
            from src.desktop.ui.removal_workspace import ERASE
            workspace.goal.setCurrentIndex(ERASE)
        workspace.project.import_text()

    def _activate_workspace(self, key):
        self.workspace_routes[key][2]()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "workspace_bar"):
            self._fit_workspace_toolbar()

    def _size_workspace_bar(self):
        scene = self.workspace_bar.scene
        self.workspace_bar.setFixedSize(round(scene.implicitWidth()), round(scene.implicitHeight()))

    def _fit_workspace_toolbar(self):
        self._size_workspace_bar()

    def open_tool(self, index):
        """Mở công cụ và giữ nguyên dữ liệu của các trang còn lại."""
        self.toolsInterface.switch_to_sub_tab(index)
        self.switchTo(self.toolsInterface)

    def _sync_navigation(self, *_):
        """Đồng bộ thanh công cụ khi chuyển trang hoặc nhận tệp từ công cụ khác."""
        current = self.stackedWidget.currentWidget()
        route = current.current_tool() if current is self.toolsInterface else current.objectName()
        self.workspace_bar.scene.setProperty("activeRoute", route)
        self.tool_button.setText(self.workspace_routes[route][0] if route in self.tool_actions else "Công cụ")
        self.back_shortcut.setEnabled(route != "HomeSubInterface")
        if route in self.workspace_routes:
            self._last_workspace = route
        self._sync_source_actions()
        for key, player in (("HomeSubInterface", self.homeInterface.video_display_component),
                            ("ExtractorSubInterface", self.extractorInterface.video_display_component),
                            ("AutoPipelineInterface", self.autoPipelineInterface.video_display)):
            if key != route and player.playback_timer.isActive():
                player.toggle_play_pause()

    def open_video_in_remover(self, filepath):
        """Chuyển sang Tab Công Cụ -> Sub-tab Xóa Phụ Đề và mở video đã tải"""
        self.switchTo(self.toolsInterface)
        self.toolsInterface.open_video_in_remover(filepath)

    # EN: Hands the subtitles and the video over to the dubbing page.
    # VI: Bàn giao phụ đề và video sang trang Lồng tiếng.
    def open_in_omnivoice(self, srt_path=None, video_path=None, blocks=None):
        """Chuyển sang Tab Lồng Tiếng và nạp thẳng dữ liệu phụ đề / video"""
        if not self.omnivoiceInterface.btn_load_srt.isEnabled():
            InfoBar.warning("Đang lồng tiếng", "Chờ tác vụ hiện tại kết thúc trước khi chuyển phụ đề.", parent=self)
            return
        self.switchTo(self.omnivoiceInterface)
        self.omnivoiceInterface.load_subtitle_and_video(srt_path=srt_path, video_path=video_path, blocks=blocks)

    # EN: Saves the window position and stops background work before the application exits.
    # VI: Lưu vị trí cửa sổ và dừng các việc chạy nền trước khi thoát ứng dụng.
    def closeEvent(self, event):
        """Lưu vị trí cửa sổ và giải phóng tài nguyên luồng nền an toàn khi đóng ứng dụng"""
        if not self.translationInterface.confirm_leave():
            event.ignore()
            return
        self.themeListener.stop()
        if hasattr(self, "check_update_timer"):
            self.check_update_timer.stop()
        self.save_window_position()
        ProcessManager.instance().terminate_all()
        if hasattr(self, "omnivoiceInterface") and self.omnivoiceInterface is not None:
            try:
                self.omnivoiceInterface.closeEvent(event)
            except Exception:
                pass
        if hasattr(self, "toolsInterface") and self.toolsInterface is not None:
            try:
                self.toolsInterface.closeEvent(event)
            except Exception:
                pass
        for thread in self.findChildren(QtCore.QThread):
            if thread.isRunning():
                for stop_method in ("stop", "cancel", "request_cancel"):
                    if hasattr(thread, stop_method):
                        try:
                            getattr(thread, stop_method)()
                        except Exception:
                            pass
                thread.requestInterruption()
                thread.quit()
                thread.wait(3500)
        super().closeEvent(event)

    def _onThemeChangedFinished(self):
        super()._onThemeChangedFinished()

    def save_window_position(self):
        """Lưu vị trí cửa sổ an toàn (tránh tọa độ âm khi Maximize)"""
        try:
            if self.isMaximized():
                rect = self.normalGeometry()
            else:
                rect = self.geometry()
            config.set(config.windowX, max(0, rect.x()))
            config.set(config.windowY, max(0, rect.y()))
            config.set(config.windowW, max(800, rect.width()))
            config.set(config.windowH, max(600, rect.height()))
        except Exception:
            pass

    def load_window_position(self):
        """Luôn luôn mở rộng toàn màn hình mỗi khi mở ứng dụng"""
        try:
            self.showMaximized()
        except Exception as e:
            print(f"Lỗi mở toàn màn hình: {e}")
            self.showMaximized()

    def center_window(self):
        """Đặt cửa sổ nằm đúng chính giữa màn hình làm việc"""
        screen_rect = QtWidgets.QApplication.primaryScreen().availableGeometry()
        w = min(1280, screen_rect.width() - 40)
        h = min(800, screen_rect.height() - 40)
        self.resize(w, h)
        x = screen_rect.left() + (screen_rect.width() - w) // 2
        y = screen_rect.top() + (screen_rect.height() - h) // 2
        self.move(x, y)

    def keyPressEvent(self, event):
        """Chuyển tiếp sự kiện bàn phím theo hành vi chuẩn của hệ điều hành."""
        super().keyPressEvent(event)


# Định danh tương thích cho các mô-đun và kiểm thử gọi MainWindow
MainWindow = SubtitleExtractorGUI


if __name__ == '__main__':
    multiprocessing.freeze_support()
    multiprocessing.set_start_method("spawn")
    try:
        from src.core.crash_reporter import install as install_crash_reporter
        install_crash_reporter()
    except Exception:
        pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    
    # Đặt font hệ thống mặc định hợp lệ và bộ lọc thông báo để triệt tiêu cảnh báo QFont::setPointSize: Point size <= 0 (-1)
    def _qt_message_handler(mode, context, message):
        if "QFont::setPointSize" in message and "-1" in message:
            return
        if message.strip():
            sys.stderr.write(f"{message}\n")

    QtCore.qInstallMessageHandler(_qt_message_handler)

    default_font = QtGui.QFont("Segoe UI", 9)
    default_font.setPointSize(9)
    default_font.setStyleStrategy(QtGui.QFont.PreferAntialias)
    app.setFont(default_font)

    app.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
    window = SubtitleExtractorGUI()
    app.exec()
