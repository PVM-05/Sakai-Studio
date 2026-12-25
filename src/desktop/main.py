# -*- coding: utf-8 -*-
"""
@Author  : Fang Yao（原作者） / 改写：Jason Eric
@Time    : 2023/4/1 6:07 下午（原始时间）
@FileName: gui.py
@desc: 字幕去除器图形化界面（由 PySimpleGUI 改写为 PySide6）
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
import configparser
import cv2
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'hwaccel;auto'
import multiprocessing
from PySide6.QtCore import Qt, QTranslator
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtWidgets import QApplication, QFrame, QStackedWidget, QHBoxLayout, QLabel
from qfluentwidgets import (FluentWindow, PushButton, Slider, ProgressBar, PlainTextEdit,
                          setTheme, Theme, FluentIcon, CardWidget, SettingCardGroup,
                          ComboBoxSettingCard, SwitchSettingCard, setThemeColor, OptionsConfigItem,
                          OptionsValidator, SubtitleLabel, HollowHandleStyle, qconfig, ConfigItem, QConfig,
                          NavigationWidget, NavigationItemPosition, isDarkTheme, InfoBar, InfoBarIcon)

from src.core.config import config, tr, PROJECT_ROOT, VERSION
from src.core.tools.theme_listener import SystemThemeListener
from src.core.tools.process_manager import ProcessManager
from src.desktop.ui.auto_pipeline_interface import AutoPipelineInterface
from src.desktop.ui.advanced_setting_interface import AdvancedSettingInterface
from src.desktop.ui.component import workflow
from src.desktop.ui.tools_interface import TOOLS, ToolsInterface
from src.desktop.ui.component.design import ACCENT, install_vietnamese
from src.desktop.ui.home_interface import HomeInterface
from src.desktop.ui.extractor_interface import ExtractorInterface
from src.desktop.ui.ytdlp_interface import YtdlpInterface
from src.desktop.ui.mmo_setting_interface import MMOSettingInterface
from src.desktop.ui.translation_interface import TranslationInterface
from src.desktop.ui.omnivoice_interface import OmniVoiceInterface


class SubtitleExtractorGUI(FluentWindow): 
    def __init__(self):
        install_vietnamese()  # Trước khi tạo thành phần để chữ có sẵn cũng là tiếng Việt
        super().__init__()
        # Bật hiệu ứng Mica (nếu Windows hỗ trợ) để tăng độ thẩm mỹ theo taste-skill
        self.setMicaEffectEnabled(True)
        setTheme(Theme.AUTO)
        setThemeColor(ACCENT, save=True)

        # Khởi tạo hệ thống theme listener để đồng bộ nếu cần
        self.themeListener = SystemThemeListener(self)
        self.themeListener.start()
 
        # 设置窗口图标
        self.setWindowIcon(QtGui.QIcon(os.path.join(PROJECT_ROOT, "design", "vsr.ico")))
        self.setWindowTitle("Sakai Studio v" + VERSION)
        
        # Đặt kích thước tối thiểu an toàn hợp lệ
        self.setMinimumSize(960, 600)
        
        # Đảm bảo TitleBar hiển thị chuẩn, nằm trên cùng và di chuyển được cửa sổ
        if hasattr(self, 'titleBar'):
            self.titleBar.raise_()
            self.titleBar.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)

        # 创建界面布局
        self._create_layout()
        self._connectSignalToSlot()
        self._create_shortcuts()
        self._watch_running_work()
        self._lazy_check_update()
        
        # Tự động mở toàn màn hình
        self.showMaximized()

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
            
            # 2. Cập nhật tiêu đề cửa sổ chính
            self.setWindowTitle("Sakai Studio v" + VERSION)
            
            # 3. Cập nhật tiêu đề các tab phụ trong Navigation Bar
            try:
                self.navigationInterface.widget(self.advancedSettingInterface.objectName()).setText(tr['Setting']['AdvancedSetting'])
            except Exception as e:
                print("Lỗi đổi nhãn Navigation:", e)
            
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
        
        # Thanh bên hiện tên từng mục khi cửa sổ đủ rộng và thu về biểu tượng khi hẹp.
        # Mỗi công cụ là một mục riêng để mở được bằng một lần bấm.
        nav = self.navigationInterface
        nav.setReturnButtonVisible(False)
        nav.setExpandWidth(212)
        nav.setMinimumExpandWidth(1160)
        nav.setAcrylicEnabled(False)
        self.addSubInterface(self.autoPipelineInterface, FluentIcon.HOME, "Tự động")
        # Fluent Widgets trước bản 1.10 chưa có tiêu đề nhóm, khi đó dùng đường kẻ để ứng dụng vẫn mở được.
        header = getattr(nav, "addItemHeader", lambda text: nav.addSeparator())
        header("Công cụ")
        for index, (key, name, icon) in enumerate(TOOLS):
            nav.addItem(key, icon, name, onClick=lambda _=False, i=index: self.open_tool(i), tooltip=name)
        self.toolsInterface.setProperty("isStackedTransparent", False)
        self.stackedWidget.addWidget(self.toolsInterface)
        self.toolsInterface.toolChanged.connect(self._sync_navigation)
        self.toolsInterface.returnRequested.connect(lambda: self.switchTo(self.autoPipelineInterface))
        header("Giọng nói")
        self.addSubInterface(self.omnivoiceInterface, FluentIcon.MICROPHONE, "Lồng tiếng")
        self.addSubInterface(self.mmoSettingInterface, FluentIcon.MARKET, "Cấu hình MMO", NavigationItemPosition.BOTTOM)
        self.addSubInterface(self.advancedSettingInterface, FluentIcon.SETTING, tr['Setting']['AdvancedSetting'], NavigationItemPosition.BOTTOM)

    def resizeEvent(self, event):
        """Mở thanh bên khi cửa sổ vừa đủ rộng. Người dùng vẫn thu gọn được bằng nút ở đầu thanh."""
        super().resizeEvent(event)
        nav = getattr(self, "navigationInterface", None)
        if nav is None:
            return
        wide = self.width() >= nav.panel.minimumExpandWidth
        if wide and not getattr(self, "_wide", False) and nav.panel.isCollapsed():
            nav.expand(useAni=False)
        self._wide = wide

    def _pages(self):
        """Các màn hình làm việc theo thứ tự thanh bên: khóa mục, tên và cách mở."""
        tools = self.toolsInterface
        works = (self.ytdlpInterface, self.extractorInterface, self.translationInterface, tools.removal)
        return [(self.autoPipelineInterface.objectName(), "Tự động", self.autoPipelineInterface,
                 lambda *_: self.switchTo(self.autoPipelineInterface)),
                *((key, name, works[i], lambda *_, i=i: self.open_tool(i)) for i, (key, name, _) in enumerate(TOOLS)),
                (self.omnivoiceInterface.objectName(), "Lồng tiếng", self.omnivoiceInterface,
                 lambda *_: self.switchTo(self.omnivoiceInterface))]

    def _current_page(self):
        current = self.stackedWidget.currentWidget()
        return current.current_tool() if current is self.toolsInterface else current.objectName()

    # Phím tắt

    def _create_shortcuts(self):
        def bind(keys, action):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self)
            shortcut.activated.connect(action)

        for number, (key, name, _page, show) in enumerate(self._pages(), start=1):
            bind(f"Ctrl+{number}", show)
            self.navigationInterface.widget(key).setToolTip(f"{name}, phím tắt Ctrl+{number}")
        bind("Ctrl+O", self._open_source)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            bind(keys, self._press_main_button)
        for source, main in self._page_buttons().values():
            for button, keys in (*((each, "Ctrl+O") for each in source), *((each, "Ctrl+Enter") for each in main)):
                tip = button.toolTip()
                button.setToolTip(f"{tip}. Phím tắt {keys}" if tip else f"Phím tắt {keys}")

    def _page_buttons(self):
        """Nút chọn nguồn và các nút giữ vai trò nút chính của từng màn hình."""
        auto, dub = self.autoPipelineInterface, self.omnivoiceInterface
        load, extract, translate, home = (self.ytdlpInterface, self.extractorInterface, self.translationInterface,
                                          self.homeInterface)
        keys = [key for key, *_ in self._pages()]
        return dict(zip(keys, (
            ((auto.btn_select_video,), (auto.btn_run_pipeline,)),
            ((load.paste_btn,), (load.download_btn, load.analyze_btn)),
            ((extract.btn_open,), (extract.btn_extract, extract.btn_jump_translate)),
            ((translate.file_button,), (translate.translate_btn, translate.save_primary_btn)),
            ((home.file_button,), (home.run_button,)),
            ((dub.btn_load_srt,), (dub.btn_next_step,)),
        )))

    def _press(self, role):
        current = self._current_page()
        for key, _name, page, _show in self._pages():
            # Đang chạy thì nút chính có thể là nút hủy, không bấm hộ
            if key == current and not page.is_busy():
                for button in self._page_buttons()[key][role]:
                    if button.isVisible() and button.isEnabled():
                        button.click()
                        return

    def _open_source(self):
        self._press(0)

    def _press_main_button(self):
        self._press(1)

    # Theo dõi việc đang chạy ở mọi màn hình

    def _watch_running_work(self):
        self._running = {}
        self._finished_bars = {}
        self.stackedWidget.currentChanged.connect(self._close_seen_bar)
        self.toolsInterface.toolChanged.connect(self._close_seen_bar)
        self._dots = {key: workflow.RunDot(self.navigationInterface.widget(key)) for key, *_ in self._pages()}
        self._work_timer = QtCore.QTimer(self)
        self._work_timer.timeout.connect(self._check_running_work)
        self._work_timer.start(500)

    def _check_running_work(self):
        for key, name, page, show in self._pages():
            busy = bool(page.is_busy())
            if busy == self._running.get(key, False):
                continue
            self._running[key] = busy
            self._dots[key].setVisible(busy)
            if not busy:
                self._tell_finished(key, name, show)

    def _tell_finished(self, key, name, show):
        """Báo khi việc dài kết thúc mà người dùng đang ở màn hình hoặc ứng dụng khác."""
        if not self.isActiveWindow():
            QApplication.alert(self)
        if self._current_page() == key:
            return
        # Gắn nút trước khi hiện để thanh báo tính đủ bề ngang
        bar = InfoBar(InfoBarIcon.INFORMATION, name, "Đã dừng chạy, mở để xem kết quả.", duration=10000,
                      parent=self.stackedWidget)
        button = PushButton("Mở")
        button.clicked.connect(show)
        bar.addWidget(button)
        bar.closedSignal.connect(lambda: self._finished_bars.pop(key, None))
        self._finished_bars[key] = bar
        bar.show()

    def _close_seen_bar(self, *_):
        bar = self._finished_bars.pop(self._current_page(), None)
        if bar is not None:
            bar.close()

    # Đi từ màn hình này sang màn hình kia

    def edit_settings_for_auto(self, index):
        """Mở công cụ để chỉnh thiết lập của Tự động, kèm nút quay lại."""
        self.open_tool(index)
        if index == 3:
            self.toolsInterface.removal.show_region_settings()
        self.toolsInterface.return_bar.show()

    def continue_with(self, key, path):
        """Mở tệp vừa xong ở công cụ người dùng chọn trong nút Làm tiếp."""
        if not workflow.usable_file(path):
            InfoBar.warning("Không tìm thấy tệp", "Tệp đã bị di chuyển hoặc xóa.", duration=4000, parent=self)
            return
        order = (workflow.AUTO, "download", workflow.EXTRACT, workflow.TRANSLATE, workflow.REMOVE, workflow.DUB)
        _, name, page, show = self._pages()[order.index(key)]
        if page.is_busy():
            InfoBar.warning(f"{name} đang chạy", "Đợi chạy xong hoặc dừng lại rồi mở tệp mới.", duration=4000, parent=self)
            return
        show()
        if key == workflow.AUTO:
            page.add_videos([path])
        elif key == workflow.EXTRACT:
            page._add_videos([os.path.abspath(path)])
        elif key == workflow.TRANSLATE:
            self.toolsInterface.open_srt_in_translator(path)
        elif key == workflow.REMOVE:
            self.toolsInterface.open_video_in_remover(path)
        else:
            page.load_video_only(path)

    def open_tool(self, index):
        """Mở một công cụ từ thanh bên."""
        self.toolsInterface.return_bar.hide()
        self.toolsInterface.switch_to_sub_tab(index)
        self.switchTo(self.toolsInterface)

    def _sync_navigation(self, *_):
        """Đánh dấu đúng mục trên thanh bên, kể cả khi màn hình khác mở công cụ."""
        current = self.stackedWidget.currentWidget()
        if current is self.toolsInterface:
            self.navigationInterface.setCurrentItem(current.current_tool())

    def _onCurrentInterfaceChanged(self, index):
        super()._onCurrentInterfaceChanged(index)
        self._sync_navigation()

    def open_video_in_remover(self, filepath):
        """Chuyển sang Tab Công Cụ -> Sub-tab Xóa Phụ Đề và mở video đã tải"""
        self.switchTo(self.toolsInterface)
        self.toolsInterface.open_video_in_remover(filepath)

    def open_in_omnivoice(self, srt_path=None, video_path=None, blocks=None):
        """Chuyển sang Tab Lồng Tiếng và nạp thẳng dữ liệu phụ đề / video"""
        if self.omnivoiceInterface.is_busy():
            InfoBar.warning("Lồng tiếng đang chạy", "Đợi chạy xong hoặc dừng lại rồi chuyển phụ đề mới.",
                            duration=4000, parent=self)
            return
        if self.omnivoiceInterface.has_casting() and not workflow.ask(
                self, "Thay phụ đề đang lồng tiếng?", "Phân vai hiện tại được cất lại, mở đúng phụ đề này là dùng tiếp.", "Thay phụ đề"):
            return
        self.switchTo(self.omnivoiceInterface)
        self.omnivoiceInterface.load_subtitle_and_video(srt_path=srt_path, video_path=video_path, blocks=blocks)
        self.omnivoiceInterface._switch_to_step(0)

    def closeEvent(self, event):
        """Lưu vị trí cửa sổ và giải phóng tài nguyên luồng nền an toàn khi đóng ứng dụng"""
        if not self._confirm_close():
            event.ignore()
            return
        self._work_timer.stop()
        self.themeListener.stop()
        if hasattr(self, "check_update_timer"):
            self.check_update_timer.stop()
        self.save_window_position()
        self.translationInterface.save_draft()
        self.toolsInterface.dynamicTextInterface.keep_draft()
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

    def _confirm_close(self):
        """Hỏi lại khi đóng ứng dụng sẽ làm mất việc đang chạy hoặc bản dịch chưa lưu."""
        losses = []
        running = [name for _key, name, page, _show in self._pages() if page.is_busy()]
        if running:
            losses.append(f"Đang chạy: {', '.join(running)}. Đóng bây giờ sẽ dừng giữa chừng.")
        if self.translationInterface.has_unsaved_changes():
            losses.append("Bản dịch chưa lưu ra tệp. Bản nháp được giữ lại, mở đúng phụ đề gốc là dịch tiếp.")
        return not losses or workflow.ask(self, "Đóng ứng dụng?", " ".join(losses),
                                          "Đóng", "Ở lại")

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
    # 先设置透明, 再显示, 否则会有闪烁的效果
    window.setWindowOpacity(0.0)
    window.showMaximized()
    # 使用动画效果逐渐显示窗口
    animation = QtCore.QPropertyAnimation(window, b"windowOpacity")
    animation.setDuration(300)  # 300毫秒的动画
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.start()
    app.exec()