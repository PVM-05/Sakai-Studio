import os
import sys

os.environ.setdefault("SAKAI_TESTING", "1")

# Nạp torch trước PySide6 để tránh xung đột DLL trên Windows
try:
    import torch  # noqa: F401
except Exception:
    pass

import configparser
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QColor


def _get_qapp():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    return app


def test_home_interface_status_bar_collapsible_log_and_output_unlock(tmp_path):
    """Kiểm chứng thanh trạng thái gọn, vùng nhật ký thu gọn và tự mở khóa nút mở kết quả."""
    _get_qapp()
    from src.desktop.ui.home_interface import HomeInterface

    home = HomeInterface()
    try:
        # Mặc định vùng nhật ký thu gọn và nút mở thư mục kết quả bị khóa
        assert home.log_panel.isHidden() is True
        assert home.btn_open_last_output.isEnabled() is False
        assert home.btn_toggle_log.isChecked() is False

        # Mở rộng và thu gọn hộp nhật ký
        home.btn_toggle_log.click()
        QApplication.processEvents()
        assert home.log_panel.isHidden() is False
        assert "Thu gọn" in home.btn_toggle_log.text()

        home.btn_toggle_log.click()
        QApplication.processEvents()
        assert home.log_panel.isHidden() is True
        assert "Xem nhật ký" in home.btn_toggle_log.text()

        # Cập nhật thanh tóm tắt khi ghi nhật ký
        home.append_output("Đang kiểm tra hiển thị trạng thái mới")
        assert "Đang kiểm tra hiển thị trạng thái mới" in home.status_summary_label.text()

        # Khi có tệp kết quả hợp lệ -> tự động mở khóa nút mở thư mục kết quả
        out_file = tmp_path / "ket_qua_no_sub.mp4"
        out_file.write_bytes(b"fake video bytes")
        home._on_task_finished_notify("success", str(out_file), "Hoàn tất")
        assert home.btn_open_last_output.isEnabled() is True
    finally:
        home.close()


def test_home_interface_stop_button_restores_full_ui_and_grid_rows():
    """Kiểm chứng stop_button_clicked khôi phục đầy đủ nút mở tệp, bảng cài đặt và ẩn nút tạm dừng."""
    _get_qapp()
    from src.desktop.ui.home_interface import HomeInterface

    home = HomeInterface()
    try:
        # Giả lập trạng thái đang chạy
        home._toggle_buttons(False)
        assert home.file_button.isHidden() is True
        assert home.pause_resume_button.isHidden() is False
        # QLayout quản lý kích thước. Khung cha mới khóa các điều khiển con.
        assert home.settings_container.isEnabled() is False
        assert home.setting_interface.inpaint_combo.isEnabled() is False
        assert home.run_button.isHidden() is True
        assert home.stop_button.isHidden() is False

        # Bấm Dừng phải khôi phục toàn bộ trạng thái ban đầu
        home.stop_button_clicked()
        assert home.file_button.isHidden() is False
        assert home.pause_resume_button.isHidden() is True
        assert home.settings_container.isEnabled() is True
        assert home.run_button.isHidden() is False
        assert home.stop_button.isHidden() is True

        # Nút Chạy ở cuối thanh tác vụ, nút Dừng thay đúng chỗ đó khi đang chạy
        row = home.summary_row
        assert [row.indexOf(b) for b in (home.run_button, home.stop_button)] == [row.count() - 2, row.count() - 1]
    finally:
        home.close()


def test_setting_interface_auto_dilation_disables_manual_slider_and_vietnamese_labels():
    """Kiểm chứng bật Tự động giãn nở khóa thanh trượt thủ công và không còn từ tiếng Anh frames."""
    _get_qapp()
    from src.core.config import config
    from src.desktop.ui.home_interface import HomeInterface

    orig_auto = config.autoMaskDilation.value
    home = HomeInterface()
    try:
        si = home.setting_interface

        # Bật tự động giãn nở -> thanh trượt phải vô hiệu hóa
        config.set(config.autoMaskDilation, True)
        QApplication.processEvents()
        assert si.dilation_slider.isEnabled() is False
        assert si.dilation_label.text() == "Tự động"

        # Tắt tự động giãn nở -> mở khóa lại thanh trượt và hiển thị điểm ảnh
        config.set(config.autoMaskDilation, False)
        QApplication.processEvents()
        assert si.dilation_slider.isEnabled() is True
        assert "điểm ảnh" in si.dilation_label.text()

        # Kiểm tra đơn vị thuần Việt trên các nhãn thanh trượt và thông tin GPU
        assert "frames" not in si.fade_padding_label.text().lower()
        assert "khung hình" in si.fade_padding_label.text()
        assert "px" not in si.feather_label.text().lower()
        assert "điểm ảnh" in si.feather_label.text()
    finally:
        config.set(config.autoMaskDilation, orig_auto)
        home.close()


def test_video_display_syncs_tool_buttons_and_status_label():
    """Kiểm chứng toggle_draw_mode và toggle_red_mask đồng bộ trạng thái checked và nhãn chế độ."""
    _get_qapp()
    from src.desktop.ui.home_interface import HomeInterface

    home = HomeInterface()
    try:
        vdc = home.video_display_component
        si = home.setting_interface

        assert si.brush_mode_btn.isChecked() is False
        assert si.red_mask_btn.isChecked() is False
        assert "Khoanh hộp" in si.tool_mode_status_label.text()

        vdc.toggle_draw_mode()
        assert si.brush_mode_btn.isChecked() is True
        assert "Vẽ cọ tự do" in si.tool_mode_status_label.text()

        vdc.toggle_red_mask()
        assert si.red_mask_btn.isChecked() is True
        assert "lớp phủ đỏ" in si.tool_mode_status_label.text().lower()
        assert "Red Mask" not in si.red_mask_btn.toolTip()
    finally:
        home.close()


def test_task_list_warning_status_color_open_location_and_vi_ini(tmp_path, monkeypatch):
    """Kiểm chứng TaskStatus.WARNING giữ đúng màu, mở được tệp đầu ra, move_task_down lưu phiên và vi.ini thuần Việt."""
    _get_qapp()
    from src.desktop.ui.component.task_list_component import TaskListComponent, TaskStatus, Task

    comp = TaskListComponent()
    try:
        out_file = tmp_path / "video_warn_no_sub.mp4"
        out_file.write_bytes(b"video")

        comp.tasks = [
            Task(path=str(tmp_path / "a.mp4"), name="a.mp4", progress=100, status=TaskStatus.WARNING, options={}, _output_path=str(out_file)),
            Task(path=str(tmp_path / "b.mp4"), name="b.mp4", progress=0, status=TaskStatus.PENDING, options={}),
            Task(path=str(tmp_path / "c.mp4"), name="c.mp4", progress=0, status=TaskStatus.PENDING, options={}),
        ]
        comp.refresh_table()
        warn_color = comp.table.item(0, 2).foreground().color()
        from src.desktop.ui.component.design import tone_color
        assert warn_color == tone_color("warning")

        # Kiểm tra move_task_down gọi save_session
        saved_calls = []
        monkeypatch.setattr(comp, "save_session", lambda: saved_calls.append(True))
        comp.move_task_down(1)
        assert len(saved_calls) == 1
        assert comp.tasks[1].name == "c.mp4"

        # Kiểm tra các khóa đã chuẩn hóa trong vi.ini không chứa tiếng Anh trong ngoặc đơn
        parser = configparser.ConfigParser()
        parser.read("src/core/interface/vi.ini", encoding="utf-8")
        checked_keys = [
            ("Setting", "MaskDilationDesc"),
            ("Setting", "MaskFeatherDesc"),
            ("Setting", "MaskFeatherTooltip"),
            ("Setting", "TemporalSmoothingTooltip"),
            ("Setting", "SubtitleTimelineBackwardFrameCountTooltip"),
            ("Setting", "subtitleTimelineForwardFrameCountTooltip"),
            ("SubtitleExtractorGUI", "PreviewSuccessLog"),
            ("TaskList", "DeleteTask"),
            ("TaskList", "OpenTargetVideoLocation"),
        ]
        for section, key in checked_keys:
            val = parser.get(section, key)
            assert "frames" not in val.lower()
            assert "(Alpha Feathering)" not in val
            assert "(flickering)" not in val
            assert "(fade-in)" not in val
            assert "(fade-out)" not in val
    finally:
        comp.close()


def test_p1_plan1_moving_tracking_cancel_button_stays_enabled_and_last_task_not_stuck(tmp_path):
    """Kiểm chứng nút Hủy bám đuổi chuyển động không bị tự khóa và tác vụ cuối cập nhật đúng COMPLETED."""
    _get_qapp()
    from src.core.config import config
    from src.desktop.ui.home_interface import HomeInterface
    from src.desktop.ui.component.task_list_component import TaskStatus, Task

    orig_tracking = config.movingSubtitleTracking.value
    home = HomeInterface()
    try:
        v_path = tmp_path / "demo.mp4"
        v_path.write_bytes(b"video")
        home.task_list_component.tasks = [
            Task(path=str(v_path), name="demo.mp4", progress=0, status=TaskStatus.PENDING, options={})
        ]
        home.task_list_component.refresh_table()
        home.task_list_component.select_task(0)

        # Kết thúc nhận diện chuyển động: nút Hủy bám đuổi phải luôn enabled
        home._track_target_task_index = 0
        home._on_track_motion_finished({1: [(10, 50, 10, 50)]})
        QApplication.processEvents()
        assert config.movingSubtitleTracking.value is True
        assert home.setting_interface.moving_subtitle_card.isEnabled() is True
        assert "Hủy" in home.setting_interface.moving_subtitle_card.text()

        # Tác vụ cuối cùng: mô phỏng phát progress 100% (isFinished=False) -> COMPLETED -> isFinished=True
        home.current_processing_task_index = 0
        home.task_list_component.update_task_status(0, TaskStatus.PROCESSING)
        home.update_progress(100, False, 10)
        home.task_list_component.update_task_status(0, TaskStatus.COMPLETED)
        home.update_progress(100, True, 10)
        assert home.task_list_component.tasks[0].status == TaskStatus.COMPLETED
        assert home.current_processing_task_index == -1
    finally:
        config.set(config.movingSubtitleTracking, orig_tracking)
        home.close()


def test_p1_plan1_shortcuts_scoped_4_3_no_clip_compare_split_and_tools_pause(tmp_path):
    """Kiểm chứng phím tắt không dùng ApplicationShortcut, video 4:3 không bị cắt, so sánh chia đôi và chuyển thẻ dừng phát."""
    _get_qapp()
    import numpy as np
    from PySide6.QtCore import Qt
    from src.desktop.ui.home_interface import HomeInterface
    from src.desktop.ui.tools_interface import ToolsInterface

    home = HomeInterface()
    try:
        vdc = home.video_display_component
        # 1. Phím tắt chỉ có phạm vi WidgetWithChildrenShortcut
        assert vdc.shortcut_space.context() == Qt.WidgetWithChildrenShortcut
        assert vdc.shortcut_left.context() == Qt.WidgetWithChildrenShortcut

        # 2. Video 4:3 (640x480) không vượt quá 480 nên không bị RatioEventFilter cắt đáy
        vdc.set_video_parameters(800, 600, fps=30)
        assert vdc.video_preview_height <= 480
        assert vdc.video_display.height() == vdc.video_preview_height

        # 3. Chế độ so sánh Trước và Sau dạng chia đôi
        orig = np.zeros((480, 640, 3), dtype=np.uint8)
        after = np.full((480, 640, 3), 200, dtype=np.uint8)
        vdc.set_comparison_frames(orig, after)
        assert vdc.compare_mode is True
        assert home.btn_compare_preview.isChecked() is True
        # Kéo thanh trượt tự động thoát chế độ so sánh
        home.slider_changed(1)
        assert vdc.compare_mode is False
        assert home.btn_compare_preview.isChecked() is False
    finally:
        home.close()

    tools = ToolsInterface()
    try:
        tools.switch_to_sub_tab(3)
        hvdc = tools.homeInterface.video_display_component
        hvdc.is_playing = True
        called = []
        hvdc.toggle_play_pause = lambda: called.append(True)
        tools.switch_to_sub_tab(0)
        assert called == [True]
    finally:
        tools.close()


def test_p1_plan1_task_list_protection_ab_order_and_setting_none_mode(tmp_path, monkeypatch):
    """Kiểm chứng bảo vệ tác vụ đang chạy, cập nhật chỉ số, khôi phục phiên, đảo ngược A-B và khóa OCR khi chọn NONE."""
    _get_qapp()
    from src.core.config import config
    from src.core.tools.constant import SubtitleDetectMode
    from src.desktop.ui.component.task_list_component import TaskListComponent, TaskStatus, Task
    from src.desktop.ui.component.video_display_component import VideoDisplayComponent
    from src.desktop.ui.home_interface import HomeInterface

    comp = TaskListComponent()
    try:
        comp.tasks = [
            Task(path=str(tmp_path / "1.mp4"), name="1.mp4", progress=0, status=TaskStatus.PENDING, options={}),
            Task(path=str(tmp_path / "2.mp4"), name="2.mp4", progress=50, status=TaskStatus.PROCESSING, options={}),
            Task(path=str(tmp_path / "3.mp4"), name="3.mp4", progress=0, status=TaskStatus.PENDING, options={}),
        ]
        comp.refresh_table()
        comp.current_task_index = 2
        # Không cho xóa tác vụ đang PROCESSING
        assert comp.delete_task(1) is False
        assert len(comp.tasks) == 3
        # Xóa dòng 0 thì current_task_index phải lùi về 1
        assert comp.delete_task(0) is True
        assert comp.current_task_index == 1
    finally:
        comp.close()

    # Kiểm chứng đảo ngược đoạn A-B vẫn tạo range hợp lệ và phát tín hiệu
    vdc = VideoDisplayComponent()
    try:
        vdc.set_video_parameters(1280, 720, fps=30)
        vdc.video_slider.setMaximum(300)
        vdc.set_controls_enabled(True)
        emitted = []
        vdc.ab_sections_changed.connect(lambda secs: emitted.append(list(secs)))
        monkeypatch.setattr(vdc, "_can_handle_shortcut", lambda: True)
        vdc.video_slider.setValue(200)
        vdc._VideoDisplayComponent__handle_mark_for_ab_start()
        vdc.video_slider.setValue(100)
        vdc._VideoDisplayComponent__handle_mark_for_ab_end()
        assert len(vdc.ab_sections) == 1
        # Thanh trượt đánh số từ 1, bộ xử lý đánh số từ 0
        assert vdc.ab_sections[0] == range(99, 200)
        assert len(emitted) == 1
    finally:
        vdc.close()

    # Kiểm chứng chọn chế độ Không quét chữ sẽ khóa ngôn ngữ và tốc độ quét chữ
    orig_detect = config.subtitleDetectMode.value
    home = HomeInterface()
    try:
        config.set(config.subtitleDetectMode, SubtitleDetectMode.NONE)
        QApplication.processEvents()
        assert home.setting_interface.ocr_language_combo.isEnabled() is False
        assert home.setting_interface.ocr_mode_combo.isEnabled() is False
    finally:
        config.set(config.subtitleDetectMode, orig_detect)
        home.close()
