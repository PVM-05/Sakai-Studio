"""Màn hình Xóa phụ đề: một video, một hàng đợi và một nút Chạy cho mọi mục tiêu."""
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget
from qfluentwidgets import (BodyLabel, CaptionLabel, CardWidget, ComboBox, InfoBar, MessageBox, ScrollArea)

from src.core.config import config
from src.core.dynamic_text import Track
from src.core.tools.common_tools import is_image_file
from src.core.tools.app_data import data_file, reachable_dir, read_json, write_json
from src.desktop.ui.component.design import caption
from src.desktop.ui.component.task_list_component import TaskOptions, TaskStatus
from src.desktop.ui.component.workflow import REMOVE, NextButton, remaining_text
from src.desktop.ui.component import workflow
from src.desktop.ui.dynamic_text_interface import MODELS, SCOPES, DynamicTextInterface
from src.desktop.ui.home_interface import HomeInterface
from src.desktop.ui.translation_interface import load_translation_api_config

REGION, ERASE, TRANSLATE = range(3)
GOALS = (
    ("Xóa phụ đề theo vùng", "Khoanh vùng chứa phụ đề. Hợp với phụ đề nằm yên một chỗ, xử lý được cả ảnh."),
    ("Xóa chữ trên cả khung hình", "Tự tìm và bám theo chữ, kể cả chữ di chuyển, rồi phục hồi nền phía sau."),
    ("Xóa chữ và chèn tiếng Việt", "Xóa chữ như trên, dịch rồi chèn tiếng Việt vào đúng vị trí và chuyển động cũ."),
)


class RemovalWorkspace(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("HomeSubInterface")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.home = home = HomeInterface(self)
        self.editor = editor = DynamicTextInterface(self)
        editor.hide()  # Chỉ giữ dữ liệu. Các phần hiển thị nằm trong bố cục chung.
        layout.addWidget(home)
        self.queue = []       # Các video còn lại của lượt chạy
        self.running = None   # Video đang được chạy, khác với quét hoặc xem trước
        self.results = []
        self.region_run = []  # Các video của lượt xóa theo vùng đang chạy
        self.api = None
        card = CardWidget(home)
        body = QVBoxLayout(card)
        body.setContentsMargins(16, 12, 16, 12)
        body.setSpacing(6)
        body.addWidget(BodyLabel("Việc cần làm", card))
        self.goal = ComboBox(card)
        self.goal.addItems([name for name, _ in GOALS])
        body.addWidget(self.goal)
        self.about = caption(parent=card)
        body.addWidget(self.about)
        self.hint = caption(parent=card, tone="accent")
        body.addWidget(self.hint)
        home.right_layout.insertWidget(0, card)

        self.text_scroll = ScrollArea(home)
        self.text_scroll.setWidget(editor.panel)
        self.text_scroll.setWidgetResizable(True)
        self.text_scroll.setMinimumHeight(130)
        self.text_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.text_scroll.enableTransparentBackground()
        home.right_layout.insertWidget(2, self.text_scroll, 2)

        view = home.video_display_component
        view.set_overlay(editor.canvas)
        home.left_layout.insertWidget(2, editor.tools)
        home.summary_row.insertWidget(1, editor.status, 1)
        home.status_card_layout.insertWidget(1, editor.bar)
        self.remaining = CaptionLabel(home)
        self.remaining.hide()
        home.summary_row.insertWidget(2, self.remaining)
        # Nút của phần bám chữ đứng cạnh nút cùng vai trò, mỗi lúc chỉ một nút hiện
        home.summary_row.insertWidget(home.summary_row.indexOf(home.mask_preview_button)+1, editor.preview)
        # Đi cùng nút Mở kết quả: hiện, ẩn và đổi tệp theo video đang chọn
        self.next_button = NextButton(REMOVE, home)
        home.summary_row.insertWidget(home.summary_row.indexOf(home.btn_open_last_output)+1, self.next_button)
        home.outputChanged.connect(self.next_button.set_result)
        editor.slider.hide()
        self.region_parts = (home.settings_scroll, home.setting_interface.tools_card, home.status_summary_label,
                             home.mask_preview_button)
        self.text_parts = (self.text_scroll, editor.tools, editor.status, editor.preview)
        # Bảng chữ không có thanh cuộn ngang nên cột phải phải đủ rộng cho cả hai bảng
        column = home.right_layout.parentWidget()
        column.setMinimumWidth(max(column.minimumWidth(), editor.panel.minimumSizeHint().width() + 8))

        home.run_button.clicked.disconnect()
        home.run_button.clicked.connect(self._run_or_open)
        home.stop_button.clicked.disconnect()
        home.stop_button.clicked.connect(self.stop)
        self.goal.currentIndexChanged.connect(self._goal_changed)
        home.task_list_component.task_selected.connect(lambda *_: self._sync_video())
        home.task_list_component.task_deleted.connect(lambda *_: self._sync_video())
        view.protected_areas_changed.connect(lambda *_: self._inherit_protection())
        view.video_slider.valueChanged.connect(self._follow_player)
        editor.slider.valueChanged.connect(self._follow_editor)
        editor.progress.connect(self._show_remaining)
        editor.busyChanged.connect(self._busy)
        home.toggle_buttons_signal.connect(self.goal.setEnabled)
        editor.taskEnded.connect(self._task_ended)
        home.toggle_buttons_signal.connect(self._region_ended)
        self._load_choices()
        self._goal_changed()
        for box in (self.goal, editor.scope, editor.speed, editor.mode):
            box.currentIndexChanged.connect(self._save_choices)
        for box in (editor.corner, editor.careful):
            box.toggled.connect(self._save_choices)
    # Nhớ lựa chọn cho lần mở sau
    def _load_choices(self):
        saved = read_json(data_file("removal_options.json"))
        editor = self.editor
        scope, mode = saved.get("scope"), saved.get("mode")
        if saved.get("goal") in range(len(GOALS)):
            self.goal.setCurrentIndex(saved["goal"])
        if scope in SCOPES:
            editor.scope.setCurrentIndex(list(SCOPES).index(scope))
        if saved.get("speed") in range(editor.speed.count()):
            editor.speed.setCurrentIndex(saved["speed"])
        if mode in MODELS and mode != "overlay":
            editor.mode.setCurrentIndex(MODELS.index(mode))
        if isinstance(saved.get("corner"), bool):
            editor.corner.setChecked(saved["corner"])
        if saved.get("careful") is True and not editor.no_careful:
            editor.careful.setChecked(True)
    def _save_choices(self, *_):
        editor = self.editor
        path = data_file("removal_options.json")
        choices = {"goal": self.goal.currentIndex(), "scope": editor._scope(), "speed": editor.speed.currentIndex(),
                   "mode": editor._model(), "corner": editor.corner.isChecked(), "careful": editor.careful.isChecked()}
        if choices["mode"] == "overlay":  # Chỉ hợp với video vừa đổi nền, không phải lựa chọn chung
            choices["mode"] = read_json(path).get("mode")
        try:
            write_json(path, choices)
        except OSError as exc:
            self.home.append_output(f"Không lưu được lựa chọn của màn Xóa phụ đề: {exc}")

    # Mục tiêu và phần hiển thị

    @property
    def text_goal(self):
        return self.goal.currentIndex() != REGION

    def _goal_changed(self, *_):
        goal = self.goal.currentIndex()
        text = goal != REGION
        home = self.home
        view = home.video_display_component
        self.about.setText(GOALS[goal][1])
        for part in self.region_parts:
            part.setVisible(not text)
        for part in self.text_parts:
            part.setVisible(text)
        home.btn_compare_preview.setVisible(not text and home.btn_compare_preview.isEnabled())
        home.more_button.set_sources((home.btn_toggle_log,) if text else (home.btn_toggle_log, home.btn_save_config))
        view.set_regions_enabled(not text)
        if text:
            view.set_compare_mode(False)
            self.editor.set_translating(goal == TRANSLATE)
        self._sync_video()

    def _sync_video(self):
        """Đưa video đang chọn vào phần bám chữ, giữ nguyên vị trí xem."""
        home, editor = self.home, self.editor
        if editor.stop is not None or home._is_processing:
            return
        path = home.current_video_path
        usable = bool(self.text_goal and path and not is_image_file(path))
        if usable and not (editor.source_path and Path(path) == Path(editor.source_path)):
            frame = home.video_display_component.video_slider.value()-1
            usable = bool(editor.load_video(path))
            if usable:
                editor._jump(frame)
        if self.text_goal and not usable:
            editor.unload()
        self._inherit_protection()
        self._show_canvas()
        if usable:
            editor._jump(home.video_display_component.video_slider.value()-1)

    def _show_canvas(self):
        view = self.home.video_display_component
        view.show_overlay(bool(self.text_goal and self.editor.path and not view.is_playing))

    def _inherit_protection(self):
        home, editor = self.home, self.editor
        if not self.text_goal:
            self.hint.hide()
            return
        shields = []
        if editor.path:
            view = home.video_display_component
            for top, bottom, left, right in view.preview_coordinates_to_video_coordinates(view.get_protected_rects()):
                if bottom-top >= 2 and right-left >= 2:
                    quad = [[left,top],[right,top],[right,bottom],[left,bottom]]
                    shields.append(Track("", {0:quad, editor.total-1:quad}, action="protect", shared=True))
            index = home.task_list_component.find_task_index_by_path(editor.source_path)
            editor.queue_output = home.completed_output(index)
        editor.shared_protection = shields
        editor._sync()
        image = bool(home.current_video_path and is_image_file(home.current_video_path))
        self.hint.setText("Ảnh chỉ xử lý được khi chọn Xóa phụ đề theo vùng." if image else
                          f"Đang giữ {len(shields)} vùng bảo vệ đã khoanh." if shields else "")
        self.hint.setVisible(bool(self.hint.text()))

    # Một thanh thời gian cho cả hai khung hình

    def _follow_player(self, value):
        if self.text_goal and self.editor.path:
            self._show_canvas()
            if not self.home.video_display_component.is_playing:
                if self.editor.slider.value() == value-1:
                    self.editor._seek_later(value-1)
                else:
                    self.editor.slider.setValue(value-1)

    def _follow_editor(self, index):
        slider = self.home.video_display_component.video_slider
        if self.text_goal and slider.maximum() > index:
            slider.setValue(index+1)

    # Chạy và dừng

    def _busy(self, busy):
        home = self.home
        view = home.video_display_component
        if busy and view.is_playing:
            view.toggle_play_pause()
        home._toggle_buttons(not busy)
        home.progress_detail_widget.hide()
        home.pause_resume_button.hide()
        home.stop_button.setEnabled(busy or home._is_processing)
        self.goal.setEnabled(not busy)
        self.started = time.monotonic()
        self.remaining.hide()
        if busy:
            self._show_canvas()

    def _show_remaining(self, done, _message):
        """Ước lượng thời gian còn lại của lượt chạy trọn video."""
        text = remaining_text(time.monotonic()-self.started, done/max(1, self.editor.bar.maximum()))
        if self.running is not None and text:
            self.remaining.setText(text)
            self.remaining.show()

    def is_busy(self):
        return self.home._is_processing or self.editor.stop is not None

    def show_region_settings(self):
        """Mở sẵn phần chọn mô hình xóa, là thiết lập mà màn hình Tự động dùng chung."""
        if self.goal.isEnabled():
            self.goal.setCurrentIndex(REGION)
        self.home.setting_interface.fine_tuning.set_open(True)

    def _run_or_open(self):
        """Hàng đợi trống thì nút chính mở hộp chọn tệp thay vì báo lỗi."""
        if self.home.task_list_component.tasks:
            self.run()
        else:
            self.home.open_file()

    def run(self):
        home, editor = self.home, self.editor
        tasks = home.task_list_component
        if not self.text_goal:
            self._share_area()
            self.region_run = [task for _, task in tasks.get_pending_tasks()]
            home.run_button_clicked()
            return
        current = tasks.get_task(tasks.get_current_task_index())
        waiting = [task for _, task in tasks.get_pending_tasks()]
        # Video đang mở được chạy trước, và được chạy lại khi vừa sửa danh sách chữ
        if current and (current in waiting or editor.dirty or not waiting):
            waiting = [current] + [task for task in waiting if task is not current]
        images = sum(task.is_image for task in waiting)
        waiting = [task for task in waiting if not task.is_image]
        if images:
            InfoBar.warning("Xóa phụ đề", f"Bỏ qua {images} ảnh. Ảnh chỉ xử lý được khi chọn Xóa phụ đề theo vùng.",
                            parent=self.window(), duration=5000)
        if not waiting:
            if not images:
                InfoBar.warning("Xóa phụ đề", "Hãy thêm video vào hàng đợi trước.", parent=self.window())
            return
        if editor.path and waiting[0] is current and editor.problem():
            editor._notice(editor.problem())
            return
        self.api = None
        if editor.translating and (len(waiting) > 1 or editor.needs_translation()):
            self.api = load_translation_api_config()
            if not self.api:
                editor._notice("Hãy lưu cấu hình trong Dịch phụ đề, hoặc quét chữ rồi nhập bản dịch trước.")
                return
            if not self._agree_to_translate(len(waiting)):
                return
        self.queue, self.results = waiting, []
        self._next()

    def _share_area(self):
        """Video chưa khoanh vùng sẽ bị xóa chữ trên cả khung hình, nên hỏi trước khi hàng đợi có cả hai loại."""
        tasks = self.home.task_list_component
        pending = [index for index, _ in tasks.get_pending_tasks()]
        bare = [index for index in pending if not tasks.has_areas(index)
                and not tasks.get_task_option(index, TaskOptions.TRACKED_SUB_LIST)]
        current = tasks.get_current_task_index()
        source = next((index for index in (current, *pending) if tasks.has_areas(index)), None)
        if bare and source is not None and workflow.ask(
                self, "Dùng chung vùng đã khoanh?",
                f"{len(bare)} mục trong hàng đợi chưa khoanh vùng. Nếu không dùng chung vùng của "
                f"{tasks.get_task(source).name}, chữ trên cả khung hình của chúng sẽ bị xóa.",
                "Dùng chung vùng", "Xóa cả khung hình"):
            tasks.apply_selection_to_pending_tasks(source, only_missing=True)
    def _region_ended(self, idle):
        """Lỗi của từng video chỉ nằm trong nhật ký, nên báo gộp khi chạy hết hàng đợi."""
        if not idle or not self.region_run:
            return
        tasks, ran = self.home.task_list_component, self.region_run
        self.region_run = []
        failed = [task for task in ran if task in tasks.tasks and task.status == TaskStatus.FAILED]
        if failed:
            done = sum(task.status in (TaskStatus.COMPLETED, TaskStatus.WARNING) for task in ran)
            reason = f" {failed[0].name}: {failed[0].note}" if len(failed) == 1 and failed[0].note else ""
            InfoBar.warning("Xóa phụ đề", f"Xong {done} mục, {len(failed)} mục bị lỗi.{reason} "
                            "Di chuột vào cột trạng thái để xem lý do.", parent=self.window(), duration=8000)
    def _agree_to_translate(self, count):
        provider = "Google Dịch" if self.api.get("engine_type") == "google" else self.api.get("provider_name", "")
        box = MessageBox("Dịch và chèn tiếng Việt?",
                         f"Xử lý {count} video. {provider} sẽ nhận nội dung chữ chưa có bản dịch. "
                         "Bản dịch có sẵn được giữ lại.", self.window())
        box.yesButton.setText("Chạy")
        box.cancelButton.setText("Hủy")
        return bool(box.exec())

    def _destination(self, source):
        """Tên tệp mới cạnh video gốc hoặc trong thư mục lưu, không ghi đè tệp có sẵn."""
        source = Path(source)
        # Ổ đĩa đã chọn có thể đã rút ra, khi đó lưu cạnh video gốc
        folder = Path(reachable_dir(config.saveDirectory.value, source.parent))
        folder.mkdir(parents=True, exist_ok=True)
        base = source.stem + ("_vi" if self.editor.translating else "_xoa")
        name, number = base, 2
        while (folder/f"{name}.mp4").exists() or (folder/f"{name}.sakai.json").exists():
            name, number = f"{base}_{number}", number+1
        return str(folder/f"{name}.mp4")

    def _next(self):
        tasks, editor = self.home.task_list_component, self.editor
        while self.queue:
            task = self.queue.pop(0)
            if task not in tasks.tasks:
                continue
            index = tasks.tasks.index(task)
            if tasks.get_current_task_index() != index or self.home.current_video_path != task.path:
                tasks.select_task(index)
            self._sync_video()
            problem = editor.problem() if editor.path else "Không đọc được video."
            if problem:
                self._mark(task, TaskStatus.FAILED, f"{task.name}: {problem}")
                continue
            self.running = task
            tasks.update_task_status(index, TaskStatus.PROCESSING)
            try:
                editor.start(self._destination(task.path), self.api)
            except OSError as exc:
                self.running = None
                self._mark(task, TaskStatus.FAILED, f"{task.name}: {exc}")
                continue
            return
        self._report()

    def _mark(self, task, status, message, output=None):
        tasks = self.home.task_list_component
        if output:
            task.output_path = output
        if task in tasks.tasks:
            index = tasks.tasks.index(task)
            tasks.update_task_progress(index, 100 if output else 0)
            tasks.update_task_status(index, status)
            if status == TaskStatus.FAILED:
                tasks.set_task_note(index, message)
        self.results.append((status, message))
        self.home.append_output(message)

    def _task_ended(self, name, value, error):
        task, self.running = self.running, None
        if task is None:
            return
        if error == "cancel":
            self.queue = []
            self._mark(task, TaskStatus.PENDING, f"Đã dừng {task.name}.")
            return
        if error:
            self._mark(task, TaskStatus.FAILED, f"Lỗi khi xử lý {task.name}: {error}")
        else:
            output = str(value if name == "export" else value[0])
            self.editor.dirty = False
            self._mark(task, TaskStatus.COMPLETED, f"Hoàn thành {task.name}, đã lưu {Path(output).name}", output)
            self.home.set_last_output(output)
            self._inherit_protection()
        self._next()

    def _report(self):
        done = sum(status == TaskStatus.COMPLETED for status, _ in self.results)
        failed = len(self.results)-done
        if failed:
            InfoBar.warning("Xóa phụ đề", f"Xong {done} video, {failed} video bị lỗi. Di chuột vào cột trạng thái để xem lý do.",
                            parent=self.window(), duration=6000)
        elif done:
            InfoBar.success("Xóa phụ đề", f"Đã xử lý xong {done} video.", parent=self.window())

    def stop(self):
        if self.editor.stop is not None:
            self.queue = []
            self.home.stop_button.setEnabled(False)
            self.editor._cancel()
        else:
            self.home.stop_button_clicked()
