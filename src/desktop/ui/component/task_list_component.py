# EN: Task queue: the list of videos with their status, progress and settings.
# VI: Hàng đợi: danh sách video kèm trạng thái, tiến độ và thiết lập.
import os
import sys
import tempfile
import json
from pathlib import Path
from enum import Enum, unique
from dataclasses import dataclass
from functools import cached_property

from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Qt, Signal, QPoint, QUrl
from qfluentwidgets import FluentIcon, InfoBar, InfoBarPosition, RoundMenu, Action
from PySide6.QtGui import QColor, QBrush, QStandardItem, QStandardItemModel
import platform
import subprocess

from src.desktop.ui.component.design import tone_color
from src.desktop.ui.component.quick import LibraryCovers, QuickSurface
from src.core.config import config, tr
from src.core.tools.common_tools import is_image_file, is_video_file

@unique
class TaskStatus(Enum):
    PENDING = tr['TaskList']['Pending']
    PROCESSING = tr['TaskList']['Processing']
    COMPLETED = tr['TaskList']['Completed']
    WARNING = "Hoàn thành (Cần kiểm tra)"
    FAILED = tr['TaskList']['Failed']


@unique
class TaskOptions(str, Enum):
    AB_SECTIONS = "ab_sections"
    SUB_AREAS = "sub_areas"
    FREEHAND_STROKES = "freehand_strokes"
    PROTECTED_AREAS = "protected_areas"
    TRACKED_SUB_LIST = "tracked_sub_list"
    TRACKING_REPORT = "tracking_report"
    MOVING_TRACKING = "moving_tracking"

# EN: Data of one video in the queue.
# VI: Dữ liệu của một video trong hàng đợi.
@dataclass
class Task:
    path: str
    name: str
    progress: int
    status: TaskStatus
    options: dict
    # EN: Final output path, set when the task is finished
    # VI: Đường dẫn kết quả, được gán khi tác vụ hoàn thành
    _output_path: str = None

    @property
    def output_path(self):
        """
        EN: Return the output path.
        VI: Trả về đường dẫn kết quả.
        """
        if self._output_path is not None:
            return self._output_path
        save_directory = os.path.dirname(self.path) if not config.saveDirectory.value else config.saveDirectory.value
        if self.is_image:
            output_path = os.path.abspath(os.path.join(save_directory, f'{Path(self.path).stem}_no_sub.png'))
        else:
            output_path = os.path.abspath(os.path.join(save_directory, f'{Path(self.path).stem}_no_sub.mp4'))
        return output_path

    @output_path.setter
    def output_path(self, value):
        self._output_path = value

    @cached_property
    def is_image(self):
        """
        EN: True when the file is an image.
        VI: Trả về True nếu tệp là ảnh.
        """
        return is_image_file(self.path)


# Alias tương thích ngược cho các bộ kiểm thử và module gọi TaskItem
TaskItem = Task

class MediaModel(QStandardItemModel):
    """Expose each queue row as a single QML list entry."""

    def __init__(self, parent):
        super().__init__(0, 3, parent)
        self.covers = {}
        self.itemChanged.connect(self._update_row)

    def roleNames(self):
        return {0: b"display", 257: b"path", 258: b"stateText", 259: b"percent", 260: b"stateColor", 261: b"thumbnail"}

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role < 257:
            return super().data(index, role)
        column = {257: 0, 258: 2, 259: 1, 260: 2}.get(role)
        if role == 261:
            cell = self.item(index.row(), 0)
            return self.covers.get(cell.toolTip(), "") if cell else ""
        if column is None:
            return None
        cell = self.item(index.row(), column)
        if role == 260:
            if cell and cell.foreground().style() != Qt.NoBrush:
                return cell.foreground().color()
            return QColor(Qt.transparent)
        if not cell:
            return ""
        return cell.toolTip() if role == 257 else cell.text()

    def _update_row(self, item):
        if item.column() > 0:
            index = self.index(item.row(), 0)
            self.dataChanged.emit(index, index, [258, 259, 260])


class TaskListComponent(QWidget):
    """
    EN: Task list.
    VI: Danh sách tác vụ.
    """
    
    # EN: Sent when a task is selected: index and video path
    # VI: Phát khi chọn tác vụ: chỉ số và đường dẫn video
    task_selected = Signal(int, str)
    task_moved = Signal(int, int)
    # EN: Sent when a task is deleted: index
    # VI: Phát khi xóa tác vụ: chỉ số
    task_deleted = Signal(int)
    selection_applied = Signal(list)  # Phát danh sách chỉ số tác vụ vừa được áp dụng vùng chọn hàng loạt
    
    def __init__(self, parent=None, *, extraction=False, compact=False):
        super().__init__(parent)
        self._extraction = extraction
        self._compact = compact
        self.setObjectName("TaskListComponent")
        
        self.tasks = []
        self.current_task_index = -1
        
        self.__init_widgets()
        
    def __init_widgets(self):
        """
        EN: Create the child widgets.
        VI: Tạo các thành phần con.
        """
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        self.table = MediaModel(self)
        self.library = QuickSurface("media/Library.qml", self)
        self.provider = LibraryCovers()
        self.library.engine().addImageProvider("media", self.provider)
        self.library.setAcceptDrops(False)
        self.library.setFocusPolicy(Qt.StrongFocus)
        self.library.scene.setProperty("entries", self.table)
        self.library.scene.choose.connect(self.select_task)
        self.library.scene.options.connect(self.show_context_menu)
        self.library.scene.move.connect(self._move_task)
        self.setAcceptDrops(True)
        layout.addWidget(self.library, 1)

    def set_cover(self, path, pixmap):
        if pixmap is None or pixmap.isNull() or path in self.table.covers:
            return
        row = self.find_task_index_by_path(path)
        if row >= 0:
            self.table.covers[path] = self.provider.add(pixmap)
            cell = self.table.index(row, 0)
            self.table.dataChanged.emit(cell, cell, [261])

    def _sync_empty_state(self):
        self.library.scene.setProperty("selected", self.current_task_index)

    def dragLeaveEvent(self, event):
        self.library.scene.setProperty("dragging", False)
        super().dragLeaveEvent(event)

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    self.library.scene.setProperty("dragging", True)
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    event.acceptProposedAction()
                    return
        super().dragMoveEvent(event)

    def dropEvent(self, event):
        self.library.scene.setProperty("dragging", False)
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            was_empty = (len(self.tasks) == 0 or self.current_task_index < 0)
            added_any = False
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    added_any = self.add_task(p) or added_any
            if added_any:
                if was_empty and self.tasks:
                    self.select_task(0)
                event.acceptProposedAction()
                return
        super().dropEvent(event)
        
    def add_task(self, video_path):
        """
        EN: Add a video to the list.
        VI: Thêm video vào danh sách.
        """
        # Thả lại cùng tệp không được xóa vùng chọn, tiến độ hay đầu ra đã lưu.
        existing = self.find_task_index_by_path(video_path)
        if existing >= 0:
            return self.tasks[existing].status != TaskStatus.PROCESSING

        file_name = os.path.basename(video_path)
        
        # Chỉ kế thừa vùng hình. Mốc thời gian A–B thuộc riêng từng clip.
        default_options = {}
        if self.tasks:
            current_idx = self.get_current_task_index()
            ref_task = self.tasks[current_idx] if current_idx >= 0 else self.tasks[-1]
            if TaskOptions.SUB_AREAS.value in ref_task.options:
                default_options[TaskOptions.SUB_AREAS.value] = list(ref_task.options[TaskOptions.SUB_AREAS.value])
            if TaskOptions.PROTECTED_AREAS.value in ref_task.options:
                default_options[TaskOptions.PROTECTED_AREAS.value] = list(ref_task.options[TaskOptions.PROTECTED_AREAS.value])

        task = Task(
            path=video_path,
            name=file_name,
            progress=0,
            status=TaskStatus.PENDING,
            options=default_options,
        )
        self.tasks.append(task)
        
        row = len(self.tasks) - 1
        self.table.setRowCount(len(self.tasks))
        
        item0 = QStandardItem(file_name)
        item1 = QStandardItem("0%")
        item2 = QStandardItem(TaskStatus.PENDING.value)
        
        item0.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        item0.setToolTip(video_path)

        
        item1.setTextAlignment(Qt.AlignCenter)
        item2.setTextAlignment(Qt.AlignCenter)
        
        self.table.setItem(row, 0, item0)
        self.table.setItem(row, 1, item1)
        self.table.setItem(row, 2, item2)
        

        self._sync_empty_state()
        self.save_session()
        return True

    def add_tasks(self, video_paths):
        """Thêm hàng loạt tác vụ vào danh sách."""
        if not video_paths:
            return False
        accepted = False
        for vp in video_paths:
            accepted = self.add_task(vp) or accepted
        return accepted
        
    def update_task_progress(self, index, progress):
        """
        EN: Update the progress of a task, from 0 to 100.
        VI: Cập nhật tiến độ của tác vụ, từ 0 đến 100.
        """
        if 0 <= index < len(self.tasks):
            self.tasks[index].progress = progress
            
            progress_item = self.table.item(index, 1)
            if progress_item:
                progress_item.setText(f"{progress}%")
            if self._compact and self.tasks[index].status == TaskStatus.PROCESSING:
                status_item = self.table.item(index, 2)
                if status_item:
                    self._set_status_text(status_item, self.tasks[index], tr['TaskList']['Processing'])
            
                
    def update_task_status(self, index, status):
        """Cập nhật trạng thái tác vụ và màu hiển thị tương ứng."""
        if 0 <= index < len(self.tasks):
            self.tasks[index].status = status
            status_item = self.table.item(index, 2)
            if status_item:
                status_map = {
                    TaskStatus.PENDING: tr['TaskList']['Pending'],
                    TaskStatus.PROCESSING: tr['TaskList']['Processing'],
                    TaskStatus.COMPLETED: tr['TaskList']['Completed'],
                    TaskStatus.WARNING: "Cần kiểm tra",
                    TaskStatus.FAILED: tr['TaskList']['Failed'],
                }
                self._set_status_text(status_item, self.tasks[index], status_map.get(status, status.value))

                if status == TaskStatus.COMPLETED:
                    status_item.setForeground(QBrush(tone_color("success")))
                elif status == TaskStatus.WARNING:
                    status_item.setForeground(QBrush(tone_color("warning")))
                elif status == TaskStatus.PROCESSING:
                    status_item.setForeground(QBrush(tone_color("accent")))
                elif status == TaskStatus.FAILED:
                    status_item.setForeground(QBrush(tone_color("error")))
                else:
                    status_item.setForeground(QBrush())



            self.save_session()
    
    def get_pending_tasks(self):
        """
        EN: Return the waiting tasks as (index, task) pairs.
        VI: Trả về các tác vụ đang chờ dạng cặp (chỉ số, tác vụ).
        """
        return [(i, task) for i, task in enumerate(self.tasks) if task.status == TaskStatus.PENDING]
    
    def _set_status_text(self, item, task, text):
        if self._compact and task.status == TaskStatus.PROCESSING:
            item.setText(f"{task.progress}%")
            item.setToolTip(text)
        else:
            item.setText(text)
            item.setToolTip("")

    def get_all_tasks(self):
        """
        EN: Return all tasks.
        VI: Trả về mọi tác vụ.
        """
        return self.tasks

    def get_task(self, index):
        """
        EN: Return the task at this index.
        VI: Trả về tác vụ ở chỉ số này.
        """
        if 0 <= index < len(self.tasks):
            return self.tasks[index]
        return None
    
    def find_task_index_by_path(self, path):
        tasks = self.get_all_tasks()
        if not path:
            return -1
        key = os.path.normcase(os.path.abspath(path))
        for idx, task in enumerate(tasks):
            if task.path and os.path.normcase(os.path.abspath(task.path)) == key:
                return idx
        return -1
        
    def apply_selection_to_pending_tasks(self, source_row: int) -> int:
        """Nhân bản vùng phụ đề và nét vẽ tự do từ tác vụ nguồn sang toàn bộ tác vụ đang chờ."""
        if not (0 <= source_row < len(self.tasks)):
            return 0
        import copy
        source_task = self.tasks[source_row]
        sub_areas = source_task.options.get(TaskOptions.SUB_AREAS.value, [])
        freehand = source_task.options.get(TaskOptions.FREEHAND_STROKES.value, [])
        protected = source_task.options.get(TaskOptions.PROTECTED_AREAS.value, [])
        if not sub_areas and not freehand and not protected:
            return 0

        updated_indices = []
        for i, t in enumerate(self.tasks):
            if i != source_row and t.status == TaskStatus.PENDING:
                t.options[TaskOptions.SUB_AREAS.value] = copy.deepcopy(list(sub_areas))
                t.options[TaskOptions.FREEHAND_STROKES.value] = copy.deepcopy(list(freehand))
                t.options[TaskOptions.PROTECTED_AREAS.value] = copy.deepcopy(list(protected))
                updated_indices.append(i)
        if updated_indices:
            self.save_session()
            self.selection_applied.emit(updated_indices)
        return len(updated_indices)

    def show_context_menu(self, row, x, y):
        if not (0 <= row < len(self.tasks)):
            return

        target_task = self.tasks[row]
        is_active = (target_task.status == TaskStatus.PROCESSING)
        menu = RoundMenu(parent=self)

        open_video_location_action = Action(FluentIcon.FOLDER, tr['TaskList']['OpenSourceVideoLocation'], self)
        open_video_location_action.triggered.connect(lambda: self.open_file_location(target_task.path))
        menu.addAction(open_video_location_action)

        def open_target_location():
            path = target_task.output_path
            if target_task.status not in (TaskStatus.COMPLETED, TaskStatus.WARNING) and not (path and os.path.exists(path)):
                InfoBar.warning(
                    title=tr['TaskList']['Warning'],
                    content=tr['TaskList']['TargetFileNotFound'],
                    parent=self.get_root_parent(),
                    duration=3000
                )
                return
            self.open_file_location(path)

        open_target_location_action = Action(FluentIcon.DOCUMENT, tr['TaskList']['OpenTargetVideoLocation'], self)
        open_target_location_action.triggered.connect(open_target_location)
        menu.addAction(open_target_location_action)

        menu.addSeparator()

        reset_task_status_action = Action(FluentIcon.SYNC, tr['TaskList']['ResetTaskStatus'], self)
        reset_task_status_action.setEnabled(not is_active)

        def reset_task():
            if 0 <= row < len(self.tasks) and self.tasks[row].status != TaskStatus.PROCESSING:
                self.tasks[row]._output_path = None
                self.update_task_status(row, TaskStatus.PENDING)
                self.update_task_progress(row, 0)

        reset_task_status_action.triggered.connect(reset_task)
        menu.addAction(reset_task_status_action)

        action_label = "Áp dụng vùng nhận diện cho các video đang chờ" if self._extraction else "Áp dụng vùng xóa cho các video đang chờ"
        apply_areas_to_all_action = Action(FluentIcon.COPY, action_label, self)

        def apply_areas_to_all():
            source_task = self.tasks[row]
            has_source = bool(
                source_task.options.get(TaskOptions.SUB_AREAS.value)
                or source_task.options.get(TaskOptions.FREEHAND_STROKES.value)
                or source_task.options.get(TaskOptions.PROTECTED_AREAS.value)
            )
            if not has_source:
                InfoBar.warning(
                    title="Cảnh báo",
                    content="Nhiệm vụ được chọn chưa có vùng phụ đề nào được thiết lập.",
                    parent=self.get_root_parent(),
                    duration=3000
                )
                return
            updated_count = self.apply_selection_to_pending_tasks(row)
            if updated_count > 0:
                InfoBar.success(
                    title="Thành công",
                    content=f"Đã áp dụng vùng phụ đề cho {updated_count} nhiệm vụ đang chờ.",
                    parent=self.get_root_parent(),
                    duration=3000
                )
            else:
                InfoBar.warning(
                    title="Không có nhiệm vụ chờ",
                    content="Không có nhiệm vụ đang chờ nào khác để áp dụng vùng phụ đề.",
                    parent=self.get_root_parent(),
                    duration=3000
                )

        apply_areas_to_all_action.triggered.connect(apply_areas_to_all)
        menu.addAction(apply_areas_to_all_action)

        menu.addSeparator()

        move_up_action = Action(FluentIcon.UP, tr['TaskList']['MoveUp'], self)
        can_move_up = row > 0 and self.tasks[row].status in (TaskStatus.PENDING, TaskStatus.FAILED) and self.tasks[row - 1].status in (TaskStatus.PENDING, TaskStatus.FAILED)
        move_up_action.setEnabled(can_move_up)
        move_up_action.triggered.connect(lambda: self.move_task_up(row))
        menu.addAction(move_up_action)

        move_down_action = Action(FluentIcon.DOWN, tr['TaskList']['MoveDown'], self)
        can_move_down = row < len(self.tasks) - 1 and self.tasks[row].status in (TaskStatus.PENDING, TaskStatus.FAILED) and self.tasks[row + 1].status in (TaskStatus.PENDING, TaskStatus.FAILED)
        move_down_action.setEnabled(can_move_down)
        move_down_action.triggered.connect(lambda: self.move_task_down(row))
        menu.addAction(move_down_action)

        delete_action = Action(FluentIcon.DELETE, tr['TaskList']['DeleteTask'], self)
        delete_action.setEnabled(not is_active)
        delete_action.triggered.connect(lambda: self.delete_task(row))
        menu.addAction(delete_action)

        menu.exec(self.library.mapToGlobal(QPoint(x, y)))

    def delete_task(self, row, force: bool = False):
        """Xóa tác vụ khỏi danh sách và cập nhật chỉ số hiện tại an toàn."""
        if 0 <= row < len(self.tasks):
            if not force and self.tasks[row].status == TaskStatus.PROCESSING:
                InfoBar.warning(
                    title=tr['TaskList']['Warning'],
                    content="Không thể xóa nhiệm vụ đang xử lý. Vui lòng bấm Dừng trước.",
                    parent=self.get_root_parent(),
                    duration=3000
                )
                return False
            url = self.table.covers.pop(self.tasks[row].path, "")
            self.provider.images.pop(url.rsplit("/", 1)[-1], None)
            del self.tasks[row]
            self.table.removeRow(row)

            if row == self.current_task_index:
                self.current_task_index = -1
            elif row < self.current_task_index:
                self.current_task_index -= 1

            self._sync_empty_state()
            self.task_deleted.emit(row)
            self.save_session()
            return True
        return False

    def set_current_task(self, index):
        """
        EN: Mark the task being processed.
        VI: Đánh dấu tác vụ đang xử lý.
        """
        if 0 <= index < len(self.tasks):
            self.current_task_index = index
            self._sync_empty_state()
        
    def get_current_task_index(self):
        """
        EN: Return the index of the task being processed.
        VI: Trả về chỉ số của tác vụ đang xử lý.
        """
        return self.current_task_index
            
    def select_task(self, index):
        """
        EN: Select a task in the list.
        VI: Chọn một tác vụ trong danh sách.
        """
        self.set_current_task(index)
        if 0 <= index < len(self.tasks):
            self.task_selected.emit(index, self.tasks[index].path)

    def open_file_location(self, path):
        """
        EN: Show the file in its folder.
        VI: Mở thư mục chứa tệp.
        """
        if not os.path.exists(path):
            InfoBar.warning(
                title=tr['TaskList']['Warning'],
                content=tr['TaskList']['UnableToLocateFile'],
                parent=self.get_root_parent(),
                duration=3000
            )
            return
            
        path = os.path.abspath(path)
        if platform.system() == "Windows":
            subprocess.Popen(['explorer', '/select,', os.path.normpath(path)])
        elif platform.system() == "Darwin":
            subprocess.Popen(['open', '-R', path])
        else:
            subprocess.Popen(['xdg-open', os.path.dirname(path)])

    def get_root_parent(self):
        parent = self
        while parent.parent():
            parent = parent.parent()
        return parent

    def update_task_option(self, index, task_option, value):
        """
        EN: Change one option of a task.
        VI: Đổi một tùy chọn của tác vụ.
        """
        if 0 <= index < len(self.tasks):
            key = task_option.value if isinstance(task_option, Enum) else task_option
            self.tasks[index].options[key] = value
            self.save_session()

    def get_task_option(self, index, task_option, default=None):
        """
        EN: Return one option of a task, or the default value.
        VI: Trả về một tùy chọn của tác vụ, hoặc giá trị mặc định.
        """
        if 0 <= index < len(self.tasks):
            key = task_option.value if isinstance(task_option, Enum) else task_option
            return self.tasks[index].options.get(key, default)

    def refresh_table(self):
        """Vẽ lại bảng hàng đợi sau khi sắp xếp lại hoặc tráo đổi vị trí"""
        self.table.setRowCount(len(self.tasks))
        for row, task in enumerate(self.tasks):
            item0 = QStandardItem(task.name)
            item1 = QStandardItem(f"{task.progress}%")
            
            # Lấy trạng thái đã dịch tương ứng
            status_map = {
                TaskStatus.PENDING: tr['TaskList']['Pending'],
                TaskStatus.PROCESSING: tr['TaskList']['Processing'],
                TaskStatus.COMPLETED: tr['TaskList']['Completed'],
                TaskStatus.WARNING: "Cần kiểm tra",
                TaskStatus.FAILED: tr['TaskList']['Failed']
            }
            status_text = status_map.get(task.status, task.status.value)
            item2 = QStandardItem()
            self._set_status_text(item2, task, status_text)
            
            item0.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
            item0.setToolTip(task.path)
            item1.setTextAlignment(Qt.AlignCenter)
            item2.setTextAlignment(Qt.AlignCenter)
            
            # Cập nhật màu sắc chữ trạng thái
            if task.status == TaskStatus.COMPLETED:
                item2.setForeground(QBrush(tone_color("success")))
            elif task.status == TaskStatus.WARNING:
                item2.setForeground(QBrush(tone_color("warning")))
            elif task.status == TaskStatus.PROCESSING:
                item2.setForeground(QBrush(tone_color("accent")))
            elif task.status == TaskStatus.FAILED:
                item2.setForeground(QBrush(tone_color("error")))
                
            self.table.setItem(row, 0, item0)
            self.table.setItem(row, 1, item1)
            self.table.setItem(row, 2, item2)
        self._sync_empty_state()

    def move_task_up(self, row):
        self._move_task(row, row - 1)

    def move_task_down(self, row):
        self._move_task(row, row + 1)

    def _move_task(self, row, target):
        if not (0 <= row < len(self.tasks) and 0 <= target < len(self.tasks)) or row == target:
            return
        movable = (TaskStatus.PENDING, TaskStatus.FAILED)
        if any(task.status not in movable for task in self.tasks[min(row, target):max(row, target)+1]):
            return
        current = self.current_task_index
        self.tasks.insert(target, self.tasks.pop(row))
        if current == row:
            self.current_task_index = target
        elif row < current <= target:
            self.current_task_index -= 1
        elif target <= current < row:
            self.current_task_index += 1
        self.refresh_table()
        self.task_moved.emit(row, target)
        self.save_session()

    def retranslateUi(self):
        """Cập nhật tiêu đề bảng hàng đợi khi thay đổi ngôn ngữ nóng"""
        self.table.setHorizontalHeaderLabels([
            tr['TaskList']['Name'], 
            tr['TaskList']['Progress'], 
            tr['TaskList']['Status']
        ])
        self.refresh_table()

    @staticmethod
    def _is_test_or_temp_file(path: str) -> bool:
        """Kiểm tra đường dẫn có phải tệp kiểm thử hoặc tệp tạm thời không hợp lệ không."""
        if not path:
            return True
        norm = os.path.normpath(str(path)).lower()
        base = os.path.basename(norm).lower()
        # 1. Các tên video kiểm thử mẫu
        if base in ("test_video.mp4", "dummy.mp4", "test.mp4", "sample.mp4", "dummy_video.mp4"):
            return True
        # 2. Thư mục tạm kiểm thử hệ thống
        temp_dir = tempfile.gettempdir().lower()
        if norm.startswith(temp_dir):
            if any(token in norm for token in ("sakai_home_test", "pytest-", "test_video", "dummy_video")):
                return True
        return False

    def get_session_file(self):
        name = "extraction_session" if self._extraction else "tasks_session"
        # Nếu đang chạy trong môi trường kiểm thử (pytest hoặc unittest)
        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("SAKAI_TESTING") or "pytest" in sys.modules:
            test_temp_dir = os.path.join(tempfile.gettempdir(), "sakai_test_session")
            os.makedirs(test_temp_dir, exist_ok=True)
            return os.path.join(test_temp_dir, f"{name}_test.json")
        config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config"))
        os.makedirs(config_dir, exist_ok=True)
        return os.path.join(config_dir, f"{name}.json")

    def save_session(self):
        """Lưu trạng thái danh sách hàng đợi vào cache JSON"""
        try:
            session_file = self.get_session_file()
            task_data = []
            for t in self.tasks:
                # Bỏ qua các tệp kiểm thử tạm nếu có
                if self._is_test_or_temp_file(t.path):
                    continue
                opts = {}
                for k, v in t.options.items():
                    opts[str(k)] = v
                
                task_data.append({
                    "path": t.path,
                    "name": t.name,
                    "progress": t.progress,
                    "status": t.status.name,
                    "options": opts,
                    "output_path": t._output_path
                })
            
            class NpEncoder(json.JSONEncoder):
                def default(self, obj):
                    import numpy as np
                    if isinstance(obj, range):
                        return {"__range__": [int(obj.start), int(obj.stop), int(obj.step)]}
                    if isinstance(obj, np.integer) or type(obj).__name__ in ['int32', 'int64']:
                        return int(obj)
                    if isinstance(obj, np.floating) or type(obj).__name__ in ['float32', 'float64']:
                        return float(obj)
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    if type(obj).__name__ == 'bool_':
                        return bool(obj)
                    return super(NpEncoder, self).default(obj)
            
            tmp_file = f"{session_file}.tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(task_data, f, ensure_ascii=False, indent=2, cls=NpEncoder)
            os.replace(tmp_file, session_file)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[TaskListComponent] Save session failed: {e}")

    def has_saved_session(self):
        """Kiểm tra có session chưa hoàn thành không (chỉ trả về True nếu có task PENDING hoặc PROCESSING)"""
        session_file = self.get_session_file()
        if not os.path.exists(session_file):
            return False
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not data:
                return False
            valid_pending_exists = False
            has_invalid_items = False
            for item in data:
                p = item.get("path", "")
                if self._is_test_or_temp_file(p):
                    has_invalid_items = True
                    continue
                status_str = item.get("status", "PENDING")
                if status_str in ["PENDING", "PROCESSING"] and os.path.exists(p):
                    valid_pending_exists = True
            if has_invalid_items and not valid_pending_exists:
                # Tự động dọn sạch file session nếu chỉ toàn tệp kiểm thử rác
                self.clear_session()
            return valid_pending_exists
        except Exception:
            pass
        return False

    def load_session(self):
        """Khôi phục danh sách hàng đợi từ file cache JSON"""
        session_file = self.get_session_file()
        if not os.path.exists(session_file):
            return False
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not data:
                return False

            self.tasks.clear()
            self.table.covers.clear()
            self.provider.images.clear()
            self.table.setRowCount(0)
            self.current_task_index = -1

            for item in data:
                path = item.get("path")
                if not path or not os.path.exists(path) or self._is_test_or_temp_file(path):
                    continue

                status_str = item.get("status", "PENDING")
                if status_str == "PROCESSING":
                    status = TaskStatus.PENDING
                else:
                    try:
                        status = TaskStatus[status_str]
                    except Exception:
                        status = TaskStatus.PENDING

                opts = item.get("options", {})
                if isinstance(opts, dict) and isinstance(opts.get(TaskOptions.AB_SECTIONS.value), list):
                    restored_ab = []
                    for sec in opts[TaskOptions.AB_SECTIONS.value]:
                        if isinstance(sec, dict) and "__range__" in sec:
                            r_args = sec["__range__"]
                            restored_ab.append(range(int(r_args[0]), int(r_args[1]), int(r_args[2]) if len(r_args) > 2 else 1))
                        elif isinstance(sec, (list, tuple)) and len(sec) >= 2:
                            restored_ab.append(range(int(sec[0]), int(sec[1])))
                        else:
                            restored_ab.append(sec)
                    opts[TaskOptions.AB_SECTIONS.value] = restored_ab

                task = Task(
                    path=path,
                    name=item.get("name", os.path.basename(path)),
                    progress=item.get("progress", 0),
                    status=status,
                    options=opts,
                    _output_path=item.get("output_path")
                )
                self.tasks.append(task)

            self.refresh_table()
            # Ghi đè lại phiên làm việc sạch sẽ
            self.save_session()
            if self.tasks:
                self.select_task(0)
                return True
        except Exception as e:
            print(f"[TaskListComponent] Load session failed: {e}")
        return False

    def clear_session(self):
        """Xóa bớt file session cache"""
        session_file = self.get_session_file()
        if os.path.exists(session_file):
            try:
                os.remove(session_file)
            except Exception:
                pass
