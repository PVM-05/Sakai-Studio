import os
import sys
import tempfile
import json
from pathlib import Path
from enum import Enum, unique
from dataclasses import dataclass
from functools import cached_property

from PySide6.QtWidgets import QWidget, QVBoxLayout, QAbstractItemView, QTableWidgetItem, QHeaderView
from PySide6.QtCore import Qt, Signal, QModelIndex, QUrl, QEvent
from qfluentwidgets import TableWidget, BodyLabel, CaptionLabel, FluentIcon, InfoBar, InfoBarPosition, RoundMenu, Action, TransparentPushButton
from PySide6.QtGui import QColor, QBrush
import platform
import subprocess

from src.desktop.ui.component.design import set_tone, tone_color
from src.core.config import config, tr
from src.core.tools.app_data import data_file, reachable_dir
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

@dataclass
class Task:
    path: str
    name: str
    progress: int
    status: TaskStatus
    options: dict
    # 用于储存只读的输出路径, 在任务完成后设置
    _output_path: str = None
    note: str = ""  # Lý do lỗi của lần chạy gần nhất
    @property
    def output_path(self):
        """获取输出路径"""
        if self._output_path is not None:
            return self._output_path
        # Ổ đĩa đã chọn có thể đã rút ra, khi đó lưu cạnh video gốc
        save_directory = reachable_dir(config.saveDirectory.value, os.path.dirname(self.path))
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
        """判断是否是图片文件"""
        return is_image_file(self.path)


# Alias tương thích ngược cho các bộ kiểm thử và module gọi TaskItem
TaskItem = Task

class TaskListComponent(QWidget):
    """任务列表组件"""
    
    # 定义信号
    task_selected = Signal(int, str)  # 任务被选中时发出信号，参数为任务索引和视频路径
    task_deleted = Signal(int)  # 任务被删除时发出信号，参数为任务索引
    queue_changed = Signal()  # Danh sách, trạng thái hoặc vùng chọn vừa đổi
    selection_applied = Signal(list)  # Phát danh sách chỉ số tác vụ vừa được áp dụng vùng chọn hàng loạt
    
    def __init__(self, parent=None, *, extraction=False):
        super().__init__(parent)
        self._extraction = extraction
        self.setObjectName("TaskListComponent")
        
        # 初始化变量
        self.tasks = []  # 存储任务列表
        self.current_task_index = -1  # 当前选中的任务索引
        
        # 创建布局
        self.__init_widgets()
        
    def __init_widgets(self):
        """初始化组件"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 创建表格
        self.table = TableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels([tr['TaskList']['Name'], tr['TaskList']['Progress'], tr['TaskList']['Status']])
        
        # 设置表格样式
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        
        # 设置列宽模式
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(84)  # Đủ chỗ cho tiêu đề Tiến trình
        header.setSectionResizeMode(0, QHeaderView.Stretch)           # 名称列拉伸填充
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # 进度列自适应内容宽度
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # 状态列自适应内容宽度
        
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        
        # 连接信号
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)
        self.table.clicked.connect(self.on_task_clicked)
        self.table.currentCellChanged.connect(self._on_current_cell_changed)

        self.empty_state_label = CaptionLabel("Hàng đợi trống. Thả một hoặc nhiều video vào đây.", self)
        self.empty_state_label.setAlignment(Qt.AlignCenter)
        self.empty_state_label.setWordWrap(True)
        self.empty_state_label.setMargin(14)
        set_tone(self.empty_state_label, "muted")
        
        self.setAcceptDrops(True)
        self.table.setAcceptDrops(True)
        self.table.installEventFilter(self)
        if hasattr(self.table, 'viewport') and self.table.viewport():
            self.table.viewport().installEventFilter(self)

        layout.addWidget(self.table, 1)
        layout.addWidget(self.empty_state_label, 1)
        self._sync_empty_state()

    def _sync_empty_state(self):
        has_rows = len(self.tasks) > 0
        if hasattr(self, 'empty_state_label'):
            self.empty_state_label.setVisible(not has_rows)
            self.table.setVisible(has_rows)

    def eventFilter(self, watched, event):
        if self.acceptDrops() and watched in (self.table, getattr(self.table, 'viewport', lambda: None)()):
            if event.type() == QEvent.DragEnter:
                self.dragEnterEvent(event)
                return event.isAccepted()
            elif event.type() == QEvent.DragMove:
                self.dragMoveEvent(event)
                return event.isAccepted()
            elif event.type() == QEvent.Drop:
                self.dropEvent(event)
                return event.isAccepted()
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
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
        mime = event.mimeData()
        if mime and hasattr(mime, 'hasUrls') and mime.hasUrls():
            was_empty = (len(self.tasks) == 0 or self.current_task_index < 0)
            added_any = False
            for url in mime.urls():
                p = os.path.abspath(os.path.normpath(url.toLocalFile())) if url.toLocalFile() else ""
                if p and (is_video_file(p) or is_image_file(p)):
                    self.add_task(p)
                    added_any = True
            if added_any:
                if was_empty and self.tasks:
                    self.select_task(0)
                event.acceptProposedAction()
                return
        super().dropEvent(event)
        
    def add_task(self, video_path):
        """添加任务到列表
        
        Args:
            video_path: 视频文件路径
        """
        # 覆盖相同路径的任务
        row = self.find_task_index_by_path(video_path)
        if row >= 0 and not self.delete_task(row):
            return False

        # 获取文件名
        file_name = os.path.basename(video_path)
        
        # Kế thừa vùng chọn từ video trước. Đoạn A-B tính theo khung hình của riêng từng video nên không kế thừa
        default_options = {}
        if self.tasks:
            current_idx = self.get_current_task_index()
            ref_task = self.tasks[current_idx] if current_idx >= 0 else self.tasks[-1]
            if TaskOptions.SUB_AREAS.value in ref_task.options:
                default_options[TaskOptions.SUB_AREAS.value] = list(ref_task.options[TaskOptions.SUB_AREAS.value])
            if TaskOptions.PROTECTED_AREAS.value in ref_task.options:
                default_options[TaskOptions.PROTECTED_AREAS.value] = list(ref_task.options[TaskOptions.PROTECTED_AREAS.value])

        # 添加到任务列表
        task = Task(
            path=video_path,
            name=file_name,
            progress=0,
            status=TaskStatus.PENDING,
            options=default_options,
        )
        self.tasks.append(task)
        
        # 更新表格
        row = len(self.tasks) - 1
        self.table.setRowCount(len(self.tasks))
        
        item0 = QTableWidgetItem(file_name)
        item1 = QTableWidgetItem("0%")
        item2 = QTableWidgetItem(TaskStatus.PENDING.value)
        
        # 设置文件名单元格的省略模式为中间省略
        item0.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        item0.setToolTip(video_path)  # 设置完整路径为工具提示
        # 设置表格的文本省略模式
        self.table.setTextElideMode(Qt.ElideMiddle)
        
        item1.setTextAlignment(Qt.AlignCenter)
        item2.setTextAlignment(Qt.AlignCenter)
        
        self.table.setItem(row, 0, item0)
        self.table.setItem(row, 1, item1)
        self.table.setItem(row, 2, item2)
        
        # 滚动到最新添加的行
        self.table.scrollToBottom()
        self._sync_empty_state()
        self.save_session()
        return True

    def add_tasks(self, video_paths):
        """Thêm hàng loạt tác vụ vào danh sách."""
        if not video_paths:
            return False
        for vp in video_paths:
            self.add_task(vp)
        return True
        
    def update_task_progress(self, index, progress):
        """更新任务进度
        
        Args:
            index: 任务索引
            progress: 进度值(0-100)
        """
        if 0 <= index < len(self.tasks):
            self.tasks[index].progress = progress
            
            # 更新进度单元格
            progress_item = self.table.item(index, 1)
            if progress_item:
                progress_item.setText(f"{progress}%")
            
            # 如果是当前处理的任务，滚动到可见区域
            if index == self.current_task_index:
                self.table.scrollTo(self.table.model().index(index, 0))
                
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
                status_item.setText(status_map.get(status, status.value))
                if status in (TaskStatus.PENDING, TaskStatus.PROCESSING):
                    self.set_task_note(index, "")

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

            if index == self.current_task_index:
                self.table.scrollTo(self.table.model().index(index, 0))

            self.save_session()
    
    def get_pending_tasks(self):
        """获取所有待处理的任务
        
        Returns:
            list: 待处理任务列表，每项为 (索引, 任务) 元组
        """
        return [(i, task) for i, task in enumerate(self.tasks) if task.status == TaskStatus.PENDING]
    
    def get_all_tasks(self):
        """获取所有任务
        
        Returns:
            list: 所有任务列表
        """
        return self.tasks

    def get_task(self, index):
        """获取指定索引的任务

        Args:
            index: 任务索引

        Returns:
            Task: 任务对象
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
        return -1  # 没找到返回-1
        
    def has_areas(self, row):
        """Video đã có vùng hoặc nét cọ của riêng nó."""
        task = self.get_task(row)
        return bool(task and (task.options.get(TaskOptions.SUB_AREAS.value)
                              or task.options.get(TaskOptions.FREEHAND_STROKES.value)))

    def set_task_note(self, row, note):
        """Ghi lý do vào ô trạng thái, xem được khi di chuột tới."""
        item = self.table.item(row, 2)
        if item and 0 <= row < len(self.tasks):
            self.tasks[row].note = note
            item.setToolTip(note)

    def apply_selection_to_pending_tasks(self, source_row: int, only_missing: bool = False) -> int:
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
            if i != source_row and t.status == TaskStatus.PENDING and not (only_missing and self.has_areas(i)):
                t.options[TaskOptions.SUB_AREAS.value] = copy.deepcopy(list(sub_areas))
                t.options[TaskOptions.FREEHAND_STROKES.value] = copy.deepcopy(list(freehand))
                t.options[TaskOptions.PROTECTED_AREAS.value] = copy.deepcopy(list(protected))
                updated_indices.append(i)
        if updated_indices:
            self.save_session()
            self.selection_applied.emit(updated_indices)
        return len(updated_indices)

    def show_context_menu(self, pos):
        """Hiển thị menu chuột phải chuẩn Fluent cho danh sách tác vụ."""
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        row = index.row()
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

        menu.exec(self.table.viewport().mapToGlobal(pos))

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

    def _on_current_cell_changed(self, current_row, current_col, prev_row, prev_col):
        if current_row != prev_row and 0 <= current_row < len(self.tasks):
            if current_row != self.current_task_index:
                self.current_task_index = current_row
                self.task_selected.emit(current_row, self.tasks[current_row].path)

    def on_task_clicked(self, index):
        """Xử lý khi nhấp chuột chọn một tác vụ trong bảng (tránh phát trùng khi vừa chuyển dòng)."""
        row = index.row()
        if 0 <= row < len(self.tasks) and row != self.current_task_index:
            self.current_task_index = row
            self.task_selected.emit(row, self.tasks[row].path)
            
    def set_current_task(self, index):
        """设置当前处理的任务
        
        Args:
            index: 任务索引
        """
        if 0 <= index < len(self.tasks):
            self.current_task_index = index
            self.table.selectRow(index)
            self.table.scrollTo(self.table.model().index(index, 0))
        
    def get_current_task_index(self):
        """获取当前处理的任务索引

        Returns:
            int: 任务索引
        """
        return self.current_task_index
            
    def select_task(self, index):
        """选中指定任务
        
        Args:
            index: 任务索引
        """
        self.set_current_task(index)
        if 0 <= index < len(self.tasks):
            self.task_selected.emit(index, self.tasks[index].path)

    def open_file_location(self, path):
        """打开文件所在位置
        
        Args:
            row: 行索引
            path: 目标路径
        """                
        # 检查视频文件是否存在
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
        """更新任务选项

        Args:
            index: 任务索引
            task_option: 选项名
            value: 选项值
        """
        if 0 <= index < len(self.tasks):
            key = task_option.value if isinstance(task_option, Enum) else task_option
            self.tasks[index].options[key] = value
            self.save_session()

    def get_task_option(self, index, task_option, default=None):
        """获取任务选项
        Args:
            index: 任务索引
            task_option: 选项名
            default: 默认值
        Returns:
            选项值
        """
        if 0 <= index < len(self.tasks):
            key = task_option.value if isinstance(task_option, Enum) else task_option
            return self.tasks[index].options.get(key, default)

    def refresh_table(self):
        """Vẽ lại bảng hàng đợi sau khi sắp xếp lại hoặc tráo đổi vị trí"""
        self.table.setRowCount(len(self.tasks))
        for row, task in enumerate(self.tasks):
            item0 = QTableWidgetItem(task.name)
            item1 = QTableWidgetItem(f"{task.progress}%")
            
            # Lấy trạng thái đã dịch tương ứng
            status_map = {
                TaskStatus.PENDING: tr['TaskList']['Pending'],
                TaskStatus.PROCESSING: tr['TaskList']['Processing'],
                TaskStatus.COMPLETED: tr['TaskList']['Completed'],
                TaskStatus.WARNING: "Cần kiểm tra",
                TaskStatus.FAILED: tr['TaskList']['Failed']
            }
            status_text = status_map.get(task.status, task.status.value)
            item2 = QTableWidgetItem(status_text)
            
            item0.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
            item0.setToolTip(task.path)
            item1.setTextAlignment(Qt.AlignCenter)
            item2.setTextAlignment(Qt.AlignCenter)
            item2.setToolTip(task.note)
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
        movable = (TaskStatus.PENDING, TaskStatus.FAILED)
        if not all(0 <= i < len(self.tasks) and self.tasks[i].status in movable for i in (row, target)):
            return
        self.tasks[row], self.tasks[target] = self.tasks[target], self.tasks[row]
        if self.current_task_index == row:
            self.current_task_index = target
        elif self.current_task_index == target:
            self.current_task_index = row
        self.refresh_table()
        blocked = self.table.blockSignals(True)
        try:
            self.table.selectRow(self.current_task_index if 0 <= self.current_task_index < len(self.tasks) else target)
        finally:
            self.table.blockSignals(blocked)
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
        return str(data_file(f"{name}.json"))

    def save_session(self):
        """Lưu trạng thái danh sách hàng đợi vào cache JSON"""
        self.queue_changed.emit()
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


class SameAreaButton(TransparentPushButton):
    """Chép vùng của video đang mở sang các video đang chờ. Chỉ hiện khi có video chờ dùng vùng khác."""

    def __init__(self, tasks, parent):
        super().__init__(parent)
        self.setText("Dùng vùng này cho cả hàng đợi")
        self.setIcon(FluentIcon.COPY)
        self.setToolTip("Chép vùng đã khoanh sang mọi video đang chờ")
        self.tasks = tasks
        self.clicked.connect(self._apply)
        tasks.queue_changed.connect(self.refresh)
        tasks.task_selected.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        row = self.tasks.get_current_task_index()
        source = self.tasks.get_task(row)
        keys = (TaskOptions.SUB_AREAS.value, TaskOptions.FREEHAND_STROKES.value)

        def areas(task):
            return [[list(area) if isinstance(area, tuple) else area for area in task.options.get(key) or []] for key in keys]

        self.setVisible(self.tasks.has_areas(row) and any(
            areas(task) != areas(source) for _, task in self.tasks.get_pending_tasks() if task is not source))

    def _apply(self):
        count = self.tasks.apply_selection_to_pending_tasks(self.tasks.get_current_task_index())
        self.refresh()
        if count:
            InfoBar.success("Đã chép vùng", f"{count} video đang chờ dùng cùng vùng với video này.",
                            parent=self.window(), duration=3000)
