# EN: Common screen for every way of removing text: by region, automatic, and moving text.
# VI: Màn hình chung cho mọi cách xóa chữ: theo vùng, tự động và chữ chuyển động.
"""Màn hình Xóa phụ đề: một video, một hàng đợi và một nút Chạy cho mọi mục tiêu."""
import time
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget, QSizePolicy
from qfluentwidgets import (CaptionLabel, ComboBox, InfoBar, MessageBox, ScrollArea,
                            TogglePushButton, PushButton, PrimaryPushButton)

from src.core.config import config
from src.core.dynamic_text import Track
from src.core.tools.common_tools import is_image_file
from src.desktop.ui.component.inspector import RemovalInspector
from src.desktop.ui.component.design import StudioPanel, caption
from src.desktop.ui.component.task_list_component import TaskStatus
from src.desktop.ui.dynamic_text_interface import DynamicTextInterface
from src.desktop.ui.home_interface import HomeInterface
from src.desktop.ui.translation_interface import load_translation_api_config

REGION, ERASE, TRANSLATE = range(3)


# EN: Combines one video, one queue and one Run button, whichever removal method is selected.
# VI: Gộp một video, một hàng đợi và một nút Chạy cho mọi cách xóa.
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
        self.extractions = {}
        self._audio_source = None
        self.queue = []       # Các video còn lại của lượt chạy
        self.running = None   # Video đang được chạy, khác với quét hoặc xem trước
        self.results = []
        self.api = None

        self.goal_card = card = StudioPanel(home)
        body = QVBoxLayout(card)
        body.setContentsMargins(10, 8, 10, 8)
        body.setSpacing(4)
        self.goal = RemovalInspector(card)
        body.addWidget(self.goal)
        settings = home.setting_interface
        settings.ai_form.setRowVisible(settings.subtitle_detect_model_combo, False)
        settings.basic_form.setRowVisible(settings.ocr_language_combo, False)
        self.hint = caption(parent=card, tone="accent")
        body.addWidget(self.hint)
        home.right_layout.insertWidget(0, card)

        self.text_scroll = ScrollArea(home)
        self.text_scroll.setWidget(editor.panel)
        self.text_scroll.setWidgetResizable(True)
        self.text_scroll.setMinimumHeight(112)
        self.text_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.text_scroll.enableTransparentBackground()
        home.right_layout.insertWidget(2, self.text_scroll, 2)

        self.type_button = TogglePushButton("Văn bản",home)
        self.type_button.setEnabled(False)
        self.type_button.setToolTip("Thêm, sửa hoặc xóa hộp chữ trên video")
        home.header.actions.insertWidget(0,self.type_button)
        self.type_scroll = ScrollArea(home)
        self.type_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.type_scroll.setWidgetResizable(True)
        self.type_scroll.enableTransparentBackground()
        self.type_panel = StudioPanel(home)
        self.type_layout = QVBoxLayout(self.type_panel)
        self.type_layout.setContentsMargins(10,8,10,8)
        self.new_text = PrimaryPushButton("+ Thêm chữ tại đầu phát",self.type_panel)
        self.new_text.clicked.connect(self._insert_title)
        self.type_layout.addWidget(self.new_text)
        self.titles = ComboBox(self.type_panel)
        self.titles.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.titles.setPlaceholderText("Chọn hộp chữ")
        self.titles.currentIndexChanged.connect(self._pick_title)
        self.type_layout.addWidget(self.titles)
        self.title_rows = []
        self.title_actions = QWidget(self.type_panel)
        actions = QHBoxLayout(self.title_actions)
        actions.setContentsMargins(0,0,0,0)
        self.duplicate_text = PushButton("Nhân đôi", self.title_actions)
        self.delete_text = PushButton("Xóa hộp chữ", self.title_actions)
        self.delete_text.setToolTip("Xóa cả hộp chữ (Delete khi chọn trên video). Bấm Hoàn tác trên timeline để khôi phục.")
        self.duplicate_text.clicked.connect(self._duplicate_title)
        self.delete_text.clicked.connect(self._delete_title)
        actions.addWidget(self.duplicate_text)
        actions.addWidget(self.delete_text)
        self.type_layout.addWidget(self.title_actions)
        self.title_hint = CaptionLabel("Kéo hộp để di chuyển, kéo góc để đổi kích thước. "
                                       "Nhấp đúp để sửa. Kéo hai mép trên timeline để đổi thời lượng.", self.type_panel)
        self.title_hint.setWordWrap(True)
        self.type_layout.addWidget(self.title_hint)
        editor.canvas.editRequested.connect(self._edit_title)
        self.type_layout.addStretch()
        self.type_scroll.setWidget(self.type_panel)
        self.type_scroll.hide()
        home.right_layout.insertWidget(2,self.type_scroll,2)
        self.type_button.toggled.connect(self._toggle_type)
        home.toggle_buttons_signal.connect(lambda enabled: self.type_button.setEnabled(enabled and bool(self.home.current_video_path)))

        view = home.video_display_component
        view.set_overlay(editor.canvas)
        view.playback_filter = editor.canvas.playback_image
        view.shortcut_delete_selection.activated.connect(self._delete_focused_title)
        self.run_label = home.run_button.text()
        home.left_layout.insertWidget(1, editor.tools)
        home.summary_row.insertWidget(1, editor.status, 1)
        home.status_card_layout.insertWidget(1, editor.bar)
        self.remaining = CaptionLabel(home)
        self.remaining.hide()
        home.summary_row.insertWidget(2, self.remaining)
        # Nút của phần bám chữ đứng cạnh nút cùng vai trò, mỗi lúc chỉ một nút hiện
        home.summary_row.insertWidget(home.summary_row.indexOf(home.mask_preview_button)+1, editor.preview)
        home.summary_row.insertWidget(home.summary_row.indexOf(editor.preview), editor.motion)
        editor.slider.hide()
        # Bảng chữ không có thanh cuộn ngang nên cột phải phải đủ rộng cho cả hai bảng
        column = home.right_layout.parentWidget()
        column.setMinimumWidth(max(column.minimumWidth(), editor.panel.minimumSizeHint().width() + 8))

        home.run_button.clicked.disconnect()
        home.run_button.clicked.connect(self.run)
        home.stop_button.clicked.disconnect()
        home.stop_button.clicked.connect(self.stop)
        self.goal.currentIndexChanged.connect(self._goal_changed)
        home.task_list_component.task_selected.connect(lambda *_: self._sync_video())
        home.task_list_component.task_deleted.connect(lambda *_: self._sync_video())
        view.protected_areas_changed.connect(lambda *_: self._inherit_protection())
        view.video_slider.valueChanged.connect(self._follow_player)
        editor.slider.valueChanged.connect(self._follow_editor)
        editor.tracksChanged.connect(self._sync_timeline_cues)
        editor.reviewFilterChanged.connect(self._sync_timeline_cues)
        editor.translationRequested.connect(lambda: self.goal.setCurrentIndex(TRANSLATE))
        editor.table.itemSelectionChanged.connect(self._sync_timeline_cues)
        home.timeline.cue_clicked.connect(self._pick_cue)
        home.timeline.lane_toggle.toggled.connect(self._sync_timeline_cues)
        editor.progress.connect(self._show_remaining)
        editor.busyChanged.connect(self._busy)
        config.subtitleDetectMode.valueChanged.connect(editor._sync)
        home.toggle_buttons_signal.connect(self.goal.setEnabled)
        home.preview_focus_changed.connect(self._sync_clip_tools)
        editor.taskEnded.connect(self._task_ended)
        from src.desktop.ui.component.timeline_project import TimelineProject
        self.project = TimelineProject(self)
        from src.desktop.ui.component.video_inspector import VideoInspector
        self.video = VideoInspector(self)
        home.shelf.scene.choose.connect(self._choose_tool)
        home.details.scene.openProject.connect(self.project.open.click)
        home.details.scene.configure.connect(lambda: home.right_pane.setCurrentWidget(home.inspector))
        self._goal_changed()

    # Mục tiêu và phần hiển thị

    @property
    def text_goal(self):
        return self.goal.currentIndex() != REGION

    def _choose_tool(self, index):
        home = self.home
        if self.editor.stop is not None or home._is_processing or home.current_frame is None:
            return
        if index and not self.type_button.isEnabled():
            return
        home.btn_media.setChecked(False)
        home.right_pane.setCurrentWidget(home.inspector)
        self.type_button.setChecked(False)
        self.goal.setCurrentIndex((REGION, ERASE, TRANSLATE, ERASE, TRANSLATE)[index])
        if index == 2:
            self.type_button.setChecked(True)
        elif index == 1 and not self.project.session.stems and self.editor.path:
            self.project.separate.click()
        elif index == 3 and self.editor.path:
            self.editor.scan_btn.click()

    def _sync_titles(self):
        e = self.editor
        self.title_rows = [i for i,t in enumerate(e.tracks) if t.caption_only and t.windows != []]
        labels = [f"{j+1}.  {e.tracks[i].vi[:28] or '(trống)'}" for j,i in enumerate(self.title_rows)]
        with QSignalBlocker(self.titles):
            if labels != [self.titles.itemText(i) for i in range(self.titles.count())]:
                self.titles.clear()
                self.titles.addItems(labels)
            current = e.canvas.selected
            self.titles.setCurrentIndex(self.title_rows.index(current) if current in self.title_rows else -1)
        self.titles.setVisible(bool(labels))
        self.title_actions.setVisible(current in self.title_rows)

    def _pick_title(self, index):
        if 0 <= index < len(self.title_rows) and self.editor.stop is None:
            row = self.title_rows[index]
            self.editor._select(row)
            self.project.select("translation", row)
            self._edit_title()

    def _edit_title(self):
        e = self.editor
        if e.stop is not None or not e._current() or e._current().action != "replace":
            return
        self.type_button.setChecked(True)
        self._sync_titles()
        self.type_scroll.ensureWidgetVisible(e.vi)
        e.vi.setFocus()
        e.vi.selectAll()

    def _delete_title(self):
        self.project.remove_title(self.editor.canvas.selected)

    def _delete_focused_title(self):
        if self.type_button.isChecked() and self.editor.canvas.hasFocus():
            self._delete_title()

    def _duplicate_title(self):
        e = self.editor
        track = e._current()
        if e.stop is not None or not track or not track.caption_only:
            return
        title = deepcopy(track)
        height = e.raw.shape[0]
        q = title.samples[title.start]
        step = min(height*.18, q[:,1].max()-q[:,1].min()+height*.02)
        offset = step if q[:,1].max()+step < height else -min(step, q[:,1].min())
        for quad in title.samples.values():
            quad[:,1] += offset
        self._append_title(title, e.index)

    def _insert_title(self):
        e = self.editor
        if not e.path or e.stop is not None:
            return
        import numpy as np
        h,w = e.raw.shape[:2]
        player = self.home.video_display_component
        if player.is_playing:
            player.toggle_play_pause()
        start = min(e.total-1, max(0, player.video_slider.value()-1))
        end = min(e.total-1, start+max(1,round(3*e.fps))-1)
        # Scatter simultaneous titles so the new one does not cover the previous one.
        occupied = [t for t in e.tracks if t.caption_only and any(
            a <= start < b for a,b,_ in self.project.windows(t))]
        y = (.43, .61, .25, .79, .07)[len(occupied) % 5]
        q = np.float32([[.26*w,y*h],[.74*w,y*h],[.74*w,(y+.14)*h],[.26*w,(y+.14)*h]])
        title = Track("",{start:q,end:q.copy()},"Văn bản mới","replace",caption_only=True)
        self._append_title(title, start)

    def _append_title(self, title, start):
        e = self.editor
        row = len(e.tracks)
        self.project.replace_titles([*e.tracks,title],row,start)
        e.translation_box.show()
        e._modified()
        self.project.focus = ("translation",row)
        e.status.setText("Kéo hộp để di chuyển. Kéo góc để đổi kích thước.")
        self.type_scroll.verticalScrollBar().setValue(0)
        self._edit_title()

    def _toggle_type(self, show):
        e = self.editor
        if show:
            self.goal.setCurrentIndex(TRANSLATE)
            if not e.path:
                self.type_button.setChecked(False)
                e.status.setText("Quét chữ hoặc khoanh thêm vùng chữ trước khi chọn kiểu.")
                return
            if e.tracks and not e._current():
                current = next((i for i,t in enumerate(e.tracks) if t.start <= e.index <= t.end and t.action == "replace"),None)
                if current is None:
                    current = next((i for i,t in enumerate(e.tracks) if t.action == "replace"),0)
                e._select(current)
            self.type_layout.insertWidget(3,e.translation_box)
            self._sync_titles()
            e.translation_box.setVisible(bool(e.tracks))
            e.style_fold.set_open(True)
            e._render_type()
        else:
            e.edit_layout.addWidget(e.translation_box)
        e.translate.setVisible(not show or e.translate.isEnabled())
        e.canvas.preview_type = show
        e.canvas.clean_layer = e._model() == "overlay"
        e.canvas.refresh()
        e.style_fold.button.setVisible(not show)
        e.translation_box.setVisible(self.goal.currentIndex()==TRANSLATE and (not show or bool(e.tracks)))
        self.goal_card.setVisible(not show)
        self.text_scroll.setVisible(not show and self.text_goal)
        self.type_scroll.setVisible(show)
        self.home.run_button.setText("Xuất video" if show else self.run_label)
        self._sync_clip_tools()
        if show:
            e.status.setText("Xem nhanh kiểu chữ · Bấm Xem kết quả để kiểm tra nền và toàn bộ phụ đề.")
            self.type_scroll.verticalScrollBar().setValue(0)
            if e.tracks:
                e.vi.setFocus()
            else:
                e.status.setText("Thêm chữ ở vị trí hiện tại hoặc quét phụ đề từ video.")

    def _goal_changed(self, *_):
        goal = self.goal.currentIndex()
        text = goal != REGION
        home = self.home
        view = home.video_display_component
        home.settings_scroll.setVisible(not text)
        if goal != TRANSLATE:
            self.type_button.setChecked(False)
        self.text_scroll.setVisible(text and not self.type_button.isChecked())
        home.timeline.show_region_tools(not text)
        home.more_button.set_sources((home.btn_toggle_log,) if text else (home.btn_toggle_log, home.btn_save_config))
        view.set_regions_enabled(not text)
        if text:
            view.set_compare_mode(False)
            self.editor.set_translating(goal == TRANSLATE)
        self._sync_video()

    def _sync_clip_tools(self):
        home, editor = self.home, self.editor
        source = home.current_video_path if home.current_frame is not None else None
        self.type_button.setEnabled(bool(source and not is_image_file(source) and editor.stop is None and not home._is_processing))
        region = not self.text_goal
        home.set_preview_available(bool(source))
        home.shelf.scene.setProperty("ready", bool(source and editor.stop is None and not home._is_processing))
        home.shelf.scene.setProperty("video", self.type_button.isEnabled())
        home.shelf.scene.setProperty("active", 2 if self.type_button.isChecked() else
                                     4 if self.goal.currentIndex() == TRANSLATE else 3 if not region else 0)
        home.timeline.empty_tracks.setEnabled(not source)
        editing = not home.btn_preview_focus.isChecked()
        home.setting_interface.tools_card.setVisible(editing and region and bool(source))
        home.mask_preview_button.setVisible(region and bool(source))
        home.btn_compare_preview.setVisible(region and bool(source) and home.btn_compare_preview.isEnabled())
        # Ảnh chỉ dùng tác vụ theo vùng. Chờ video hợp lệ trước khi hiện các công cụ bám chữ.
        editor.tools.setVisible(editing and not region and bool(editor.path) and not self.type_button.isChecked())
        editor.preview.setVisible(not region and bool(editor.path))
        editor.motion.setVisible(not region and bool(editor.path))
        editor.status.setVisible(not region and bool(editor.path))
        home.status_summary_label.setVisible(region or not editor.path)
        tasks = home.task_list_component.get_all_tasks()
        home.run_button.setEnabled(bool(tasks) if region else any(not task.is_image for task in tasks))
        self.video.sync(source if source and not is_image_file(source) else None)
        home.timeline.set_source(source, home.video_display_component.current_pixmap if source else None)

    def _sync_video(self):
        """Đưa video đang chọn vào phần bám chữ, giữ nguyên vị trí xem."""
        home, editor = self.home, self.editor
        if editor.stop is not None or home._is_processing:
            return
        path = home.current_video_path
        usable = bool(self.text_goal and path and not is_image_file(path))
        if self.type_scroll.isVisible() and (not usable or not editor.source_path or Path(path) != Path(editor.source_path)):
            self.type_button.setChecked(False)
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
        self._sync_clip_tools()
        self._sync_timeline_cues()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "goal"):
            self.editor._fit_track_list()
            self._fit_inspector()

    def _fit_inspector(self):
        reviewing = self.height() < 660 and self.text_goal and bool(self.editor.tracks)
        self.goal.scene.setProperty("reviewing", reviewing)
        if reviewing and self.home.timeline.ruler.speech:
            ruler = self.home.timeline.ruler
            limit = 1 if ruler.bed_height and ruler.translations else 2
            self.editor.table.setFixedHeight(44 * min(limit, max(1, len(self.editor.table.model.order))))

    def attach_extraction(self, path, rows, speech, peaks):
        key = Path(path)
        self.extractions[key] = (rows, speech, peaks)
        self.project.attach(key,rows,speech,peaks)
        if self.home.current_video_path and Path(self.home.current_video_path) == key:
            self._audio_source = None
            self._sync_timeline_cues()

    def review_frame(self, path, frame):
        if not self.home.current_video_path or Path(self.home.current_video_path) != Path(path):
            return
        self.goal.setCurrentIndex(ERASE)
        self._sync_video()
        editor = self.editor
        if not editor.path:
            return
        editor._jump(frame)
        if not editor.tracks and not editor.dirty and editor.scan_btn.isEnabled():
            editor._scan()
        else:
            self._select_at_frame(frame)

    def _select_at_frame(self, frame):
        for row, start, end, _ in reversed(self.home.timeline.ruler.cues):
            if start <= frame <= end:
                self._pick_cue(row)
                return

    def _pick_cue(self, row):
        editor = self.editor
        if editor.stop is not None:
            return
        if not self.text_goal:
            self.goal.setCurrentIndex(ERASE)
        self.project.pick(row)

    @staticmethod
    def _link_captions(rows, tracks):
        # Link only overlapping text. A speech timestamp alone never authorizes erasure.
        def normal(text):
            return "".join(c for c in text.casefold() if c.isalnum())
        candidates = sorted((t.start, i, t.end, normal(t.text)) for i,t in enumerate(tracks)
                            if t.action != "protect" and not t.caption_only and t.text)
        active, linked, cursor = [], {}, 0
        for index, (_, start, end, label) in sorted(enumerate(rows), key=lambda pair: pair[1][1]):
            while cursor < len(candidates) and candidates[cursor][0] <= end:
                active.append(candidates[cursor])
                cursor += 1
            active = [c for c in active if c[2] >= start]
            target = normal(label)
            matches = []
            for a, i, b, text in active:
                if a > end or not target or not text:
                    continue
                score = SequenceMatcher(None, target, text).ratio()
                if min(len(target),len(text)) >= 3 and (target in text or text in target):
                    score = max(score, .8)
                overlap = min(end,b)-max(start,a)+1
                if score >= .6 and overlap >= .25*min(end-start+1,b-a+1):
                    matches.append((score * overlap, i))
            if matches:
                linked[-index-2] = max(matches)[1]
        return linked

    def _sync_timeline_cues(self):
        self._fit_inspector()
        editor = self.editor
        visible = editor.table.model.positions if editor.review_tab else None
        tracks = editor.tracks if self.text_goal and editor.path else ()
        if self.type_button.isChecked():
            self._sync_titles()
            editor.translate.setVisible(editor.translate.isEnabled())
            editor.translation_box.setVisible(bool(tracks))
        self.project.sync(self.home.current_video_path,tracks,visible)
        if self.text_goal and self.video.sequence.items:
            self.home.run_button.setText("Xuất timeline")
        elif not self.home._is_processing:
            self.home.run_button.setText("Xuất video" if self.type_button.isChecked() else self.run_label)
        self._fit_inspector()

    def _show_canvas(self):
        view = self.home.video_display_component
        view.show_overlay(bool(not self.video.active() and self.text_goal and self.editor.path and not view.is_playing))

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
        home.timeline.setEnabled(not busy)
        home.progress_detail_widget.hide()
        home.pause_resume_button.hide()
        home.stop_button.setEnabled(busy or home._is_processing)
        self.goal.setEnabled(not busy)
        self.new_text.setEnabled(not busy)
        self.title_actions.setEnabled(not busy)
        self.titles.setEnabled(not busy)
        self.type_button.setEnabled(not busy and bool(self.editor.path))
        self.started = time.monotonic()
        self.remaining.hide()
        if busy:
            self._show_canvas()

    def _show_remaining(self, done, _message):
        """Ước lượng thời gian còn lại của lượt chạy trọn video."""
        total, elapsed = self.editor.bar.maximum(), time.monotonic()-self.started
        if self.running is None or elapsed < 20 or done < total*.02:
            return
        minutes = max(1, round(elapsed*(total-done)/done/60))
        self.remaining.setText(f"Còn khoảng {minutes//60} giờ {minutes%60} phút" if minutes >= 60 else
                               f"Còn khoảng {minutes} phút")
        self.remaining.show()

    def run(self):
        home, editor = self.home, self.editor
        if not self.text_goal:
            home.run_button_clicked()
            return
        if self.video.sequence.items or self.video.edited():
            seq = self.video.sequence
            if seq.items:
                seq.pick(seq.index)
                if not seq.engaged:
                    return
            else:
                self.video.select(self.video.index)
            self.video.choose()
            return
        tasks = home.task_list_component
        current = tasks.get_task(tasks.get_current_task_index())
        waiting = [task for _, task in tasks.get_pending_tasks()]
        # Video đang mở được chạy trước, và được chạy lại khi vừa sửa danh sách chữ
        if current and (current in waiting or editor.dirty or not waiting):
            waiting = [current] + [task for task in waiting if task is not current]
        if self.type_button.isChecked():
            if not editor.tracks:
                editor._notice("Thêm hộp chữ trước khi xuất video.")
                return
            if any(t.caption_only and not t.vi.strip() for t in editor.tracks):
                editor._notice("Nhập nội dung hoặc xóa hộp chữ trống trước khi xuất.")
                return
        if editor.manual_review.isChecked() or self.type_button.isChecked():
            waiting = [current] if current else []
        waiting = [task for task in waiting if not task.is_image]
        if not waiting:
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
        folder = Path(config.saveDirectory.value) if config.saveDirectory.value else source.parent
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
        self.results.append((status, message))
        self.home.append_output(message)

    def _task_ended(self, name, value, error):
        if name == "scan" and not error and self.editor.path and Path(self.editor.source_path) in self.extractions:
            self._select_at_frame(self.editor.index)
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
            self.home.last_output_path = output
            self.home.btn_open_last_output.setEnabled(True)
            self._inherit_protection()
        self._next()

    def _report(self):
        done = sum(status == TaskStatus.COMPLETED for status, _ in self.results)
        failed = len(self.results)-done
        if failed:
            InfoBar.warning("Xóa phụ đề", f"Xong {done} video, {failed} video bị lỗi. Mở Thêm rồi chọn Xem nhật ký để biết lý do.",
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
