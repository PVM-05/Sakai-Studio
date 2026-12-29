"""Inspector for source edits. Keep OCR coordinates and timings in source space."""
from dataclasses import replace
from pathlib import Path
from copy import deepcopy

from PySide6.QtCore import QEvent, Qt, QSignalBlocker
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (ScrollArea, PushButton, PrimaryPushButton, StrongBodyLabel,
                            BodyLabel, CheckBox, Slider, SpinBox, InfoBar)

from src.core.video_cuts import Shot, edit, splice, export_sequence
from .sequence import Sequence


class VideoInspector(ScrollArea):
    def __init__(self, workspace):
        self.space = workspace
        self.home = h = workspace.home
        super().__init__(h)
        self.player = h.video_display_component
        self.slider = self.player.video_slider
        self.ruler = h.timeline.ruler
        self.states = {}
        self.was_active = False
        self.path = self.drag = self.press = None
        self.job = False
        self.shots, self.history, self.index = [], [], 0
        self.setWidgetResizable(True)
        self.enableTransparentBackground()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        self.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 12, 12)
        layout.setSpacing(7)

        def row():
            line = QHBoxLayout()
            line.setSpacing(4)
            layout.addLayout(line)
            return line

        def button(line, label, action):
            b = PushButton(label, page)
            b.clicked.connect(action)
            line.addWidget(b)
            return b

        title = row()
        self.title = StrongBodyLabel("Video", page)
        title.addWidget(self.title, 1)
        button(title, "Về công cụ", self.leave)
        self.info = BodyLabel(page)
        layout.addWidget(self.info)
        cuts = row()
        self.split = button(cuts, "Tách", lambda: self.apply("split"))
        self.join = button(cuts, "Ghép", lambda: self.apply("join"))
        self.remove = button(cuts, "Bỏ", lambda: self.apply("delete"))
        self.join.setToolTip("Ghép với đoạn liền sau có cùng thiết lập")
        self.split.setToolTip("Tách tại vạch phát")
        self.undo = button(cuts, "Hoàn tác", self.restore)
        head = row()
        head.addWidget(StrongBodyLabel("Biến đổi", page), 1)
        button(head, "Đặt lại", self.reset)
        self.fields = {}
        for key, name, low, high in (("zoom","Tỷ lệ %",25,300), ("x","X %",-100,100),
                                     ("y","Y %",-100,100), ("angle","Xoay °",-180,180),
                                     ("gain","Âm %",0,200)):
            line = row()
            label = BodyLabel(name, page)
            label.setFixedWidth(56)
            line.addWidget(label)
            bar, spin = Slider(Qt.Horizontal, page), SpinBox(page)
            spin.setFixedWidth(134)
            for control in (bar, spin):
                control.setAccessibleName(name)
                control.setRange(low, high)
                control.valueChanged.connect(lambda value, k=key: self.adjust(k, value))
            line.addWidget(bar, 1)
            line.addWidget(spin)
            self.fields[key] = (bar, spin)
        self.sequence = Sequence(self)
        self.export = PrimaryPushButton("Xuất timeline MP4", page)
        self.export.clicked.connect(self.choose)
        layout.insertWidget(3, self.export)
        self.auto = CheckBox("Quét và xóa chữ ở nguồn chưa duyệt",page)
        self.auto.setToolTip("Chỉ tự quét khi nguồn chưa có danh sách chữ. Các dòng đã đặt Giữ không bị xóa.")
        layout.insertWidget(4,self.auto)
        note = BodyLabel("Áp dụng chữ và âm thanh đã chỉnh trước khi ghép. Kéo video từ Tệp nguồn vào timeline để nối thêm.", page)
        workspace.editor.taskEnded.connect(self.finished)
        workspace.editor.progress.connect(self.progress)
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()
        h.right_pane.addWidget(self)
        h.right_pane.currentChanged.connect(self.refresh)
        workspace.type_button.clicked.connect(self.leave)
        self.ruler.installEventFilter(self)
        h.video_display.installEventFilter(self)
        self.ruler.clip_pressed.connect(lambda *_: self.leave())
        self.slider.valueChanged.connect(self.follow)
        self.player.cut_preview = self
        workspace.editor.canvas.backgroundClicked.connect(self.open_current)

    def sync(self, path):
        key = (str(path), self.slider.maximum()) if path and self.slider.maximum() > 1 else None
        if key == self.path:
            return
        self.leave()
        self.path = key
        self.shots, self.history = self.states.setdefault(key, ([Shot(0,key[1])] if key else [], []))
        self.index = 0
        self.refresh()

    def load(self, shots):
        self.shots[:] = shots
        self.history.clear()
        self.index = 0
        self.refresh()

    def leave(self):
        self.sequence.engaged = False
        if self.drag:
            self.shots[:] = self.drag[2]
        self.drag = self.press = None
        if self.home.right_pane.currentWidget() is self:
            self.home.right_pane.setCurrentWidget(self.home.inspector)
            self.space._show_canvas()

    def active(self):
        return self.home.right_pane.currentWidget() is self and bool(self.shots)

    def open_current(self):
        if self.path:
            self.select(self.at(self.slider.value()-1))

    def at(self, frame):
        return next((i for i,s in enumerate(self.shots) if s.start <= frame < s.stop), -1)

    def select(self, i):
        if i < 0 or self.home._is_processing or self.space.editor.stop is not None:
            return
        self.home.btn_preview_focus.setChecked(False)
        self.home.btn_media.setChecked(False)
        self.index = i
        self.home.right_pane.setCurrentWidget(self)
        self.player.show_overlay(False)
        self.refresh()

    def next_frame(self, value):
        if self.sequence.engaged:
            s = self.sequence.current
            return value if s.start < value <= s.stop else s.start+1
        if not self.active() or self.at(value-1) >= 0:
            return value
        return next((s.start+1 for s in self.shots if s.start >= value), None)

    def follow(self, value):
        if self.sequence.engaged:
            self.sequence.tick()
            self.update_actions()
            return
        if self.active() and self.drag is None:
            i = self.at(value-1)
            if i >= 0 and i != self.index:
                self.index = i
                self.refresh()
            else:
                self.update_actions()

    def update_actions(self):
        seq = self.sequence
        items,i = (seq.items,seq.index) if seq.engaged and seq.items else (self.shots,self.index)
        s = items[i]
        self.split.setEnabled(s.start < self.slider.value()-1 < s.stop)
        self.remove.setEnabled(len(items)>1)
        self.join.setEnabled((splice(items,i,"join") if seq.engaged else edit(items,i,"join",0,self.path[1])) != items)
        self.undo.setEnabled(bool(seq.history if seq.engaged else self.history))
        project = self.space.project
        if seq.engaged:
            for control in (project.snap,project.sound,project.separate,project.srt,project.music,
                            project.voice,project.timeline.lane_toggle,project.timeline.readout):
                control.hide()
        project.save.show()
        for tool, control in ((project.cut,self.split),(project.delete,self.remove),(project.undo,self.undo)):
            tool.show()
            tool.setEnabled(control.isEnabled())

    def refresh(self):
        seq = self.sequence
        if not self.active() and not seq.switching:
            seq.engaged = False
        seq.redraw()
        root = self.ruler.view.scene
        root.setProperty("shots", [dict(start=s.start, stop=s.stop, previous=self.shots[i-1].stop if i else 0)
                                   for i,s in enumerate(self.shots)])
        root.setProperty("activeShot", self.index if self.active() else -1)
        if self.was_active != self.active():
            self.was_active = self.active()
            h, space = self.home, self.space
            editing = not h.btn_preview_focus.isChecked() and not self.was_active
            h.setting_interface.tools_card.setVisible(editing and not space.text_goal and h.current_frame is not None)
            space.editor.tools.setVisible(editing and space.text_goal and bool(space.editor.path) and not space.type_button.isChecked())
            h.status_bar_card.setVisible(not self.was_active and not h.btn_preview_focus.isChecked() and (not h._show_media_sidebar or h.current_frame is not None))
            h.timeline.show_region_tools(not space.text_goal and not self.was_active)
            self.player.set_regions_enabled(not space.text_goal and not self.was_active)
            h.video_display.frame.shot = None
            self.player.update_preview_with_rect(draw_selection=not self.was_active)
            space._show_canvas()
            if not self.was_active:
                space._sync_timeline_cues()
        frame = self.home.video_display.frame
        frame.shot = (seq.current if seq.engaged else self.shots[self.index]) if self.active() else None
        frame.update()
        if not self.active():
            return
        s = frame.shot
        if seq.engaged:
            self.title.setText(f"Bản dựng   ·   {seq.index+1}/{len(seq.items)}")
            duration = seq.duration
        else:
            self.title.setText(f"Video   ·   {self.index+1}/{len(self.shots)}")
            duration = sum(c.stop-c.start for c in self.shots)/(self.player.fps or 30)
        if not self.job:
            self.export.setText("Xuất timeline MP4" if seq.engaged else "Xuất video MP4")
        self.info.setText(f"Khung {s.start+1} – {s.stop}    ·    Tổng {duration:.2f} s")
        self.info.setToolTip(str(self.path[0]))
        for k, controls in self.fields.items():
            for w in controls:
                with QSignalBlocker(w):
                    w.setValue(getattr(s,k))
        self.update_actions()

    def commit(self, updated, seek=None):
        if updated != self.shots:
            self.history.append((self.shots.copy(), self.index))
            del self.history[:-100]
            self.shots[:] = updated
            self.index = min(self.index,len(updated)-1)
            if self.space.text_goal:
                self.space.editor.dirty = True
        if seek is not None:
            self.slider.setValue(seek+1)
        self.refresh()

    def adjust(self, key, value):
        if self.sequence.engaged:
            self.sequence.style(**{key:value})
            return
        if self.active():
            updated = self.shots.copy()
            updated[self.index] = replace(updated[self.index], **{key:value})
            self.commit(updated)

    def reset(self):
        if self.sequence.engaged:
            self.sequence.style(zoom=100,x=0,y=0,angle=0,gain=100)
            return
        s = self.shots[self.index]
        updated = self.shots.copy()
        updated[self.index] = Shot(s.start,s.stop)
        self.commit(updated)

    def apply(self, op):
        if self.sequence.engaged:
            self.sequence.change(op,self.slider.value()-1)
            return
        frame = self.slider.value()-1
        updated = edit(self.shots,self.index,op,frame,self.path[1])
        if op == "delete":
            frame = updated[min(self.index,len(updated)-1)].start
        self.commit(updated)
        self.slider.setValue(frame+1)
        self.follow(frame+1)

    def restore(self):
        if self.sequence.engaged:
            self.sequence.undo()
            return
        if self.history:
            shots,self.index = self.history.pop()
            self.shots[:] = shots
            if self.space.text_goal:
                self.space.editor.dirty = True
            self.slider.setValue(shots[self.index].start+1)
            self.refresh()

    def eventFilter(self, obj, ev):
        if not hasattr(self, "ruler") or obj not in (self.ruler, self.home.video_display):
            return super().eventFilter(obj, ev)
        if not self.path or self.home._is_processing or self.space.editor.stop is not None or not self.slider.isEnabled():
            return False
        kind = ev.type()
        if kind not in (QEvent.MouseButtonPress,QEvent.MouseMove,QEvent.MouseButtonRelease):
            return False
        pos = ev.position()
        if obj is self.home.video_display:
            if self.active():
                return True
            if self.player.compare_mode or self.player.draw_mode == "brush":
                return False
            if kind == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
                self.press = pos
            if kind == QEvent.MouseButtonRelease and self.press is not None:
                point, self.press = self.press, None
                if (point-pos).manhattanLength() < 3:
                    self.open_current()
            return False
        r = self.ruler
        x = pos.x()
        if self.drag:
            i,op,original = self.drag
            frame = r.frame_at(x)
            if op == "move":
                target = self.at(frame)
                if kind == QEvent.MouseButtonRelease:
                    self.drag = None
                    if target >= 0 and i != target:
                        pieces = self.sequence.source_items()
                        self.sequence.commit(splice(pieces,i,"move",target),target)
                    else:
                        self.slider.setValue(frame+1)
                else:
                    r.setCursor(Qt.ClosedHandCursor)
                return True
            updated = edit(original,i,op,frame+(op=="right"),self.path[1])
            s = updated[i]
            seek = s.start if op=="left" else s.stop-1
            if kind == QEvent.MouseButtonRelease:
                self.drag = None
                self.shots[:] = original
                self.commit(updated,seek)
            else:
                self.shots[:] = updated
                self.slider.setValue(seek+1)
                self.refresh()
            return True
        top = 22 + r.CUE_HEIGHT*(bool(r.cues)+bool(r.translations))
        if not top <= pos.y() < top+r.SOURCE_HEIGHT-23 or ev.modifiers() & Qt.ShiftModifier:
            return False
        scale = (r.width()-12)/(self.path[1]-1)
        frame = r.frame_at(x)
        for i,s in enumerate(self.shots):
            a,b = 6+s.start*scale,6+min(s.stop,self.path[1]-1)*scale
            if not a <= x <= b:
                continue
            edge = min(7,(b-a)/3)
            op = "left" if x-a < edge else "right" if b-x < edge else None
            if kind == QEvent.MouseMove and not ev.buttons():
                r.setCursor(Qt.SizeHorCursor if op else Qt.PointingHandCursor)
                return True
            if kind == QEvent.MouseButtonPress and ev.button()==Qt.LeftButton:
                if self.player.is_playing:
                    self.player.toggle_play_pause()
                self.select(i)
                if op or (len(self.shots)>1 and not self.sequence.items):
                    if not op:
                        self.slider.setValue(min(s.stop-1,max(frame,s.start))+1)
                    self.drag = i,op or "move",self.shots.copy()
                    return True
                self.slider.setValue(min(s.stop-1,max(frame,s.start))+1)
            break
        return False

    def edited(self):
        return bool(self.path and self.shots != [Shot(0,self.path[1])])

    def choose(self):
        if self.job:
            self.space.editor._cancel()
            return
        if not self.path or self.space.editor.stop is not None or self.home._is_processing:
            return
        dest,_ = QFileDialog.getSaveFileName(self,"Xuất video",str(Path(self.path[0]).with_suffix(".sakai.mp4")),"MP4 (*.mp4)")
        if dest:
            self.render(Path(dest))

    def settings(self, items):
        from src.desktop.ui.dynamic_text_interface import MODELS
        from src.core.audio_stems import StemMix
        from src.core.timeline_edit import Clip
        e = self.space.editor
        result = {}
        for s in items:
            if s.source in result:
                continue
            path = s.source
            model = e._model()
            tracks = []
            if e.source_path and Path(e.source_path) == Path(s.source):
                path = e.path
                tracks = e.processing_tracks()
            else:
                for key,(stored,background,mode,_) in e.sessions.items():
                    if Path(key)==Path(s.source):
                        tracks,path,model = stored,background,MODELS[mode]
                        break
            state = self.space.project.sessions.get(Path(s.source))
            plan = state.plan if state else None
            if state and state.stems:
                plan = StemMix(*state.stems,plan if plan is not None else [Clip(0,s.total,0,"")],
                               state.mute_voice,state.mute_bed)
            scan = dict(scope=e._scope(),protect_corner=e.corner.isChecked()) if self.auto.isChecked() else None
            if model=="overlay" and ((scan and not any(t.action!="protect" for t in tracks)) or any(t.action=="erase" for t in tracks)):
                model = "compact"
            opts = dict(stabilize=e.stabilize.isChecked(),careful=e._careful(),sharp=e._sharp())
            result[s.source] = deepcopy((path,tracks,model,plan,scan,opts))
        return result

    def render(self, dest):
        if self.job or self.space.editor.stop is not None:
            return
        if dest.suffix.lower() != ".mp4" or dest.exists():
            InfoBar.warning("Chọn tên MP4 mới", "Không ghi đè tệp đã có.", parent=self.home)
            return
        items = list(self.sequence.items) if self.sequence.engaged else self.sequence.source_items()
        options = self.settings(items)
        self.job = True
        for control in self.widget().findChildren(QWidget):
            if control.parent() == self.widget() and control != self.export:
                control.setEnabled(False)
        self.export.setText("Hủy xuất MP4")
        self.space.editor._run("export",lambda stop,report: export_sequence(items,options,dest,stop,report))

    def progress(self, n, text):
        if self.job:
            self.info.setText(text[:42])
            self.info.setToolTip(text)

    def finished(self, task, value, error):
        if self.job and task=="export":
            self.job = False
            for control in self.widget().findChildren(QWidget):
                if control.parent() == self.widget():
                    control.setEnabled(True)
            self.refresh()
            if error and error != "cancel":
                InfoBar.error("Không xuất được video",error,parent=self.home)
            elif value:
                self.home.last_output_path = str(value)
                self.home.btn_open_last_output.setEnabled(True)
                InfoBar.success("Đã xuất video",Path(value).name,parent=self.home)
