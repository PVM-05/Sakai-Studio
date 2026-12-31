"""Ripple timeline in seconds, with frame-exact source in/out points."""
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from qfluentwidgets import InfoBar

from src.core.video_cuts import piece, splice
from src.core.tools.common_tools import is_video_file
from src.core.dynamic_text_video import read_frame
from .quick import LibraryCovers, QuickSurface
from .timeline import _TimelineScroll


class Lane(QuickSurface):
    def sizeHint(self):
        return QSize(320, 72)


class Sequence(QObject):
    def __init__(self, panel):
        super().__init__(panel)
        self.v = panel
        self.home = panel.home
        self.bar = self.home.timeline
        self.duration = 0.
        self.items = []
        self.history = []
        self.index = 0
        self.engaged = self.switching = False
        self.drag = None
        self.view = Lane("Sequence.qml",self.bar)
        self.covers = LibraryCovers()
        self.view.engine().addImageProvider("media",self.covers)
        self.scroll = _TimelineScroll(self.view,self.bar)
        self.scroll.hide()
        self.bar.layout().addWidget(self.scroll)
        self.view.installEventFilter(self)
        self.view.setMouseTracking(True)
        self.view.setToolTip("Kéo giữa để đổi thứ tự · Kéo mép để cắt · Ctrl+B để tách")
        self.home.task_list_component.library.scene.dropClip.connect(self.library_drop)
        self.bar.sequence = self
        self.bar.track_scroll.horizontalScrollBar().rangeChanged.connect(self.zoom)

    @property
    def current(self):
        return self.items[self.index]

    def zoom(self, *_):
        if self.items and self.duration:
            self.scroll.set_zoom(self.bar.track_scroll.zoom,self.position()/max(self.duration,.001))

    def position(self):
        return sum(s.duration for s in self.items[:self.index]) + max(0,min(
            self.current.duration,(self.v.slider.value()-1-self.current.start)/self.current.fps))

    def tick(self):
        if self.engaged and self.items:
            t = self.position()
            self.view.scene.setProperty("playhead",t)
            def stamp(seconds):
                minutes, rest = divmod(round(seconds*100),6000)
                return f"{minutes:02d}:{rest//100:02d}.{rest%100:02d}"
            self.v.player.transport.scene.setProperty("sequenceClock",f"{stamp(t)} / {stamp(self.duration)}")
            if self.v.player.is_playing and self.duration:
                self.scroll.follow(t/self.duration)

    def redraw(self):
        root = self.view.scene
        if not self.engaged:
            self.v.player.transport.scene.setProperty("sequenceClock","")
        self.scroll.setVisible(bool(self.items))
        if self.items:
            self.home.run_button.setText("Xuất timeline" if self.v.space.text_goal else self.v.space.run_label)
        self.bar.track_scroll.setVisible(bool(self.v.path) and not self.engaged)
        if not self.items:
            return
        rows = []
        self.duration = 0.
        tasks = self.home.task_list_component
        self.covers.images = dict(tasks.provider.images)
        for s in self.items:
            rows.append(dict(name=Path(s.source).name,at=self.duration,duration=s.duration,
                             cover=tasks.table.covers.get(s.source,"")))
            self.duration += s.duration
        root.setProperty("clips",rows)
        root.setProperty("duration",self.duration)
        root.setProperty("selected",self.index if self.engaged else -1)
        self.tick()

    def library_drop(self, row, x, y):
        tasks = self.home.task_list_component
        point = self.bar.mapFromGlobal(tasks.library.mapToGlobal(QPoint(x,y)))
        if self.bar.rect().contains(point) and 0 <= row < len(tasks.tasks):
            self.add([tasks.tasks[row].path])

    def source_items(self):
        if not self.v.path:
            return []
        path,total = self.v.path
        return [piece(path,total,self.v.player.fps,s) for s in self.v.shots]

    def add(self, paths):
        if self.home._is_processing or self.v.space.editor.stop is not None:
            return
        entries, thumbs = [], {}
        try:
            for path in paths:
                if not is_video_file(str(path)):
                    continue
                path = str(Path(path).resolve())
                image,fps,total = read_frame(path,0)
                if total < 2:
                    raise ValueError("Video cần ít nhất hai khung hình.")
                qimage = QImage(image.data,image.shape[1],image.shape[0],image.strides[0],QImage.Format_BGR888)
                thumbs[path] = QPixmap.fromImage(qimage.scaled(112,68,Qt.KeepAspectRatio,Qt.SmoothTransformation))
                entries.append(piece(path,total,fps))
        except Exception as exc:
            InfoBar.error("Không thêm được video",str(exc),parent=self.home)
            return
        if not entries:
            return
        before = self.items or self.source_items()
        if not self.items and before and before[0].source == entries[0].source:
            entries = before + entries[1:]
            before = []
        for s in entries:
            self.home.task_list_component.add_task(s.source)
            self.home.task_list_component.set_cover(s.source,thumbs[s.source])
        self.commit(before+entries,len(before))

    def commit(self, items, index, frame=None):
        if items != self.items:
            self.history.append((self.items,self.index))
            del self.history[:-100]
            self.items = items
        self.index = index
        self.pick(index,frame)

    def pick(self, i, frame=None):
        if self.switching or self.home._is_processing or self.v.space.editor.stop is not None:
            return
        self.switching = True
        try:
            if self.v.player.is_playing:
                self.v.player.toggle_play_pause()
            s = self.items[i]
            if not self.v.path or Path(self.v.path[0]) != Path(s.source):
                if not Path(s.source).is_file():
                    InfoBar.error("Thiếu video",s.source,parent=self.home)
                    return
                tasks = self.home.task_list_component
                tasks.add_task(s.source)
                tasks.select_task(tasks.find_task_index_by_path(s.source))
            if not self.v.path or Path(self.v.path[0]) != Path(s.source):
                return
            self.index = i
            self.engaged = True
            self.v.select(0)
            self.v.slider.setValue(1+max(s.start,min(s.stop-1,frame if frame is not None else s.start)))
            self.v.refresh()
        finally:
            self.switching = False

    def change(self, op, frame=0):
        result = splice(self.items,self.index,op,frame)
        if result != self.items:
            index = frame if op=="move" else min(len(result)-1,self.index+int(op=="split"))
            self.commit(result,index, result[index].stop-1 if op=="right" else None)

    def style(self, **kw):
        result = self.items.copy()
        result[self.index] = replace(self.current,**kw)
        self.commit(result,self.index,self.v.slider.value()-1)

    def undo(self):
        if self.history:
            self.items,i = self.history.pop()
            self.index = i
            if self.items:
                self.pick(i)
            else:
                self.engaged = False
                self.v.refresh()

    def advance(self):
        self.v.player.toggle_play_pause()
        i = self.index+1
        self.pick(i % len(self.items))
        if i < len(self.items) and self.index == i and self.engaged:
            self.v.player.toggle_play_pause()

    def hit(self,x):
        t = (x-6)/max(1,self.view.width()-12)*self.duration
        for i,s in enumerate(self.items):
            if t < s.duration or i == len(self.items)-1:
                scale = (self.view.width()-12)/self.duration
                threshold = min(7,s.duration*scale/4)
                edge = "left" if t*scale < threshold else "right" if (s.duration-t)*scale < threshold else "move"
                return i,edge,s.start+round(t*s.fps)
            t -= s.duration

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.UngrabMouse and self.drag:
            self.drag = None
            obj.scene.setProperty("moving",-1)
            obj.scene.setProperty("marker",-1)
            obj.scene.setProperty("hint","")
            self.tick()
        if not self.items or self.switching or self.home._is_processing or self.v.space.editor.stop is not None:
            return False
        if ev.type()==QEvent.Wheel and ev.modifiers() & Qt.ControlModifier:
            self.bar._change_zoom(2 if ev.angleDelta().y()>0 else .5)
            self.zoom()
            return True
        if ev.type() not in (QEvent.MouseButtonPress,QEvent.MouseMove,QEvent.MouseButtonRelease):
            return False
        x = ev.position().x()
        i,edge,frame = self.hit(x)
        if ev.type()==QEvent.MouseButtonPress and ev.button()==Qt.LeftButton:
            self.pick(i,frame)
            if self.engaged and self.index==i:
                self.drag = (x,edge,self.current)
            return True
        if not self.drag:
            obj.setCursor(Qt.OpenHandCursor if edge=="move" else Qt.SizeHorCursor)
            return False
        start,op,s = self.drag
        delta = round((x-start)*s.fps*self.duration/max(1,self.view.width()-12))
        target = i if op=="move" else (s.start if op=="left" else s.stop)+delta
        root = self.view.scene
        if ev.type()==QEvent.MouseButtonRelease:
            self.drag = None
            root.setProperty("moving",-1)
            root.setProperty("marker",-1)
            root.setProperty("hint","")
            if abs(x-start)>3:
                self.change(op,target)
        elif abs(x-start)>3:
            root.setProperty("moving",self.index)
            if op=="move":
                insert = i+int(i>self.index)
                at = sum(item.duration for item in self.items[:insert])
                root.setProperty("marker",6+at/self.duration*(obj.width()-12))
                root.setProperty("hint",f"Đưa đến vị trí {i+1}")
            else:
                root.setProperty("marker",x)
                changed = splice(self.items,self.index,op,target)[self.index]
                self.v.slider.setValue(changed.start+1 if op=="left" else changed.stop)
                root.setProperty("hint",f"{changed.duration:.2f} s")
        return True
