"""Project state shared by the ruler, translated captions and voice playback."""
import json
from dataclasses import dataclass, asdict, field, replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog
from qfluentwidgets import Action, FluentIcon, InfoBar, PushButton, RoundMenu
from src.core import audio_stems

from src.core import dynamic_text_video as jobs
from src.core.timeline_edit import Clip, edit, edit_audio, remap_peaks
from src.core.tools.subtitle_exporter import SubtitleExporter


@dataclass
class Session:
    subtitles: list = field(default_factory=list)
    speech: list = field(default_factory=list)
    peaks: list = field(default_factory=list)
    plan: list | None = None
    history: list = field(default_factory=list)
    anchors: tuple = ()
    edited: bool = False
    stems: tuple = ()
    background: list = field(default_factory=list)
    mute_voice: bool = False
    mute_bed: bool = False

    def pack(self):
        return dict(subtitles=list(map(asdict,self.subtitles)), speech=list(map(asdict,self.speech)),
                    separated=bool(self.stems), mute_voice=self.mute_voice, mute_bed=self.mute_bed,
                    peaks=self.peaks, plan=None if self.plan is None else list(map(asdict,self.plan)))

    @classmethod
    def unpack(cls, data, total, count):
        def clips(items, ordered=False):
            result = []
            last = 0
            for item in items:
                c = Clip(**item)
                if (not all(type(n) is int for n in (c.start,c.stop,c.source,c.link))
                        or not 0 <= c.start < c.stop <= total or not 0 <= c.source <= total-(c.stop-c.start)
                        or not -1 <= c.link < count or not isinstance(c.text,str)
                        or (ordered and c.start < last)):
                    raise ValueError("Mốc thời gian trong dự án không hợp lệ.")
                result.append(c)
                last = c.stop
            return result
        peaks = data["peaks"]
        if len(peaks)>16384 or not all(isinstance(v,(int,float)) and 0<=v<=1 for v in peaks):
            raise ValueError("Dạng sóng không hợp lệ.")
        plan = data["plan"]
        return cls(clips(data["subtitles"]),clips(data["speech"]),peaks,
                   None if plan is None else clips(plan,True),edited=True)


@dataclass
class TitleEdit:
    tracks: list
    selected: int
    frame: int


class TimelineProject:
    def __init__(self, workspace):
        self.space = workspace
        self.editor = workspace.editor
        self.timeline = bar = workspace.home.timeline
        self.ruler = r = bar.ruler
        self.sessions = {}
        self.key = self.focus = None
        self.session = Session()
        self.targets = {}
        self.audio_state = None
        r.edit_requested.connect(self.change)
        r.clip_pressed.connect(self.select)
        r.translated_clicked.connect(self.translate)
        r.clip_menu_requested.connect(self.clip_menu)
        def tool(icon, text, fn):
            button = bar._tool_button(icon,text,fn)
            bar.heading.insertWidget(bar.heading.indexOf(bar.zoom_out),button)
            return button
        self.sound = tool(FluentIcon.MUSIC,"Thêm âm thanh gốc để cắt và di chuyển",self.add_audio)
        def action(title,tip,callback):
            button = PushButton(title,bar)
            button.setToolTip(tip)
            button.setFixedHeight(26)
            bar.heading.insertWidget(bar.heading.indexOf(bar.zoom_out),button)
            button.clicked.connect(callback)
            return button
        self.separate = action("Tách giọng","Tách giọng nói khỏi nền bằng HDemucs · lần đầu tải 319 MB",self.split_sound)
        self.voice = action("Thoại","Bật hoặc tắt lời thoại khi nghe và xuất",lambda:self.mute("mute_voice"))
        self.music = action("Nền","Bật hoặc tắt nhạc nền khi nghe và xuất",lambda:self.mute("mute_bed"))
        self.editor.taskEnded.connect(self.audio_ready)
        self.undo = tool(FluentIcon.LEFT_ARROW,"Hoàn tác chỉnh đoạn",self.restore)
        self.snap = tool(FluentIcon.ALIGNMENT, "Bắt dính mép đoạn và đầu phát · giữ Alt để tạm bỏ", self._set_snap)
        self.snap.setCheckable(True)
        self.cut = tool(FluentIcon.CUT,"Cắt đoạn tại đầu phát (Ctrl+B)",lambda:self.command("split"))
        self.delete = tool(FluentIcon.DELETE,"Bỏ đoạn đã chọn",lambda:self.command("delete"))
        self.srt = tool(FluentIcon.DOCUMENT,"Xuất SRT theo mốc đã chỉnh",self.export_text)
        self.open = tool(FluentIcon.FOLDER,"Mở dự án Sakai (Ctrl+Shift+O)",self.choose)
        self.save = tool(FluentIcon.SAVE,"Lưu dự án Sakai (Ctrl+S)",self.save_as)
        for key,button in (("Ctrl+B",self.cut),("Ctrl+S",self.save),("Ctrl+Shift+O",self.open)):
            shortcut = QShortcut(QKeySequence(key), workspace)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)

    def split_sound(self):
        e = self.editor
        source, total, fps = str(self.key),e.total,e.fps
        self.editor._run("separate",lambda stop,report:audio_stems.separate(source,total,fps,stop,report))

    def mute(self,field):
        setattr(self.session,field,not getattr(self.session,field))
        self.editor.dirty = True
        self.space._sync_timeline_cues()

    def add_audio(self):
        import tempfile
        from src.ai_engines.whisper_fallback import extract_audio_to_temp
        from src.ai_engines.speech_timeline import envelope
        from src.core.dynamic_text import check_stop
        source = str(self.key)
        def worker(stop,report):
            with tempfile.TemporaryDirectory(prefix="sakai-wave-") as folder:
                check_stop(stop)
                wav = extract_audio_to_temp(source,folder)
                if not wav:
                    raise ValueError("Không đọc được âm thanh trong video.")
                check_stop(stop)
                return envelope(wav)
        self.editor._run("sound",worker)

    def audio_ready(self,name,value,error):
        if name=="separate" and value and not error:
            state = self.session
            state.stems,state.peaks,state.background = value
            if not state.subtitles:
                state.subtitles = self.dialogue_rows(self.editor.tracks)
            if state.subtitles:
                state.speech = state.subtitles
            elif not state.speech:
                state.speech = [Clip(0,self.editor.total,0,"Thoại")]
            state.history.clear()
            self.after_edit(self.editor.index)
            self.editor.status.setText("Đã tách giọng · Kéo câu thoại để dời cả phụ đề. Nền giữ nguyên.")
        if name=="sound" and value and not error:
            self.session.peaks = value
            self.session.speech = [Clip(0,self.editor.total,0,"Âm thanh gốc")]
            self.session.plan = None
            self.session.history.clear()
            self.after_edit(self.editor.index)

    def notice(self, text):
        InfoBar.warning("Timeline",str(text),parent=self.space.window(), duration=3500)

    @staticmethod
    def dialogue_rows(tracks):
        return sorted((Clip(t.start,t.end+1,t.start,t.text,i)
                       for i,t in enumerate(tracks)
                       if t.action in ("erase","replace") and t.text and not t.companion and not t.caption_only),
                      key=lambda c: c.start)

    def attach(self,key,rows,speech,peaks):
        state = self.sessions.setdefault(key,Session())
        if not state.edited or (state.stems and not state.subtitles and state.plan is None):
            state.subtitles = [Clip(a,b+1,a,text) for _,a,b,text in rows]
            state.anchors = ()
        if state.stems and state.plan is None:
            if state.subtitles:
                state.speech = state.subtitles
            elif speech:
                state.speech = [Clip(a,b,a,text) for a,b,text in speech if b>a]
        elif state.plan is None and not state.edited:
            state.speech = [Clip(a,b,a,text) for a,b,text in speech if b>a]
            state.peaks = peaks
        self.audio_state = None

    def select(self,lane,row):
        if lane == "audio" and self.session.stems and 0 <= row < len(self.session.subtitles):
            cue = self.session.subtitles[row]
            e = self.editor
            if 0 <= cue.link < len(e.tracks):
                e._select(cue.link)
                track = e.tracks[cue.link]
                if track.windows:
                    e.segment_source = cue.source
                    e.vi.setText(track.segment_text.get(cue.source) or track.vi)
                    e._populate_row(cue.link)
            else:
                e.table.select_rows([])
        self.focus = (lane,row)
        self.ruler.view.scene.setProperty("audioSelection", row if lane=="audio" else -1)

    def sync(self, path, tracks, visible):
        t,r,e = self.timeline,self.ruler,self.editor
        key = Path(path) if path else None
        if self.key != key:
            self.key = key
            self.focus = self.audio_state = None
            r.view.scene.setProperty("audioSelection",-1)
        state = self.session = self.sessions.setdefault(key,Session())
        ready = bool(path and self.space.text_goal and e.path and Path(e.source_path)==key)
        total = t.player.video_slider.maximum()
        if ready and not state.edited and total>1:
            # Whisper may see a few extra samples of AAC padding at the end.
            for lane in ("speech","subtitles"):
                items = getattr(state,lane)
                if any(c.stop>total for c in items):
                    setattr(state,lane,[replace(c,stop=min(c.stop,total)) for c in items if c.start<total])
        r.editable = ready
        separated = bool(ready and state.stems)
        if separated and tracks and not state.subtitles and state.plan is None:
            rows = self.dialogue_rows(tracks)
            if rows:
                state.subtitles = state.speech = rows
                state.anchors = ()
        if separated:
            parts = state.plan if state.plan is not None else [Clip(0,total,0,"")]
            e.audio_plan = audio_stems.StemMix(*state.stems,parts,state.mute_voice,state.mute_bed)
        else:
            e.audio_plan = state.plan if ready else None
        audio_state = (key,ready,id(state.speech),id(state.plan),total,separated,state.mute_voice,state.mute_bed)
        if self.audio_state != audio_state:
            self.audio_state = audio_state
            r.bed_height = r.AUDIO_HEIGHT if separated else 0
            r.view.scene.setProperty("backgroundPeaks",state.background if separated else [])
            r.view.scene.setProperty("muteBed",state.mute_bed)
            r.view.scene.setProperty("muteVoice",state.mute_voice)
            t.set_audio([(c.start,c.stop,c.text) for c in state.speech],
                        remap_peaks(state.peaks,state.plan,total) if ready and total else state.peaks)
            t.player.set_audio_edits(e.audio_plan)
        srt = state.subtitles
        anchor = tuple(id(track) for track in tracks)
        if tracks and anchor != state.anchors:
            # Re-scans and translation jobs return new track instances. Match by
            # original source time, never by a moved overlay's destination.
            rows = [(i,c.source,c.source+c.stop-c.start-1,c.text) for i,c in enumerate(srt)]
            links = self.space._link_captions(rows,tracks)
            for i,c in enumerate(srt):
                if 0 <= c.link < len(tracks) and (c.start,c.stop,c.source) in (tracks[c.link].windows or ()):
                    links[-i-2] = c.link
            state.subtitles = srt = [replace(c,link=links.get(-i-2,-1)) for i,c in enumerate(srt)]
            if state.stems and srt:
                state.speech = srt
            state.anchors = anchor
            state.history.clear()
        toggle = t.lane_toggle
        toggle.setVisible(bool(srt and tracks))
        toggle.setText("OCR" if toggle.isChecked() else "SRT")
        self.targets = {}
        self.space._links = {}
        rows, translations = [], {}
        r.extendable_titles = set()
        selected = -1
        if srt and not (tracks and toggle.isChecked()):
            for i,c in enumerate(srt):
                row = -i-2
                rows.append((row,c.start,c.stop-1,c.text))
                self.targets[row] = (c.link, i)
                if 0 <= c.link < len(tracks):
                    self.space._links[row] = c.link
                    translations[row] = tracks[c.link].segment_text.get(c.source) or tracks[c.link].vi
        if tracks:
            for i,track in enumerate(tracks):
                if srt and not toggle.isChecked() and not track.caption_only:
                    continue
                if track.action=="protect" or (visible is not None and i not in visible):
                    continue
                for j,(a,b,source) in enumerate(self.windows(track)):
                    row = i if not j else len(tracks)+len(rows)
                    self.targets[row] = (i,j)
                    if track.caption_only and len(self.windows(track)) == 1:
                        r.extendable_titles.add(row)
                    rows.append((row,a,b-1,"Văn bản" if track.caption_only else track.text))
                    translations[row] = track.segment_text.get(source) or track.vi
                    if i==e.canvas.selected and (not j or a<=e.index<b):
                        selected=row
        r.translations = translations if ready and (e.translating or any(translations.values())) else {}
        t.set_rows(rows,selected)
        for button in (self.cut,self.delete,self.undo,self.srt,self.save,self.snap):
            button.setVisible(ready)
        self.sound.setVisible(ready and not state.speech and not separated)
        self.separate.setVisible(ready and not separated)
        for button,muted,title in ((self.music,state.mute_bed,"Nền"),(self.voice,state.mute_voice,"Thoại")):
            button.setVisible(separated)
            button.setText(("Tắt · " if muted else "") + title)
            button.setIcon(FluentIcon.MUTE if muted else FluentIcon.VOLUME)
        self.cut.setEnabled(bool(rows or state.speech))
        self.delete.setEnabled(bool(rows or state.speech))
        self.undo.setEnabled(bool(state.history))
        self.srt.setEnabled(bool(rows))
        self.open.setEnabled(not self.space.home._is_processing and e.stop is None)
        if hasattr(self.space,"video") and self.space.video.active():
            self.space.video.update_actions()
        if ready:
            r.setToolTip("Kéo giữa để di chuyển · Kéo mép để rút ngắn · Ctrl+B để cắt. Âm thanh đặt lên đoạn khác sẽ thay phần trùng.")

    @staticmethod
    def windows(track):
        return track.windows if track.windows is not None else [(track.start,track.end+1,track.start)]

    def pick(self,row):
        e = self.editor
        info = self.targets.get(row)
        if not info or e.stop is not None:
            return
        link, i = info
        self.select("text",row)
        if row < 0:
            c = self.session.subtitles[i]
            if link < 0:
                e.table.select_rows([])
                e._jump(c.start)
                e.status.setText("Chưa khớp vùng chữ · "+c.text[:48])
                return
            track = e.tracks[link]
            frame = c.start if track.windows is not None else max(c.start,track.start)
        else:
            frame = self.windows(e.tracks[link])[i][0]
        e._select(link)
        e._jump(frame)
        track = e.tracks[link]
        if track.windows:
            e.segment_source = c.source if row < 0 else track.windows[i][2]
            e.vi.setText(track.segment_text.get(e.segment_source) or track.vi)
            e._populate_row(link)
        self.space._sync_timeline_cues()

    def translate(self,row):
        if row in self.targets and self.targets[row][0]>=0:
            self.space.goal.setCurrentIndex(2)
        self.pick(row)
        if self.editor.canvas.selected >= 0:
            self.space.type_button.setChecked(True)
            self.space.type_scroll.ensureWidgetVisible(self.editor.vi)
            self.editor.vi.setFocus()
            self.editor.vi.selectAll()

    def _set_snap(self, enabled):
        self.ruler.snap_enabled = enabled

    def clip_menu(self, lane, row, frame, position):
        if self.editor.stop is not None:
            return
        clip = self.ruler.hit_clip(self.ruler.mapFromGlobal(position))
        if clip is None:
            return
        self.select(lane,row)
        menu = RoundMenu(parent=self.timeline)
        cut = Action(FluentIcon.CUT, "Cắt tại vị trí trỏ", menu)
        cut.setEnabled(clip[2] < frame < clip[3])
        cut.triggered.connect(lambda: self.change(lane,row,"split",frame))
        remove = Action(FluentIcon.DELETE, "Xóa đoạn", menu)
        remove.triggered.connect(lambda: self.change(lane,row,"delete",frame))
        seek = Action(FluentIcon.PLAY, "Tua đến đầu đoạn", menu)
        seek.triggered.connect(lambda: self.editor._jump(clip[2]))
        menu.addActions([seek,cut,remove])
        menu.closedSignal.connect(menu.deleteLater)
        menu.exec(position)

    def command(self,op):
        if self.space.video.active():
            self.space.video.apply(op)
            return
        frame = self.timeline.player.video_slider.value()-1
        lane, row = self.focus or ("text",None)
        if lane=="audio":
            clips = [(i,c.start,c.stop) for i,c in enumerate(self.session.speech)]
        else:
            clips = [(i,a,b+1) for i,a,b,_ in self.ruler.cues]
        if row is None or (op=="split" and not any(i==row and a<=frame<b for i,a,b in clips)):
            row = next((i for i,a,b in reversed(clips) if a<=frame<b),None)
        if row is None or not any(i==row for i,_,_ in clips):
            self.notice("Chọn đoạn rồi đặt đầu phát tại điểm cần cắt.")
            return
        self.change(lane,row,op,frame)


    def change(self,lane,row,op,frame):
        state,e = self.session,self.editor
        if e.stop is not None or not self.ruler.editable:
            return
        snapshot = (state.subtitles,state.speech,state.plan,[(t.windows,dict(t.segment_text)) for t in e.tracks],e.index)
        link = -1
        try:
            title = (lane != "audio" and row >= 0 and row in self.targets
                     and e.tracks[self.targets[row][0]].caption_only)
            if title and op == "delete":
                index = self.targets[row][0]
                if len(self.windows(e.tracks[index])) == 1:
                    self.remove_title(index)
                    return
            if state.stems and state.subtitles and not title:
                link = self.linked_change(lane,row,op,frame)
            elif lane=="audio":
                state.speech,state.plan = edit_audio(state.speech,state.plan,row,op,frame,e.total)
            else:
                if row not in self.targets:
                    return
                link, pos = self.targets[row]
                track = e.tracks[link] if link >= 0 else None
                old = state.subtitles[pos] if row<0 else Clip(*self.windows(track)[pos],track.text)
                stretch = title and op in ("left", "right") and len(self.windows(track)) == 1
                if not stretch and track and old.source in track.segment_text and op in ("split","left"):
                    track.segment_text[old.source+frame-old.start] = track.segment_text[old.source]
                if row < 0:
                    state.subtitles = edit(state.subtitles,pos,op,frame,e.total)
                    if track:
                        track.windows = [(c.start,c.stop,c.source) for c in state.subtitles if c.link==link]
                else:
                    parts = [Clip(a,b,src,track.text,link) for a,b,src in self.windows(track)]
                    if stretch:
                        # A still title can extend beyond its initial three seconds.
                        start = max(0, min(frame, old.stop-1)) if op == "left" else old.start
                        stop = min(e.total, max(old.start+1, frame)) if op == "right" else old.stop
                        changed = [replace(old, start=start, stop=stop, source=start)]
                        if old.source in track.segment_text:
                            track.segment_text = {start: track.segment_text[old.source]}
                    else:
                        changed = edit(parts,pos,op,frame,e.total)
                    track.windows = [(c.start,c.stop,c.source) for c in changed]
                    linked = [c for c in state.subtitles if c.link==link]
                    if linked:
                        other = [c for c in state.subtitles if c.link!=link]
                        state.subtitles = sorted(other+[replace(c,text=linked[0].text) for c in changed],
                                                 key=lambda c:c.start)
        except (IndexError,ValueError) as exc:
            self.notice(exc)
            return
        state.history.append(snapshot)
        del state.history[:-40]
        if link >= 0 and op != "delete":
            e._select(link)
        self.after_edit(frame if op not in ("delete","right") else e.index)
        if lane == "audio":
            self.focus = ("audio",None)

    def linked_change(self,lane,row,op,frame):
        state = self.session
        if lane == "audio":
            pos = row
        elif row < 0:
            pos = self.targets[row][1]
        else:
            link,part = self.targets[row]
            start,stop,_ = self.windows(self.editor.tracks[link])[part]
            choices = [(min(stop,c.stop)-max(start,c.start),i)
                       for i,c in enumerate(state.subtitles) if c.link==link]
            if not choices:
                raise ValueError("Chưa có câu thoại khớp với dòng OCR. Hãy chọn câu trên hàng SRT.")
            pos = max(choices)[1]
            if op=="move":
                frame += state.subtitles[pos].start-start
        before = state.subtitles[pos]
        changed, plan = edit_audio(state.subtitles,state.plan,pos,op,frame,self.editor.total)
        # The entire dialogue lane follows the edit, including the remnant of a
        # neighbouring sentence under an overwrite. The background has no EDL.
        for i,track in enumerate(self.editor.tracks):
            old = [c for c in state.subtitles if c.link==i]
            new = [c for c in changed if c.link==i]
            if old == new:
                continue
            for c in new:
                for prior in old:
                    if (prior.source <= c.source < prior.source+prior.stop-prior.start
                            and prior.source in track.segment_text):
                        track.segment_text[c.source] = track.segment_text[prior.source]
                        break
            track.windows = [(c.start,c.stop,c.source) for c in new]
        state.subtitles = state.speech = changed
        state.plan = plan
        return before.link

    def after_edit(self, frame):
        self.session.edited = True
        self.editor.dirty = True
        self.focus = None
        self.ruler.view.scene.setProperty("audioSelection",-1)
        self.editor._jump(frame)
        self.space._sync_timeline_cues()
        self.editor.status.setText("Đã chỉnh timeline · Ctrl+S để lưu dự án")

    def replace_titles(self, tracks, selected, frame, *, remember=True):
        e, state = self.editor, self.session
        history = list(state.history)
        if remember:
            history.append(TitleEdit(list(e.tracks), e.canvas.selected, e.index))
        e._show_tracks(tracks, selected=selected)
        self.after_edit(frame)
        state.history = history[-40:]
        self.undo.setEnabled(bool(state.history))

    def remove_title(self, index):
        e = self.editor
        if e.stop is not None or not 0 <= index < len(e.tracks) or not e.tracks[index].caption_only:
            return
        tracks = e.tracks[:index] + e.tracks[index+1:]
        selected = next((i for i,t in reversed(list(enumerate(tracks))) if t.caption_only), -1)
        self.replace_titles(tracks, selected, e.index)

    def restore(self):
        if self.space.video.active():
            self.space.video.restore()
            return
        state = self.session
        if state.history and self.editor.stop is None:
            snapshot = state.history.pop()
            if isinstance(snapshot, TitleEdit):
                self.replace_titles(snapshot.tracks, snapshot.selected, snapshot.frame, remember=False)
                return
            state.subtitles,state.speech,state.plan,windows,frame = snapshot
            for track, parts in zip(self.editor.tracks,windows):
                track.windows,track.segment_text = parts
            self.after_edit(frame)

    def import_text(self):
        if not self.key or not self.editor.path or self.editor.stop is not None:
            return
        state = self.session
        if state.plan is not None or any(t.windows is not None for t in self.editor.tracks):
            self.notice("Dự án có mốc đã chỉnh. Hãy mở video trong dự án mới để nhập SRT khác.")
            return
        path,_ = QFileDialog.getOpenFileName(self.space,"Nhập SRT vào timeline","","SRT (*.srt)")
        if not path:
            return
        try:
            from src.ai_engines.whisper_fallback import parse_srt_segments
            contents = Path(path).read_text(encoding="utf-8-sig")
            total, fps = self.editor.total, self.editor.fps
            clips = []
            for a,b,text in parse_srt_segments(contents):
                first,stop = max(0,round(a*fps)),min(total,round(b*fps))
                if first < stop and text.strip():
                    clips.append(Clip(first,stop,first,text))
            if not clips:
                raise ValueError("Tệp SRT không có câu nào nằm trong thời lượng video.")
        except (OSError, ValueError, OverflowError) as exc:
            self.notice(str(exc))
            return
        if state.edited and state.subtitles and not self.editor._confirm(
                "Thay phụ đề hiện tại?", "Các câu SRT trên timeline sẽ được thay bằng nội dung vừa nhập."):
            return
        state.subtitles = sorted(clips,key=lambda clip: clip.start)
        if state.stems:
            state.speech = state.subtitles
        state.anchors = ()
        self.timeline.lane_toggle.setChecked(False)
        state.history.clear()
        self.after_edit(self.editor.index)
        self.editor.status.setText(f"Đã nhập {len(clips)} câu SRT · Quét chữ để liên kết với OCR.")

    def export_text(self):
        path,_ = QFileDialog.getSaveFileName(self.space,"Xuất phụ đề",self.key.stem+".srt","SRT (*.srt)")
        if not path:
            return
        try:
            lines = [dict(start_frame=a,end_frame=b+1,
                          text=(self.ruler.translations.get(i) or label) if self.editor.translating else label)
                     for i,a,b,label in sorted(self.ruler.cues,key=lambda c:c[1])]
            saved = SubtitleExporter.export_srt(path,lines,self.editor.fps,keep_existing=True)
            self.editor.status.setText("Đã lưu "+Path(saved).name)
        except Exception as exc:
            self.notice(exc)

    def save_as(self):
        path,_ = QFileDialog.getSaveFileName(self.space,"Lưu dự án",self.key.stem+".sakai.json",
                                             "Dự án Sakai (*.sakai.json)")
        if path:
            try:
                self.save_file(path)
            except Exception as exc:
                self.notice(exc)

    def _pack_sequence(self):
        video = self.space.video
        seq = video.sequence
        sources = {}
        for name,(path,tracks,mode,*_) in video.settings(seq.items).items():
            state = self.sessions.get(Path(name), Session())
            draft = jobs.pack_draft(name, tracks, mode=mode, project=state.pack())
            if Path(path) != Path(name):
                draft.update(background=str(path),identity=jobs._identity(path))
            sources[name] = draft
        return dict(items=[asdict(s) for s in seq.items],sources=sources,index=seq.index,
                    active=seq.engaged)

    def _read_sequence(self, data):
        from src.desktop.ui.dynamic_text_interface import MODELS
        from src.core.video_cuts import piece, load_shots
        from src.core.tools.common_tools import is_video_file
        sources,items = {},[]
        for row in data.get("items",[]):
            name = row["source"]
            if name not in sources:
                if not is_video_file(name) or not Path(name).is_file():
                    raise ValueError(f"Thiếu video trong bản dựng: {name}")
                draft = data["sources"][name]
                _,fps,total = jobs.read_frame(name,0)
                tracks,mode = jobs.unpack_draft(draft,name,total,with_mode=True)
                backdrop = draft.get("background",name)
                if mode not in MODELS or (backdrop!=name and jobs._identity(backdrop)!=draft["identity"]):
                    raise ValueError("Cấu hình hoặc video nền không còn phù hợp.")
                state = Session.unpack(draft["project"],total,len(tracks))
                self._load_stems(draft["project"],state,Path(name),total,fps)
                state.anchors = tuple(map(id,tracks))
                sources[name] = total,fps,state,(tracks,backdrop,MODELS.index(mode),False)
            total,fps = sources[name][:2]
            shot = load_shots([{k:v for k,v in row.items() if k not in ("source","total","fps")}],total)[0]
            items.append(piece(name,total,fps,shot))
        index = data.get("index",0)
        if type(index)!=int or not 0<=index<max(1,len(items)):
            raise ValueError("Vị trí đoạn phim không hợp lệ.")
        return sources,items,index

    def save_file(self,path):
        e = self.editor
        if Path(path).suffix.lower()!=".json":
            raise ValueError("Chọn tệp .sakai.json để lưu dự án.")
        linked = e.path and e.source_path and Path(e.source_path) == self.key
        frame = self.timeline.player.video_slider.value()-1 if not self.space.text_goal else e.index
        data = dict(self.session.pack(),format=1,source=str(self.key.resolve()),frame=frame,
                    goal=self.space.goal.currentIndex(),ocr=self.timeline.lane_toggle.isChecked(),
                    selected=e.canvas.selected,zoom=self.timeline.track_scroll.zoom,
                    stabilize=e.stabilize.isChecked(),careful=e.careful.isChecked(),sharp=e.sharp.isChecked())
        if self.space.video.sequence.items:
            data['sequence'] = self._pack_sequence()
        data['shots'] = [asdict(s) for s in self.space.video.shots]
        if not self.space.text_goal:
            data.update(goal=1, videoInspector=True)
        if linked and Path(e.path)!=self.key:
            data["background"] = str(Path(e.path).resolve())
            data["identity"] = jobs._identity(e.path)
            if Path(path).resolve()==Path(e.path).resolve():
                raise ValueError("Không ghi đè video nền.")
        jobs.save_draft(path,self.key,e.processing_tracks() if linked else [],mode=e._model(),project=data)
        if linked:
            e.dirty = False
        e.status.setText("Đã lưu dự án "+Path(path).name)

    def choose(self):
        path,_ = QFileDialog.getOpenFileName(self.space,"Mở dự án Sakai","","Dự án Sakai (*.json)")
        if path:
            try:
                self.load_file(path)
            except Exception as exc:
                self.notice(exc)

    @staticmethod
    def _load_stems(data,state,source,total,fps):
        if data.get("separated"):
            files = audio_stems.paths(source)
            if not audio_stems.available(files,round(total*audio_stems.RATE/fps)):
                raise ValueError("Thiếu dữ liệu tách giọng trên máy. Hãy tách lại trên video gốc rồi mở lại dự án.")
            state.stems = tuple(map(str,files))
            state.background = audio_stems.stereo_peaks(files[1])
            state.mute_voice = data.get("mute_voice") is True
            state.mute_bed = data.get("mute_bed") is True

    def load_file(self,path):
        from src.desktop.ui.dynamic_text_interface import MODELS
        e = self.editor
        data = json.loads(Path(path).read_text(encoding="utf8")).get("project",{})
        if data.get("format") != 1:
            raise ValueError("Đây không phải dự án Sakai. Với bản nháp, hãy dùng Mở nháp.")
        source = Path(data["source"])
        if not source.is_file() or source.suffix.lower() not in (".mp4",".mov",".avi",".mkv",".webm",".m4v",".ts",".flv",".wmv",".mpg",".mpeg",".mts",".m2ts"):
            raise ValueError("Không tìm thấy video nguồn của dự án.")
        _,fps,total = jobs.read_frame(str(source),0)
        tracks,mode = jobs.load_draft(path,source,total,with_mode=True)
        state = Session.unpack(data,total,len(tracks))
        from src.core.video_cuts import load_shots
        shots = load_shots(data.get('shots'),total)
        self._load_stems(data,state,source,total,fps)
        sequence = data.get("sequence",{})
        other,items,idx = self._read_sequence(sequence)
        goal,frame,zoom = data["goal"],data["frame"],data["zoom"]
        if (goal not in (1,2) or type(frame)!=int or not 0<=frame<total or zoom not in (1,2,4,8)
                or mode not in MODELS or type(data["selected"])!=int):
            raise ValueError("Thiết lập dự án không hợp lệ.")
        background = data.get("background")
        if background and jobs._identity(background)!=data.get("identity"):
            raise ValueError("Video nền đã thay đổi.")
        if e.stop is not None or self.space.home._is_processing:
            raise ValueError("Hãy dừng xử lý trước khi mở dự án.")
        if e.dirty and not e._confirm("Mở dự án?", "Các thay đổi chưa lưu của video này có thể bị thay thế."):
            return
        self.space.video.leave()
        self.space.home.open_downloaded_video(str(source))
        self.space.goal.setCurrentIndex(goal)
        self.space._sync_video()
        if not e.path or Path(e.source_path)!=source:
            raise ValueError("Không mở được video nguồn.")
        seq = self.space.video.sequence
        seq.engaged = False
        seq.items,seq.index = items,idx
        seq.history.clear()
        for name,(_,_,saved,session) in other.items():
            self.space.home.task_list_component.add_task(name)
            if Path(name)!=source:
                self.sessions[Path(name)] = saved
                e.sessions[name] = session
        self.sessions[source] = state
        self.space.video.load(shots)
        state.anchors = tuple(map(id,tracks))
        self.audio_state = None
        self.focus = None
        e.path = background or str(source)
        e.index = -1
        e.mode.setCurrentIndex(MODELS.index(mode))
        for name in ("stabilize","careful","sharp"):
            getattr(e,name).setChecked(bool(data.get(name)))
        e._show_tracks(tracks)
        self.timeline.lane_toggle.setChecked(data["ocr"])
        if 0<=data["selected"]<len(tracks):
            e._select(data["selected"])
        e._jump(frame)
        selected = e.canvas.selected
        if 0 <= selected < len(tracks) and tracks[selected].windows:
            for start,stop,source_frame in tracks[selected].windows:
                if start <= frame < stop:
                    e.segment_source = source_frame
                    e.vi.setText(tracks[selected].segment_text.get(source_frame) or tracks[selected].vi)
                    e._populate_row(selected)
                    break
        self.timeline.track_scroll.set_zoom(zoom,self.timeline._position())
        self.timeline._sync_tool_buttons()
        self.space._sync_timeline_cues()
        e.dirty = False
        if data.get("videoInspector") is True:
            self.space.goal.setCurrentIndex(0)
            self.timeline.player.video_slider.setValue(frame+1)
            self.space.video.open_current()
        if items and sequence.get("active"):
            seq.pick(idx,frame)
        e.status.setText("Đã mở dự án "+Path(path).name)
