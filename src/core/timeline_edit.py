# EN: Edits on the timeline, such as moving or replacing clips. The source video is never
# modified.
# VI: Chỉnh sửa trên thanh thời gian như di chuyển hoặc thay đoạn. Video gốc không bị thay
# đổi.
"""Non-destructive frame edits. All ends here are exclusive."""
from dataclasses import dataclass, replace
from copy import copy


@dataclass(frozen=True)
class Clip:
    start: int
    stop: int
    source: int
    text: str
    link: int = -1

    def cut(self, first, last):
        return replace(self, start=first, stop=last, source=self.source + first - self.start)


def edit(clips, index, operation, frame, total):
    """Dragging the body overwrites the destination. Edges trim, never stretch."""
    item = clips[index]
    a,b = item.start, item.stop
    result = list(clips)
    if operation == "split":
        if not a < frame < b:
            raise ValueError("Đặt đầu phát bên trong đoạn cần cắt.")
        result[index:index+1] = [item.cut(a,frame), item.cut(frame,b)]
    elif operation == "delete":
        result.pop(index)
    elif operation == "left":
        result[index] = item.cut(max(a,min(b-1,frame)), b)
    elif operation == "right":
        result[index] = item.cut(a, min(b,max(a+1,frame)))
    elif operation == "move":
        start = min(max(0,frame), total-(b-a))
        result[index] = replace(item,start=start,stop=start+b-a)
    else:
        raise ValueError("Thao tác không hợp lệ.")
    return result


def replace_range(parts, first, last, incoming=None):
    result = []
    for clip in parts:
        if clip.stop <= first or clip.start >= last:
            result.append(clip)
        else:
            if clip.start < first:
                result.append(clip.cut(clip.start,first))
            if clip.stop > last:
                result.append(clip.cut(last,clip.stop))
    if incoming is not None:
        result.append(incoming)
    return sorted(result, key=lambda c:c.start)


def edit_audio(speech, plan, index, op, frame, total):
    before = speech[index]
    changed = edit(speech,index,op,frame,total)
    if op == "split" or changed == speech:
        return changed, plan
    parts = replace_range(plan or [Clip(0,total,0,"")],before.start,before.stop)
    if op != "delete":
        new = changed.pop(index)
        changed = replace_range(changed,new.start,new.stop,new)
        parts = replace_range(parts,new.start,new.stop,new)
    # Empty spans in the plan are silent. None denotes the untouched source.
    return changed, parts


def remap_peaks(peaks, plan, total):
    if plan is None or not peaks:
        return peaks
    size = len(peaks)
    result = [0.] * size
    for clip in plan:
        offset = round((clip.source-clip.start)*size/total)
        for i in range(round(clip.start*size/total),round(clip.stop*size/total)):
            result[i] = peaks[min(size-1,max(0,i+offset))]
    return result


def audio_filter(plan, total, fps):
    """Assemble the primary audio stream, including silence where a clip was lifted."""
    spans = []
    cursor = 0
    for segment in plan:
        if cursor < segment.start:
            spans.append((cursor, segment.start, None))
        spans.append((segment.start, segment.stop, segment.source))
        cursor = segment.stop
    if cursor < total:
        spans.append((cursor,total,None))
    count = len(plan)
    lines = []
    if count:
        outputs = "".join(f"[s{i}]" for i in range(count))
        lines.append(f"[1:a:0]aresample=48000,aformat=channel_layouts=stereo,asplit={count}{outputs}")
    k = 0
    for i,(a,b,src) in enumerate(spans):
        samples = round(b*48000/fps)-round(a*48000/fps)
        if src is None:
            stream = "anullsrc=r=48000:cl=stereo"
        else:
            start = round(src*48000/fps)
            stream = f"[s{k}]atrim=start_sample={start}:end_sample={start+samples},apad"
            k += 1
        lines.append(f"{stream},atrim=end_sample={samples},asetpts=N/SR/TB[p{i}]")
    lines.append("".join(f"[p{i}]" for i in range(len(spans)))+
                 f"concat=n={len(spans)}:v=0:a=1[edited]")
    return ";".join(lines)


def expand_captions(tracks):
    """Keep removal on the photographed text. Move only the translated overlays."""
    result = []
    for track in tracks:
        if track.action != "replace" or track.windows is None:
            result.append(track)
            continue
        original = copy(track)
        original.action = "erase"
        result.append(original)
        for start, stop, source in track.windows:
            overlay = copy(track)
            overlay.windows = None
            overlay.vi = track.segment_text.get(source) or track.vi
            overlay.caption_only = True
            overlay.start, overlay.end = start, stop-1
            overlay.samples = {start: track.quad(max(track.start,min(track.end,source))),
                               stop-1: track.quad(max(track.start,min(track.end,source+stop-start-1)))}
            for key in set(track.keys) | set(track.corrections):
                if source < key < source+stop-start-1 and track.start <= key <= track.end:
                    overlay.samples[start+key-source] = track.quad(key)
            overlay.keys = sorted(overlay.samples)
            overlay.corrections = {}
            result.append(overlay)
    return result


def export_audio_edit(source, destination, plan, total, fps, stop, progress):
    """Remux unchanged video when the user edited only the source soundtrack."""
    from pathlib import Path
    import os
    import subprocess
    import tempfile
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    from src.core.dynamic_text import check_stop

    target = Path(destination)
    if target.resolve() == Path(source).resolve() or (target.exists() and target.samefile(source)):
        raise ValueError("Hãy chọn tệp khác video gốc.")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".sakai-mix-") as folder:
        output = Path(folder)/"mix.mp4"
        from src.core.audio_stems import StemMix
        if isinstance(plan,StemMix):
            mix = plan.render(Path(folder)/"sound.wav",fps,total,stop)
            mapping = ["-i",mix,"-map","0:v:0","-map","1:a:0"]
        else:
            script = Path(folder)/"edits.txt"
            script.write_text(audio_filter(plan,total,fps).replace("[1:a:0]","[0:a:0]"),encoding="ascii")
            mapping = ["-filter_complex_script",str(script),"-map","0:v:0","-map","[edited]"]
        check_stop(stop)
        progress(1, "Đang ghép âm thanh…")
        cmd = [FFmpegCLI.instance().ffmpeg_path,"-v","error","-nostdin","-i",str(source),
               *mapping,
               "-c:v","copy","-c:a","aac","-b:a","192k","-movflags","+faststart",str(output)]
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen(cmd,stderr=errors,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                while proc.poll() is None:
                    check_stop(stop)
                    stop.wait(.1)
                if proc.returncode:
                    errors.seek(0)
                    raise ValueError("Không ghép được âm thanh. "+errors.read().decode(errors="replace")[-250:])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        check_stop(stop)
        os.replace(output,target)
    return str(target)
