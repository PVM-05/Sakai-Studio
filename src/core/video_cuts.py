"""Non-destructive video edits. The ruler always uses original frame numbers."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Shot:
    start: int
    stop: int
    zoom: int = 100
    x: int = 0
    y: int = 0
    angle: int = 0
    gain: int = 100

    def style(self):
        return self.zoom, self.x, self.y, self.angle, self.gain


def load_shots(rows, total):
    if rows is None:
        return [Shot(0, total)]
    try:
        shots = [Shot(**row) for row in rows]
        end = 0
        for s in shots:
            if (any(type(v) is not int for v in vars(s).values())
                    or not end <= s.start < s.stop <= total
                    or not 25 <= s.zoom <= 300 or max(abs(s.x), abs(s.y)) > 100
                    or abs(s.angle) > 180 or not 0 <= s.gain <= 200):
                raise ValueError
            end = s.stop
        if shots:
            return shots
    except (TypeError, ValueError):
        pass
    raise ValueError("Các đoạn video không hợp lệ.")


def edit(shots, i, op, frame, total):
    s = shots[i]
    before, after = shots[:i], shots[i+1:]
    if op == "split" and s.start < frame < s.stop:
        return before + [replace(s, stop=frame), replace(s, start=frame)] + after
    if op == "delete" and len(shots) > 1:
        return before + after
    if op == "join" and after and s.stop == after[0].start and s.style() == after[0].style():
        return before + [replace(s, stop=after[0].stop)] + after[1:]
    if op == "left":
        s = replace(s, start=max(before[-1].stop if before else 0, min(frame, s.stop-1)))
    if op == "right":
        s = replace(s, stop=min(after[0].start if after else total, max(frame, s.start+1)))
    return before + [s] + after


@dataclass(frozen=True)
class Piece(Shot):
    source: str = ""
    total: int = 0
    fps: float = 0

    @property
    def duration(self):
        return (self.stop-self.start)/self.fps


def piece(source, total, fps, shot=None):
    if total < 1 or not 0 < fps < 10000:
        raise ValueError("Không đọc được thời lượng video.")
    return Piece(**vars(shot or Shot(0,total)), source=str(source), total=total, fps=fps)


def splice(items, i, op, value=0):
    current = items[i]
    if op == "move":
        result = list(items)
        result.insert(max(0,min(value,len(items)-1)), result.pop(i))
        return result
    if op == "join" and i+1 < len(items) and current.source != items[i+1].source:
        return items
    if op in ("left", "right"):
        return items[:i] + edit([current],0,op,value,current.total) + items[i+1:]
    return edit(items,i,op,value,current.total)


def render_args(inputs, shots, output):
    """inputs maps original source to (prepared file, has audio, width, height)."""
    filters, streams = [], []
    args = ["-nostdin", "-v", "error", "-n"]
    ids = {}
    for name,(path,_,_,_) in inputs.items():
        ids[name] = len(ids)
        args += ["-i",str(path)]
    audio = any(data[1] for data in inputs.values())
    _,_,w,h = inputs[shots[0].source]
    w,h = w+w%2,h+h%2
    rate = shots[0].fps
    for i, s in enumerate(shots):
        index = ids[s.source]
        _,sound,width,height = inputs[s.source]
        fps = s.fps
        z = s.zoom / 100
        chain = [f"trim=start_frame={s.start}:end_frame={s.stop}", "setpts=PTS-STARTPTS"]
        if s.style()[:4] != (100, 0, 0, 0):
            chain += ["format=yuv444p", f"scale={round(width*z)}:{round(height*z)}",
                      f"rotate={s.angle}*PI/180:ow=rotw({s.angle}*PI/180):oh=roth({s.angle}*PI/180)",
                      f"pad=max(iw\\,{width*3}):max(ih\\,{height*3}):(ow-iw)/2:(oh-ih)/2",
                      f"crop={width}:{height}:(iw-ow)/2-{round(width*s.x/100)}:(ih-oh)/2-{round(height*s.y/100)}"]
        chain += [f"scale={w}:{h}:force_original_aspect_ratio=decrease",
                  f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2", "setsar=1", "format=yuv420p",
                  "tpad=stop_mode=clone:stop=1", f"fps={rate}", f"trim=end_frame={max(1,round(s.duration*rate))}",
                  f"setpts=N/({rate}*TB)"]
        filters.append(f"[{index}:v:0]" + ",".join(chain) + f"[v{i}]")
        streams.append(f"[v{i}]")
        if audio:
            seconds = max(1,round(s.duration*rate))/rate
            start = (f"[{index}:a:0]atrim=start={s.start/fps}:end={s.stop/fps},asetpts=PTS-STARTPTS,"
                     f"volume={s.gain/100},aresample=48000,aformat=channel_layouts=stereo,apad"
                     if sound else "anullsrc=r=48000:cl=stereo")
            filters.append(f"{start},atrim=duration={seconds}[a{i}]")
            streams.append(f"[a{i}]")
    filters.append("".join(streams) + f"concat=n={len(shots)}:v=1:a={int(audio)}[v]" + ("[a]" if audio else ""))
    return args + ["-filter_complex", ";".join(filters),
            "-map", "[v]", *(["-map", "[a]", "-c:a", "aac"] if audio else []),
            "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output)]

def export_sequence(shots, settings, destination, stop, progress):
    """Finish reviewed text and sound once per source, then join in edit order."""
    import os
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from src.core import dynamic_text_video as jobs, dynamic_text_auto as auto
    from src.core.dynamic_text import check_stop
    from src.core.timeline_edit import export_audio_edit
    from src.core.tools.ffmpeg_cli import FFmpegCLI

    dest = Path(destination)
    if not shots or dest.exists() or dest.suffix.lower() != ".mp4":
        raise ValueError("Chọn tên MP4 mới và thêm video vào timeline.")
    cli = FFmpegCLI.instance()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    inputs = {}
    with TemporaryDirectory(dir=dest.parent, prefix=".sakai-mix-") as folder:
        tmp = Path(folder)
        for s in shots:
            check_stop(stop)
            if s.source in inputs:
                continue
            path, tracks, model, audio, scan, options = settings[s.source]
            target = tmp/f"{len(inputs)}.mp4"
            progress(0, f"Đang chuẩn bị {Path(path).name}")
            if any(t.action not in ("keep","protect") and t.windows != [] for t in tracks):
                jobs.export(path,target,tracks,model,stop,progress,audio_plan=audio,**options)
                path = target
            elif scan and not any(t.action != "protect" for t in tracks):
                try:
                    auto.run(path,target,tracks,stop,progress,quality=model,audio_plan=audio,**scan,**options)
                except auto.NoTextToErase:
                    progress(0, f"Giữ nguyên hình ảnh vì không có chữ cần xóa: {Path(path).name}")
                else:
                    path = target
            if path != target and audio is not None:
                export_audio_edit(path,target,audio,s.total,s.fps,stop,progress)
                path = target
            image,fps,total = jobs.read_frame(str(path),0)
            if s.total != total or abs(fps-s.fps) > .05:
                raise ValueError(f"Nguồn đã thay đổi thời lượng: {Path(path).name}")
            sound = subprocess.run([cli.ffprobe_path,"-v","error","-select_streams","a:0",
                                    "-show_entries","stream=codec_type","-of","csv=p=0",str(path)],
                                   capture_output=True,check=True,timeout=20,creationflags=flags)
            inputs[s.source] = path,bool(sound.stdout.strip()),image.shape[1],image.shape[0]
        progress(0, f"Đang ghép {len(shots)} đoạn…")
        output = tmp/"result.mp4"
        args = render_args(inputs,shots,output)
        # Avoid the Windows command line limit when many edits share a source.
        if sum(map(len,args)) > 16000:
            index = args.index("-filter_complex")
            graph = tmp/"filters.txt"
            graph.write_text(args[index+1],encoding="ascii")
            args[index:index+2] = ["-filter_complex_script",str(graph)]
        with (tmp/"error.log").open("w+b") as log:
            with subprocess.Popen([cli.ffmpeg_path,*args],stderr=log,creationflags=flags) as proc:
                while proc.poll() is None:
                    if stop.wait(.1):
                        proc.kill()
                        check_stop(stop)
                if proc.returncode:
                    log.seek(0)
                    raise ValueError(log.read().decode(errors="replace")[-400:] or "Không ghép được video.")
        check_stop(stop)
        if os.name == "nt":
            output.rename(dest)
        else:
            os.link(output,dest)
        return str(dest)
