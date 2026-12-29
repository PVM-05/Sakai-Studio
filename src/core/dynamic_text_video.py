# EN: Reads and writes video for the moving text tools, and saves or loads drafts.
# VI: Đọc và ghi video cho công cụ chữ chuyển động, đồng thời lưu và mở bản nháp.
"""Video I/O and translation jobs for the moving text editor."""
from __future__ import annotations

import os
import json
import logging
import re
from fractions import Fraction
import subprocess
import tempfile
from itertools import chain, islice
from contextlib import contextmanager
from copy import copy
from pathlib import Path

import cv2
import numpy as np

from src.ai_engines.sharpen import sharpener
from src.ai_engines.text_strokes import refiner
from src.core import dynamic_text as dt
from src.core.timeline_edit import expand_captions, audio_filter
from src.core.tools.moving_background import FramePainter, MovingBackground, VideoPainter
from src.core.tools.temporal_stability import BackgroundHistory, neighbor_frames, stabilize_backdrop, stabilize_repair
from src.core.tools.common_tools import open_capture_no_hwaccel


@contextmanager
def video(path):
    cap = open_capture_no_hwaccel(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Không mở được video.")
        yield cap
    finally:
        cap.release()


def read_frame(path, index):
    with video(path) as cap:
        if index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Không đọc được khung {index+1}.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 < fps < 1000 or count <= 0:
            raise ValueError("Video thiếu thông tin thời lượng hoặc tốc độ khung hình.")
        return frame, fps, count


def frames(cap, stop):
    while True:
        dt.check_stop(stop)
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


def scan(path, step, stop, progress, bidirectional=False, *, subtitle_rows=False):
    with video(path) as cap:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        def update(n, found):
            if n == 1 or n % 5 == 0 or n == total:
                progress(n, f"Đang quét {n}/{total} · {found} cụm chữ")
        read = dt.read_ocr(max_width=832) if bidirectional else dt.read_ocr()

        shape = None
        def detect(frame):
            nonlocal shape
            shape = frame.shape
            lines = read(frame)
            return dt.join_caption_parts(lines, frame.shape) if subtitle_rows else lines

        if bidirectional:
            tracks = dt.settle_static(dt.scan_motion(frames(cap, stop), lambda _, f: detect(f), step, stop, update, total))
        else:
            tracks = dt.track_frames(frames(cap, stop), detect, step, stop, update, total)
        return dt.consolidate_captions(tracks, shape) if subtitle_rows and shape else tracks


def translate(texts, settings, stop, progress):
    from src.ai_engines.translator import SubtitleBlock, SubtitleTranslator, get_available_gguf_models
    engine = settings.get("engine_type")
    model = settings.get("model_name")
    if engine not in ("google", "llm", "marian", "local_nmt", "gguf"):
        raise ValueError("Hãy lưu cấu hình tại thẻ Dịch phụ đề trước.")
    if engine == "llm" and not settings.get("base_url"):
        raise ValueError("Thiếu địa chỉ dịch vụ. Hãy lưu lại cấu hình dịch.")
    from src.core.ocr_policy import source_code
    source = source_code(settings.get("ocr_source", "zh"))
    if engine in ("marian", "local_nmt"):
        if source == "auto":
            raise ValueError("Chọn ngôn ngữ OCR cụ thể trước khi dùng MarianMT.")
        if f"{source}-vi" not in (model or ""):
            raise ValueError(f"Hãy chọn mô hình MarianMT {source}-vi trong thẻ Dịch phụ đề.")
    if engine == "gguf":
        match = next((p for p in get_available_gguf_models() if p.name == model or str(p) == model), None)
        if not match:
            raise ValueError("Không tìm thấy tệp GGUF đã chọn.")
        model = str(match)
    blocks = [SubtitleBlock(index=i, text=text) for i, text in enumerate(dict.fromkeys(texts), 1)]
    dt.check_stop(stop)
    service = SubtitleTranslator(engine=engine, api_key=settings.get("api_key") or "",
                                 api_base=settings.get("base_url"), model=model or "").translator
    try:
        if settings.get("custom_prompt") and hasattr(service, "custom_prompt"):
            service.custom_prompt = settings["custom_prompt"] + "\nReturn only a JSON array of translated strings."
        service.translate_blocks(blocks, source_lang=source, target_lang="vi",
                                 cancel_callback=stop.is_set,
                                 progress_callback=lambda p, msg: progress(int(p*100), msg))
        dt.check_stop(stop)
        return {b.text: b.translated_text for b in blocks}
    finally:
        if hasattr(service, "unload"):
            service.unload()


# EN: Runs LaMa at a limited size to fit in GPU memory, then pastes the result back at full
# size.
# VI: Chạy LaMa ở kích thước giới hạn để vừa bộ nhớ đồ họa, rồi ghép kết quả về kích thước
# gốc.
class CompactLama:
    """Run the same network at a bounded working size, compositing only inside the source mask."""

    group_gap = 25

    def __init__(self, engine):
        self.engine = engine

    def inpaint(self, image, mask):
        h,w = mask.shape
        # Two stable FFT shapes avoid allocating a new GPU plan for each moving crop.
        shape = (512,128) if w >= 2.7*h else (320,224)
        if h > w:
            shape = shape[::-1]
        small = cv2.resize(image,shape,interpolation=cv2.INTER_AREA)
        holes = cv2.resize(mask,shape,interpolation=cv2.INTER_AREA)
        holes = cv2.dilate(np.where(holes>0,255,0).astype(np.uint8),np.ones((3,3),np.uint8))
        # Optimizing the traced FFT graph on its second call can stall a short
        # preview for many seconds. Scope this to compact inference only.
        import torch
        with torch.jit.optimized_execution(False):
            clean = self.engine.inpaint(small,holes)
        return cv2.resize(clean,(w,h),interpolation=cv2.INTER_CUBIC)


@contextmanager
def model(use_lama):
    if not use_lama or use_lama=="overlay":
        yield None
        return
    import gc
    import torch
    from src.ai_engines.inpaint.lama_inpaint import LamaInpaint
    from src.core.tools.model_config import ModelConfig
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_lama=="video":
        from src.ai_engines.inpaint.propainter_inpaint import PropainterInpaint
        engine = PropainterInpaint(device,ModelConfig().PROPAINTER_MODEL_DIR,48,use_fp16=device.type=="cuda")
        try:
            yield engine
        finally:
            del engine.fix_raft,engine.fix_flow_complete,engine.model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return
    engine = LamaInpaint(device, str(Path(ModelConfig().LAMA_MODEL_DIR)/"big-lama.pt"))
    try:
        yield CompactLama(engine) if use_lama == "compact" else engine
    finally:
        del engine.model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def preview(frame, tracks, index, use_lama, stop, careful=False, sharp=False):
    dt.check_stop(stop)
    # Mô hình video cần nhiều khung liền nhau. Xem một khung dùng LaMa để có kết quả nhanh.
    tracks = expand_captions(tracks)
    overlay = use_lama=="overlay"
    with (model("compact" if use_lama=="video" else use_lama) as engine, refiner(careful and not overlay) as refine,
          sharpener(sharp and not overlay) as redraw):
        if redraw:
            erased = [copy(t) for t in tracks]
            for t in erased:
                t.action = "erase" if t.action=="replace" else t.action
            return dt.compose(frame,redraw(dt.render(frame,erased,index,engine,refine=refine)),tracks,index)
        return dt.render(frame, tracks, index, engine,overlay_only=use_lama=="overlay",refine=refine)


def _roomy(inpaint, refine):
    """Let the stroke model and the text reader leave the graphics memory during each run of the video model.

    Windows moves what does not fit to system memory instead of failing, which is many times slower. So each run
    may only use what other programs leave free. Past that it fails at once and the painter picks a smaller size.
    """
    import torch
    from src.ai_engines import text_reader

    def run(images, masks):
        if refine:
            refine.find.rest()
        text_reader.rest_all()
        try:
            with text_reader.within_free_memory():
                return inpaint(images,masks)
        finally:
            torch.cuda.empty_cache()
    return run


def _rescue():
    """Paint frame by frame with LaMa, which moves to the processor when the graphics memory is full."""
    engine = None

    def paint(image, hole):
        nonlocal engine
        if engine is None:
            import torch
            from src.ai_engines.inpaint.lama_inpaint import LamaInpaint
            from src.core.tools.model_config import ModelConfig
            logging.warning("Hết bộ nhớ đồ họa khi vẽ nền, chuyển sang LaMa cho đoạn này.")
            torch.cuda.empty_cache()
            engine = LamaInpaint(torch.device("cpu"),str(Path(ModelConfig().LAMA_MODEL_DIR)/"big-lama.pt"))
        return dt.fill_region(image,hole,engine)
    return paint


def _media_options(cli, source, fps):
    rate = str(fps)
    audio = ["-c:a", "aac", "-b:a", "192k"]
    colour = []
    if cli.ffprobe_path:
        try:
            probe = subprocess.run([cli.ffprobe_path, "-v","error","-show_entries",
                                    "stream=codec_type,codec_name,r_frame_rate,color_space","-of","json",str(source)],
                                   capture_output=True,timeout=10,check=True,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            streams = json.loads(probe.stdout)["streams"]
            codecs = [s.get("codec_name") for s in streams if s.get("codec_type")=="audio"]
            if codecs and all(c=="aac" for c in codecs):
                audio = ["-c:a","copy"]
            for s in streams:
                if s.get("codec_type")=="video":
                    if s.get("color_space")=="bt709":
                        # Frames go to BGR and back with the same matrix, so the label of the source still holds.
                        colour = ["-bsf:v","h264_metadata=colour_primaries=1:transfer_characteristics=1:"
                                  "matrix_coefficients=1:video_full_range_flag=0"]
                    exact = Fraction(s["r_frame_rate"])
                    if abs(float(exact)-fps)<0.0001:
                        rate = str(exact)
                    break
        except (OSError,subprocess.SubprocessError,KeyError,ValueError,ZeroDivisionError):
            pass
    return rate,audio+colour


def _encoder(quick):
    """Encode on the graphics card. It is probed first, as an old driver lists an encoder that cannot open."""
    from src.core.config import config
    from src.core.tools.video_io import FFmpegVideoWriter
    if config.hardwareAcceleration.value and FFmpegVideoWriter.detect_gpu_encoder() == "h264_nvenc":
        return ["-c:v","h264_nvenc","-preset","p5","-rc","vbr","-cq","25" if quick else "23","-b:v","0",
                "-bf","3","-spatial-aq","1","-temporal-aq","1"]
    return ["-c:v","libx264","-preset","veryfast" if quick else "fast","-crf","17"]


def _paint_stream(stream_in, shape, active, use_lama, engine, refine, redraw, stop, write, *,
                  batches=None, stabilize=False, start_index=0):
    """Use the same masks, temporal neighbours and compositing order in preview and export."""
    starts = sorted(active, key=lambda t: t.start, reverse=True)
    last_required = max((t.end for t in active), default=-1)
    boundary = 0
    current = []
    recent = []
    history = BackgroundHistory()
    halt = lambda: dt.check_stop(stop)
    painter = (VideoPainter(_roomy(engine.inpaint,refine),stop=halt,rescue=_rescue()) if use_lama=="video" else
               FramePainter(lambda image,hole:dt.fill_region(image,hole,engine),history))
    background = MovingBackground(painter,stop=halt)

    def finish(clean, source_frame, drawn, k):
        dt.check_stop(stop)
        write(dt.compose(source_frame,redraw(clean) if redraw else clean,drawn,k))

    def restored_frames():
        nonlocal current, recent, starts, boundary, last_required
        stream = neighbor_frames(stream_in, stabilize and use_lama=="overlay")
        for i, (before,frame,after) in enumerate(stream, start_index):
            if batches is not None and i == boundary:
                boundary, group = next(batches, (i, []))
                starts = sorted((t for t in group if t.action != "keep"),
                                key=lambda t: t.start, reverse=True)
                if boundary <= i or any(t.start < i or t.end >= boundary for t in starts):
                    raise ValueError("Thiếu dữ liệu theo dõi hoặc sai phạm vi đoạn video.")
                if starts:
                    last_required = max(t.end for t in starts)
                dt.check_stop(stop)
            while starts and starts[-1].start <= i:
                current.append(starts.pop())
            recent = [t for t in recent+current if t.end < i <= t.end+dt.FADE_MARGIN]
            current = [t for t in current if t.end >= i]
            if frame.shape != shape:
                raise ValueError("Kích thước khung hình thay đổi trong video.")
            if before is not None and after is not None:
                frame = stabilize_backdrop(before,frame,after,current,i)
            if use_lama=="overlay":
                write(dt.render(frame, current, i, engine,overlay_only=True,history=history))
                continue
            near = recent+current+[t for t in reversed(starts) if t.start<=i+dt.FADE_MARGIN]
            hole,blocked = dt.removal_mask(frame.shape,near,i,frame,refine)
            yield from background.push(
                frame, hole, blocked, (i, frame, list(current), hole),
                [t.quad(i) for t in current if t.action != "protect"])
        yield from background.flush()

    def repair_input(item):
        return (item[1], item[0][3]) if item is not None else None

    for left, item, right in neighbor_frames(restored_frames(), stabilize and use_lama != "overlay"):
        (k, source_frame, drawn, _), clean = item
        if left is not None and right is not None:
            clean = stabilize_repair(repair_input(left), repair_input(item), repair_input(right))
        finish(clean, source_frame, drawn, k)
    return boundary, last_required


def motion_preview(source, tracks, index, fps, total, use_lama, stop, progress, *,
                   stabilize=True, careful=False, sharp=False):
    """Return a bounded loop without writing files or seeking the player."""
    dt.check_stop(stop)
    length = min(total, max(2, round(fps * 1.5)), 90)
    begin = max(0, min(total-length, index-length//3))
    active = [t for t in expand_captions(tracks) if t.end >= begin and t.start < begin+length and t.action != "keep"]
    if not any(t.action in ("erase", "replace") for t in active):
        raise ValueError("Đặt đầu phát vào đoạn có chữ cần xử lý.")
    output = []
    with (video(source) as cap, model(use_lama) as engine, refiner(careful and use_lama!="overlay") as refine,
          sharpener(sharp and use_lama!="overlay") as redraw):
        if begin and not cap.set(cv2.CAP_PROP_POS_FRAMES, begin):
            raise ValueError("Không thể tới đoạn cần xem.")
        stream = islice(frames(cap, stop), length)
        first = next(stream, None)
        if first is None:
            raise ValueError("Không đọc được đoạn cần xem.")
        h, w = first.shape[:2]
        scale = min(1., 960/w, 540/h)

        def collect(frame):
            dt.check_stop(stop)
            output.append(cv2.resize(frame, (max(1,round(w*scale)), max(1,round(h*scale))), interpolation=cv2.INTER_AREA))
            progress(round(total*len(output)/length), f"Đang dựng thử {len(output)}/{length} khung")

        _paint_stream(chain([first], stream), first.shape, active, use_lama, engine, refine, redraw,
                      stop, collect, stabilize=stabilize, start_index=begin)
    if len(output) != length:
        raise ValueError("Không đọc đủ khung hình để xem thử.")
    return begin, output


def export(source, destination, tracks, use_lama, stop, progress, *, batches=None, stabilize=False, careful=False, sharp=False, audio_plan=None):
    """Optional chronological (exclusive end, tracks) batches support long scans in progress.

    `careful` narrows the mask with the stroke model, which shares the graphics memory with the painter.
    `sharp` redraws every restored frame before the translations go on top, so the new text stays as drawn.
    """
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    from src.core.tools.process_manager import ProcessManager
    path = Path(destination)
    if path.resolve() == Path(source).resolve() or (path.exists() and path.samefile(source)):
        raise ValueError("Hãy chọn tệp khác video gốc.")
    active = [t for t in expand_captions(tracks) if t.action != "keep" and (use_lama!="overlay" or t.action in ("protect","replace") or t.touchup)]
    if not any(t.action!="protect" for t in active) and batches is None:
        raise ValueError("Chưa chọn cụm chữ để xử lý.")
    if active and batches is not None:
        raise ValueError("Chỉ dùng một nguồn dữ liệu chữ.")
    if any(t.action == "replace" and not t.vi.strip() for t in active):
        raise ValueError("Còn cụm chữ cần Việt hóa chưa có bản dịch.")
    dt.check_stop(stop)
    if active and all(t.caption_only or t.action == "protect" for t in active):
        use_lama = "overlay"
    first, fps, total = read_frame(source, 0)
    h,w = first.shape[:2]
    manager = ProcessManager.instance()
    cli = FFmpegCLI.instance()
    rate,audio = _media_options(cli,source,fps)
    dt.check_stop(stop)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".sakai-") as tmp:
        target = Path(tmp)/"result.mp4"
        from src.core.audio_stems import StemMix
        mapping = ["-map", "1:a?"]
        soundtrack = str(source)
        if isinstance(audio_plan, StemMix):
            progress(0,"Đang trộn lời thoại với nền gốc…")
            soundtrack = audio_plan.render(Path(tmp)/"mix.wav",fps,total,stop)
            audio = ["-c:a","aac","-b:a","192k"] + (audio[audio.index("-bsf:v"):] if "-bsf:v" in audio else [])
        elif audio_plan is not None:
            graph = Path(tmp)/"audio.txt"
            graph.write_text(audio_filter(audio_plan, total, fps), encoding="ascii")
            mapping = ["-filter_complex_script", str(graph), "-map", "[edited]"]
            audio = ["-c:a", "aac", "-b:a", "192k"] + (audio[audio.index("-bsf:v"):] if "-bsf:v" in audio else [])
        cmd = [cli.ffmpeg_path, "-v", "error", "-nostdin",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{w}x{h}",
               "-framerate", rate, "-i", "pipe:0", "-i", soundtrack,
               "-map", "0:v:0", *mapping, *_encoder(use_lama in ("compact","overlay")),
               # The default conversion rounds down, which darkens every frame and tints it green.
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp",
               "-pix_fmt", "yuv420p",
               *audio, "-movflags", "+faststart", str(target)]
        with (video(source) as cap, model(use_lama) as engine, refiner(careful and use_lama!="overlay") as refine,
              sharpener(sharp and use_lama!="overlay") as redraw, tempfile.TemporaryFile() as errors):
            dt.check_stop(stop)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            key = manager.add_process(proc)
            written = 0
            try:
                def write(processed):
                    nonlocal written
                    dt.check_stop(stop)
                    proc.stdin.write(processed.tobytes())
                    written += 1
                    if written % 5 == 1:
                        note = f" · {refine.skipped} lượt thiếu bộ nhớ, tách nét thường" if refine and refine.skipped else ""
                        progress(written, f"Đang xuất {written}/{total}{note}")

                boundary, last_required = _paint_stream(
                    frames(cap, stop), first.shape, active, use_lama, engine, refine, redraw, stop, write,
                    batches=batches, stabilize=stabilize)
                proc.stdin.close()
                while proc.poll() is None:
                    dt.check_stop(stop)
                    stop.wait(0.1)
                if proc.returncode:
                    raise BrokenPipeError()
            except BrokenPipeError as exc:
                errors.seek(0)
                raise RuntimeError("Không thể mã hóa video. " + errors.read().decode(errors="replace")[-350:]) from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                manager.remove_process(key)
                if not proc.stdin.closed:
                    proc.stdin.close()
        if not written or written < total-1 or written <= last_required or (
                batches is not None and (written != boundary or last_required < 0)):
            raise ValueError("Không đọc đủ khung hình. Đã giữ nguyên tệp đích.")
        dt.check_stop(stop)
        os.replace(target, path)
    return str(path)


def _identity(source):
    source = Path(source)
    stat = source.stat()
    return [source.name, stat.st_size, stat.st_mtime_ns]


# EN: The draft holds text, positions and the identity of the video, not the images.
# VI: Bản nháp chứa chữ, vị trí và thông tin nhận dạng video, không chứa hình ảnh.
def save_draft(path, source, tracks, *, mode=None, project=None):
    """Store only text, geometry and video identity. Never copy translation settings."""
    from PySide6.QtCore import QSaveFile, QIODevice
    if Path(path).resolve() == Path(source).resolve() or (Path(path).exists() and Path(path).samefile(source)):
        raise ValueError("Không ghi bản nháp vào video gốc.")
    data = pack_draft(source,tracks,mode=mode,project=project)
    buf = json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
    file = QSaveFile(str(path))
    if not file.open(QIODevice.WriteOnly) or file.write(buf)!=len(buf) or not file.commit():
        raise OSError(file.errorString())


def pack_draft(source, tracks, *, mode=None, project=None):
    data = {"version":1, "video":_identity(source), "tracks":[
        {"text":t.text, "vi":t.vi, "action":t.action, "review_reason":t.review_reason, "style":t.style, "light":t.light, "start":t.start, "end":t.end,
         "fade_in":t.fade_in,"fade_out":t.fade_out,"touchup":t.touchup,"companion":t.companion,"face":t.face,"caption_only":t.caption_only,"font_scale":t.font_scale,"ink":t.ink,"outline":t.outline,
         "windows":t.windows, "segment_text":t.segment_text, "samples":{i:q.tolist() for i,q in t.samples.items()},
         "corrections":{i:q.tolist() for i,q in t.corrections.items()}} for t in tracks]}
    if project is not None:
        data["project"] = project
    if mode is not None:
        data["mode"] = mode
    return data


def load_draft(path, source, total, *, with_mode=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return unpack_draft(data,source,total,with_mode=with_mode)


def unpack_draft(data, source, total, *, with_mode=False):
    if data.get("version") != 1 or data.get("video") != _identity(source):
        raise ValueError("Bản nháp không khớp với video đang mở.")

    def points(mapping):
        result = {}
        for k,v in mapping.items():
            q = np.asarray(v,np.float32)
            if not 0 <= int(k) < total or q.shape != (4,2) or not np.isfinite(q).all() or np.abs(q).max()>65536:
                raise ValueError("Tọa độ bản nháp không hợp lệ.")
            result[int(k)] = q
        return result

    tracks = []
    for row in data["tracks"]:
        t = dt.Track(str(row["text"]),points(row["samples"]),str(row["vi"]),row["action"],
                     bool(row["light"]),points(row["corrections"]),row.get("style","plain"),
                     row.get("touchup") is True,row.get("face","bold"),row.get("ink",""),
                     row.get("outline",True) is True)
        t.caption_only = row.get("caption_only") is True
        t.font_scale = row.get("font_scale",100)
        if type(t.font_scale) is not int or not 50 <= t.font_scale <= 180:
            raise ValueError("Cỡ chữ trong bản nháp không hợp lệ.")
        t.companion = row.get("companion") is True
        t.review_reason = str(row.get("review_reason") or "")[:180]
        for key in ("fade_in","fade_out"):
            value = row.get(key,0)
            if type(value) is not int or not 0<=value<=10000:
                raise ValueError("Thời lượng hiệu ứng không hợp lệ.")
            setattr(t,key,value)
        # Older drafts stored opaque backplates as styles. Preserve the ink only.
        if t.style in ("paper","navy","teal","red","chat"):
            t.style = "plain"
        if t.face not in dt.FACES or (t.ink and not re.fullmatch("#[a-fA-F0-9]{6}",t.ink)):
            raise ValueError("Phông chữ hoặc màu trong bản nháp không hợp lệ.")
        start,end = int(row["start"]),int(row["end"])
        if t.action not in ("keep","erase","replace","protect") or not t.start <= start <= end <= t.end:
            raise ValueError("Thời gian hoặc thao tác trong bản nháp không hợp lệ.")
        t.start,t.end = start,end
        t.segment_text = {int(k):str(v) for k,v in row.get("segment_text",{}).items()}
        if row.get("windows") is not None:
            t.windows = []
            for a,b,src in row["windows"]:
                if not all(type(n) is int for n in (a,b,src)) or not (0 <= a < b <= total and 0 <= src < total):
                    raise ValueError("Mốc phụ đề không hợp lệ.")
                t.windows.append((a,b,src))
        tracks.append(t)
    return (tracks,data.get("mode")) if with_mode else tracks
