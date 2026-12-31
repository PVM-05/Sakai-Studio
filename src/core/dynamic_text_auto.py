# EN: Automatic removal and translation of moving text, built on dynamic_text.py.
# VI: Tự động xóa và Việt hóa chữ chuyển động, dựa trên dynamic_text.py.
"""Automatic multilingual text removal using the moving text editor's renderer."""
from copy import copy
from difflib import SequenceMatcher
from itertools import islice
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from src.core import dynamic_text as dt, dynamic_text_video as jobs


def _overlap(a, b):
    area = min(cv2.contourArea(a), cv2.contourArea(b))
    return area > 0 and cv2.intersectConvexConvex(a,b)[0] >= 0.55*area


def _flag_uncertain(tracks):
    """Keep ambiguous single glyphs and short-lived OCR noise for review."""
    for t in tracks:
        if dt.ambiguous_glyph(t.text):
            middle = (t.start+t.end)//2
            # The last glyph of a line that OCR split off belongs to that line.
            if not (dt.is_chinese(t.text) and any(
                    u is not t and u.start<=middle<=u.end and not dt.ambiguous_glyph(u.text)
                    and _beside(t.quad(middle),u.quad(middle)) for u in tracks)):
                t.action = "keep"


def _line_geometry(track):
    """Sample the entire trajectory, including pans that return to the starting point."""
    span = track.end - track.start
    quads = np.stack([track.quad(track.start + round(span*k/6)) for k in range(7)])
    centres = quads.mean(axis=1)
    heights = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    widths = np.linalg.norm(quads[:, 1] - quads[:, 0], axis=1)
    height = max(1., float(np.median(heights)))
    motion = np.linalg.norm(np.ptp(centres, axis=0)) / height
    scale = max(np.ptp(heights)/height, np.ptp(widths)/max(1., float(np.median(widths))))
    return np.median(centres, axis=0), height, motion, scale


def _keep_moving_signs(tracks):
    for t in tracks:
        if t.action == "erase" and t.end > t.start:
            _, _, motion, scale = _line_geometry(t)
            if motion > 0.6 or scale > 0.32:
                t.action = "keep"


def _caption_evidence(tracks, shape, fps, rows):
    """Return reasons to hold back possible scene text. Never change manual actions."""
    h, w = shape[:2]
    fps = max(1., fps)
    held = {}
    candidates = []
    for t in tracks:
        centre, height, motion, scale = _line_geometry(t)
        x, y = centre
        duration = (t.end - t.start + 1) / fps
        if motion > 0.6 or scale > 0.32:
            held[id(t)] = "Chữ di chuyển hoặc đổi kích thước theo cảnh"
        elif duration > 8:
            held[id(t)] = "Cùng một nội dung trên 8 giây"
        elif duration < 0.16:
            held[id(t)] = "Chữ xuất hiện quá ngắn"
        elif abs(x/w - 0.5) > 0.085:
            held[id(t)] = "Chữ lệch giữa khung hình"
        else:
            key = "".join(c for c in t.text.casefold() if c.isalnum())
            candidates.append((t, float(y), height, key))

    # Require another sentence in the same place at a DIFFERENT time.
    # Simultaneous lines, OCR spelling jitter and stationary signs are not evidence.
    candidates.sort(key=lambda item: item[0].start)
    confirmed = set()
    for i, (t, y, height, key) in enumerate(candidates):
        if any(abs(y - row*h) <= 0.3*height and 0.75 < height/(size*h) < 1.35
               for row, size in rows):
            confirmed.add(id(t))
        for j in range(i + 1, len(candidates)):
            other, cy, ch, text = candidates[j]
            if other.start - t.end > 8*fps:
                break
            if other.start <= t.end or abs(cy-y) > 0.32*min(ch, height) or not 0.72 < ch/height < 1.4:
                continue
            if text == key or SequenceMatcher(None, key, text).ratio() >= 0.8:
                continue
            confirmed.update((id(t), id(other)))
    for t, *_ in candidates:
        if id(t) not in confirmed:
            held[id(t)] = "Chưa thấy câu khác thay thế ở cùng vị trí"
    return held


def _guard_subtitles(tracks, shape, fps, rows):
    pending = [t for t in tracks if t.action == "erase"]
    held = _caption_evidence(pending, shape, fps, rows)
    for t in pending:
        if id(t) in held:
            t.action = "keep"
            t.review_reason = held[id(t)]


def _keep_body_text(tracks, shape):
    """Leave the fine print of a page alone when OCR reads it differently every time.

    Erasing such lines smears the page, and their readings are too poor to translate.
    """
    small = [t for t in tracks if t.action=="erase" and
             min(dt._dimensions(t.quad(t.start))) < 0.045*shape[0]]
    if len(small) < 12:
        return

    def rereads(t):
        for u in small:
            if u is t or u.start > t.end+4 or t.start > u.end+4:
                continue
            k = min(max(t.start,u.start),t.end)
            other = u.quad(min(max(k,u.start),u.end))
            if _overlap(t.quad(k),other) and SequenceMatcher(None,t.text,u.text).ratio() < 0.6:
                return True
        return False

    doubtful = {id(t) for t in small if rereads(t)}
    for t in small:
        page = [u for u in small if u.start<=t.end and u.end>=t.start]
        if len(page) >= 12 and sum(id(u) in doubtful for u in page) >= 0.3*len(page):
            t.action = "keep"


def _beside(q, line):
    """Whether a small box continues a text line, measured along that line."""
    w,h = dt._dimensions(line)
    if w < h or min(dt._dimensions(q)) < 4:
        return False
    flat = np.float32([[0,0],[w,0],[w,h],[0,h]])
    local = cv2.perspectiveTransform(q[None].astype(np.float32),cv2.getPerspectiveTransform(np.float32(line),flat))[0]
    left,top = local.min(0)
    right,bottom = local.max(0)
    return (0.4*h <= bottom-top <= 1.7*h and abs((top+bottom)/2-h/2) <= 0.45*h
            and -0.6*h <= max(left-w,-right) <= 0.6*h)


def _bounds(q):
    x,y,w,h = cv2.boundingRect(q)
    return x,y,x+w,y+h


def _attached(a, b):
    """Two horizontal lines stacked like a caption and its translation."""
    ax,ay,ar,ab = _bounds(a)
    bx,by,br,bb = _bounds(b)
    line = min(ab-ay,bb-by)
    if ar-ax < ab-ay or br-bx < bb-by:
        return False
    return (max(ay,by)-min(ab,bb) < 0.8*line and abs((ay+ab)-(by+bb)) > line
            and min(ar,br)-max(ax,bx) >= 0.6*min(ar-ax,br-bx))


def _readable(text):
    return sum(c.isalpha() for c in text) >= 2


def _level(q):
    """A line of text lying flat. Subtitles always do, signs seen at an angle do not."""
    dx,dy = q[1]-q[0]
    return dx > 0 and abs(dy) < 0.07*dx


def locate_captions(readings, shape):
    """Rows where the video keeps printing new centred lines, as (height on screen, line height).

    Takes the readings of frames spread over the whole video. Empty when there is no such habit.
    """
    h,w = shape[:2]
    rows,low = [],set()
    for k,frame in enumerate(readings):
        for text,q in frame:
            x,y,r,b = _bounds(q)
            middle,line = (y+b)/2/h,(b-y)/h
            if middle < 0.7 or r-x < 1.2*(b-y) or not _readable(text) or not 0.25 < (x+r)/2/w < 0.75:
                continue
            low.add(k)
            if abs((x+r)/2/w-0.5) > 0.03:
                continue
            for row in rows:
                if abs(middle-np.median(row["y"])) < 0.012 and 0.65 < line/np.median(row["h"]) < 1.5:
                    break
            else:
                row = {"y":[],"h":[],"frames":set(),"texts":[]}
                rows.append(row)
            row["y"].append(middle)
            row["h"].append(line)
            row["frames"].add(k)
            row["texts"].append(text)
    # A sign or a channel name also stays in its row, but it repeats the same words.
    rows = [r for r in rows if len(r["frames"]) >= 4 and len(set(r["texts"])) >= 0.7*len(r["texts"])]
    if len(set().union(*(r["frames"] for r in rows))) < 0.6*len(low):
        return []
    return [(float(np.median(r["y"])),float(np.median(r["h"]))) for r in rows]


def _captions(readings, shape, rows):
    """Readings printed in the subtitle rows, with the lines wrapped above or below them."""
    h,w = shape[:2]
    boxes = [_bounds(q) for _,q in readings]
    centred = lambda x,r: abs((x+r)/2/w-0.5) <= 0.05
    picked = set()
    for middle,line in rows:
        row = [i for i,(x,y,r,b) in enumerate(boxes) if _level(readings[i][1])
               and abs((y+b)/2/h-middle) <= 0.4*line and 0.5 < (b-y)/h/line < 1.8]
        # OCR may split one line into pieces that are only centred together.
        if row and centred(min(boxes[i][0] for i in row),max(boxes[i][2] for i in row)):
            picked.update(row)
        else:
            picked.update(i for i in row if centred(boxes[i][0],boxes[i][2]))
    front = picked
    while front:
        front = {i for i,(x,y,r,b) in enumerate(boxes) if i not in picked and centred(x,r) and _level(readings[i][1])
                 and any(_attached(readings[i][1],readings[j][1]) and 0.5 < (b-y)/(boxes[j][3]-boxes[j][1]) < 1.8 for j in front)}
        picked |= front
    return picked


def wanted(readings, shape, scope="chinese", rows=()):
    """Pick the readings to process and tell which ones only translate a Chinese line.

    "chinese" takes Chinese text and the lines attached to it, "subtitle" only horizontal
    lines near the bottom centre, "all" every readable line. `rows` from `locate_captions` tells
    exactly where the subtitles of this video are.
    """
    h,w = shape[:2]

    def caption(q):
        x,y,r,b = _bounds(q)
        return _level(q) and (y+b)/2 > 0.75*h and r-x > 1.2*(b-y) and 0.25*w < (x+r)/2 < 0.75*w

    chinese = {i for i,(text,_) in enumerate(readings) if dt.is_chinese(text)}
    others = {i for i,(text,_) in enumerate(readings) if i not in chinese and _readable(text)}
    companions,front = set(),chinese
    while front:
        front = {i for i in others-companions if any(_attached(readings[i][1],readings[j][1]) for j in front)}
        companions |= front
    picked = chinese|companions if scope=="chinese" else chinese|others
    if scope=="subtitle":
        picked &= _captions(readings,shape,rows) if rows else {i for i in picked if caption(readings[i][1])}
    return picked,companions


def mark_companions(tracks):
    """Lines printed next to a Chinese caption repeat its meaning, so they are never translated."""
    for t in tracks:
        if dt.is_chinese(t.text) or not _readable(t.text):
            continue
        middle = (t.start+t.end)//2
        group = [u for u in tracks if u.start<=middle<=u.end]
        _,companions = wanted([(u.text,u.quad(middle)) for u in group],(1,1))
        t.companion = group.index(t) in companions


def choose(tracks, shape, scope, protect_corner, *, fps=None, explain=False):
    """Rows of a finished scan that the automatic run would have processed."""
    picked,logos,rows = [],[],()
    total = max((t.end for t in tracks),default=0)+1
    if total >= 600:
        frames = [[(t.text,t.quad(i)) for t in tracks if t.start<=i<=t.end]
                  for i in (int((k+0.5)*total/24) for k in range(24))]
        logos = locate_logos(frames[::2],shape) if protect_corner else []
        rows = locate_captions(frames,shape) if scope=="subtitle" else ()

    def logo(t):
        q = t.quad(t.start)
        return not _without_logos([(t.text,q)],logos) if logos else dt.logo_corner(q,shape)

    # Only attached bilingual lines and split captions need neighbours.
    # For plain per-box filtering, avoid comparing every pair of tracks.
    grouped = scope == "chinese" or (scope == "subtitle" and bool(rows))
    for t in tracks:
        group = [u for u in tracks if u.start<=t.start<=u.end] if grouped else [t]
        inside,_ = wanted([(u.text,u.quad(t.start)) for u in group],shape,scope,rows)
        if (group.index(t) in inside and t.action!="protect" and not dt.ambiguous_glyph(t.text)
                and not (protect_corner and logo(t))):
            picked.append(t)
    if scope == "subtitle" and fps:
        held = _caption_evidence(picked, shape, fps, rows)
        if explain:
            for t in tracks:
                t.review_reason = held.get(id(t), "")
        picked = [t for t in picked if id(t) not in held]
    return picked


def _split_logo(readings, logos, shape):
    """Take the channel name out of a line that OCR joined to the text beside it.

    The name is known from the frames where it was read alone.
    """
    corner = [(text,q) for text,q in readings if dt.logo_corner(q,shape)]
    names = [text for text,_ in corner if dt.is_chinese(text) and len(text) >= 4]
    for name in names:
        logos[name] = max(_bounds(q)[2] for _,q in corner)
    result = []
    for text,q in readings:
        name = next((n for n in logos if text.startswith(n) and len(text) >= len(n)+2),None)
        width,height = q[1,0]-q[0,0],q[3,1]-q[0,1]
        if (name is None or dt.logo_corner(q,shape) or q[:,1].mean() > 0.1*shape[0]
                or q[0,0] > logos[name] or logos[name] > q[1,0]-height):
            result.append((text,q))
            continue
        share = max(0,(logos[name]-q[0,0])/width)
        rest = q.copy()
        rest[0],rest[3] = q[0]+(q[1]-q[0])*share,q[3]+(q[2]-q[3])*share
        result += [(name,np.float32([q[0],rest[0],rest[3],q[3]])),(text[len(name):],rest)]
    return result


def locate_logos(readings, shape):
    """Boxes of the channel names that stay in one corner while everything else changes.

    Takes the readings of frames spread over the whole video. A scene never lasts through
    half of them, a channel name does.
    """
    h,w = shape[:2]
    clusters = []
    for k,frame in enumerate(readings):
        for text,q in frame:
            x,y = q.mean(0)/[w,h]
            left,top,right,bottom = _bounds(q)
            if 0.3 < x < 0.7 or 0.15 < y < 0.85 or bottom-top > 0.12*h or right-left > 0.4*w:
                continue
            for c in clusters:
                a = c["box"]
                same = min(bottom,a[3])-max(top,a[1]) > 0.6*min(bottom-top,a[3]-a[1])
                if same and min(right,a[2])-max(left,a[0]) > 0.6*min(right-left,a[2]-a[0]):
                    c["boxes"].append((left,top,right,bottom))
                    c["seen"].add(k)
                    c["texts"].append(text)
                    c["box"] = tuple(np.median(c["boxes"],0))
                    break
            else:
                clusters.append({"box":(left,top,right,bottom),"boxes":[(left,top,right,bottom)],
                                 "seen":{k},"texts":[text]})
    found = []
    for c in clusters:
        # Subtitles also return to one place, but never with the same words.
        # The reading that most others agree with stands for the name, as OCR spells it many ways.
        alike = max(sum(name in t or t in name or SequenceMatcher(None,name,t).ratio() >= 0.6 for t in c["texts"])
                    for name in set(c["texts"]))
        if len(c["seen"]) >= max(4,0.4*len(readings)) and alike >= 0.7*len(c["texts"]):
            boxes = np.float32(c["boxes"])
            # OCR reads the name and the site beside it as one line or as two.
            found.append((*np.percentile(boxes[:,:2],10,axis=0),*np.percentile(boxes[:,2:],90,axis=0)))
    return [tuple(float(v) for v in box) for box in found]


# EN: First looks over the whole video to find channel logos and subtitle rows, which are
# treated differently.
# VI: Xem lướt toàn bộ video để tìm logo kênh và các hàng phụ đề, vì hai loại này được xử lý
# khác nhau.
def survey(source, stop, protect_corner, scope):
    """Channel names and subtitle rows of the whole video, whichever the choices call for."""
    if scope != "subtitle":
        return (find_logos(source,stop) if protect_corner else None),()
    readings,shape = _look_over(source,stop,24)
    if not readings:
        return None,()
    return (locate_logos(readings,shape) if protect_corner else None),locate_captions(readings,shape)


def find_logos(source, stop, count=12):
    """Channel names of the video. None when it is too short to tell."""
    readings,shape = _look_over(source,stop,count)
    return locate_logos(readings,shape) if readings else None


def _look_over(source, stop, count):
    """Read frames spread over the video before scanning it. Nothing when it is under 20 seconds."""
    _,fps,total = jobs.read_frame(source,0)
    if total < 20*fps:
        return [],None
    read = dt.read_ocr(832)
    readings,shape = [],None
    for k in range(count):
        dt.check_stop(stop)
        try:
            frame,_,_ = jobs.read_frame(source,int((k+0.5)*total/count))
        except ValueError:
            continue
        shape = frame.shape
        readings.append(read(frame))
    return readings,shape


def _without_logos(readings, logos):
    """Drop the channel names and cut them off the lines that OCR joined to them."""
    result = []
    for text,q in readings:
        for left,top,right,bottom in logos:
            x0,y0,x1,y1 = _bounds(q)
            row = min(y1,bottom)-max(y0,top)
            if row < 0.5*min(y1-y0,bottom-top) or y1-y0 > 1.6*(bottom-top):
                continue
            covered = min(x1,right)-max(x0,left)
            if covered <= 0.3*(bottom-top):
                continue
            if covered >= 0.75*(x1-x0) or len(text) < 4:
                break
            # Keep the longer part beside the name.
            start,end = (0,(left-x0)/(x1-x0)) if left-x0 > x1-right else ((right-x0)/(x1-x0),1)
            if (end-start)*(x1-x0) < 0.8*(y1-y0):
                break
            a,b,c,d = q
            q = np.float32([a+(b-a)*start,a+(b-a)*end,d+(c-d)*end,d+(c-d)*start])
            text = text[round(start*len(text)):round(end*len(text))]
        else:
            if text:
                result.append((text,q))
    return result


def _reader(protect_corner, stop, *, samples=None, scope="chinese", logos=None, rows=()):
    # Large tilted letters are found best at 832 pixels wide, but signs with letters under 10 pixels high are lost.
    # The wider pass only adds what the first one missed.
    primary = dt.read_ocr(832,dense=True)
    fine = dt.read_ocr(1152,dense=True,engine=getattr(primary,"engine",None))
    secondary = None
    names = {}
    # Without a survey of the video, spare the corner where channel names usually are.
    corner = protect_corner and not logos

    def detect(index, frame):
        nonlocal secondary
        found = []
        engines = [primary,fine]
        if index % 30 == 0 and getattr(getattr(primary, "engine", None), "supports_dense", True):
            if secondary is None:
                secondary = dt.read_ocr(832)
            engines.append(secondary)
        h,w = frame.shape[:2]
        for engine in engines:
            dt.check_stop(stop)
            readings = engine(frame)
            if protect_corner and logos:
                readings = _without_logos(readings,logos)
            elif corner:
                readings = _split_logo(readings,names,frame.shape)
            if scope == "subtitle":
                readings = dt.join_caption_parts(readings, frame.shape)
            for i in sorted(wanted(readings,frame.shape,scope,rows)[0]):
                text,q = readings[i]
                if not cv2.isContourConvex(q):
                    continue
                if cv2.contourArea(q) < max(10,120*w*h/(1920*1080)):
                    continue
                if corner and dt.logo_corner(q,frame.shape):
                    continue
                if not any(_overlap(q,p) for _,p in found):
                    found.append((text,q))
                    if samples is not None:
                        sample = dt.sample_strokes(frame,q)
                        if sample is not None:
                            samples.setdefault((index,text),[]).append((q.mean(0)/[w,h],*sample))
        return found
    return detect


def _new_tracks(detected, offset, existing, stop):
    """Split at excluded frames so interpolation never fills a manually excluded span."""
    for t in detected:
        samples = {}
        for k in range(t.start,t.end+1):
            dt.check_stop(stop)
            i,q = k+offset,t.quad(k)
            if (cv2.isContourConvex(q) and cv2.contourArea(q)>=10 and
                    not any(u.start<=i<=u.end and _overlap(q,u.quad(i)) for u in existing)):
                samples[i] = q
            elif samples:
                yield dt.Track(t.text,samples,action="erase")
                samples = {}
        if samples:
            yield dt.Track(t.text,samples,action="erase")


def _repair_gaps(last, colors, scale, forward, backward, tracks, detect, stop):
    """When the flows from opposite ends fail to meet, reread the missing frames."""
    gaps = set()
    for left in forward.values():
        if len(left)>=len(colors)-1:
            continue
        for right in backward.values():
            if len(left)+len(right)>=len(colors):
                continue
            # Avoid scanning unrelated text appearing elsewhere in the scene.
            radius = max(np.linalg.norm(np.ptp(q,axis=0)) for q in (left[-1],right[-1]))
            if np.linalg.norm(left[-1].mean(0)-right[-1].mean(0)) <= 1.6*radius:
                gaps.update(range(len(left),len(colors)-len(right)))
    nearby = set(forward).union(backward)
    for k in sorted(gaps):
        dt.check_stop(stop)
        i = last+k
        for text,small in detect(i,colors[k]):
            q = small*scale
            if any(i in t.samples and _overlap(q,t.samples[i]) for t in nearby):
                continue
            # Correct an interpolated position first. Never bridge unrelated price changes.
            match = next((t for t in nearby if t.start<i<t.end and t.text==text
                          and _overlap(q,t.quad(i))),None)
            if match is not None:
                match.samples[i] = q
                match.keys = sorted(match.samples)
            else:
                t = dt.Track(text,{i:q})
                nearby.add(t)
                tracks.append(t)


def draft_path(destination):
    path = Path(destination)
    return path.with_name(f"{path.stem}-{uuid4().hex[:8]}.sakai.json")


def review_segment(source,tracks,center,stop,progress,*,protect_corner=True,overlay=False,scope="chinese"):
    """Inspect every frame in a short window. Newly found text needs explicit review."""
    dt.check_stop(stop)
    _,fps,total = jobs.read_frame(source,0)
    first,last = max(0,center-round(fps)),min(total,center+round(fps)+1)
    count = last-first
    reader = dt.read_ocr(1440)

    def detect(i,frame):
        readings = reader(frame)
        if scope == "subtitle":
            readings = dt.join_caption_parts(readings, frame.shape)
        picked, _ = wanted(readings, frame.shape, scope)
        return [(text, q) for i, (text, q) in enumerate(readings) if i in picked
                and not dt.ambiguous_glyph(text) and cv2.isContourConvex(q)
                and (not protect_corner or not dt.logo_corner(q,frame.shape))]

    def report(n,found):
        progress(round(total*n/count),f"Đang rà khung {first+n} · {n}/{count} · {found} cụm")

    with jobs.video(source) as cap:
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise ValueError("Không thể tua tới đoạn cần rà.")
        found = dt.scan_motion(islice(jobs.frames(cap,stop),count),detect,1,stop,report,count)
    # On a clean background an existing overlay is not proof that the original was erased.
    known = [t for t in tracks if t.end>=first and t.start<last and
             (not overlay or t.touchup or t.action in ("keep","protect"))]
    additions = list(_new_tracks(found,first,known,stop))
    for t in additions:
        t.action = "keep"
        t.touchup = overlay
    return additions


def _scan(frames,detect,offset,count,stop,update):
    def read(k,frame):
        return detect(offset+k,frame)

    def repair(*args):
        _repair_gaps(*args,read,stop)

    cuts = set()
    found = dt.scan_motion(frames,read,6,stop,update,count,repair,cuts=cuts)
    return dt.settle_static(_complete(_close_gaps(_bridge_same_text(found,cuts),cuts),cuts))


def _complete(tracks,cuts):
    """A moving line read without some letters takes the box of the full reading next to it."""
    for p in tracks:
        if len(p.text) < 2 or p.corrections:
            continue
        for t in tracks:
            if t is p or p.text==t.text or p.text not in t.text:
                continue
            at,to = (p.end,t.start) if t.start>p.end else (p.start,t.end) if t.end<p.start else (None,None)
            if at is None or abs(at-to)>2 or any(k in cuts for k in range(min(at,to)+1,max(at,to)+1)):
                continue
            old,full = p.quad(at),t.quad(to)
            (w,h),(fw,fh) = dt._dimensions(old),dt._dimensions(full)
            if not _overlap(old,full) or not 0.7*h <= fh <= 1.6*h or not w < fw <= 2.2*w:
                continue
            samples = {}
            for k in range(p.start,p.end+1):
                move,_ = cv2.estimateAffinePartial2D(old,p.quad(k))
                if move is None:
                    break
                samples[k] = cv2.transform(full[None],move)[0].astype(np.float32)
            else:
                p.samples,p.keys = samples,sorted(samples)
            break
    return tracks


def _close_gaps(tracks,cuts,limit=6):
    """Cover the frames between two readings of one moving sign, even when OCR read it differently.

    The readings stay separate. Only the erased area is extended, half from each side.
    """
    for t in tracks:
        q = t.quad(t.start)
        for p in tracks:
            if (p is t or not 1<t.start-p.end<=limit+1 or not _overlap(p.quad(p.end),q) or
                    SequenceMatcher(None,p.text,t.text).ratio()<.5 or
                    any(k in cuts for k in range(p.end+1,t.start+1))):
                continue
            first,last,old = p.end,t.start,p.quad(p.end)
            for k in range(first+1,last):
                share = (k-first)/(last-first)
                pos = old*(1-share)+q*share
                if share<=.5:
                    p.add(k,pos)
                else:
                    t.samples[k] = pos
            t.keys = sorted(t.samples)
            t.start = t.keys[0]
            break
    return tracks


def _bridge_same_text(tracks,cuts):
    """Fill at most two dropped frames, never through a cut or a different reading."""
    result = []
    recent = []
    for t in sorted(tracks,key=lambda u:u.start):
        recent = [p for p in recent if p.end>=t.start-3]
        q = t.quad(t.start)
        parent = None
        for p in reversed(recent):
            if p.end>=t.start or p.text!=t.text or not _overlap(p.quad(p.end),q):
                continue
            gap = range(p.end+1,t.start)
            if any(k in cuts for k in range(p.end+1,t.start+1)):
                continue
            if any(other.start<=k<=other.end and _overlap(other.quad(k),q)
                   for other in recent for k in gap):
                continue
            parent = p
            break
        if parent is None:
            recent.append(t)
            result.append(t)
        else:
            for k in t.keys:
                parent.add(k,t.samples[k])
    return result


def _suggest_style(track,shape):
    """Use orientation and placement only for newly detected, unstyled text."""
    h,w = shape[:2]
    q = track.quad((track.start+track.end)//2)
    width,height = dt._dimensions(q)
    if height>1.5*width:
        return "vertical"
    if "价" in track.text and len(track.text)<=6 and width>=height:
        return "tag"
    if width>=2*height and width>w*.09:
        for k in track.keys[::max(1,len(track.keys)//8)]:
            points = track.samples[k]
            if abs(points[1,1]-points[0,1])>width*.22:
                return "gold"
    return "plain"


def _fade_length(samples):
    """Require a sustained contrast ramp at one end. Ignore single-frame noise."""
    if len(samples)<4:
        return 0
    peak = np.percentile([contrast for _,contrast in samples],85)
    start,first = samples[0]
    if first>.65*peak:
        return 0
    last = first
    for step,(index,value) in enumerate(samples[1:5],1):
        if abs(index-start)>24 or value<last-.04*peak:
            break
        if value>=peak*.88:
            return abs(index-start) if step>=2 else 0
        last = value
    return 0


def _style_tracks(tracks,shape,samples):
    h,w = shape[:2]
    for t in tracks:
        t.style = _suggest_style(t,shape)
        colours = []
        contrast = []
        for i in t.keys:
            matches = samples.get((i,t.text))
            if matches:
                center = t.samples[i].mean(0)/[w,h]
                _,rgb,level = min(matches,key=lambda p:np.linalg.norm(p[0]-center))
                colours.append(rgb)
                contrast.append((i,level))
        if colours:
            if t.style=="plain" and t.end-t.start>=12:
                t.fade_in = _fade_length(contrast) if contrast[0][0]-t.start<=6 else 0
                t.fade_out = _fade_length(contrast[::-1]) if t.end-contrast[-1][0]<=6 else 0
                if t.fade_in or t.fade_out:
                    t.style = "dissolve" if t.fade_in and t.fade_out else ("fade" if t.fade_in else "fadeout")
                    colours = [rgb for rgb,(i,_) in zip(colours,contrast)
                               if t.start+t.fade_in<=i<=t.end-t.fade_out] or colours
            dt.set_ink(t,np.median(colours,axis=0).astype(np.uint8))
        if t.style=="vertical":
            t.face = "narrow"
        elif t.style in ("plain","fade","fadeout","dissolve") and not t.light:
            t.face = "regular"
            t.outline = False


# EN: Finds, translates and replaces the text. If any translation is incomplete, no output
# video is written.
# VI: Tìm, dịch và thay chữ. Nếu bản dịch chưa đủ thì không ghi video kết quả.
def localize(source,destination,tracks,settings,stop,progress,*,draft,protect_corner=True,overlay=False,stabilize=False,quality="compact",scope="chinese",careful=False,sharp=False,audio_plan=None):
    """Translate before loading LaMa. An incomplete translation never replaces the destination."""
    dt.check_stop(stop)
    if Path(draft).exists() or Path(draft).resolve()==Path(destination).resolve():
        raise ValueError("Hãy chọn tên bản nháp mới.")
    if Path(source).resolve()==Path(destination).resolve():
        raise ValueError("Hãy chọn tệp khác video gốc.")
    mode = "overlay" if overlay else quality
    first,fps,total = jobs.read_frame(source,0)
    result = [copy(t) for t in tracks]
    if not any(not t.shared for t in result):
        if overlay:
            raise ValueError("Hãy mở bản nháp chứa vị trí chữ trước khi chèn lên nền đã xóa.")
        with jobs.video(source) as cap:
            def update(n,count):
                progress(n//3,f"Đang tìm chữ {n}/{total} · {count} cụm")
            samples = {}
            logos,rows = survey(source,stop,protect_corner,scope)
            found = _scan(jobs.frames(cap,stop),_reader(protect_corner,stop,samples=samples,scope=scope,logos=logos,rows=rows),0,total,stop,update)
            if scope == "subtitle":
                found = dt.consolidate_captions(found, first.shape)
            detected = list(_new_tracks(found,0,result,stop))
            _flag_uncertain(detected)
            if scope=="subtitle":
                _guard_subtitles(detected, first.shape, fps, rows)
            _keep_body_text(detected,first.shape)
            if scope == "chinese":
                mark_companions(detected)
            _style_tracks(detected,first.shape,samples)
            result.extend(detected)
    selected = [t for t in result if t.action in ("erase","replace") and not t.companion and
                not (t.action=="erase" and t.touchup) and (t.vi.strip() or t.text.strip())]
    if any(t.action=="replace" and not t.text.strip() and not t.vi.strip() for t in result):
        raise ValueError("Vùng Việt hóa chưa có chữ gốc hoặc bản dịch. Hãy nhập nội dung trước.")
    if not selected:
        raise ValueError("Chưa có chữ cần dịch. Chọn dòng rồi bấm Việt hóa hoặc nhập bản dịch.")
    missing = list(dict.fromkeys(t.text for t in selected if not t.vi.strip()))
    for t in selected:
        t.action="replace"
    jobs.save_draft(draft,source,result,mode=mode)
    if missing:
        def report(percent,msg):
            progress(total//3+int(total*min(100,max(0,percent))/600),msg)
        translated = jobs.translate(missing,settings,stop,report)
        for t in selected:
            if not t.vi.strip():
                vi = (translated.get(t.text) or "").strip()
                if vi and not dt.is_chinese(vi):
                    t.vi = vi
        jobs.save_draft(draft,source,result,mode=mode)
        count = sum(not t.vi.strip() for t in selected)
        if count:
            raise ValueError(f"Còn {count} dòng chưa dịch được. Mở bản nháp để bổ sung trước khi xuất.")
    dt.check_stop(stop)
    jobs.export(source,destination,result,mode,stop,
                lambda n,msg:progress((total+n)//2,msg),stabilize=stabilize,careful=careful,sharp=sharp,
                **({"audio_plan":audio_plan} if audio_plan is not None else {}))
    return str(destination),str(draft),result


# EN: Erases text in blocks of frames. A draft is saved after each block, so the detected text
# is not lost when the job stops.
# VI: Xóa chữ theo từng cụm khung hình. Bản nháp được lưu sau mỗi cụm để không mất kết quả tìm
# chữ khi công việc bị dừng.
class NoTextToErase(ValueError):
    """Scan succeeded, but no text qualified for removal."""


def run(source, destination, tracks, stop, progress, *, protect_corner=True, batch_size=600, draft=None, quality="compact", scope="chinese", careful=False, sharp=False, stabilize=False,audio_plan=None):
    """Retain existing decisions and use translated geometry as erase-only anchors."""
    dt.check_stop(stop)
    path = Path(destination)
    draft = draft or draft_path(path)
    if Path(draft).exists() or Path(draft).resolve()==path.resolve():
        raise ValueError("Hãy chọn tên bản nháp mới.")
    anchors = [copy(t) for t in tracks]
    for anchor in anchors:
        if anchor.action=="replace":
            anchor.action="erase"
    result = list(anchors)
    opening,fps,total = jobs.read_frame(source,0)
    shape = opening.shape
    furthest,notify = 0,progress

    def progress(n,msg):
        # Writing trails scanning by the look-ahead window. Never move the bar backwards.
        nonlocal furthest
        furthest = max(furthest,n)
        notify(furthest,msg)

    def groups():
        progress(0,"Đang tìm vị trí logo")
        logos,rows = survey(source,stop,protect_corner,scope)
        detect = _reader(protect_corner,stop,scope=scope,logos=logos,rows=rows)
        with jobs.video(source) as cap:
            stream = jobs.frames(cap,stop)
            for start in range(0,total,batch_size):
                end = min(start+batch_size,total)
                length = end-start
                existing = [t for t in anchors if t.start<end and t.end>=start]

                def update(n, count):
                    progress(start+n//2, f"Đang quét {start+n}/{total} · {count} cụm trong đoạn")

                detected = _scan(islice(stream,length),detect,start,length,stop,update)
                if scope == "subtitle":
                    detected = dt.consolidate_captions(detected, shape)
                additions = list(_new_tracks(detected,start,existing,stop))
                _flag_uncertain(additions)
                if scope=="subtitle":
                    _guard_subtitles(additions, shape, fps, rows)
                _keep_body_text(additions,shape)
                if scope == "chinese":
                    mark_companions(additions)
                result.extend(additions)
                dt.check_stop(stop)
                jobs.save_draft(draft,source,result,mode=quality)
                group = list(additions)
                for t in existing:
                    if t.action != "keep":
                        group.append(dt.Track(t.text,{i:t.quad(i) for i in
                            range(max(start,t.start),min(end,t.end+1))},action=t.action))
                if end == total and not any(t.action=="erase" for t in result):
                    raise NoTextToErase("Không tìm thấy vùng mới để xóa. Hãy kiểm tra các dòng đang đặt Giữ.")
                yield end,group

    def report(n, msg):
        start = ((n-1)//batch_size)*batch_size
        end = min(start+batch_size,total)
        progress((end+n)//2,f"Đang xóa và xuất {n}/{total} · Đã lưu nháp đến khung {end}")

    batches = groups()
    try:
        jobs.export(source,path,[],quality,stop,report,batches=batches,careful=careful,sharp=sharp,stabilize=stabilize,
                    **({"audio_plan":audio_plan} if audio_plan is not None else {}))
    finally:
        batches.close()
    return str(path),str(draft),sorted(result,key=lambda t:t.start)
