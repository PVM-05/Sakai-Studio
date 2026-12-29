# EN: Tracks moving text through a video. Each piece of text becomes a Track that stores its
# four corners at every frame.
# VI: Bám theo chữ chuyển động trong video. Mỗi cụm chữ là một Track lưu bốn góc của chữ ở
# từng khung hình.
"""Local OCR, independently tracked text layers and perspective-aware Vietnamese rendering."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Cancelled(Exception):
    pass


# Frames kept away from both ends of a track when borrowing background.
FADE_MARGIN = 4


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise Cancelled()


def interpolate(samples, keys, i):
    if i in samples:
        return samples[i]
    k = bisect_left(keys, i)
    a, b = keys[k-1], keys[k]
    return samples[a] + (samples[b] - samples[a]) * ((i-a)/(b-a))


# EN: One piece of text: its content, position over time, translation and the action to take
# (keep, erase or replace).
# VI: Một cụm chữ: nội dung, vị trí theo thời gian, bản dịch và thao tác cần làm (giữ, xóa
# hoặc thay).
@dataclass(eq=False)
class Track:
    text: str
    samples: dict[int, np.ndarray]
    vi: str = ""
    action: str = "keep"
    light: bool = True
    corrections: dict[int, np.ndarray] = field(default_factory=dict)
    style: str = "plain"
    touchup: bool = False
    face: str = "bold"
    ink: str = ""
    outline: bool = True
    fade_in: int = 0
    fade_out: int = 0
    companion: bool = False  # Dòng dịch đi kèm chữ Trung: chỉ xóa, không dịch lại
    shared: bool = False  # Runtime link to the removal workspace, saved as a normal protection.

    windows: list | None = None
    segment_text: dict[int,str] = field(default_factory=dict)
    caption_only: bool = False
    font_scale: int = 100
    review_reason: str = ""  # Runtime explanation for the OCR review list.

    def __post_init__(self):
        self.samples = {i: np.asarray(q, np.float32) for i,q in self.samples.items()}
        self.keys = sorted(self.samples)
        self.start, self.end = self.keys[0], self.keys[-1]

    def add(self, i, quad):
        if i > self.end:
            self.keys.append(i)
            self.end = i
        self.samples[i] = quad

    def quad(self, i):
        if not self.start <= i <= self.end:
            return None
        base = interpolate(self.samples, self.keys, i)
        if not self.corrections:
            return base
        offsets = {self.start: np.zeros_like(base), self.end: np.zeros_like(base), **self.corrections}
        return base + interpolate(offsets, sorted(offsets), i)

    def adjust(self, i, quad):
        if self.start <= i <= self.end:
            self.corrections[i] = quad - interpolate(self.samples, self.keys, i)


def join_caption_parts(readings, shape):
    """Join two adjacent OCR fragments only when together they form a centred subtitle."""
    if len(readings) < 2:
        return readings
    h, w = shape[:2]
    lines = []
    for i, (_, q) in enumerate(readings):
        dx, dy = q[1] - q[0]
        x, y, bw, bh = cv2.boundingRect(q)
        if (dx > 0 and abs(dy) < .065*dx and .72*h < y+bh/2 < .97*h
                and .014*h < bh < .15*h and x > .06*w and x+bw < .94*w):
            lines.append((x, x+bw, y, bh, i))
    merged, consumed = {}, set()
    lines.sort()
    for k, (x, right, y, height, i) in enumerate(lines):
        if i in consumed or (x+right)/2 >= .47*w:
            continue
        for left, end, top, size, j in lines[k+1:]:
            if left-right > 1.35*height:
                break
            if (j in consumed or left-right < -.16*height or (left+end)/2 <= .53*w
                    or abs((x+end)/2 - w/2) > .037*w or abs(y+height/2-top-size/2) > .26*min(height,size)
                    or not .73 < size/height < 1.37):
                continue
            upper, lower = min(y,top), max(y+height,top+size)-1
            text = readings[i][0].rstrip() + " " + readings[j][0].lstrip()
            merged[i] = (text, np.float32([[x,upper],[end-1,upper],[end-1,lower],[x,lower]]))
            consumed.update((i, j))
            break
    return [merged.get(i, entry) for i, entry in enumerate(readings) if i not in consumed or i in merged]


def read_ocr(max_width=None, *, dense=False, engine=None):
    """Pass the `engine` of another reader to read at a second width without loading the models twice."""
    from src.ai_engines.removal_ocr import make_reader
    from src.core.ocr_policy import Recognition
    policy = Recognition.current()
    engine = engine or make_reader(dense)

    def detect(frame):
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            frame = cv2.resize(frame, (max_width, max(1, round(h*max_width/w))), interpolation=cv2.INTER_AREA)
        scale = np.float32([w/frame.shape[1], h/frame.shape[0]])
        result = engine(frame)
        if result.boxes is None or result.txts is None:
            return []
        return [(text.strip(), np.asarray(points, np.float32)*scale) for points, text, score
                in zip(result.boxes, result.txts, result.scores)
                if policy.accepts(text, score) and np.shape(points) == (4, 2)
                and np.isfinite(points).all() and cv2.contourArea(np.float32(points)) >= 20]
    detect.engine = engine
    return detect


def _motion(prev, gray, tracks):
    """Track character features together in one optical-flow pass per frame."""
    groups = []
    for t in tracks:
        q = t.samples[t.end]
        x, y, w, h = cv2.boundingRect(q)
        left, top = max(0, x), max(0, y)
        if min(w, h) < 4 or x+w <= left or y+h <= top:
            continue
        patch = prev[top:y+h, left:x+w]
        if not patch.size:
            continue
        inside = np.zeros(patch.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.rint(q-[left,top]).astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(patch, 32, 0.02, 3, mask=inside)
        if points is not None and len(points) >= 3:
            groups.append((t, points.reshape(-1, 2) + np.float32([left, top])))
    if not groups:
        return {}
    points = np.vstack([p for _, p in groups])
    moved, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, winSize=(19,19), maxLevel=3)
    good = (ok.ravel() == 1) & (err.ravel() < 28)
    predictions = {}
    index = 0
    for t, old in groups:
        sl = slice(index, index+len(old))
        index += len(old)
        valid = good[sl]
        if valid.sum() < max(3, len(old)*0.35):
            continue
        matrix, inliers = cv2.estimateAffinePartial2D(old[valid], moved[sl][valid], ransacReprojThreshold=2)
        if matrix is None or inliers.sum() < max(3, valid.sum()*0.55):
            continue
        if 0.7 < np.linalg.norm(matrix[:, 0]) < 1.4:
            predictions[t] = cv2.transform(t.samples[t.end][None], matrix)[0]
    return predictions


def ambiguous_glyph(text):
    """An isolated OCR glyph may be an emblem or another non-text object."""
    return sum(c.isalnum() for c in text)<2


def is_chinese(text):
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text))


def logo_corner(q, shape):
    h,w = shape[:2]
    return q[:,0].max() < w*0.285 and q[:,1].mean() < h*0.1


def _trace(images, anchors, stop):
    """Propagate a set of OCR corners up to the next anchor, stopping on lost features."""
    paths = {t: [q] for t, q in anchors.items()}
    proxies = {Track(t.text, {0: q}): t for t, q in anchors.items()}
    for a, b in zip(images, images[1:]):
        if not proxies:
            break
        check_stop(stop)
        moves = _motion(a, b, proxies)
        proxies = {p: proxies[p] for p in moves}
        for proxy, q in moves.items():
            proxy.samples[0] = q
            paths[proxies[proxy]].append(q)
    return paths


def _linger(images, start, q, direction):
    """Count further frames where the same lettering is still there, only fainter.

    Fades defeat optical flow and OCR, but the pattern of the strokes stays in place.
    """
    x,y,w,h = cv2.boundingRect(np.rint(q).astype(np.int32))
    H,W = images[0].shape
    x0,y0,x1,y1 = max(0,x),max(0,y),min(W,x+w),min(H,y+h)
    if x1-x0 < 12 or y1-y0 < 6:
        return 0
    pattern = images[start][y0:y1,x0:x1]
    if pattern.std() < 6:
        return 0
    count, k = 0, start+direction
    while 0 <= k < len(images):
        patch = images[k][y0:y1,x0:x1]
        if patch.std() < 1 or cv2.matchTemplate(patch,pattern,cv2.TM_CCOEFF_NORMED)[0,0] < .6:
            break
        count, k = count+1, k+direction
    return count


# EN: OCR is slow, so it only runs every few frames. Between two readings the text is followed
# forwards and backwards, and both paths are blended by distance.
# VI: OCR chậm nên chỉ chạy cách vài khung hình. Giữa hai lần đọc, chữ được bám theo cả chiều
# xuôi và chiều ngược, rồi hòa hai quỹ đạo theo khoảng cách.
def scan_motion(frames, detect, step=6, stop=None, progress=None, count=None, repair=None, *, cuts=None):
    """Buffer only one interval. Track new detections backwards as well as forwards."""
    tracks, active, images = [], [], []
    colors = []
    prev = None
    last = -1

    def anchor(i, found):
        """Join the text read at frame i to the tracks of the buffered interval."""
        nonlocal active, images, colors, last
        forward = _trace(images, {t:t.samples[last]/scale for t in active}, stop)
        predicted = {t:p[-1]*scale for t,p in forward.items() if len(p)==len(images)}
        assigned = _match(active, predicted, found)
        new = []
        for idx,(text,q) in enumerate(found):
            t = assigned.get(idx)
            if t is None:
                t = Track(text, {i:q})
                tracks.append(t)
            new.append(t)
        backward = _trace(images[::-1], {t:q/scale for t,(_,q) in zip(new,found)}, stop)
        for t,path in forward.items():
            if t in backward:
                continue
            path = path[:max(1,len(images)-1)]
            path += [path[-1]]*min(_linger(images,len(path)-1,path[-1],1), len(images)-1-len(path))
            for k,q in enumerate(path[1:],1):
                t.add(last+k,q*scale)
        for t,(_,q) in zip(new,found):
            back = backward[t]
            if t in forward:
                path = forward[t]
                for k in range(1,i-last):
                    j = i-last-k
                    if k<len(path) and j<len(back):
                        pos = (path[k]*j + back[j]*k)/(k+j)
                    elif k<len(path):
                        pos = path[k]
                    elif j<len(back):
                        pos = back[j]
                    else:
                        continue
                    t.add(last+k,pos*scale)
                t.add(i,q)
            else:
                back = back[:max(1,len(images)-1)]
                back += [back[-1]]*min(_linger(images,len(images)-len(back),back[-1],-1), len(images)-1-len(back))
                for j,pos in enumerate(back[1:],1):
                    # A changed price or caption must never share a frame with its predecessor.
                    if any(old.end >= i-j and cv2.pointPolygonTest(old.samples[i-j],
                           tuple(map(float, pos.mean(0)*scale)), False)>=0 for old in active
                           if i-j in old.samples):
                        break
                    t.samples[i-j] = pos*scale
                t.keys = sorted(t.samples)
                t.start = t.keys[0]
        if repair and active and new and len(images)>2:
            repair(last,colors,scale,forward,backward,tracks)
        active, images, last = new, images[-1:], i
        colors = colors[-1:]

    for i, frame in enumerate(frames):
        check_stop(stop)
        h, w = frame.shape[:2]
        size = (min(960, w), max(1, round(h*min(960,w)/w)))
        scale = np.float32([w/size[0], h/size[1]])
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        thumb = cv2.resize(small, (64,36), interpolation=cv2.INTER_AREA)
        cut = prev is None or cv2.absdiff(thumb, prev).mean() > 45
        prev = thumb
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if cut:
            if cuts is not None:
                cuts.add(i)
            if repair and len(images)>1:
                # Read the last frame of the scene, or lettering lost since the last reading stays visible.
                anchor(i-1, [(text,q*scale) for text,q in detect(i-1,colors[-1])])
            elif active and len(images)>1:
                paths = _trace(images, {t:t.samples[last]/scale for t in active}, stop)
                for t, path in paths.items():
                    for k,q in enumerate(path[1:],1):
                        t.add(last+k,q*scale)
            images, active, colors = [], [], []
        images.append(gray)
        if repair:
            colors.append(small)
        if not cut and i%step and i != count-1:
            continue
        anchor(i, detect(i,frame))
        if progress:
            progress(i+1,len(tracks))
    return tracks


def _same_caption(a, b):
    return (re.findall(r"\d+",a) == re.findall(r"\d+",b) and
            (a==b or (min(len(a),len(b)) >= 5 and SequenceMatcher(None,a,b).ratio() >= 0.86)))


def settle_static(tracks, gap=12):
    """Hold captions that never move, whatever the background behind them does.

    Optical flow follows a moving background, and one short reading pulls the box off its
    first letters. When most samples agree on a place, every frame takes that place. A short
    gap between two identical captions at the same place is a missed reading, even when a
    flash looked like a cut.
    """
    resting = {}
    for t in tracks:
        if len(t.keys) < 2 or t.corrections:
            continue
        quads = np.stack([t.samples[k] for k in t.keys])
        middle = np.median(quads,axis=0)
        line = min(np.linalg.norm(middle[3]-middle[0]),np.linalg.norm(middle[1]-middle[0]))
        close = np.abs(quads-middle).max(axis=(1,2)) <= 0.25*line
        if close.mean() < 0.7:
            continue
        # Cover the small spread of the readings that agree.
        low,high = np.percentile(quads[close],[10,90],axis=0)
        center = middle.mean(0)
        resting[t] = np.where(middle<center,low,high).astype(np.float32), line
        t.samples = {k:resting[t][0].copy() for k in (t.start,t.end)}
        t.keys = sorted(t.samples)
    # A reading that dropped the last letters leaves them visible. Take the box of the full reading.
    for t,(place,line) in list(resting.items()):
        for full,(wide,_) in resting.items():
            if (full is not t and t.text!=full.text and t.text in full.text and
                    t.start<=full.end+2 and full.start<=t.end+2 and
                    np.abs(place[[0,3]]-wide[[0,3]]).max() <= 0.35*line):
                resting[t] = wide.copy(), line
                t.samples = {k:wide.copy() for k in (t.start,t.end)}
                break
    result = []
    for t in sorted(tracks,key=lambda u:u.start):
        for p in reversed(result):
            if not 0 < t.start-p.end <= gap+1 or p.action!=t.action or not _same_caption(p.text,t.text):
                continue
            place,line = resting.get(p) or resting.get(t) or (None,0)
            if place is None or np.abs(p.quad(p.end)-t.quad(t.start)).max() > 0.35*line:
                continue
            p.samples.update(t.samples)
            p.keys = sorted(p.samples)
            p.end = t.end
            if t in resting:
                resting[p] = resting[t]
            break
        else:
            result.append(t)
    return result


def consolidate_captions(tracks, shape):
    """Repair split readings on fresh scans only, without extending across unseen frames."""
    h, w = shape[:2]
    result, recent = [], []
    for t in sorted(tracks, key=lambda track: track.start):
        q = t.quad(t.start)
        center = q.mean(axis=0)
        key = "".join(c for c in t.text.casefold() if c.isalnum())
        if (not key or t.corrections or t.action != "keep" or center[1] < .72*h
                or abs(center[0] - w/2) > .25*w or abs(q[1,1]-q[0,1]) > .07*(q[1,0]-q[0,0])):
            result.append(t)
            continue
        recent = [(p, text) for p, text in recent if p.end >= t.start-1]
        for p, text in reversed(recent):
            box = p.quad(min(p.end, t.start))
            size = max(1., box[3,1]-box[0,1])
            if abs(box[:,0].mean()-w/2) > .06*w or np.max(np.abs(box[:,1]-q[:,1])) > .27*size:
                continue
            # A duplicate fragment completely inside a longer, simultaneous reading.
            if (t.end <= p.end and len(key) >= 2 and key in text and
                    q[:,0].min() >= box[:,0].min()-.2*size and q[:,0].max() <= box[:,0].max()+.2*size):
                break
            if t.start != p.end+1 or np.abs(q-box).max() > .28*size:
                continue
            if not (key == text or (t.end-t.start <= 3 and len(key) >= 3 and text.startswith(key))):
                continue
            # One edge occasionally jumps inward when the OCR misses a prefix.
            # Reject movement of both edges or a change of baseline.
            if any(np.max(np.abs(sample[:,1]-box[:,1])) > .28*size or
                   min(np.max(np.abs(sample[side,0]-box[side,0])) for side in ([0,3],[1,2])) > .28*size
                   or sample[:,0].min() < box[:,0].min()-.28*size
                   or sample[:,0].max() > box[:,0].max()+.28*size for sample in t.samples.values()):
                continue
            p.add(t.end, box.copy())
            break
        else:
            result.append(t)
            recent.append((t,key))
    return result


def _match(active, predicted, detections):
    pairs = []
    for t in active:
        q = predicted.get(t, t.samples[t.end])
        center = q.mean(axis=0)
        size = np.maximum(np.ptp(q, axis=0), 1)
        for idx, (text, points) in enumerate(detections):
            delta = np.linalg.norm((points.mean(axis=0) - center) / size)
            if delta > 0.85:
                continue
            if not _same_caption(text,t.text):
                continue
            pairs.append((delta, idx, t))
    assigned = {}
    used = set()
    for _, idx, t in sorted(pairs, key=lambda p: p[0]):
        if idx not in assigned and t not in used:
            assigned[idx] = t
            used.add(t)
    return assigned


def track_frames(frames, detect, step=5, stop=None, progress=None, count=None):
    count = count or (len(frames) if hasattr(frames, "__len__") else 0)
    tracks, active = [], []
    prev = thumb = None
    last_seen = {}
    for i, frame in enumerate(frames):
        check_stop(stop)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        cut = thumb is None or cv2.absdiff(thumb, small).mean() > 45
        if cut:
            active = []
        predictions = _motion(prev, gray, active) if active else {}
        if cut or i == count-1 or i % step == 0 or len(predictions) < len(active):
            found = detect(frame)
            check_stop(stop)
            assigned = _match(active, predictions, found)
            updated = []
            for idx, (text, q) in enumerate(found):
                t = assigned.get(idx)
                if t is None:
                    t = Track(text, {i: q})
                    tracks.append(t)
                else:
                    t.add(i, q)
                last_seen[t] = i
                updated.append(t)
            # Bridge a short OCR dropout only while the same features are still visible.
            for t, q in predictions.items():
                if t not in updated and i-last_seen[t] <= step and not any(
                    cv2.pointPolygonTest(p, tuple(map(float, q.mean(axis=0))), False) >= 0 for _, p in found
                ):
                    t.add(i, q)
                    updated.append(t)
            active = updated
        else:
            for t, q in predictions.items():
                t.add(i, q)
        if progress:
            progress(i+1, len(tracks))
        prev, thumb = gray, small
    return tracks


def _dimensions(quad):
    edges = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    return max(2, round(float(edges[::2].mean()))), max(2, round(float(edges[1::2].mean())))


FACES = {"bold":"segoeuib.ttf","regular":"segoeui.ttf","serif":"timesbd.ttf",
         "narrow":"arialnb.ttf","mono":"consolab.ttf","arial":"arialbd.ttf",
         "italic":"segoeuii.ttf", "bold_italic":"segoeuiz.ttf", "times_italic":"timesi.ttf",
         "georgia":"georgia.ttf", "tahoma":"tahomabd.ttf", "verdana":"verdana.ttf",
         "calibri":"calibri.ttf", "cambria":"cambriab.ttf", "black":"seguibl.ttf",
         "light":"segoeuil.ttf"}


def sample_ink(frame,q):
    sample = sample_strokes(frame,q)
    return sample[0] if sample is not None else None


def sample_strokes(frame,q):
    """Estimate a dominant stroke colour relative to the border of a rectified text patch."""
    w,h = _dimensions(q)
    if min(w,h)<6:
        return None
    w,h = min(768,w),min(240,h)
    mat = cv2.getPerspectiveTransform(np.float32(q),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    patch = cv2.warpPerspective(frame,mat,(w,h),borderMode=cv2.BORDER_REPLICATE)
    rim = np.concatenate([patch[0],patch[-1],patch[:,0],patch[:,-1]])
    bg = np.median(rim,axis=0)
    pixels = patch.reshape(-1,3).astype(np.int32)
    delta = np.linalg.norm(pixels-bg,axis=1)
    ink = pixels[delta>=max(48,np.percentile(delta,82))]
    if len(ink)<max(6,w*h*.01):
        return None
    bins = (ink//32) @ np.array([64,8,1])
    mode = np.bincount(bins).argmax()
    colour = np.median(ink[bins==mode],axis=0)
    # A thick black outline can dominate the contrast histogram. Look for
    # saturated fill next to it, excluding the surrounding sign/map colour.
    if colour.max()<72:
        gray = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        near_dark = cv2.dilate((gray<62).astype(np.uint8),np.ones((9,9),np.uint8))
        fill = ((near_dark.ravel()>0) & (delta>90) &
                (pixels.max(axis=1)>174) & (np.ptp(pixels,axis=1)>104))
        if fill.sum()>=max(12,w*h*.025):
            candidates = pixels[fill]
            center = np.median(candidates,axis=0)
            coherent = candidates[np.linalg.norm(candidates-center,axis=1)<48]
            if len(coherent)>=len(candidates)*.6:
                colour = np.median(coherent,axis=0)
    return colour[::-1].astype(np.uint8), float(np.linalg.norm(colour-bg))


def set_ink(t,rgb):
    t.ink = "#%02x%02x%02x"%tuple(rgb)
    t.light = bool(np.dot(rgb,[.299,.587,.114])>125)


@lru_cache(maxsize=128)
def _font(size,face="bold"):
    for name in (FACES.get(face,"segoeuib.ttf"), "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Thiếu phông chữ hỗ trợ tiếng Việt.")


@lru_cache(maxsize=64)
def _lettering(text, w, h, light,face="bold",ink="",outline=True):
    layer = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(layer)
    # A changing bounding box must never choose a new line break.
    caption = text.strip().replace(" | ","\n")
    best = None
    lo, hi = 2, min(512, h*2)
    while lo <= hi:
        size = (lo+hi)//2
        font = _font(size,face)
        stroke = max(1, size//20) if outline else 0
        bounds = draw.multiline_textbbox((0,0), caption, font, spacing=1, align="center", stroke_width=stroke)
        x, y, right, bottom = bounds
        if right-x <= w and bottom-y <= h:
            best = font, stroke, ((w-right-x)/2, (h-bottom-y)/2)
            lo = size+1
        else:
            hi = size-1
    if best is None:
        raise ValueError("Bản dịch quá dài cho vùng chữ. Hãy rút gọn hoặc mở rộng khung.")
    font, stroke, position = best
    fg, bg = ("white", "black") if light else ("black", "white")
    draw.multiline_text(position, caption, fill=ink or fg, font=font, align="center", spacing=1,
                        stroke_width=stroke, stroke_fill=bg)
    return np.asarray(layer)


def _paste(frame, q, text, light, style="plain", opacity=1.0, *, track=None):
    # Scale only the typesetting area. The OCR removal polygon stays at source size.
    if track is not None and track.font_scale != 100:
        center = q.mean(0)
        q = (q-center)*(track.font_scale/100)+center
    x, y, w, h = cv2.boundingRect(q)
    x0, y0 = max(x,0), max(y,0)
    if x+w <= x0 or y+h <= y0:
        return
    patch = frame[y0:y+h, x0:x+w]
    if not patch.size:
        return
    qw, qh = _dimensions(q)
    options = ()
    if track is not None:
        options = (track.face,track.ink,track.outline)
        # Keep the glyph raster constant through minor changes in OCR dimensions.
        ref = track.quad((track.start+track.end)//2)
        rw,rh = (v*track.font_scale/100 for v in _dimensions(ref))
        if style=="vertical":
            rw,rh = rh,rw
        if .8<qw/rw<1.25 and .8<qh/rh<1.25:
            qw,qh = rw,rh
    # Supersample small captions; bound the cache for large titles.
    scale = min(2, 1280/qw, 300/qh)
    width, height = max(2, round(qw*scale)), max(2, round(qh*scale))
    # Only glyphs and their optional strokes may cover the restored scene.
    if style=="tag":
        q = (q-q.mean(0))*.78+q.mean(0)
        width,height = max(2,round(width*.78)),max(2,round(height*.78))
    rgba = _lettering(text,width,height,light,*options)
    src = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    mat = cv2.getPerspectiveTransform(src, q - np.float32([x0,y0]))
    layer = cv2.warpPerspective(rgba, mat, (patch.shape[1], patch.shape[0]))
    alpha = layer[..., 3:4].astype(np.float32)*(opacity/255)
    if style=="gold":
        # Preserve opaque dark foreground silhouettes crossing bright signs.
        dark = cv2.inRange(patch,(0,0,0),(20,15,15))
        if cv2.countNonZero(dark)<dark.size*.35:
            alpha[cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0] = 0
    patch[:] = np.rint(layer[..., 2::-1]*alpha + patch*(1-alpha)).astype(np.uint8)


def caption_opacity(t,index):
    duration = max(1,(t.end-t.start+1)//4)
    opacity = 1.
    if t.style in ("fade","dissolve"):
        opacity = min(opacity,(index-t.start+1)/min(t.fade_in or 14,duration))
    if t.style in ("fadeout","dissolve"):
        opacity = min(opacity,(t.end-index+1)/min(t.fade_out or 14,duration))
    return opacity


def _draw_translations(out,pending,index,original):
    for t,q in pending:
        if t.action=="replace":
            if t.start<index<t.end and index not in t.corrections:
                prev,nxt = t.quad(index-1),t.quad(index+1)
                if max(np.abs(prev-q).max(),np.abs(nxt-q).max()) < min(_dimensions(q))*.22:
                    q = (prev+2*q+nxt)*.25
            if t.style=="vertical":
                q = np.roll(q,-1,axis=0)
            opacity = caption_opacity(t,index)
            _paste(out,q,t.vi.strip(),t.light,t.style,opacity,track=t)
    for t,q in pending:
        if t.action=="protect":
            mask = np.zeros(out.shape[:2],np.uint8)
            cv2.fillConvexPoly(mask,np.rint(q).astype(np.int32),255)
            cv2.copyTo(original,mask,out)
    return out


def _pending(tracks, index, overlay_only=False):
    pending = []
    for t in tracks:
        if t.action == "keep" or (overlay_only and t.action=="erase" and not t.touchup):
            continue
        q = t.quad(index)
        if q is None:
            continue
        if t.action == "replace" and not t.vi.strip():
            raise ValueError("Hãy nhập bản dịch cho “" + t.text + "”.")
        if not cv2.isContourConvex(q) or cv2.contourArea(q) < 6:
            raise ValueError(f"Vùng chữ bị gập ở khung {index+1}. Hãy chỉnh lại các góc.")
        pending.append((t, q))
    return pending


def _disc(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))


def _own_strokes(on, inside, core, line):
    """Drop strokes that only pass by the text: frame lines, flag edges, specks of the scene.

    A closing bracket also sits at the edge of the box, so a stroke that ends there is kept.
    """
    count,labels,stats,_ = cv2.connectedComponentsWithStats(on.astype(np.uint8),connectivity=8)
    area = stats[:,cv2.CC_STAT_AREA].astype(np.float32)
    within = np.bincount(labels[inside],minlength=count).astype(np.float32)
    middle = np.bincount(labels[core],minlength=count)
    tall = np.maximum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT])
    # A letter lies within its box. A line of the backdrop goes on beyond it.
    leaves = (within < 0.7*area) & (middle < 0.5*within)
    # A long line parallel to the text is mostly inside the box, yet it runs out at both ends.
    leaves |= (within < 0.95*area) & (middle < 0.1*within) & (tall > 1.5*line)
    drop = leaves | ((middle < 0.1*within) & (tall < 0.12*line))
    drop[0] = True
    # Losing much of the ink means that letters touch the backdrop. Keep everything then.
    if within[1:][drop[1:]].sum() > 0.5*within[1:].sum():
        return on
    return ~drop[labels]


def lettering(frame, q):
    """Mask of the strokes and their outline inside a text box, or None when they are unclear.

    A box also covers whatever the text is printed on: the edge of a sign, a face, a bright
    window. Repainting only the strokes leaves that real detail in place.
    """
    h,w = frame.shape[:2]
    line = min(_dimensions(q))
    if line < 14:
        return None
    if line > 130:
        return _lettering_reduced(frame,q,96/line)
    x,y,bw,bh = cv2.boundingRect(np.rint(q).astype(np.int32))
    pad = int(line*0.4)+6
    x0,y0,x1,y1 = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
    if x1-x0 < 8 or y1-y0 < 8:
        return None
    roi = np.s_[y0:y1,x0:x1]
    light = cv2.cvtColor(cv2.GaussianBlur(frame[roi],(3,3),0),cv2.COLOR_BGR2GRAY)
    box = np.zeros(light.shape,np.uint8)
    cv2.fillConvexPoly(box,np.rint(q-[x0,y0]).astype(np.int32),1)
    inside = box > 0
    margin = int(line*0.12)|1
    core = cv2.erode(box,np.ones((2*margin+1,)*2,np.uint8)) > 0
    rim = inside & ~core
    if not core.any() or not rim.any():
        return None
    ground = np.median(light[rim])
    kernel = _disc(max(5,int(line*0.28)|1))
    found = []
    for operation in (cv2.MORPH_TOPHAT,cv2.MORPH_BLACKHAT):
        relief = cv2.morphologyEx(light,operation,kernel)
        otsu = cv2.threshold(relief[inside].reshape(-1,1),0,255,cv2.THRESH_OTSU)[0]
        on = relief > min(60,max(14,otsu*0.8))
        on = _own_strokes(on,inside,core,line)
        # Letters fill the middle of the box. Detail of the backdrop also crosses its border.
        centred = on[core].mean()-on[rim].mean()
        if centred < 0.12:
            found.append((0,on))
            continue
        same = (np.abs(light[core&on].astype(np.float32)-ground) < 25).mean()
        found.append((centred*(1-0.7*same)*relief[inside&on].mean(),on))
    best = max(score for score,_ in found)
    if best <= 0:
        return None
    masks = []
    for (score,on),(_,other) in zip(found,found[::-1]):
        if score < 0.7*best:
            continue
        ink = (on&inside).astype(np.uint8)
        depth = cv2.distanceTransform(ink,cv2.DIST_L2,3)
        ridge = depth[(depth >= cv2.dilate(depth,np.ones((3,3),np.uint8))-1e-3) & (depth > 1)]
        width = float(np.clip(2*np.median(ridge) if len(ridge) else 0.1*line,2,0.16*line))
        # An outline of the opposite brightness hugs the strokes.
        near = cv2.dilate(ink,_disc(2*int(np.ceil(width*1.1))+3)) > 0
        whole = ink | ((on|other)&near).astype(np.uint8)
        masks.append(cv2.dilate(whole,_disc(2*(int(width*0.35)+2)+1)))
    mask = min(masks,key=np.count_nonzero)
    if not 0.2 <= mask[inside].mean():
        return None
    # Outlines may stick out of a tight box a little, never far.
    mask &= cv2.dilate(box,_disc(2*max(4,int(line*0.14))+1))
    tight = _plain_ink(frame[roi],box,mask,line)
    return roi,_missed_letters(frame[roi],q-[x0,y0],inside,core,tight,mask,line)*np.uint8(255)


def _missed_letters(crop, q, inside, core, mask, whole, line):
    """Add the letters of a second colour, which the main ones leave out.

    The colour also changes where a see-through letter lies over another part of the scene.
    """
    along = q[1]-q[0] if np.linalg.norm(q[1]-q[0]) >= np.linalg.norm(q[3]-q[0]) else q[3]-q[0]
    y,x = np.indices(mask.shape,np.float32)
    along = along/np.linalg.norm(along)
    cells = np.floor(((x-q[0,0])*along[0]+(y-q[0,1])*along[1])/(line*0.5)).astype(np.int32)
    names,share = [n for n in np.unique(cells[inside]) if (core&(cells==n)).any()],{}
    for n in names:
        share[n] = mask[core&(cells==n)].mean()
    # A letter spans two halves, so a bare half is judged with the thin ones beside it.
    runs,group = [],[]
    for n in names+[None]:
        if n is not None and share[n] < 0.65:
            group.append(n)
            continue
        if group and min(share[g] for g in group) < 0.25:
            runs.append(np.isin(cells,group))
        group = []
    if not runs:
        return mask
    kernel = _disc(max(5,int(line*0.28)|1))
    soft = cv2.GaussianBlur(crop,(3,3),0)
    reliefs = [cv2.morphologyEx(soft,op,kernel).max(2) for op in (cv2.MORPH_TOPHAT,cv2.MORPH_BLACKHAT)]
    mask = mask.copy()
    beyond = cv2.dilate(inside.astype(np.uint8),_disc(2*int(line*0.1)+3)) == 0
    for column in runs:
        cell = column&inside
        middle,edge,outer = cell&core,cell&~core,column&beyond
        if not edge.any():
            continue
        own = []
        for relief in reliefs:
            otsu = cv2.threshold(relief[cell].reshape(-1,1),0,255,cv2.THRESH_OTSU)[0]
            raw = relief > min(40,max(20,otsu*0.8))
            ink = _own_strokes(raw,inside,core,line)&inside
            # A pattern that carries on above and below the line is the backdrop, not a letter.
            around = max(ink[edge].mean(),raw[outer].mean() if outer.any() else 0)
            own.append((ink[middle].mean()-around,ink))
        gain,ink = max(own,key=lambda pair:pair[0])
        if gain <= 0.1 or not 0.12 <= ink[middle].mean() <= 0.75:
            continue
        # Strokes that are already covered are no missed letter, only a thin or sparse one.
        if (ink&(mask==0))[middle].sum() < 0.3*ink[middle].sum():
            continue
        if whole[middle].mean() >= 0.25:
            mask |= whole&cell.astype(np.uint8)
        # Cells do not match glyphs, so take the whole strokes that enter this one.
        _,labels = cv2.connectedComponents(ink.astype(np.uint8))
        strokes = np.isin(labels,np.unique(labels[cell&ink]))
        mask |= cv2.dilate(strokes.astype(np.uint8),_disc(2*max(3,int(line*0.14))+1))
    return mask


def _lettering_reduced(frame, q, scale):
    """Large lettering is outlined just as well at a smaller size, many times faster."""
    h,w = frame.shape[:2]
    x,y,bw,bh = cv2.boundingRect(np.rint(q).astype(np.int32))
    pad = int(min(_dimensions(q))*0.6)+8
    x0,y0,x1,y1 = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
    if x1-x0 < 8 or y1-y0 < 8:
        return None
    crop = frame[y0:y1,x0:x1]
    small = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    ratio = np.float32([small.shape[1]/crop.shape[1],small.shape[0]/crop.shape[0]])
    found = lettering(small,((q-[x0,y0])*ratio).astype(np.float32))
    if found is None:
        return None
    mask = np.zeros(small.shape[:2],np.uint8)
    mask[found[0]] = found[1]
    mask = cv2.resize(mask,crop.shape[1::-1],interpolation=cv2.INTER_LINEAR)
    return np.s_[y0:y1,x0:x1],(mask > 60).astype(np.uint8)*np.uint8(255)


def _near_colour(lab, colour, limit=32):
    away = (lab-np.float32(colour))*np.float32([0.6,1,1])
    return np.einsum("...i,...i->...",away,away) < limit*limit


def _plain_ink(crop, box, mask, line):
    """Take the colourful edge of a sign out of the mask when the letters themselves are grey.

    Black or white letters on a bright sign leave its coloured rim, tips and face alone.
    Any other lettering keeps the mask it was given.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(crop,(3,3),0),cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[...,0].astype(np.uint8)
    inside = box > 0
    margin = int(line*0.18)
    core = cv2.erode(box,np.ones((2*margin+1,)*2,np.uint8)) > 0
    kernel = _disc(max(5,int(line*0.28)|1))
    best = None
    for operation in (cv2.MORPH_TOPHAT,cv2.MORPH_BLACKHAT):
        relief = cv2.morphologyEx(light,operation,kernel)
        otsu = cv2.threshold(relief[inside].reshape(-1,1),0,255,cv2.THRESH_OTSU)[0]
        on = relief > min(60,max(14,otsu*0.8))
        middle = on & core
        if np.count_nonzero(middle) < 20:
            continue
        inks = lab[middle]
        colour = np.median(inks,0)
        for _ in range(5):
            around = colour
            similar = _near_colour(inks,around)
            if not similar.any():
                break
            colour = np.median(inks[similar],0)
        close = _near_colour(lab,around)
        # Colour parts the letters from the edges they touch, so look for passing lines after it.
        ink = _own_strokes(on&close,inside,core,line) & inside
        score = (middle&ink).sum()/middle.sum()*(ink[core].mean()-ink[inside&~core].mean())
        if best is None or score > best[0]:
            best = score,ink.astype(np.uint8),colour
    if best is None or not best[1].any():
        return mask
    _,ink,colour = best
    depth = cv2.distanceTransform(ink,cv2.DIST_L2,3)
    ridge = depth[(depth >= cv2.dilate(depth,np.ones((3,3),np.uint8))-1e-3) & (depth > 1)]
    width = float(np.clip(2*np.median(ridge) if len(ridge) else 0.1*line,2,0.16*line))
    tight = cv2.dilate(ink,_disc(2*(int(round(width*0.9))+2)+1))
    spared = (mask > 0) & inside & (tight == 0)
    if not spared.any():
        return mask
    chroma = np.linalg.norm(lab[...,1:]-128,axis=2)
    vivid = (chroma[spared] > np.linalg.norm(colour[1:]-128)+20).mean()
    return tight if vivid >= 0.6 else mask


_SIDES = [(1,1),(0,1),(1,0),(-1,1),(1,-1),(-1,0),(0,-1),(-1,-1)]


def _shifted(mask, dx, dy):
    h,w = mask.shape
    out = np.zeros_like(mask)
    out[max(0,dy):h+min(0,dy),max(0,dx):w+min(0,dx)] = mask[max(0,-dy):h+min(0,-dy),max(0,-dx):w+min(0,-dx)]
    return out


def _with_shadow(crop, mask, line, others=None):
    """Grow the mask on the sides where a soft shadow darkens the backdrop all along the line.

    The edge of a shadow left behind draws the letters again as faint marks. `others` holds the lettering
    of every line, which is no backdrop to compare with.
    """
    ys,xs = np.nonzero(mask)
    if not len(xs):
        return mask
    others = mask if others is None else others
    reach = int(np.clip(line*0.2,4,12))
    h,w = mask.shape
    light = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype(np.float32)
    across = np.ptp(xs) >= np.ptp(ys)
    low,high = (xs.min(),xs.max()) if across else (ys.min(),ys.max())
    parts = max(3,min(12,int((high-low)/max(1,line*1.2))))
    grown = mask > 0
    for dx,dy in _SIDES:
        covered,best,first = mask > 0,None,None
        for step in range(1,reach+1):
            moved = _shifted(mask,dx*step,dy*step) > 0
            y,x = np.nonzero(moved & ~covered & (others == 0))
            covered |= moved
            # Compare each point with the backdrop just past the shadow on the same side. A slope or a dark
            # object of the scene does not follow the letters, so it cancels out along the line.
            ahead = reach+3-step
            fy,fx = y+dy*ahead,x+dx*ahead
            keep = (fy >= 0) & (fy < h) & (fx >= 0) & (fx < w)
            y,x,fy,fx = y[keep],x[keep],fy[keep],fx[keep]
            keep = others[fy,fx] == 0
            y,x,fy,fx = y[keep],x[keep],fy[keep],fx[keep]
            drop = (light[y,x]-light[fy,fx])/np.maximum(light[fy,fx],20)
            part = np.clip(((x if across else y)-low)*parts//max(1,high-low+1),0,parts-1)
            means = [np.median(drop[part == n]) for n in range(parts) if np.count_nonzero(part == n) >= 8]
            depth = -np.median(means) if len(means) >= max(2,parts*0.5) else 0
            first = depth if first is None else first
            # A shadow is deepest at the letters and fades from there. The dark edge of a sign stays even.
            if first < 0.08 or (step == 2 and depth > 0.9*first):
                best = None
                break
            if depth < 0.04 or np.mean(np.less(means,-0.02)) < 0.7:
                break
            best = covered.copy()
        else:
            # A shadow fades out within reach. An even dark face, such as a sign, goes on to its border.
            best = None
        if best is not None:
            grown |= best
    return grown.astype(mask.dtype)*mask.max()


def _cover_dark_outline(crop, strokes, line):
    """Cover the thin rim outside bright subtitles with thick dark outlines."""
    if line < 28 or not strokes.any():
        return strokes
    light = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright = cv2.inRange(light, 208, 255) & strokes
    if cv2.countNonZero(bright) < .035 * cv2.countNonZero(strokes):
        return strokes
    radius = max(2, round(line*.055))
    # Coloured outlines already extend further into the general stroke mask.
    white = cv2.inRange(crop, (190,)*3, (255,)*3) & bright
    if cv2.countNonZero(white) < .5 * cv2.countNonZero(bright):
        radius -= 1
    # Inspect the outer ring separately: a dark centre in a white outline or
    # a thin offset shadow must not be mistaken for a thick subtitle border.
    inner = max(1, round(line*.05))
    outer = max(inner+1, round(line*.075))
    fringe = cv2.subtract(cv2.dilate(bright, _disc(2*outer+1)), cv2.dilate(bright, _disc(2*inner+1)))
    count = cv2.countNonZero(fringe)
    if not count or cv2.countNonZero(fringe & cv2.inRange(light, 0, 74)) < .68 * count:
        return strokes
    # Grow only near bright cores. Leave unrelated patterns and object edges intact.
    near = cv2.dilate(bright, _disc(2*round(line*.20)+1))
    return strokes | (cv2.dilate(strokes, _disc(2*min(6,radius)+1)) & near)


def _outlined_caption(frame, q):
    """Isolate white ink with a consistent dark border, even over fine line art."""
    x, y, w, h = cv2.boundingRect(q.astype(np.float32))
    if (h < 32 or w < 3*h or abs(q[1,1]-q[0,1]) > .15*h
            or x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]):
        return
    pad = round(.12*h)
    roi = np.s_[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
    crop = frame[roi]
    light = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    relief = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, _disc(round(.26*h)|1))
    bright = cv2.inRange(crop, (175,)*3, (255,)*3)
    box = np.zeros_like(light)
    cv2.fillConvexPoly(box, np.rint(q-[roi[1].start,roi[0].start]).astype(np.int32), 255)
    ink = bright & box & cv2.inRange(relief, 75, 255)
    # Reject isolated highlights that do not have their own dark surround.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(n, np.uint8)
    reach = max(2, round(.052*h))
    kernel = _disc(2*reach+1)
    for i, (u,v,a,b,area) in enumerate(stats[1:], 1):
        if area < max(2, .00045*h*h) or b > .88*h or a > 1.4*h:
            continue
        patch = np.s_[max(0,v-reach):v+b+reach, max(0,u-reach):u+a+reach]
        part = (labels[patch] == i).astype(np.uint8)
        rim = (cv2.dilate(part, kernel) > 0) & (ink[patch] == 0)
        if rim.any() and (light[patch][rim] < 135).mean() >= .75:
            keep[i] = 255
    ink = keep[labels]
    pixels = cv2.countNonZero(ink)
    if not .027*w*h < pixels < .22*w*h or np.median(light[ink > 0]) < 225:
        return
    xs = np.flatnonzero(ink.any(axis=0))
    if xs[-1]-xs[0] < .68*w:
        return
    radius = max(3, round(.098*h))
    mask = cv2.dilate(ink, _disc(2*radius+1))
    # A dark background can pass the rim test while wide, unoutlined strokes
    # disappear in the top-hat filter. Fall back if many white cores are missing.
    cores = cv2.inRange(crop, (225,)*3, (255,)*3) & box
    if cv2.countNonZero(cores & ~mask) > .20 * cv2.countNonZero(cores):
        return
    # Only take over from the general mask on strong evidence of a thick rim.
    ring = cv2.subtract(cv2.dilate(ink, kernel), cv2.dilate(ink, _disc(2*max(1,reach//2)+1)))
    if not ring.any() or (light[ring > 0] < 125).mean() < .88:
        return
    return roi, mask


def _trailing_exclamation(frame, q):
    """Recover an isolated outlined ! missed at the end of a centered subtitle."""
    left, top = np.floor(q.min(axis=0)).astype(int)
    right, bottom = np.ceil(q.max(axis=0)).astype(int)
    h = bottom - top
    offset = frame.shape[1] - left - right  # ideal extra width for a centered row
    if (h < 25 or right-left < 3*h or top < .7*frame.shape[0]
            or not .12*h < offset < 1.3*h or abs(q[1,1]-q[0,1]) > .12*h):
        return
    patch = frame[top:bottom, right:right+round(.76*h)]
    if not patch.size:
        return
    white = cv2.inRange(patch, (175,)*3, (255,)*3)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(white)
    for i, (x, y, w, length, _) in enumerate(stats[1:], 1):
        if not (.15*h <= centers[i,0] <= .65*h and .15*h <= y <= .48*h
                and .16*h <= length <= .42*h and w <= .12*h and length >= 2.8*w
                and centers[i,0] < 2*offset):
            continue
        for j, (dx, dy, dw, dh, _) in enumerate(stats[1:], 1):
            if not (abs(centers[j,0]-centers[i,0]) <= .045*h and 0 < dy-y-length <= .13*h
                    and .02*h <= min(dw,dh) <= max(dw,dh) <= .13*h):
                continue
            mark = ((labels == i) | (labels == j)).astype(np.uint8)
            rim = cv2.dilate(mark, _disc(2*max(1,round(.035*h))+1)) > mark
            if rim.any() and (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[rim] < 100).mean() >= .65:
                pad = round(.1*h)
                return ((right+min(x,dx)-pad, top+y-pad),
                        (right+max(x+w,dx+dw)+pad, top+dy+dh+pad))


def _erase_area(mask, track, q, frame, refine=None):
    """Automatic readings lose only their strokes. A box drawn or adjusted by hand is erased whole."""
    if frame is not None and track.text and not track.corrections and not track.touchup:
        punctuation = _trailing_exclamation(frame, q)
        if punctuation:
            cv2.rectangle(mask, *punctuation, 255, -1)
        precise = _outlined_caption(frame, q)
        if precise is not None:
            roi, strokes = precise
            if refine is not None:
                strokes = refine(frame, track, q, roi, strokes) & strokes
            mask[roi] |= strokes
            return roi, strokes, min(_dimensions(q))
        found = lettering(frame,q)
        if found is not None:
            roi,strokes = found
            strokes = (_cover_dark_outline(frame[roi], strokes, min(_dimensions(q)))
                       if refine is None else refine(frame,track,q,roi,strokes))
            mask[roi] |= strokes
            return roi,strokes,min(_dimensions(q))
    box = np.zeros_like(mask)
    cv2.fillConvexPoly(box,np.rint(q).astype(np.int32),255)
    mask |= cv2.dilate(box,np.ones((5,5),np.uint8))


def _erase_shadows(mask, lines, frame):
    """Second pass, once the letters of all lines are known."""
    letters = mask.copy()
    for roi,strokes,line in filter(None,lines):
        mask[roi] |= _with_shadow(frame[roi],strokes,line,letters[roi])


def _close_slivers(mask, size=9):
    padded = cv2.copyMakeBorder(mask,size,size,size,size,cv2.BORDER_CONSTANT,value=0)
    return cv2.morphologyEx(padded,cv2.MORPH_CLOSE,_disc(size))[size:-size,size:-size]


# EN: Marks the pixels of the letters to erase at one frame.
# VI: Đánh dấu các điểm ảnh thuộc nét chữ cần xóa tại một khung hình.
def removal_mask(shape, tracks, index, frame=None, refine=None):
    """Mask of the lettering removed at this frame and mask of pixels never usable as background.

    `refine` may narrow the mask of an automatic line, see src/ai_engines/text_strokes.py.
    """
    pending = _pending(tracks, index)
    hole = np.zeros(shape[:2], np.uint8)
    lines = [_erase_area(hole,t,q,frame,refine) for t,q in pending if t.action != "protect" and not t.caption_only]
    _erase_shadows(hole,lines,frame)
    if frame is not None and hole.any():
        # Slivers left between two lines would survive as specks on the repainted face.
        hole = _close_slivers(hole)
    # Soft shadows and compression noise around the strokes are not clean background either.
    blocked = cv2.dilate(hole,np.ones((7,7),np.uint8)) if frame is not None and hole.any() else hole.copy()
    for t,q in pending:
        if t.action == "protect":
            cv2.fillConvexPoly(hole, np.rint(q).astype(np.int32), 0)
            cv2.fillConvexPoly(blocked, np.rint(q).astype(np.int32), 255)
    # Lettering can fade in before OCR sees it and out after OCR loses it.
    for t in tracks:
        if not t.caption_only and t.action in ("erase","replace") and not t.start <= index <= t.end:
            if t.start-FADE_MARGIN <= index <= t.end+FADE_MARGIN:
                edge = np.rint(t.quad(t.start if index < t.start else t.end)).astype(np.int32)
                cv2.fillConvexPoly(blocked, edge, 255)
    return hole, blocked


def fill_region(frame, mask, lama=None):
    """Paint every hole of one frame from its surroundings."""
    out = frame.copy()
    for roi,_ in _mask_groups(mask, lama):
        region, part = frame[roi], mask[roi]
        clean = lama.inpaint(region, part) if lama else cv2.inpaint(region, part, 3, cv2.INPAINT_NS)
        cv2.copyTo(clean, part, out[roi])
    return out


def _mask_groups(mask, lama):
    gap = getattr(lama, "group_gap", 0)
    groups = cv2.dilate(mask, np.ones((gap,gap),np.uint8)) if gap else mask
    contours, _ = cv2.findContours(groups, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pad = 96 if lama else 12
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        yield np.s_[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad], (x,y)


# EN: Draws the translations over the restored background.
# VI: Vẽ bản dịch lên nền đã phục hồi.
def compose(original, background, tracks, index):
    """Draw translations and protected pixels over an already restored background."""
    pending = _pending(tracks, index)
    if not pending:
        return background
    return _draw_translations(background.copy(), pending, index, original)


def render(frame, tracks, index, lama=None, *, overlay_only=False, history=None, refine=None):
    pending = _pending(tracks, index, overlay_only)
    if not any(t.action!="protect" for t,_ in pending):
        return frame
    if overlay_only and not any(t.touchup for t,_ in pending):
        return _draw_translations(frame.copy(),pending,index,frame)
    mask = np.zeros(frame.shape[:2], np.uint8)
    lines = [_erase_area(mask,t,q,frame,refine) for t,q in pending
             if t.action!="protect" and not t.caption_only and (t.touchup or not overlay_only)]
    _erase_shadows(mask,lines,frame)
    for t,q in pending:
        if t.action=="protect":
            cv2.fillConvexPoly(mask,np.rint(q).astype(np.int32),0)
    # Restrict reconstruction to the selected quadrilaterals, including a small stroke margin.
    out = frame.copy()
    for roi,(x,y) in _mask_groups(mask, lama):
        region = frame[roi]
        part = mask[roi]
        if lama:
            clean = lama.inpaint(region, part)
        elif overlay_only and region.shape[0]*region.shape[1]>80000:
            scale = (80000/(region.shape[0]*region.shape[1]))**.5
            small = cv2.resize(region,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            holes = cv2.resize(part,small.shape[1::-1],interpolation=cv2.INTER_AREA)
            clean = cv2.resize(cv2.inpaint(small,holes,3,cv2.INPAINT_NS),region.shape[1::-1],
                               interpolation=cv2.INTER_CUBIC)
        else:
            clean = cv2.inpaint(region, part, 3, cv2.INPAINT_NS)
        if history is not None:
            clean = history.stabilize(index,(x,y),region,part,clean)
        cv2.copyTo(clean, part, out[roi])
    return _draw_translations(out,pending,index,frame)
