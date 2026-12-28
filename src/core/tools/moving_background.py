# EN: Restores the background behind moving text with real pixels from other frames, where
# that spot is not covered.
# VI: Phục hồi nền sau chữ chuyển động bằng điểm ảnh thật ở khung hình khác, nơi vị trí đó
# không bị che.
"""Phục hồi nền sau chữ chuyển động bằng điểm ảnh thật ở khung khác, phần còn lại giao cho mô hình."""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

LOOKAHEAD = 24
KEY_STEP = 6
MAX_KEYS = 10
MAX_CANDIDATES = 9
# Trần bộ nhớ cho các khung giữ lại, để video 4K không chiếm hết RAM.
MEMORY_BUDGET = 480 * 1024 * 1024
MOTION_WIDTH = 640
NOISE = 7.
MISMATCH = .04
MAX_MISSING = .4
_IDENTITY = np.eye(3)


class _Item:
    __slots__ = ("index", "frame", "hole", "blocked", "payload", "pose", "scene", "quads")

    def __init__(self, index, frame, hole, blocked, payload, quads=None):
        self.quads = quads
        self.index, self.frame, self.hole, self.blocked, self.payload = index, frame, hole, blocked, payload
        self.pose, self.scene = _IDENTITY, 0

    def cells(self):
        """Chia mỗi dòng chữ thành các đoạn ngắn, để nhận ra dòng chỉ còn sót một phần."""
        if self.quads is None:
            count, _, boxes, _ = cv2.connectedComponentsWithStats(self.hole)
            self.quads = [np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]]) for x, y, w, h, _ in boxes[1:count]]
        for q in self.quads:
            wide, high = np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[3]-q[0])
            if high > wide:
                q, wide, high = np.roll(q, -1, axis=0), high, wide
            parts = max(1, round(wide/max(1., 2*high)))
            for k in range(parts):
                a, b = k/parts, (k+1)/parts
                yield np.float32([q[0]+(q[1]-q[0])*a, q[0]+(q[1]-q[0])*b, q[3]+(q[2]-q[3])*b, q[3]+(q[2]-q[3])*a])


def _fit(points_a, points_b, minimum):
    """Phép biến đổi đưa a về b. Trả về None khi không đủ điểm khớp."""
    if len(points_a) < minimum:
        return None
    m, inliers = cv2.estimateAffinePartial2D(points_a, points_b, method=cv2.RANSAC, ransacReprojThreshold=1.0,
                                             maxIters=500, confidence=.995)
    if m is None or inliers.sum() < max(minimum, .5*len(points_a)):
        return None
    scale = np.hypot(m[0, 0], m[1, 0])
    if not .7 < scale < 1.4:
        return None
    return np.vstack([m, [0, 0, 1]])


def _peak(image):
    """Kênh lớn nhất ở mỗi điểm, như image.max(axis=2) nhưng nhanh hơn nhiều."""
    a, b, c = cv2.split(image)
    return cv2.max(cv2.max(a, b), c)


def _flow(a, b, mask, count):
    points = cv2.goodFeaturesToTrack(a, count, .01, 5, mask=mask)
    if points is None:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(21, 21), maxLevel=3)
    good = (ok & ok2).ravel().astype(bool) & (np.abs(back-points).max(axis=2).ravel() < .5)
    return points[good, 0], moved[good, 0]


def _snap(m, w, h):
    """Dịch chuyển gần đúng số nguyên thì sao chép thẳng điểm ảnh để không làm mềm chi tiết."""
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64).T
    shift = (m @ corners - corners)[:2]
    whole = np.rint(shift.mean(axis=1))
    if np.abs(shift-whole[:, None]).max() < .2:
        out = np.eye(3)
        out[:2, 2] = whole
        return out
    return m


class MovingBackground:
    """
    Nhận khung theo thứ tự và trả lại (payload, khung đã phục hồi) đúng thứ tự đó.

    Điểm ảnh bị chữ che được lấy từ khung mà chữ đã rời chỗ đó, sau khi bù chuyển động máy quay.
    Vùng có người hoặc vật cử động không đủ tin cậy nên được giao trọn cho `painter`.
    """

    def __init__(self, painter, lookahead=LOOKAHEAD, stop=None):
        self.painter, self.lookahead, self.stop = painter, lookahead, stop
        self.queue = deque()
        self.keys = deque(maxlen=MAX_KEYS)
        self.count = 0
        self.small = None
        self.pose, self.scene = _IDENTITY, 0
        self.stats = {"hidden": 0, "real": 0}

    def push(self, frame, hole, blocked=None, payload=None, quads=None):
        """`hole` là vùng cần xóa. `blocked` là phần không được lấy làm nền ở khung này, mặc định bằng `hole`.
        `quads` là bốn góc của từng dòng chữ, dùng để kiểm tra riêng từng dòng."""
        if self.count == 0:
            self._limit(frame)
        item = _Item(self.count, frame, hole, hole if blocked is None else blocked, payload, quads)
        self.count += 1
        self._locate(item)
        self.queue.append(item)
        if len(self.queue) > self.lookahead:
            yield from self._emit()

    def flush(self):
        while self.queue:
            yield from self._emit()
        yield from self.painter.flush()

    def _limit(self, frame):
        room = max(6, int(MEMORY_BUDGET // max(1, frame.nbytes*1.7)))
        keys = min(MAX_KEYS, max(2, room//3))
        self.keys = deque(maxlen=keys)
        self.lookahead = min(self.lookahead, max(3, room-keys-2))

    def _locate(self, item):
        """Cộng dồn chuyển động máy quay so với khung đầu của cảnh."""
        h, w = item.hole.shape
        s = min(1., MOTION_WIDTH/w)
        size = (max(16, round(w*s)), max(16, round(h*s)))
        gray = cv2.cvtColor(cv2.resize(item.frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        free = cv2.resize(cv2.dilate(item.blocked, np.ones((9, 9), np.uint8)), size, interpolation=cv2.INTER_NEAREST) == 0
        if self.small is not None:
            before, before_free = self.small
            both = (free & before_free).astype(np.uint8)
            delta = cv2.mean(cv2.absdiff(gray, before), mask=both)[0]
            step = _IDENTITY
            if delta > .6:
                a, b = _flow(before, gray, both, 300)
                step = _fit(a, b, 8)
                if step is None:
                    step = _IDENTITY
                    if delta > 24:
                        self.scene += 1
                        self.pose = _IDENTITY
            scale = np.diag([size[0]/w, size[1]/h, 1.])
            self.pose = np.linalg.inv(scale) @ step @ scale @ self.pose
        self.small = (gray, free)
        item.pose, item.scene = self.pose, self.scene

    def _emit(self):
        item = self.queue.popleft()
        work, rest = self._restore(item) if item.hole.any() else (item.frame, None)
        if item.index % KEY_STEP == 0:
            self.keys.append(item)
        yield from self.painter.add(item, work, rest)

    def _regions(self, hole):
        h, w = hole.shape
        near = cv2.dilate(hole, np.ones((25, 25), np.uint8))
        count, _, boxes, _ = cv2.connectedComponentsWithStats(near)
        for x, y, bw, bh, _ in boxes[1:count]:
            pad = 56
            yield np.s_[max(0, y-pad):min(h, y+bh+pad), max(0, x-pad):min(w, x+bw+pad)]

    def _restore(self, item):
        work, rest = item.frame.copy(), item.hole > 0
        others = [k for k in list(self.keys)+list(self.queue) if k.scene == item.scene]
        self.stats["hidden"] += int(rest.sum())
        for roi in self._regions(item.hole):
            if self.stop is not None:
                self.stop()
            view = _View(item, roi)
            borrowed, missing = work[roi].copy(), view.inside.copy()
            self._borrow(view, others, borrowed, missing)
            # Nửa thật nửa vẽ để lại vết ghép. Chỉ dùng nền thật khi nó phủ gần hết vùng chữ.
            if np.count_nonzero(missing) <= MAX_MISSING*np.count_nonzero(view.inside):
                got = view.inside & ~missing
                work[roi][got] = borrowed[got]
                rest[roi][got] = False
                self.stats["real"] += int(got.sum())
        return work, (rest if rest.any() else None)

    def _borrow(self, view, others, work, rest):
        inside = view.inside
        if not others or not inside.any():
            return
        ranked = []
        for other in others:
            seen = view.exposes(other)
            if seen is not None:
                ranked.append((abs(other.index-view.item.index), other, seen))
        ranked.sort(key=lambda r: r[0])
        # Dòng chữ đứng yên cũng che chính chỗ đó ở các khung bên cạnh. Nếu mọi khung cộng lại vẫn không đủ
        # để dùng nền thật thì dừng ngay. Chừa một khoảng vì bước căn lại có thể xê dịch vài điểm ảnh.
        enough = (1-MAX_MISSING-.1)*np.count_nonzero(inside)
        got = np.zeros_like(inside)

        def reachable():
            reach = got.copy()
            for _, _, seen in ranked:
                reach |= seen
            return np.count_nonzero(reach) >= enough

        if not reachable():
            return
        need = np.where(inside, 3, 0).astype(np.int16)
        colours, valids, tried = [], [], 0
        # Vài khung đầu đều không khớp nghĩa là cảnh đang cử động, tìm thêm chỉ tốn thời gian.
        while ranked and len(colours) < MAX_CANDIDATES and (colours or tried < 3):
            tried += 1
            gains = [np.count_nonzero(seen & (need > 0)) / (1+.02*distance) for distance, _, seen in ranked]
            best = int(np.argmax(gains))
            if gains[best] < 1:
                break
            _, other, _ = ranked.pop(best)
            found = view.look(other)
            if found is not None:
                colour, trusted = found
                trusted = trusted & inside
                if trusted.any():
                    colours.append(colour)
                    valids.append(trusted)
                    need -= trusted
                    got |= trusted
            if not reachable():
                return
        if not colours:
            return
        ys, xs = np.nonzero(np.any(valids, axis=0))
        for at in range(0, len(ys), 65536):
            yy, xx = ys[at:at+65536], xs[at:at+65536]
            samples = np.stack([c[yy, xx] for c in colours]).astype(np.float32)
            valid = np.stack([v[yy, xx] for v in valids])
            samples[~valid] = np.nan
            middle = np.nanmedian(samples, axis=0)
            close = valid & (np.nan_to_num(np.abs(samples-middle), nan=999).max(axis=2) <= 14)
            support, total = close.sum(axis=0), valid.sum(axis=0)
            # Các khung phải đồng thuận. Một mẫu lẻ chỉ được dùng khi không có mẫu nào trái ngược.
            good = (support*2 > total)
            if not good.any():
                continue
            first = np.argmax(close, axis=0)
            pick = samples[first, np.arange(len(yy))]
            work[yy[good], xx[good]] = np.rint(pick[good]).astype(np.uint8)
            rest[yy[good], xx[good]] = False


class _View:
    """Một vùng của khung đang xử lý, dùng để căn khung khác về đúng vị trí và kiểm tra độ khớp."""

    def __init__(self, item, roi):
        self.item, self.roi = item, roi
        self.y, self.x = roi[0].start, roi[1].start
        self.target = item.frame[roi]
        self.inside = item.hole[roi] > 0
        self.known = (item.blocked[roi] == 0) & ~self.inside
        self.h, self.w = self.inside.shape
        self.gray = cv2.cvtColor(self.target, cv2.COLOR_BGR2GRAY)
        ys = np.nonzero(self.inside.any(axis=1))[0]
        height = int(ys[-1]-ys[0]+1) if len(ys) else 1
        self.window = min(161, max(33, int(height*1.4) | 1))
        self.features = None
        self.maps = {}

    def _matrix(self, other):
        """Tọa độ trong vùng này sang tọa độ trong khung kia."""
        m = other.pose @ np.linalg.inv(self.item.pose)
        offset = np.eye(3)
        offset[:2, 2] = self.x, self.y
        return m @ offset

    def _sample(self, image, m, flags):
        return cv2.warpAffine(image, m[:2], (self.w, self.h), flags=flags | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def _valid(self, other, m):
        free = self._crop(other, m)
        if free is None:
            return None
        crop, local = free
        clear = cv2.compare(other.blocked[crop], 0, cv2.CMP_EQ)
        return self._sample(clear, local, cv2.INTER_LINEAR) == 255

    def _crop(self, other, m):
        corners = m @ np.array([[0, self.w, 0, self.w], [0, 0, self.h, self.h], [1, 1, 1, 1]], np.float64)
        fh, fw = other.blocked.shape
        x0, y0 = np.floor(corners[:2].min(axis=1)).astype(int)-3
        x1, y1 = np.ceil(corners[:2].max(axis=1)).astype(int)+4
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
        if x1-x0 < 8 or y1-y0 < 8:
            return None
        local = m.copy()
        local[:2, 2] -= x0, y0
        return np.s_[y0:y1, x0:x1], local

    def exposes(self, other):
        valid = self._valid(other, self._matrix(other))
        if valid is None:
            return None
        seen = valid & self.inside
        return seen if seen.any() else None

    def _refine(self, other, m):
        """Căn lại theo nền sát vùng chữ, vì nền gần và nền xa không trôi cùng tốc độ."""
        place = self._crop(other, m)
        if place is None:
            return m
        crop, local = place
        gray = cv2.cvtColor(self._sample(other.frame[crop], local, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        clear = self.known & self._valid(other, m)
        error = cv2.absdiff(self.gray, gray)
        if cv2.mean(error, mask=clear.astype(np.uint8))[0] < .8:
            return m
        a, b = _flow(self.gray, gray, cv2.erode(clear.astype(np.uint8), np.ones((5, 5), np.uint8)), 150)
        local_fit = _fit(a, b, 8)
        return m if local_fit is None else m @ local_fit

    def _spread(self, clean, k, safe):
        gray = self.gray.astype(np.float32)
        mean = cv2.blur(gray*clean, k) / safe
        return np.maximum(cv2.blur(gray*gray*clean, k)/safe - mean*mean, 0)

    def _lettering_left(self, colour, trusted):
        """Những đoạn chữ của khung này vẫn y nguyên ở khung kia, xét riêng từng dòng."""
        left = np.zeros(self.inside.shape, np.uint8)
        edges = cv2.morphologyEx(self.gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        strokes = trusted & self.inside & (edges > 40)
        same = strokes & (_peak(cv2.absdiff(colour, self.target)) <= 25)
        for cell in self.item.cells():
            place = np.rint(cell-[self.x, self.y]).astype(np.int32)
            x, y, w, h = cv2.boundingRect(place)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(self.w, x+w), min(self.h, y+h)
            if x1 <= x0 or y1 <= y0:
                continue
            part = np.zeros((y1-y0, x1-x0), np.uint8)
            cv2.fillConvexPoly(part, place-np.int32([x0, y0]), 1)
            area, part = np.s_[y0:y1, x0:x1], part > 0
            total = np.count_nonzero(strokes[area] & part)
            if total >= 20 and np.count_nonzero(same[area] & part) > .6*total:
                left[area][part] = 1
        return cv2.dilate(left, np.ones((7, 7), np.uint8)) > 0

    def look(self, other):
        """Màu nền của khung kia tại vùng này và những điểm đáng tin. None nếu không dùng được."""
        m = self._matrix(other)
        offset = np.eye(3)
        offset[:2, 2] = self.x, self.y
        m = self._refine(other, m)
        m = _snap(m @ np.linalg.inv(offset), self.w, self.h) @ offset
        place, valid = self._crop(other, m), self._valid(other, m)
        if place is None or valid is None:
            return None
        crop, local = place
        plate = self._sample(other.frame[crop], local, cv2.INTER_CUBIC)
        clean = (self.known & valid).astype(np.float32)
        k = (self.window, self.window)
        share = cv2.blur(clean, k)
        safe = np.maximum(share, 1e-3)
        diff = cv2.subtract(self.target, plate, dtype=cv2.CV_32F) * clean[..., None]
        shift = cv2.blur(diff, k) / safe[..., None]
        error = _peak(np.abs(diff-shift*clean[..., None]))
        outliers = cv2.blur((error > 24).astype(np.float32), k) / safe
        # So sai số với độ tương phản tại chỗ, để cảnh tối có vật chuyển động không bị coi là khớp.
        energy = cv2.blur(error*error, k) / safe
        spread = self._spread(clean, k, safe)
        trusted = (valid & (share >= .06) & (_peak(np.abs(shift)) <= 14) & (outliers <= .05)
                   & (energy <= np.minimum(np.maximum(NOISE, MISMATCH*spread), 90)))
        colour = np.rint(np.clip(plate+shift, 0, 255)).astype(np.uint8)
        # Khung kia vẫn còn đúng dòng chữ này nhưng bộ nhận diện bỏ sót, nên không phải nền sạch.
        trusted &= ~self._lettering_left(colour, trusted)
        seen = trusted & self.inside
        shown = np.count_nonzero(seen)
        if shown > .5*np.count_nonzero(self.inside):
            changed = _peak(cv2.absdiff(colour, self.target)) > 25
            if np.count_nonzero(changed & seen) < .03*shown:
                return None
        return colour, trusted


def _soft_paste(target, clean, rest, hole):
    """Dán phần vẽ bù, chuyển dần sang nền thật ở mép nằm trong vùng chữ."""
    near = cv2.dilate(rest.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    alpha = cv2.GaussianBlur(near, (0, 0), 2) * (hole > 0)
    alpha[rest] = 1
    ys, xs = np.nonzero(alpha > .01)
    weight = alpha[ys, xs, None]
    target[ys, xs] = np.rint(target[ys, xs]*(1-weight) + clean[ys, xs]*weight).astype(np.uint8)


# EN: Fills what is still missing one frame at a time.
class FramePainter:
    """Vẽ bù từng khung ngay lập tức, phù hợp với OpenCV và LaMa."""

    def __init__(self, inpaint, history=None):
        self.inpaint, self.history = inpaint, history

    def add(self, item, work, rest):
        if rest is not None:
            hole = rest.astype(np.uint8)*255
            clean = self.inpaint(work, hole)
            if self.history is not None:
                clean = self.history.stabilize(item.index, (0, 0), item.frame, hole, clean)
            _soft_paste(work, clean, rest, item.hole)
        yield item.payload, work

    def flush(self):
        return iter(())


# EN: Fills what is still missing with a video model, so neighbouring frames stay consistent.
class VideoPainter:
    """Vẽ bù theo từng đoạn bằng mô hình video, để các khung liền nhau khớp với nhau."""

    def __init__(self, inpaint, chunk=32, margin=8, area=230_000, stop=None, rescue=None):
        # `rescue` paints one frame by itself when even the smallest size does not fit in graphics memory.
        self.rescue = rescue
        self.fits = None  # (size that fitted after a failure, when to try the full size again)
        self.inpaint, self.chunk, self.margin, self.area, self.stop = inpaint, chunk, margin, area, stop
        self.past = deque(maxlen=margin)
        self.waiting = []

    def add(self, item, work, rest):
        if self.waiting and item.scene != self.waiting[-1][0].scene:
            yield from self._run(len(self.waiting))
        if self.past and item.scene != self.past[-1][0].scene:
            self.past.clear()
        if not self.waiting and rest is None:
            self.past.append((item, work, None))
            yield item.payload, work
            return
        if not self.waiting:
            limit = max(6, int(MEMORY_BUDGET // (work.nbytes*2.4)))
            self.size = min(self.chunk, max(4, limit-self.margin))
        self.waiting.append((item, work, rest))
        if len(self.waiting) >= self.size+self.margin:
            yield from self._run(self.size)
        elif all(w[2] is None for w in self.waiting[-self.margin:]) and len(self.waiting) > self.margin:
            yield from self._run(len(self.waiting))

    def flush(self):
        yield from self._run(len(self.waiting))

    def _run(self, count):
        if not count:
            return
        if any(w[2] is not None for w in self.waiting[:count]):
            self._paint(count)
        done, self.waiting = self.waiting[:count], self.waiting[count:]
        for item, work, _ in done:
            self.past.append((item, work, None))
            yield item.payload, work

    def _paint(self, count):
        steps = list(self.past)+self.waiting
        first = len(self.past)
        union = np.zeros(steps[0][0].hole.shape, np.uint8)
        for _, _, rest in steps[first:first+count]:
            if rest is not None:
                union |= rest.astype(np.uint8)
        h, w = union.shape
        for x, y, bw, bh in _boxes(union):
            if self.stop is not None:
                self.stop()
            pad = 64
            x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(w, x+bw+pad), min(h, y+bh+pad)
            roi = np.s_[y0:y1, x0:x1]
            area = self.fits[0] if self.fits and time.monotonic() < self.fits[1] else self.area
            holes = _hide_passing_objects([work[roi] for _, work, _ in steps],
                                          [self._unusable(item, rest, roi) for item, _, rest in steps])
            while True:
                try:
                    clean = self._call([(work[roi], hole) for (_, work, _), hole in zip(steps, holes)], area)
                    break
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower() or (area < 60_000 and self.rescue is None):
                        raise
                    if area < 60_000:
                        clean = [self.rescue(work[roi], hole) for (_, work, _), hole in zip(steps, holes)]
                        break
                    area //= 2
                    self.fits = area, time.monotonic()+60
            for (item, work, rest), painted in list(zip(steps, clean))[first:first+count]:
                if rest is not None and rest[roi].any():
                    _soft_paste(work[roi], painted, rest[roi], item.hole[roi])

    @staticmethod
    def _unusable(item, rest, roi):
        """Chữ đang hiện hoặc mờ dần mà chưa được xóa cũng không được làm mẫu cho khung bên cạnh."""
        faint = (item.blocked[roi] > 0) & (item.hole[roi] == 0)
        if rest is None:
            return faint if faint.any() else None
        return rest[roi] | faint

    def _call(self, parts, area):
        h, w = parts[0][0].shape[:2]
        scale = min(1., (area/(h*w))**.5)
        size = (max(128, int(w*scale)//8*8), max(128, int(h*scale)//8*8))
        images = [cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image, _ in parts]
        masks = [np.zeros(size[::-1], np.uint8) if rest is None else
                 np.where(cv2.resize(rest.astype(np.uint8)*255, size, interpolation=cv2.INTER_AREA) > 0, 255, 0).astype(np.uint8)
                 for _, rest in parts]
        return [cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC) for image in self.inpaint(images, masks)]


def _hide_passing_objects(images, holes, limit=40):
    """Che thêm chỗ có vật lướt ngang ở khung này nhưng là chữ cần xóa ở khung khác.

    Mô hình video lấy màu ở chỗ không bị che để vẽ các khung còn lại. Nếu nền quanh đó đã đổi hẳn màu,
    chẳng hạn con dấu đỏ vừa đè lên tiêu đề, màu ấy không phải nền của chữ.
    """
    h, w = images[0].shape[:2]
    if not any(hole is not None and hole.any() for hole in holes):
        return holes
    s = min(1., 160/max(h, w))
    size = (max(8, round(w*s)), max(8, round(h*s)))
    k = max(5, int(96*s) | 1)
    taken, tones = [], []
    for image, hole in zip(images, holes):
        near = np.zeros(size[::-1], np.float32) if hole is None else \
            cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        clear = (near == 0).astype(np.float32)
        share = cv2.blur(clear, (k, k))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        tone = cv2.blur(small*clear[..., None], (k, k)) / np.maximum(share, 1e-3)[..., None]
        tone[share < .03] = np.nan
        taken.append(near)
        tones.append(tone)
    taken, tones = np.stack(taken), np.stack(tones)
    # Chỉ xét chữ đứng yên. Khi cả biển chữ di chuyển, nền đổi màu là chuyện bình thường.
    still = (taken > 0).mean(axis=0) >= .6
    there = (taken > 0) & still
    half = np.maximum(there.sum(axis=0), 1)
    crossed = [(there & (np.nan_to_num(np.abs(tones-tone), nan=0).max(axis=3) > limit)).sum(axis=0)*2 > half
               for tone in tones]
    # Vật lướt ngang phủ một mảng đáng kể. Phần nhỏ hơn chỉ tính khi nó đang đến hoặc đang rời đi.
    part = np.array([np.count_nonzero(c) for c in crossed]) / max(1, np.count_nonzero(still))
    large = part >= .25
    # Kiểu "same" trả về ít nhất ba phần tử, nên hỏng khi chỉ còn một hoặc hai khung.
    beside = np.convolve(np.pad(large, 1), np.ones(3), "valid") > 0
    out = []
    for hole, mine, passing, use in zip(holes, taken, crossed, large | (beside & (part >= .12))):
        if use and (passing & (mine == 0)).any():
            # Mô hình khuếch đại cả một chấm màu lọt giữa vùng che, nên khép luôn các khe hẹp quanh đó.
            around = cv2.dilate(passing.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            full = cv2.dilate((passing | (still & around & (mine > 0))).astype(np.uint8), np.ones((3, 3), np.uint8))
            bad = cv2.resize(full, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            hole = bad if hole is None else hole | bad
            near = cv2.resize((still & around).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            hole = hole | near & (cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)) > 0)
        out.append(hole)
    return out


def _boxes(union):
    """Gộp các vùng gần nhau, để mỗi lượt mô hình chỉ xử lý phần cần thiết."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(union, np.ones((97, 97), np.uint8)))
    for label in range(1, count):
        x, y, w, h = stats[label][:4]
        inner = cv2.boundingRect(union[y:y+h, x:x+w])
        if inner[2] and inner[3]:
            yield x+inner[0], y+inner[1], inner[2], inner[3]
