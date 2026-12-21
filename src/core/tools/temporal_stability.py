"""Motion-sensitive background stabilization without retaining whole video batches."""
import cv2
import numpy as np


def changed_edges(current, other, threshold=12):
    """Reject moving detail even when its contrast is below a global motion gate."""
    delta = cv2.subtract(current, other, dtype=cv2.CV_16S)
    # Include the centre of thin moving strokes, not just their two edges.
    high = cv2.dilate(delta, None, iterations=3)
    low = cv2.erode(delta, None, iterations=3)
    cv2.subtract(high, low, dst=high)
    return cv2.inRange(high, (0,0,0), (threshold,)*3) == 0


class BackgroundHistory:
    """One previous clean crop per stationary region, before text is composited."""

    def __init__(self):
        self.index = None
        self.current = {}
        self.previous = {}

    def stabilize(self, index, origin, source, mask, clean):
        if index != self.index:
            self.previous = self.current if self.index == index-1 else {}
            self.index, self.current = index, {}
        key = (origin, mask.shape)
        old = self.previous.pop(key, None)
        ring = cv2.subtract(cv2.dilate(mask, None, iterations=6), mask)
        if old is not None and cv2.countNonZero(ring):
            previous, previous_mask, recovered = old
            # A new mask may uncover an object. Never borrow across its boundary.
            if np.array_equal(mask, previous_mask):
                diff = cv2.absdiff(source, previous)
                motion = max(cv2.mean(diff, mask=ring)[:3])
                if motion < 6:
                    stable = cv2.inRange(cv2.absdiff(clean, recovered), (0,0,0), (18,18,18))
                    stable &= mask
                    stable[changed_edges(clean, recovered)] = 0
                    # Suppress blending beside moving objects on an otherwise still background.
                    moving = cv2.bitwise_and(ring, cv2.bitwise_not(cv2.inRange(diff,(0,0,0),(12,12,12))))
                    stable[cv2.dilate(moving,None,iterations=6)>0] = 0
                    weight = .62 * (1-motion/6)
                    mixed = cv2.addWeighted(clean,1-weight,recovered,weight,0)
                    cv2.copyTo(mixed, stable, clean)
        self.current[key] = (source.copy(),mask.copy(),clean.copy())
        return clean


def neighbor_frames(stream, enabled):
    """Keep at most one frame on either side. Emit both endpoints unchanged."""
    if not enabled:
        for frame in stream:
            yield None, frame, None
        return
    it = iter(stream)
    before, current = None, next(it, None)
    while current is not None:
        after = next(it, None)
        yield before, current, after
        before, current = current, after


def stabilize_backdrop(before, current, after, tracks, index):
    """Reduce isolated fluctuations on a restored background before adding lettering."""
    if before is None or after is None or before.shape != current.shape or after.shape != current.shape:
        return current
    output = None
    for track in tracks:
        if track.action != "replace" or track.touchup or not track.start < index < track.end:
            continue
        quads = [track.quad(i) for i in (index-1,index,index+1)]
        x,y,w,h = cv2.boundingRect(quads[1])
        left,top = max(0,x-6),max(0,y-6)
        if x+w<=0 or y+h<=0 or left>=current.shape[1] or top>=current.shape[0]:
            continue
        roi = np.s_[top:y+h+6,left:x+w+6]
        center = current[roi]
        mask = np.full(center.shape[:2],255,np.uint8)
        for q in quads:
            inside = np.zeros_like(mask)
            cv2.fillConvexPoly(inside,np.rint(q-[left,top]).astype(np.int32),255)
            mask &= inside
        if not mask.any():
            continue
        ring = cv2.subtract(cv2.dilate(mask,None,iterations=5),mask)
        if not ring.any():
            continue
        prev,nxt = before[roi],after[roi]
        if any(max(cv2.mean(cv2.absdiff(center,f),mask=ring)[:3])>8 for f in (prev,nxt)):
            continue
        # Both neighbors must agree. Exclude moving contours and flashes of real detail.
        agree = cv2.inRange(cv2.absdiff(prev,nxt),(0,0,0),(9,9,9))
        agree = cv2.erode(agree,None,iterations=1)
        reference = cv2.addWeighted(prev,.5,nxt,.5,0)
        allowed = mask & agree & cv2.inRange(cv2.absdiff(center,reference),(0,0,0),(24,24,24))
        allowed[changed_edges(center,reference,16)] = 0
        if not cv2.countNonZero(allowed):
            continue
        if output is None:
            output = current.copy()
        filtered = cv2.addWeighted(center,.36,reference,.64,0)
        cv2.copyTo(filtered,allowed,output[roi])
    if output is None:
        return current
    for track in tracks:
        if track.action=="protect":
            q = track.quad(index)
            if q is not None:
                protected = np.zeros(current.shape[:2],np.uint8)
                cv2.fillConvexPoly(protected,np.rint(q).astype(np.int32),255)
                cv2.copyTo(current,protected,output)
    return output
