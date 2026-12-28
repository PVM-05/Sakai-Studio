# EN: Optional step that narrows the erased area to the letter strokes, so more of the real
# background is kept.
# VI: Bước tùy chọn thu hẹp vùng xóa về đúng nét chữ để giữ lại nhiều nền thật hơn.
"""Mục Giữ chi tiết kỹ: dùng mô hình tách nét chữ để thu hẹp vùng xóa quanh từng nét."""
from __future__ import annotations

import gc
import hashlib
import logging
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from src.core import dynamic_text as dt

SHA256 = "31d2accbbb5617a69f1094cc8b7a6ebfef7d65e12b2da76228b4aa06b77be90c"
SIDE = 1024
NOTHING = -20.
# Kết quả của một dòng được dùng lại chừng nào chữ trên hình chưa đổi, nhưng không quá số khung này.
REUSE = 12
REMEMBER = 24


def model_path():
    from src.core.tools.model_config import ModelConfig
    return Path(ModelConfig().PROPAINTER_MODEL_DIR).parent/"hi-sam"/"tach-net.safetensors"


def digest(path):
    with open(path,"rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def problem():
    """Why the option cannot run on this computer, or an empty string."""
    import torch
    if not torch.cuda.is_available():
        return "Giữ chi tiết kỹ cần GPU NVIDIA."
    if not model_path().is_file():
        return f"Giữ chi tiết kỹ cần tệp mô hình {model_path().name} trong thư mục {model_path().parent}."
    return ""


class StrokeFinder:
    """Likelihood of a text stroke at every pixel of a crop. Above zero means a stroke."""

    def __init__(self):
        import torch
        reason = problem()
        if reason:
            raise RuntimeError(reason)
        if digest(model_path()) != SHA256:
            raise RuntimeError(f"Tệp mô hình {model_path().name} bị hỏng hoặc không đúng bản. Hãy tạo lại tệp này.")
        from safetensors.torch import load_file
        from src.ai_engines.text_strokes_net import StrokeNet
        self.torch = torch
        with torch.device("meta"):
            net = StrokeNet()
        net.load_state_dict(load_file(str(model_path())),assign=True)
        self.net,self.resting = net.eval().requires_grad_(False).to("cuda",torch.float16),False
        self.mean = torch.tensor([123.675,116.28,103.53],device="cuda").view(3,1,1)
        self.std = torch.tensor([58.395,57.12,57.375],device="cuda").view(3,1,1)

    def rest(self):
        """Leave the graphics memory to the video model. The next call comes back by itself."""
        if not self.resting:
            self.net.to("cpu")
            self.resting = True
        self.torch.cuda.empty_cache()

    def __call__(self, crop):
        torch = self.torch
        if self.resting:
            self.net.to("cuda")
            self.resting = False
        h,w = crop.shape[:2]
        scale = SIDE/max(h,w)
        nh,nw = max(1,round(h*scale)),max(1,round(w*scale))
        image = cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        with torch.inference_mode():
            x = torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).to("cuda").permute(2,0,1).float()
            x = torch.nn.functional.pad((x-self.mean)/self.std,(0,SIDE-nw,0,SIDE-nh))[None].half()
            found = self.net(x)[0,:nh,:nw].float().cpu().numpy()
        return cv2.resize(found,(w,h),interpolation=cv2.INTER_LINEAR)


class Refiner:
    """Narrow the mask of a line to the strokes that the model sees, keeping the old mask where it sees none."""

    def __init__(self, find):
        self.find,self.seen = find,OrderedDict()
        self.skipped = 0

    def __call__(self, frame, track, q, roi, mask):
        try:
            likely = self._likely(frame,track,q,roi,mask)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # Mặt nạ thường vẫn xóa đủ chữ, nên không bỏ cả lượt xuất vì một dòng.
            self.skipped += 1
            logging.warning("Thiếu bộ nhớ đồ họa khi tách nét chữ, dùng cách tách thường cho một dòng.")
            return mask
        return narrow(frame[roi],q-np.float32([roi[1].start,roi[0].start]),mask,likely)

    def _likely(self, frame, track, q, roi, mask):
        h,w = frame.shape[:2]
        line = min(dt._dimensions(q))
        area = np.count_nonzero(mask)
        old = self.seen.get(id(track))
        found = self._again(frame,q,area,*old[1:]) if old is not None and old[-1][0] > 0 else None
        if found is None:
            x,y,bw,bh = cv2.boundingRect(np.rint(q).astype(np.int32))
            pad = int(line*0.5)+8
            x0,y0,x1,y1 = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
            crop = frame[y0:y1,x0:x1].copy()
            likely = self.find(crop)
            # The track is kept too, so its id cannot be given to another one meanwhile.
            self.seen[id(track)] = track,q.copy(),area,(x0,y0),crop,likely,[REUSE]
            found = (x0,y0),likely
        self.seen.move_to_end(id(track))
        while len(self.seen) > REMEMBER:
            self.seen.popitem(last=False)
        (x0,y0),likely = found
        out = np.full(mask.shape,NOTHING,np.float32)
        top,left = roi[0].start,roi[1].start
        a,b = max(top,y0),min(top+out.shape[0],y0+likely.shape[0])
        c,d = max(left,x0),min(left+out.shape[1],x0+likely.shape[1])
        if a < b and c < d:
            out[a-top:b-top,c-left:d-left] = likely[a-y0:b-y0,c-x0:d-x0]
        return out

    @staticmethod
    def _again(frame, q, area, old_q, old_area, at, crop, likely, left):
        """The earlier answer moved along with the text, when the letters themselves look the same."""
        move = np.rint((q-old_q).mean(axis=0)).astype(int)
        if np.abs(q-old_q-move).max() > 1 or abs(area-old_area) > 0.1*old_area:
            return None
        x,y = at[0]+move[0],at[1]+move[1]
        h,w = crop.shape[:2]
        if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
            return None
        letters = likely > 0
        if not letters.any() or cv2.absdiff(frame[y:y+h,x:x+w],crop).max(axis=2)[letters].mean() > 8:
            return None
        left[0] -= 1
        return (x,y),likely


def _of_this_line(strokes, inside, line):
    """Drop a large shape that only dips into the box, such as an emblem above the text.

    Smaller ones are letters that the box cuts through. They are erased as far as the box goes.
    """
    count,labels,stats,_ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8),connectivity=8)
    within = np.bincount(labels[inside],minlength=count)
    size = np.maximum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT])
    keep = (within >= 0.5*stats[:,cv2.CC_STAT_AREA]) | (size < 0.8*line)
    keep[0] = False
    return keep[labels]


def _around(strokes, box, line, reach):
    near = strokes & (cv2.dilate(box,dt._disc(2*max(4,int(line*0.14))+1)) > 0)
    return cv2.dilate(near.astype(np.uint8),dt._disc(2*max(1,round(reach*line))+1)) > 0


def narrow(crop, q, mask, likely):
    """Combine the mask found from brightness with the strokes found by the model."""
    line = min(dt._dimensions(q))
    old = mask > 0
    box = np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(box,np.rint(q).astype(np.int32),1)
    strokes = _of_this_line(likely > 0,box > 0,line)
    margin = int(line*0.12)|1
    core = cv2.erode(box,np.ones((2*margin+1,)*2,np.uint8)) > 0
    own,wide = _around(strokes,box,line,0.1),_around(strokes,box,line,0.2)
    foreign = (likely > 0) & ~strokes
    if foreign.any():
        old &= own | ~_around(foreign,box,line,0.1)
    along = max(q[1]-q[0],q[3]-q[0],key=np.linalg.norm)
    along = along/max(1e-6,np.linalg.norm(along))
    y,x = np.indices(mask.shape,np.float32)
    cell = np.floor(((x-q[0,0])*along[0]+(y-q[0,1])*along[1])/line).astype(int)
    out = old|own
    for n in np.unique(cell[box > 0]):
        here = cell == n
        middle = here & core
        # Only where the model clearly reads a letter may it take anything away.
        if middle.any() and strokes[middle].mean() >= 0.25:
            out[here] = (own|(old&wide))[here]
    # A model that missed most of the line says nothing about which shapes are letters.
    known = old & core
    out |= _punctuation(crop,box > 0,old,strokes,line)
    if not known.any() or wide[known].mean() < 0.5:
        return out.astype(np.uint8)*np.uint8(255)
    # Every letter reaches the middle of the line. Specks along the border belong to something else.
    count,labels = cv2.connectedComponents(out.astype(np.uint8))
    size,middle = np.bincount(labels.ravel(),minlength=count),np.bincount(labels[core],minlength=count)
    out &= ((middle >= 0.1*size) | (np.bincount(labels[wide],minlength=count) > 0))[labels]
    drawings = _drawings(crop,box > 0,core,old,line)
    if drawings.any():
        close = _around(strokes,box,line,0.02)
        count,labels = cv2.connectedComponents(drawings)
        for n in range(1,count):
            one = labels == n
            if close[one].mean() < 0.05:
                out[one] = False
    return out.astype(np.uint8)*np.uint8(255)


def _punctuation(crop, inside, mask, strokes, line):
    """Colons and brackets that the model overlooks: slim marks in the very colour of the letters."""
    found = np.zeros(mask.shape,np.uint8)
    ink = cv2.erode(strokes.astype(np.uint8),np.ones((3,3),np.uint8)) > 0
    if np.count_nonzero(ink) < 20:
        return found > 0
    lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(np.float32)
    colour = np.median(lab[ink],0)
    same = (np.linalg.norm((lab-colour)*[0.6,1,1],axis=2) < 25).astype(np.uint8)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(same,connectivity=8)
    total = stats[:,cv2.CC_STAT_AREA]
    share = lambda area: np.bincount(labels[area],minlength=count)/total
    slim = np.minimum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT])
    tall = np.maximum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT])
    marks = ((share(inside) >= 0.95) & (share(mask) >= 0.8) & (share(strokes) < 0.2)
             & (slim >= 0.05*line) & (slim <= 0.35*line) & (tall <= 1.1*line))
    marks[0] = False
    found[marks[labels]] = 1
    return cv2.dilate(found,dt._disc(2*max(1,round(0.1*line))+1)) > 0


def _drawings(crop, inside, core, mask, line):
    """Solid shapes in the colour of the letters, such as a star. The caller checks that no letter is there."""
    lab = cv2.cvtColor(cv2.GaussianBlur(crop,(3,3),0),cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[...,0].astype(np.uint8)
    kernel = dt._disc(max(5,int(line*0.28)|1))
    found = np.zeros(mask.shape,np.uint8)
    for operation in (cv2.MORPH_TOPHAT,cv2.MORPH_BLACKHAT):
        ink = (cv2.morphologyEx(light,operation,kernel) > 30) & core & mask
        if np.count_nonzero(ink) < 20:
            continue
        colour = np.median(lab[ink],0)
        same = (np.linalg.norm((lab-colour)*[0.6,1,1],axis=2) < 30).astype(np.uint8)
        count,labels,stats,_ = cv2.connectedComponentsWithStats(same,connectivity=4)
        depth = cv2.distanceTransform(cv2.copyMakeBorder(same,1,1,1,1,cv2.BORDER_CONSTANT,value=0),
                                      cv2.DIST_L2,5)[1:-1,1:-1]
        parts = []
        for n in range(1,count):
            x,y,w,h,area = stats[n]
            if area < 0.01*line*line or (max(w,h) > 1.6*line and area > 0.5*w*h):
                continue
            on = labels[y:y+h,x:x+w] == n
            if inside[y:y+h,x:x+w][on].mean() >= 0.9:
                parts.append((n,2*float(depth[y:y+h,x:x+w][on].max())))
        if len(parts) < 3:
            continue
        usual = float(np.median([width for _,width in parts]))
        for n,width in parts:
            x,y,w,h,area = stats[n]
            if (width > max(1.4*usual,0.2*line,0.2*min(w,h)) and 0.4*line <= min(w,h) and max(w,h) <= 1.3*line
                    and area > 0.35*w*h):
                found |= (labels == n).astype(np.uint8)
    return cv2.dilate(found,dt._disc(2*max(3,int(line*0.16))+1)) if found.any() else found


@contextmanager
def refiner(wanted):
    """The stroke model for the time of one job, or None when the option is off."""
    if not wanted:
        yield None
        return
    import torch
    finder = StrokeFinder()
    try:
        yield Refiner(finder)
    finally:
        del finder.net
        gc.collect()
        torch.cuda.empty_cache()
