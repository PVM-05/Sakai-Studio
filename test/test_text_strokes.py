"""Mục Giữ chi tiết kỹ: thu hẹp vùng xóa theo nét chữ mà mô hình nhìn thấy."""
import cv2
import numpy as np
import pytest

from src.ai_engines import text_strokes as ts
from src.core import dynamic_text as dt

Q = np.float32([[40,40],[340,40],[340,90],[40,90]])
ROI = np.s_[20:110,20:360]


def scene():
    """Six white letters on grey, followed by a solid star-like disc of the same white."""
    image = np.full((140,400,3),90,np.uint8)
    letters = np.zeros(image.shape[:2],np.uint8)
    for x in range(50,275,40):
        cv2.line(letters,(x,48),(x,82),255,5)
        cv2.line(letters,(x,65),(x+22,65),255,5)
    image[letters > 0] = 255
    cv2.circle(image,(312,65),16,(255,255,255),-1)
    return image,letters > 0


class Finder:
    def __init__(self, letters):
        self.letters,self.calls = letters,0

    def __call__(self, crop):
        self.calls += 1
        # The crop is wider than the box by half a line and eight pixels, clipped to the picture.
        h,w = crop.shape[:2]
        return np.where((crop.max(axis=2) > 200) & (np.arange(w)[None] < w-85),5.,-5.).astype(np.float32)


def track():
    return dt.Track("字",{0:Q,1:Q},action="erase")


def full_mask():
    return np.full((90,340),255,np.uint8)


def test_keeps_the_drawing_and_erases_every_letter():
    image,letters = scene()
    mask = ts.Refiner(Finder(letters))(image,track(),Q,ROI,full_mask())
    whole = np.zeros(letters.shape,bool)
    whole[ROI] = mask > 0
    assert whole[letters].all()
    assert not whole[60:70,307:317].any()
    assert whole.sum() < 0.75*90*340


def test_a_model_that_sees_nothing_takes_nothing_away():
    image,_ = scene()
    blind = lambda crop: np.full(crop.shape[:2],-5,np.float32)
    old = full_mask()
    old[:,270:] = 0
    mask = ts.Refiner(blind)(image,track(),Q,ROI,old)
    assert np.array_equal(mask,old)


def test_the_answer_follows_still_and_moving_text_but_not_new_text():
    image,letters = scene()
    finder,t = Finder(letters),track()
    refine = ts.Refiner(finder)
    first = refine(image,t,Q,ROI,full_mask())
    moved = np.roll(image,3,axis=1)
    again = refine(moved,t,Q+[3,0],np.s_[20:110,23:363],full_mask())
    assert finder.calls == 1 and np.array_equal(first,again)
    other = image.copy()
    other[letters] = 90
    refine(other,t,Q,ROI,full_mask())
    assert finder.calls == 2


def test_the_answer_is_refreshed_after_some_frames():
    image,letters = scene()
    finder,t = Finder(letters),track()
    refine = ts.Refiner(finder)
    for _ in range(ts.REUSE+2):
        refine(image,t,Q,ROI,full_mask())
    assert finder.calls == 2


def test_running_out_of_memory_keeps_the_ordinary_mask():
    def full(crop):
        raise RuntimeError("CUDA out of memory")
    refine = ts.Refiner(full)
    old = full_mask()
    assert refine(scene()[0],track(),Q,ROI,old) is old and refine.skipped == 1

    def broken(crop):
        raise RuntimeError("khác")
    with pytest.raises(RuntimeError,match="khác"):
        ts.Refiner(broken)(scene()[0],track(),Q,ROI,old)


def test_only_automatic_lines_are_refined():
    image,_ = scene()
    seen = []

    def refine(frame, t, q, roi, mask):
        seen.append(t.text)
        return mask
    hand = dt.Track("",{0:Q},action="erase")
    dt.removal_mask(image.shape,[hand],0,image,refine)
    assert not seen
    dt.removal_mask(image.shape,[track()],0,image,refine)
    assert seen == ["字"]


def test_a_missing_or_changed_model_file_is_reported(monkeypatch, tmp_path):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda: True)
    monkeypatch.setattr(ts,"model_path",lambda: tmp_path/"tach-net.safetensors")
    with pytest.raises(RuntimeError,match="cần tệp mô hình"):
        ts.StrokeFinder()
    (tmp_path/"tach-net.safetensors").write_bytes(b"x")
    with pytest.raises(RuntimeError,match="bị hỏng"):
        ts.StrokeFinder()
    monkeypatch.setattr(torch.cuda,"is_available",lambda: False)
    assert "NVIDIA" in ts.problem()
    with ts.refiner(False) as nothing:
        assert nothing is None


def test_the_stroke_model_leaves_the_card_before_the_video_model_runs():
    from types import SimpleNamespace
    from src.core.dynamic_text_video import _roomy
    order = []
    refine = SimpleNamespace(find=SimpleNamespace(rest=lambda: order.append("nghỉ")))
    run = _roomy(lambda images,masks: order.append("vẽ") or images,refine)
    assert run([1],[2]) == [1] and order == ["nghỉ","vẽ"]


def test_an_emblem_that_dips_into_the_box_is_left_alone():
    image,letters = scene()
    emblem = np.zeros(letters.shape,np.uint8)
    image[~letters] = 90
    cv2.rectangle(emblem,(286,-10),(330,46),255,4)
    cv2.rectangle(emblem,(286,10),(330,32),255,-1)
    image[emblem > 0] = 255
    old = np.zeros((90,340),np.uint8)
    old[cv2.dilate((letters|(emblem > 0)).astype(np.uint8),np.ones((9,9)))[ROI] > 0] = 255
    find = lambda crop: np.where(crop.max(axis=2) > 200,5.,-5.).astype(np.float32)
    whole = np.zeros(letters.shape,bool)
    whole[ROI] = ts.Refiner(find)(image,track(),Q,ROI,old) > 0
    assert whole[letters].all()
    assert not whole[emblem > 0].any()
    # A letter of the next line is small. What the box covers of it is erased.
    inside = np.indices(emblem.shape)[0] >= 40
    assert ts._of_this_line(emblem > 0,inside,200).any()
    assert not ts._of_this_line(emblem > 0,inside,50).any()


def test_a_colon_that_the_model_overlooks_is_still_erased():
    image,letters = scene()
    image[~letters] = 90
    colon = np.zeros(letters.shape,np.uint8)
    for y in (62,76):
        cv2.rectangle(colon,(290,y),(295,y+5),255,-1)
    image[colon > 0] = 255
    # A pale speck of the backdrop in the same place is no punctuation.
    image[62:68,320:326] = 170
    whole = np.zeros(letters.shape,bool)
    whole[ROI] = ts.Refiner(Finder(letters))(image,track(),Q,ROI,full_mask()) > 0
    assert whole[letters].all() and whole[colon > 0].all()
    likely = np.where(letters,5.,-5.)[ROI]
    marks = ts._punctuation(image[ROI],np.ones((90,340),bool),np.ones((90,340),bool),likely > 0,50)
    assert marks[(colon > 0)[ROI]].all() and not marks[45,303]
