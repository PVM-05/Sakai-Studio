"""CPU-only regression checks with known clean backgrounds."""
import cv2
import numpy as np

from src.core import dynamic_text as dt
from src.core.tools.temporal_stability import BackgroundHistory


def _track():
    return dt.Track("字幕", {i:np.float32([[30,24],[110,24],[110,55],[30,55]]) for i in (0,15)}, action="erase")


class Fill:
    def __init__(self, value):
        self.value = value

    def inpaint(self, image, mask):
        out = image.copy()
        out[mask>0] = self.value
        return out


def test_history_reduces_flicker_without_painting_outside_or_over_protection():
    state = BackgroundHistory()
    t = _track()
    shield = dt.Track("", {i:np.float32([[40,30],[49,30],[49,39],[40,39]]) for i in (0,15)}, action="protect")
    series = []
    for i in range(12):
        frame = np.full((80,140,3),100,np.uint8)
        frame[25:54,31:110] = 255
        out = dt.render(frame,[t,shield],i,Fill(94+12*(i%2)), history=state)
        assert np.array_equal(out[:22], frame[:22])
        assert np.array_equal(out[30:40,40:50],frame[30:40,40:50])
        series.append(float(out[42,60,0]))
    assert np.mean(np.abs(np.diff(series))) < 6


def test_history_resets_for_cut_gap_and_changed_edges():
    t, state = _track(), BackgroundHistory()
    frame = np.full((80,140,3),100,np.uint8)
    dt.render(frame,[t],0,Fill(100),history=state)
    cut = np.full_like(frame,165)
    assert dt.render(cut,[t],1,Fill(112),history=state)[40,60,0]==112
    assert dt.render(cut,[t],3,Fill(100),history=state)[40,60,0]==100
    class Edge(Fill):
        def inpaint(self, image, mask):
            out = super().inpaint(image, mask)
            out[40:46,60:62] = 117
            return out
    out = dt.render(cut,[t],4,Edge(100),history=state)
    assert np.all(out[40:46,60:62]==117)


def test_do_not_reuse_translated_glyphs():
    t, state = _track(), BackgroundHistory()
    frame = np.full((80,140,3),100,np.uint8)
    t.action,t.vi,t.ink,t.outline = "replace","A","#737373",False
    first = dt.render(frame,[t],0,Fill(100),history=state)
    assert np.any(first!=frame)
    t.action = "erase"
    assert np.array_equal(dt.render(frame,[t],1,Fill(100),history=state),frame)


def test_window_keeps_first_last_and_short_clips():
    from src.core.tools.temporal_stability import neighbor_frames
    for length in (0,1,2,8):
        for enabled in (False,True):
            windows = list(neighbor_frames(iter(range(length)),enabled))
            assert [w[1] for w in windows] == list(range(length))
            if length:
                assert windows[0][0] is None and windows[-1][2] is None


def test_restored_background_filter_preserves_motion_and_protection():
    from src.core.tools.temporal_stability import stabilize_backdrop
    track = _track()
    track.action = "replace"
    shield = dt.Track("",{1:np.float32([[31,27],[45,27],[45,45],[31,45]])},action="protect")
    prev = np.full((80,140,3),100,np.uint8)
    cur = prev.copy()
    cur[24:56,30:111] = 118
    nxt = prev.copy()
    nxt[30:47,85:103] = 130
    frozen = cur.copy()
    out = stabilize_backdrop(prev,cur,nxt,[track,shield],1)
    assert 100 < out[40,65,0] < 110
    assert out[40,40,0] == out[40,90,0] == 118
    np.testing.assert_array_equal(cur,frozen)
    np.testing.assert_array_equal(out[:24],cur[:24])
    cut = np.full_like(prev,168)
    np.testing.assert_array_equal(stabilize_backdrop(cut,cur,cut,[track],1),cur)
    track.touchup = True
    np.testing.assert_array_equal(stabilize_backdrop(prev,cur,nxt,[track],1),cur)


def test_backdrop_filter_never_borrows_outside_overlapping_quads():
    from src.core.tools.temporal_stability import stabilize_backdrop
    track = _track()
    track.action = "replace"
    track.samples[15][:,0] += 75
    bg = np.full((80,220,3),100,np.uint8)
    cur = bg.copy()
    cur[24:56,35:116] = 110
    out = stabilize_backdrop(bg,cur,bg,[track],1)
    assert out[40,36,0] == out[40,114,0] == 110
    assert out[40,68,0] < 110


def test_painted_window_only_modifies_common_hole_and_respects_cuts():
    from src.core.tools.temporal_stability import stabilize_repair
    frame = np.full((100, 180, 3), 110, np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[30:72, 40:120] = 255
    mask[50:55, 75:84] = 0
    prev = mask.copy()
    prev[:, :50] = 0
    cur = frame.copy()
    cur[mask > 0] = 122
    out = stabilize_repair((frame, prev), (cur, mask), (frame, mask))
    assert out[43, 70, 0] == 116 and out[43, 45, 0] == 122
    assert np.array_equal(cur[mask == 0], out[mask == 0])
    assert cur[43, 70, 0] == 122
    cut = frame + 60
    assert np.array_equal(stabilize_repair((cut, mask), (cur, mask), (cut, mask)), cur)
    assert np.array_equal(stabilize_repair((frame, mask), (cur, mask), (cut, mask)), cur)
    cur[42:59, 68:71] = 90
    assert stabilize_repair((frame, mask), (cur, mask), (frame, mask))[48, 69, 0] == 90
